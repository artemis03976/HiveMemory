"""MidTermMemoryStore：正式记忆的身份与归属、按读者交付的读取、内容修订与元数据更新、手动删除，以及装配检索索引时的同步、搜索与盘点。

使用临时目录中的真实 SQLite。前几节不配置向量服务；检索索引一节用进程内的 Qdrant 与确定性编码
（见 ``tests.helpers.mid_term_index``）。手动删除记录没有读取方法，直接查看数据库文件；是否写过库看
文件头的修改计数。
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from qdrant_client.models import PointIdsList

from hivememory.config.patchouli import QdrantConfig
from hivememory.config.shared import EmbeddingConfig
from hivememory.core.errors import (
    MemoryAliasConflictError,
    MemoryUpdateBaseChangedError,
    ResourceNotFoundError,
    StorageOfflineError,
    WorkspaceMismatchError,
)
from hivememory.core.models import (
    ActorIdentity,
    ArtifactRef,
    ArtifactType,
    IndexLayer,
    MemoryAccessPolicy,
    MemoryAtom,
    MemoryEventLog,
    MemoryEventType,
    MemoryType,
    MemoryVisibility,
    PayloadLayer,
)
from hivememory.core.models.query import QueryFilters
from hivememory.infrastructure.embedding import BGEM3EmbeddingService
from hivememory.memory_library.mid_term import records as records_module
from hivememory.memory_library.mid_term.index import QdrantIndex
from hivememory.memory_library.mid_term.models import MetadataChanges
from hivememory.memory_library.mid_term.store import MidTermMemoryStore
from hivememory.memory_library.short_term.store import ShortTermMemoryStore
from tests.helpers.memory import make_memory_metadata
from tests.helpers.workspace import make_workspace_identity

HERE = make_workspace_identity()
ELSEWHERE = make_workspace_identity(workspace_id="other_workspace")

READER = ActorIdentity(user_id="test_user", agent_id="reader", team_id="team-a")
TEAMMATE = ActorIdentity(user_id="test_user", agent_id="teammate", team_id="team-a")
OUTSIDER = ActorIdentity(user_id="test_user", agent_id="outsider")

PUBLIC = MemoryAccessPolicy.public()
PRIVATE_TO_READER = MemoryAccessPolicy(
    visibility=MemoryVisibility.PRIVATE, target_agent_id=READER.agent_id
)
TEAM_A = MemoryAccessPolicy(visibility=MemoryVisibility.TEAM, target_team_id="team-a")

EVERYTHING = QueryFilters()

START = datetime(2026, 12, 1, tzinfo=UTC)


class _Clock:
    now = START

    def __call__(self) -> datetime:
        return self.now

    def advance(self) -> datetime:
        self.now += timedelta(minutes=1)
        return self.now


@pytest.fixture
def clock() -> _Clock:
    return _Clock()


@pytest.fixture
def db_path(tmp_path) -> Path:
    return tmp_path / "mid_term" / "memories.db"


@pytest_asyncio.fixture
async def mid(db_path, clock) -> AsyncIterator[MidTermMemoryStore]:
    store = MidTermMemoryStore(db_path, clock=clock)
    await store.open()
    yield store
    await store.close()


def _memory(
    title: str = "评测缓存",
    *,
    alias: str | None = None,
    policy: MemoryAccessPolicy = PUBLIC,
    memory_type: MemoryType = MemoryType.FACT,
    confidence: float = 0.6,
    workspace=HERE,
    memory_id: UUID | None = None,
) -> MemoryAtom:
    atom = MemoryAtom(
        meta=make_memory_metadata(
            source_agent_id="writer",
            user_id=workspace.owner_user_id,
            workspace_id=workspace.workspace_id,
            access_policy=policy,
            confidence_score=confidence,
            created_at=START,
            updated_at=START,
        ),
        index=IndexLayer(title=title, memory_type=memory_type, alias=alias),
        payload=PayloadLayer(content=f"{title}的正文"),
    )
    if memory_id is not None:
        atom.id = memory_id
    return atom


def _ids(memories: list[MemoryAtom]) -> list[UUID]:
    return [memory.id for memory in memories]


def _change_counter(db_path: Path) -> bytes:
    """文件头里的修改计数，只有真正改动数据库的事务提交时才增加。"""
    return db_path.read_bytes()[24:28]


def _deleted_rows(db_path: Path) -> list[tuple]:
    with sqlite3.connect(db_path) as conn:
        return conn.execute(
            "SELECT memory_id, alias, title, summary, memory_type, deleted_at, source "
            "FROM deleted_memories"
        ).fetchall()


# ---- 身份与归属 ----


@pytest.mark.asyncio
async def test_an_id_used_in_one_workspace_cannot_be_created_in_another(mid):
    """第二次创建同一标识失败，原记录不变；不同标识的记忆在各自的 Workspace 里可以用同一个别名。"""
    original = await mid.create(HERE, _memory(alias="eval_cache"))
    twin = _memory("另一份", alias="eval_cache", workspace=ELSEWHERE, memory_id=original.id)

    with pytest.raises(ValueError, match="already in use"):
        await mid.create(ELSEWHERE, twin)

    assert mid.get(HERE, original.id, actor=READER) == original
    assert mid.get(ELSEWHERE, original.id, actor=READER) is None
    neighbour = await mid.create(
        ELSEWHERE, _memory("另一份", alias="eval_cache", workspace=ELSEWHERE)
    )
    assert mid.get(HERE, "eval_cache", actor=READER) == original
    assert mid.get(ELSEWHERE, "eval_cache", actor=READER) == neighbour


_FROM_ELSEWHERE: dict[str, Callable[[MidTermMemoryStore, MemoryAtom], Any]] = {
    "revise": lambda mid, atom: mid.revise(ELSEWHERE, atom, index=atom.index, content="转走"),
    "update_metadata": lambda mid, atom: mid.update_metadata(
        ELSEWHERE, atom.id, MetadataChanges(access_count=9)
    ),
}


@pytest.mark.parametrize("operation", list(_FROM_ELSEWHERE), ids=list(_FROM_ELSEWHERE))
@pytest.mark.asyncio
async def test_another_workspace_cannot_change_the_memory(mid, operation):
    """按别的 Workspace 定位不到这条记忆，修订也不能把它转过去。"""
    memory = await mid.create(HERE, _memory())

    with pytest.raises(ResourceNotFoundError):
        await _FROM_ELSEWHERE[operation](mid, memory)

    assert await mid.delete(ELSEWHERE, memory.id) is False
    assert mid.get(HERE, memory.id, actor=READER) == memory


def _second_version() -> MemoryAtom:
    atom = _memory()
    atom.meta.version = 2
    return atom


@pytest.mark.parametrize(
    ("make", "error"),
    [(lambda: _memory(workspace=ELSEWHERE), WorkspaceMismatchError), (_second_version, ValueError)],
    ids=["other-workspace", "not-first-version"],
)
@pytest.mark.asyncio
async def test_create_takes_a_first_version_of_this_workspace(mid, make, error):
    with pytest.raises(error):
        await mid.create(HERE, make())

    assert mid.count(HERE, EVERYTHING, actor=READER) == 0


@pytest.mark.parametrize(
    ("alias", "reason"),
    [("eval_cache", "alias_occupied"), ("topic:eval", "alias_reserved")],
    ids=["held-by-an-unseen-memory", "topic-prefix"],
)
@pytest.mark.asyncio
async def test_an_alias_that_cannot_be_used_is_refused_without_writing(mid, alias, reason):
    """读者看不见的占用者同样占用别名，错误里没有占用者的资料；保留前缀不能用作别名。"""
    holder = await mid.create(
        HERE,
        _memory(
            alias="eval_cache",
            policy=MemoryAccessPolicy(visibility=MemoryVisibility.PRIVATE, target_agent_id="x"),
        ),
    )
    newcomer = _memory("新来的", alias=alias)

    with pytest.raises(MemoryAliasConflictError) as caught:
        await mid.create(HERE, newcomer)

    assert caught.value.details["reason"] == reason
    assert str(holder.id) not in str(caught.value.details)
    assert mid.get(HERE, newcomer.id, actor=READER) is None


# ---- 读取 ----


@pytest.mark.parametrize(
    ("actor", "visible"),
    [
        (READER, {"public", "private", "team"}),
        (TEAMMATE, {"public", "team"}),
        (OUTSIDER, {"public"}),
    ],
    ids=["private-target", "team-member", "outsider"],
)
@pytest.mark.asyncio
async def test_reads_deliver_what_the_policy_lets_this_reader_see(mid, actor, visible):
    """按标识、按别名、分页和计数对同一位读者给出同一个可见范围。"""
    memories = {
        "public": await mid.create(HERE, _memory("公开", alias="public")),
        "private": await mid.create(
            HERE, _memory("私有", alias="private", policy=PRIVATE_TO_READER)
        ),
        "team": await mid.create(HERE, _memory("团队", alias="team", policy=TEAM_A)),
    }

    by_id = {name for name, memory in memories.items() if mid.get(HERE, memory.id, actor=actor)}
    by_alias = {name for name in memories if mid.get(HERE, name, actor=actor)}
    page, next_id = mid.list_memories(HERE, EVERYTHING, actor=actor, after=None, limit=10)

    assert by_id == by_alias == visible
    assert {memory.index.title for memory in page} == {memories[n].index.title for n in visible}
    assert next_id is None
    assert mid.count(HERE, EVERYTHING, actor=actor) == len(visible)


@pytest.mark.asyncio
async def test_pages_are_cut_after_hidden_memories_are_skipped(mid):
    """看不见的记忆夹在中间时每页仍是满的；沿下一页的位置走完，每条可见的恰好一次。"""
    hidden = MemoryAccessPolicy(visibility=MemoryVisibility.PRIVATE, target_agent_id="x")
    created = [
        await mid.create(
            HERE, _memory(f"第{n}条", policy=hidden if n % 2 else PUBLIC, memory_id=UUID(int=n))
        )
        for n in range(1, 10)
    ]
    visible = [memory.id for memory in created if memory.meta.access_policy == PUBLIC]

    pages, after = [], None
    while True:
        page, after = mid.list_memories(HERE, EVERYTHING, actor=READER, after=after, limit=2)
        pages.append(_ids(page))
        if after is None:
            break

    assert pages == [visible[0:2], visible[2:4]]
    assert mid.count(HERE, EVERYTHING, actor=READER) == len(visible)


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        (QueryFilters(memory_type=MemoryType.REFLECTION), {"reflection"}),
        (QueryFilters(exclude_memory_types=[MemoryType.FACT, MemoryType.RESOURCE]), {"reflection"}),
        (QueryFilters(min_confidence=0.7), {"resource", "reflection"}),
    ],
    ids=["type", "excluded-types", "confidence"],
)
@pytest.mark.asyncio
async def test_listing_and_counting_share_the_filters(mid, filters, expected):
    await mid.create(HERE, _memory("fact", confidence=0.5))
    await mid.create(HERE, _memory("resource", memory_type=MemoryType.RESOURCE, confidence=0.7))
    await mid.create(HERE, _memory("reflection", memory_type=MemoryType.REFLECTION, confidence=0.9))

    page, _ = mid.list_memories(HERE, filters, actor=READER, after=None, limit=10)

    assert {memory.index.title for memory in page} == expected
    assert mid.count(HERE, filters, actor=READER) == len(expected)


@pytest.mark.parametrize(
    ("filters", "limit"),
    [
        (QueryFilters(tags=["eval"]), 10),
        (QueryFilters(source_agent_id="writer"), 10),
        (QueryFilters(time_range=(START, START)), 10),
        (EVERYTHING, 0),
    ],
    ids=["tags", "source-agent", "time-range", "empty-page"],
)
def test_listing_refuses_what_it_does_not_support(mid, filters, limit):
    with pytest.raises(ValueError):
        mid.list_memories(HERE, filters, actor=READER, after=None, limit=limit)


# ---- 修订与局部更新 ----


def _untouched_by_revision(memory: MemoryAtom) -> tuple:
    lifecycle = memory.meta.lifecycle.model_dump(exclude={"decay_anchor_at"})
    meta = memory.meta
    return (
        memory.id,
        meta.created_at,
        meta.workspace_identity,
        meta.access_policy,
        meta.provenance,
        lifecycle,
        memory.payload.artifacts,
    )


@pytest.mark.asyncio
async def test_revision_replaces_the_content_and_keeps_everything_else(mid, clock):
    """内容版本、内容时间与衰减基准推进一次；身份、创建时间、策略、来源、引用与事件不变。同内容不再推进。"""
    atom = _memory(alias="eval_cache", policy=TEAM_A)
    atom.payload.artifacts.refs.append(
        ArtifactRef(
            artifact_id="a1", artifact_type=ArtifactType.INTERACTION, workspace_identity=HERE
        )
    )
    atom.payload.artifacts.events.append(
        MemoryEventLog(event_type=MemoryEventType.CREATED, at=START)
    )
    created = await mid.create(HERE, atom)
    later = clock.advance()
    index = IndexLayer(title="评测缓存的位置", memory_type=MemoryType.FACT, alias="eval_cache_dir")

    revised = await mid.revise(HERE, created, index=index, content="放在 .cache/eval")

    assert (revised.index, revised.payload.content) == (index, "放在 .cache/eval")
    assert revised.meta.version == 2
    assert revised.meta.updated_at == revised.meta.lifecycle.decay_anchor_at == later
    assert _untouched_by_revision(revised) == _untouched_by_revision(created)
    assert mid.get(HERE, "eval_cache_dir", actor=READER) == revised
    assert mid.get(HERE, "eval_cache", actor=READER) is None

    clock.advance()
    assert await mid.revise(HERE, revised, index=index, content="放在 .cache/eval") == revised


@pytest.mark.parametrize(
    ("alias", "reason"),
    [("topic:x", "alias_reserved"), ("taken", "alias_occupied")],
    ids=["reserved-prefix", "held-by-another"],
)
@pytest.mark.asyncio
async def test_a_revision_into_an_unusable_alias_changes_nothing(mid, alias, reason):
    """别名不能用时，同一次提交的正文也不写入。"""
    await mid.create(HERE, _memory("另一条", alias="taken"))
    created = await mid.create(HERE, _memory(alias="eval_cache"))

    with pytest.raises(MemoryAliasConflictError) as caught:
        await mid.revise(
            HERE,
            created,
            index=created.index.model_copy(update={"alias": alias}),
            content="新的正文",
        )

    assert caught.value.details["reason"] == reason
    assert mid.get(HERE, created.id, actor=READER) == created


@pytest.mark.asyncio
async def test_metadata_updates_and_revisions_interleave_without_undoing_each_other(mid, clock):
    """修订保留期间改过的策略；元数据更新保留刚修订的正文、版本与内容时间；旧底稿即使内容相同也拒绝。"""
    read = await mid.create(HERE, _memory())
    await mid.update_metadata(HERE, read.id, MetadataChanges(access_policy=PRIVATE_TO_READER))

    clock.advance()
    second = await mid.revise(HERE, read, index=read.index, content="第二版")
    assert (second.meta.version, second.meta.access_policy) == (2, PRIVATE_TO_READER)

    clock.advance()
    scored = await mid.update_metadata(HERE, read.id, MetadataChanges(confidence_score=0.9))
    assert (scored.payload.content, scored.meta.version) == ("第二版", 2)
    assert scored.meta.updated_at == scored.meta.lifecycle.decay_anchor_at == second.meta.updated_at

    with pytest.raises(MemoryUpdateBaseChangedError):
        await mid.revise(HERE, read, index=second.index, content="第二版")
    assert mid.get(HERE, read.id, actor=READER) == scored


@pytest.mark.asyncio
async def test_a_metadata_update_replaces_only_the_given_fields(mid, clock, db_path):
    """不推进内容版本，不改正文或内容时间；改过的置信度随即用于过滤；同值替换不写库。"""
    created = await mid.create(HERE, _memory(confidence=0.5))
    clock.advance()

    updated = await mid.update_metadata(
        HERE, created.id, MetadataChanges(access_count=3, confidence_score=0.9)
    )

    assert updated.meta.lifecycle == created.meta.lifecycle.model_copy(
        update={"access_count": 3, "confidence_score": 0.9}
    )
    assert updated.model_dump(exclude={"meta": {"lifecycle"}}) == created.model_dump(
        exclude={"meta": {"lifecycle"}}
    )
    assert mid.get(HERE, created.id, actor=READER) == updated
    assert mid.count(HERE, QueryFilters(min_confidence=0.8), actor=READER) == 1

    counter = _change_counter(db_path)
    assert await mid.update_metadata(HERE, created.id, MetadataChanges(access_count=3)) == updated
    assert _change_counter(db_path) == counter
    with pytest.raises(ResourceNotFoundError):
        await mid.update_metadata(HERE, uuid4(), MetadataChanges(access_count=1))


@pytest.mark.asyncio
async def test_tags_are_normalized_once_on_the_way_in(db_path, clock, qdrant, encoder):
    """直接改动标签列表会绕过赋值校验；新增与修订都按模型规则规范化，等价的修订不推进版本，重开盘点也不重新编码。"""
    store = _indexed(db_path, clock)
    await store.open()
    atom = _memory()
    atom.index.tags.extend(["  Eval  ", "eval", " "])
    created = await store.create(HERE, atom)
    assert (created.index.tags, created.meta.version) == (["eval"], 1)
    assert store.get(HERE, created.id, actor=READER) == created

    clock.advance()
    candidate = created.index.model_copy(deep=True)
    candidate.tags.append(" EVAL ")
    same = await store.revise(HERE, created, index=candidate, content=created.payload.content)
    assert same == created

    candidate.tags.extend([" Cache ", "cache"])
    tagged = await store.revise(HERE, same, index=candidate, content=same.payload.content)
    assert (tagged.index.tags, tagged.meta.version) == (["eval", "cache"], 2)
    await store.close()

    encoded = encoder.encodings
    again = _indexed(db_path, clock)
    await again.open()
    assert again.get(HERE, created.id, actor=READER) == tagged
    await again.close()
    assert encoder.encodings == encoded


# ---- 删除 ----


@pytest.mark.asyncio
async def test_manual_delete_leaves_a_record_and_a_miss_leaves_none(mid, clock, db_path):
    memory = await mid.create(HERE, _memory(alias="eval_cache"))
    deleted_at = clock.advance()

    assert await mid.delete(HERE, memory.id) is True
    assert await mid.delete(HERE, memory.id) is False

    assert mid.get(HERE, memory.id, actor=READER) is None
    assert _deleted_rows(db_path) == [
        (str(memory.id), "eval_cache", "评测缓存", "", "FACT", deleted_at.isoformat(), "manual")
    ]


# ---- 打开与关闭 ----


@pytest.mark.asyncio
async def test_records_are_read_back_after_reopening(db_path, clock):
    first = MidTermMemoryStore(db_path, clock=clock)
    await first.open()
    memory = await first.create(HERE, _memory(alias="eval_cache"))
    await first.close()

    again = MidTermMemoryStore(db_path, clock=clock)
    await again.open()
    assert again.get(HERE, "eval_cache", actor=READER) == memory
    await again.close()


@pytest.mark.asyncio
async def test_a_progress_database_is_not_opened_as_the_record_library(db_path):
    """两个库的格式版本相同，仍认得出文件不是记录库建的；原文件不变。"""
    progress = ShortTermMemoryStore(db_path)
    progress.open()
    progress.close()
    before = db_path.read_bytes()

    with pytest.raises(StorageOfflineError):
        await MidTermMemoryStore(db_path).open()

    assert db_path.read_bytes() == before


@pytest.mark.asyncio
async def test_closed_store_answers_nothing(db_path):
    store = MidTermMemoryStore(db_path)

    with pytest.raises(StorageOfflineError):
        store.get(HERE, "eval_cache", actor=READER)
    with pytest.raises(StorageOfflineError):
        await store.create(HERE, _memory())
    assert not db_path.exists()


# ---- 检索索引 ----

COLLECTION = "test_memories"


def _indexed(db_path: Path, clock: _Clock) -> MidTermMemoryStore:
    index = QdrantIndex(QdrantConfig(collection_name=COLLECTION), EmbeddingConfig())
    return MidTermMemoryStore(db_path, index=index, clock=clock)


@pytest_asyncio.fixture
async def indexed(db_path, clock, qdrant, encoder) -> AsyncIterator[MidTermMemoryStore]:
    store = _indexed(db_path, clock)
    await store.open()
    yield store
    await store.close()


async def _found(store: MidTermMemoryStore, query: str, *, actor=READER, **filters) -> list[UUID]:
    results = await store.search(
        HERE, query, QueryFilters(**filters), actor=actor, mode="hybrid", limit=10
    )
    return [memory.id for memory, _ in results]


@pytest.mark.asyncio
async def test_search_delivers_current_records_in_score_order(indexed):
    best = await indexed.create(HERE, _memory("evaluation cache location"))
    other = await indexed.create(HERE, _memory("evaluation notes"))

    results = await indexed.search(
        HERE, "evaluation cache location", EVERYTHING, actor=READER, mode="dense", limit=10
    )

    assert [memory for memory, _ in results] == [best, other]
    assert results[0][1] > results[1][1]


@pytest.mark.asyncio
async def test_a_commit_survives_a_failed_encoding_and_is_found_after_reconciling(indexed, encoder):
    """编码失败不影响已经提交的记录；语义搜索明确报告不可用，修复并盘点之后能搜到它。"""
    encoder.failing = True
    memory = await indexed.create(HERE, _memory("evaluation cache location"))
    encoder.failing = False

    assert indexed.get(HERE, memory.id, actor=READER) == memory
    # 模型已经恢复，索引仍缺这一条，盘点之前照样报告不可用。
    with pytest.raises(StorageOfflineError):
        await _found(indexed, "evaluation cache")

    await indexed.reconcile()
    assert await _found(indexed, "evaluation cache") == [memory.id]


@pytest.mark.asyncio
async def test_an_encoding_bug_propagates_after_the_record_is_committed(indexed, monkeypatch):
    memory = _memory("evaluation cache location")
    broken = AsyncMock(side_effect=TypeError("incorrect encoder argument"))
    monkeypatch.setattr(BGEM3EmbeddingService, "encode", broken)

    with pytest.raises(TypeError, match="incorrect encoder argument"):
        await indexed.create(HERE, memory)

    assert indexed.get(HERE, memory.id, actor=READER) == memory
    with pytest.raises(StorageOfflineError):
        await _found(indexed, "evaluation cache")


@pytest.mark.asyncio
async def test_an_interrupted_sync_keeps_the_commit_and_waits_for_reconciling(indexed, encoder):
    encoder.gate = asyncio.Event()
    writing = asyncio.create_task(indexed.create(HERE, _memory("evaluation cache location")))
    await asyncio.wait_for(encoder.entered.wait(), timeout=5)
    writing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await writing

    page, _ = indexed.list_memories(HERE, EVERYTHING, actor=READER, after=None, limit=10)
    assert [memory.index.title for memory in page] == ["evaluation cache location"]
    with pytest.raises(StorageOfflineError):
        await _found(indexed, "evaluation cache")
    await indexed.reconcile()
    assert await _found(indexed, "evaluation cache") == [page[0].id]


@pytest.mark.asyncio
async def test_unavailable_search_is_reported_apart_from_no_results(
    db_path, clock, qdrant, encoder
):
    """没有命中时返回空列表；没有装配索引、或盘点没有成功时报告不可用。"""
    bare = MidTermMemoryStore(db_path, clock=clock)
    await bare.open()
    with pytest.raises(StorageOfflineError):
        await _found(bare, "evaluation cache")
    with pytest.raises(StorageOfflineError):
        await bare.reconcile()
    await bare.close()

    qdrant.offline = True
    store = _indexed(db_path, clock)
    await store.open()
    with pytest.raises(StorageOfflineError):
        await _found(store, "evaluation cache")

    qdrant.offline = False
    await store.reconcile()
    assert await _found(store, "evaluation cache") == []
    await store.close()


@pytest.mark.parametrize(
    ("filters", "limit"),
    [
        (QueryFilters(tags=["eval"]), 10),
        (QueryFilters(time_range=(START, START)), 10),
        (EVERYTHING, 0),
    ],
    ids=["tags", "time-range", "empty-page"],
)
@pytest.mark.asyncio
async def test_search_refuses_what_it_does_not_support(indexed, filters, limit):
    with pytest.raises(ValueError):
        await indexed.search(HERE, "evaluation", filters, actor=READER, mode="dense", limit=limit)


async def _revoke(other: MidTermMemoryStore, memory: MemoryAtom) -> None:
    await other.update_metadata(HERE, memory.id, MetadataChanges(access_policy=PRIVATE_TO_READER))


async def _delete(other: MidTermMemoryStore, memory: MemoryAtom) -> None:
    await other.delete(HERE, memory.id)


async def _lower_confidence(other: MidTermMemoryStore, memory: MemoryAtom) -> None:
    await other.update_metadata(HERE, memory.id, MetadataChanges(confidence_score=0.1))


@pytest.mark.parametrize(
    "change", [_revoke, _delete, _lower_confidence], ids=["revoked", "deleted", "filtered-out"]
)
@pytest.mark.asyncio
async def test_hits_the_index_still_has_are_checked_against_the_current_record(
    indexed, db_path, clock, change
):
    """索引落后于记录时，旧点仍会被召回；交付前按当前记录与本次读者判断，旧点落空。"""
    memory = await indexed.create(HERE, _memory("evaluation cache location", confidence=0.9))
    # 不带索引的另一个实例改动记录，索引里的点保持原样。
    other = MidTermMemoryStore(db_path, clock=clock)
    await other.open()
    await change(other, memory)
    await other.close()

    assert await _found(indexed, "evaluation cache", actor=OUTSIDER, min_confidence=0.5) == []


@pytest.mark.asyncio
async def test_policy_changes_and_revisions_reach_the_index(indexed, qdrant):
    """搜索按记录复核会掩盖没有同步的点，所以投影直接看点，正文变化用只在旧标题里的词检验。"""
    memory = await indexed.create(HERE, _memory("evaluation cache location"))

    await indexed.update_metadata(HERE, memory.id, MetadataChanges(access_policy=PRIVATE_TO_READER))
    (point,) = await qdrant.client.retrieve(COLLECTION, ids=[str(memory.id)], with_payload=True)
    assert point.payload["meta"]["access_policy"]["visibility"] == "PRIVATE"
    assert await _found(indexed, "evaluation cache", actor=READER) == [memory.id]

    first = await indexed.revise(
        HERE, memory, index=memory.index.model_copy(update={"title": "staging cache"}), content="v2"
    )
    await indexed.revise(
        HERE,
        first,
        index=first.index.model_copy(update={"title": "production cache"}),
        content="v3",
    )
    results = await indexed.search(
        HERE, "production cache", EVERYTHING, actor=READER, mode="sparse", limit=10
    )
    assert [(found.id, found.meta.version) for found, _ in results] == [(memory.id, 3)]
    # 稀疏召回只按词命中：之前两个标题独有的词已经不在点上。
    for stale in ("location", "staging"):
        assert (
            await indexed.search(HERE, stale, EVERYTHING, actor=READER, mode="sparse", limit=10)
            == []
        )


@pytest.mark.asyncio
async def test_a_deletion_removes_its_point_and_a_miss_touches_nothing(indexed, qdrant):
    kept = await indexed.create(HERE, _memory("evaluation cache location"))
    gone = await indexed.create(HERE, _memory("evaluation cache notes"))

    assert await indexed.delete(ELSEWHERE, gone.id) is False
    assert await qdrant.point_count(COLLECTION) == 2
    assert await indexed.delete(HERE, gone.id) is True

    assert await _found(indexed, "evaluation cache") == [kept.id]
    # 搜索按记录复核会让残留的点不可见，所以直接数点。
    assert await qdrant.point_count(COLLECTION) == 1


@pytest.mark.parametrize(
    ("change", "encodes"),
    [
        ({"content": "只改正文"}, 0),
        ({"title": "evaluation cache directory"}, 1),
        ({"title": "evaluation cache directory", "summary": "where", "content": "都改"}, 1),
    ],
    ids=["content-only", "title-only", "several-fields"],
)
@pytest.mark.asyncio
async def test_a_revision_moves_the_version_once_and_reencodes_only_changed_inputs(
    indexed, clock, encoder, change, encodes
):
    created = await indexed.create(HERE, _memory("evaluation cache location"))
    index = created.index.model_copy(
        update={key: value for key, value in change.items() if key != "content"}
    )
    later = clock.advance()
    encoded = encoder.encodings

    revised = await indexed.revise(
        HERE, created, index=index, content=change.get("content", created.payload.content)
    )

    assert revised.meta.version == 2
    assert revised.meta.updated_at == revised.meta.lifecycle.decay_anchor_at == later
    assert encoder.encodings - encoded == encodes


@pytest.mark.asyncio
async def test_an_equivalent_revision_does_not_touch_the_index(indexed, qdrant, encoder):
    """规范化之后内容相同的修订不写库也不访问索引：这期间索引不可达也不会停用语义搜索。"""
    created = await indexed.create(HERE, _memory("evaluation cache location"))
    candidate = created.index.model_copy(deep=True)
    candidate.tags.append(" ")

    qdrant.offline = True
    same = await indexed.revise(HERE, created, index=candidate, content=created.payload.content)
    qdrant.offline = False

    assert same == created
    assert await _found(indexed, "evaluation cache") == [created.id]


@pytest.mark.asyncio
async def test_a_projection_change_restores_a_missing_point(indexed, qdrant):
    """策略与置信度一起改只对齐这一个点；点已经不在时按提交值完整补写。"""
    memory = await indexed.create(HERE, _memory("evaluation cache location"))
    await qdrant.client.delete(COLLECTION, points_selector=PointIdsList(points=[str(memory.id)]))

    await indexed.update_metadata(
        HERE, memory.id, MetadataChanges(access_policy=PRIVATE_TO_READER, confidence_score=0.8)
    )

    (point,) = await qdrant.client.retrieve(COLLECTION, ids=[str(memory.id)], with_payload=True)
    assert point.payload["meta"]["access_policy"]["visibility"] == "PRIVATE"
    assert point.payload["meta"]["lifecycle"]["confidence_score"] == 0.8
    assert await _found(indexed, "evaluation cache", actor=READER) == [memory.id]


async def _sparse(store: MidTermMemoryStore, query: str) -> list[UUID]:
    """只按词命中召回：没有共同的词就不会被召回。"""
    results = await store.search(HERE, query, EVERYTHING, actor=READER, mode="sparse", limit=10)
    return [memory.id for memory, _ in results]


@pytest.mark.asyncio
async def test_reconciling_catches_up_with_records_changed_without_the_index(
    db_path, clock, qdrant, encoder, monkeypatch
):
    """撤下索引期间的新增、删除与修订在重新装配后都能对上；没有记录的点在盘点时删掉。"""
    # 每批只取一条，盘点要跨过好几批。
    monkeypatch.setattr(records_module, "_BATCH_SIZE", 1)
    store = _indexed(db_path, clock)
    await store.open()
    removed = await store.create(HERE, _memory("evaluation cache directory"))
    changed = await store.create(HERE, _memory("deployment notes"))
    await store.close()

    bare = MidTermMemoryStore(db_path, clock=clock)
    await bare.open()
    added = await bare.create(HERE, _memory("evaluation cache location"))
    await bare.delete(HERE, removed.id)
    await bare.update_metadata(HERE, changed.id, MetadataChanges(access_policy=PRIVATE_TO_READER))
    await bare.revise(
        HERE,
        changed,
        index=changed.index.model_copy(update={"title": "deployment checklist"}),
        content="v2",
    )
    await bare.close()

    again = _indexed(db_path, clock)
    await again.open()
    assert await _sparse(again, "evaluation cache") == [added.id]
    assert await _sparse(again, "checklist") == [changed.id]
    assert await _sparse(again, "notes") == []
    (point,) = await qdrant.client.retrieve(COLLECTION, ids=[str(changed.id)], with_payload=True)
    assert point.payload["meta"]["access_policy"]["visibility"] == "PRIVATE"
    assert await qdrant.point_count(COLLECTION) == 2
    await again.close()

    # 记录与点都没有变化时，再次盘点不编码。
    encoded = encoder.encodings
    unchanged = _indexed(db_path, clock)
    await unchanged.open()
    await unchanged.close()
    assert encoder.encodings == encoded


@pytest.mark.asyncio
async def test_a_new_library_does_not_take_over_a_collection_it_does_not_own(
    db_path, tmp_path, clock, qdrant, encoder
):
    """新库遇到已有的集合不修改任何点，自己的记录照常写；原来的库重开后照常盘点。"""
    owner = _indexed(db_path, clock)
    await owner.open()
    memory = await owner.create(HERE, _memory("evaluation cache location"))
    await owner.close()

    newcomer = _indexed(tmp_path / "other" / "memories.db", clock)
    await newcomer.open()
    with pytest.raises(StorageOfflineError):
        await _found(newcomer, "evaluation cache")
    await newcomer.create(HERE, _memory("evaluation cache notes"))
    await newcomer.close()
    assert await qdrant.point_count(COLLECTION) == 1

    again = _indexed(db_path, clock)
    await again.open()
    assert await _found(again, "evaluation cache") == [memory.id]
    await again.close()


@pytest.mark.asyncio
async def test_an_update_outside_the_projection_neither_waits_for_nor_touches_the_index(
    indexed, qdrant, encoder, db_path
):
    """给出的置信度与原值相同，只有生命力变了：写行，不等索引锁，也不访问索引。"""
    memory = await indexed.create(HERE, _memory("evaluation cache location"))
    gate = asyncio.Event()
    encoder.gate = gate
    holding = asyncio.create_task(indexed.create(HERE, _memory("release checklist")))
    await asyncio.wait_for(encoder.entered.wait(), timeout=5)
    counter = _change_counter(db_path)

    qdrant.offline = True
    updated = await asyncio.wait_for(
        indexed.update_metadata(
            HERE,
            memory.id,
            MetadataChanges(
                confidence_score=memory.meta.lifecycle.confidence_score, vitality_score=90
            ),
        ),
        timeout=5,
    )
    qdrant.offline = False
    gate.set()
    await holding

    assert updated.meta.lifecycle.vitality_score == 90
    assert _change_counter(db_path) != counter
    assert await _found(indexed, "evaluation cache location") == [memory.id, holding.result().id]


@pytest.mark.asyncio
async def test_a_metadata_update_waiting_for_its_sync_keeps_the_policy_it_committed(
    indexed, encoder
):
    """策略在提交前就与调用方的对象分开：等待同步期间改动那个对象，返回值、直读与搜索都不受影响。"""
    memory = await indexed.create(HERE, _memory("evaluation cache location"))
    policy = MemoryAccessPolicy(visibility=MemoryVisibility.PRIVATE, target_agent_id="reader")
    gate = asyncio.Event()
    encoder.gate = gate
    # 前一笔写入的同步停在编码中，占着索引。
    holding = asyncio.create_task(indexed.create(HERE, _memory("deployment checklist")))
    await asyncio.wait_for(encoder.entered.wait(), timeout=5)
    patching = asyncio.create_task(
        indexed.update_metadata(HERE, memory.id, MetadataChanges(access_policy=policy))
    )
    while indexed.get(HERE, memory.id, actor=OUTSIDER) is not None:
        await asyncio.sleep(0)
    assert indexed.get(HERE, memory.id, actor=READER) is not None

    policy.target_agent_id = OUTSIDER.agent_id
    gate.set()
    await holding
    saved = await patching

    assert saved.meta.access_policy.target_agent_id == READER.agent_id
    assert indexed.get(HERE, memory.id, actor=READER) == saved
    assert indexed.get(HERE, memory.id, actor=OUTSIDER) is None
    assert memory.id in await _found(indexed, "evaluation cache location", actor=READER)
    assert memory.id not in await _found(indexed, "evaluation cache location", actor=OUTSIDER)


@pytest.mark.parametrize("case", ["with-hits", "without-hits", "reconciled-meanwhile"])
@pytest.mark.asyncio
async def test_a_search_spanning_an_index_failure_is_not_delivered(indexed, qdrant, encoder, case):
    """召回期间另一笔同步失败：这次搜索报告不可用，即使期间又盘点成功；之后的搜索要等盘点成功。"""
    if case != "without-hits":
        await indexed.create(HERE, _memory("evaluation cache location"))
    gate = asyncio.Event()
    encoder.gate = gate
    searching = asyncio.create_task(
        indexed.search(HERE, "evaluation cache", EVERYTHING, actor=READER, mode="dense", limit=10)
    )
    await asyncio.wait_for(encoder.entered.wait(), timeout=5)

    qdrant.offline = True
    await indexed.create(HERE, _memory("deployment checklist"))
    qdrant.offline = False
    if case == "reconciled-meanwhile":
        await indexed.reconcile()
    gate.set()

    with pytest.raises(StorageOfflineError):
        await searching
    if case != "reconciled-meanwhile":
        with pytest.raises(StorageOfflineError):
            await _found(indexed, "evaluation cache")
        await indexed.reconcile()
    await _found(indexed, "evaluation cache")


@pytest.mark.parametrize("with_index", [False, True], ids=["without-index", "with-index"])
@pytest.mark.asyncio
async def test_a_record_file_without_index_bindings_is_not_opened(
    db_path, clock, qdrant, encoder, with_index
):
    """同一格式版本早先建出、没有认领表的文件：无论是否装配索引都按认不出的格式拒绝，文件不变。"""
    store = MidTermMemoryStore(db_path, clock=clock)
    await store.open()
    await store.create(HERE, _memory("evaluation cache"))
    await store.close()
    conn = sqlite3.connect(db_path)
    conn.execute("DROP TABLE index_bindings")
    conn.commit()
    conn.close()
    before = db_path.read_bytes()

    reopened = _indexed(db_path, clock) if with_index else MidTermMemoryStore(db_path, clock=clock)
    with pytest.raises(StorageOfflineError) as caught:
        await reopened.open()
    await reopened.close()

    assert caught.value.details["reason"] == "unknown_format"
    assert db_path.read_bytes() == before


async def _create_then_mutate(store: MidTermMemoryStore) -> tuple[asyncio.Task, Callable[[], None]]:
    atom = _memory("evaluation cache location")
    task = asyncio.create_task(store.create(HERE, atom))
    return task, lambda: setattr(atom.index, "title", "mutated words")


async def _revise_then_mutate(store: MidTermMemoryStore) -> tuple[asyncio.Task, Callable[[], None]]:
    base = store.get(HERE, "base", actor=READER)
    index = IndexLayer(title="evaluation cache location", memory_type=MemoryType.FACT, alias="base")
    task = asyncio.create_task(store.revise(HERE, base, index=index, content="v2"))
    return task, lambda: setattr(index, "title", "mutated words")


@pytest.mark.parametrize(
    "write", [_create_then_mutate, _revise_then_mutate], ids=["create", "revise"]
)
@pytest.mark.asyncio
async def test_a_write_waiting_for_its_sync_keeps_the_content_it_committed(indexed, encoder, write):
    """新增与修订在提交前就与调用方的对象分开：等待同步期间改动那个对象，返回值与索引都不受影响。"""
    await indexed.create(HERE, _memory("deployment notes", alias="base"))
    gate = asyncio.Event()
    encoder.gate = gate
    holding = asyncio.create_task(indexed.create(HERE, _memory("release checklist")))
    await asyncio.wait_for(encoder.entered.wait(), timeout=5)
    writing, mutate = await write(indexed)
    await asyncio.sleep(0)

    mutate()
    gate.set()
    await holding
    saved = await writing

    assert saved.index.title == "evaluation cache location"
    assert await _sparse(indexed, "mutated") == []
    assert await _sparse(indexed, "location") == [saved.id]
