"""MidTermMemoryStore：正式记忆的身份与归属、按读者交付的读取、内容修订与局部更新、删除与合并，以及装配检索索引时的同步、搜索与盘点。

使用临时目录中的真实 SQLite。前几节不配置向量服务；检索索引一节用进程内的 Qdrant 与确定性编码
（见 ``tests.helpers.mid_term_index``）。手动删除记录没有读取方法，直接查看数据库文件。
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
import pytest_asyncio

from hivememory.config.patchouli import QdrantConfig
from hivememory.config.shared import EmbeddingConfig
from hivememory.core.errors import (
    MemoryAliasConflictError,
    MemoryMergeAbortedError,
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
from hivememory.memory_library.mid_term import records as records_module
from hivememory.memory_library.mid_term.index import QdrantIndex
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
    "patch": lambda mid, atom: mid.patch_payload(
        ELSEWHERE, atom.id, {"meta.lifecycle.access_count": 9}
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


@pytest.mark.asyncio
async def test_a_revision_cannot_take_a_reserved_alias(mid):
    created = await mid.create(HERE, _memory(alias="eval_cache"))

    with pytest.raises(MemoryAliasConflictError) as caught:
        await mid.revise(
            HERE, created, index=created.index.model_copy(update={"alias": "topic:x"}), content="x"
        )

    assert caught.value.details["reason"] == "alias_reserved"
    assert mid.get(HERE, created.id, actor=READER) == created


@pytest.mark.asyncio
async def test_policy_changes_and_revisions_interleave_without_undoing_each_other(mid, clock):
    """从第 1 版改写时，期间只改过的策略保留；内容已经改过的旧底稿被拒绝。"""
    read = await mid.create(HERE, _memory())
    await mid.patch_payload(HERE, read.id, {"meta.access_policy": PRIVATE_TO_READER})

    second = await mid.revise(HERE, read, index=read.index, content="第二版")
    assert (second.meta.version, second.meta.access_policy) == (2, PRIVATE_TO_READER)

    with pytest.raises(MemoryUpdateBaseChangedError):
        await mid.revise(HERE, read, index=read.index, content="基于第一版的另一种改法")
    assert mid.get(HERE, read.id, actor=READER) == second


@pytest.mark.asyncio
async def test_patch_replaces_only_the_given_fields(mid):
    """不推进内容版本、不改正文；改过的置信度随即用于过滤。"""
    created = await mid.create(HERE, _memory(confidence=0.5))
    seen = created.meta.lifecycle.model_copy(update={"access_count": 3, "confidence_score": 0.9})

    patched = await mid.patch_payload(
        HERE, created.id, {"meta.lifecycle.access_count": 3, "meta.lifecycle.confidence_score": 0.9}
    )

    assert patched.meta.lifecycle == seen
    assert patched.model_dump(exclude={"meta": {"lifecycle"}}) == created.model_dump(
        exclude={"meta": {"lifecycle"}}
    )
    assert mid.get(HERE, created.id, actor=READER) == patched
    assert mid.count(HERE, QueryFilters(min_confidence=0.8), actor=READER) == 1


@pytest.mark.parametrize(
    "changes",
    [{}, {"payload.content": "改正文"}, {"meta.lifecycle.confidence_score": 2.0}],
    ids=["empty", "outside-the-whitelist", "invalid-value"],
)
@pytest.mark.asyncio
async def test_patch_refuses_what_it_cannot_change(mid, changes):
    created = await mid.create(HERE, _memory())

    with pytest.raises(ValueError):
        await mid.patch_payload(HERE, created.id, changes)

    assert mid.get(HERE, created.id, actor=READER) == created


# ---- 删除与合并 ----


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


@pytest.mark.asyncio
async def test_merge_removes_the_absorbed_memory_and_lets_the_kept_one_take_its_alias(mid, db_path):
    keep = await mid.create(HERE, _memory("保留", alias="kept"))
    drop = await mid.create(HERE, _memory("吸收", alias="absorbed"))
    index = IndexLayer(title="合并后", memory_type=MemoryType.FACT, alias="absorbed")

    merged = await mid.commit_merge(HERE, keep, drop, index=index, content="合并的正文")

    assert (merged.id, merged.meta.version, merged.index) == (keep.id, 2, index)
    assert mid.get(HERE, drop.id, actor=READER) is None
    assert mid.get(HERE, "absorbed", actor=READER) == merged
    assert _deleted_rows(db_path) == []


async def _drop_is_deleted(mid, keep, drop):
    await mid.delete(HERE, drop.id)


async def _drop_is_revised(mid, keep, drop):
    await mid.revise(HERE, drop, index=drop.index, content="吸收之前改过")


async def _keep_is_deleted(mid, keep, drop):
    await mid.delete(HERE, keep.id)


async def _keep_is_revised(mid, keep, drop):
    await mid.revise(HERE, keep, index=keep.index, content="合并之前改过")


async def _target_alias_is_taken(mid, keep, drop):
    await mid.create(HERE, _memory("第三条", alias="target"))


@pytest.mark.parametrize(
    ("meanwhile", "error", "reason"),
    [
        (_drop_is_deleted, MemoryMergeAbortedError, "memory_missing"),
        (_drop_is_revised, MemoryMergeAbortedError, "version_changed"),
        (_keep_is_deleted, ResourceNotFoundError, None),
        (_keep_is_revised, MemoryUpdateBaseChangedError, None),
        (_target_alias_is_taken, MemoryAliasConflictError, "alias_occupied"),
    ],
    ids=[
        "absorbed-gone",
        "absorbed-changed",
        "kept-gone",
        "kept-changed",
        "alias-held-by-a-third",
    ],
)
@pytest.mark.asyncio
async def test_a_merge_that_cannot_complete_changes_neither_memory(
    mid, db_path, meanwhile, error, reason
):
    """两条记录与删除历史都保持合并之前的样子。"""
    keep = await mid.create(HERE, _memory("保留", alias="kept"))
    drop = await mid.create(HERE, _memory("吸收", alias="absorbed"))
    await meanwhile(mid, keep, drop)
    before = {memory.id: mid.get(HERE, memory.id, actor=READER) for memory in (keep, drop)}
    deletions = _deleted_rows(db_path)
    index = IndexLayer(title="合并后", memory_type=MemoryType.FACT, alias="target")

    with pytest.raises(error) as caught:
        await mid.commit_merge(HERE, keep, drop, index=index, content="合并的正文")

    if reason is not None:
        assert caught.value.details["reason"] == reason
    assert {memory_id: mid.get(HERE, memory_id, actor=READER) for memory_id in before} == before
    assert _deleted_rows(db_path) == deletions


@pytest.mark.asyncio
async def test_a_memory_cannot_be_merged_into_itself(mid):
    memory = await mid.create(HERE, _memory())

    with pytest.raises(ValueError, match="itself"):
        await mid.commit_merge(HERE, memory, memory, index=memory.index, content="自己")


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
    await other.patch_payload(HERE, memory.id, {"meta.access_policy": PRIVATE_TO_READER})


async def _delete(other: MidTermMemoryStore, memory: MemoryAtom) -> None:
    await other.delete(HERE, memory.id)


async def _lower_confidence(other: MidTermMemoryStore, memory: MemoryAtom) -> None:
    await other.patch_payload(HERE, memory.id, {"meta.lifecycle.confidence_score": 0.1})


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

    await indexed.patch_payload(HERE, memory.id, {"meta.access_policy": PRIVATE_TO_READER})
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
async def test_merge_and_delete_remove_the_points_of_the_memories_they_remove(indexed, qdrant):
    keep = await indexed.create(HERE, _memory("evaluation cache location"))
    drop = await indexed.create(HERE, _memory("evaluation cache directory"))
    gone = await indexed.create(HERE, _memory("evaluation cache notes"))

    merged = await indexed.commit_merge(
        HERE, keep, drop, index=keep.index.model_copy(update={"title": "merged cache"}), content="m"
    )
    await indexed.delete(HERE, gone.id)

    assert await _found(indexed, "evaluation cache merged") == [merged.id]
    # 搜索按记录复核会让残留的点不可见，所以直接数点。
    assert await qdrant.point_count(COLLECTION) == 1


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
async def test_a_patch_outside_the_projection_leaves_the_index_alone(indexed, qdrant):
    """只改访问次数不访问索引：这期间索引不可达，也不会因此停用语义搜索。"""
    memory = await indexed.create(HERE, _memory("evaluation cache location"))

    qdrant.offline = True
    await indexed.patch_payload(HERE, memory.id, {"meta.lifecycle.access_count": 3})
    qdrant.offline = False

    assert await _found(indexed, "evaluation cache") == [memory.id]


@pytest.mark.asyncio
async def test_a_patch_waiting_for_its_sync_keeps_the_policy_it_committed(indexed, encoder):
    """策略在提交前就与调用方的对象分开：等待同步期间改动那个对象，返回值、直读与搜索都不受影响。"""
    memory = await indexed.create(HERE, _memory("evaluation cache location"))
    policy = MemoryAccessPolicy(visibility=MemoryVisibility.PRIVATE, target_agent_id="reader")
    gate = asyncio.Event()
    encoder.gate = gate
    # 前一笔写入的同步停在编码中，占着索引。
    holding = asyncio.create_task(indexed.create(HERE, _memory("deployment checklist")))
    await asyncio.wait_for(encoder.entered.wait(), timeout=5)
    patching = asyncio.create_task(
        indexed.patch_payload(HERE, memory.id, {"meta.access_policy": policy})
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
