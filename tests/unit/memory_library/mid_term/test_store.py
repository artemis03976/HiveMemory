"""MidTermMemoryStore：正式记忆的身份与归属、按读者交付的读取、内容修订与局部更新、休眠与复活、删除与合并。

使用临时目录中的真实 SQLite，不配置向量服务。手动删除记录与归档时间没有读取方法，直接查看数据库文件。
"""

from __future__ import annotations

import sqlite3
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
import pytest_asyncio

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
    store.close()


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


def _state_of(db_path: Path, memory_id: UUID) -> tuple:
    with sqlite3.connect(db_path) as conn:
        return conn.execute(
            "SELECT state, archived_at FROM memories WHERE memory_id = ?", (str(memory_id),)
        ).fetchone()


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
    "archive": lambda mid, atom: mid.archive(ELSEWHERE, atom.id),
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
async def test_policy_changes_and_revisions_interleave_without_undoing_each_other(mid, clock):
    """从第 1 版改写时，期间只改过的策略保留；内容已经改过的旧底稿被拒绝；休眠的记忆修订后仍然休眠。"""
    read = await mid.create(HERE, _memory())
    await mid.patch_payload(HERE, read.id, {"meta.access_policy": PRIVATE_TO_READER})

    second = await mid.revise(HERE, read, index=read.index, content="第二版")
    assert (second.meta.version, second.meta.access_policy) == (2, PRIVATE_TO_READER)

    with pytest.raises(MemoryUpdateBaseChangedError):
        await mid.revise(HERE, read, index=read.index, content="基于第一版的另一种改法")
    assert mid.get(HERE, read.id, actor=READER) == second

    await mid.archive(HERE, read.id)
    third = await mid.revise(HERE, second, index=read.index, content="休眠时的第三版")
    assert mid.get(HERE, read.id, actor=READER) is None
    revived = await mid.revive(HERE, read.id)
    assert (revived.payload.content, revived.meta.version) == ("休眠时的第三版", third.meta.version)
    assert revived.meta.access_policy == PRIVATE_TO_READER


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


# ---- 休眠与复活 ----


@pytest.mark.asyncio
async def test_archiving_releases_the_alias_and_reviving_into_a_taken_alias_fails(
    mid, clock, db_path
):
    """休眠后按标识和别名都读不到，别名可以被另一条取得；复活撞名时仍然休眠，也不记下复活事件。"""
    memory = await mid.create(HERE, _memory(alias="eval_cache"))
    archived_at = clock.advance()
    await mid.archive(HERE, memory.id)

    assert mid.get(HERE, memory.id, actor=READER) is None
    assert mid.get(HERE, "eval_cache", actor=READER) is None
    assert _state_of(db_path, memory.id) == ("dormant", archived_at.isoformat())
    with pytest.raises(ResourceNotFoundError):
        await mid.patch_payload(HERE, memory.id, {"meta.lifecycle.access_count": 1})

    taker = await mid.create(HERE, _memory("接手的", alias="eval_cache"))
    with pytest.raises(MemoryAliasConflictError):
        await mid.revive(HERE, memory.id)
    assert _state_of(db_path, memory.id)[0] == "dormant"

    await mid.archive(HERE, taker.id)
    revived_at = clock.advance()
    revived = await mid.revive(HERE, memory.id)

    assert [(event.event_type, event.at) for event in revived.payload.artifacts.events] == [
        (MemoryEventType.ARCHIVED, archived_at),
        (MemoryEventType.REVIVED, revived_at),
    ]
    assert revived.meta.version == memory.meta.version
    assert _state_of(db_path, memory.id) == ("active", None)
    assert mid.get(HERE, "eval_cache", actor=READER) == revived


@pytest.mark.asyncio
async def test_state_changes_need_the_opposite_state(mid):
    memory = await mid.create(HERE, _memory())

    with pytest.raises(ResourceNotFoundError):
        await mid.revive(HERE, memory.id)
    await mid.archive(HERE, memory.id)
    with pytest.raises(ResourceNotFoundError):
        await mid.archive(HERE, memory.id)


# ---- 删除与合并 ----


@pytest.mark.asyncio
async def test_manual_delete_leaves_a_record_and_a_miss_leaves_none(mid, clock, db_path):
    memory = await mid.create(HERE, _memory(alias="eval_cache"))
    dormant = await mid.create(HERE, _memory("休眠的"))
    await mid.archive(HERE, dormant.id)
    deleted_at = clock.advance()

    assert await mid.delete(HERE, memory.id) is True
    assert await mid.delete(HERE, memory.id) is False
    assert await mid.delete(HERE, dormant.id) is False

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


async def _keep_is_dormant(mid, keep, drop):
    await mid.archive(HERE, keep.id)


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
        (_keep_is_dormant, ResourceNotFoundError, None),
        (_keep_is_revised, MemoryUpdateBaseChangedError, None),
        (_target_alias_is_taken, MemoryAliasConflictError, "alias_occupied"),
    ],
    ids=[
        "absorbed-gone",
        "absorbed-changed",
        "kept-gone",
        "kept-dormant",
        "kept-changed",
        "alias-held-by-a-third",
    ],
)
@pytest.mark.asyncio
async def test_a_merge_that_cannot_complete_changes_neither_memory(mid, meanwhile, error, reason):
    keep = await mid.create(HERE, _memory("保留", alias="kept"))
    drop = await mid.create(HERE, _memory("吸收", alias="absorbed"))
    await meanwhile(mid, keep, drop)
    before = {memory.id: mid.get(HERE, memory.id, actor=READER) for memory in (keep, drop)}
    index = IndexLayer(title="合并后", memory_type=MemoryType.FACT, alias="target")

    with pytest.raises(error) as caught:
        await mid.commit_merge(HERE, keep, drop, index=index, content="合并的正文")

    if reason is not None:
        assert caught.value.details["reason"] == reason
    assert {memory_id: mid.get(HERE, memory_id, actor=READER) for memory_id in before} == before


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
    first.close()

    again = MidTermMemoryStore(db_path, clock=clock)
    await again.open()
    assert again.get(HERE, "eval_cache", actor=READER) == memory
    again.close()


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
