"""SQLiteMemoryRecordStore：事务、约束与状态的权威测试，数据库文件在临时目录。"""

from __future__ import annotations

import sqlite3
from uuid import uuid4

import pytest
import pytest_asyncio

from hivememory.core.errors import MemoryAliasConflictError
from hivememory.core.models import (
    ActorIdentity,
    IndexLayer,
    MemoryAtom,
    MemoryType,
    MemoryVisibility,
    PayloadLayer,
    WorkspaceMemoryKey,
)
from hivememory.core.models.query import QueryFilters
from hivememory.memory_library import SQLiteMemoryRecordStore
from tests.helpers.memory import make_memory_metadata
from tests.helpers.workspace import make_workspace_identity

WORKSPACE = make_workspace_identity(owner_user_id="u1", workspace_id="main_workspace")
OTHER_WORKSPACE = make_workspace_identity(owner_user_id="u1", workspace_id="side_workspace")


def _memory(
    alias: str | None = None,
    *,
    workspace_id: str = "main_workspace",
    visibility: MemoryVisibility = MemoryVisibility.PUBLIC,
    memory_type: MemoryType = MemoryType.FACT,
) -> MemoryAtom:
    return MemoryAtom(
        meta=make_memory_metadata(
            source_agent_id="writer", user_id="u1", visibility=visibility, workspace_id=workspace_id
        ),
        index=IndexLayer(
            title="Title",
            summary="Summary for the record store",
            tags=["t"],
            memory_type=memory_type,
            alias=alias,
        ),
        payload=PayloadLayer(content="content"),
    )


def _key(memory: MemoryAtom) -> WorkspaceMemoryKey:
    return WorkspaceMemoryKey(workspace_identity=memory.workspace_identity, memory_id=memory.id)


@pytest_asyncio.fixture
async def records(tmp_path):
    store = SQLiteMemoryRecordStore(tmp_path / "memory.db")
    await store.initialize()
    yield store
    await store.close()


def _deleted_rows(tmp_path) -> list[tuple[str, str]]:
    with sqlite3.connect(tmp_path / "memory.db") as conn:
        return conn.execute("SELECT memory_id, source FROM deleted_memories").fetchall()


@pytest.mark.asyncio
async def test_failed_initialization_closes_the_new_connection(tmp_path, monkeypatch):
    """旧库表结构不兼容时，尚未交给记录系统的连接也必须释放。"""
    path = tmp_path / "memory.db"
    connection = sqlite3.connect(path, check_same_thread=False)
    connection.execute("CREATE TABLE memories (id TEXT)")
    monkeypatch.setattr(sqlite3, "connect", lambda *args, **kwargs: connection)

    with pytest.raises(sqlite3.OperationalError, match="no such column"):
        await SQLiteMemoryRecordStore(path).initialize()

    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        connection.execute("SELECT 1")


@pytest.mark.asyncio
async def test_active_alias_is_unique_per_workspace(records):
    """同一 Workspace 的活跃记忆不能共用 alias；另一个 Workspace 可以。"""
    await records.upsert(_memory("fact_alias"))
    await records.upsert(_memory("fact_alias", workspace_id="side_workspace"))

    with pytest.raises(MemoryAliasConflictError) as exc_info:
        await records.upsert(_memory("fact_alias"))

    assert exc_info.value.details["reason"] == "alias_occupied"


@pytest.mark.asyncio
async def test_dormant_memory_releases_alias_and_keeps_state_on_rewrite(records):
    """休眠的记忆不占 alias；被整条写回时保持休眠，状态只由归档与复活改变。"""
    archived = _memory("fact_alias")
    await records.upsert(archived)
    await records.archive(_key(archived))
    await records.upsert(_memory("fact_alias"))

    await records.upsert(archived)

    assert await records.is_dormant(_key(archived)) is True
    assert await records.get_active(_key(archived)) is None


@pytest.mark.asyncio
async def test_archive_and_revive_switch_state_and_record_events(records):
    """归档与复活在记录系统内切换状态并记下生命周期事件；状态不符时拒绝。"""
    memory = _memory()
    await records.upsert(memory)

    archived = await records.archive(_key(memory))
    with pytest.raises(ValueError):
        await records.archive(_key(memory))
    revived = await records.revive(_key(memory))

    assert [event.event_type.value for event in archived.payload.artifacts.events][-1:] == [
        "archived"
    ]
    assert [event.event_type.value for event in revived.payload.artifacts.events][-2:] == [
        "archived",
        "revived",
    ]
    assert (await records.get_active(_key(memory))).id == memory.id
    with pytest.raises(ValueError):
        await records.revive(_key(memory))


@pytest.mark.asyncio
async def test_commit_merge_rolls_back_when_absorbed_is_missing(records):
    """被吸收的记忆不存在时，保留记忆的写回与删除一起回滚。"""
    retained = _memory("fact_kept")
    await records.upsert(retained)
    retained.payload.content = "merged"

    with pytest.raises(ValueError):
        await records.commit_merge(
            retained, WorkspaceMemoryKey(workspace_identity=WORKSPACE, memory_id=uuid4())
        )

    assert (await records.get_active(_key(retained))).payload.content == "content"


@pytest.mark.asyncio
async def test_commit_merge_lets_retained_take_over_absorbed_alias(records):
    """先删被吸收的记忆再写回保留的记忆：保留记忆接过对方的 alias 不触发唯一约束。"""
    retained, absorbed = _memory("fact_kept"), _memory("fact_absorbed")
    await records.upsert(retained)
    await records.upsert(absorbed)
    retained.index.alias = "fact_absorbed"

    await records.commit_merge(retained, _key(absorbed))

    assert (await records.get_active_by_alias(WORKSPACE, "fact_absorbed")).id == retained.id
    assert await records.get_active(_key(absorbed)) is None


@pytest.mark.asyncio
async def test_explicit_delete_leaves_a_deletion_record_and_merge_does_not(records, tmp_path):
    """显式删除命中时同事务写下删除记录；未命中与合并删除都不写。"""
    deleted, absorbed, retained = _memory(), _memory(), _memory()
    for memory in (deleted, absorbed, retained):
        await records.upsert(memory)

    assert await records.delete_active(_key(deleted)) is True
    assert await records.delete_active(_key(deleted)) is False
    await records.commit_merge(retained, _key(absorbed))

    assert _deleted_rows(tmp_path) == [(str(deleted.id), "manual")]


@pytest.mark.asyncio
async def test_reads_are_scoped_to_the_workspace(records):
    """按另一个 Workspace 的键读不到记忆。"""
    memory = _memory()
    await records.upsert(memory)

    other_key = WorkspaceMemoryKey(workspace_identity=OTHER_WORKSPACE, memory_id=memory.id)
    assert await records.get_active(other_key) is None
    assert await records.get_active_many(OTHER_WORKSPACE, [memory.id]) == {}


@pytest.mark.asyncio
async def test_page_and_count_apply_business_filters_and_reader_policy(records):
    """列表与计数按记忆类型、排除类型与读取策略预过滤；管理读取不按读取策略过滤。"""
    public_fact = _memory()
    private_fact = _memory(visibility=MemoryVisibility.PRIVATE)
    profile = _memory(memory_type=MemoryType.USER_PROFILE)
    for memory in (public_fact, private_fact, profile):
        await records.upsert(memory)
    reader = ActorIdentity(user_id="u1", agent_id="someone-else")
    facts_only = QueryFilters(exclude_memory_types=[MemoryType.USER_PROFILE])

    page, _ = await records.page_active(
        WORKSPACE, filters=facts_only, reader=reader, limit=10, cursor=None
    )

    assert [memory.id for memory in page] == [public_fact.id]
    assert await records.count_active(WORKSPACE, filters=facts_only, reader=None) == 2


@pytest.mark.asyncio
async def test_listing_rejects_filters_it_does_not_support(records):
    """列表只支持记忆类型、排除类型与最低置信度，其余业务维度显式拒绝而不是忽略。"""
    with pytest.raises(ValueError, match="只支持"):
        await records.count_active(
            WORKSPACE, filters=QueryFilters(source_agent_id="writer"), reader=None
        )


@pytest.mark.asyncio
async def test_legacy_import_writes_states_and_meta_in_one_transaction(records):
    """存量导入按给定状态写入；活跃 alias 冲突时整批回滚，元数据也不写。"""
    active, dormant = _memory("fact_a"), _memory("fact_a")

    await records.import_legacy(
        [(active, "active", None), (dormant, "dormant", None)], {"legacy_migration_done": "{}"}
    )

    assert await records.is_dormant(_key(dormant)) is True
    assert (await records.get_active_by_alias(WORKSPACE, "fact_a")).id == active.id
    assert await records.get_meta("legacy_migration_done") == "{}"


@pytest.mark.asyncio
async def test_legacy_import_rolls_back_on_alias_conflict(records):
    """两条活跃存量记忆占用同一 alias 时整批回滚。"""
    with pytest.raises(MemoryAliasConflictError):
        await records.import_legacy(
            [(_memory("fact_a"), "active", None), (_memory("fact_a"), "active", None)],
            {"legacy_migration_done": "{}"},
        )

    assert await records.has_active() is False
    assert await records.get_meta("legacy_migration_done") is None
