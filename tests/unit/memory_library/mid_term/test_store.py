"""MidTermMemoryStore：记录系统为真相、向量索引按当前状态对账的协调行为。

记录系统使用真实的 SQLite 实现，向量索引是内存替身（外部服务）。
"""

from __future__ import annotations

import asyncio
from uuid import UUID, uuid4

import pytest

from hivememory.core.errors import MemoryAliasConflictError, StorageOfflineError
from hivememory.core.models import (
    IndexLayer,
    MemoryAccessPolicy,
    MemoryAtom,
    MemoryType,
    MemoryVisibility,
    PayloadLayer,
    WorkspaceMemoryKey,
)
from hivememory.memory_library import IndexSignature, MidTermMemoryStore, SQLiteMemoryRecordStore
from hivememory.patchouli.contracts import MemoryListPage
from hivememory.patchouli.services.retrieval import RetrievalFamiliar
from tests.helpers.memory import make_memory_metadata
from tests.helpers.memory_store import InMemoryVectorIndex, open_mid_term
from tests.helpers.workspace import make_identity_scope

SCOPE = make_identity_scope(user_id="u1", agent_id="reader")
WORKSPACE = SCOPE.workspace_identity
READER = SCOPE.actor_identity


def _memory(
    alias: str | None = None,
    *,
    title: str = "Test",
    visibility: MemoryVisibility = MemoryVisibility.PUBLIC,
    source_agent_id: str = "writer",
) -> MemoryAtom:
    return MemoryAtom(
        meta=make_memory_metadata(
            source_agent_id=source_agent_id, user_id="u1", visibility=visibility
        ),
        index=IndexLayer(
            title=title,
            summary="Summary for the test memory",
            tags=["test"],
            memory_type=MemoryType.FACT,
            alias=alias,
        ),
        payload=PayloadLayer(content="content"),
    )


def _key(memory: MemoryAtom) -> WorkspaceMemoryKey:
    return WorkspaceMemoryKey(workspace_identity=memory.workspace_identity, memory_id=memory.id)


@pytest.mark.asyncio
async def test_cancelled_open_waits_for_records_and_releases_the_connection(tmp_path):
    acquired = asyncio.Event()
    release = asyncio.Event()
    initialized = asyncio.Event()

    class GatedRecords(SQLiteMemoryRecordStore):
        async def initialize(self) -> None:
            await super().initialize()
            acquired.set()
            await release.wait()
            initialized.set()

    records = GatedRecords(tmp_path / "memory.db")
    store = MidTermMemoryStore(records, InMemoryVectorIndex())
    async with asyncio.timeout(5):
        opening = asyncio.create_task(store.open())
        await acquired.wait()
        opening.cancel()
        await asyncio.sleep(0)
        assert not opening.done()
        opening.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await opening

    assert initialized.is_set()
    assert not (await records.check_health()).healthy
    await store.close()
    await store.open()
    try:
        memory = _memory()
        await store.upsert(memory)
        assert await store.get_by_key(_key(memory)) == memory
    finally:
        await store.close()


async def _until_committed(stack, memory: MemoryAtom, policy: MemoryAccessPolicy) -> None:
    """轮询到记录系统中出现新的读取策略为止（有界）。"""
    for _ in range(200):
        current = await stack.records.get_active(_key(memory))
        if current is not None and current.meta.access_policy == policy:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("读取策略的修改没有提交")


class _GatedVectorWrites(InMemoryVectorIndex):
    """第一次写向量时停在门口，直到测试放行；用来让较早的同步晚于较晚的提交完成。"""

    def __init__(self) -> None:
        super().__init__()
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self._gated = False

    async def write_with_vectors(self, memory, signature) -> None:
        if not self._gated:
            self._gated = True
            self.entered.set()
            await self.release.wait()
        await super().write_with_vectors(memory, signature)


# ========== 存储与索引分离 ==========


@pytest.mark.asyncio
async def test_exact_reads_and_writes_work_while_index_offline(tmp_path):
    """索引离线时写入仍落进记录系统，精确读、列表与计数照常；写入不报错。"""
    async with open_mid_term(tmp_path) as stack:
        memory = _memory("fact_offline")
        stack.index.fail_with = StorageOfflineError(details={"operation": "test"})

        await stack.store.upsert(memory)

        assert (await stack.store.get(WORKSPACE, memory.id, from_actor=READER)).id == memory.id
        assert (
            await stack.store.get_by_alias(WORKSPACE, "fact_offline", from_actor=READER)
        ).id == memory.id
        page, _ = await stack.store.scroll(WORKSPACE, from_actor=READER)
        assert [atom.id for atom in page] == [memory.id]
        assert await stack.store.count(WORKSPACE, from_actor=READER) == 1


@pytest.mark.asyncio
async def test_search_fails_explicitly_while_index_offline(tmp_path):
    """语义检索不以空列表伪装“没有相关记忆”：索引离线时错误照常传播。"""
    async with open_mid_term(tmp_path) as stack:
        await stack.store.upsert(_memory())
        stack.index.fail_with = StorageOfflineError(details={"operation": "test"})

        with pytest.raises(StorageOfflineError):
            await stack.store.search(WORKSPACE, "query", 5, from_actor=READER)


@pytest.mark.asyncio
async def test_search_rechecks_candidates_against_the_record_store(tmp_path):
    """索引给出的候选在记录系统中复核：已删除的键与发起者不可读的记忆都不返回。"""
    async with open_mid_term(tmp_path) as stack:
        visible = _memory("fact_visible")
        private = _memory("fact_private", visibility=MemoryVisibility.PRIVATE)
        deleted = _memory("fact_deleted")
        for memory in (visible, private, deleted):
            await stack.store.upsert(memory)
        # 索引滞后：删除没有同步进索引，点还在。
        stack.index.fail_with = StorageOfflineError(details={"operation": "test"})
        await stack.store.delete(WORKSPACE, deleted.id)
        stack.index.fail_with = None

        hits = await stack.store.search(WORKSPACE, "query", 10, from_actor=READER)

        assert [hit["memory"].id for hit in hits] == [visible.id]


@pytest.mark.asyncio
async def test_actor_visibility_is_enforced_unless_management_read(tmp_path):
    """记录系统的读取按读取策略复核；管理读取跳过 actor 策略、仍看到全部。"""
    async with open_mid_term(tmp_path) as stack:
        private = _memory("fact_private", visibility=MemoryVisibility.PRIVATE)
        await stack.store.upsert(private)

        assert await stack.store.get(WORKSPACE, private.id, from_actor=READER) is None
        assert await stack.store.count(WORKSPACE, from_actor=READER) == 0
        managed = await stack.store.get(
            WORKSPACE, private.id, from_actor=READER, enforce_actor_visibility=False
        )
        assert managed.id == private.id
        assert (
            await stack.store.count(WORKSPACE, from_actor=READER, enforce_actor_visibility=False)
            == 1
        )


@pytest.mark.asyncio
async def test_scroll_cursor_walks_every_memory_once(tmp_path):
    """跟随 next_cursor 翻页不重不漏地取完全部活跃记忆，游标是 UUID 字符串。"""
    async with open_mid_term(tmp_path) as stack:
        memories = [_memory(title=f"m{i}") for i in range(5)]
        for memory in memories:
            await stack.store.upsert(memory)

        seen, cursor = [], None
        while True:
            page, cursor = await stack.store.scroll(
                WORKSPACE, limit=2, cursor=cursor, from_actor=READER
            )
            seen.extend(atom.id for atom in page)
            if cursor is None:
                break
            assert str(UUID(cursor)) == cursor

        assert sorted(seen) == sorted(memory.id for memory in memories)


# ========== alias ==========


@pytest.mark.asyncio
async def test_duplicate_alias_in_same_workspace_is_rejected_without_write(tmp_path):
    """第二条同名记忆写入被拒绝：既有记录不变，新记录不落库也不进索引。"""
    async with open_mid_term(tmp_path) as stack:
        first, second = _memory("fact_shared"), _memory("fact_shared")
        await stack.store.upsert(first)

        with pytest.raises(MemoryAliasConflictError) as exc_info:
            await stack.store.upsert(second)

        assert exc_info.value.details["conflicting_memory_id"] == str(first.id)
        assert await stack.store.get_by_key(_key(second)) is None
        assert _key(second) not in stack.index.points
        resolved = await stack.store.get_by_alias(WORKSPACE, "fact_shared", from_actor=READER)
        assert resolved.id == first.id


@pytest.mark.asyncio
async def test_alias_starting_with_topic_handle_prefix_is_rejected_without_write(tmp_path):
    """以 ``topic:`` 开头的 alias 会被读取当成话题句柄：写入被拒绝，原因是 alias 被保留。"""
    async with open_mid_term(tmp_path) as stack:
        with pytest.raises(MemoryAliasConflictError) as exc_info:
            await stack.store.upsert(_memory("topic:notes"))

        assert exc_info.value.details["reason"] == "alias_reserved"
        assert await stack.store.list_alias_holders(WORKSPACE, "topic:notes") == []


@pytest.mark.asyncio
async def test_private_memory_still_occupies_alias(tmp_path):
    """对写入方不可见的 PRIVATE 记忆同样占用 alias。

    捕获占用查询叠加 actor 读取策略、只看见可见子集而放行重名的缺陷。
    """
    async with open_mid_term(tmp_path) as stack:
        await stack.store.upsert(_memory("fact_private", visibility=MemoryVisibility.PRIVATE))

        with pytest.raises(MemoryAliasConflictError):
            await stack.store.upsert(_memory("fact_private", source_agent_id="other"))


@pytest.mark.asyncio
async def test_alias_ownership_follows_current_canonical_record(tmp_path):
    """保留原 alias 的更新可提交；改名后旧 alias 被释放，可由其他记忆使用。"""
    async with open_mid_term(tmp_path) as stack:
        memory = _memory("fact_old")
        await stack.store.upsert(memory)
        memory.payload.content = "v2"
        await stack.store.upsert(memory)
        memory.index.alias = "fact_new"
        await stack.store.upsert(memory)
        successor = _memory("fact_old")
        await stack.store.upsert(successor)

        old = await stack.store.get_by_alias(WORKSPACE, "fact_old", from_actor=READER)
        renamed = await stack.store.get_by_alias(WORKSPACE, "fact_new", from_actor=READER)
        assert old.id == successor.id
        assert (renamed.id, renamed.payload.content) == (memory.id, "v2")


@pytest.mark.asyncio
async def test_archive_releases_alias_and_revive_into_occupied_alias_fails(tmp_path):
    """归档即释放 alias；alias 已被新记忆占用时 revive 显式失败，记忆仍然休眠。"""
    async with open_mid_term(tmp_path) as stack:
        archived = _memory("fact_reused")
        await stack.store.upsert(archived)
        await stack.store.archive(_key(archived))
        await stack.store.upsert(_memory("fact_reused"))

        with pytest.raises(MemoryAliasConflictError):
            await stack.store.revive(_key(archived))

        assert await stack.store.is_archived(_key(archived)) is True


# ========== 冷热状态 ==========


@pytest.mark.asyncio
async def test_archive_moves_memory_out_of_hot_retrieval_and_revive_brings_it_back(tmp_path):
    """归档后记忆退出索引与读取、只按 ID 可知已休眠；复活后重新入索引并可读。"""
    async with open_mid_term(tmp_path) as stack:
        memory = _memory("fact_cold")
        await stack.store.upsert(memory)

        await stack.store.archive(_key(memory))

        assert _key(memory) not in stack.index.points
        assert await stack.store.get_by_key(_key(memory)) is None
        assert await stack.store.is_archived(_key(memory)) is True
        assert await stack.store.search(WORKSPACE, "query", 5, from_actor=READER) == []

        await stack.store.revive(_key(memory))

        assert _key(memory) in stack.index.points
        assert (await stack.store.get_by_key(_key(memory))).id == memory.id
        [hit] = await stack.store.search(WORKSPACE, "query", 5, from_actor=READER)
        assert hit["memory"].id == memory.id


@pytest.mark.asyncio
async def test_delete_removes_the_committed_memory_from_the_index(tmp_path):
    """显式删除只移除目标的索引点，保留其他活跃记忆。"""
    async with open_mid_term(tmp_path) as stack:
        target, retained = _memory("fact_target"), _memory("fact_retained")
        await stack.store.upsert(target)
        await stack.store.upsert(retained)
        assert _key(target) in stack.index.points

        await stack.store.delete(WORKSPACE, target.id)

        assert await stack.store.get_by_key(_key(target)) is None
        assert set(stack.index.points) == {_key(retained)}


# ========== 合并 ==========


@pytest.mark.asyncio
async def test_commit_merge_updates_retained_and_removes_absorbed_together(tmp_path):
    """合并在一个事务内写回保留记忆、删除被吸收记忆，索引随之更新。"""
    async with open_mid_term(tmp_path) as stack:
        retained, absorbed = _memory("fact_kept"), _memory("fact_absorbed")
        await stack.store.upsert(retained)
        await stack.store.upsert(absorbed)
        retained.payload.content = "merged"

        await stack.store.commit_merge(retained, _key(absorbed))

        assert (await stack.store.get_by_key(_key(retained))).payload.content == "merged"
        assert await stack.store.get_by_key(_key(absorbed)) is None
        assert _key(absorbed) not in stack.index.points


@pytest.mark.asyncio
async def test_commit_merge_changes_nothing_when_absorbed_is_gone(tmp_path):
    """被吸收的记忆已不存在时合并失败，保留记忆的写回一并回滚。"""
    async with open_mid_term(tmp_path) as stack:
        retained = _memory("fact_kept")
        await stack.store.upsert(retained)
        retained.payload.content = "merged"
        missing = WorkspaceMemoryKey(workspace_identity=WORKSPACE, memory_id=uuid4())

        with pytest.raises(ValueError, match="被吸收的记忆已不存在"):
            await stack.store.commit_merge(retained, missing)

        assert (await stack.store.get_by_key(_key(retained))).payload.content == "content"


# ========== 局部更新 ==========


@pytest.mark.asyncio
async def test_lifecycle_only_patch_does_not_touch_the_index(tmp_path):
    """访问计数这类不在投影中的动态字段只写记录系统，索引离线也不影响。"""
    async with open_mid_term(tmp_path) as stack:
        memory = _memory()
        await stack.store.upsert(memory)
        stack.index.fail_with = StorageOfflineError(details={"operation": "test"})

        patched = await stack.store.patch_payload(_key(memory), {"meta.lifecycle.access_count": 7})

        assert patched.meta.lifecycle.access_count == 7
        assert (await stack.store.get_by_key(_key(memory))).meta.lifecycle.access_count == 7


@pytest.mark.asyncio
async def test_projection_patch_updates_index_without_recomputing_vectors(tmp_path):
    """读取策略或置信度改变时只改索引投影，不重算向量。"""
    async with open_mid_term(tmp_path) as stack:
        memory = _memory()
        await stack.store.upsert(memory)
        policy = MemoryAccessPolicy(visibility=MemoryVisibility.PRIVATE, target_agent_id="reader")

        await stack.store.patch_payload(_key(memory), {"meta.access_policy": policy})

        point, signature = stack.index.points[_key(memory)]
        assert point.meta.access_policy == policy
        assert signature == stack.index.signature(await stack.store.get_by_key(_key(memory)))
        assert stack.index.vector_writes == 1


@pytest.mark.asyncio
async def test_patch_rejects_paths_outside_the_whitelist(tmp_path):
    """白名单之外的路径以 ValueError 拒绝，记录不变。"""
    async with open_mid_term(tmp_path) as stack:
        memory = _memory()
        await stack.store.upsert(memory)

        with pytest.raises(ValueError, match="不允许的字段路径"):
            await stack.store.patch_payload(_key(memory), {"index.title": "changed"})

        assert (await stack.store.get_by_key(_key(memory))).index.title == "Test"


# ========== 同步顺序与对账 ==========


@pytest.mark.asyncio
async def test_earlier_sync_does_not_overwrite_a_later_commit(tmp_path):
    """较早发起、较晚完成的同步不会把索引改回旧状态：最后写进索引的是最新的行。"""
    index = _GatedVectorWrites()
    async with open_mid_term(tmp_path, index=index) as stack:
        memory = _memory()
        first = asyncio.create_task(stack.store.upsert(memory))
        await index.entered.wait()
        policy = MemoryAccessPolicy(visibility=MemoryVisibility.PRIVATE, target_agent_id="reader")
        second = asyncio.create_task(
            stack.store.patch_payload(_key(memory), {"meta.access_policy": policy})
        )
        await _until_committed(stack, memory, policy)
        # 给较晚的同步留出机会：它若不与较早的同步串行，就会在此期间先写完。
        await asyncio.sleep(0.05)
        index.release.set()
        await asyncio.gather(first, second)

        point, _ = index.points[_key(memory)]
        assert point.meta.access_policy == policy


@pytest.mark.asyncio
async def test_reconcile_restores_missing_fixes_stale_and_removes_orphan_points(tmp_path):
    """对账让索引与记录系统一致：补上缺的点、修正过时的签名、删掉多出的点。"""
    async with open_mid_term(tmp_path) as stack:
        missing, stale = _memory(title="missing"), _memory(title="stale")
        await stack.store.upsert(stale)
        stack.index.fail_with = StorageOfflineError(details={"operation": "test"})
        await stack.store.upsert(missing)
        stack.index.fail_with = None
        stack.index.points[_key(stale)] = (stale, IndexSignature("old", "old"))
        orphan = _memory(title="orphan")
        stack.index.points[_key(orphan)] = (orphan, stack.index.signature(orphan))

        await stack.store.reconcile()

        assert set(stack.index.points) == {_key(missing), _key(stale)}
        for memory in (missing, stale):
            assert stack.index.points[_key(memory)][1] == stack.index.signature(memory)


@pytest.mark.asyncio
async def test_successful_sync_after_a_failure_reconciles_the_backlog(tmp_path):
    """同步失败留下的差异在下一次成功的同步之后补齐，不必等维护任务。"""
    async with open_mid_term(tmp_path) as stack:
        missed = _memory(title="missed")
        stack.index.fail_with = StorageOfflineError(details={"operation": "test"})
        await stack.store.upsert(missed)
        stack.index.fail_with = None

        await stack.store.upsert(_memory(title="next"))

        assert _key(missed) in stack.index.points


@pytest.mark.asyncio
async def test_model_change_rebuilds_index_and_blocks_search_until_reconciled(tmp_path):
    """嵌入模型与登记的不同：重建索引，对账完成前检索显式失败，完成后恢复并登记新模型。"""
    async with open_mid_term(tmp_path) as stack:
        memory = _memory()
        await stack.store.upsert(memory)
        await stack.records.set_meta("vector_index_model", "old-model")

        await stack.store.prepare_index()

        assert stack.index.recreated == 1
        with pytest.raises(StorageOfflineError):
            await stack.store.search(WORKSPACE, "query", 5, from_actor=READER)

        await stack.store.reconcile()

        hits = await stack.store.search(WORKSPACE, "query", 5, from_actor=READER)
        assert [hit["memory"].id for hit in hits] == [memory.id]
        assert await stack.records.get_meta("vector_index_model") == stack.index.model_id


@pytest.mark.asyncio
async def test_empty_index_with_active_memories_is_rebuilt(tmp_path):
    """索引被清空而记录系统中有记忆时进入重建，不重建集合，对账后检索恢复。"""
    async with open_mid_term(tmp_path) as stack:
        memory = _memory()
        await stack.store.upsert(memory)
        await stack.records.set_meta("vector_index_model", stack.index.model_id)
        stack.index.points.clear()

        await stack.store.prepare_index()

        assert stack.index.recreated == 0
        with pytest.raises(StorageOfflineError):
            await stack.store.search(WORKSPACE, "query", 5, from_actor=READER)
        await stack.store.reconcile()
        assert _key(memory) in stack.index.points


# ========== 调用方的参数兼容 ==========


@pytest.mark.asyncio
async def test_retrieval_familiar_reads_through_the_store(tmp_path):
    """回归：familiar 的点读与无 query 列表带 enforce 参数经门面调用，不因签名不符而失败。"""
    async with open_mid_term(tmp_path) as stack:
        familiar = RetrievalFamiliar(engine=object(), mid_term=stack.store)

        missing = await familiar.get_memory(uuid4(), belong_to=WORKSPACE, from_actor=READER)
        page = await familiar.list_memories(
            belong_to=WORKSPACE, from_actor=READER, enforce_actor_visibility=False
        )

        assert missing is None
        assert page == MemoryListPage(memories=(), next_cursor=None, total=0)
