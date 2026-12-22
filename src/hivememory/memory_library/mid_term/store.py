"""中期记忆的存储：记录系统为唯一真相，向量索引按记录系统的当前状态对账。"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from typing import Any, Literal
from uuid import UUID

from pydantic import ValidationError

from hivememory.components.cancellation import join_shielded
from hivememory.core.errors import MemoryAliasConflictError, StorageOfflineError
from hivememory.core.memory_access import memory_is_readable
from hivememory.core.models import (
    TOPIC_HANDLE_PREFIX,
    ActorIdentity,
    MemoryAtom,
    WorkspaceIdentity,
    WorkspaceMemoryKey,
)
from hivememory.core.models.memory_change import MemoryChangeEvent
from hivememory.core.models.query import QueryFilters
from hivememory.memory_library.mid_term.migration import LegacyMemorySource, migrate_legacy_memories
from hivememory.memory_library.mid_term.ports import (
    VECTOR_INDEX_MODEL_KEY,
    MemoryChangePublisherPort,
    MemoryRecordStoragePort,
    VectorIndexPort,
)
from hivememory.memory_library.models import StorageHealthComponent

logger = logging.getLogger(__name__)


class MidTermMemoryStore:
    """中期记忆存储：记录系统是唯一真相，向量索引按记录系统的当前状态对账。

    **真相与索引**：每次写入先在记录系统的一个事务内提交，再对受影响的记忆做单条同步，使
    它在索引中的点与当前行一致。同步失败不回滚已成立的真相、不向调用方报错，只记告警并标记
    索引可能落后，由之后的对账补齐。精确读、列表与计数只读记录系统；检索由索引给出候选键，
    再从记录系统批量取回，并以 ``memory_is_readable`` 复核归属与读取策略。

    **同步的顺序**：所有写索引的操作都经过同一把锁，并在锁内读记录系统的当前行，所以最后一次
    写进索引的总是最新状态，不会被较早发起、较晚完成的同步覆盖。

    **alias 唯一性**：同一 Workspace 的活跃记忆中，一个 alias 至多被一条占用。``upsert`` 在写入
    前校验（含话题句柄前缀），记录系统的唯一约束兜底并发；归档即释放 alias，revive 撞名显式失败。

    **失效通知**：生产 Runtime 注入变更发布端口；提交入口都在 finally 中内联等待失效通知，
    提交失败与未命中同样通知。只改 ``meta.lifecycle`` 的 patch 不发通知：动态统计字段独立成
    ``MemoryLifecycleState`` 聚合，正是为了让它们的更新不使读取视图失效。
    """

    # 动态状态聚合的 dotted 前缀；patch 路径全部落在其下时不发布变更通知。
    _LIFECYCLE_PATCH_PREFIX = "meta.lifecycle."

    # patch_payload 允许的 canonical dotted 字段白名单。
    _PATCH_ALLOWED_PATHS = frozenset(
        {
            "meta.lifecycle.access_count",
            "meta.lifecycle.last_accessed_at",
            "meta.lifecycle.event_vitality_boost",
            "meta.lifecycle.vitality_score",
            "meta.lifecycle.confidence_score",
            "meta.lifecycle.verification_status",
            "meta.lifecycle.decay_anchor_at",
            "meta.access_policy",
        }
    )

    # 落在索引投影中的 patch 路径：改到它们时同步索引，其余 patch 不触碰索引。
    _INDEXED_PATCH_PATHS = frozenset({"meta.lifecycle.confidence_score", "meta.access_policy"})

    # 唯一性判定只需确认"除自身外是否还有其他占用者"：自身至多一条，
    # 因此取两条即可覆盖。
    _ALIAS_HOLDER_PROBE_LIMIT = 2

    def __init__(
        self,
        record_store: MemoryRecordStoragePort,
        vector_index: VectorIndexPort,
        *,
        legacy_source: LegacyMemorySource | None = None,
        change_publisher: MemoryChangePublisherPort | None = None,
    ) -> None:
        self._records = record_store
        self._index = vector_index
        self._legacy_source = legacy_source
        self._change_publisher = change_publisher
        self._index_lock = asyncio.Lock()
        # 有单条同步失败、尚未被对账补齐。
        self._index_may_lag = False
        # 索引被清空或按新模型重建、对账尚未填满；期间语义检索显式失败。
        self._rebuilding = False

    # ========== 开闭 ==========

    async def open(self) -> None:
        """先确认旧集合可访问，再开记录系统。没有迁移来源时只打开记录系统。"""
        source = self._legacy_source
        if source is not None:
            await source.qdrant_store.ensure_ready()
        try:
            # 取消等待不会停止 SQLite 的开库线程，须等它交出连接再清理。
            await join_shielded(asyncio.create_task(self._records.initialize()))
            if source is not None:
                # 迁移才会登记存量向量的模型，提前检查会误删仍保存完整记忆的集合。
                await migrate_legacy_memories(
                    self._records, source.qdrant_store, self._index, source.archive_dir
                )
                await self.prepare_index()
        except BaseException:
            try:
                await self.close()
            except (Exception, asyncio.CancelledError):
                logger.exception("中期记忆开库失败后关闭记录系统出错")
            raise

    async def close(self) -> None:
        """释放自有记录连接，共享的 Qdrant 由调用方管理。"""
        await join_shielded(asyncio.create_task(self._records.close()))

    # ========== 写入 ==========

    async def upsert(self, memory: MemoryAtom) -> None:
        """提交完整 canonical Memory。

        写入前校验 alias，冲突时抛 ``MemoryAliasConflictError`` 且不产生任何写入；并发写入者
        之间的竞态由记录系统的唯一约束兜底，同样以该错误报告。
        """
        try:
            await self.ensure_alias_available(memory)
            await self._records.upsert(memory)
            await self._sync_after_commit(_key_of(memory))
        finally:
            await self._publish_change(memory.workspace_identity, memory.id, "upsert")

    async def patch_payload(
        self,
        key: WorkspaceMemoryKey,
        patch: Mapping[str, Any],
    ) -> MemoryAtom | None:
        """受限局部更新：在一个事务内只改白名单字段，返回更新后的 Memory。

        ``patch`` 是 canonical dotted field path 到完整替换值的 mapping；只允许
        ``meta.lifecycle.*`` 白名单字段与 ``meta.access_policy`` 整体替换。资源不存在返回
        ``None``；空 patch、未知路径或值未通过领域校验时以 ``ValueError`` 拒绝，不写入。
        不推进版本、不写版本 Artifact。
        """
        if not patch:
            raise ValueError("patch_payload 不允许空 patch")
        unknown = set(patch) - self._PATCH_ALLOWED_PATHS
        if unknown:
            raise ValueError(f"patch_payload 不允许的字段路径: {sorted(unknown)}")
        affects_read_view = any(not path.startswith(self._LIFECYCLE_PATCH_PREFIX) for path in patch)
        try:
            result = await self._records.patch(key, lambda atom: _apply_patch(atom, patch))
            if result is not None and not self._INDEXED_PATCH_PATHS.isdisjoint(patch):
                await self._sync_after_commit(key)
            return result
        finally:
            if affects_read_view:
                await self._publish_change(key.workspace_identity, key.memory_id, "patch")

    async def delete(self, belong_to: WorkspaceIdentity, memory_id: UUID) -> bool:
        """显式删除活跃记忆并留下删除记录；未命中同样失效可能残留的读取投影。"""
        key = WorkspaceMemoryKey(workspace_identity=belong_to, memory_id=memory_id)
        try:
            deleted = await self._records.delete_active(key)
            if deleted:
                await self._sync_after_commit(key)
            return deleted
        finally:
            await self._publish_change(belong_to, memory_id, "delete")

    async def archive(self, key: WorkspaceMemoryKey) -> None:
        """活跃记忆转为休眠、退出热检索；不存在或已休眠时抛 ``ValueError``。"""
        try:
            await self._records.archive(key)
            await self._sync_after_commit(key)
        finally:
            await self._publish_change(key.workspace_identity, key.memory_id, "delete")
        logger.info("记忆已归档为休眠: memory_id=%s", key.memory_id)

    async def revive(self, key: WorkspaceMemoryKey) -> None:
        """休眠记忆转回活跃、重新进入热检索；alias 已被占用时抛 ``MemoryAliasConflictError``。"""
        try:
            await self._records.revive(key)
            await self._sync_after_commit(key)
        finally:
            await self._publish_change(key.workspace_identity, key.memory_id, "upsert")
        logger.info("记忆已从休眠复活: memory_id=%s", key.memory_id)

    async def commit_merge(self, retained: MemoryAtom, absorbed_key: WorkspaceMemoryKey) -> None:
        """在一个事务内写回保留的记忆并删除被吸收的记忆（不留删除记录）。

        被吸收的记忆已不存在时抛 ``ValueError``，两者都不改变。
        """
        try:
            await self._records.commit_merge(retained, absorbed_key)
            await self._sync_after_commit(_key_of(retained))
            await self._sync_after_commit(absorbed_key)
        finally:
            await self._publish_change(retained.workspace_identity, retained.id, "upsert")
            await self._publish_change(
                absorbed_key.workspace_identity, absorbed_key.memory_id, "delete"
            )

    async def _publish_change(
        self,
        belong_to: WorkspaceIdentity,
        memory_id: UUID,
        operation: Literal["upsert", "patch", "delete"],
    ) -> None:
        """通过注入端口内联通知，等待失效完成后才结束提交调用。"""
        if self._change_publisher is None:
            return
        await self._change_publisher.publish_change(
            MemoryChangeEvent(belong_to=belong_to, memory_id=memory_id, operation=operation)
        )

    # ========== alias ==========

    async def list_alias_holders(
        self,
        workspace_identity: WorkspaceIdentity,
        alias: str,
        *,
        limit: int = _ALIAS_HOLDER_PROBE_LIMIT,
    ) -> list[UUID]:
        """返回 Workspace 内占用 ``alias`` 的活跃记忆 ID，不叠加 actor 读取策略。"""
        return await self._records.list_alias_holders(workspace_identity, alias, limit=limit)

    async def ensure_alias_available(self, memory: MemoryAtom) -> None:
        """校验 ``memory`` 的 alias 可以使用：不是话题句柄，也未被同 Workspace 的其他 Memory 占用。

        无 alias 的原子不参与唯一性约束；自身已持有该 alias（如保留原 alias
        的内容更新）视为可用。以 ``topic:`` 开头的 alias 会被读取当成话题句柄，
        不能使用。内容提交路径可在写版本 Artifact 之前调用本方法提前失败，避免
        冲突时留下孤立记录；``upsert`` 仍会再次校验。
        """
        alias = memory.index.alias
        if not alias:
            return
        if alias.startswith(TOPIC_HANDLE_PREFIX):
            raise MemoryAliasConflictError(
                "alias 以话题句柄的前缀开头",
                details={"alias": alias, "memory_id": str(memory.id), "reason": "alias_reserved"},
            )
        holders = await self.list_alias_holders(memory.workspace_identity, alias)
        others = [holder for holder in holders if holder != memory.id]
        if others:
            raise MemoryAliasConflictError(
                "alias 已被同一 Workspace 内的其他记忆占用",
                details={
                    "alias": alias,
                    "memory_id": str(memory.id),
                    "conflicting_memory_id": str(others[0]),
                    "reason": "alias_occupied",
                },
            )

    # ========== 读取 ==========

    async def get(
        self,
        belong_to: WorkspaceIdentity,
        memory_id: UUID,
        *,
        from_actor: ActorIdentity,
        enforce_actor_visibility: bool = True,
    ) -> MemoryAtom | None:
        atom = await self._records.get_active(
            WorkspaceMemoryKey(workspace_identity=belong_to, memory_id=memory_id)
        )
        if atom is None or not _readable(atom, belong_to, from_actor, enforce_actor_visibility):
            return None
        return atom

    async def get_by_alias(
        self,
        belong_to: WorkspaceIdentity,
        alias: str,
        *,
        from_actor: ActorIdentity,
        enforce_actor_visibility: bool = True,
    ) -> MemoryAtom | None:
        atom = await self._records.get_active_by_alias(belong_to, alias)
        if atom is None or not _readable(atom, belong_to, from_actor, enforce_actor_visibility):
            return None
        return atom

    async def get_by_key(self, key: WorkspaceMemoryKey) -> MemoryAtom | None:
        """内部可信路径按复合键读取活跃记忆：只按归属定位，不做 actor 可见性过滤。"""
        return await self._records.get_active(key)

    async def is_archived(self, key: WorkspaceMemoryKey) -> bool:
        """记忆是否已休眠（退出热检索）。"""
        return await self._records.is_dormant(key)

    async def search(
        self,
        belong_to: WorkspaceIdentity,
        query: str,
        top_k: int,
        filters: QueryFilters | None = None,
        mode: str = "dense",
        score_threshold: float = 0.0,
        *,
        from_actor: ActorIdentity,
        enforce_actor_visibility: bool = True,
    ) -> list[dict[str, Any]]:
        """语义检索，返回 ``{"memory", "score"}`` 列表，按分数降序。

        索引离线时以存储离线错误传播；索引重建中同样显式失败，不以空结果伪装“没有相关记忆”。
        索引滞后残留的已删除或已休眠的键在取回时自然丢弃。
        """
        if self._rebuilding:
            raise StorageOfflineError(
                "向量索引重建中",
                details={"operation": "search", "reason": "vector_index_rebuilding"},
            )
        hits = await self._index.search_keys(
            belong_to,
            query,
            top_k,
            filters or QueryFilters(),
            mode,
            score_threshold,
            from_actor=from_actor,
            enforce_actor_visibility=enforce_actor_visibility,
        )
        atoms = await self._records.get_active_many(belong_to, [memory_id for memory_id, _ in hits])
        # 索引预过滤不是授权事实；命中返回前仍以 canonical Memory 重验策略。
        return [
            {"memory": atoms[memory_id], "score": score}
            for memory_id, score in hits
            if memory_id in atoms
            and _readable(atoms[memory_id], belong_to, from_actor, enforce_actor_visibility)
        ]

    async def scroll(
        self,
        belong_to: WorkspaceIdentity,
        filters: QueryFilters | None = None,
        limit: int = 100,
        *,
        cursor: str | None = None,
        from_actor: ActorIdentity,
        enforce_actor_visibility: bool = True,
    ) -> tuple[list[MemoryAtom], str | None]:
        """按 memory_id 顺序读取一页活跃记忆，返回本页与下一页的游标（取完时为 None）。"""
        memories, next_cursor = await self._records.page_active(
            belong_to,
            filters=filters or QueryFilters(),
            reader=from_actor if enforce_actor_visibility else None,
            limit=limit,
            cursor=cursor,
        )
        readable = [
            memory
            for memory in memories
            if _readable(memory, belong_to, from_actor, enforce_actor_visibility)
        ]
        return readable, next_cursor

    async def count(
        self,
        belong_to: WorkspaceIdentity,
        filters: QueryFilters | None = None,
        *,
        from_actor: ActorIdentity,
        enforce_actor_visibility: bool = True,
    ) -> int:
        """按与 ``scroll`` 相同的归属、可见性与业务过滤条件计数。"""
        return await self._records.count_active(
            belong_to,
            filters=filters or QueryFilters(),
            reader=from_actor if enforce_actor_visibility else None,
        )

    async def list_all_for_maintenance(self, limit: int = 10000) -> list[MemoryAtom]:
        return await self._records.list_active(limit)

    async def check_health(self) -> list[StorageHealthComponent]:
        """记录系统与向量索引各一项；两者都是必需组件。"""
        return [await self._records.check_health(), await self._index.check_health()]

    # ========== 索引 ==========

    async def prepare_index(self) -> None:
        """启动时检查索引是否与当前嵌入模型一致；只做与记忆条数无关的检查。

        登记的模型与当前模型不同时删除并按当前维度重建索引；索引为空而记录系统中有活跃记忆时
        同样需要填满。两种情况都进入“索引重建中”，直到对账完成。
        """
        recorded = await self._records.get_meta(VECTOR_INDEX_MODEL_KEY)
        if recorded != self._index.model_id:
            logger.info(
                "嵌入模型与索引登记的不同，重建向量索引: recorded=%s, current=%s",
                recorded,
                self._index.model_id,
            )
            await self._index.recreate()
            self._rebuilding = True
        elif await self._index.count() == 0 and await self._records.has_active():
            logger.info("向量索引为空，从记录系统重建")
            self._rebuilding = True

    async def reconcile(self) -> None:
        """让索引与记录系统的当前状态一致；失败时原样抛出，“可能落后”标记保留。

        先批量比较：读出索引中全部点的签名与记录系统全部活跃记忆应有的签名，在锁外找出
        缺点、签名不同或多出的键；再只对这些键做单条同步。比较用的快照只用来挑出可能不一致
        的键，修正仍在锁内按当前行完成，快照过时不会写错。
        """
        stored = await self._index.stored_signatures()
        expected = {
            _key_of(memory): self._index.signature(memory)
            for memory in await self._records.list_active()
        }
        stale = [
            key for key in expected.keys() | stored.keys() if expected.get(key) != stored.get(key)
        ]
        for key in stale:
            await self._sync(key)
        self._index_may_lag = False
        if self._rebuilding:
            await self._records.set_meta(VECTOR_INDEX_MODEL_KEY, self._index.model_id)
            self._rebuilding = False
            logger.info("向量索引重建完成: memories=%d", len(expected))
        elif stale:
            logger.info("向量索引对账补齐: fixed=%d", len(stale))

    async def _sync(self, key: WorkspaceMemoryKey) -> None:
        """让一条记忆在索引中的点与记录系统的当前行一致；失败时原样抛出。"""
        async with self._index_lock:
            memory = await self._records.get_active(key)
            stored = await self._index.stored_signature(key)
            if memory is None:
                if stored is not None:
                    await self._index.delete(key)
                return
            expected = self._index.signature(memory)
            if stored is None or stored.vector_input_hash != expected.vector_input_hash:
                await self._index.write_with_vectors(memory, expected)
            elif stored.projection_hash != expected.projection_hash:
                await self._index.write_projection(memory, expected)

    async def _sync_after_commit(self, key: WorkspaceMemoryKey) -> None:
        """提交之后的单条同步：失败不影响已成立的真相，记告警并标记索引可能落后。"""
        try:
            await self._sync(key)
        except Exception as exc:
            # 索引是派生物：同步因任何原因失败都不能让已经提交的写入报错，原因与堆栈记入日志，
            # 由对账补齐。取消不在此列，照常传播。
            self._index_may_lag = True
            logger.warning(
                "向量索引同步失败，留待对账: reason=vector_index_sync_failed, memory_id=%s, "
                "error_class=%s",
                key.memory_id,
                type(exc).__name__,
                exc_info=True,
            )
            return
        if self._index_may_lag:
            await self.reconcile_quietly()

    async def reconcile_quietly(self) -> None:
        """对账一次；失败只记告警、保留“可能落后”标记，供后台与维护任务调用。"""
        try:
            await self.reconcile()
        except Exception as exc:
            self._index_may_lag = True
            logger.warning(
                "向量索引对账失败，下次再试: reason=vector_index_reconcile_failed, "
                "error_class=%s",
                type(exc).__name__,
                exc_info=True,
            )


def _key_of(memory: MemoryAtom) -> WorkspaceMemoryKey:
    return WorkspaceMemoryKey(workspace_identity=memory.workspace_identity, memory_id=memory.id)


def _apply_patch(atom: MemoryAtom, patch: Mapping[str, Any]) -> MemoryAtom:
    """把 patch 值赋到原子的副本上，由模型的赋值校验拒绝非法值。"""
    updated = atom.model_copy(deep=True)
    try:
        for path, value in patch.items():
            if path == "meta.access_policy":
                updated.meta.access_policy = value
            else:
                setattr(updated.meta.lifecycle, path.rsplit(".", 1)[-1], value)
    except ValidationError as exc:
        raise ValueError(f"patch_payload 值未通过领域校验: {exc}") from exc
    return updated


def _readable(
    memory: MemoryAtom,
    belong_to: WorkspaceIdentity,
    from_actor: ActorIdentity,
    enforce_actor_visibility: bool,
) -> bool:
    """Workspace ownership 硬边界 + actor 读取策略（中期存储唯一的授权重验点）。"""
    return memory_is_readable(
        memory,
        workspace_identity=belong_to,
        actor_identity=from_actor,
        enforce_actor_visibility=enforce_actor_visibility,
    )


__all__ = ["VECTOR_INDEX_MODEL_KEY", "MidTermMemoryStore"]
