"""MidTermMemoryStore：书库交给使用方的中期库。

正式记录由内部的 ``SQLiteMemoryRecords`` 保存，这里只决定交给谁、何时同步与怎样回取。读取都限定
在给出的 Workspace 内，读取策略在交付时按本次读者判断一次，不可见与不存在同样不交付。

装配了检索索引时，索引只是记录的派生物。每次写入在事务提交之后同步受影响的点，调用方等同步完成或
明确失败才返回；同步失败不改变已经提交的记录，只让索引在下一次盘点之前不再交付语义搜索。开馆时按
全部记录盘点一次。搜索的命中只用来定位，交付前按当前记录与本次读者重新判断。
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Callable, Mapping
from datetime import datetime
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

from hivememory.core.errors import StorageOfflineError
from hivememory.core.memory_access import access_policy_permits
from hivememory.core.models import (
    ActorIdentity,
    IndexLayer,
    MemoryAtom,
    MetaData,
    WorkspaceIdentity,
)
from hivememory.core.models.query import QueryFilters
from hivememory.memory_library.mid_term.records import MemoryRow, SQLiteMemoryRecords
from hivememory.utils.time import utc_now

if TYPE_CHECKING:
    from hivememory.memory_library.mid_term.index import QdrantIndex, SearchMode

logger = logging.getLogger(__name__)

# 开馆时只隔离检索索引的已知故障，其余的存储失败照常抛出。
_INDEX_RESOURCES = frozenset({"qdrant", "embedding"})


class MidTermMemoryStore:
    """正式记忆的读取、创建、修订、局部更新、删除与合并，装配了索引时还有语义搜索与盘点。"""

    def __init__(
        self,
        db_path: str | Path,
        *,
        index: QdrantIndex | None = None,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._records = SQLiteMemoryRecords(db_path, clock=clock)
        self._index = index
        # 修改索引的过程依次进行，等待者按提交顺序同步，前一次不会覆盖后一次。
        self._index_lock = asyncio.Lock()
        # 每次盘点成功换一个新的标记，索引失效时为 None。搜索在召回前后比较同一个标记，
        # 召回期间失效过的结果不交付，即使之后又盘点成功。
        self._ready: object | None = None

    # ---- 打开与关闭 ----

    async def open(self) -> None:
        """打开记录库，装配了索引时再盘点一次。

        认不出的数据库拒绝打开。索引不可用时记录照常可以读写，语义搜索报告不可用；其余失败照常
        抛出，由书库闭馆收回已经取得的资源。
        """
        self._records.open()
        if self._index is None:
            return
        self._index.open()
        try:
            await self.reconcile()
        except StorageOfflineError as error:
            if error.details.get("resource") not in _INDEX_RESOURCES:
                raise
            _report_index_lag(error)

    async def close(self) -> None:
        """释放索引与记录库的资源；没有打开或已经关闭时直接返回。"""
        self._ready = None
        try:
            if self._index is not None:
                await self._index.close()
        finally:
            self._records.close()

    # ---- 读取 ----

    def get(
        self, workspace: WorkspaceIdentity, key: UUID | str, *, actor: ActorIdentity
    ) -> MemoryAtom | None:
        """按标识或正式别名取得一条记忆；没有或这位读者不可见时返回 ``None``。"""
        return _visible(self._records.find(workspace, key), actor)

    def list_memories(
        self,
        workspace: WorkspaceIdentity,
        filters: QueryFilters,
        *,
        actor: ActorIdentity,
        after: UUID | None,
        limit: int,
    ) -> tuple[list[MemoryAtom], UUID | None]:
        """按标识的顺序取得一页这位读者可见的记忆，以及下一页从哪个标识之后开始。

        下一页的位置是本页最后一条的标识，取完时为 ``None``。只支持按类型、排除类型与最低置信度
        过滤，其余条件以 ``ValueError`` 拒绝。两次调用之间有写入时不承诺同一份快照。
        """
        _require_listing_filters(filters)
        if limit < 1:
            raise ValueError("page size must be positive")
        rows = self._records.matching(workspace, filters, after=after)
        visible = (atom for row in rows if (atom := _visible(row, actor)) is not None)
        # 只为判断是否还有下一页多看一条。
        found = list(islice(visible, limit + 1))
        page = found[:limit]
        return page, page[-1].id if len(found) > limit else None

    def count(
        self, workspace: WorkspaceIdentity, filters: QueryFilters, *, actor: ActorIdentity
    ) -> int:
        """与 ``list_memories`` 同样条件下这位读者可见的记忆有几条；只读取读取策略。"""
        _require_listing_filters(filters)
        return sum(
            access_policy_permits(policy, actor)
            for policy in self._records.policies(workspace, filters)
        )

    # ---- 写入 ----

    async def create(self, workspace: WorkspaceIdentity, atom: MemoryAtom) -> MemoryAtom:
        """保存一条新记忆，返回写下的值。

        原子必须属于 ``workspace``，内容版本为 1。标识已被使用时以 ``ValueError`` 拒绝，正式别名被
        同一 Workspace 的其他记忆占用或使用保留前缀时以 ``MemoryAliasConflictError`` 拒绝，都不写入。
        """
        saved = self._records.insert(workspace, atom)
        await self._sync(add=saved)
        return saved

    async def revise(
        self, workspace: WorkspaceIdentity, base: MemoryAtom, *, index: IndexLayer, content: str
    ) -> MemoryAtom:
        """以新的索引内容与正文修订 ``base`` 指向的记忆，返回写下的值。

        ``base`` 只提供此前读到的标识与内容版本。当前记录的内容版本已经不同时以
        ``MemoryUpdateBaseChangedError`` 拒绝；只改过读取策略等其他字段时照常修订并保留它们。内容
        相同就原样返回、不推进版本。
        """
        saved, changed = self._records.replace_content(workspace, base, index, content)
        if changed:
            await self._sync(update=saved)
        return saved

    async def patch_payload(
        self, workspace: WorkspaceIdentity, memory_id: UUID, changes: Mapping[str, Any]
    ) -> MemoryAtom:
        """替换一条记忆的生命周期动态字段或读取策略，返回写下的值。

        ``changes`` 是字段路径到完整替换值的映射。空的更新、不允许的路径或不合规的值以
        ``ValueError`` 拒绝；不推进内容版本，也不改正文、别名或身份。
        """
        before, saved = self._records.patch(workspace, memory_id, changes)
        await self._sync(update=saved, before_patch=before)
        return saved

    async def delete(self, workspace: WorkspaceIdentity, memory_id: UUID) -> bool:
        """手动删除一条记忆，同时留下删除记录；没有这条记忆时返回 ``False``。"""
        if not self._records.remove_manually(workspace, memory_id):
            return False
        await self._sync(remove=memory_id)
        return True

    async def commit_merge(
        self,
        workspace: WorkspaceIdentity,
        keep: MemoryAtom,
        drop: MemoryAtom,
        *,
        index: IndexLayer,
        content: str,
    ) -> MemoryAtom:
        """把 ``drop`` 并入 ``keep``：删除被吸收的一条，按给出的内容修订保留的一条，同一事务提交。

        被吸收的一条已不存在时以 ``MemoryMergeAbortedError``（``memory_missing``）拒绝，内容版本已变
        时为 ``version_changed``。保留的一条按 ``revise`` 的条件核对并以同样的错误拒绝。任一不满足时
        两条都不变。被吸收的一条不留删除记录，保留的一条可以接过它的正式别名。
        """
        saved, changed = self._records.replace_content(workspace, keep, index, content, absorb=drop)
        await self._sync(remove=drop.id, update=saved if changed else None)
        return saved

    # ---- 检索索引 ----

    async def search(
        self,
        workspace: WorkspaceIdentity,
        query: str,
        filters: QueryFilters,
        *,
        actor: ActorIdentity,
        mode: SearchMode,
        limit: int,
    ) -> list[tuple[MemoryAtom, float]]:
        """语义搜索，按分数从高到低返回这位读者可见的记忆与分数。

        支持按类型、排除类型、最低置信度与来源 Agent 过滤，其余条件以 ``ValueError`` 拒绝。没有装配
        索引、索引离线、尚未盘点完成，或召回期间索引失效过时，报告 ``StorageOfflineError``，不以空
        结果代替。
        """
        if filters.tags or filters.time_range is not None:
            raise ValueError(
                "memory search filters only by type, excluded types, confidence and source"
            )
        if limit < 1:
            raise ValueError("search limit must be positive")
        index, ready = self._index, self._ready
        if index is None or ready is None:
            raise StorageOfflineError(details={"resource": "mid_term_index", "reason": "not_ready"})
        # 召回与回取用同一份条件，召回期间调用方改动它的对象不影响回取。
        filters = filters.model_copy(deep=True)
        hits = await index.search_keys(
            workspace, query, filters, actor=actor, mode=mode, limit=limit
        )
        if self._ready is not ready:
            raise StorageOfflineError(details={"resource": "mid_term_index", "reason": "not_ready"})
        if not hits:
            return []
        # 索引可能落后于记录：按当前行核对筛选列，再按本次读者判断，已删除或已撤权的命中落空。
        # 来源不随修订与局部更新改变，索引里的来源条件就是当前事实，这里不再核对。
        found: dict[UUID, MemoryAtom] = {}
        for row in self._records.matching(workspace, filters, ids=[key for key, _ in hits]):
            atom = _visible(row, actor)
            if atom is not None:
                found[atom.id] = atom
        return [(found[key], score) for key, score in hits if key in found]

    async def reconcile(self) -> None:
        """按全部记录对齐索引：补上缺失与过期的点，删掉没有记录的点，成功后才交付语义搜索。

        集合还没有被本库认领时，只在它不存在时新建并认领；已经存在的集合不接管，报告不可用。
        要在没有在途写入时调用。
        """
        index = self._index
        if index is None:
            raise StorageOfflineError(
                details={"resource": "mid_term_index", "reason": "not_assembled"}
            )
        async with self._index_lock:
            self._ready = None
            binding = self._records.binding_for(index.target)
            first = binding is None
            if binding is None:
                await index.require_new()
                # 先记下认领再建集合：建集合失败时，下次按同一认领新建，不会留下认领不了的集合。
                binding = uuid.uuid4().hex
                self._records.save_binding(index.target, binding)
            await index.align_all(binding, self._records.scan(), first=first)
            self._ready = object()

    async def _sync(
        self,
        *,
        add: MemoryAtom | None = None,
        update: MemoryAtom | None = None,
        remove: UUID | None = None,
        before_patch: MetaData | None = None,
    ) -> None:
        """在事务提交之后同步受影响的点；索引没有就绪时等下一次盘点。"""
        index = self._index
        if index is None:
            return
        try:
            if (
                before_patch is not None
                and update is not None
                and not index.affects_projection(before_patch, update.meta)
            ):
                # 只改了不进投影的字段：不等索引锁，也不访问外部服务。
                return
            async with self._index_lock:
                if self._ready is None:
                    # 前一次可能刚失败，交给盘点补齐。
                    return
                if remove is not None:
                    await index.delete(remove)
                if add is not None:
                    await index.add(add)
                if update is not None:
                    await index.update(update)
        except StorageOfflineError as error:
            self._ready = None
            _report_index_lag(error)
        except BaseException:
            # 中断或意外失败之后点的状态不明，等盘点按记录补齐。
            self._ready = None
            raise


def _visible(row: MemoryRow | None, actor: ActorIdentity) -> MemoryAtom | None:
    """按这一行当前的读取策略决定是否交给这位读者，只解码交付的那一行。"""
    if row is not None and access_policy_permits(row.policy, actor):
        return row.atom()
    return None


def _require_listing_filters(filters: QueryFilters) -> None:
    if filters.source_agent_id is not None or filters.tags or filters.time_range is not None:
        raise ValueError("memory listing filters only by type, excluded types and confidence")


def _report_index_lag(error: StorageOfflineError) -> None:
    logger.warning(
        "中期检索索引不可用，等待盘点: reason=%s, operation=%s, resource=%s, error_class=%s",
        error.details.get("reason"),
        error.details.get("operation"),
        error.details.get("resource"),
        type(error.__cause__ or error).__name__,
    )


__all__ = ["MidTermMemoryStore"]
