"""Patchouli 生命周期使魔。

承接记忆生命力刷新、强化事件、定期整理与复活入口。
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from time import monotonic
from typing import TYPE_CHECKING, Any
from uuid import UUID

from hivememory.core.models import (
    MemoryAtom,
    WorkspaceIdentity,
    WorkspaceMemoryKey,
)
from hivememory.utils.uuid import normalize_uuid

if TYPE_CHECKING:
    from hivememory.engines.lifecycle.engine import MemoryLifecycleEngine
    from hivememory.memory_library.mid_term.store import MidTermMemoryStore

logger = logging.getLogger(__name__)


class LifecycleFamiliar:
    """生命周期业务门面。"""

    def __init__(
        self,
        *,
        lifecycle_engine: MemoryLifecycleEngine,
        mid_term: MidTermMemoryStore,
    ) -> None:
        self.lifecycle_engine = lifecycle_engine
        self._mid_term = mid_term
        logger.info("LifecycleFamiliar 初始化完成")

    async def run_gardening_once(self) -> dict[str, Any]:
        """执行一次生命周期垃圾回收，供全局调度器调用。

        回收前先对账一次向量索引，补齐运行期索引同步失败留下的差异；对账失败只记告警，
        不影响回收。回收自身的失败不在这里捕获：异常交给调度器，由它发出失败事件并记录堆栈。
        """
        start = monotonic()
        await self._mid_term.reconcile_quietly()
        archived = await self.lifecycle_engine.run_garbage_collection(force=False)
        return {
            "archived_count": int(archived or 0),
            "duration_ms": (monotonic() - start) * 1000,
        }

    async def refresh_memory_vitality(
        self,
        memories: Iterable[MemoryAtom],
        persist: bool = False,
    ) -> list[tuple[UUID, float]]:
        """批量刷新记忆生命力。"""
        return await self.lifecycle_engine.refresh_vitality_batch(memories, persist=persist)

    async def record_hit(
        self,
        memory_id: UUID | str,
        *,
        belong_to: WorkspaceIdentity,
        source: str = "system",
    ) -> Any:
        """记录一次命中事件。"""
        return await self.lifecycle_engine.record_hit(
            belong_to,
            normalize_uuid(memory_id),
            source=source,
        )

    async def record_citation(
        self,
        memory_id: UUID | str,
        *,
        belong_to: WorkspaceIdentity,
        source: str = "system",
    ) -> Any:
        """记录一次引用事件。"""
        return await self.lifecycle_engine.record_citation(
            belong_to,
            normalize_uuid(memory_id),
            source=source,
        )

    async def record_feedback(
        self,
        memory_id: UUID | str,
        *,
        belong_to: WorkspaceIdentity,
        positive: bool,
        source: str = "user",
    ) -> Any:
        """记录用户反馈事件。"""
        return await self.lifecycle_engine.record_feedback(
            belong_to,
            normalize_uuid(memory_id),
            positive=positive,
            source=source,
        )

    async def revive_memory(
        self,
        memory_id: UUID | str,
        *,
        belong_to: WorkspaceIdentity,
    ) -> None:
        """让指定 Workspace 内休眠的中期记忆重新可见。"""
        key = WorkspaceMemoryKey(
            workspace_identity=belong_to,
            memory_id=normalize_uuid(memory_id),
        )
        await self._mid_term.revive(key)


__all__ = ["LifecycleFamiliar"]
