"""Workspace 读取视图，持有本进程的读取缓存、写入意图登记与 Profile 读取器。"""

from __future__ import annotations

import logging
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from hivememory.workspace.cache.atom import AtomCache
from hivememory.workspace.cache.epoch import WorkspaceEpochs
from hivememory.workspace.intents import WriteIntentRegistry
from hivememory.workspace.resolution.backing import CanonicalReadBackend
from hivememory.workspace.resolution.guard import ColdReadGuard
from hivememory.workspace.resolution.memory import MemoryReader
from hivememory.workspace.resolution.profile import ProfileResolver

if TYPE_CHECKING:
    from hivememory.workspace.capability.backing import BusCanonicalReadBackend

logger = logging.getLogger(__name__)


class WorkspaceReadView:
    """workspace 的读取视图：写入意图登记、失效代次、原子缓存，以及记忆与 Profile 两个读取器。"""

    def __init__(
        self,
        *,
        backing: BusCanonicalReadBackend,
        memory_backend: CanonicalReadBackend | None = None,
        atom_capacity: int,
        intent_record_file: Path,
        intent_retention: timedelta,
        max_stale_retries: int = 2,
    ) -> None:
        self._epochs = WorkspaceEpochs()
        self._guard = ColdReadGuard(self._epochs, max_stale_retries=max_stale_retries)
        self._atom_cache = AtomCache(atom_capacity)
        self._intents = WriteIntentRegistry(
            record_file=intent_record_file, retention=intent_retention
        )
        self._memory = MemoryReader(
            cache=self._atom_cache,
            guard=self._guard,
            backing=memory_backend,
            intents=self._intents,
        )
        self._profiles = ProfileResolver(
            guard=self._guard,
            get_agent_profile=backing.get_agent_profile,
            list_agent_profiles=backing.list_agent_profiles,
        )

    @property
    def intents(self) -> WriteIntentRegistry:
        """写入意图的唯一状态登记，读取和重启恢复均使用同一份记录。"""
        return self._intents

    @property
    def memory(self) -> MemoryReader:
        """记忆读取器：canonical alias/UUID 读取、引用解析与语义检索协作预热。"""
        return self._memory

    @property
    def profiles(self) -> ProfileResolver:
        """Profile 读取器：解析可以执行的 Profile，列出 Workspace 中的 Profile。"""
        return self._profiles

    @property
    def is_closed(self) -> bool:
        return self._guard.is_closed

    def close(self) -> int:
        """停止新读，写盘写入意图登记并清理仅属于缓存的派生值，返回清理的原子条目数。

        在途冷读的结果仍交还原调用方但不再回填。重复关闭返回 0。
        """
        if self._guard.is_closed:
            return 0
        self._intents.save()
        self._guard.close()
        atoms = self._atom_cache.clear()
        logger.info("WorkspaceReadView 已关闭（清理 %s atoms）", atoms)
        return atoms


__all__ = ["WorkspaceReadView"]
