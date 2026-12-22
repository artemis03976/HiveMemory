"""
MemoryLibrary — 记忆存储协调层（书库）

话题时间线和短期记忆由 Patchouli 运行时单独装配。
"""

from __future__ import annotations

import logging
from pathlib import Path

from hivememory.memory_library.agent_profiles import AgentProfileStore
from hivememory.memory_library.models import StorageHealthReport

logger = logging.getLogger(__name__)


class MemoryLibrary:
    """持有已装配的 Store，统一管理开闭与健康检查。"""

    def __init__(self, *, agent_profiles: AgentProfileStore | None = None) -> None:
        self.agent_profiles = agent_profiles
        logger.info("MemoryLibrary 初始化完成")

    async def open(self) -> None:
        """文件式 Profile 在实际读写时访问目录，开馆无须预读。"""
        return None

    async def close(self) -> None:
        """空书库和文件式 Profile 都没有常驻连接需要释放。"""
        return None

    async def check_storage_health(self) -> StorageHealthReport:
        return StorageHealthReport(components=())


def build_memory_library(*, agent_profiles_dir: Path | None = None) -> MemoryLibrary:
    if agent_profiles_dir is None:
        return MemoryLibrary()
    return MemoryLibrary(agent_profiles=AgentProfileStore(agent_profiles_dir))


__all__ = ["MemoryLibrary", "build_memory_library"]
