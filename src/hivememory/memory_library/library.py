"""
MemoryLibrary — 记忆存储协调层（书库）

持有 ShortTermMemoryStore 与 MidTermMemoryStore；ArtifactStore 与 AgentProfileStore 也由它
持有，但不参与记忆的状态转移。

状态转移：
    短期 → 中期：由 Topic 结算触发的记忆生成驱动，Library 提供两端读写能力
    中期 活跃 → 休眠：MemoryLibrary.archive()  （记录系统内切换状态，退出热检索）
    中期 休眠 → 活跃：MemoryLibrary.revive()   （记录系统内切换状态，重新进入热检索）
"""

from __future__ import annotations

import logging
from uuid import UUID

from hivememory.core.models import WorkspaceIdentity, WorkspaceMemoryKey
from hivememory.memory_library.agent_profiles import AgentProfileStore
from hivememory.memory_library.artifacts.store import ArtifactStore
from hivememory.memory_library.mid_term.store import MidTermMemoryStore
from hivememory.memory_library.models import StorageHealthComponent, StorageHealthReport
from hivememory.memory_library.short_term.store import ShortTermMemoryStore

logger = logging.getLogger(__name__)


class MemoryLibrary:
    """
    记忆书库。

    图书馆隐喻:
        short_term  — 工作台（活跃话题的日志）
        mid_term    — 主书库（记录系统为真相，向量索引供检索；低活跃记忆在库中休眠）
        agent_profiles — 人偶图纸柜（每个 Agent Profile 一个文件，不是记忆）
    """

    def __init__(
        self,
        short_term: ShortTermMemoryStore,
        mid_term: MidTermMemoryStore,
        agent_profiles: AgentProfileStore,
        artifact_store: ArtifactStore | None = None,
    ) -> None:
        self.short_term = short_term
        self.mid_term = mid_term
        self.agent_profiles = agent_profiles
        self.artifact_store = artifact_store
        logger.info("MemoryLibrary 初始化完成")

    async def archive(self, key: WorkspaceMemoryKey) -> None:
        """低活跃记忆转为休眠、退出热检索；不存在或已休眠时抛 ``ValueError``。"""
        await self.mid_term.archive(key)
        logger.info("记忆已归档为休眠: memory_id=%s", key.memory_id)

    async def revive(
        self,
        belong_to: WorkspaceIdentity,
        memory_id: UUID,
    ) -> None:
        """休眠记忆转回活跃、重新进入热检索。"""
        key = WorkspaceMemoryKey(workspace_identity=belong_to, memory_id=memory_id)
        await self.mid_term.revive(key)
        logger.info("记忆已从休眠复活: memory_id=%s", memory_id)

    async def is_archived(self, key: WorkspaceMemoryKey) -> bool:
        """记忆是否已休眠。"""
        return await self.mid_term.is_archived(key)

    async def delete(
        self,
        belong_to: WorkspaceIdentity,
        memory_id: UUID,
    ) -> bool:
        """显式删除中期记忆（供公共路由绑定）。"""
        return await self.mid_term.delete(belong_to, memory_id)

    async def check_storage_health(self) -> StorageHealthReport:
        """返回完整记忆存储系统的健康报告。"""
        components = [
            await self.short_term.check_health(),
            *await self.mid_term.check_health(),
        ]
        if self.artifact_store is None:
            components.append(
                StorageHealthComponent(
                    name="artifact",
                    healthy=True,
                    required=False,
                    detail="disabled",
                )
            )
        else:
            components.append(await self.artifact_store.check_health())
        return StorageHealthReport(components=tuple(components))


__all__ = ["MemoryLibrary"]
