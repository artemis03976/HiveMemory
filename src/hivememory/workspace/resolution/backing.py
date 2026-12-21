"""resolver 的 L2 冷读端口：Patchouli backing 读取契约。

resolver 只依赖本协议，不导入总线、System 路由常量或 Patchouli 实现；基于
``GlobalSystemBus`` 的实现位于 ``workspace.capability.backing``（可依赖
``components`` 的子包），由组合根注入。冷读取经跨越记忆库边界的公共 backing 路由，库侧资源
归属与 policy 校验独立成立，构成纵深防御。

``scope`` 是授权点（actor API 的操作授权或任务进程的 root 授权）组装的可信
坐标；resolver 与 backing 位于授权点以下，不接收工作 actor。
"""

from __future__ import annotations

from typing import Protocol
from uuid import UUID

from hivememory.core.models import (
    AgentProfile,
    IdentityScope,
    MemoryAtom,
    StoredAgentProfile,
    TopicReading,
    TopicReadTarget,
)
from hivememory.core.protocol.models import RetrievalRequest


class CanonicalReadBackend(Protocol):
    """Patchouli canonical/Profile/话题读取的 backing 端口。

    不可达或路由缺失时抛出 ``ResourceUnavailableError``；存储错误按原结构化
    错误传播；未知与不可见资源同样返回 ``None`` 或不出现在列表中，不泄露资源是否存在。
    """

    async def read(
        self,
        memory_id: UUID,
        *,
        scope: IdentityScope,
    ) -> MemoryAtom | None:
        """Actor-visible 的 UUID 点读。"""
        ...

    async def retrieve_by_aliases(
        self,
        aliases: list[str],
        *,
        scope: IdentityScope,
    ) -> list[MemoryAtom]:
        """按 alias 批量读取实际可读的完整原子。"""
        ...

    async def retrieve(
        self,
        request: RetrievalRequest,
    ) -> list[MemoryAtom]:
        """语义检索，按领域排序返回完整原子列表。"""
        ...

    async def read_topic_history(
        self, target: TopicReadTarget, *, scope: IdentityScope
    ) -> TopicReading | None:
        """按读取目标取 scope 的 Workspace 中一个话题的历史，话题池外的同样可读；不存在或越域时
        为 ``None``。指定的轮次或事件不在话题中时交回概况、不带材料。"""
        ...

    async def get_agent_profile(self, agent_alias: str | None) -> AgentProfile:
        """解析可以执行的 Profile；缺失、文件不合格与已停用都显式失败。

        Profile 是全局的，不接收 scope：调用方在调用之前完成授权。
        """
        ...

    async def list_agent_profiles(self) -> list[StoredAgentProfile]:
        """列出全部合格的 Profile，含停用的。"""
        ...


__all__ = ["CanonicalReadBackend"]
