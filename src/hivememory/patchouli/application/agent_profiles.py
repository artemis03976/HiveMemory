"""AgentProfilePublicApi：Agent Profile 公开路由的处理者。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hivememory.components.bus.async_bus import AsyncSystemBus
from hivememory.core.models import AgentProfile, StoredAgentProfile
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes


class AgentProfilePublicApi:
    """把公开请求经局部总线交给使魔。

    图纸全局共用，这里不接收身份或 Workspace；授权由调用方在请求之前完成。
    """

    def __init__(self, local_bus: AsyncSystemBus) -> None:
        self._local_bus = local_bus

    async def create_agent_profile(
        self, agent_id: str, fields: Mapping[str, Any]
    ) -> StoredAgentProfile:
        """新建图纸，返回保存的图纸与保存时间。"""
        return await self._local_bus.request(
            PatchouliLocalRoutes.AGENT_PROFILE_CREATE, agent_id, fields
        )

    async def get_agent_profile(self, agent_alias: str | None) -> AgentProfile:
        """按别名解析可以执行的图纸，不交付保存时间。"""
        return await self._local_bus.request(
            PatchouliLocalRoutes.AGENT_PROFILE_RESOLVE, agent_alias
        )


__all__ = ["AgentProfilePublicApi"]
