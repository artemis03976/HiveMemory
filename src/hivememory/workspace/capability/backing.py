"""通过公开总线读取实际装配的 Agent Profile。"""

from __future__ import annotations

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.core.contracts.route import Route
from hivememory.core.errors import ResourceUnavailableError
from hivememory.core.models import (
    AgentProfile,
    StoredAgentProfile,
)
from hivememory.patchouli.contracts import PatchouliRoutes


class BusCanonicalReadBackend:
    """基于 ``GlobalSystemBus`` 的 Patchouli 读取 backing：目前只有 Profile 有提供方。"""

    def __init__(self, global_bus: GlobalSystemBus) -> None:
        self._bus = global_bus

    async def get_agent_profile(self, agent_alias: str | None) -> AgentProfile:
        return await self._request(PatchouliRoutes.GET_AGENT_PROFILE, agent_alias)

    async def list_agent_profiles(self) -> list[StoredAgentProfile]:
        return await self._request(PatchouliRoutes.AGENT_PROFILE_LIST)

    async def _request[**P, R](self, route: Route[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
        """请求 backing 路由；路由未挂载即库不可达，显式失败。"""
        if route not in self._bus.list_routes():
            raise ResourceUnavailableError(
                "Patchouli backing 路由不可达",
                details={"reason": "backing_unreachable", "route": route},
            )
        return await self._bus.request(route, *args, **kwargs)


__all__ = ["BusCanonicalReadBackend"]
