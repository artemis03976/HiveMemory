"""导入时认证参与者所在工作区的系统身份。"""

from __future__ import annotations

from hivememory.core.access import CallerPrincipal, WorkingActor
from hivememory.core.constants import SYSTEM_AGENT_ID
from hivememory.core.models import ActorIdentity
from hivememory.workspace.authentication import ActorAuthenticationGateway


class ImportBusService:
    """只负责系统认证，不代替工作区授权。"""

    def __init__(
        self,
        *,
        access_gateway: ActorAuthenticationGateway,
        system_principal: CallerPrincipal,
        system_adapter: str,
    ) -> None:
        self._access_gateway = access_gateway
        self._system_principal = system_principal
        self._system_adapter = system_adapter

    async def _authenticate_system(self, actor: WorkingActor) -> WorkingActor:
        """以系统自身的 principal 认证参与者驻留 Workspace 的 ``system``。

        系统自身的 principal 未登记时以 ``unknown_principal`` 拒绝。
        """
        return await self._access_gateway.authenticate(
            adapter=self._system_adapter,
            principal=self._system_principal,
            credential=None,
            actor=ActorIdentity(user_id=actor.actor.user_id, agent_id=SYSTEM_AGENT_ID),
            workspace=actor.workspace,
        )


__all__ = ["ImportBusService"]
