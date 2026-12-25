"""TopicPublicApi：话题公开路由的处理者。"""

from __future__ import annotations

from hivememory.components.bus.async_bus import AsyncSystemBus
from hivememory.core.constants import SYSTEM_AGENT_ID
from hivememory.core.errors import OperationDeniedError
from hivememory.core.models import IdentityScope, Interaction
from hivememory.patchouli.contracts.interaction_submission import InteractionReceipt
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes


class TopicPublicApi:
    """核对操作身份，只把归属交给使魔；授权范围到此为止，不进入使魔与存储。"""

    def __init__(self, local_bus: AsyncSystemBus) -> None:
        self._local_bus = local_bus

    async def receive_interaction(
        self, *, identity_scope: IdentityScope, requested_topic_id: str, interaction: Interaction
    ) -> InteractionReceipt:
        """接收一轮已封口的交互。

        交互归入操作所在的 Workspace；其中的参与者只是这一轮的资料，不用来判断权限。
        """
        _require_system_operation(identity_scope)
        return await self._local_bus.request(
            PatchouliLocalRoutes.TOPIC_RECEIVE,
            belong_to=identity_scope.workspace_identity,
            requested_topic_id=requested_topic_id,
            interaction=interaction,
        )


def _require_system_operation(scope: IdentityScope) -> None:
    """接收交互是系统级操作：执行者必须是目标 Workspace 所有者名下保留的 ``system``。"""
    actor = scope.actor_identity
    if (actor.user_id, actor.agent_id) != (
        scope.workspace_identity.owner_user_id,
        SYSTEM_AGENT_ID,
    ):
        raise OperationDeniedError(details={"reason": "root_required"})


__all__ = ["TopicPublicApi"]
