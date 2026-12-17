"""root 交互提交 API：授权后把一轮已发生的交互交给 Patchouli，并等待它写进话题时间线。

交互提交是系统级操作，Agent 不能拥有这项能力：执行者是保留的 ``system``，交互中的 Agent 作为
参与者写进交互本身。任务进程的结算与 Import Bus 的导入都经这里提交，方法入口 root 授权一次，提交
前的归属查询与话题路由都在方法内部完成。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from hivememory.core.models import Interaction
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.patchouli.contracts.interaction_submission import InteractionSubmitResult
from hivememory.workspace.capability.root.passive_routing import (
    PassiveTurnRouting,
    route_passive_turn,
)

if TYPE_CHECKING:
    from hivememory.components.bus.global_bus import GlobalSystemBus
    from hivememory.core.access import WorkingActor
    from hivememory.core.models import ActorIdentity, WorkspaceIdentity
    from hivememory.core.protocol.gateway import GatewayDecision
    from hivememory.core.protocol.models import InteractionPayload
    from hivememory.patchouli.contracts.interaction_submission import InteractionOrigin
    from hivememory.workspace.authorization import WorkspaceOperationAuthorizer


class RootInteractionService:
    """只向保留的 system actor 提供的交互提交入口；确认归属、写入与核对重交由 Patchouli 负责。"""

    def __init__(
        self,
        global_bus: GlobalSystemBus,
        *,
        operation_authorizer: WorkspaceOperationAuthorizer,
        gateway_request_timeout_ms: int,
    ) -> None:
        self._global_bus = global_bus
        self._authorizer = operation_authorizer
        self._gateway_request_timeout_ms = gateway_request_timeout_ms

    async def submit_interaction(
        self,
        *,
        target_workspace: WorkspaceIdentity,
        participant: ActorIdentity,
        payload: InteractionPayload,
        interaction_id: str,
        session_id: str,
        origin: InteractionOrigin,
        topic: str | GatewayDecision | PassiveTurnRouting,
        timeout_seconds: float | None = None,
        actor: WorkingActor,
    ) -> InteractionSubmitResult:
        """以 root 授权提交一轮已封口的交互并等待它写成，返回实际所在的话题与这次是否新增。

        授权之后，把交互标识、来源会话、参与者与封口载荷组合成一份不可变的交互。``topic`` 是这一轮
        还没有归属时的首次确认目标：已确认的真实话题、Gateway 的决定（目标为 ``NEW_TOPIC`` 时话题在
        写入时建立），或一轮待路由的外部交互。外部交互先查这一轮的归属，已知时不再路由；未知时
        才以 PASSIVE_MEMORY 路由。已知归属也提交完整的交互，由时间线核对是否原样重交。

        ``timeout_seconds`` 从交给话题线程时起算，为空时等到结束。Patchouli 的拒绝、冲突与存储故障
        以异常传出，Gateway 的异常原样传出，都可用同一标识与同一交互重发。
        """
        scope = self._authorizer.authorize_root(actor, target_workspace)
        interaction = Interaction(
            interaction_id=interaction_id,
            session_id=session_id,
            identity=participant,
            model_used=payload.model_used,
            outcome=payload.outcome,
            turn_events=tuple(payload.turn_events),
            used_attachments=tuple(payload.used_attachments),
        )
        if isinstance(topic, PassiveTurnRouting):
            known = await self._global_bus.request(
                PatchouliRoutes.TOPIC_OF_INTERACTION,
                identity_scope=scope,
                interaction_id=interaction_id,
            )
            if known is not None:
                target = known
            else:
                decision = await route_passive_turn(
                    self._global_bus,
                    scope,
                    topic,
                    request_timeout_ms=self._gateway_request_timeout_ms,
                )
                target = decision.target_topic_id
        elif isinstance(topic, str):
            target = topic
        else:
            target = topic.target_topic_id
        return await self._global_bus.request(
            PatchouliRoutes.INTERACTION_SUBMIT,
            identity_scope=scope,
            interaction=interaction,
            target_topic_id=target,
            origin=origin,
            timeout_seconds=timeout_seconds,
        )


__all__ = ["RootInteractionService"]
