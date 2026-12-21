"""root Topic API：话题列表、单个话题的详情、沉淀并退役、删除，以及为一轮确定话题；每次调用在入口 root
授权一次。

确定话题服务于写入派发：任务进程按 Gateway 的决定确认已有话题，或在第一次写入时建立新话题；
外部 harness 的一轮没有任务进程，在方法内先查这一轮已有的归属，未知时才以 PASSIVE_MEMORY 路由。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.patchouli.contracts.topic_management import (
    TopicDeleteResult,
    TopicDetail,
    TopicSettleResult,
)
from hivememory.workspace.capability.root.passive_routing import (
    PassiveTurnRouting,
    route_passive_turn,
)

if TYPE_CHECKING:
    from hivememory.components.bus.global_bus import GlobalSystemBus
    from hivememory.core.access import WorkingActor
    from hivememory.core.models import TopicListItem, WorkspaceIdentity
    from hivememory.core.protocol.gateway import GatewayDecision
    from hivememory.workspace.authorization import WorkspaceOperationAuthorizer


class RootTopicService:
    """root 话题入口，生命周期结论沿用 Patchouli 的强类型公共结果。"""

    def __init__(
        self,
        global_bus: GlobalSystemBus,
        *,
        operation_authorizer: WorkspaceOperationAuthorizer,
        gateway_request_timeout_ms: int = 8000,
    ) -> None:
        self._global_bus = global_bus
        self._authorizer = operation_authorizer
        self._gateway_request_timeout_ms = gateway_request_timeout_ms

    async def list_active_topics(
        self,
        *,
        target_workspace: WorkspaceIdentity,
        actor: WorkingActor,
    ) -> tuple[TopicListItem, ...]:
        """列出话题池中的话题（root 管理读取）：概况、末轮节选、进展条数与末条正文。"""
        scope = self._authorizer.authorize_root(actor, target_workspace)
        return await self._global_bus.request(
            PatchouliRoutes.TOPIC_LIST_ACTIVE,
            identity_scope=scope,
        )

    async def get_topic_detail(
        self,
        *,
        target_workspace: WorkspaceIdentity,
        topic_id: str,
        actor: WorkingActor,
    ) -> TopicDetail:
        """读取单个话题的详情（root 管理读取）；不存在或不属于目标 Workspace 时由 Patchouli 报告
        ``ResourceNotFoundError``。可读详情不赋予指定路由、结算或丢弃的权限。"""
        scope = self._authorizer.authorize_root(actor, target_workspace)
        return await self._global_bus.request(
            PatchouliRoutes.TOPIC_GET_DETAIL,
            identity_scope=scope,
            topic_id=topic_id,
        )

    async def settle_and_retire_topic(
        self,
        *,
        target_workspace: WorkspaceIdentity,
        topic_id: str,
        actor: WorkingActor,
    ) -> TopicSettleResult:
        """沉淀并退役话题（root 授权），并原样返回 Patchouli 的业务结果。"""
        scope = self._authorizer.authorize_root(actor, target_workspace)
        return await self._global_bus.request(
            PatchouliRoutes.SETTLE_AND_RETIRE_TOPIC,
            identity_scope=scope,
            topic_id=topic_id,
        )

    async def delete_topic(
        self,
        *,
        target_workspace: WorkspaceIdentity,
        topic_id: str,
        actor: WorkingActor,
    ) -> TopicDeleteResult:
        """删除话题（root 授权），并原样返回 Patchouli 的删除结果。"""
        scope = self._authorizer.authorize_root(actor, target_workspace)
        return await self._global_bus.request(
            PatchouliRoutes.DELETE_TOPIC,
            identity_scope=scope,
            topic_id=topic_id,
        )

    async def determine_topic(
        self,
        *,
        target_workspace: WorkspaceIdentity,
        interaction_id: str,
        topic_source: GatewayDecision | PassiveTurnRouting,
        actor: WorkingActor,
        user_message: str = "",
    ) -> str:
        """以 root 授权为一轮确认或建立话题，返回真实话题标识；不检索。

        这一轮已有归属时沿用，不再按选择确认。外部交互（``PassiveTurnRouting``）先查这一轮的
        归属，已知时直接返回，未知时才以 PASSIVE_MEMORY 路由；按 Gateway 的决定时由调用方以
        ``user_message`` 给出这一轮的用户消息，作为新话题的初始请求。Gateway 与话题确认的异常
        原样传出。
        """
        scope = self._authorizer.authorize_root(actor, target_workspace)
        if isinstance(topic_source, PassiveTurnRouting):
            known = await self._global_bus.request(
                PatchouliRoutes.TOPIC_OF_INTERACTION,
                identity_scope=scope,
                interaction_id=interaction_id,
            )
            if known is not None:
                return known
            decision = await route_passive_turn(
                self._global_bus,
                scope,
                topic_source,
                request_timeout_ms=self._gateway_request_timeout_ms,
            )
            user_message = topic_source.message
        else:
            decision = topic_source
        return await self._global_bus.request(
            PatchouliRoutes.PREPARE_TOPIC,
            identity_scope=scope,
            interaction_id=interaction_id,
            target_topic_id=decision.target_topic_id,
            user_message=user_message,
        )


__all__ = ["RootTopicService"]
