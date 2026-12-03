"""root Topic API：话题列表、沉淀并退役、删除，以及为一轮确定话题；每次调用在入口 root 授权一次。

确定话题服务于写入派发：任务进程按 Gateway 的决定确认已有话题，或在第一次写入时建立新话题；
外部 harness 的一轮没有任务进程，在方法内以 PASSIVE_MEMORY 路由。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, overload

from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.patchouli.contracts.topic_management import (
    TopicDeleteResult,
    TopicSettleResult,
)
from hivememory.workspace.capability.root.passive_routing import (
    PassiveTurnRouting,
    route_passive_turn,
)

if TYPE_CHECKING:
    from hivememory.components.bus.global_bus import GlobalSystemBus
    from hivememory.core.access import WorkingActor
    from hivememory.core.models import TopicSnapshot, WorkspaceIdentity
    from hivememory.core.protocol.gateway import GatewayDecision
    from hivememory.workspace.authorization import WorkspaceOperationAuthorizer

_NEW_TOPIC = "NEW_TOPIC"


@dataclass(frozen=True)
class DeterminedTopic:
    """为一轮确定的话题：真实话题标识，以及它是否为这一轮新建。"""

    topic_id: str
    is_new: bool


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
    ) -> tuple[TopicSnapshot, ...]:
        """列出活跃 Topic 快照（root 管理读取）。"""
        scope = self._authorizer.authorize_root(actor, target_workspace)
        return await self._global_bus.request(
            PatchouliRoutes.TOPIC_LIST_ACTIVE,
            identity_scope=scope,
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

    @overload
    async def determine_topic(
        self,
        *,
        target_workspace: WorkspaceIdentity,
        interaction_id: str,
        topic_source: GatewayDecision,
        user_message: str,
        actor: WorkingActor,
    ) -> DeterminedTopic: ...

    @overload
    async def determine_topic(
        self,
        *,
        target_workspace: WorkspaceIdentity,
        interaction_id: str,
        topic_source: PassiveTurnRouting,
        actor: WorkingActor,
    ) -> DeterminedTopic | None: ...

    async def determine_topic(
        self,
        *,
        target_workspace: WorkspaceIdentity,
        interaction_id: str,
        topic_source: GatewayDecision | PassiveTurnRouting,
        actor: WorkingActor,
        user_message: str = "",
    ) -> DeterminedTopic | None:
        """以 root 授权为一轮确认或建立话题，返回真实话题；不检索。

        外部交互（``PassiveTurnRouting``）先查这一轮的进度：已应用的返回它实际所在的话题；
        仍在应用的返回 ``None``，这时重新路由会让写入与这一轮落在不同的话题；否则以
        PASSIVE_MEMORY 路由。

        已有话题确认存在并刷新驻留；``NEW_TOPIC`` 时建立（池满时先退役最久没用的话题），
        以这一轮的用户消息作摘要：外部交互取它的 ``message``，按 Gateway 的决定时由调用方
        以 ``user_message`` 给出。Gateway 与话题准备的异常原样传出。
        """
        scope = self._authorizer.authorize_root(actor, target_workspace)
        if isinstance(topic_source, PassiveTurnRouting):
            status = await self._global_bus.request(
                PatchouliRoutes.INTERACTION_STATUS,
                identity_scope=scope,
                interaction_id=interaction_id,
            )
            # 只有已应用的轮次带实际所在的话题。
            if status is not None and status.topic_id is not None:
                return DeterminedTopic(topic_id=status.topic_id, is_new=False)
            if status is not None and status.state == "pending":
                return None
            decision = await route_passive_turn(
                self._global_bus,
                scope,
                topic_source,
                request_timeout_ms=self._gateway_request_timeout_ms,
            )
            user_message = topic_source.message
        else:
            decision = topic_source
        is_new = decision.target_topic_id == _NEW_TOPIC
        topic_id = await self._global_bus.request(
            PatchouliRoutes.PREPARE_TOPIC,
            identity_scope=scope,
            target_topic_id=decision.target_topic_id,
            user_message=user_message,
        )
        return DeterminedTopic(topic_id=topic_id, is_new=is_new)


__all__ = ["DeterminedTopic", "RootTopicService"]
