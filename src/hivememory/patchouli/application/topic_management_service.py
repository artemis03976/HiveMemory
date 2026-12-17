from __future__ import annotations

from typing import TYPE_CHECKING

from hivememory.core.models import (
    IdentityScope,
    TopicRecentInteractions,
    TopicSnapshot,
    require_identity_scope,
)
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.contracts.topic_management import (
    TopicDeleteResult,
    TopicSettleResult,
)

if TYPE_CHECKING:
    from hivememory.patchouli.runtime.bus import PatchouliBus


class TopicManagementService:
    """Patchouli 对外提供的 Topic 管理应用服务。

    管理列表与生命周期变更由 workspace root API 授权；进程读取话题
    时由系统以 root 授权。本层是授权点以下的资源 owner，只接收授权点组装的
    ``IdentityScope``，不接收工作 actor。Topic 可见性仍由领域实现强制。

    ``prepare_topic`` 为一轮确认或建立话题，由 root API 为任务进程的写入与
    Import Bus 的写入时确定话题调用，不属于 Actor 行为目录。
    """

    def __init__(self, *, bus: PatchouliBus) -> None:
        # Topic public API 只通过 local bus 组合 topic primitives，不直接持有 familiar。
        self._bus = bus

    async def list_active_topics(
        self,
        *,
        identity_scope: IdentityScope,
        include_empty: bool = False,
    ) -> tuple[TopicSnapshot, ...]:
        scope = require_identity_scope(identity_scope)
        snapshots = await self._bus.request(
            PatchouliLocalRoutes.TOPIC_LIST_ACTIVE,
            belong_to=scope.workspace_identity,
            include_empty=include_empty,
        )
        return tuple(snapshots)

    async def get_topic_data(
        self,
        *,
        identity_scope: IdentityScope,
        topic_id: str,
        recent_limit: int,
    ) -> TopicRecentInteractions | None:
        """无副作用读取调用方可见的话题元信息与最近至多 ``recent_limit`` 轮交互。"""
        scope = require_identity_scope(identity_scope)
        topic_data = await self._bus.request(
            PatchouliLocalRoutes.TOPIC_GET_RECENT_INTERACTIONS,
            topic_id,
            belong_to=scope.workspace_identity,
            recent_limit=recent_limit,
        )
        if (
            topic_data is not None
            and topic_data.topic.workspace_identity != scope.workspace_identity
        ):
            # 控制面同样隐藏越域资源，不能把下游异常结果升级为可见性泄漏。
            return None
        return topic_data

    async def topic_of_interaction(
        self,
        *,
        identity_scope: IdentityScope,
        interaction_id: str,
    ) -> str | None:
        """收下这一轮交互的话题标识，只在目标 Workspace 的话题中找。"""
        scope = require_identity_scope(identity_scope)
        return await self._bus.request(
            PatchouliLocalRoutes.TOPIC_OF_INTERACTION,
            interaction_id,
            belong_to=scope.workspace_identity,
        )

    async def settle_and_retire_topic(
        self,
        *,
        identity_scope: IdentityScope,
        topic_id: str,
    ) -> TopicSettleResult:
        """通过本地总线沉淀并退役话题（生命周期变更授权在能力层），返回稳定业务结果。"""
        scope = require_identity_scope(identity_scope)
        return await self._bus.request(
            PatchouliLocalRoutes.TOPIC_SETTLE_AND_RETIRE,
            scope.workspace_identity,
            topic_id,
        )

    async def delete_topic(
        self,
        *,
        identity_scope: IdentityScope,
        topic_id: str,
    ) -> TopicDeleteResult:
        """通过本地总线删除话题（生命周期变更授权在能力层），不沉淀。"""
        scope = require_identity_scope(identity_scope)
        return await self._bus.request(
            PatchouliLocalRoutes.TOPIC_DELETE,
            scope.workspace_identity,
            topic_id,
        )

    async def prepare_topic(
        self,
        *,
        identity_scope: IdentityScope,
        interaction_id: str,
        target_topic_id: str,
        user_message: str,
    ) -> str:
        """为一轮确认或建立话题，返回真实话题标识；这一轮已有归属时沿用，不再按选择确认。

        ``target_topic_id`` 为已有话题时确认它存在，换出不影响确认；为 ``NEW_TOPIC``
        时建立新话题，``user_message`` 是这一轮的用户消息，作为新话题的初始请求。
        归属取 scope 的 Workspace。
        """
        scope = require_identity_scope(identity_scope)
        return await self._bus.request(
            PatchouliLocalRoutes.TOPIC_PREPARE,
            interaction_id,
            target_topic_id,
            user_message,
            scope.workspace_identity,
        )


__all__ = ["TopicManagementService"]
