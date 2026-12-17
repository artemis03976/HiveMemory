"""Gateway 两阶段上下文准备契约。"""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.core.errors import ResourceUnavailableError, StorageOfflineError, StorageReadError
from hivememory.core.models import IdentityScope, TopicRecentInteractions, TopicSnapshot
from hivememory.gateway.errors import RecoverableGatewayError
from hivememory.patchouli.contracts import PatchouliRoutes


class CandidateTopics(BaseModel):
    """话题路由前可见的候选话题。"""

    topic_snapshots: tuple[TopicSnapshot, ...] = Field(default_factory=tuple)

    model_config = ConfigDict(frozen=True)


class GatewayContextProvider(Protocol):
    """只负责读取 Gateway 所需上下文，不参与业务决策（也不做授权判断）。

    ``identity_scope`` 是调用方冻结的执行坐标，原样传给 Patchouli 读取
    路由；Gateway 不接收工作 actor，仅明确的依赖读取失败由步骤 fallback 保守降级。
    """

    async def prepare_candidate_topics(
        self,
        *,
        identity_scope: IdentityScope,
    ) -> CandidateTopics: ...

    async def prepare_routed_topic(
        self,
        *,
        identity_scope: IdentityScope,
        topic_id: str,
    ) -> TopicRecentInteractions | None: ...


class GlobalBusGatewayContextProvider:
    """通过 Patchouli public route 实现两阶段上下文准备。

    选中话题只读最近 ``routed_topic_turn_limit`` 轮，与查询分析读的轮数一致。
    """

    def __init__(
        self,
        *,
        global_bus: GlobalSystemBus,
        routed_topic_turn_limit: int,
        include_empty_topics: bool = False,
    ) -> None:
        self._global_bus = global_bus
        self._include_empty_topics = include_empty_topics
        self._routed_topic_turn_limit = routed_topic_turn_limit

    async def prepare_candidate_topics(
        self,
        *,
        identity_scope: IdentityScope,
    ) -> CandidateTopics:
        try:
            snapshots = await self._global_bus.request(
                PatchouliRoutes.TOPIC_LIST_ACTIVE,
                identity_scope=identity_scope,
                include_empty=self._include_empty_topics,
            )
        except (StorageOfflineError, StorageReadError, ResourceUnavailableError) as exc:
            raise RecoverableGatewayError("Patchouli candidate topics 不可用") from exc

        if not isinstance(snapshots, tuple) or not all(
            isinstance(snapshot, TopicSnapshot) for snapshot in snapshots
        ):
            raise TypeError("Patchouli TOPIC_LIST_ACTIVE 违反只读 tuple 契约")
        return CandidateTopics(topic_snapshots=snapshots)

    async def prepare_routed_topic(
        self,
        *,
        identity_scope: IdentityScope,
        topic_id: str,
    ) -> TopicRecentInteractions | None:
        if topic_id == "NEW_TOPIC":
            return None
        try:
            topic = await self._global_bus.request(
                PatchouliRoutes.TOPIC_GET_DATA,
                identity_scope=identity_scope,
                topic_id=topic_id,
                recent_limit=self._routed_topic_turn_limit,
            )
        except (StorageOfflineError, StorageReadError, ResourceUnavailableError) as exc:
            raise RecoverableGatewayError("Patchouli routed topic 不可用") from exc

        if topic is not None and not isinstance(topic, TopicRecentInteractions):
            raise TypeError("Patchouli TOPIC_GET_DATA 违反 TopicRecentInteractions 契约")
        return topic


__all__ = [
    "CandidateTopics",
    "GatewayContextProvider",
    "GlobalBusGatewayContextProvider",
]
