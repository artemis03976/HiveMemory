"""Gateway 两阶段上下文准备契约。"""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from hivememory.core.models import IdentityScope, TopicData, TopicSnapshot


class CandidateTopics(BaseModel):
    """话题路由前可见的候选话题。"""

    topic_snapshots: tuple[TopicSnapshot, ...] = Field(default_factory=tuple)

    model_config = ConfigDict(frozen=True)


class GatewayContextProvider(Protocol):
    """只负责读取 Gateway 所需上下文，不参与业务决策（也不做授权判断）。

    只使用本次授权范围，Gateway 不接收工作 actor。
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
    ) -> TopicData | None: ...


__all__ = [
    "CandidateTopics",
    "GatewayContextProvider",
]
