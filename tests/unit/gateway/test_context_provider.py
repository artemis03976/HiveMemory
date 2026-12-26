"""Gateway 工作流对候选和已路由话题的独立超时控制。"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from hivememory.components.events.bus import RecordingRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.config.gateway import (
    GatewayContextPreparationConfig,
    RuleInterceptorConfig,
    TopicRouterConfig,
    UserQueryAnalysisConfig,
)
from hivememory.core.contracts.runtime_events import RuntimeEventType
from hivememory.core.models import TopicSnapshot
from hivememory.core.protocol.gateway import (
    GatewayIngressMode,
    IntentType,
    RetrievalPlan,
)
from hivememory.engines.gateway.commands import create_builtin_command_registry
from hivememory.engines.gateway.interceptors import create_interceptor
from hivememory.engines.gateway.models import TopicRoutingResult
from hivememory.gateway.analysis import UserQueryAnalysisResult
from hivememory.gateway.context import CandidateTopics, GatewayContextProvider
from hivememory.gateway.workflow.topology import build_gateway_workflow
from tests.helpers.workspace import make_identity_scope


def _build_provider_workflow(
    *,
    provider: GatewayContextProvider,
    router,
    resolver,
    context_config: GatewayContextPreparationConfig,
    events: RecordingRuntimeEventSink,
):
    registry = create_builtin_command_registry()
    return build_gateway_workflow(
        interceptor=create_interceptor(RuleInterceptorConfig(), registry),
        context_provider=provider,
        topic_router=router,
        analysis_resolver=resolver,
        context_config=context_config,
        topic_router_config=TopicRouterConfig(timeout_ms=20),
        analysis_config=UserQueryAnalysisConfig(overall_timeout_ms=20),
        runtime_events=RuntimeEventPublisher(events),
    )


def _resolver():
    resolver = AsyncMock()
    resolver.resolve = AsyncMock(
        return_value=UserQueryAnalysisResult(
            intent_type=IntentType.RAG,
            rewritten_query="问题",
            retrieval_plan=RetrievalPlan(),
        )
    )
    return resolver


@pytest.mark.asyncio
async def test_candidate_preparation_has_independent_timeout_fallback() -> None:
    provider = AsyncMock(spec=GatewayContextProvider)

    async def slow_list(**_kwargs):
        await asyncio.Event().wait()
        return ()

    provider.prepare_candidate_topics.side_effect = slow_list
    provider.prepare_routed_topic.return_value = None
    router = AsyncMock()
    router.route = AsyncMock(return_value=TopicRoutingResult(topic_id="NEW_TOPIC"))
    resolver = _resolver()
    events = RecordingRuntimeEventSink()
    workflow = _build_provider_workflow(
        provider=provider,
        router=router,
        resolver=resolver,
        context_config=GatewayContextPreparationConfig(
            candidate_topics_timeout_ms=1,
            routed_topic_timeout_ms=20,
        ),
        events=events,
    )

    result = await workflow.run(
        "需要处理的问题",
        identity_scope=make_identity_scope(user_id="u1"),
        ingress_mode=GatewayIngressMode.ACTIVE_CHAT,
    )

    assert result.kind == "decision"
    assert router.route.await_args.kwargs["topic_snapshots"] == ()
    fallbacks = [
        fallback
        for event in events.events
        if event.event_type == RuntimeEventType.GATEWAY_WORKFLOW_COMPLETED.value
        for fallback in event.data["fallbacks"]
    ]
    assert fallbacks == [{"step_id": "candidate_topics_preparation", "reason": "step_timeout"}]


@pytest.mark.asyncio
async def test_routed_topic_preparation_has_independent_timeout_fallback() -> None:
    provider = AsyncMock(spec=GatewayContextProvider)

    provider.prepare_candidate_topics.return_value = CandidateTopics(
        topic_snapshots=(
            TopicSnapshot(
                last_update=1_700_000_000.0,
                topic_id="topic-1",
                topic_title="Gateway",
                workspace_identity=make_identity_scope(user_id="u1").workspace_identity,
            ),
        )
    )

    async def slow_get(**_kwargs):
        await asyncio.Event().wait()
        return None

    provider.prepare_routed_topic.side_effect = slow_get
    router = AsyncMock()
    router.route = AsyncMock(return_value=TopicRoutingResult(topic_id="topic-1"))
    resolver = _resolver()
    events = RecordingRuntimeEventSink()
    workflow = _build_provider_workflow(
        provider=provider,
        router=router,
        resolver=resolver,
        context_config=GatewayContextPreparationConfig(
            candidate_topics_timeout_ms=20,
            routed_topic_timeout_ms=1,
        ),
        events=events,
    )

    result = await workflow.run(
        "需要处理的问题",
        identity_scope=make_identity_scope(user_id="u1"),
        ingress_mode=GatewayIngressMode.ACTIVE_CHAT,
    )

    assert result.kind == "decision"
    context = resolver.resolve.await_args.args[0]
    assert context.routed_topic_data is None
    fallback_steps = [
        fallback["step_id"]
        for event in events.events
        if event.event_type == RuntimeEventType.GATEWAY_WORKFLOW_COMPLETED.value
        for fallback in event.data["fallbacks"]
    ]
    assert fallback_steps == ["routed_topic_preparation"]
