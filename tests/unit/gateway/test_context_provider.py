"""Gateway Context Provider 与 Global Bus 测试。"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.components.events.bus import RecordingRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.config.gateway import (
    GatewayContextPreparationConfig,
    RuleInterceptorConfig,
    TopicRouterConfig,
    UserQueryAnalysisConfig,
)
from hivememory.core.contracts.runtime_events import RuntimeEventType
from hivememory.core.errors import StorageReadError
from hivememory.core.models import (
    Topic,
    TopicInteraction,
    TopicRecentInteractions,
    TopicSnapshot,
)
from hivememory.core.protocol.gateway import (
    GatewayIngressMode,
    IntentType,
    RetrievalPlan,
)
from hivememory.engines.gateway.commands import create_builtin_command_registry
from hivememory.engines.gateway.interceptors import create_interceptor
from hivememory.engines.gateway.models import TopicRoutingResult
from hivememory.gateway.analysis import UserQueryAnalysisResult
from hivememory.gateway.context import GlobalBusGatewayContextProvider
from hivememory.gateway.errors import RecoverableGatewayError
from hivememory.gateway.workflow.topology import build_gateway_workflow
from hivememory.patchouli.contracts import PatchouliRoutes
from tests.helpers.sessions import make_interaction
from tests.helpers.workspace import make_identity_scope


@pytest.mark.asyncio
async def test_provider_prepares_candidate_topics() -> None:
    bus = GlobalSystemBus()
    identity_scope = make_identity_scope(user_id="u1")
    calls = []
    snapshots = (
        TopicSnapshot(
            last_update=1_700_000_000.0,
            topic_id="topic-1",
            topic_title="Gateway",
            workspace_identity=identity_scope.workspace_identity,
        ),
    )

    async def list_active_topics(**kwargs):
        calls.append(kwargs)
        # 依据 include_empty 参数返回不同结果，使下方透传断言有约束力
        return snapshots if kwargs["include_empty"] else ()

    bus.register(PatchouliRoutes.TOPIC_LIST_ACTIVE, list_active_topics)
    provider = GlobalBusGatewayContextProvider(
        global_bus=bus,
        routed_topic_turn_limit=3,
        include_empty_topics=True,
    )

    result = await provider.prepare_candidate_topics(identity_scope=identity_scope)

    assert result.topic_snapshots == snapshots


@pytest.mark.asyncio
async def test_provider_new_topic_does_not_issue_bus_request() -> None:
    provider = GlobalBusGatewayContextProvider(
        global_bus=GlobalSystemBus(), routed_topic_turn_limit=3
    )

    result = await provider.prepare_routed_topic(
        identity_scope=make_identity_scope(user_id="u1"),
        topic_id="NEW_TOPIC",
    )

    assert result is None


@pytest.mark.asyncio
async def test_provider_reads_routed_topic_with_its_turn_limit() -> None:
    """读取选中话题时把 ``routed_topic_turn_limit`` 作为轮数上限交给 Patchouli，只取回最近几轮。"""
    bus = GlobalSystemBus()
    identity_scope = make_identity_scope(user_id="u1")
    topic = Topic(
        topic_id="topic-1",
        workspace_identity=identity_scope.workspace_identity,
        created_at=1.0,
        topic_title="Gateway",
        topic_summary="",
    )
    timeline = tuple(
        TopicInteraction(
            topic_id="topic-1",
            position=position,
            received_at=float(position),
            interaction=make_interaction(f"i-{position}", f"问题{position}"),
        )
        for position in range(1, 6)
    )

    async def get_topic_data(*, identity_scope, topic_id, recent_limit):
        return TopicRecentInteractions(topic=topic, interactions=timeline[-recent_limit:])

    bus.register(PatchouliRoutes.TOPIC_GET_DATA, get_topic_data)
    provider = GlobalBusGatewayContextProvider(global_bus=bus, routed_topic_turn_limit=2)

    result = await provider.prepare_routed_topic(identity_scope=identity_scope, topic_id="topic-1")

    assert [placed.position for placed in result.interactions] == [4, 5]


@pytest.mark.asyncio
async def test_provider_does_not_degrade_missing_route() -> None:
    provider = GlobalBusGatewayContextProvider(
        global_bus=GlobalSystemBus(), routed_topic_turn_limit=3
    )

    with pytest.raises(KeyError):
        await provider.prepare_candidate_topics(identity_scope=make_identity_scope(user_id="u1"))


@pytest.mark.asyncio
async def test_provider_rejects_mutable_or_noncanonical_route_results() -> None:
    bus = GlobalSystemBus()

    async def list_active_topics(**_kwargs):
        return []

    async def get_topic_data(**_kwargs):
        return {"topic_id": "topic-1"}

    bus.register(PatchouliRoutes.TOPIC_LIST_ACTIVE, list_active_topics)
    bus.register(PatchouliRoutes.TOPIC_GET_DATA, get_topic_data)
    provider = GlobalBusGatewayContextProvider(global_bus=bus, routed_topic_turn_limit=3)
    identity_scope = make_identity_scope(user_id="u1")

    with pytest.raises(TypeError, match="tuple"):
        await provider.prepare_candidate_topics(identity_scope=identity_scope)
    with pytest.raises(TypeError, match="TopicRecentInteractions"):
        await provider.prepare_routed_topic(
            identity_scope=identity_scope,
            topic_id="topic-1",
        )


def _build_provider_workflow(
    *,
    bus: GlobalSystemBus,
    router,
    resolver,
    context_config: GatewayContextPreparationConfig,
    events: RecordingRuntimeEventSink,
):
    registry = create_builtin_command_registry()
    return build_gateway_workflow(
        interceptor=create_interceptor(RuleInterceptorConfig(), registry),
        context_provider=GlobalBusGatewayContextProvider(global_bus=bus, routed_topic_turn_limit=3),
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
    bus = GlobalSystemBus()

    async def slow_list(**_kwargs):
        await asyncio.sleep(0.05)
        return ()

    bus.register(PatchouliRoutes.TOPIC_LIST_ACTIVE, slow_list)
    router = AsyncMock()
    router.route = AsyncMock(return_value=TopicRoutingResult(topic_id="NEW_TOPIC"))
    resolver = _resolver()
    events = RecordingRuntimeEventSink()
    workflow = _build_provider_workflow(
        bus=bus,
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
    bus = GlobalSystemBus()

    async def list_topics(**_kwargs):
        return (
            TopicSnapshot(
                last_update=1_700_000_000.0,
                topic_id="topic-1",
                topic_title="Gateway",
                workspace_identity=make_identity_scope(user_id="u1").workspace_identity,
            ),
        )

    async def slow_get(**_kwargs):
        await asyncio.sleep(0.05)
        return None

    bus.register(PatchouliRoutes.TOPIC_LIST_ACTIVE, list_topics)
    bus.register(PatchouliRoutes.TOPIC_GET_DATA, slow_get)
    router = AsyncMock()
    router.route = AsyncMock(return_value=TopicRoutingResult(topic_id="topic-1"))
    resolver = _resolver()
    events = RecordingRuntimeEventSink()
    workflow = _build_provider_workflow(
        bus=bus,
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


@pytest.mark.asyncio
@pytest.mark.parametrize("routed", [False, True])
async def test_provider_converts_declared_read_failure(routed):
    """候选与已路由话题都只把明确的依赖故障交给局部 fallback。"""
    bus = GlobalSystemBus()
    failure = StorageReadError("private read failure")

    async def unavailable(**kwargs):
        raise failure

    bus.register(PatchouliRoutes.TOPIC_LIST_ACTIVE, unavailable)
    bus.register(PatchouliRoutes.TOPIC_GET_DATA, unavailable)
    provider = GlobalBusGatewayContextProvider(global_bus=bus, routed_topic_turn_limit=3)
    with pytest.raises(RecoverableGatewayError) as caught:
        if routed:
            await provider.prepare_routed_topic(identity_scope=make_identity_scope(), topic_id="t")
        else:
            await provider.prepare_candidate_topics(identity_scope=make_identity_scope())
    assert caught.value.__cause__ is failure
    assert "private" not in str(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("routed", [False, True])
async def test_provider_propagates_dependency_program_error(routed):
    """路由 handler 的程序错误不能被包装成读取暂不可用。"""
    bus = GlobalSystemBus()
    failure = TypeError("handler defect")

    async def broken(**kwargs):
        raise failure

    bus.register(PatchouliRoutes.TOPIC_LIST_ACTIVE, broken)
    bus.register(PatchouliRoutes.TOPIC_GET_DATA, broken)
    provider = GlobalBusGatewayContextProvider(global_bus=bus, routed_topic_turn_limit=3)
    with pytest.raises(TypeError) as caught:
        if routed:
            await provider.prepare_routed_topic(identity_scope=make_identity_scope(), topic_id="t")
        else:
            await provider.prepare_candidate_topics(identity_scope=make_identity_scope())
    assert caught.value is failure
