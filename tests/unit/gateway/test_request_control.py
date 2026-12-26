"""Gateway 请求取消与 deadline 测试。"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.components.events.bus import RecordingRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.config.gateway import (
    GatewayContextPreparationConfig,
    GatewayWorkflowConfig,
    SystemGatewayConfig,
)
from hivememory.core.contracts.runtime_events import RuntimeEventType
from hivememory.core.protocol.gateway import (
    GatewayIngressMode,
    GatewayTimeoutError,
)
from hivememory.gateway.context import GatewayContextProvider
from hivememory.gateway.runtime import GatewayRuntime
from hivememory.gateway.service import GatewayService
from tests.helpers.workspace import make_identity_scope


@pytest.mark.asyncio
async def test_task_cancel_stops_current_provider_invoke_and_propagates() -> None:
    bus = GlobalSystemBus()
    started = asyncio.Event()
    provider_cancelled = asyncio.Event()
    events = RecordingRuntimeEventSink()

    async def slow_topics(**_kwargs):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            provider_cancelled.set()

    provider = AsyncMock(spec=GatewayContextProvider)
    provider.prepare_candidate_topics.side_effect = slow_topics
    runtime = GatewayRuntime(
        config=SystemGatewayConfig(),
        global_bus=bus,
        context_provider=provider,
        runtime_events=RuntimeEventPublisher(events),
    )
    task = asyncio.create_task(
        GatewayService(runtime).process(
            "需要取消的问题",
            identity_scope=make_identity_scope(user_id="u1"),
            ingress_mode=GatewayIngressMode.ACTIVE_CHAT,
        )
    )

    await started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert provider_cancelled.is_set()
    # 取消直接离开 Gateway，不发终态事件：由所在运行（任务进程或导入）的终态收尾。
    event_types = {event.event_type for event in events.events}
    assert RuntimeEventType.GATEWAY_WORKFLOW_STARTED.value in event_types
    assert not event_types & {
        RuntimeEventType.GATEWAY_WORKFLOW_COMPLETED.value,
        RuntimeEventType.GATEWAY_WORKFLOW_FAILED.value,
    }


@pytest.mark.asyncio
async def test_deadline_uses_remaining_local_fallbacks_without_more_io() -> None:
    bus = GlobalSystemBus()
    never_ready = asyncio.Event()

    async def slow_topics(**_kwargs):
        await never_ready.wait()
        return ()

    provider = AsyncMock(spec=GatewayContextProvider)
    provider.prepare_candidate_topics.side_effect = slow_topics
    router = AsyncMock()
    resolver = AsyncMock()
    runtime = GatewayRuntime(
        config=SystemGatewayConfig(
            workflow=GatewayWorkflowConfig(default_request_timeout_ms=50),
            context_preparation=GatewayContextPreparationConfig(
                candidate_topics_timeout_ms=100,
                routed_topic_timeout_ms=100,
            ),
        ),
        global_bus=bus,
        context_provider=provider,
        topic_router=router,
        analysis_resolver=resolver,
    )

    result = await GatewayService(runtime).process(
        "需要检索的问题",
        identity_scope=make_identity_scope(user_id="u1"),
        ingress_mode=GatewayIngressMode.ACTIVE_CHAT,
        request_timeout_ms=50,
    )

    assert result.kind == "decision"
    assert result.decision.target_topic_id == "NEW_TOPIC"
    router.route.assert_not_awaited()
    resolver.resolve.assert_not_awaited()


@pytest.mark.asyncio
async def test_exhausted_deadline_without_fallback_raises_timeout() -> None:
    runtime = GatewayRuntime(
        config=SystemGatewayConfig(),
        global_bus=GlobalSystemBus(),
    )

    with pytest.raises(GatewayTimeoutError):
        await runtime.workflow.run(
            "问题",
            identity_scope=make_identity_scope(user_id="u1"),
            ingress_mode=GatewayIngressMode.ACTIVE_CHAT,
            request_timeout_ms=0,
        )
