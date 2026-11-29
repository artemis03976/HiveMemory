from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from hivememory.agent_runtime.frame import (
    ExecutionFrame,
    FrameExecutionPolicy,
    FrameExecutionResult,
    FrameExecutionStatus,
)
from hivememory.agent_runtime.loop import AgentLoopExecutor
from hivememory.agent_runtime.runtime import AgentRuntime
from hivememory.config.alice import AgentRuntimeConfig
from hivememory.core.constants import DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE
from hivememory.core.errors import ModelNotFoundError
from hivememory.core.models import (
    OMNI_DOLL_PROFILE,
    TurnEvent,
)
from hivememory.core.models.model_definition import ModelDefinition, ModelSelection
from hivememory.infrastructure.llm.base import LLMRequestParams
from tests.helpers.call import StubOperationSubmitter
from tests.helpers.llm import CallbackLLMService
from tests.helpers.outputs import NullFrameOutputSink
from tests.helpers.workspace import make_runtime_scope


def _resolver(*, max_tokens: int, context_window: int | None = None) -> MagicMock:
    """注册表替身：模型定义与请求参数各由一次查询给出。"""
    resolver = MagicMock()
    resolver.select_model.return_value = ModelDefinition(
        id="model",
        display_name="显示名称",
        litellm_model="provider/model",
        context_window=context_window,
    )
    resolver.resolve.return_value = LLMRequestParams(model="provider/model", max_tokens=max_tokens)
    return resolver


def _frame(*, run_id: str = "run-1", frame_id: str = "frame-1") -> ExecutionFrame:
    return ExecutionFrame(
        execution_policy=FrameExecutionPolicy.from_verbs(
            {"SEARCH", "READ", "RUN", "WRITE", "UPDATE", "CALL"}
        ),
        submit_operation=StubOperationSubmitter(),
        runtime_scope=make_runtime_scope(run_id=run_id, frame_id=frame_id),
        agent_profile=OMNI_DOLL_PROFILE,
        working_history=[],
        topic_id="topic-1",
        language="zh",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("frame_limit", "expected_iterations"), [(None, 2), (1, 1)])
async def test_built_runtime_uses_config_budget_unless_frame_overrides(
    frame_limit, expected_iterations
):
    """完整装配的内核执行 MTP；帧未覆盖上限时统一使用运行时预算。"""
    from hivememory.agent_runtime import build_agent_runtime
    from hivememory.config.alice import KoakumaConfig
    from hivememory.config.memory_compiler import MemoryCompilerConfig

    async def always_run_clock(_messages, _params):
        yield "⟪ RUN | sys_clock | ⟫"

    runtime = build_agent_runtime(
        runtime_config=AgentRuntimeConfig(max_loop_iterations=2),
        koakuma_config=KoakumaConfig(),
        memory_compiler_config=MemoryCompilerConfig(),
        llm_service=CallbackLLMService(stream=always_run_clock),
    )
    frame = _frame()
    frame.execution_policy = FrameExecutionPolicy.from_verbs({"RUN"}, max_iterations=frame_limit)

    result = await runtime.run_frame(
        frame,
        model_selection=ModelSelection(model_id="test-model"),
        output_sink=NullFrameOutputSink(),
    )

    assert result.status == FrameExecutionStatus.BUDGET_EXHAUSTED
    assert frame.progress.iteration == expected_iterations
    assert [event.status for event in frame.progress.turn_events if event.kind == "tool_call"] == [
        "success"
    ] * expected_iterations
    assert runtime.max_iterations == 2


@pytest.mark.asyncio
async def test_agent_runtime_uses_injected_loop_executor():
    """门面使用注入的 loop_executor 执行帧（行为级验证注入 seam）。"""
    result = FrameExecutionResult(status=FrameExecutionStatus.COMPLETED)
    loop_executor = SimpleNamespace(
        config=SimpleNamespace(max_loop_iterations=8),
        execute_frame=AsyncMock(return_value=result),
    )
    runtime = AgentRuntime(
        runtime_config=AgentRuntimeConfig(),
        loop_executor=loop_executor,
    )

    actual = await runtime.run_frame(
        _frame(),
        model_selection=ModelSelection(model_id="test-model"),
        output_sink=NullFrameOutputSink(),
    )

    assert actual is result
    loop_executor.execute_frame.assert_awaited_once()


@pytest.mark.asyncio
async def test_run_frame_maps_missing_model_to_failed_outcome():
    loop_executor = SimpleNamespace(
        config=SimpleNamespace(max_loop_iterations=8),
        execute_frame=AsyncMock(),
    )
    model_registry = MagicMock()
    error = ModelNotFoundError("missing")
    model_registry.resolve.side_effect = error
    runtime = AgentRuntime(
        runtime_config=AgentRuntimeConfig(),
        loop_executor=loop_executor,
        model_registry=model_registry,
    )

    result = await runtime.run_frame(
        _frame(),
        output_sink=NullFrameOutputSink(),
    )

    assert result.status == FrameExecutionStatus.FAILED
    assert result.error is error
    loop_executor.execute_frame.assert_not_awaited()


def test_finalize_completed_frame_projects_only_acknowledged_aliases():
    """成功子帧只返回收到 ACK 的句柄，不把 UPDATE 基础 alias 当作新产物。"""
    runtime = AgentRuntime(
        runtime_config=AgentRuntimeConfig(),
        loop_executor=MagicMock(),
    )
    frame = _frame()
    frame.add_harvested_alias("draft_accepted_1234")
    frame.add_harvested_alias("rev_fact_base_1234")
    frame.progress.turn_events.append(
        TurnEvent(
            kind="tool_call",
            sequence=0,
            content="update",
            action_id="action_1_0",
            verb="UPDATE",
            targets=("fact_base",),
        )
    )
    products = runtime.finalize_frame(
        frame, FrameExecutionResult(status=FrameExecutionStatus.COMPLETED)
    )
    assert products.artifact_aliases == ("draft_accepted_1234", "rev_fact_base_1234")


def test_finalize_unsuccessful_frame_does_not_harvest_aliases():
    """失败子帧不把部分完成的产物回填 caller，登记状态由进程负责。"""
    runtime = AgentRuntime(
        runtime_config=AgentRuntimeConfig(),
        loop_executor=MagicMock(),
    )
    frame = _frame()
    frame.add_harvested_alias("draft_partial_1234")
    products = runtime.finalize_frame(
        frame, FrameExecutionResult(status=FrameExecutionStatus.FAILED)
    )
    assert products.artifact_aliases == ()


@pytest.mark.parametrize(
    ("window", "max_tokens", "expected_limit"),
    [(10000, 2000, 7500), (None, 2000, 17500), (1000, 1000, -500)],
)
def test_resolved_model_budget_reserves_output_and_margin(window, max_tokens, expected_limit):
    """输入上限由所选模型的窗口与请求的生成上限得出；窗口缺省时回落配置，
    生成预算挤满窗口时保留非正上限供输入检查拒绝。展示名取模型定义。"""
    runtime = AgentRuntime(
        runtime_config=AgentRuntimeConfig(default_context_window=20000, safety_margin=500),
        loop_executor=MagicMock(),
        model_registry=_resolver(max_tokens=max_tokens, context_window=window),
    )
    _, limit, display_name = runtime.resolve_model(OMNI_DOLL_PROFILE, None)

    assert limit == expected_limit
    assert display_name == "显示名称"


def test_session_selection_overrides_profile_before_registry_defaults():
    """会话给出的项优先于 Agent Profile；两者都没给的项留给注册表回落到模型定义。"""
    resolver = _resolver(max_tokens=100)
    runtime = AgentRuntime(
        runtime_config=AgentRuntimeConfig(), loop_executor=MagicMock(), model_registry=resolver
    )
    profile = OMNI_DOLL_PROFILE.model_copy(
        update={"model": "profile-model", "temperature": 0.9, "top_p": 0.7}
    )

    runtime.resolve_model(
        profile, ModelSelection(temperature=0.2, max_tokens=256, reasoning_effort="low")
    )

    resolver.resolve.assert_called_once_with(
        ModelSelection(
            model_id="profile-model",
            temperature=0.2,
            top_p=0.7,
            max_tokens=256,
            reasoning_effort="low",
        )
    )


def test_resolution_without_registry_fills_unset_sampling_params_with_defaults():
    """未注入注册表时直接使用会话给出的 model，缺省的采样参数取全局默认值。"""
    runtime = AgentRuntime(runtime_config=AgentRuntimeConfig(), loop_executor=MagicMock())

    params, _, _ = runtime.resolve_model(
        OMNI_DOLL_PROFILE,
        ModelSelection(model_id="provider/model", top_p=0.5, reasoning_effort="none"),
    )

    assert params == LLMRequestParams(
        model="provider/model",
        temperature=DEFAULT_TEMPERATURE,
        top_p=0.5,
        max_tokens=DEFAULT_MAX_TOKENS,
        reasoning_effort="none",
    )


@pytest.mark.asyncio
async def test_run_frame_without_registry_or_model_fails_resolution():
    """未注入注册表又没有给出 model 时，帧以模型不可用失败，不调用模型。"""
    loop_executor = SimpleNamespace(execute_frame=AsyncMock())
    runtime = AgentRuntime(runtime_config=AgentRuntimeConfig(), loop_executor=loop_executor)

    result = await runtime.run_frame(_frame(), output_sink=NullFrameOutputSink())

    assert result.status == FrameExecutionStatus.FAILED
    assert isinstance(result.error, ModelNotFoundError)
    loop_executor.execute_frame.assert_not_awaited()


@pytest.mark.asyncio
async def test_frame_reentry_keeps_resolved_model_and_budget():
    """挂起恢复不重新读取注册表，以免预算与已经组装的请求发生漂移。"""
    from hivememory.agent_runtime.model.generator import GenerationResult, StreamChunk

    async def generate_done(*_args, **_kwargs):
        yield StreamChunk(is_final=True, result=GenerationResult(text="完成"))

    resolver = _resolver(max_tokens=100)
    worker = MagicMock(generate=generate_done)
    runtime = AgentRuntime(
        runtime_config=AgentRuntimeConfig(),
        loop_executor=AgentLoopExecutor(worker, MagicMock(), MagicMock(max_loop_iterations=3)),
        model_registry=resolver,
    )
    frame = _frame()
    frame.llm_params, frame.input_token_limit, frame.progress.model_used = runtime.resolve_model(
        frame.agent_profile, None
    )
    resolver.select_model.side_effect = ModelNotFoundError("模型已被移除")
    resolver.resolve.side_effect = ModelNotFoundError("模型已被移除")

    result = await runtime.run_frame(frame, output_sink=NullFrameOutputSink())

    assert result.status == FrameExecutionStatus.COMPLETED
    assert frame.progress.text_segments == ["完成"]
    assert frame.progress.model_used == "显示名称"
