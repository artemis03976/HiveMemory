"""CALL 子帧与真实 workspace 操作入口协作，验证被调用方的独立授权。"""

from __future__ import annotations

import pytest

from hivememory.agent_runtime.frame import (
    ExecutionFrame,
    FrameExecutionPolicy,
    FrameExecutionResult,
    FrameExecutionStatus,
)
from hivememory.agent_runtime.runtime import build_agent_runtime
from hivememory.alice.orchestration.call import CallContextProvider, CallCoordinator
from hivememory.alice.orchestration.call.coordinator import DispatchCallee
from hivememory.alice.orchestration.frames import FrameFactory
from hivememory.alice.orchestration.session import RunSession
from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.config.alice import AliceConfig
from hivememory.config.memory_compiler import MemoryCompilerConfig
from hivememory.core.access import WorkspaceOperation
from hivememory.core.models import (
    OMNI_DOLL_PROFILE,
    AgentProfile,
)
from hivememory.core.mtp import MTPCallRequest
from hivememory.patchouli.contracts import PatchouliRoutes
from tests.helpers.llm import ScriptedLLMService
from tests.helpers.operations import OperationsHarness
from tests.helpers.outputs import NullAgentRunOutput
from tests.helpers.workspace import make_identity_scope, make_runtime_scope


@pytest.mark.asyncio
async def test_callee_frame_uses_callee_verbs_without_call():
    """子帧按被调用方的操作快照翻译动词并去掉 CALL，不继承父帧 READ。"""
    harness = OperationsHarness(GlobalSystemBus())
    profile = AgentProfile(agent_id="callee", persona="被调用人设")

    async def profile_route(_alias, **_kwargs):
        return profile

    harness.bus.register(PatchouliRoutes.GET_AGENT_PROFILE, profile_route)
    scope = make_runtime_scope(agent_id="parent", run_id="process-inherit")
    caller = ExecutionFrame(
        runtime_scope=scope,
        agent_profile=OMNI_DOLL_PROFILE,
        working_history=[],
        topic_id="topic-parent",
        execution_policy=FrameExecutionPolicy.from_verbs({"READ", "RUN", "CALL"}),
        submit_operation=await harness.submitter(
            make_identity_scope(agent_id="parent"),
            scope.run_id,
            allowed_operations={WorkspaceOperation.MEMORY_READ, WorkspaceOperation.AGENT_CALL},
            callee_operations={WorkspaceOperation.MEMORY_WRITE, WorkspaceOperation.AGENT_CALL},
        ),
        language="zh",
    )
    config = AliceConfig()
    runtime = build_agent_runtime(
        runtime_config=config.runtime,
        koakuma_config=config.koakuma,
        memory_compiler_config=MemoryCompilerConfig(),
        # CALL 准备不调用模型；替身没有预置结果，被调用即失败。
        llm_service=ScriptedLLMService(),
    )
    coordinator = CallCoordinator(
        runtime,
        CallContextProvider(),
        frame_factory=FrameFactory(),
        koakuma_config=config.koakuma,
    )
    session = RunSession(agent_run_id=scope.run_id, process_id="process-1")
    session.register_root_frame(caller)

    transition = await coordinator.begin_call(
        caller,
        FrameExecutionResult(
            status=FrameExecutionStatus.SUSPENDED,
            call_request=MTPCallRequest(target_alias="callee", task="按人设读取"),
            suspend_action_id="call-inherit",
        ),
        session=session,
        run_output=NullAgentRunOutput(),
    )

    assert isinstance(transition, DispatchCallee)
    child = transition.frame
    assert child.execution_policy.permitted_verbs == {"WRITE", "RUN"}
    assert child.submit_operation is not caller.submit_operation
    prompt = child.working_history[0]["content"]
    assert "被调用人设" in prompt and "WRITE" in prompt
    assert "CALL" not in prompt and "READ" not in prompt and "SEARCH" not in prompt
    assert "sys_write_file" in prompt


@pytest.mark.asyncio
async def test_child_reads_only_callee_private_memory():
    """同一缓存中的 PRIVATE 原子仍按每次读取的子线程 actor 过滤。"""
    from hivememory.core.models import IndexLayer, MemoryAtom, MemoryType, PayloadLayer
    from hivememory.workspace.contracts import DeriveCallThreadRequest, ResolveReferencesRequest
    from tests.helpers.memory import make_memory_metadata

    harness = OperationsHarness()
    for owner in ("parent", "omni_doll"):
        harness.memories[owner] = MemoryAtom(
            meta=make_memory_metadata(
                user_id="test_user", source_agent_id=owner, visibility="PRIVATE"
            ),
            index=IndexLayer(alias=owner, title=owner, memory_type=MemoryType.FACT),
            payload=PayloadLayer(content=f"{owner} 的私有正文"),
        )
    submit = await harness.submitter(make_identity_scope(agent_id="parent"))
    try:
        parent_reads = await submit(ResolveReferencesRequest(("parent", "omni_doll")))
        child = await submit.derive_child(DeriveCallThreadRequest())
        child_reads = await child(ResolveReferencesRequest(("parent", "omni_doll")))
        assert [item.kind for item in parent_reads] == ["atom", "not_found"]
        assert [item.kind for item in child_reads] == ["not_found", "atom"]
        assert child_reads[1].atom.payload.content == "omni_doll 的私有正文"
    finally:
        harness.close_process()
        harness.runtime.close()


@pytest.mark.asyncio
async def test_callee_permissions_do_not_inherit_caller_read_and_cannot_recursively_derive():
    """调用方的 READ 不授予子线程；即使被调用方拥有 CALL，进程仍禁止递归派生。"""
    from hivememory.core.errors import OperationDeniedError, ScopeRequiredError
    from hivememory.workspace.contracts import DeriveCallThreadRequest, ResolveReferencesRequest

    harness = OperationsHarness()
    submit = await harness.submitter(
        make_identity_scope(agent_id="parent"),
        allowed_operations={WorkspaceOperation.AGENT_CALL, WorkspaceOperation.MEMORY_READ},
        callee_operations={WorkspaceOperation.AGENT_CALL},
    )
    try:
        child = await submit.derive_child(DeriveCallThreadRequest())
        with pytest.raises(OperationDeniedError) as denied:
            await child(ResolveReferencesRequest(("missing",)))
        assert denied.value.details["operation"] == "memory.read"
        with pytest.raises(ScopeRequiredError, match="主线程"):
            await child.derive_child(DeriveCallThreadRequest())
        assert len(harness.backing.reads) == 2
    finally:
        harness.close_process()
        harness.runtime.close()


@pytest.mark.asyncio
async def test_completed_call_ends_child_thread_and_preserves_the_parent():
    """CALL 完成时只结束子线程，调用者仍可继续读取。"""
    from hivememory.core.errors import ThreadEndedError
    from hivememory.core.models import TurnEvent
    from hivememory.workspace.contracts import ResolveReferencesRequest

    harness = OperationsHarness()
    scope = make_runtime_scope(agent_id="parent", run_id="process-ended-child")
    identity_scope = make_identity_scope(agent_id="parent")
    caller = ExecutionFrame(
        execution_policy=FrameExecutionPolicy.from_verbs({"READ", "WRITE", "CALL"}),
        runtime_scope=scope,
        agent_profile=OMNI_DOLL_PROFILE,
        working_history=[{"role": "user", "content": "委托写入"}],
        topic_id="topic-parent",
        submit_operation=await harness.submitter(identity_scope, scope.run_id),
        language="zh",
    )
    caller.progress.turn_events.append(
        TurnEvent(
            kind="tool_call",
            sequence=0,
            content="<CALL omni_doll>",
            action_id="call-1",
            verb="CALL",
            targets=("omni_doll",),
        )
    )
    config = AliceConfig()
    runtime = build_agent_runtime(
        runtime_config=config.runtime,
        koakuma_config=config.koakuma,
        memory_compiler_config=MemoryCompilerConfig(),
        llm_service=ScriptedLLMService(),
    )
    coordinator = CallCoordinator(
        runtime, CallContextProvider(), frame_factory=FrameFactory(), koakuma_config=config.koakuma
    )
    session = RunSession(agent_run_id=scope.run_id, process_id="process-1")
    session.register_root_frame(caller)
    suspension = FrameExecutionResult(
        status=FrameExecutionStatus.SUSPENDED,
        call_request=MTPCallRequest(target_alias="omni_doll", task="读取后返回"),
        suspend_action_id="call-1",
    )
    try:
        transition = await coordinator.begin_call(
            caller, suspension, session=session, run_output=NullAgentRunOutput()
        )
        assert isinstance(transition, DispatchCallee)
        child = transition.frame
        (initial,) = await child.submit_operation(ResolveReferencesRequest(("missing",)))
        assert initial.kind == "not_found"

        await coordinator.complete_call(
            caller,
            suspension,
            child,
            FrameExecutionResult(status=FrameExecutionStatus.COMPLETED),
            session=session,
            run_output=NullAgentRunOutput(),
        )

        with pytest.raises(ThreadEndedError):
            await child.submit_operation(ResolveReferencesRequest(("missing",)))
        (read,) = await caller.submit_operation(ResolveReferencesRequest(("missing",)))
        assert read.kind == "not_found"
    finally:
        harness.close_process(scope.run_id)
        harness.runtime.close()
