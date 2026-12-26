"""会话取消收口、原文保留与资源释放；保留真实注册入口、权限与进程编排。"""

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import pytest

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.config.workspace import WorkspaceSessionConfig
from hivememory.core.constants import SYSTEM_AGENT_ID
from hivememory.core.models import OMNI_DOLL_PROFILE, ActorIdentity
from hivememory.core.models.interaction import TurnEvent
from hivememory.core.protocol.gateway import GatewayDecisionOutcome
from hivememory.gateway.contracts import GatewayPublicRoutes
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.workspace.process.table import CancelResult
from hivememory.workspace.sessions import ConversationSessionService
from tests.helpers.chat_handoff import make_gateway_decision
from tests.helpers.cpu import ScriptedCPU, make_cpu_result
from tests.helpers.process import (
    collect_events,
    error_code,
    make_task_process_service,
)
from tests.helpers.sessions import make_compaction_checkpoint, make_interaction_payload
from tests.helpers.workspace import make_access_composition, make_actor_access_record


@dataclass
class CompletionProbe:
    stop: Callable[[], CancelResult] | None = None


async def completion_chain(cpu, *, shutdown_wait_seconds=10.0, seed_history=False):
    """组装进程与会话，只有 Gateway/Patchouli 服务边界使用确定性替身。"""
    access = make_access_composition(
        [
            make_actor_access_record(agent_id="omni_doll"),
            make_actor_access_record(agent_id=SYSTEM_AGENT_ID),
        ]
    )
    sessions = ConversationSessionService(WorkspaceSessionConfig())
    bus = GlobalSystemBus()
    probe = CompletionProbe()

    async def gateway(**_kwargs):
        return GatewayDecisionOutcome(
            decision=make_gateway_decision(target_topic_id="topic-shared")
        )

    async def profile(*_args, **_kwargs):
        return OMNI_DOLL_PROFILE

    for route, handler in (
        (GatewayPublicRoutes.PROCESS, gateway),
        (PatchouliRoutes.GET_AGENT_PROFILE, profile),
    ):
        bus.register(route, handler)
    service = make_task_process_service(
        bus,
        cpu=cpu,
        sessions=sessions,
        access_gateway=access.gateway,
        operation_authorizer=access.authorizer,
        shutdown_wait_seconds=shutdown_wait_seconds,
    )
    session_id = None
    if seed_history:
        session_id = sessions.create(access.default_workspace).session_id
        sessions.claim(access.default_workspace, session_id, "old")
        sessions.append(
            access.default_workspace,
            session_id,
            process_id="old",
            agent_id="omni_doll",
            payload=make_interaction_payload("旧问题", "旧回复"),
            topic_id="old-topic",
        )
        sessions.release(access.default_workspace, session_id, "old")
    handle = await service.register_process(
        adapter="local",
        principal=access.principal,
        actor=ActorIdentity(user_id=access.default_workspace.owner_user_id, agent_id="omni_doll"),
        workspace=access.default_workspace,
        process_id="partial",
        session_id=session_id,
        message="请继续分析",
    )
    requestor = await access.authenticate(agent_id=SYSTEM_AGENT_ID)
    probe.stop = partial(service.cancel_process, handle.process_id, actor=requestor)
    return service, handle, sessions, access.default_workspace, probe


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reported", "final_text"), [("cancelled", "只说到这里"), ("completed", "完整答案")]
)
async def test_user_stop_seals_outcome_returned_by_cpu(reported, final_text):
    """用户停止时沿用 CPU 取消后返回的结局：部分输出按 cancelled、停止前已完成按
    completed。交付失败不改变会话中的 CPU 结局。"""
    cpu = ScriptedCPU(
        events=[{"event": "token", "data": {"content": final_text}}],
        hang_before_result=True,
        cancelled_result=make_cpu_result(status=reported, final_text=final_text),
    )
    service, handle, sessions, workspace, probe = await completion_chain(cpu)
    stream = service.run_process(handle)
    first = await anext(stream)
    await asyncio.wait_for(cpu.hang_entered.wait(), timeout=2)
    assert probe.stop().cancelled is True
    events = [first, *[event async for event in stream]]
    assert error_code(events) == "patchouli.interaction.finalization_failed"
    history = sessions.get(workspace, handle.session_id)
    assert [(t.payload.outcome, t.payload.reply_text) for t in history.turns] == [
        (reported, final_text)
    ]
    assert history.active_process_id is None


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["failed", "completed", "cancelled"])
async def test_delivery_failure_preserves_output_and_cpu_outcome(status):
    """三种结局统一封口，失败/取消不被改写为 completed。"""
    service, handle, sessions, workspace, probe = await completion_chain(
        ScriptedCPU(
            result=make_cpu_result(
                status=status,
                final_text="已有输出",
                compaction_checkpoint=make_compaction_checkpoint(reduced_through="old"),
            )
        ),
        seed_history=True,
    )
    events = [event async for event in service.run_process(handle)]
    saved = sessions.get(workspace, handle.session_id)
    assert error_code(events) == "patchouli.interaction.finalization_failed"
    assert saved.turns[-1].payload.outcome == status
    assert saved.turns[-1].payload.reply_text == "已有输出"
    assert saved.turns[-1].topic_id is None
    assert saved.active_process_id is None
    assert saved.compaction_checkpoint.reduced_through == "old"
    assert "compaction_checkpoint" not in events[-1]["data"]


@pytest.mark.asyncio
async def test_alice_context_guard_seals_tool_output_as_failed_turn(tmp_path):
    """真实 Alice 读入大文件后由守卫结束，经 CPU 端口保留 failed 会话和工具原文。"""
    from hivememory.alice.system import AliceSystem
    from hivememory.config.alice import AgentRuntimeConfig, AliceConfig
    from tests.helpers.alice import StaticModelResolver
    from tests.helpers.llm import CallbackLLMService
    from tests.helpers.operations import OperationsHarness

    content = "x" * 20000
    (tmp_path / "large.txt").write_text(content)
    config = AliceConfig(runtime=AgentRuntimeConfig(default_context_window=36000, safety_margin=0))
    config.koakuma.workspace_path = str(tmp_path)
    config.koakuma.mtp_prompt.enabled = False

    async def read_large_file(_messages, _params):
        yield '⟪ RUN | sys_read_file | path="large.txt" ⟫'

    llm = CallbackLLMService(stream=read_large_file)
    alice = AliceSystem(
        config,
        operation_entry=OperationsHarness().entry,
        llm_service=llm,
        model_registry=StaticModelResolver(),
    )
    await alice.start()
    try:
        service, handle, sessions, workspace, probe = await completion_chain(alice.cpu_port)
        events = [event async for event in service.run_process(handle)]
        assert error_code(events) == "patchouli.interaction.finalization_failed"
        turns = sessions.get(workspace, handle.session_id).turns
        assert len(turns) == 1
        assert turns[0].payload.outcome == "failed"
        assert content in turns[0].payload.turn_events[-1].result
        assert len(llm.calls) == 1
    finally:
        await alice.stop()


@pytest.mark.asyncio
async def test_empty_terminal_does_not_create_turn_and_done_omits_text():
    """无输出结果不能污染历史；空 final_text 不得覆盖客户端已显示的内容。

    无输出判断位于终态分派之前，各终态的 done 投影由流程单测逐一覆盖；
    这里用 cancelled 验证空输出不改变已有历史。
    """
    service, handle, sessions, workspace, probe = await completion_chain(
        ScriptedCPU(
            result=make_cpu_result(
                status="cancelled",
                final_text="",
                compaction_checkpoint=make_compaction_checkpoint(reduced_through="old"),
                turn_events=[TurnEvent(kind="user_message", sequence=0, content="请继续分析")],
            )
        ),
        seed_history=True,
    )
    events = [event async for event in service.run_process(handle)]
    assert "final_text" not in events[-1]["data"]
    saved = sessions.get(workspace, handle.session_id)
    assert [turn.interaction_id for turn in saved.turns] == ["old"]
    assert saved.compaction_checkpoint.reduced_through == "old"
    assert "compaction_checkpoint" not in events[-1]["data"]


@pytest.mark.asyncio
async def test_stop_after_cpu_terminal_keeps_completed_outcome():
    """CPU 已返回 completed、进程尚未恢复时到达的停止，不把完整回复改记为中断。"""
    cpu = ScriptedCPU(result=make_cpu_result(final_text="完整答案"))
    service, handle, sessions, workspace, probe = await completion_chain(cpu)
    run = asyncio.create_task(_collect(service.run_process(handle)))
    await asyncio.wait_for(cpu.result_returning.wait(), timeout=2)
    assert probe.stop().cancelled is True
    assert error_code(await run) == "patchouli.interaction.finalization_failed"
    turns = sessions.get(workspace, handle.session_id).turns
    assert [t.payload.outcome for t in turns] == ["completed"]


@pytest.mark.asyncio
async def test_delivery_leaving_after_cpu_terminal_discards_turn_but_accepts_checkpoint():
    """CPU 已返回带检查点的终态后交付方离开：本轮丢弃不写会话，检查点仍被接受。"""
    checkpoint = make_compaction_checkpoint(reduced_through="old")
    cpu = ScriptedCPU(result=make_cpu_result(compaction_checkpoint=checkpoint))
    service, handle, sessions, workspace, probe = await completion_chain(cpu, seed_history=True)
    stream = service.run_process(handle)
    await anext(stream)
    await asyncio.wait_for(cpu.result_returning.wait(), timeout=2)
    await stream.aclose()
    await service.close_process(handle)
    saved = sessions.get(workspace, handle.session_id)
    assert saved.compaction_checkpoint == checkpoint
    assert [turn.interaction_id for turn in saved.turns] == ["old"]
    assert saved.active_process_id is None


async def _collect(stream):
    return [event async for event in stream]


@pytest.mark.asyncio
async def test_shutdown_stops_streaming_process_and_discards_partial_output(caplog):
    """关闭以 system_shutdown 停止进程并等待它在自己的 task 中收尾；部分输出不入会话、不提交。"""
    cpu = ScriptedCPU(
        events=[{"event": "token", "data": {"content": "半截"}}],
        hang_before_result=True,
        cancelled_result=make_cpu_result(status="cancelled", final_text="半截"),
    )
    service, handle, sessions, workspace, probe = await completion_chain(cpu)
    subscriber = asyncio.create_task(_collect(service.run_process(handle)))
    await asyncio.wait_for(cpu.hang_entered.wait(), timeout=2)
    with caplog.at_level(logging.WARNING):
        await service.shutdown()
    session = sessions.get(workspace, handle.session_id)
    assert (session.active_process_id, session.turns) == (None, ())
    done = (await subscriber)[-1]["data"]
    assert (done["status"], done["reason"]) == ("cancelled", "system_shutdown")
    assert "final_text" not in done
    assert cpu.finished is True
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == []


@pytest.mark.asyncio
async def test_shutdown_hard_cancels_process_that_does_not_stop_in_time(caplog):
    """停止后未在等待上限内结束的进程被硬取消，照常收尾并释放会话认领。"""
    cpu = ScriptedCPU(
        events=[{"event": "token", "data": {"content": "半截"}}],
        hang_before_result=True,
        linger_on_cancel=True,
    )
    service, handle, sessions, workspace, probe = await completion_chain(
        cpu, shutdown_wait_seconds=0
    )
    subscriber = asyncio.create_task(_collect(service.run_process(handle)))
    await asyncio.wait_for(cpu.hang_entered.wait(), timeout=2)
    with caplog.at_level(logging.WARNING):
        await service.shutdown()
    assert sessions.get(workspace, handle.session_id).active_process_id is None
    assert cpu.finished is True
    assert probe.stop().status == "not_found"
    assert any("硬取消" in r.getMessage() for r in caplog.records)
    assert [event["event"] for event in await subscriber] == ["process_id", "memory_refs", "token"]


@pytest.mark.asyncio
async def test_shutdown_closes_registered_process_that_never_ran():
    """注册后从未运行的进程没有交付方，关闭时直接收口并释放认领。"""
    service, handle, sessions, workspace, probe = await completion_chain(
        ScriptedCPU(result=make_cpu_result())
    )
    await service.shutdown()
    assert sessions.get(workspace, handle.session_id).active_process_id is None
    assert probe.stop().status == "not_found"


@pytest.mark.asyncio
@pytest.mark.parametrize("close_mode", ["delivery_left", "user_stop", "hard_cancel"])
async def test_closing_cpu_accepts_old_history_checkpoint_before_releasing_claim(close_mode):
    """交付方离开、用户停止与硬取消都保存 CPU 返回的旧轮次视图，且不新增空轮次。

    硬取消时 CPU 在最外层把取消转换为返回值：进程仍接受其中的检查点，并把
    取消继续向上传播，不交付终态。
    """
    checkpoint = make_compaction_checkpoint(
        reduced_through="old", summarized_through="old", summary="已完成的接力摘要"
    )
    cpu = ScriptedCPU(
        events=[{"event": "context_compaction", "data": {"status": "completed"}}],
        hang_before_result=True,
        linger_on_cancel=close_mode == "hard_cancel",
        cancelled_result=make_cpu_result(
            status="cancelled", final_text="", compaction_checkpoint=checkpoint
        ),
    )
    service, handle, sessions, workspace, probe = await completion_chain(
        cpu, seed_history=True, shutdown_wait_seconds=0
    )
    stream = service.run_process(handle)
    while (await anext(stream))["event"] != "context_compaction":
        pass
    await asyncio.wait_for(cpu.hang_entered.wait(), timeout=2)
    if close_mode == "delivery_left":
        await stream.aclose()
        await service.close_process(handle)
    elif close_mode == "hard_cancel":
        await service.shutdown()
        assert [event["event"] async for event in stream] == []
    else:
        probe.stop()
        events = [event async for event in stream]
        assert events[-1]["data"]["status"] == "cancelled"
    saved = sessions.get(workspace, handle.session_id)
    assert saved.compaction_checkpoint == checkpoint
    assert [turn.interaction_id for turn in saved.turns] == ["old"]
    assert saved.active_process_id is None


@pytest.mark.asyncio
async def test_rejected_checkpoint_does_not_prevent_saving_the_current_turn(caplog):
    """拒绝覆盖本轮或外部轮次的游标只发告警，正常回复仍写入会话。"""
    cpu = ScriptedCPU(
        result=make_cpu_result(
            compaction_checkpoint=make_compaction_checkpoint(reduced_through="partial")
        )
    )
    service, handle, sessions, workspace, probe = await completion_chain(cpu, seed_history=True)
    with caplog.at_level(logging.WARNING):
        events = await collect_events(service, handle)
    assert error_code(events) == "patchouli.interaction.finalization_failed"
    saved = sessions.get(workspace, handle.session_id)
    assert saved.compaction_checkpoint is None
    assert [turn.interaction_id for turn in saved.turns] == ["old", "partial"]
    assert any("拒绝会话压缩检查点" in record.message for record in caplog.records)


@pytest.mark.asyncio
async def test_unavailable_alice_fails_process_releases_session_and_submits_nothing():
    """CPU 未启动时执行失败：释放会话认领，不写入会话，也不提交交互。"""
    from hivememory.alice import AliceSystem
    from hivememory.config.alice import AliceConfig
    from tests.helpers.llm import ScriptedLLMService
    from tests.helpers.operations import OperationsHarness

    alice = AliceSystem(
        AliceConfig(), operation_entry=OperationsHarness().entry, llm_service=ScriptedLLMService()
    )
    service, handle, sessions, workspace, probe = await completion_chain(alice.cpu_port)
    events = [event async for event in service.run_process(handle)]
    assert events[-1] == {"event": "error", "data": {"message": "系统错误，请检查后端服务器"}}
    saved = sessions.get(workspace, handle.session_id)
    assert saved.turns == ()
    assert saved.active_process_id is None
    assert probe.stop().status == "not_found"
