"""任务进程执行器 — 所有进程共用的四阶段编排骨架。

Gateway 分析输入，PREPARE 分配 CPU，Actor 返回的输出在 FINALIZE 写入会话。
会话与话题时间线分别确认，只有会话落地不能报告交互已经交付。

执行器跨进程共享、不持有任何进程的状态：它只持有编排依赖，每次运行与
关闭都以 :class:`TaskProcess` 为参数，进程的全部状态（进程记录、任务参数、
工作集、线程表、输出通道）都在进程上。执行器经进程记录使用注册时认证的两个
工作 actor 与事件发布器；进程 task 的创建、进程的登记与注销由注册入口
（``workspace.process.service``）负责。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.components.trace_context import (
    reset_trace_context,
    set_trace_context,
)
from hivememory.core.errors import WorkspaceDomainError
from hivememory.core.models import (
    IdentityScope,
    final_assistant_message,
)
from hivememory.core.protocol.gateway import (
    GatewayIngressMode,
    GatewaySessionTurn,
)
from hivememory.core.protocol.models import ConversationTurn
from hivememory.core.protocol.sealing import seal_interaction
from hivememory.gateway.contracts import GatewayPublicRoutes
from hivememory.workspace.authorization import WorkspaceOperationAuthorizer
from hivememory.workspace.contracts import (
    CPUExecutionResult,
    CPUExecutionStatus,
    CPUInputManifest,
    CPUPort,
)
from hivememory.workspace.contracts.errors import ActiveInteractionFinalizationError
from hivememory.workspace.contracts.threads import ExecutionThread
from hivememory.workspace.process.allocation import CPUAllocator
from hivememory.workspace.process.command_terminal import command_terminal
from hivememory.workspace.process.outputs import (
    ActorEvent,
    CommandCompleted,
    Finalizing,
    InputsAllocated,
    ProcessFailed,
    ProcessStarted,
    RunCancelled,
    RunCompleted,
    RunFailed,
    TerminalOutput,
)
from hivememory.workspace.process.table import (
    CLIENT_DISCONNECTED_STOP_REASON,
    ProcessOutcome,
    ProcessPhase,
    ProcessRecord,
)
from hivememory.workspace.process.task_process import TaskProcess
from hivememory.workspace.process.threads import ProcessThreads
from hivememory.workspace.sessions import ConversationSessionService

logger = logging.getLogger(__name__)


class _ProcessCancelled(Exception):  # noqa: N818 - 设计要求使用私有领域分支名
    """进程编排内部的用户 stop 分支。"""

    def __init__(self, phase: ProcessPhase, reason: str) -> None:
        super().__init__(f"{phase.value} cancelled: {reason}")
        self.phase = phase
        self.reason = reason


async def _run_interruptible(
    control: ProcessRecord,
    phase: ProcessPhase,
    operation_factory: Callable[[], Awaitable[Any]],
) -> Any:
    """用进程编排自有 child task 包装一个可中断阶段。

    停止请求只取消这个 child task，在此翻译为 :class:`_ProcessCancelled`；
    进程 task 自身被取消（系统关闭的硬取消）时按进入时记录的
    ``cancelling()`` 识别，原样向上传播。child task 可能把取消转换为返回值
    （CPU 在最外层这样做），这时等待方的取消请求会随之丢失，因此 child task
    正常结束后同样按 ``cancelling()`` 判断，重新抛出硬取消。
    """
    owner_task = asyncio.current_task()
    if owner_task is None:
        raise RuntimeError("_run_interruptible 必须运行在 asyncio task 中")
    entry_cancelling = owner_task.cancelling()

    if control.outcome is ProcessOutcome.STOP_REQUESTED:
        raise _ProcessCancelled(phase, control.stop_reason or "user_requested")

    async def invoke() -> Any:
        return await operation_factory()

    task = asyncio.create_task(invoke())
    control.bind_phase(phase, task)
    try:
        result = await task
        if owner_task.cancelling() > entry_cancelling:
            raise asyncio.CancelledError
        if control.outcome is ProcessOutcome.STOP_REQUESTED:
            raise _ProcessCancelled(
                phase,
                control.stop_reason or "user_requested",
            )
        return result
    except asyncio.CancelledError:
        if owner_task.cancelling() > entry_cancelling:
            raise
        if control.outcome is ProcessOutcome.STOP_REQUESTED and control.active_task is task:
            raise _ProcessCancelled(
                phase,
                control.stop_reason or "user_requested",
            ) from None
        raise
    finally:
        control.unbind_phase(task)


@dataclass
class _ReturnedResult:
    """Actor 子 task 与阶段函数共享的局部状态：CPU 返回的终态结果。

    子 task 结束后，停止（晚于 CPU 返回才被识别）与硬取消都会以异常离开
    ``_run_interruptible``，子 task 的返回值随之丢失；阶段函数改从这里取回。
    """

    result: CPUExecutionResult | None = None


class TaskProcessRunner:
    """任务进程执行器：四阶段编排骨架与关闭流程，跨进程共享。

    :meth:`run` 是唯一的编排骨架，:meth:`close` 是唯一的关闭流程；两者都
    以进程为参数、都运行在进程 task 中，执行器自身不保存任何进程的状态。
    执行器与 ``CPUAllocator`` 由组合根构建并注入注册入口。

    Gateway、Profile 与附件使用系统 root 授权。工作 actor 和 scope 不进入 CPU 输入清单。
    """

    def __init__(
        self,
        global_bus: GlobalSystemBus,
        *,
        cpu: CPUPort,
        sessions: ConversationSessionService,
        allocator: CPUAllocator,
        operation_authorizer: WorkspaceOperationAuthorizer,
        threads: ProcessThreads,
        gateway_request_timeout_ms: int = 8000,
        gateway_session_turn_limit: int = 3,
    ) -> None:
        self._sessions = sessions
        self._bus = global_bus
        self._cpu = cpu
        self._allocator = allocator
        self._authorizer = operation_authorizer
        self._threads = threads
        self._gateway_request_timeout_ms = gateway_request_timeout_ms
        self._gateway_session_turn_limit = gateway_session_turn_limit

    # ========== 编排骨架 ==========

    async def run(self, process: TaskProcess) -> None:
        """在进程 task 中按四阶段顺序推进，把终态产出写入输出通道；结束时执行 :meth:`close`。

        停止与普通异常都收口为终态产出，只有硬取消以 ``CancelledError`` 结束；
        无论哪种结局，关闭流程都在 ``finally`` 中执行一次。
        """
        trace_tokens = set_trace_context(process.trace_id, "TaskProcess", "foreground")
        try:
            await process.outputs.send(await self._execute(process))
        finally:
            try:
                await self.close(process)
            finally:
                reset_trace_context(trace_tokens)

    async def _execute(self, process: TaskProcess) -> TerminalOutput:
        """推进各阶段，把停止与普通异常收口为终态产出；硬取消原样传播。

        进程每记录一次终态（``record.mark_*``）都紧接着返回终态产出，返回
        之后直到写入通道都没有会挂起的 ``await``：终态是否已经写入因此由
        进程记录的终态推出。
        """
        record = process.record
        events = record.events
        try:
            return await self._run_stages(process)
        except _ProcessCancelled as cancelled:
            record.mark_cancelled()
            events.cancelled(record, phase=cancelled.phase)
            return RunCancelled(reason=record.stop_reason or "user_requested")
        except Exception as exc:
            if isinstance(exc, WorkspaceDomainError):
                logger.warning(
                    "任务进程领域错误: process_id=%s code=%s details=%s",
                    record.process_id,
                    exc.code,
                    exc.details,
                )
            else:
                logger.exception("任务进程异常: process_id=%s", record.process_id)
            record.mark_failed()
            events.failed(record, exc)
            return ProcessFailed(exc)

    async def _run_stages(self, process: TaskProcess) -> TerminalOutput:
        """四阶段的主路径：停止以 :class:`_ProcessCancelled` 结束，异常原样抛出。"""
        record = process.record
        request = process.request
        events = record.events
        await process.outputs.send(ProcessStarted())

        # ---- Gateway：可被 stop 中断 ----
        record.enter_phase(ProcessPhase.GATEWAY)
        events.status(record)
        # Gateway 面对的话题属于 Workspace，与 Agent 无关：由系统以 root
        # 授权执行，执行者是否持有 READ 不影响这次系统编排。
        gateway_scope = self._root_scope(process)
        gateway_result = await _run_interruptible(
            record,
            ProcessPhase.GATEWAY,
            lambda: self._bus.request(
                GatewayPublicRoutes.PROCESS,
                message=request.message,
                identity_scope=gateway_scope,
                ingress_mode=GatewayIngressMode.ACTIVE_CHAT,
                session_turns=tuple(
                    _gateway_session_turn(t)
                    for t in self._sessions.get(request.target_workspace, request.session_id).turns[
                        -self._gateway_session_turn_limit :
                    ]
                ),
                request_timeout_ms=self._gateway_request_timeout_ms,
                designated_topic_id=request.designated_topic_id,
            ),
        )
        if gateway_result.kind == "command":
            # 命令只解析不执行：解析结果在这里转换为命令终态，命令不可用
            # 是命令自身的终态，进程仍按 completed 结局收口。
            command_result = command_terminal(gateway_result.command_parse_result)
            record.mark_completed()
            events.command_completed(record, command_id=command_result.command_id)
            return CommandCompleted(command_result)

        # ---- PREPARE：在 Profile 读取后和进入 Actor 之前检查 stop ----
        thread, manifest = await self._prepare(process)
        await process.outputs.send(InputsAllocated(memories=()))

        # ---- Actor 执行：可被 stop 中断；交互事件经输出通道逐条转交 ----
        execution_result = await self._run_actor(process, manifest, thread)
        # 交付方离开或系统关闭时丢弃本轮；用户停止晚于 CPU 终态时沿用 CPU
        # 的结局，不把完整回复改记为 cancelled。
        if record.discards_output:
            raise _ProcessCancelled(
                record.phase, record.stop_reason or CLIENT_DISCONNECTED_STOP_REASON
            )
        if execution_result.has_output:
            self._save_turn(process, execution_result)
            await process.outputs.send(Finalizing())
            # 会话原文已经保存，但尚无交互接收方。不能将 CPU 的成功当成交付成功。
            raise ActiveInteractionFinalizationError(
                interaction_id=record.process_id,
                stage="interaction_admission",
                reason="admission_unavailable",
            )

        self._mark_execution_terminal(process, execution_result)
        if execution_result.status is CPUExecutionStatus.CANCELLED:
            return RunCancelled(
                reason=record.stop_reason or "user_requested",
                execution_result=execution_result,
            )
        if execution_result.status is CPUExecutionStatus.FAILED:
            return RunFailed(execution_result)
        return RunCompleted(execution_result=execution_result)

    async def _prepare(self, process: TaskProcess) -> tuple[ExecutionThread, CPUInputManifest]:
        """读取执行图纸、派生主线程并准备附件。进入 Actor 前再次确认未收到停止请求。"""
        record = process.record
        request = process.request
        working_set = process.working_set
        record.enter_phase(ProcessPhase.PREPARE)
        # 加载哪份图纸取自认证得到的执行者，不取自请求输入。
        agent_profile = await self._allocator.resolve_agent_profile(
            agent_id=record.actor.actor.agent_id,
            system_actor=record.system_actor,
            target_workspace=request.target_workspace,
        )
        if record.outcome is ProcessOutcome.STOP_REQUESTED:
            raise _ProcessCancelled(ProcessPhase.PREPARE, record.stop_reason or "user_requested")
        thread = self._threads.derive_main(process, agent_profile)
        # 可用 agent 列表：已启用且能通过 CALL 准入的 agent，每轮重新读取，
        # Profile 文件的改动因此在下一轮生效。
        available_agents = self._threads.admitted_profiles(
            thread.handle,
            await self._allocator.list_enabled_agents(
                system_actor=record.system_actor,
                target_workspace=request.target_workspace,
            ),
        )

        session = self._sessions.get(request.target_workspace, request.session_id)
        manifest = self._allocator.allocate(
            working_set,
            process_id=record.process_id,
            labels=record.labels,
            user_message=request.message,
            agent_profile=agent_profile,
            available_agents=available_agents,
            memories=(),
            storage_available=False,
            selections=list(request.attachments),
            session_history=session.turns,
            compaction_checkpoint=session.compaction_checkpoint,
            system_actor=record.system_actor,
            target_workspace=request.target_workspace,
        )

        if record.outcome is ProcessOutcome.STOP_REQUESTED:
            raise _ProcessCancelled(ProcessPhase.PREPARE, record.stop_reason or "user_requested")
        return thread, manifest

    async def _run_actor(
        self, process: TaskProcess, manifest: CPUInputManifest, thread: ExecutionThread
    ) -> CPUExecutionResult:
        """Actor 阶段：把主线程交给 CPU，在一个可中断子 task 中等待它，返回本轮采用的结果。

        子 task 直接等待 CPU 端口的 ``execute``，交互事件经 sink 写入输出
        通道；停止取消子 task 时，无论 CPU 在等模型还是阻塞在通道写入上，
        都立即生效。结果的取舍：CPU 以返回值表达停止后的结局，返回之后进程
        以它为准，不再按停止标志改写为取消；CPU 原样传播取消、没有结果时按
        无输出的取消传播。

        主线程在 PREPARE 派生。子线程随 CALL 返回由 CPU 结束；全部线程只在本
        阶段的 ``finally`` 中兜底结束一次（关闭流程只是再兜底）；停止被接受时
        线程已随之结束，迟到的提交在此之前就被拒绝。检查点也只在这里接受一次：
        结束线程之后、判断丢弃与有无输出之前。普通执行异常没有可接受的结果。
        进程 task 被硬取消而 CPU 把取消转换为返回值时，先结束线程、接受其中
        已完成的检查点，再重新抛出取消。
        """
        record = process.record
        record.enter_phase(ProcessPhase.ACTOR)
        record.events.status(record)
        returned = _ReturnedResult()

        async def publish(event: dict[str, Any]) -> None:
            await process.outputs.send(ActorEvent(event))

        async def drive() -> None:
            returned.result = await self._cpu.execute(
                manifest,
                thread=thread,
                model_selection=process.request.model_selection,
                events=publish,
            )

        try:
            await _run_interruptible(record, ProcessPhase.ACTOR, drive)
        except _ProcessCancelled:
            # 停止：CPU 返回的结局优先（停止晚于 CPU 终态时仍是 CPU 的结局）；
            # CPU 没有返回结果时按无输出取消。
            if returned.result is None:
                raise
            return returned.result
        finally:
            # 先结束全部线程，再接受检查点；两者都先于封口、会话写回与
            # 终态交付，硬取消时先于重新抛出取消。
            self._threads.end_all(process)
            self._accept_checkpoint(process, returned.result)
        # drive 正常结束时已经写入 CPU 返回的结果。
        assert returned.result is not None
        return returned.result

    def _save_turn(self, process: TaskProcess, execution_result: CPUExecutionResult) -> None:
        """封口并写入会话。进入 FINALIZE 到写入完成之间没有挂起点，断连不能撤回这一轮。"""
        record = process.record
        payload = seal_interaction(
            turn_events=execution_result.turn_events,
            model_used=execution_result.model_used,
            used_attachments=process.working_set.used_attachments,
            outcome=execution_result.status.value,
            final_text=execution_result.final_text,
        )
        if not record.try_enter_finalizing():
            raise _ProcessCancelled(record.phase, record.stop_reason or "user_requested")
        record.events.status(record)
        self._sessions.append(
            process.request.target_workspace,
            process.request.session_id,
            process_id=record.process_id,
            agent_id=record.labels.agent_id,
            payload=payload,
            topic_id=None,
        )

    @staticmethod
    def _mark_execution_terminal(process: TaskProcess, result: CPUExecutionResult) -> None:
        """无输出时按 CPU 结局发布终态；进程已有终态时不重复发布。"""
        record = process.record
        if record.is_terminal:
            return
        if result.status is CPUExecutionStatus.CANCELLED:
            record.mark_cancelled()
            record.events.cancelled(record)
        elif result.status is CPUExecutionStatus.FAILED:
            record.mark_failed()
            record.events.failed(record, failure_reason=result.failure_reason)
        else:
            record.mark_completed()
            record.events.completed(record)

    def _accept_checkpoint(self, process: TaskProcess, result: CPUExecutionResult | None) -> None:
        """同步接受 CPU 的历史视图；领域拒绝仅记录告警，不影响本轮收尾。

        检查点只覆盖已封口的旧轮次，接受不依赖本轮有输出或交付方仍在线；
        只由 Actor 阶段调用一次。
        """
        if result is None or result.compaction_checkpoint is None:
            return
        try:
            self._sessions.accept_checkpoint(
                process.request.target_workspace,
                process.request.session_id,
                process_id=process.record.process_id,
                checkpoint=result.compaction_checkpoint,
            )
        except WorkspaceDomainError:
            logger.warning(
                "拒绝会话压缩检查点：process_id=%s session_id=%s",
                process.record.process_id,
                process.request.session_id,
                exc_info=True,
            )

    def _root_scope(self, process: TaskProcess) -> IdentityScope:
        """以进程记录的系统 root 工作 actor 对任务目标 workspace 执行 root 授权。

        返回操作授权者组装的可信 scope，供紧随的系统阶段路由使用；授权失败
        沿异常路径按进程失败收口。
        """
        return self._authorizer.authorize_root(
            process.record.system_actor,
            process.request.target_workspace,
        )

    # ========== 关闭流程 ==========

    async def close(self, process: TaskProcess) -> None:
        """补全终态、结束线程并释放租借。硬取消和从未运行的进程也走同一路径。"""
        record = process.record
        working_set = process.working_set
        if not record.is_terminal:
            record.mark_cancelled()
            record.events.closed_before_terminal(record)

        self._threads.end_all(process)
        # 附件文本在 CPU 分配时已编译进清单，Actor 执行不再读取租借内容。
        self._allocator.release(working_set)


def _gateway_session_turn(turn: ConversationTurn) -> GatewaySessionTurn:
    """会话的一轮交给 Gateway 时的样子：用户消息与最后一条助手消息，与外部 harness 上传的最近几轮
    相同；不在这里截，路由与查询分析渲染时各自截到自己的长度。"""
    return GatewaySessionTurn(
        user_message=turn.payload.user_message,
        assistant_text=final_assistant_message(turn.payload.turn_events),
        topic_id=turn.topic_id,
    )


__all__ = ["TaskProcessRunner"]
