"""任务进程测试的装配辅助。

与生产组合根同构。执行器负责 Gateway 决策、CPU 分配与会话写回。CPU 持有真实
操作入口，以每次执行收到的线程句柄绑定提交函数。注册入口
``TaskProcessService`` 只持有执行器与生命周期依赖（认证网关、系统自身的
principal、取消的 root 授权、事件发布器）。
"""

from __future__ import annotations

import asyncio
from typing import Any

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.config.attachments import AttachmentCompilerConfig
from hivememory.config.workspace import WorkspaceSessionConfig
from hivememory.core.access import CallerPrincipal
from hivememory.core.ports.workspace_assets import WorkspaceAssetReaderPort
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.system.access import LOCAL_ADAPTER, SYSTEM_PRINCIPAL_ID
from hivememory.workspace.assets.store import InMemoryWorkspaceAssetStore
from hivememory.workspace.authentication import ActorAuthenticationGateway
from hivememory.workspace.authorization import WorkspaceOperationAuthorizer
from hivememory.workspace.capability.actor.agent_profiles import ActorAgentService
from hivememory.workspace.capability.actor.memory import ActorMemoryService
from hivememory.workspace.capability.backing import BusCanonicalReadBackend
from hivememory.workspace.capability.operations import WorkspaceOperationEntry
from hivememory.workspace.contracts import CPUPort, OperationEntry
from hivememory.workspace.process.allocation import CPUAllocator
from hivememory.workspace.process.runner import TaskProcessRunner
from hivememory.workspace.process.service import ProcessHandle, TaskProcessService
from hivememory.workspace.process.table import ProcessTable
from hivememory.workspace.process.threads import ProcessThreads
from hivememory.workspace.read_view import WorkspaceReadView
from hivememory.workspace.sessions import ConversationSessionService
from tests.helpers.cpu import ScriptedCPU
from tests.helpers.workspace import INTENT_RECORD_FILE, INTENT_RETENTION


async def _no_agent_profiles():
    """没有 Profile 文件：可用 agent 列表为空。"""
    return []


def make_task_process_service(
    global_bus: Any,
    *,
    cpu: CPUPort,
    access_gateway: ActorAuthenticationGateway,
    operation_authorizer: WorkspaceOperationAuthorizer,
    event_publisher: RuntimeEventPublisher | None = None,
    asset_reader: WorkspaceAssetReaderPort | None = None,
    attachment_compiler_config: AttachmentCompilerConfig | None = None,
    workspace_read_view: WorkspaceReadView | None = None,
    operation_entry: OperationEntry | None = None,
    process_table: ProcessTable | None = None,
    sessions: ConversationSessionService | None = None,
    gateway_session_turn_limit: int = 3,
    shutdown_wait_seconds: float = 10.0,
) -> TaskProcessService:
    """按生产顺序装配能力与操作入口，再构建 CPU 分配器、执行器与注册入口。

    注册入口与生产一样以系统自身的 principal 经 ``local`` adapter 认证系统的
    root 工作 actor：认证网关须登记该 principal（``make_access_composition``
    缺省登记），Workspace 访问登记须有该用户 ``system`` 的记录。总线上没有
    Profile 列表路由时登记一个空列表：PREPARE 每轮都列出可用 agent，不关心
    这份列表的测试因此不必各自登记。
    """
    if (
        isinstance(global_bus, GlobalSystemBus)
        and PatchouliRoutes.AGENT_PROFILE_LIST not in global_bus.list_routes()
    ):
        global_bus.register(PatchouliRoutes.AGENT_PROFILE_LIST, _no_agent_profiles)
    runtime = workspace_read_view or WorkspaceReadView(
        backing=BusCanonicalReadBackend(global_bus),
        atom_capacity=64,
        intent_record_file=INTENT_RECORD_FILE,
        intent_retention=INTENT_RETENTION,
    )
    table = process_table if process_table is not None else ProcessTable()
    threads = ProcessThreads(
        table,
        admission=access_gateway,
        authorizer=operation_authorizer,
    )
    memory = ActorMemoryService(
        operation_authorizer=operation_authorizer,
        memory_reader=runtime.memory,
    )
    agent = ActorAgentService(
        operation_authorizer=operation_authorizer,
        profile_reader=runtime.profiles,
    )
    entry = operation_entry or WorkspaceOperationEntry(memory, agent=agent, threads=threads)
    if isinstance(cpu, ScriptedCPU):
        cpu.bind_operation_entry(entry)
    allocator = CPUAllocator(
        operation_authorizer=operation_authorizer,
        profile_reader=runtime.profiles,
        asset_reader=asset_reader or InMemoryWorkspaceAssetStore(),
        attachment_compiler_config=attachment_compiler_config,
    )
    sessions = sessions or ConversationSessionService(WorkspaceSessionConfig())
    runner = TaskProcessRunner(
        global_bus,
        cpu=cpu,
        sessions=sessions,
        allocator=allocator,
        operation_authorizer=operation_authorizer,
        threads=threads,
        gateway_session_turn_limit=gateway_session_turn_limit,
    )
    return TaskProcessService(
        runner,
        process_table=table,
        sessions=sessions,
        access_gateway=access_gateway,
        operation_authorizer=operation_authorizer,
        system_principal=CallerPrincipal(SYSTEM_PRINCIPAL_ID),
        system_adapter=LOCAL_ADAPTER,
        event_publisher=event_publisher,
        shutdown_wait_seconds=shutdown_wait_seconds,
    )


async def collect_events(
    service: TaskProcessService, handle: ProcessHandle
) -> list[dict[str, Any]]:
    """经流式交付把进程运行到结束，返回全部流式事件；最后一项读出时进程已经关闭。"""
    return [event async for event in service.run_process(handle)]


def done_data(events: list[dict[str, Any]]) -> dict[str, Any]:
    """取流式交付终态 ``done`` 的数据；最后一项不是 ``done`` 时以实际事件失败。"""
    assert events[-1]["event"] == "done", events[-1]
    return events[-1]["data"]


def error_code(events: list[dict[str, Any]]) -> str | None:
    """取流式交付终态 ``error`` 的错误码：Workspace 领域错误带码，其余错误为 ``None``。"""
    assert events[-1]["event"] == "error", events[-1]
    return events[-1]["data"].get("code")


def process_state(table: ProcessTable, process_id: str) -> tuple[str, str, str | None] | None:
    """读取已登记进程的 (阶段, 结局, 停止原因)；未登记或已注销时为 ``None``。"""
    process = table.get(process_id)
    if process is None:
        return None
    record = process.record
    return record.phase.value, record.outcome.value, record.stop_reason


async def wait_for_process_exit(
    table: ProcessTable, process_id: str, *, timeout: float = 2.0
) -> None:
    """等待已启动进程的进程 task 结束，不请求停止；进程已注销时立即返回。"""
    process = table.get(process_id)
    if process is None:
        return
    if process.task is None:
        raise AssertionError(f"进程尚未启动: {process_id}")
    await asyncio.wait_for(asyncio.wait((process.task,)), timeout)


__all__ = [
    "collect_events",
    "done_data",
    "error_code",
    "make_task_process_service",
    "process_state",
    "wait_for_process_exit",
]
