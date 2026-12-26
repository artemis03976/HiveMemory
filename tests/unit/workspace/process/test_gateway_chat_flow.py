"""主动聊天任务进程的编排测试。

被测边界：``TaskProcessService`` 注册入口与编排在命令短路、Gateway 拒绝或被停止、
预检索授权失败这几条路径上的行为。注册经真实认证网关认证执行者与系统的 root 工作
actor（组合内显式登记）并返回进程句柄；预检索经真实操作入口以执行者授权；停止请求以
process_id 加 system 的工作 actor 注入；Actor 阶段以测试 CPU 替换 Alice（总线上不
注册 Alice 路由），Gateway 与 Profile 路由用 GlobalSystemBus 上的替身隔离。
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.components.events.bus import RecordingRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.core.access import WorkspaceOperation
from hivememory.core.constants import SYSTEM_AGENT_ID
from hivememory.core.contracts.runtime_events import RuntimeEventType
from hivememory.core.errors import AssetNotReadyError, ThreadEndedError
from hivememory.core.models import (
    ActorIdentity,
    WorkspaceIdentity,
)
from hivememory.core.protocol.gateway import (
    CommandExecutionStatus,
    CommandParseResult,
    CommandParseStatus,
    GatewayCommandOutcome,
    GatewayDecisionOutcome,
)
from hivememory.gateway.contracts import GatewayPublicRoutes
from hivememory.gateway.errors import DesignatedTopicUnavailableError
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.workspace.contracts import CPUExecutionStatus
from hivememory.workspace.contracts.operations import ResolveReferencesRequest
from hivememory.workspace.process.outputs import OUTPUT_CHANNEL_CAPACITY
from hivememory.workspace.process.service import ProcessHandle, TaskProcessService
from hivememory.workspace.process.table import ProcessTable
from hivememory.workspace.sessions import ConversationSessionService
from tests.helpers.chat_handoff import make_gateway_decision
from tests.helpers.cpu import ScriptedCPU, make_cpu_result
from tests.helpers.process import (
    collect_events,
    done_data,
    error_code,
    make_task_process_service,
    wait_for_process_exit,
)
from tests.helpers.workspace import (
    AccessTestComposition,
    make_access_composition,
    make_actor_access_record,
    make_workspace_identity,
)

_USER = "u1"
_AGENT = "omni_doll"


def _actor() -> ActorIdentity:
    """注册入口的 actor 声明（认证前不组装 IdentityScope）。"""
    return ActorIdentity(user_id=_USER, agent_id=_AGENT)


def _workspace() -> WorkspaceIdentity:
    """注册入口的请求进入 workspace 声明。"""
    return make_workspace_identity(owner_user_id=_USER)


def _composition(
    allowed_operations: list[WorkspaceOperation] | None = None,
) -> AccessTestComposition:
    """u1/omni_doll 与 u1 的 system 的访问组合：注册声明与取消请求方的认证来源。

    ``allowed_operations`` 缺省为全部 operation。
    """
    return make_access_composition(
        [
            make_actor_access_record(
                owner_user_id=_USER, agent_id=_AGENT, allowed_operations=allowed_operations
            ),
            make_actor_access_record(owner_user_id=_USER, agent_id=SYSTEM_AGENT_ID),
        ]
    )


async def _system_requestor(composition: AccessTestComposition):
    """取消请求方：与管理入口一样以 (user, system) 认证得到的工作 actor。"""
    return await composition.authenticate(agent_id=SYSTEM_AGENT_ID)


async def _service(
    bus: GlobalSystemBus,
    cpu: ScriptedCPU | None = None,
    process_table: ProcessTable | None = None,
    event_publisher: RuntimeEventPublisher | None = None,
    composition: AccessTestComposition | None = None,
    sessions: ConversationSessionService | None = None,
) -> tuple[TaskProcessService, AccessTestComposition]:
    """构造被测服务与配套认证组合：注册、系统阶段与取消使用同一网关/授权者实例。"""
    composition = composition or _composition()
    service = make_task_process_service(
        bus,
        cpu=cpu or ScriptedCPU(result=make_cpu_result()),
        access_gateway=composition.gateway,
        operation_authorizer=composition.authorizer,
        process_table=process_table,
        event_publisher=event_publisher,
        sessions=sessions,
    )
    return service, composition


async def _register(
    composition: AccessTestComposition,
    service: TaskProcessService,
    message: str,
    *,
    process_id: str,
    **kwargs,
) -> ProcessHandle:
    """按组合的默认声明注册进程：两阶段认证由注册入口完成。"""
    return await service.register_process(
        adapter="local",
        principal=composition.principal,
        actor=_actor(),
        workspace=_workspace(),
        process_id=process_id,
        message=message,
        **kwargs,
    )


async def _run_once(
    composition: AccessTestComposition,
    service: TaskProcessService,
    message: str,
    *,
    process_id: str,
    **kwargs,
) -> list[dict]:
    """注册并经流式交付运行到结束，返回全部流式事件。"""
    handle = await _register(composition, service, message, process_id=process_id, **kwargs)
    return await collect_events(service, handle)


def _decision_outcome(**overrides) -> GatewayDecisionOutcome:
    """常规 RAG 决定：缺省指向已有话题 ``topic-1``。"""
    return GatewayDecisionOutcome(decision=make_gateway_decision(**overrides))


def _command_outcome() -> GatewayCommandOutcome:
    """Gateway 命令只解析：/clear 的解析成功结果（不含任何执行产物）。"""
    return GatewayCommandOutcome(
        command_parse_result=CommandParseResult(
            command_id="system.clear",
            raw_input="/clear",
            name="/clear",
            tokens=["/clear"],
            matched_alias="/clear",
            parse_status=CommandParseStatus.MATCHED,
        )
    )


def _profile_route():
    """PATCHOULI_GET_AGENT_PROFILE 替身：返回 builtin omni_doll Profile。"""
    from hivememory.core.models import OMNI_DOLL_PROFILE

    async def route(agent_id, **_kwargs):
        return OMNI_DOLL_PROFILE

    return route


def _register_profile(bus: GlobalSystemBus) -> None:
    bus.register(PatchouliRoutes.GET_AGENT_PROFILE, _profile_route())


def _turn_bus() -> GlobalSystemBus:
    """Gateway 返回常规决定、Profile 返回内置图纸的总线。"""
    bus = GlobalSystemBus()
    bus.register(GatewayPublicRoutes.PROCESS, AsyncMock(return_value=_decision_outcome()))
    _register_profile(bus)
    return bus


@pytest.mark.asyncio
async def test_command_short_circuits_patchouli_and_cpu() -> None:
    """命令只解析不执行：进程把解析结果转为"暂不可用"终态，只发出 command_result 与 done，
    不解析 Profile、不检索、不调用 CPU。"""
    bus = GlobalSystemBus()
    gateway = AsyncMock(return_value=_command_outcome())
    bus.register(GatewayPublicRoutes.PROCESS, gateway)
    agent_list = AsyncMock(return_value=[])
    bus.register(PatchouliRoutes.AGENT_PROFILE_LIST, agent_list)
    cpu = ScriptedCPU(result=make_cpu_result())

    service, composition = await _service(bus, cpu)
    events = await _run_once(composition, service, "/clear", process_id=f"process_{uuid4().hex}")

    assert [event["event"] for event in events] == ["process_id", "command_result", "done"]
    command_result = events[1]["data"]
    assert command_result["command_id"] == "system.clear"
    assert command_result["status"] == CommandExecutionStatus.NOT_IMPLEMENTED.value
    assert command_result["error_code"] == "command.unavailable"
    assert command_result["client_action"] is None
    assert done_data(events)["final_text"] == "系统指令 /clear 暂不可用。"
    assert cpu.calls == []
    agent_list.assert_not_awaited()
    assert bus.list_routes() == [
        GatewayPublicRoutes.PROCESS,
        PatchouliRoutes.AGENT_PROFILE_LIST,
    ]


@pytest.mark.asyncio
async def test_designated_topic_reaches_gateway_and_its_rejection_submits_nothing() -> None:
    """用户指定的话题交给 Gateway；Gateway 拒绝时这一轮以错误码失败，不提交交互。"""
    bus = GlobalSystemBus()
    gateway = AsyncMock(side_effect=DesignatedTopicUnavailableError(details={"topic_id": "t-gone"}))
    bus.register(GatewayPublicRoutes.PROCESS, gateway)
    _register_profile(bus)
    service, composition = await _service(bus, ScriptedCPU())

    events = await _run_once(
        composition, service, "问题", process_id="process-designated", designated_topic_id="t-gone"
    )

    assert gateway.await_args.kwargs["designated_topic_id"] == "t-gone"
    assert error_code(events) == "gateway.topic.designated_unavailable"


@pytest.mark.asyncio
async def test_gateway_cancellation_maps_to_cancelled_agent_outcomes() -> None:
    bus = GlobalSystemBus()
    started = asyncio.Event()

    async def gateway(**_kwargs):
        started.set()
        await asyncio.Event().wait()

    bus.register(GatewayPublicRoutes.PROCESS, gateway)
    service, composition = await _service(bus)
    requestor = await _system_requestor(composition)
    handle = await _register(composition, service, "问题", process_id="process-gateway")

    task = asyncio.create_task(collect_events(service, handle))
    await started.wait()
    stop_result = service.cancel_process("process-gateway", actor=requestor)
    events = await task

    assert stop_result.cancelled is True
    assert done_data(events)["status"] == CPUExecutionStatus.CANCELLED.value


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked_on", ["cpu", "channel"])
async def test_actor_stop_takes_effect_while_waiting_on_cpu_or_channel(blocked_on: str) -> None:
    """Actor 中的停止立即生效：子 task 在等 CPU 的下一项，或因订阅者暂停阻塞在通道写入上。

    订阅者读到 process_id 后不再读取；通道写满时 CPU 不会被继续推进（背压），
    停止仍取消子 task、关闭 CPU 输出流，并按 Actor 阶段以取消收口，不提交交互。
    """
    bus = _turn_bus()
    token = {"event": "token", "data": {"content": "late"}}
    cpu = ScriptedCPU(
        events=[token] * (1 if blocked_on == "cpu" else OUTPUT_CHANNEL_CAPACITY + 1),
        result=make_cpu_result(),
        hang_before_result=True,
    )
    sink = RecordingRuntimeEventSink()
    table = ProcessTable()
    service, composition = await _service(
        bus, cpu, process_table=table, event_publisher=RuntimeEventPublisher(sink)
    )
    requestor = await _system_requestor(composition)
    handle = await _register(composition, service, "问题", process_id="process-actor-stop")
    stream = service.run_process(handle)
    first = await anext(stream)

    if blocked_on == "cpu":
        await asyncio.wait_for(cpu.hang_entered.wait(), timeout=1)
    else:
        await asyncio.wait_for(cpu.last_event_entered.wait(), timeout=1)
        assert cpu.hang_entered.is_set() is False
    stop_result = service.cancel_process("process-actor-stop", actor=requestor)
    # 接受停止时句柄立即失效，即使 CPU 还没有机会执行取消收尾。
    assert not cpu.finished
    with pytest.raises(ThreadEndedError):
        await cpu.operation_entry.execute(
            ResolveReferencesRequest(("base",)), thread=cpu.calls[0].thread.handle
        )
    await wait_for_process_exit(table, "process-actor-stop")
    events = [first, *[event async for event in stream]]

    assert stop_result.cancelled is True
    assert cpu.finished is True
    assert events[-1]["event"] == "done"
    assert events[-1]["data"]["status"] == "cancelled"
    cancelled = [
        event for event in sink.events if event.event_type == RuntimeEventType.CHAT_RUN_CANCELLED
    ]
    assert [event.data for event in cancelled] == [{"phase": "actor"}]


@pytest.mark.asyncio
async def test_streaming_workspace_domain_error_yields_safe_code() -> None:
    """捕获附件拒绝等 Workspace 领域错误丢失安全 code 或被包装成系统错误。"""
    bus = _turn_bus()
    cpu = ScriptedCPU(error=AssetNotReadyError("secret-token@internal-host 附件尚未完成解析"))

    service, composition = await _service(bus, cpu)
    handle = await _register(composition, service, "问题", process_id="process-domain-error")
    events = await collect_events(service, handle)

    errors = [event for event in events if event["event"] == "error"]
    assert len(errors) == 1
    assert errors[0]["data"]["code"] == "workspace.asset.not_ready"
    assert errors[0]["data"]["message"] == "请求未能完成，请检查权限、资源和会话状态"
