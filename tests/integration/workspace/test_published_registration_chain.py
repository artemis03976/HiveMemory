"""随仓库发布的访问登记文件驱动的集成链路测试。

被测链路：读取随仓库发布的两份登记模板
（``configs/system_principals.example.yaml`` 与 ``configs/workspace_actors.example.yaml``，
本机生效的登记首次启动时从它们生成），以组合根 ``SystemAssembler._build_access_control``
所用的 ``from_config`` 构造真实认证
组合——``SystemPrincipalAuthenticator``（第 1 阶段）+
``WorkspaceAuthenticator``（第 2 阶段准入，产出工作 actor）+ ``WorkspaceOperationAuthorizer``
（第 3 阶段授权，与认证一侧互不依赖）+ ``ActorAuthenticationGateway``（唯一对外认证入口）。
HTTP 入口经 FastAPI TestClient 与依赖覆盖驱动 memories / topics /
memory-tasks 管理路由与 chat 注册入口；server principal 配置取自
``HiveMemoryConfig``（与发布登记的 ``hivememory:http-server`` 对齐）。

Gateway 与 Profile 以全局总线上的确定性替身路由替换（不创建
Patchouli/Alice/Qdrant）。测试辅助构造的全量白名单（``tests.helpers.workspace``）
不能替代本文件——这里的准入与 operation 许可全部来自随仓库发布的登记内容。

覆盖点：

1. ``system`` 不持有 actor 可见的操作（发布登记的 system 记录只有准入）：以 (default, system) 声明
   认证得到的工作 actor 调用能力层 ``resolve_references`` / ``resolve_run_target`` 被拒；
2. chat 认证失败（未登记用户）返回 403 且不创建进程；未登记 principal /
   不匹配 adapter 分别以 ``unknown_principal`` / ``adapter_mismatch`` 拒绝
   （403）。
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from uuid import uuid4

import pytest
import pytest_asyncio
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.components.events.bus import RecordingRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.config.access import SystemPrincipalsFile, WorkspaceActorsFile
from hivememory.config.app import HiveMemoryConfig
from hivememory.core.access import CallerPrincipal
from hivememory.core.constants import DEFAULT_USER_ID
from hivememory.core.contracts.runtime_events import RuntimeEventType
from hivememory.core.errors import (
    OperationDeniedError,
)
from hivememory.core.models import (
    OMNI_DOLL_PROFILE,
    ActorIdentity,
)
from hivememory.core.models.workspace import (
    MAIN_WORKSPACE_ID,
    resolve_default_workspace_identity,
)
from hivememory.core.protocol.gateway import GatewayDecisionOutcome
from hivememory.gateway.contracts import GatewayPublicRoutes
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.server import deps
from hivememory.server.deps import RequestIdentitySelection
from hivememory.server.error_handlers import install_error_handlers
from hivememory.server.models.chat import StopChatRequest
from hivememory.server.routers import chat as chat_router_module
from hivememory.server.routers.chat import router as chat_router
from hivememory.server.routers.chat import stop_chat
from hivememory.system.access import (
    SystemActorAccessRegistry,
    SystemPrincipalAuthenticator,
)
from hivememory.workspace.authentication import (
    ActorAuthenticationGateway,
    WorkspaceAuthenticator,
)
from hivememory.workspace.authorization import WorkspaceOperationAuthorizer
from hivememory.workspace.capability.actor.memory import ActorMemoryService
from hivememory.workspace.contracts import ResolveReferencesRequest, ResolveRunTargetRequest
from hivememory.workspace.process.service import TaskProcessService
from hivememory.workspace.registry import WorkspaceActorAccessRegistry
from tests.helpers.chat_handoff import make_gateway_decision
from tests.helpers.cpu import ScriptedCPU, make_cpu_result
from tests.helpers.process import make_task_process_service
from tests.helpers.workspace import make_workspace_read_view

REPO_ROOT = Path(__file__).resolve().parents[3]


def _template(name: str) -> dict:
    """读取随仓库发布的登记模板；测试不读取本机生效的个人登记。"""
    return yaml.safe_load((REPO_ROOT / "configs" / name).read_text(encoding="utf-8"))


#: 发布 principals 登记中 server 的接入标识（adapter http）；测试断言它与
#: ``HiveMemoryConfig`` 的 ``system.server_principal_id`` 对齐。
PUBLISHED_SERVER_PRINCIPAL_ID = "hivememory:http-server"


class _PublishedRegistration:
    """从发布登记文件装载的组合：真实注册表 + 认证与授权两侧。"""

    def __init__(self) -> None:
        # 与组合根 _build_access_control 相同的构造：接入登记经同一构造读取凭据
        # 环境变量；operation 枚举值在装载期解析（未知值显式失败）。
        self.system_registry = SystemActorAccessRegistry.from_config(
            SystemPrincipalsFile.model_validate(_template("system_principals.example.yaml"))
        )
        self.workspace_registry = WorkspaceActorAccessRegistry.from_config(
            WorkspaceActorsFile.model_validate(_template("workspace_actors.example.yaml"))
        )
        self.authenticator = WorkspaceAuthenticator(self.workspace_registry)
        self.authorizer = WorkspaceOperationAuthorizer(self.workspace_registry)
        self.gateway = ActorAuthenticationGateway(
            principals=SystemPrincipalAuthenticator(self.system_registry),
            authenticator=self.authenticator,
        )
        self.principal_id = HiveMemoryConfig().system.server_principal_id
        self.default_workspace = resolve_default_workspace_identity(DEFAULT_USER_ID)


class _BusRecordings:
    """替身路由的观测记录：调用计数。"""

    def __init__(self) -> None:
        self.gateway_calls = 0


@pytest_asyncio.fixture
async def published_stack():
    """发布登记组合 + 全局总线替身路由 + 能力层/注册入口 + TestClient 应用。"""
    registration = _PublishedRegistration()
    bus = GlobalSystemBus()
    seen = _BusRecordings()

    async def gateway_process(**_kwargs):
        seen.gateway_calls += 1
        return GatewayDecisionOutcome(decision=make_gateway_decision())

    async def get_agent_profile(agent_id, **_kwargs):
        return OMNI_DOLL_PROFILE

    bus.register(GatewayPublicRoutes.PROCESS, gateway_process)
    bus.register(PatchouliRoutes.GET_AGENT_PROFILE, get_agent_profile)

    cpu = ScriptedCPU(result=make_cpu_result(final_text="发布登记链路完成"))

    memory_service = ActorMemoryService(
        operation_authorizer=registration.authorizer,
        memory_reader=make_workspace_read_view(bus).memory,
    )
    process_service = make_task_process_service(
        bus,
        cpu=cpu,
        access_gateway=registration.gateway,
        operation_authorizer=registration.authorizer,
    )

    app = FastAPI()
    # 生产访问错误映射：认证/授权拒绝在这里转为稳定 HTTP 状态。
    install_error_handlers(app)
    app.include_router(chat_router, prefix="/api/v1")
    app.dependency_overrides[deps.get_access_gateway] = lambda: registration.gateway
    app.dependency_overrides[deps.get_server_principal_id] = lambda: registration.principal_id
    app.dependency_overrides[deps.get_process_service] = lambda: process_service

    client = TestClient(app)
    return _Stack(
        registration=registration,
        bus=bus,
        seen=seen,
        cpu=cpu,
        client=client,
        app=app,
        memory_service=memory_service,
        process_service=process_service,
    )


class _Stack:
    """发布登记测试组合的已装配组件集合。"""

    def __init__(
        self,
        *,
        registration: _PublishedRegistration,
        bus,
        seen: _BusRecordings,
        cpu: ScriptedCPU,
        client: TestClient,
        app: FastAPI,
        memory_service: ActorMemoryService,
        process_service: TaskProcessService,
    ):
        self.registration = registration
        self.bus = bus
        self.seen = seen
        self.cpu = cpu
        self.client = client
        self.app = app
        self.memory_service = memory_service
        self.process_service = process_service


# ---------------------------------------------------------------------------
# 1. system 不持有 actor 可见的读取 operation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_system_actor_cannot_use_actor_visible_read_operations(published_stack):
    """发布登记的 system 不持有 actor 操作：READ 与 RUN 均在授权点被拒。

    以 (default, system) 声明经网关认证得到工作 actor（发布登记的 system
    记录允许进入），能力层 ``resolve_references`` / ``resolve_run_target`` 分别绑定
    ``memory.read`` / ``memory.run``，在 backing 调用前按 ``operation_not_allowed`` 拒绝。
    """
    stack = published_stack
    workspace = stack.registration.default_workspace
    actor = await stack.registration.gateway.authenticate(
        adapter="http",
        principal=CallerPrincipal(stack.registration.principal_id),
        credential=None,
        actor=ActorIdentity(user_id="default", agent_id="system"),
        workspace=workspace,
    )

    with pytest.raises(OperationDeniedError) as read_error:
        await stack.memory_service.resolve_references(
            ResolveReferencesRequest((str(uuid4()),)), actor=actor
        )
    assert read_error.value.details["reason"] == "operation_not_allowed"

    with pytest.raises(OperationDeniedError) as aliases_error:
        await stack.memory_service.resolve_run_target(
            ResolveRunTargetRequest("some-alias"), actor=actor
        )
    assert aliases_error.value.details["reason"] == "operation_not_allowed"


# ---------------------------------------------------------------------------
# 2. 认证失败的稳定拒绝
# ---------------------------------------------------------------------------


def test_chat_with_unregistered_user_returns_403_and_creates_no_process(
    published_stack,
) -> None:
    """未登记用户的 chat 经网关准入拒绝：403 + actor_not_admitted，无进程副作用。"""
    stack = published_stack

    response = stack.client.post(
        "/api/v1/chat",
        json={"message": "hello", "agent_id": "test_agent"},
        headers={"x-user-id": "stranger"},
    )

    assert response.status_code == 403
    body = response.json()
    assert body["error"] == "workspace.admission_denied"
    assert body["reason"] == "actor_not_admitted"
    # 注册入口认证失败不创建进程：Gateway 替身与 CPU 均未被触达。
    assert stack.seen.gateway_calls == 0
    assert stack.cpu.calls == []


def test_unregistered_principal_rejected_with_unknown_principal_403(
    published_stack,
) -> None:
    """server principal 不在发布接入登记中：网关按 unknown_principal 拒绝（403）。"""
    stack = published_stack
    stack.app.dependency_overrides[deps.get_server_principal_id] = (
        lambda: "hivememory:unregistered-source"
    )

    response = stack.client.post(
        "/api/v1/chat",
        json={"message": "hello", "agent_id": "test_agent"},
    )

    assert response.status_code == 403
    body = response.json()
    assert body["error"] == "workspace.admission_denied"
    assert body["reason"] == "unknown_principal"


def test_adapter_mismatch_rejected_with_403(published_stack, monkeypatch) -> None:
    """发布接入登记只允许 http adapter：非 http 来源按 adapter_mismatch 拒绝（403）。

    chat 路由生产上恒以 ``http`` adapter 调用网关；测试在路由模块上把
    adapter 常量替换为 ``local``，强制走网关第一阶段的 adapter 检查。
    """
    stack = published_stack
    monkeypatch.setattr(chat_router_module, "HTTP_ADAPTER", "local")

    response = stack.client.post(
        "/api/v1/chat",
        json={"message": "hello", "agent_id": "test_agent"},
    )

    assert response.status_code == 403
    body = response.json()
    assert body["error"] == "workspace.admission_denied"
    assert body["reason"] == "adapter_mismatch"
    assert stack.seen.gateway_calls == 0


def _parse_sse_events(response_text: str) -> list[dict]:
    """解析 SSE 文本为事件列表（与 chat 路由单元测试相同的解析规则）。"""
    events: list[dict] = []
    current: dict = {}
    for line in response_text.strip().split("\n"):
        line = line.strip()
        if not line:
            if current:
                events.append(current)
                current = {}
            continue
        if line.startswith("event:"):
            current["event"] = line[len("event:") :].strip()
        elif line.startswith("data:"):
            current["data"] = json.loads(line[len("data:") :].strip())
    if current:
        events.append(current)
    return events


@pytest.mark.asyncio
async def test_chat_runs_cpu_and_reports_delivery_failure_through_published_registration(
    published_stack,
):
    stack = published_stack

    response = stack.client.post(
        "/api/v1/chat",
        json={"message": "hello", "agent_id": "test_agent"},
    )
    assert response.status_code == 200

    events = _parse_sse_events(response.text)
    assert events[0]["event"] == "process_id"
    assert events[0]["data"]["process_id"].startswith("process_")
    assert events[-1]["event"] == "error"
    assert events[-1]["data"]["code"] == "patchouli.interaction.finalization_failed"

    # CPU 执行清单只含注册时绑定的观测标签，操作身份仍只在授权点组装。
    assert len(stack.cpu.calls) == 1
    assert stack.cpu.calls[0].manifest.labels.model_dump() == {
        "agent_id": "test_agent",
        "workspace_id": MAIN_WORKSPACE_ID,
    }


@pytest.mark.asyncio
async def test_chat_stop_cancels_running_process_through_published_registration(
    published_stack: _Stack,
) -> None:
    """/chat/stop 以 (default, system) 的工作 actor 经发布登记取消运行中的进程。

    进程经注册入口以 default 用户 + 具体 ``agent_id`` 注册（命中用户级
    记录），CPU 在终态前挂起模拟执行中；取消经 /chat/stop 路由处理函数
    发起——(default, system) 声明经真实网关认证（发布登记的 system 记录），
    对进程的 Workspace（default 用户的 main_workspace）通过 root 授权后接受
    停止。
    """
    stack = published_stack
    hang_cpu = ScriptedCPU(result=make_cpu_result(final_text="不该到达"), hang_before_result=True)
    runtime_events = RecordingRuntimeEventSink()
    process_service = make_task_process_service(
        stack.bus,
        event_publisher=RuntimeEventPublisher(runtime_events),
        cpu=hang_cpu,
        access_gateway=stack.registration.gateway,
        operation_authorizer=stack.registration.authorizer,
    )
    handle = await process_service.register_process(
        adapter="http",
        principal=CallerPrincipal(stack.registration.principal_id),
        actor=ActorIdentity(user_id="default", agent_id="test_agent"),
        workspace=stack.registration.default_workspace,
        process_id="process-published-stop",
        message="cancel me",
    )

    async def drive_stream() -> None:
        async for _event in process_service.run_process(handle):
            continue

    run_task = asyncio.create_task(drive_stream())
    await asyncio.wait_for(hang_cpu.hang_entered.wait(), timeout=2)

    claims = deps.resolve_request_identity_claims(
        RequestIdentitySelection(user_id=DEFAULT_USER_ID, workspace_id=None)
    )
    requester = await deps.authenticate_request_actor(
        claims,
        gateway=stack.registration.gateway,
        principal_id=stack.registration.principal_id,
        adapter=deps.HTTP_ADAPTER,
        credential=None,
    )
    result = await stop_chat(
        request=StopChatRequest(process_id="process-published-stop"),
        actor=requester,
        service=process_service,
    )
    assert (result["process_id"], result["cancelled"], result["status"]) == (
        "process-published-stop",
        True,
        "stop_requested",
    )

    await asyncio.wait_for(run_task, timeout=2)
    # 取消事件的即时判定与终态投影都按注册时绑定的观测标签发布。
    cancel_events = [
        event
        for event in runtime_events.events
        if event.event_type
        in (RuntimeEventType.CHAT_RUN_CANCEL_REQUESTED, RuntimeEventType.CHAT_RUN_CANCELLED)
    ]
    assert {event.event_type for event in cancel_events} == {
        RuntimeEventType.CHAT_RUN_CANCEL_REQUESTED,
        RuntimeEventType.CHAT_RUN_CANCELLED,
    }
    for event in cancel_events:
        assert event.workspace_id == MAIN_WORKSPACE_ID
        assert event.agent_id == "test_agent"
