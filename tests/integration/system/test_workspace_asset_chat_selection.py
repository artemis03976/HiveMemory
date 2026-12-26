"""附件选择跨阶段集成验收：由任务进程的 CPU 分配承担。

从解析交接的真实出口出发：真实上传应用服务（真实 text parser）把文件推进
到 EXTRACTED_TEXT READY，随后 chat 任务进程在 CPU 分配边界按用户选择顺序
resolve/acquire 并冻结坐标。捕获选择绕过 READY 门槛、版本摘要漂移或
removed 竞态下继续使用 representation 的缺陷。

访问边界：上传方与进程的工作 actor 都由同一真实网关组合认证（``register_process``
认证执行者与系统的 root 工作 actor）；上传与附件租借都由 system 执行 root 授权，
资产库只核对 Workspace。
"""

import pytest

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.config.attachments import AttachmentParserConfig
from hivememory.config.workspace import WorkspaceSessionConfig
from hivememory.core.errors import AssetRemovedError
from hivememory.core.models import (
    OMNI_DOLL_PROFILE,
    ActorIdentity,
    AttachmentSelectionRequest,
)
from hivememory.core.protocol.gateway import GatewayDecisionOutcome
from hivememory.gateway.contracts import GatewayPublicRoutes
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.workspace.assets.store import InMemoryWorkspaceAssetStore
from hivememory.workspace.sessions import ConversationSessionService
from tests.helpers.attachment_parsing import ChunkedSource, make_upload_access, make_upload_service
from tests.helpers.chat_handoff import make_gateway_decision
from tests.helpers.cpu import ScriptedCPU, make_cpu_result
from tests.helpers.process import (
    collect_events,
    error_code,
    make_task_process_service,
)
from tests.helpers.workspace import make_workspace_identity

ACTOR = ActorIdentity(user_id="user-1", agent_id="omni_doll")


def _decision_outcome():
    return GatewayDecisionOutcome(decision=make_gateway_decision())


async def _gateway_route(**_kwargs):
    """GATEWAY_PROCESS 替身：恒返回常规 RAG 决定。"""
    return _decision_outcome()


async def _profile_route(*_args, **_kwargs):
    """GET_AGENT_PROFILE 替身：返回内置 omni_doll 图纸。"""
    return OMNI_DOLL_PROFILE


def _chat_bus() -> GlobalSystemBus:
    """Gateway 与 Patchouli 公开路由的替身总线。"""
    bus = GlobalSystemBus()
    bus.register(PatchouliRoutes.GET_AGENT_PROFILE, _profile_route)
    bus.register(GatewayPublicRoutes.PROCESS, _gateway_route)
    return bus


async def _upload(
    upload_service,
    composition,
    upload_actor,
    *,
    file_name: str,
    content: bytes,
    operation_id: str,
    media_type: str = "text/markdown",
):
    """以组合认证的 system 工作 actor 上传（root API 授权组装可信 scope）。"""
    return await upload_service.upload_asset(
        target_workspace=composition.default_workspace,
        file_name=file_name,
        declared_media_type=media_type,
        source=ChunkedSource(content),
        client_operation_id=operation_id,
        actor=upload_actor,
    )


def _process_service(bus: GlobalSystemBus, composition, store, cpu: ScriptedCPU, sessions=None):
    """注册入口与上传共享同一访问组合：认证与授权读取同一份访问登记。"""
    return make_task_process_service(
        bus,
        asset_reader=store,
        cpu=cpu,
        sessions=sessions,
        access_gateway=composition.gateway,
        operation_authorizer=composition.authorizer,
    )


@pytest.mark.asyncio
async def test_uploaded_ready_asset_can_be_selected_by_task_process() -> None:
    """捕获选择坐标与上传产物漂移，或 PROCESSING 资产被提前选择。"""
    store = InMemoryWorkspaceAssetStore()
    composition = make_upload_access(user_id="user-1")
    upload_actor = await composition.authenticate(agent_id="system")
    upload_service = make_upload_service(
        store=store,
        parser_config=AttachmentParserConfig(),
        access_composition=composition,
    )
    upload_service_2 = make_upload_service(
        store=store,
        parser_config=AttachmentParserConfig(),
        access_composition=composition,
    )

    first = await _upload(
        upload_service,
        composition,
        upload_actor,
        file_name="first.md",
        content="# 第一份\n".encode(),
        operation_id="op-first",
    )
    second = await _upload(
        upload_service_2,
        composition,
        upload_actor,
        file_name="second.md",
        content="# 第二份\n".encode(),
        operation_id="op-second",
    )
    assert (first.handle.asset.state.value, second.handle.asset.state.value) == (
        "ready",
        "ready",
    )

    bus = _chat_bus()
    sessions = ConversationSessionService(WorkspaceSessionConfig())
    service = _process_service(
        bus, composition, store, ScriptedCPU(result=make_cpu_result(final_text="完成")), sessions
    )
    process = await service.register_process(
        adapter="local",
        principal=composition.principal,
        actor=ACTOR,
        workspace=composition.default_workspace,
        process_id="process-selection",
        message="总结这两份附件",
        attachments=[
            # 用户顺序：第二份在前。
            AttachmentSelectionRequest(
                asset_ref=second.handle.asset_ref,
                revision=1,
                content_hash=second.handle.asset.representations[1].content_hash,
            ),
            AttachmentSelectionRequest(asset_ref=first.handle.asset_ref),
        ],
    )
    events = await collect_events(service, process)

    # 用户选择只作为 compiler input：实际使用顺序由编译产物冻结，随封口后的原文写入会话。
    assert error_code(events) == "patchouli.interaction.finalization_failed"
    (turn,) = sessions.get(composition.default_workspace, process.session_id).turns
    assert list(turn.payload.used_attachments) == [
        second.handle.asset_ref,
        first.handle.asset_ref,
    ]
    assert store.close_and_clear().leases_cleared == 0


@pytest.mark.asyncio
async def test_removed_asset_rejects_selection_after_upload() -> None:
    """捕获 removed 后的选择绕过 not-found/removed 语义进入本轮。"""
    store = InMemoryWorkspaceAssetStore()
    workspace = make_workspace_identity(owner_user_id="user-1")
    composition = make_upload_access(user_id="user-1")
    upload_actor = await composition.authenticate(agent_id="system")
    upload_service = make_upload_service(
        store=store,
        parser_config=AttachmentParserConfig(),
        access_composition=composition,
    )
    receipt = await _upload(
        upload_service,
        composition,
        upload_actor,
        file_name="gone.txt",
        content="正文".encode(),
        operation_id="op-gone",
        media_type="text/plain",
    )
    store.remove_asset(workspace, receipt.handle.asset_ref)

    bus = _chat_bus()
    service = _process_service(
        bus, composition, store, ScriptedCPU(result=make_cpu_result(final_text="完成"))
    )
    process = await service.register_process(
        adapter="local",
        principal=composition.principal,
        actor=ACTOR,
        workspace=composition.default_workspace,
        process_id="process-removed",
        message="使用已删除附件",
        attachments=[
            AttachmentSelectionRequest(asset_ref=receipt.handle.asset_ref),
        ],
    )
    events = await collect_events(service, process)

    assert error_code(events) == AssetRemovedError.code
    # remove 清除全部 representation：同一 ref 不可能复活，也不会残留 lease。
    # 同 Workspace 内已知 ref 的既有 Store 语义是 AssetRemovedError。
    assert store.close_and_clear().leases_cleared == 0
