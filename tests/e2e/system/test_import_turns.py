"""确定性 HTTP 导入链路：真实 Gateway/Patchouli，外部模型与存储使用替身。

经公开入口导入一轮完整记录，最终在 Patchouli 中形成该轮的交互；同一轮
重发不形成第二份交互。编排、授权与错误分类的用例矩阵在各自的归属层。
"""

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from hivememory.config.gateway import SystemGatewayConfig
from hivememory.config.import_bus import ImportBusConfig
from hivememory.core.access import CallerPrincipal
from hivememory.core.constants import SYSTEM_AGENT_ID
from hivememory.server import deps
from hivememory.server.error_handlers import install_error_handlers
from hivememory.server.routers.import_bus import router as import_bus_router
from hivememory.system.access import LOCAL_ADAPTER, SYSTEM_PRINCIPAL_ID
from hivememory.system.application.import_bus_service import ImportBusService
from hivememory.system.services.import_bus import ImportBusIngestor
from hivememory.workspace.capability.root.interaction import RootInteractionService
from hivememory.workspace.capability.root.topic import RootTopicService
from tests.helpers.workspace import make_access_composition, make_actor_access_record

pytestmark = pytest.mark.e2e


@pytest.mark.asyncio
async def test_http_import_turn_forms_interaction_in_patchouli(patchouli_chat_stack):
    """连接器导入一轮：经认证网关与真实 Gateway 路由，Patchouli 话题中出现该轮。"""
    stack = patchouli_chat_stack
    # 连接器以自己的 principal 经 import adapter 接入，并携带接入凭据；导入由 system
    # 执行，Import Bus 服务以系统自身的 principal 认证它。
    access = make_access_composition(
        [
            make_actor_access_record(agent_id="claude_code", allowed_operations=frozenset()),
            make_actor_access_record(agent_id=SYSTEM_AGENT_ID),
        ],
        principal_id="harness:claude-code",
        adapters=("import",),
        credential="token-e2e",
    )
    workspace = access.default_workspace
    gateway_config = SystemGatewayConfig()
    gateway_timeout_ms = gateway_config.workflow.default_request_timeout_ms
    service = ImportBusService(
        ingestor=ImportBusIngestor(
            interactions=RootInteractionService(
                stack.bus,
                operation_authorizer=access.authorizer,
                gateway_request_timeout_ms=gateway_timeout_ms,
            ),
            topics=RootTopicService(
                stack.bus,
                operation_authorizer=access.authorizer,
                gateway_request_timeout_ms=gateway_timeout_ms,
            ),
            gateway_session_turn_limit=gateway_config.context_preparation.session_turn_limit,
            apply_wait_seconds=ImportBusConfig().apply_wait_seconds,
        ),
        access_gateway=access.gateway,
        system_principal=CallerPrincipal(SYSTEM_PRINCIPAL_ID),
        system_adapter=LOCAL_ADAPTER,
    )
    app = FastAPI()
    install_error_handlers(app)
    app.include_router(import_bus_router, prefix="/api/v1")
    app.dependency_overrides[deps.get_import_bus_service] = lambda: service
    app.dependency_overrides[deps.get_import_request_limit] = lambda: 1024 * 1024
    app.dependency_overrides[deps.get_access_gateway] = lambda: access.gateway
    body = {
        "source": "claude-code",
        "external_conversation_id": "session-e2e",
        "external_turn_id": "prompt-e2e",
        "agent_id": "claude_code",
        "outcome": "completed",
        "user_message": "为什么部署脚本失败了",
        "events": [
            {
                "kind": "tool_call",
                "sequence": 1,
                "content": "",
                "action_id": "toolu-1",
                "tool_name": "Bash",
                "tool_args": {"command": "./deploy.sh"},
                "status": "error",
                "result": "permission denied",
            },
            {"kind": "assistant_message", "sequence": 2, "content": "脚本缺少执行权限"},
        ],
        "model_used": "claude-test",
    }

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
        headers={
            "X-User-ID": workspace.owner_user_id,
            "X-Principal-ID": "harness:claude-code",
            "Authorization": "Bearer token-e2e",
        },
    ) as client:
        accepted = await client.post("/api/v1/import/turns", json=body)
        await stack.interaction_queue.drain_all()
        resent = await client.post("/api/v1/import/turns", json=body)
        await stack.interaction_queue.drain_all()

    assert accepted.status_code == 200
    assert accepted.json()["status"] == "accepted"
    assert resent.json() == {
        "status": "duplicate",
        "interaction_id": accepted.json()["interaction_id"],
    }
    [topic] = stack.short_term.list_by_workspace(workspace)
    [block] = topic.interactions
    assert block.turn.identity.agent_id == "claude_code"
    assert block.user_message == "为什么部署脚本失败了"
    assert block.reply_text == "脚本缺少执行权限"
    assert [e.status for e in block.turn_events if e.kind == "tool_call"] == ["error"]
