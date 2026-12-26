"""验证外部轮次传输约束、材料解析和系统身份。"""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from hivememory.core.access import CallerPrincipal
from hivememory.core.constants import SYSTEM_AGENT_ID
from hivememory.core.models import ActorIdentity
from hivememory.server import deps
from hivememory.server.error_handlers import install_error_handlers
from hivememory.server.models.import_bus import ImportTurnRequest
from hivememory.server.routers.import_bus import BodyLimitedRoute
from hivememory.system.access import LOCAL_ADAPTER, SYSTEM_PRINCIPAL_ID
from hivememory.system.application.import_bus_service import ImportBusService
from hivememory.system.services.import_bus import (
    ImportedTurn,
)
from tests.helpers.workspace import make_access_composition, make_actor_access_record

_PRINCIPAL = "harness:claude-code"
_TOKEN = "token-1"
# 导入由系统执行：Import Bus 服务以系统自身的 principal 认证该用户的 system。
_SYSTEM_RECORD = make_actor_access_record(owner_user_id="default", agent_id=SYSTEM_AGENT_ID)


def _connector_access(records=None):
    """连接器的接入登记：外部 principal 只经 import adapter、携带凭据接入。"""
    composition = make_access_composition(
        (records or [make_actor_access_record(owner_user_id="default", agent_id=None)])
        + [_SYSTEM_RECORD],
        principal_id=_PRINCIPAL,
        adapters=("import",),
        credential=_TOKEN,
    )
    return composition


def _body(**overrides):
    body = {
        "source": "claude-code",
        "external_conversation_id": "session-1",
        "external_turn_id": "prompt-1",
        "agent_id": "claude_code",
        "outcome": "completed",
        "user_message": "修一下测试",
        "events": [
            {
                "kind": "tool_call",
                "sequence": 1,
                "content": "",
                "action_id": "toolu-1",
                "tool_name": "Bash",
                "tool_args": {"command": "pytest -q"},
            },
            {"kind": "assistant_message", "sequence": 2, "content": "已修复"},
        ],
        "recent_turns": [{"user_message": "上一轮", "assistant_text": "上一轮回复"}],
    }
    body.update(overrides)
    return body


@pytest.mark.parametrize(
    "overrides",
    [
        {"unexpected": True},
        {"events": [{"kind": "user_message", "sequence": 1, "content": "再问一次"}]},
        {
            "events": [
                {"kind": "assistant_message", "sequence": 2, "content": "a"},
                {"kind": "assistant_message", "sequence": 2, "content": "b"},
            ]
        },
        {"source": "Claude Code"},
    ],
    ids=["unknown-field", "user-message-event", "non-increasing", "source-format"],
)
def test_invalid_import_body_is_rejected_before_import(overrides):
    """未知字段、用户消息事件、非递增序号与非法来源在入口拒绝。"""
    with pytest.raises(ValidationError):
        ImportTurnRequest.model_validate(_body(**overrides))


@pytest.mark.asyncio
async def test_import_preserves_participant_and_authenticates_system_in_the_same_workspace():
    access = _connector_access()
    request = ImportTurnRequest.model_validate(_body())
    participant = await access.gateway.authenticate(
        adapter="import",
        principal=access.principal,
        credential=_TOKEN,
        actor=ActorIdentity(user_id="default", agent_id=request.agent_id),
        workspace=access.default_workspace,
    )
    service = ImportBusService(
        access_gateway=access.gateway,
        system_principal=CallerPrincipal(SYSTEM_PRINCIPAL_ID),
        system_adapter=LOCAL_ADAPTER,
    )
    system = await service._authenticate_system(participant)
    assert system.actor == ActorIdentity(user_id="default", agent_id=SYSTEM_AGENT_ID)
    assert system.workspace == participant.workspace
    assert participant.actor.agent_id == "claude_code"
    turn = request.to_imported_turn()
    assert type(turn) is ImportedTurn
    assert turn.external_turn_id == "prompt-1"
    assert turn.to_turn_events()[-1].content == "已修复"


@pytest.mark.parametrize("payload", [_body(user_message="x" * 512), "{" * 512])
def test_oversized_body_is_rejected_before_it_is_parsed(payload):
    def parse(body: ImportTurnRequest):
        pytest.fail("超限请求不应进入处理函数")

    app = FastAPI()
    install_error_handlers(app)
    app.router.routes.append(BodyLimitedRoute("/", parse, methods=["POST"]))
    app.dependency_overrides[deps.get_import_request_limit] = lambda: 256
    with TestClient(app) as client:
        if isinstance(payload, str):
            response = client.post(
                "/", content=payload, headers={"content-type": "application/json"}
            )
        else:
            response = client.post("/", json=payload)
    assert response.status_code == 413
    assert response.json()["error"] == "request.body_too_large"
