"""root 交互提交：root 授权后组合交互并提交一次；外部一轮先查归属，未知时才以 PASSIVE_MEMORY 路由。

真实协作：root 交互 API 与操作授权者。Patchouli 的公开提交与归属查询、Gateway 都在本单元边界
之外，以记录请求的确定性替身给出回答。非 system 的拒绝与其他 root 方法一起在 root API
授权矩阵中验收。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest
import pytest_asyncio

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.core.access import WorkingActor
from hivememory.core.constants import SYSTEM_AGENT_ID
from hivememory.core.models import ActorIdentity, IdentityScope, Interaction
from hivememory.core.protocol.gateway import (
    CommandParseResult,
    CommandParseStatus,
    GatewayCommandOutcome,
    GatewayDecisionOutcome,
    GatewayIngressMode,
    GatewaySessionTurn,
    GatewayTimeoutError,
)
from hivememory.gateway.contracts import GatewayPublicRoutes
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.patchouli.contracts.interaction_submission import InteractionSubmitResult
from hivememory.workspace.capability.root.interaction import RootInteractionService
from hivememory.workspace.capability.root.passive_routing import PassiveTurnRouting
from tests.helpers.chat_handoff import make_gateway_decision
from tests.helpers.sessions import make_interaction_payload
from tests.helpers.workspace import (
    make_access_composition,
    make_actor_access_record,
    make_workspace_identity,
)

PARTICIPANT = ActorIdentity(user_id="u1", agent_id="claude_code")
WORKSPACE = make_workspace_identity(owner_user_id="u1", workspace_id="main_workspace")
SYSTEM_SCOPE = IdentityScope(
    actor_identity=ActorIdentity(user_id="u1", agent_id=SYSTEM_AGENT_ID),
    workspace_identity=WORKSPACE,
)
GATEWAY_TIMEOUT_MS = 1234
ROUTING = PassiveTurnRouting(message="测试挂了")
PAYLOAD = make_interaction_payload("导入的一轮", "回复", model_used="model-x", outcome="cancelled")


def _new_topic_outcome() -> GatewayDecisionOutcome:
    return GatewayDecisionOutcome(decision=make_gateway_decision(target_topic_id="NEW_TOPIC"))


@dataclass
class _Harness:
    """被测 root 交互 API，以及 Patchouli 与 Gateway 替身收到的请求。

    ``known`` 是各轮已有的归属（按交互标识）；提交替身记下请求，按目标交回写成的结果。
    """

    service: RootInteractionService
    actor: WorkingActor
    gateway_outcome: object = field(default_factory=_new_topic_outcome)
    gateway_calls: list[dict] = field(default_factory=list)
    submissions: list[dict] = field(default_factory=list)
    known: dict[str, str] = field(default_factory=dict)

    async def submit(self, topic, *, interaction_id="import_1", timeout_seconds=2.0):
        return await self.service.submit_interaction(
            target_workspace=WORKSPACE,
            participant=PARTICIPANT,
            payload=PAYLOAD,
            interaction_id=interaction_id,
            session_id="session-1",
            origin="import_bus",
            topic=topic,
            timeout_seconds=timeout_seconds,
            actor=self.actor,
        )


@pytest_asyncio.fixture
async def harness() -> _Harness:
    """system 记录只提供准入，不配置 actor 操作。"""
    composition = make_access_composition(
        [make_actor_access_record(owner_user_id="u1", agent_id=SYSTEM_AGENT_ID)],
        default_workspace=WORKSPACE,
    )
    bus = GlobalSystemBus()
    harness = _Harness(
        service=RootInteractionService(
            bus,
            operation_authorizer=composition.authorizer,
            gateway_request_timeout_ms=GATEWAY_TIMEOUT_MS,
        ),
        actor=await composition.authenticate_system(),
    )

    async def submit(**kwargs):
        harness.submissions.append(kwargs)
        target = kwargs["target_topic_id"]
        return InteractionSubmitResult(
            interaction_id=kwargs["interaction"].interaction_id,
            topic_id="topic-new" if target == "NEW_TOPIC" else target,
            appended=True,
            new_topic=target == "NEW_TOPIC",
        )

    async def topic_of_interaction(*, identity_scope, interaction_id):
        return harness.known.get(interaction_id)

    async def gateway(message, **kwargs):
        harness.gateway_calls.append({"message": message, **kwargs})
        outcome = harness.gateway_outcome
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    bus.register(PatchouliRoutes.INTERACTION_SUBMIT, submit)
    bus.register(PatchouliRoutes.TOPIC_OF_INTERACTION, topic_of_interaction)
    bus.register(GatewayPublicRoutes.PROCESS, gateway)
    return harness


@pytest.mark.asyncio
async def test_system_submits_one_interaction_built_from_participant_and_payload(harness):
    """system 以 root 授权提交一次：scope 只给归属，交互由标识、来源会话、参与的 Agent 与封口载荷组成。"""
    await harness.submit("topic-1", timeout_seconds=3.5)

    [submission] = harness.submissions
    assert submission["identity_scope"] == SYSTEM_SCOPE
    assert submission["interaction"] == Interaction(
        interaction_id="import_1",
        session_id="session-1",
        identity=PARTICIPANT,
        model_used="model-x",
        outcome="cancelled",
        turn_events=tuple(PAYLOAD.turn_events),
    )
    assert (submission["origin"], submission["timeout_seconds"]) == ("import_bus", 3.5)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("topic", "expected"),
    [
        ("topic-1", "topic-1"),
        (make_gateway_decision(target_topic_id="NEW_TOPIC"), "NEW_TOPIC"),
    ],
    ids=["determined-topic", "gateway-decision"],
)
async def test_topic_source_decides_target_without_routing(harness, topic, expected):
    """已确定的话题与 Gateway 的决定不再路由，直接作为首次确认的目标提交。"""
    await harness.submit(topic)

    [submission] = harness.submissions
    assert submission["target_topic_id"] == expected
    assert harness.gateway_calls == []


@pytest.mark.asyncio
async def test_passive_turn_is_routed_in_passive_mode_under_system_scope(harness):
    """归属未知的外部一轮以 PASSIVE_MEMORY 模式、system 的 scope 与配置的时限路由，按决定提交。"""
    recent = (GatewaySessionTurn(user_message="上一轮", assistant_text="好的"),)

    await harness.submit(PassiveTurnRouting(message="测试挂了", session_turns=recent))

    [call] = harness.gateway_calls
    assert call["message"] == "测试挂了"
    assert call["ingress_mode"] is GatewayIngressMode.PASSIVE_MEMORY
    assert call["request_timeout_ms"] == GATEWAY_TIMEOUT_MS
    assert call["identity_scope"] == SYSTEM_SCOPE
    assert call["session_turns"] == recent
    [submission] = harness.submissions
    assert submission["target_topic_id"] == "NEW_TOPIC"


@pytest.mark.asyncio
async def test_passive_turn_with_known_topic_skips_routing_but_still_submits_the_whole_turn(
    harness,
):
    """这一轮已有归属（此前确认或已经写成）：不调用 Gateway，以它为目标仍提交完整的交互，
    由时间线核对是否原样重交。"""
    harness.known["import_1"] = "topic-known"

    await harness.submit(ROUTING)

    assert harness.gateway_calls == []
    [submission] = harness.submissions
    assert submission["target_topic_id"] == "topic-known"
    assert submission["interaction"].turn_events == tuple(PAYLOAD.turn_events)


@pytest.mark.asyncio
async def test_previous_interaction_topic_continues_last_session_turn(harness):
    """给出上一轮的交互标识时，Gateway 收到的最后一轮带上收下它的话题，供续接上一轮。"""
    harness.known["import_0"] = "topic-prev"
    await harness.submit(
        PassiveTurnRouting(
            message="这一轮",
            session_turns=(
                GatewaySessionTurn(user_message="更早", assistant_text=""),
                GatewaySessionTurn(user_message="上一轮", assistant_text=""),
            ),
            previous_interaction_id="import_0",
        )
    )

    [call] = harness.gateway_calls
    assert [turn.topic_id for turn in call["session_turns"]] == [None, "topic-prev"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        (
            GatewayCommandOutcome(
                command_parse_result=CommandParseResult(
                    raw_input="/help", parse_status=CommandParseStatus.MATCHED
                )
            ),
            RuntimeError,
        ),
        (GatewayTimeoutError("deadline"), GatewayTimeoutError),
    ],
    ids=["command-result", "gateway-error"],
)
async def test_routing_failure_submits_nothing(harness, outcome, expected):
    """PASSIVE_MEMORY 返回命令结果是契约错误，Gateway 的异常原样传出；两者都不提交交互。"""
    harness.gateway_outcome = outcome

    with pytest.raises(expected):
        await harness.submit(ROUTING)

    assert harness.submissions == []
