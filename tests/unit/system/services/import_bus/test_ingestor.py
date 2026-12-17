"""Import Bus 编排器的单元测试。

被测对象：``ImportBusIngestor`` 在串行门内的跳过、封口、路由输入的构造、一次
root 提交与结果到导入结果的映射，写入时为在途轮次确定话题，以及关闭时等待在途导入。
编排器只持有系统的 root 工作 actor，提交与确定话题经真实的 root 交互 API 与 root
话题 API；Patchouli 一侧是真实的交互提交服务与话题管理服务，经本地总线连到真实的话题使魔
与话题线程（话题库写在临时目录）。Gateway 是边界之外的协作者，以确定性的替身给出决定或失败；
需要 Patchouli 拒绝或存储故障的测试，在交互提交或归属查询之前注入对应的异常。归属查询、
路由与重交核对在 root API 与话题时间线自己的测试中验收，这里只看编排器据此交出的结果。

保护的契约：
- 写进时间线的交互是共用封口的结果，参与者是参与的 Agent，来源会话是外部会话，归属是目标
  Workspace；
- 结果的映射：新写成的为 accepted，此前已经写成的为 duplicate；话题线程满载为
  capacity_rejected，正在停止为 shutting_down，等待到期为 apply_pending，话题存储故障为
  topic_storage_unavailable，路由时 Gateway 的可恢复异常为 gateway_unavailable，都可用同一轮
  重发；同一标识对应不同内容的冲突原样传出；目标话题不存在等与环境无关的失败为 apply_failed，
  且不带话题标识；程序错误与取消原样传播；
- 没有输出的轮次返回 skipped，不提交；
- 路由输入：最近轮次按上限截断；上一轮以它确认或写成的话题续接；
- 同一外部会话串行、不同会话并发；已经有归属的一轮重发时不再路由；
- 事件不携带正文、工具参数与工具结果；
- 关闭后拒绝新导入与门外等待的导入，并等待在途导入结束；
- 写入时第一次确定话题之后，同一轮再次确定与回流都沿用该话题、不再路由；确定话题时的可重试
  失败交给调用方，不记为导入推迟。
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field

import pytest

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.components.events.bus import RecordingRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.components.trace_context import current_trace_id
from hivememory.core.access import WorkingActor
from hivememory.core.constants import SYSTEM_AGENT_ID
from hivememory.core.contracts.runtime_events import RuntimeEventType
from hivememory.core.errors import (
    ResourceUnavailableError,
    StorageWriteError,
    TopicConflictError,
)
from hivememory.core.models import ActorIdentity, Interaction
from hivememory.core.protocol.gateway import (
    GatewayDecision,
    GatewayDecisionOutcome,
    GatewaySessionTurn,
    GatewayTimeoutError,
    IntentType,
    RetrievalPlan,
)
from hivememory.gateway.contracts import GatewayPublicRoutes
from hivememory.patchouli.application import TopicManagementService
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.patchouli.contracts.errors import (
    InteractionAdmissionUnavailableError,
    InteractionApplyUnavailableError,
)
from hivememory.system.services.import_bus import (
    ImportBusApplyFailedError,
    ImportBusIngestor,
    ImportBusUnavailableError,
    ImportedTurn,
    InFlightTurn,
)
from hivememory.workspace.capability.root.interaction import RootInteractionService
from hivememory.workspace.capability.root.topic import RootTopicService
from tests.helpers.topics import open_topic_services
from tests.helpers.workspace import (
    make_access_composition,
    make_actor_access_record,
    make_identity_scope,
    make_workspace_identity,
)

WORKSPACE = make_workspace_identity(owner_user_id="default")
# 读回目标 Workspace 的话题时间线所用的 scope：只用它的归属。
WORKSPACE_SCOPE = make_identity_scope(user_id="default")
PARTICIPANT = ActorIdentity(user_id="default", agent_id="claude_code")
PRINCIPAL = "hivememory:http-server"
SECRET = "sk-secret-token"
DEFERRED = RuntimeEventType.IMPORT_TURN_DEFERRED.value


def _turn(**overrides) -> ImportedTurn:
    fields = {
        "source": "claude-code",
        "external_conversation_id": "session-1",
        "external_turn_id": "prompt-1",
        "outcome": "completed",
        "user_message": f"部署时用 {SECRET}",
        "events": [
            {"kind": "thought", "sequence": 1, "content": f"想想 {SECRET}"},
            {
                "kind": "tool_call",
                "sequence": 2,
                "content": "",
                "action_id": "toolu-1",
                "tool_name": "Bash",
                "tool_args": {"command": f"deploy --token {SECRET}"},
                "status": "success",
                "result": f"deployed with {SECRET}",
            },
            {"kind": "assistant_message", "sequence": 3, "content": "部署完成"},
        ],
        "model_used": "claude-opus",
    }
    fields.update(overrides)
    return ImportedTurn.model_validate(fields)


def _in_flight(**overrides) -> InFlightTurn:
    """``_turn`` 那一轮仍在进行时的形态：外部标识与用户消息相同，没有事件与结局。"""
    turn = _turn(**overrides)
    return InFlightTurn.model_validate(turn.model_dump(include=set(InFlightTurn.model_fields)))


def _decision(target_topic_id: str) -> GatewayDecision:
    return GatewayDecision(
        target_topic_id=target_topic_id,
        rewritten_query="如何部署",
        retrieval_plan=RetrievalPlan(),
        intent_type=IntentType.RAG,
    )


@dataclass
class _Harness:
    ingestor: ImportBusIngestor
    topics: TopicManagementService
    events: RecordingRuntimeEventSink
    # 系统的 root 工作 actor，与 Import Bus 服务交给编排器的相同。
    system_actor: WorkingActor
    # 缺省 Gateway 路由到的话题。
    route_target: str = "NEW_TOPIC"
    gateway_calls: list[dict] = field(default_factory=list)
    submissions: list[dict] = field(default_factory=list)
    # 依次在下一次交互提交、下一次交互归属查询之前抛出的异常。
    submit_failures: list[Exception] = field(default_factory=list)
    lookup_failures: list[Exception] = field(default_factory=list)

    async def ingest(self, turn: ImportedTurn):
        return await self.ingestor.ingest(
            turn,
            system_actor=self.system_actor,
            target_workspace=WORKSPACE,
            participant=PARTICIPANT,
            principal_id=PRINCIPAL,
        )

    async def place(self, turn: InFlightTurn) -> str:
        return await self.ingestor.place(
            turn,
            system_actor=self.system_actor,
            target_workspace=WORKSPACE,
            participant=PARTICIPANT,
            principal_id=PRINCIPAL,
        )

    async def timeline(self, topic_id: str) -> list[Interaction]:
        """目标 Workspace 中这个话题时间线上的交互，按位置先后。"""
        data = await self.topics.get_topic_data(
            identity_scope=WORKSPACE_SCOPE, topic_id=topic_id, recent_limit=10
        )
        return [placed.interaction for placed in data.interactions]


@asynccontextmanager
async def _harness(
    tmp_path,
    gateway=None,
    *,
    session_turn_limit: int = 3,
) -> AsyncIterator[_Harness]:
    """装配编排器、真实 root API 与真实的 Patchouli 话题服务；``gateway`` 缺省路由到
    ``route_target``。

    系统的 root 工作 actor 经真实认证网关以系统自身的 principal 认证。
    """
    access = make_access_composition(
        [make_actor_access_record(owner_user_id="default", agent_id=SYSTEM_AGENT_ID)],
        default_workspace=WORKSPACE,
    )
    system_actor = await access.authenticate_system()
    bus = GlobalSystemBus()
    events = RecordingRuntimeEventSink()
    harness_ref: list[_Harness] = []

    stack = AsyncExitStack()
    services = await stack.enter_async_context(open_topic_services(tmp_path / "topics"))
    topics, submissions = services.topics, services.submissions

    async def submit(**kwargs):
        harness_ref[0].submissions.append(kwargs)
        if harness_ref[0].submit_failures:
            raise harness_ref[0].submit_failures.pop(0)
        return await submissions.submit_interaction(**kwargs)

    async def topic_of_interaction(**kwargs):
        if harness_ref[0].lookup_failures:
            raise harness_ref[0].lookup_failures.pop(0)
        return await topics.topic_of_interaction(**kwargs)

    bus.register(PatchouliRoutes.INTERACTION_SUBMIT, submit)
    bus.register(PatchouliRoutes.TOPIC_OF_INTERACTION, topic_of_interaction)
    bus.register(PatchouliRoutes.PREPARE_TOPIC, topics.prepare_topic)

    async def default_gateway(**kwargs):
        return GatewayDecisionOutcome(decision=_decision(harness_ref[0].route_target))

    gateway_handler = gateway or default_gateway

    async def recording_gateway(message, **kwargs):
        harness_ref[0].gateway_calls.append({"message": message, **kwargs})
        return await gateway_handler(message=message, **kwargs)

    bus.register(GatewayPublicRoutes.PROCESS, recording_gateway)
    harness = _Harness(
        ingestor=ImportBusIngestor(
            interactions=RootInteractionService(
                bus, operation_authorizer=access.authorizer, gateway_request_timeout_ms=1234
            ),
            topics=RootTopicService(
                bus, operation_authorizer=access.authorizer, gateway_request_timeout_ms=1234
            ),
            gateway_session_turn_limit=session_turn_limit,
            apply_wait_seconds=2.0,
            runtime_events=RuntimeEventPublisher(events),
        ),
        topics=topics,
        events=events,
        system_actor=system_actor,
    )
    harness_ref.append(harness)
    try:
        yield harness
    finally:
        await stack.aclose()


@pytest.mark.asyncio
async def test_accepted_turn_is_sealed_and_written_for_the_participant(tmp_path) -> None:
    """接纳的一轮以共用封口得到交互，写进目标 Workspace 的话题时间线：参与者是参与的 Agent、
    不是 system，来源会话是外部会话。"""
    async with _harness(tmp_path) as harness:
        result = await harness.ingest(_turn())
        [interaction] = await harness.timeline(result.topic_id)

    assert result.status == "accepted"
    assert result.interaction_id.startswith("import_")
    assert interaction.interaction_id == result.interaction_id
    assert interaction.identity == PARTICIPANT
    assert interaction.session_id == "session-1"
    assert (interaction.outcome, interaction.model_used) == ("completed", "claude-opus")
    assert interaction.used_attachments == ()
    # 用户消息是服务端写出的序号 0 的事件，回复正文就是事件中的助手正文，不随请求另行上传。
    assert [(event.kind, event.sequence) for event in interaction.turn_events] == [
        ("user_message", 0),
        ("thought", 1),
        ("tool_call", 2),
        ("assistant_message", 3),
    ]
    assert interaction.turn_events[0].content == f"部署时用 {SECRET}"


@pytest.mark.asyncio
async def test_turn_routed_to_existing_topic_is_confirmed_as_not_new(tmp_path) -> None:
    """路由到已有话题的一轮写进该话题，确认时标记为非新话题，事件带它实际所在的话题。"""
    async with _harness(tmp_path) as harness:
        first = await harness.ingest(_turn(external_turn_id="prompt-1"))
        harness.route_target = first.topic_id
        second = await harness.ingest(_turn(external_turn_id="prompt-2"))

    assert second.topic_id == first.topic_id
    accepted = harness.events.events[-1]
    assert accepted.topic_id == first.topic_id
    assert accepted.data["is_new_topic"] is False


@pytest.mark.asyncio
async def test_resent_written_turn_is_duplicate_without_rerouting(tmp_path) -> None:
    """已经写成的轮次重发时返回 duplicate 与同一交互标识，记为重复而不是再次接纳；重发沿用这一轮
    已有的归属、不再路由，两次都带回它实际所在的话题。"""
    async with _harness(tmp_path) as harness:
        first = await harness.ingest(_turn())
        resent = await harness.ingest(_turn())
        timeline = await harness.timeline(first.topic_id)

    assert (first.status, resent.status) == ("accepted", "duplicate")
    assert resent.interaction_id == first.interaction_id
    assert resent.topic_id == first.topic_id
    assert len(timeline) == 1
    assert len(harness.gateway_calls) == 1
    assert [event.event_type for event in harness.events.events] == [
        RuntimeEventType.IMPORT_TURN_ACCEPTED.value,
        RuntimeEventType.IMPORT_TURN_DUPLICATE.value,
    ]


@pytest.mark.asyncio
async def test_resend_with_different_content_is_a_conflict_and_keeps_the_first(tmp_path) -> None:
    """同一轮重发时内容不同是已经证实的输入冲突：原样以 ``interaction_differs`` 交回，不记为导入
    推迟，时间线保留首次写成的内容。"""
    async with _harness(tmp_path) as harness:
        first = await harness.ingest(_turn())
        changed = _turn(
            events=[{"kind": "assistant_message", "sequence": 1, "content": "另一份回复"}]
        )
        with pytest.raises(TopicConflictError) as conflict:
            await harness.ingest(changed)
        [kept] = await harness.timeline(first.topic_id)

    assert conflict.value.details["reason"] == "interaction_differs"
    assert kept.turn_events[-1].content == "部署完成"
    assert DEFERRED not in [event.event_type for event in harness.events.events]


@pytest.mark.parametrize(
    ("stage", "error", "reason"),
    [
        (
            "submit",
            InteractionAdmissionUnavailableError(reason="capacity_rejected"),
            "capacity_rejected",
        ),
        ("submit", InteractionAdmissionUnavailableError(reason="shutting_down"), "shutting_down"),
        ("submit", InteractionApplyUnavailableError(reason="wait_timeout"), "apply_pending"),
        (
            "submit",
            InteractionApplyUnavailableError(
                reason="storage_unavailable", error_class="StorageWriteError"
            ),
            "topic_storage_unavailable",
        ),
        (
            "lookup",
            ResourceUnavailableError(
                details={"resource": "topic_thread", "reason": "capacity_rejected"}
            ),
            "capacity_rejected",
        ),
        (
            "lookup",
            ResourceUnavailableError(
                details={"resource": "topic_thread", "reason": "shutting_down"}
            ),
            "shutting_down",
        ),
        (
            "lookup",
            ResourceUnavailableError(details={"resource": "topic_store", "reason": "busy"}),
            "topic_storage_unavailable",
        ),
        ("lookup", StorageWriteError("not written"), "topic_storage_unavailable"),
    ],
    ids=[
        "submit-capacity",
        "submit-shutting-down",
        "submit-wait-timeout",
        "submit-storage",
        "lookup-capacity",
        "lookup-shutting-down",
        "lookup-store-busy",
        "lookup-storage",
    ],
)
@pytest.mark.asyncio
async def test_retryable_failure_is_deferred_with_its_reason_and_resend_is_accepted(
    tmp_path, stage, error, reason
) -> None:
    """话题线程的拒绝、等待到期与话题存储故障以各自的原因交回可重试错误并记为导入推迟：存储故障
    与这一轮的内容无关，不当作重发也不会改变的失败。连接器保留这一轮，重发后照常接纳。"""
    async with _harness(tmp_path) as harness:
        failures = harness.submit_failures if stage == "submit" else harness.lookup_failures
        failures.append(error)
        with pytest.raises(ImportBusUnavailableError) as deferred:
            await harness.ingest(_turn())
        resent = await harness.ingest(_turn())

    assert deferred.value.details == {"reason": reason}
    assert resent.status == "accepted"
    first_event = harness.events.events[0]
    assert (first_event.event_type, first_event.reason) == (DEFERRED, reason)
    assert first_event.data["error_class"] == type(error).__name__


@pytest.mark.asyncio
async def test_missing_target_topic_is_apply_failed_without_revealing_it(tmp_path) -> None:
    """路由到的话题不在目标 Workspace（这里是另一个 Workspace 的话题）时这一轮没有写成：以与环境
    无关的 apply_failed 交回并记为导入推迟，失败与事件都不带话题标识，不暴露其他 Workspace 的
    话题是否存在。"""
    other = make_identity_scope(user_id="default", workspace_id="other_workspace")
    async with _harness(tmp_path) as harness:
        foreign = await harness.topics.prepare_topic(
            identity_scope=other,
            interaction_id="other-turn",
            target_topic_id="NEW_TOPIC",
            user_message="别处的话题",
        )
        harness.route_target = foreign
        with pytest.raises(ImportBusApplyFailedError) as failed:
            await harness.ingest(_turn())

    assert failed.value.details == {}
    [deferred] = harness.events.events
    assert (deferred.event_type, deferred.reason) == (DEFERRED, "apply_failed")
    assert foreign not in deferred.model_dump_json()


@pytest.mark.asyncio
async def test_other_topic_conflict_is_apply_failed(tmp_path) -> None:
    """交互内容冲突之外的话题冲突与这一轮的输入无关、重发也不会改变，以 apply_failed 交回。"""
    async with _harness(tmp_path) as harness:
        harness.submit_failures.append(
            TopicConflictError(details={"reason": "initial_metadata_differs"})
        )
        with pytest.raises(ImportBusApplyFailedError):
            await harness.ingest(_turn())

    [deferred] = harness.events.events
    assert (deferred.reason, deferred.data["error_class"]) == ("apply_failed", "TopicConflictError")


@pytest.mark.asyncio
async def test_turn_without_output_is_skipped_without_gateway_call(tmp_path) -> None:
    """用户消息之外没有输出的轮次不封口、不路由，没有所在的话题。"""
    async with _harness(tmp_path) as harness:
        result = await harness.ingest(_turn(events=[]))

    assert (result.status, result.topic_id) == ("skipped", None)
    assert harness.gateway_calls == []
    assert harness.submissions == []
    assert [event.event_type for event in harness.events.events] == [
        RuntimeEventType.IMPORT_TURN_SKIPPED.value
    ]


@pytest.mark.asyncio
async def test_routing_input_carries_user_message_and_truncated_recent_turns(tmp_path) -> None:
    """路由收到这一轮的用户消息与按上限截断的最近轮次。"""
    recent = [
        {"user_message": f"问题 {index}", "assistant_text": f"回答 {index}"} for index in range(3)
    ]

    async with _harness(tmp_path, session_turn_limit=2) as harness:
        await harness.ingest(_turn(recent_turns=recent))

    [call] = harness.gateway_calls
    assert call["message"] == f"部署时用 {SECRET}"
    assert call["session_turns"] == (
        GatewaySessionTurn(user_message="问题 1", assistant_text="回答 1"),
        GatewaySessionTurn(user_message="问题 2", assistant_text="回答 2"),
    )


@pytest.mark.asyncio
async def test_last_recent_turn_carries_its_written_topic_for_continuation(tmp_path) -> None:
    """最近一轮带外部标识时，Gateway 收到收下它的话题，供续接上一轮。"""
    async with _harness(tmp_path) as harness:
        first = await harness.ingest(_turn(external_turn_id="prompt-1"))
        await harness.ingest(
            _turn(
                external_turn_id="prompt-2",
                recent_turns=[
                    {"user_message": "更早", "assistant_text": "", "external_turn_id": "prompt-0"},
                    {
                        "user_message": "上一轮",
                        "assistant_text": "",
                        "external_turn_id": "prompt-1",
                    },
                ],
            )
        )

    second_call = harness.gateway_calls[1]
    assert [turn.topic_id for turn in second_call["session_turns"]] == [None, first.topic_id]


@pytest.mark.asyncio
async def test_last_recent_turn_carries_its_placement_before_it_is_imported(tmp_path) -> None:
    """上一轮已在写入时确定话题、回流尚未到达时，下一轮确定话题以它的话题续接。"""
    async with _harness(tmp_path) as harness:
        placed = await harness.place(_in_flight(external_turn_id="prompt-1"))
        await harness.place(
            _in_flight(
                external_turn_id="prompt-2",
                recent_turns=[
                    {"user_message": "上一轮", "assistant_text": "", "external_turn_id": "prompt-1"}
                ],
            )
        )

    second_call = harness.gateway_calls[1]
    assert [turn.topic_id for turn in second_call["session_turns"]] == [placed]


@pytest.mark.asyncio
async def test_recoverable_gateway_failure_is_retryable_and_resend_is_accepted(tmp_path) -> None:
    """Gateway 整体抛出可恢复异常（例如时限耗尽而入口步骤没有兜底）时不提交，
    交回可重试错误；重发后正常接纳。步骤内的失败由 Gateway 自身兜底。
    """
    failures = [GatewayTimeoutError("deadline")]

    async def gateway(**kwargs):
        if failures:
            raise failures.pop()
        return GatewayDecisionOutcome(decision=_decision("NEW_TOPIC"))

    async with _harness(tmp_path, gateway) as harness:
        with pytest.raises(ImportBusUnavailableError) as error:
            await harness.ingest(_turn())
        retried = await harness.ingest(_turn())

    assert error.value.details == {"reason": "gateway_unavailable"}
    assert retried.status == "accepted"
    deferred = harness.events.events[0]
    assert deferred.event_type == DEFERRED
    assert deferred.reason == "gateway_unavailable"
    assert deferred.data["error_class"] == "GatewayTimeoutError"


@pytest.mark.parametrize(
    "error",
    [RuntimeError("bug"), asyncio.CancelledError()],
    ids=["program-error", "cancelled"],
)
@pytest.mark.asyncio
async def test_program_errors_and_cancellation_propagate(tmp_path, error):
    """路由中的程序错误与取消原样传播，不转为可重试错误，也不记为导入推迟。"""

    async def gateway(**kwargs):
        raise error

    async with _harness(tmp_path, gateway) as harness:
        with pytest.raises(type(error)):
            await harness.ingest(_turn())

    assert harness.submissions == []
    assert DEFERRED not in [event.event_type for event in harness.events.events]


@pytest.mark.asyncio
async def test_same_conversation_is_serialized_while_other_conversations_proceed(
    tmp_path,
) -> None:
    """同一外部会话的并发重发等待前一请求，后到者看到已写成；其他会话不被阻塞。"""
    release = asyncio.Event()
    entered: dict[str, asyncio.Event] = {"first": asyncio.Event(), "other": asyncio.Event()}

    async def gateway(*, message, **kwargs):
        entered[message].set()
        await release.wait()
        return GatewayDecisionOutcome(decision=_decision("NEW_TOPIC"))

    async with _harness(tmp_path, gateway) as harness:
        first = asyncio.create_task(harness.ingest(_turn(user_message="first")))
        await entered["first"].wait()
        resend = asyncio.create_task(harness.ingest(_turn(user_message="first")))
        other = asyncio.create_task(
            harness.ingest(_turn(user_message="other", external_conversation_id="session-2"))
        )
        # 另一会话在第一个请求仍持门时到达 Gateway；先创建的重发此时已在门外等待。
        await entered["other"].wait()
        reached_gateway = [call["message"] for call in harness.gateway_calls]
        release.set()
        results = await asyncio.gather(first, resend, other)

    assert reached_gateway == ["first", "other"]
    assert [result.status for result in results] == ["accepted", "duplicate", "accepted"]


@pytest.mark.asyncio
async def test_runtime_events_carry_identifiers_without_content(tmp_path) -> None:
    """事件只带来源、外部标识、交互标识与计数，不带正文、工具参数或结果。"""
    async with _harness(tmp_path) as harness:
        result = await harness.ingest(_turn())

    [accepted] = harness.events.events
    assert accepted.event_type == RuntimeEventType.IMPORT_TURN_ACCEPTED.value
    assert accepted.agent_id == "claude_code"
    # 写成之后才确认：新建话题的真实 id 此时已经确定。
    assert accepted.topic_id == result.topic_id
    assert accepted.data == {
        "source": "claude-code",
        "external_conversation_id": "session-1",
        "external_turn_id": "prompt-1",
        "interaction_id": result.interaction_id,
        "event_count": 3,
        "outcome": "completed",
        "is_new_topic": True,
    }
    assert SECRET not in accepted.model_dump_json()


@pytest.mark.asyncio
async def test_each_import_runs_in_its_own_trace_and_restores_it(tmp_path) -> None:
    """一轮导入在自己的 import- trace 中进行，被动路由继承它；导入结束后 trace 复原。"""
    traces: list[str] = []

    async def gateway(**kwargs):
        traces.append(current_trace_id.get())
        return GatewayDecisionOutcome(decision=_decision("NEW_TOPIC"))

    async with _harness(tmp_path, gateway) as harness:
        await harness.ingest(_turn())
        await harness.ingest(_turn(external_turn_id="prompt-2"))

    assert len(traces) == 2
    assert all(trace.startswith("import-") for trace in traces)
    assert traces[0] != traces[1]
    assert current_trace_id.get() == "system"


@pytest.mark.asyncio
async def test_shutdown_waits_for_inflight_import_and_rejects_new_ones(tmp_path) -> None:
    """关闭后新导入与门外等待的导入以 shutting_down 拒绝；在途导入完成后关闭才返回。"""
    release = asyncio.Event()
    entered = asyncio.Event()

    async def gateway(**kwargs):
        entered.set()
        await release.wait()
        return GatewayDecisionOutcome(decision=_decision("NEW_TOPIC"))

    async with _harness(tmp_path, gateway) as harness:
        inflight = asyncio.create_task(harness.ingest(_turn()))
        await entered.wait()
        # 任务按创建顺序开始执行：同会话的后续轮次先在门外等待，关闭再开始，
        # 迟到的导入最后进入编排器。
        queued = asyncio.create_task(harness.ingest(_turn(external_turn_id="prompt-queued")))
        shutdown = asyncio.create_task(harness.ingestor.shutdown())
        late = asyncio.create_task(harness.ingest(_turn(external_turn_id="prompt-late")))
        with pytest.raises(ImportBusUnavailableError) as late_rejected:
            await late
        shutdown_done_before_release = shutdown.done()
        release.set()
        result = await inflight
        with pytest.raises(ImportBusUnavailableError) as queued_rejected:
            await queued
        report = await shutdown

    assert late_rejected.value.details == {"reason": "shutting_down"}
    assert queued_rejected.value.details == {"reason": "shutting_down"}
    assert shutdown_done_before_release is False
    assert result.status == "accepted"
    assert len(harness.gateway_calls) == 1
    assert report == {"waited_requests": 2}


@pytest.mark.asyncio
async def test_first_placement_determines_topic_once_and_later_placements_reuse_it(
    tmp_path,
) -> None:
    """第一次确定话题经 root API 路由并确认话题；同一轮再次请求沿用同一话题，不再路由。"""
    async with _harness(tmp_path) as harness:
        first = await harness.place(_in_flight())
        again = await harness.place(_in_flight())

    assert first == again
    assert len(harness.gateway_calls) == 1


@pytest.mark.asyncio
async def test_placed_turn_is_written_to_its_placement_without_rerouting(tmp_path) -> None:
    """已确定话题的轮次回流时不再路由，写进该话题。"""
    async with _harness(tmp_path) as harness:
        topic_id = await harness.place(_in_flight())
        # 回流时 Gateway 若再路由会选到另一个话题。
        harness.route_target = "topic-elsewhere"
        result = await harness.ingest(_turn())

    # 确定话题与导入对同一轮推导出同一个交互标识，回流因此沿用已确定的话题。
    assert (result.status, result.topic_id) == ("accepted", topic_id)
    assert len(harness.gateway_calls) == 1


@pytest.mark.parametrize(
    ("stage", "error", "reason"),
    [
        ("gateway", GatewayTimeoutError("deadline"), "gateway_unavailable"),
        (
            "lookup",
            ResourceUnavailableError(
                details={"resource": "topic_thread", "reason": "capacity_rejected"}
            ),
            "capacity_rejected",
        ),
    ],
    ids=["gateway", "topic-thread-full"],
)
@pytest.mark.asyncio
async def test_retryable_failure_during_placement_is_handed_to_the_caller(
    tmp_path, stage, error, reason
) -> None:
    """确定话题时的可重试失败以各自的原因直接交给正在等待的写入方，不记为导入推迟。"""
    gateway_failures = [error] if stage == "gateway" else []

    async def gateway(**kwargs):
        if gateway_failures:
            raise gateway_failures.pop()
        return GatewayDecisionOutcome(decision=_decision("NEW_TOPIC"))

    async with _harness(tmp_path, gateway) as harness:
        if stage == "lookup":
            harness.lookup_failures.append(error)
        with pytest.raises(ImportBusUnavailableError) as rejected:
            await harness.place(_in_flight())

    assert rejected.value.details == {"reason": reason}
    assert harness.events.events == []
