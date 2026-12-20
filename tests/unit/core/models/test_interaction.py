"""轮次事件与交互的单元测试：单个事件的字段规则、一轮事件集的不变量、封口交互的身份与事件约束、
回复正文、最后一条助手消息与一轮原文的估算 token 数。"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from hivememory.core.models import (
    ActorIdentity,
    Interaction,
    TurnEvent,
    WorkspaceAssetRef,
    estimate_turn_tokens,
    final_assistant_message,
    turn_reply_text,
    validate_turn_events,
)


def _user(sequence: int = 0) -> TurnEvent:
    return TurnEvent(kind="user_message", sequence=sequence, content="问题")


def _call(sequence: int, action_id: str = "a1", **fields: Any) -> TurnEvent:
    return TurnEvent(kind="tool_call", sequence=sequence, content="", action_id=action_id, **fields)


class TestTurnEventFields:
    def test_capability_and_external_calls_share_one_shape(self):
        """能力调用写动词与作用对象，外部工具写工具名；无法解析的 MTP 指令二者都为空。"""
        read = _call(1, verb="READ", targets=("fact_a", "fact_b"))
        bash = _call(2, "a2", tool_name="Bash", tool_args={"command": "ls"})
        unparsed = TurnEvent(kind="tool_call", sequence=3, content="⟪ READ ⟫", action_id="a3")

        assert (read.verb, read.targets, read.tool_name) == ("READ", ("fact_a", "fact_b"), None)
        assert (bash.verb, bash.tool_name, dict(bash.tool_args or {})) == (
            None,
            "Bash",
            {"command": "ls"},
        )
        assert (unparsed.verb, unparsed.tool_name, unparsed.targets) == (None, None, ())

    @pytest.mark.parametrize(
        ("kind", "fields", "match"),
        [
            ("assistant_message", {"status": "success", "result": "ok"}, "cannot carry"),
            ("assistant_message", {"action_id": "a1"}, "cannot carry: action_id"),
            ("subagent_message", {"status": "success", "result": "ok"}, "cannot carry"),
            ("subagent_message", {"response_index": 1}, "cannot carry: response_index"),
            ("user_message", {"response_index": 1}, "cannot carry: response_index"),
            ("thought", {"response_index": 0}, "greater than or equal to 1"),
        ],
        ids=[
            "outcome-on-text",
            "action-id-on-text",
            "outcome-on-subagent-message",
            "response-index-on-subagent-message",
            "response-index-on-user-message",
            "response-index-from-one",
        ],
    )
    def test_call_fields_only_appear_on_tool_calls(self, kind, fields, match):
        """调用标识与结局只在工具调用上；响应序号只在模型产生的事件上，从 1 起；
        子 Agent 交回的消息只有原文。"""
        with pytest.raises(ValidationError, match=match):
            TurnEvent(kind=kind, sequence=1, content="", **fields)

    @pytest.mark.parametrize(
        ("fields", "match"),
        [
            ({}, "tool_call event requires action_id"),
            ({"action_id": "a1", "verb": "READ", "tool_name": "Read"}, "both verb and tool_name"),
            ({"action_id": "a1", "targets": ("x",)}, "without verb cannot carry targets"),
            ({"action_id": "a1", "status": "success"}, "status and result together"),
            ({"action_id": "a1", "result": "ok"}, "status and result together"),
            (
                {"action_id": "a1", "produced_aliases": ("x",)},
                "without outcome cannot carry produced_aliases",
            ),
        ],
        ids=[
            "without-action-id",
            "verb-and-tool-name",
            "targets-without-verb",
            "status-without-result",
            "result-without-status",
            "produced-without-outcome",
        ],
    )
    def test_tool_call_requires_identity_one_callee_and_whole_outcome(self, fields, match):
        with pytest.raises(ValidationError, match=match):
            TurnEvent(kind="tool_call", sequence=1, content="", **fields)

    @pytest.mark.parametrize(
        "fields",
        [{"role": "assistant"}, {"status": "failed", "result": "x"}],
        ids=["removed-field", "status-outside-vocabulary"],
    )
    def test_removed_fields_and_unknown_statuses_are_rejected(self, fields):
        """事件只接受当前字段集；状态只取 success、ack、error、cancelled。"""
        with pytest.raises(ValidationError):
            TurnEvent(kind="tool_call", sequence=1, content="", action_id="a1", **fields)


class TestWithOutcome:
    def test_outcome_completes_the_call_in_place_of_the_original(self):
        """补全只添加结局，调用一方的字段与序号不变。"""
        call = _call(3, verb="WRITE", tool_args={"content": "x"})

        done = call.with_outcome("ack", "已登记", ("draft_a",))

        assert (done.sequence, done.action_id, done.verb, dict(done.tool_args or {})) == (
            3,
            "a1",
            "WRITE",
            {"content": "x"},
        )
        assert (done.status, done.result, done.produced_aliases) == ("ack", "已登记", ("draft_a",))

    def test_outcome_is_recorded_only_once(self):
        """已有结局的调用不能再补全，避免把两次返回记到同一个调用上。"""
        done = _call(1).with_outcome("success", "ok")

        with pytest.raises(ValueError, match="already has an outcome"):
            done.with_outcome("error", "again")


def _text(sequence: int, response_index: int | None = None) -> TurnEvent:
    return TurnEvent(
        kind="assistant_message", sequence=sequence, content="正文", response_index=response_index
    )


def _subagent(sequence: int) -> TurnEvent:
    return TurnEvent(kind="subagent_message", sequence=sequence, content="子 Agent 的报告")


class TestValidateTurnEvents:
    def test_accepts_turn_with_call_without_outcome(self):
        """没有结局的调用表示结局没有记录，是合法的一轮。"""
        validate_turn_events([_user(), _call(1, status="success", result="ok"), _call(2, "a2")])

    def test_accepts_response_indexes_on_every_model_event_without_decreasing(self):
        """同一次响应的事件共用序号，序号可以跳过；子 Agent 消息不带也不打断全有。"""
        validate_turn_events(
            [
                _user(),
                _text(1, 1),
                _call(2, response_index=1),
                _subagent(3),
                _call(4, "a2", response_index=3),
                _text(5, 3),
            ]
        )

    @pytest.mark.parametrize(
        ("events", "match"),
        [
            ([], "start with the user message"),
            ([_call(0)], "start with the user message"),
            ([_user(1)], "start with the user message"),
            ([_user(), _user(1)], "exactly one user message"),
            ([_user(), _call(1), _call(1, "a2")], "strictly increasing"),
            ([_user(), _call(1), _call(2)], "duplicate tool_call action_id"),
            ([_user(), _text(1, 1), _call(2)], "every model event of a turn or on none"),
            ([_user(), _text(1, 2), _call(2, response_index=1)], "must not decrease"),
        ],
        ids=[
            "empty",
            "missing-user-message",
            "user-message-not-at-zero",
            "second-user-message",
            "repeated-sequence",
            "duplicate-call",
            "response-index-on-some-events",
            "response-index-decreasing",
        ],
    )
    def test_rejects_turns_that_break_an_invariant(self, events, match):
        with pytest.raises(ValueError, match=match):
            validate_turn_events(events)


def _interaction(events: list[TurnEvent], **fields: Any) -> Interaction:
    return Interaction(
        **{
            "interaction_id": "i1",
            "session_id": "s1",
            "identity": ActorIdentity(user_id="u1", agent_id="claude-code"),
            "outcome": "completed",
            "turn_events": events,
            **fields,
        }
    )


class TestInteraction:
    @pytest.mark.parametrize(
        "events",
        [
            [
                _user(),
                _text(1, 1),
                _call(2, response_index=1, tool_args={"paths": ["a.md", {"line": 3}]}),
                _call(3, "a2", response_index=1, status="success", result="ok"),
                _text(5, 2),
            ],
            [_subagent(1), _text(4, 1), _call(6, response_index=1)],
        ],
        ids=["with-user-request", "wake-without-user-request"],
    )
    def test_events_round_trip_in_source_order(self, events):
        """有用户请求的一轮与后台唤醒的一轮都能封口；序号的起点与间隔、未记录的工具结局、来源时间
        的缺失与附件引用经 JSON 往返后不变。"""
        interaction = _interaction(
            events,
            started_at=1700000000.5,
            used_attachments=(WorkspaceAssetRef(token="tok", asset_id="asset"),),
        )

        restored = Interaction.model_validate_json(interaction.model_dump_json())

        assert restored == interaction
        assert [event.sequence for event in restored.turn_events] == [
            event.sequence for event in events
        ]
        assert (restored.started_at, restored.completed_at) == (1700000000.5, None)

    @pytest.mark.parametrize(
        ("events", "fields", "match"),
        [
            ([], {}, "must not be empty"),
            ([_text(-1)], {}, "non-negative and strictly increasing"),
            ([_text(2), _call(3), _call(4)], {}, "duplicate tool_call action_id"),
            ([_user()], {"interaction_id": ""}, "at least 1 character"),
            ([_user()], {"session_id": ""}, "at least 1 character"),
        ],
        ids=["empty", "negative-sequence", "duplicate-call", "blank-interaction", "blank-session"],
    )
    def test_rejects_interactions_that_break_an_invariant(self, events, fields, match):
        """交互与来源会话的标识不能为空；事件非空、序号非负，其余规则与提交的一轮相同。"""
        with pytest.raises(ValidationError, match=match):
            _interaction(events, **fields)


def test_reply_text_joins_assistant_messages_in_sequence_order_with_blank_lines():
    """回复正文只取助手正文，按序号以空行拼接；没有助手正文时为空串。

    思考与子 Agent 交回的消息不是回复：回复正文是 Gateway 的最近轮次上文，
    混入子 Agent 的报告会让话题路由读取它们的全文。
    """
    events = [
        _user(),
        TurnEvent(kind="assistant_message", sequence=4, content="结论"),
        TurnEvent(kind="thought", sequence=1, content="思考"),
        TurnEvent(kind="assistant_message", sequence=2, content="先读一下"),
        _call(3, verb="READ", targets=("fact_a",)),
        TurnEvent(kind="subagent_message", sequence=5, content="子 Agent 的报告"),
    ]

    assert turn_reply_text(events) == "先读一下\n\n结论"
    assert turn_reply_text([_user()]) == ""


def test_final_assistant_message_is_the_last_assistant_message_by_sequence():
    """只给模型看一轮回复的一部分时取最后一条助手消息（按序号，不按列表顺序）；之前的助手消息与
    子 Agent 的报告都不并进来，没有助手消息时为空串。"""
    events = [
        _user(),
        TurnEvent(kind="assistant_message", sequence=4, content="结论"),
        TurnEvent(kind="assistant_message", sequence=2, content="先读一下"),
        TurnEvent(kind="subagent_message", sequence=5, content="子 Agent 的报告"),
    ]

    assert final_assistant_message(events) == "结论"
    assert final_assistant_message([_user()]) == ""


def test_turn_tokens_count_the_raw_text_and_structured_calls_without_their_instruction():
    """一轮的估算量只计原文：消息与思考的正文，结构化调用的动词或工具名、目标、紧凑 JSON 参数（非
    ASCII 字符不转义）与完整的结果，解析不了的调用计原文；不计结构化调用的指令原文，也不受生成材料中
    工具结果展示上限的影响。"""
    events = [
        TurnEvent(kind="user_message", sequence=0, content="u" * 40),
        TurnEvent(kind="thought", sequence=1, content="t" * 40),
        TurnEvent(kind="assistant_message", sequence=2, content="a" * 40),
        # 结构化调用：指令原文不计；结果比生成材料的展示上限（800 个字符）长得多，照样整段计入。
        TurnEvent(
            kind="tool_call",
            sequence=3,
            content="R" * 400,
            action_id="c1",
            verb="READ",
            targets=("mem_1",),
            tool_args={"b": [2, 1], "a": "世界"},
            status="success",
            result="r" * 4000,
        ),
        # 解析不了的调用：计原文与结果。
        TurnEvent(
            kind="tool_call",
            sequence=4,
            content="x" * 60,
            action_id="c2",
            status="error",
            result="e" * 20,
        ),
        TurnEvent(kind="subagent_message", sequence=5, content="s" * 40),
    ]

    # 其他字符：四段正文 160，READ 4，mem_1 5，参数 {"a":"世界","b":[2,1]} 中除两个汉字外 18，
    # 结果 4,000，解析不了的调用 60 与它的结果 20，共 4,267；汉字 2。整轮换算一次：4267 // 4 + 2 // 2。
    assert estimate_turn_tokens(events) == 1066 + 1
