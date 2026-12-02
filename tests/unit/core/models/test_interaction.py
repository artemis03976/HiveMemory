"""轮次事件的单元测试：单个事件的字段规则、一轮事件集的不变量、回复正文与它的截断。"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from hivememory.core.models import (
    TURN_TEXT_MAX_CHARS,
    TurnEvent,
    truncate_turn_reply,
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


@pytest.mark.parametrize(
    ("messages", "expected"),
    [
        # 都放得下：与回复正文相同，没有截断提示。
        (["先读一下", "结论"], "先读一下\n\n结论"),
        # 最后一条本身放不下：只留它开头的部分，结尾写提示；更早的不取，开头单独一段写提示。
        (["过程", "汇" * 2500], "(已截断)\n\n" + "汇" * TURN_TEXT_MAX_CHARS + "(已截断)"),
        # 最后一条放得下、前一条放不下：前一条只留开头并写提示，剩下的字数扣掉拼接用的空行。
        (["程" * 500, "汇" * 1990], "程" * 8 + "(已截断)\n\n" + "汇" * 1990),
        # 最后一条恰好占满：更早的整条不取，只在开头写提示。
        (["过程", "汇" * 1999], "(已截断)\n\n" + "汇" * 1999),
    ],
    ids=["all-fit", "last-too-long", "earlier-clipped", "earlier-dropped"],
)
def test_truncated_reply_starts_from_the_last_assistant_message(messages, expected):
    """截断从最后一条助手正文开始往前取，每一条从它的开头截；截掉了内容的地方写上截断提示，
    提示不计入字数。

    最后一条通常是工作完成的汇报；从整段回复的开头截，留下的只是过程播报。
    """
    events = [_user()] + [
        TurnEvent(kind="assistant_message", sequence=index, content=message)
        for index, message in enumerate(messages, start=1)
    ]

    assert truncate_turn_reply(events, TURN_TEXT_MAX_CHARS) == expected
