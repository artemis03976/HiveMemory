"""写一条进展的生成材料：已有进展逐条列出，整轮原文按实际轮号、原次序与结局呈现，记忆能力不带回声，
外部工具结果按首尾 800 字符节选。"""

from __future__ import annotations

import pytest

from hivememory.core.models import TurnEvent
from hivememory.engines.memory_compiler import compile_progress_material
from hivememory.memory_library.short_term.models import ProgressEntry
from hivememory.memory_library.topics.models import TopicInteraction
from tests.helpers.topics import TOPIC_A, make_interaction


def _row(position: int, *events: TurnEvent, outcome: str = "completed") -> TopicInteraction:
    return TopicInteraction(
        topic_id=TOPIC_A,
        position=position,
        received_at=float(position),
        interaction=make_interaction(f"i{position}", outcome=outcome, turn_events=events),
    )


def _entry(number: int, text: str) -> ProgressEntry:
    return ProgressEntry(
        topic_id=TOPIC_A,
        entry_number=number,
        text=text,
        written_at=0.0,
        first_position=number,
        last_position=number,
        from_interaction_id=f"i{number}",
        to_interaction_id=f"i{number}",
        to_event_seq=0,
    )


def _call(sequence: int, **fields) -> TurnEvent:
    return TurnEvent(
        kind="tool_call", sequence=sequence, content="", action_id=f"c{sequence}", **fields
    )


def test_existing_entries_are_listed_and_an_empty_catalogue_gives_no_background():
    previous, _ = compile_progress_material(
        (_entry(1, "定下了部署方案"), _entry(2, "部署到测试环境")), ()
    )

    assert previous == "- 定下了部署方案\n\n- 部署到测试环境"
    assert compile_progress_material((), ()) == ("", "")


def test_turns_keep_their_positions_order_roles_and_outcomes():
    """后台唤醒开头、没有用户消息的失败一轮，取消的一轮与完成的一轮：轮号取时间线上的位置，事件按
    原次序呈现；记忆的 READ 只留目标、不带读回的正文，同名的外部工具保留参数与结果；写入、修订、
    委托与解析不了的指令不进入材料；没有记下结局、空结果与报错各自可辨。"""
    rows = (
        _row(
            9,
            TurnEvent(kind="thought", sequence=1, content="  先看日志  \n"),
            TurnEvent(kind="thought", sequence=2, content=" \n "),
            _call(
                3,
                verb="READ",
                targets=("mem_a", "mem_b"),
                status="success",
                result="已有记忆的正文",
            ),
            _call(
                4,
                tool_name="READ",
                tool_args={"path": "a.txt"},
                status="success",
                result="文件内容",
            ),
            _call(
                5, verb="SEARCH", tool_args={"query": "部署"}, status="success", result="命中两条"
            ),
            _call(6, verb="RUN", targets=("deploy",), status="success", result="部署输出"),
            _call(7, verb="RUN", targets=("check",)),
            _call(8, tool_name="Bash", tool_args={"command": "ls"}),
            _call(9, tool_name="Grep", tool_args={"pattern": "x"}, status="success", result="  "),
            _call(
                10,
                tool_name="Bash",
                tool_args={"command": "make"},
                status="error",
                result="第一行\n第二行",
            ),
            TurnEvent(kind="subagent_message", sequence=11, content="子任务完成"),
            TurnEvent(kind="assistant_message", sequence=12, content="部署失败"),
            outcome="failed",
        ),
        _row(
            10,
            TurnEvent(kind="user_message", sequence=0, content="记下来"),
            _call(
                1,
                verb="WRITE",
                tool_args={"content": "写入的正文"},
                status="ack",
                result="已登记",
                produced_aliases=("pending_1",),
            ),
            _call(2, verb="UPDATE", targets=("mem_a",), status="ack", result="已登记"),
            _call(3, verb="CALL", targets=("reviewer",), status="success", result="委托结果"),
            TurnEvent(kind="tool_call", sequence=4, content="<<不完整的指令", action_id="c4"),
            outcome="cancelled",
        ),
        _row(
            11,
            TurnEvent(kind="user_message", sequence=0, content="继续"),
            TurnEvent(kind="assistant_message", sequence=1, content="好"),
        ),
    )

    _, turns = compile_progress_material((), rows)

    assert turns == (
        "[Turn 9]\n"
        "[Outcome: failed] This turn did not complete normally.\n"
        "- THOUGHT: 先看日志\n"
        "- READ: mem_a, mem_b\n"
        '- TOOL: READ {"path": "a.txt"}\n'
        "  RESULT: 文件内容\n"
        '- SEARCH: "部署"\n'
        "- RUN: deploy (success)\n"
        "- RUN: check (no result)\n"
        '- TOOL: Bash {"command": "ls"}\n'
        '- TOOL: Grep {"pattern": "x"}\n'
        "  RESULT: (empty)\n"
        '- TOOL: Bash {"command": "make"}\n'
        "  RESULT (error): 第一行\n"
        "  第二行\n"
        "[Subagent]: 子任务完成\n"
        "[Assistant]: 部署失败"
        "\n\n"
        "[Turn 10]\n"
        "[Outcome: cancelled] This turn did not complete normally.\n"
        "[User]: 记下来"
        "\n\n"
        "[Turn 11]\n"
        "[User]: 继续\n"
        "[Assistant]: 好"
    )


@pytest.mark.parametrize(
    ("length", "rendered"),
    [
        (800, "a" * 400 + "b" * 400),
        (801, "a" * 400 + " …[1 chars omitted]… " + "b" * 400),
    ],
    ids=["at-the-limit", "one-over"],
)
def test_a_long_tool_result_keeps_its_head_and_tail(length, rendered):
    result = "a" * 400 + "m" * (length - 800) + "b" * 400
    rows = (_row(1, _call(0, tool_name="Bash", status="success", result=result)),)

    _, turns = compile_progress_material((), rows)

    assert turns == f"[Turn 1]\n- TOOL: Bash\n  RESULT: {rendered}"
