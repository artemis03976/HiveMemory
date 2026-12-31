"""旧样本的转换：整组跳过的话题、交付顺序、构造出的交互，以及不合格的输入在登记导入之前整份拒绝。"""

from __future__ import annotations

import json

import pytest

from hivememory.core.models import ActorIdentity, TurnEvent
from hivememory_lab.replay.sample import SampleError, convert_sample
from tests.helpers.replay import sample_bytes, sample_topic, sample_turn


def _order(content: bytes) -> list[tuple[str, str, float]]:
    return [
        (turn.source_topic_id, turn.interaction.interaction_id, turn.received_at)
        for turn in convert_sample(content).turns
    ]


def test_empty_and_incomplete_topics_are_skipped_as_whole_groups():
    """没有轮次的话题与当时有轮次解码失败的话题都整组不交付，只计数。"""
    converted = convert_sample(
        sample_bytes(
            sample_topic("A", sample_turn("a1", 0), sample_turn("a2", 60)),
            sample_topic("E"),
            sample_topic("I", sample_turn("i1", 30), skipped_turns=2),
            sample_topic("B", sample_turn("b1", 10)),
        )
    )

    assert (converted.topics, converted.empty_topics, converted.incomplete_topics) == (2, 1, 1)
    assert [turn.interaction.interaction_id for turn in converted.turns] == ["a1", "b1", "a2"]


def test_topics_keep_their_own_order_and_interleave_by_receive_time():
    """话题之间按接收时刻归并，同一时刻样本中靠前的话题先交；话题内即使时刻回拨也不重排。"""
    content = sample_bytes(
        sample_topic("A", sample_turn("a1", 0), sample_turn("a2", 3600), sample_turn("a3", 200)),
        sample_topic("B", sample_turn("b1", 300), sample_turn("b2", 3600)),
    )

    assert _order(content) == [
        ("A", "a1", 0.0),
        ("B", "b1", 300.0),
        ("A", "a2", 3600.0),
        ("A", "a3", 200.0),
        ("B", "b2", 3600.0),
    ]


def test_a_turn_keeps_its_source_fields_and_marks_what_the_old_format_lacks():
    """轮次标识、Agent、结局与事件保留原值；来源会话与用户记为回放标记，起止时间与模型保持未知。"""
    old = sample_turn("t1", 1793395480.5, "看看这个报错", agent_id="codex", outcome="cancelled")

    [turn] = convert_sample(sample_bytes(sample_topic("A", old))).turns

    interaction = turn.interaction
    assert (turn.source_topic_id, turn.received_at) == ("A", 1793395480.5)
    assert (interaction.interaction_id, interaction.session_id) == ("t1", "replay")
    assert interaction.identity == ActorIdentity(user_id="replay", agent_id="codex")
    assert interaction.outcome == "cancelled"
    assert interaction.turn_events == tuple(TurnEvent.model_validate(e) for e in old["events"])
    assert (interaction.started_at, interaction.completed_at, interaction.model_used) == (
        None,
        None,
        "",
    )


def _without(key: str) -> dict:
    turn = sample_turn("a2", 60, "机密的原文")
    del turn[key]
    return turn


def _with(**fields) -> dict:
    return {**sample_turn("a2", 60, "机密的原文"), **fields}


@pytest.mark.parametrize(
    ("second_line", "expected"),
    [
        ("{not json", "line 2: not JSON"),
        (json.dumps(["A"]), "line 2: each line holds one topic object"),
        (
            json.dumps(sample_topic("A", sample_turn("x1", 0))),
            "line 2 topic=A: source topic repeated",
        ),
        (
            json.dumps(sample_topic("B", sample_turn("b1", 0), _without("agent_id"))),
            "line 2 topic=B position=2: missing agent_id",
        ),
        (
            json.dumps(sample_topic("B", sample_turn("b1", 0), _with(agent_id="system"))),
            "line 2 topic=B position=2: input: Value error, interaction must name the user",
        ),
        (
            json.dumps(sample_topic("B", sample_turn("b1", 0), _with(events=[{"kind": "note"}]))),
            "line 2 topic=B position=2: kind:",
        ),
        (
            json.dumps(sample_topic("B", sample_turn("b1", 0), _with(created_at=float("inf")))),
            "line 2 topic=B position=2: created_at must be a finite number",
        ),
        (
            json.dumps(sample_topic("B", sample_turn("b1", 0), _with(turn_id="a1"))),
            "line 2 topic=B position=2: turn_id repeated",
        ),
    ],
    ids=[
        "not-json",
        "not-an-object",
        "topic-repeated",
        "field-missing",
        "interaction-invalid",
        "event-invalid",
        "time-not-finite",
        "turn-repeated",
    ],
)
def test_an_invalid_line_refuses_the_whole_sample_with_its_location(second_line, expected):
    """报告所在的行、来源话题与话题内的位置，不带原文；不跳过这一轮继续转换。"""
    content = sample_bytes(sample_topic("A", sample_turn("a1", 0))) + second_line.encode() + b"\n"

    with pytest.raises(SampleError) as caught:
        convert_sample(content)

    assert str(caught.value).startswith(expected)
    assert "机密的原文" not in str(caught.value)


def test_a_sample_with_nothing_to_deliver_is_refused():
    content = sample_bytes(
        sample_topic("E"), sample_topic("I", sample_turn("i1", 0), skipped_turns=1)
    )

    with pytest.raises(SampleError, match="no usable interactions: empty_topics=1 incomplete"):
        convert_sample(content)
