"""话题文件一行的编解码：原样往返，写不下或读不全的内容都明确拒绝。"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from hivememory.core.models import TurnEvent
from hivememory.memory_library.topics.models import TopicInteraction
from hivememory.memory_library.topics.records import (
    InvalidRecordError,
    decode_record,
    encode_record,
)
from tests.helpers.topics import (
    TOPIC_A,
    make_background_interaction,
    make_interaction,
    make_topic,
)


def _turn(interaction) -> TopicInteraction:
    return TopicInteraction(
        topic_id=TOPIC_A, position=1, received_at=200.5, interaction=interaction
    )


@pytest.mark.parametrize(
    "record",
    [
        make_topic(topic_summary="帮我看看\n这个报错"),
        _turn(make_background_interaction("i1")),
        # 换行、行分隔符与来源在字符中间截断后留下的半个代理对，都不能把一行拆开或改写。
        _turn(make_interaction("i1", "第一行\r\n第二行\u2028第三行\ud83d", started_at=1.0)),
    ],
    ids=["topic", "background-turn", "awkward-text"],
)
def test_record_is_one_line_that_reads_back_equal(record):
    line = encode_record(record)

    assert (line.count(b"\n"), line[-1:]) == (1, b"\n")
    assert decode_record(line) == record


@pytest.mark.parametrize(
    "value",
    [float("nan"), datetime(2026, 12, 24, tzinfo=UTC), {1: "x"}],
    ids=["nan", "datetime", "numeric-key"],
)
def test_value_that_json_cannot_hold_is_rejected_before_writing(value):
    """工具参数里有写进 JSON 会变样或丢失的值时拒绝编码，不保存一份读不回来的原文。"""
    call = TurnEvent(
        kind="tool_call",
        sequence=0,
        content="",
        action_id="a1",
        tool_name="Bash",
        tool_args={"value": value},
    )

    with pytest.raises(ValueError):
        encode_record(_turn(make_interaction("i1", turn_events=(call,))))


def _edited(edit) -> bytes:
    body = json.loads(encode_record(_turn(make_interaction("i1"))))
    edit(body)
    return json.dumps(body).encode() + b"\n"


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        (b"not json\n", "invalid_record"),
        (b"[]\n", "invalid_record"),
        (encode_record(make_topic()).rstrip(b"\n"), "invalid_record"),
        (_edited(lambda body: body.pop("format_version")), "invalid_record"),
        (_edited(lambda body: body.update(kind="renamed")), "invalid_record"),
        (_edited(lambda body: body.update(note="x")), "invalid_record"),
        # 身份模型会忽略未知字段，时间与位置会把文本转换成数字；都不能静默接受。
        (_edited(lambda body: body["interaction"]["identity"].update(team="x")), "invalid_record"),
        (_edited(lambda body: body.update(position="1")), "invalid_record"),
        (_edited(lambda body: body["interaction"].update(turn_events=[])), "invalid_record"),
        (_edited(lambda body: body.update(format_version=2)), "unknown_format_version"),
    ],
    ids=[
        "not-json",
        "not-an-object",
        "without-line-end",
        "without-version",
        "unknown-kind",
        "unknown-field",
        "unknown-nested-field",
        "converted-value",
        "turn-without-events",
        "newer-version",
    ],
)
def test_line_that_cannot_be_read_unchanged_is_rejected(line, reason):
    with pytest.raises(InvalidRecordError) as caught:
        decode_record(line)

    assert caught.value.reason == reason
