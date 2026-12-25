"""话题文件一行的编解码：原样往返，写不下或读不全的内容都明确拒绝。"""

from __future__ import annotations

import json

import pytest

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


def test_text_that_would_read_back_differently_is_rejected_before_writing():
    """拆成两半、各占一个字符的代理对写进 JSON 后会合成一个字符，不能当作原文保存。"""
    split_pair = "\ud83d" + "\ude00"

    with pytest.raises(ValueError, match="read back"):
        encode_record(_turn(make_interaction("i1", split_pair)))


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
