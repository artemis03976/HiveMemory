"""话题时间线原始记录的编解码单元测试。

保护的契约：建立、交互与元信息更新三种记录各编码为以一个 LF 结束的一行 UTF-8 JSON，正文中的换行
转义在行内、中文原样保存，解码后与原记录相等；缺少结尾 LF、不是 JSON 对象、原文版本或记录种类
不认识，以及带有记录不接受的字段的行都解码失败。
"""

from __future__ import annotations

import pytest

from hivememory.core.models import Topic, TopicInteraction
from hivememory.memory_library.topics.records import (
    TopicMetadataUpdate,
    decode_record,
    encode_record,
)
from tests.helpers.sessions import make_interaction
from tests.helpers.workspace import make_identity_scope

_WORKSPACE = make_identity_scope(user_id="u1").workspace_identity
_TOPIC = Topic.create("X", _WORKSPACE, created_at=1.0, initial_request="帮我比较两套部署方案")
_PLACED = TopicInteraction(
    topic_id="X",
    position=1,
    received_at=2.5,
    interaction=make_interaction("I1", user_message="第一行\n第二行", reply="好的"),
)


@pytest.mark.parametrize(
    "record",
    [
        _TOPIC,
        _PLACED,
        TopicMetadataUpdate(topic_id="X", topic_title="部署方案比较", topic_summary="比较\n两套"),
    ],
    ids=["created", "interaction", "metadata"],
)
def test_each_record_is_one_line_that_decodes_to_the_same_record(record):
    line = encode_record(record)

    assert line.endswith(b"\n")
    assert line.count(b"\n") == 1
    assert decode_record(line) == record


def test_chinese_text_is_kept_as_utf8_in_the_line():
    assert "第一行".encode() in encode_record(_PLACED)


@pytest.mark.parametrize(
    ("line", "match"),
    [
        (encode_record(_TOPIC).rstrip(b"\n"), "must end with LF"),
        (b"[1]\n", "must be a JSON object"),
        (encode_record(_TOPIC).replace(b'"format_version":1', b'"format_version":2'), "version"),
        (encode_record(_TOPIC).replace(b'"kind":"created"', b'"kind":"retired"'), "unknown"),
        (encode_record(_TOPIC).replace(b'"created_at"', b'"note":"x","created_at"'), "Extra"),
    ],
    ids=["missing-lf", "not-object", "unknown-version", "unknown-kind", "extra-field"],
)
def test_lines_that_are_not_a_record_fail_to_decode(line, match):
    with pytest.raises(ValueError, match=match):
        decode_record(line)
