"""话题文件中的一行：领域模型与 JSON Lines 之间的编解码。

每行是一个 UTF-8 JSON 对象，以 LF 结束，在模型字段之外带 ``kind`` 与 ``format_version``。模型
的字段、枚举与校验规则共同决定保存格式：收紧其中任何一项，都可能让已经保存的行读不回来。
"""

from __future__ import annotations

import json

from hivememory.memory_library.topics.models import Topic, TopicInteraction

FORMAT_VERSION = 1

TopicRecord = Topic | TopicInteraction

_KINDS: dict[str, type[TopicRecord]] = {"created": Topic, "interaction": TopicInteraction}


class InvalidRecordError(ValueError):
    """一行不能读成记录；``reason`` 为 ``invalid_record`` 或 ``unknown_format_version``。"""

    def __init__(self, reason: str = "invalid_record") -> None:
        super().__init__(reason)
        self.reason = reason


def encode_record(record: TopicRecord) -> bytes:
    """编码成以 LF 结束的一行；读回来不能与原记录相等时抛出 ``ValueError``，不交出这一行。

    工具参数可以带任意 Python 值，其中 JSON 表达不了的（非有限的数、不是文本的键、日期等）会在
    读回时变样或丢失，因此写入之前就读一遍。
    """
    kind = next(name for name, model in _KINDS.items() if isinstance(record, model))
    body = {"kind": kind, "format_version": FORMAT_VERSION, **record.model_dump()}
    try:
        text = json.dumps(body, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except TypeError as exc:
        raise ValueError("record holds a value that JSON cannot represent") from exc
    # 来源在字符中间截断的文本会留下半个代理对，UTF-8 不能编码它；写成 JSON 的转义，读回时不变。
    line = text.encode("utf-8", "backslashreplace") + b"\n"
    if decode_record(line) != record:
        raise ValueError("record would not be read back unchanged")
    return line


def decode_record(line: bytes) -> TopicRecord:
    """解码以 LF 结束的完整一行，不合格时抛出 ``InvalidRecordError``。

    模型会忽略身份等嵌套对象中的未知字段，也会转换写错类型的值；读回的内容与这一行写着的不完全
    相同就算不合格，不静默丢弃或改写原文。行中没有写出的可选字段取默认值。
    """
    if not line.endswith(b"\n"):
        raise InvalidRecordError
    try:
        body = json.loads(line.decode("utf-8"))
        kind, version = body.pop("kind"), body.pop("format_version")
    except (ValueError, KeyError, AttributeError, TypeError) as exc:
        raise InvalidRecordError from exc
    if version != FORMAT_VERSION:
        raise InvalidRecordError("unknown_format_version")
    try:
        record = _KINDS[kind].model_validate(body)
    except (ValueError, KeyError, TypeError) as exc:
        raise InvalidRecordError from exc
    if record.model_dump(mode="json", exclude_unset=True) != body:
        raise InvalidRecordError
    return record


__all__ = ["FORMAT_VERSION", "InvalidRecordError", "TopicRecord", "decode_record", "encode_record"]
