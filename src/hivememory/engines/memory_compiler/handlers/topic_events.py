"""话题原文中单个事件的展示：完整展开、只占一行的定位线索，以及篇幅不够时按字段截短。

原文完整保存在时间线上，这里只决定再次交付历史时展示什么。消息与思考保留原文和换行；调用保留记录的
名称、作用对象、结构化参数、结局与结果原文。HiveMemory 的读取、检索、写入与修订把记忆系统已经交付
或接手的内容带回了交互（回声）：回查时只交付当时请求了什么、调用怎样结束，省去返回的记忆正文、写入
正文与修订指令，也不回填可能含有同样正文的指令原文与完整参数。外部工具即使与动词同名也照常展开。
结果没有记录、返回空文本与因回声省去正文分别说明，不混为一谈。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal

from hivememory.core.models import TurnEvent
from hivememory.i18n.memory_compiler import get_topic_read_text

# 回查历史时只交付行为线索的 HiveMemory 能力；RUN 与 CALL 的结果不是记忆的回流，照常展开。
_MEMORY_OPERATIONS = frozenset({"READ", "SEARCH", "WRITE", "UPDATE"})


@dataclass(frozen=True)
class _Field:
    """事件展开后的一项。``label`` 是它的名称，定位线索据此说明省略了什么；说明项没有名称，不算
    内容。``layout`` 决定怎样展示：正文直接写出，单行项与名称同行，多行项另起一行。
    """

    label: str
    text: str
    layout: Literal["plain", "inline", "block"]

    @property
    def is_content(self) -> bool:
        return bool(self.label)

    def render(self) -> str:
        if self.layout == "plain":
            return self.text
        if self.layout == "inline":
            return f"{self.label}  {self.text}"
        return f"{self.label}\n{self.text}"


def render_event(event: TurnEvent, language: str | None) -> str:
    """一个事件的完整展开：一行标明原序号、种类、名称与结局，其后是允许交付的各项。"""
    return "\n".join([_header(event, language), *(f.render() for f in _fields(event, language))])


def render_locator(event: TurnEvent, target: str, language: str | None) -> str:
    """一个事件只占一行的定位线索：可以直接读取的目标、种类与结局，以及这一行省略了哪些内容。"""
    parts = [target, _short_name(event, language)]
    omitted = [f.label for f in _fields(event, language) if f.is_content]
    if omitted:
        separator = _text("field_separator", language)
        parts.append(_text("locator_omitted", language).format(fields=separator.join(omitted)))
    return "  ".join(parts)


def render_event_within(event: TurnEvent, room: int, language: str | None) -> str:
    """完整展开放不进 ``room`` 时按展示顺序保留各项：放不下的那一项在剩余篇幅内保留首尾并标出
    省略的字符数，其后的内容项只列出名称。种类、名称与结局总在第一行，不被截掉。
    """
    full = render_event(event, language)
    if len(full) <= room:
        return full
    fields = _fields(event, language)
    lines = [_header(event, language)]
    for index, field in enumerate(fields):
        note = _unshown_note(fields[index + 1 :], language)
        used = len("\n".join(lines)) + 1 + (len(note) + 1 if note else 0)
        rendered = field.render()
        if used + len(rendered) <= room:
            lines.append(rendered)
            continue
        lines.append(_clip_field(field, room - used, language))
        if note:
            lines.append(note)
        break
    return "\n".join(lines)


def _fields(event: TurnEvent, language: str | None) -> list[_Field]:
    if event.kind != "tool_call":
        return [_Field(_text("field_body", language), event.content, "plain")]
    if event.verb in _MEMORY_OPERATIONS:
        return _memory_operation_fields(event, language)
    fields: list[_Field] = []
    if event.verb is None and event.tool_name is None and event.content:
        fields.append(_Field(_text("field_raw", language), event.content, "block"))
    if event.targets:
        fields.append(_Field(_text("field_targets", language), ", ".join(event.targets), "inline"))
    if event.tool_args:
        args = json.dumps(dict(event.tool_args), ensure_ascii=False, default=str)
        fields.append(_Field(_text("field_args", language), args, "inline"))
    if event.result:
        fields.append(_Field(_text("field_result", language), event.result, "block"))
    elif event.result == "":
        fields.append(_Field("", _text("result_empty", language), "plain"))
    return fields


def _memory_operation_fields(event: TurnEvent, language: str | None) -> list[_Field]:
    """记忆操作只交付行为线索：读取与修订的目标、检索的查询、发起写入这件事，以及结果怎样处理。"""
    fields: list[_Field] = []
    if event.verb in {"READ", "UPDATE"} and event.targets:
        fields.append(_Field(_text("field_targets", language), ", ".join(event.targets), "inline"))
    query = event.tool_args.get("query") if event.tool_args is not None else None
    if event.verb == "SEARCH" and isinstance(query, str) and query:
        fields.append(_Field(_text("field_query", language), query, "inline"))
    if event.verb == "WRITE":
        fields.append(_Field("", _text("write_requested", language), "plain"))
    if event.result == "":
        fields.append(_Field("", _text("result_empty", language), "plain"))
    elif event.result is not None:
        fields.append(_Field("", _text("echo_omitted", language), "plain"))
    return fields


def _header(event: TurnEvent, language: str | None) -> str:
    parts = [_text("event", language).format(sequence=event.sequence), _kind(event, language)]
    if event.kind == "tool_call":
        parts.append(_status(event, language))
    return " · ".join(parts)


def _short_name(event: TurnEvent, language: str | None) -> str:
    """定位线索中的名称与结局：外部工具只写原名，能力写动词，消息写种类。"""
    if event.kind != "tool_call":
        return _kind(event, language)
    name = event.tool_name or _kind(event, language)
    return f"{name} {_status(event, language)}"


def _kind(event: TurnEvent, language: str | None) -> str:
    if event.kind != "tool_call":
        return _text(f"kind_{event.kind}", language)
    if event.tool_name is not None:
        return _text("kind_tool", language).format(name=event.tool_name)
    if event.verb is not None:
        return _text("capability", language).format(verb=event.verb)
    return _text("kind_unidentified_call", language)


def _status(event: TurnEvent, language: str | None) -> str:
    return _text(f"event_status_{event.status or 'none'}", language)


def _unshown_note(fields: list[_Field], language: str | None) -> str:
    labels = [f.label for f in fields if f.is_content]
    if not labels:
        return ""
    separator = _text("field_separator", language)
    return _text("fields_unshown", language).format(fields=separator.join(labels))


def _clip_field(field: _Field, room: int, language: str | None) -> str:
    """在 ``room`` 个字符内保留这一项正文的首尾，中间写明省略了多少字符。

    标记的长度随省略数的位数变化：先按整段长度留出最长的标记，再写实际省略数，合计不超过 ``room``。
    """
    available = max(room - len(_Field(field.label, "", field.layout).render()), 0)
    text = field.text
    longest_marker = len(_text("clipped", language).format(count=len(text)))
    keep = max(available - longest_marker, 0)
    marker = _text("clipped", language).format(count=len(text) - keep)
    head = (keep + 1) // 2
    tail = keep // 2
    clipped = text[:head] + marker + (text[-tail:] if tail else "")
    return _Field(field.label, clipped, field.layout).render()


def _text(key: str, language: str | None) -> str:
    return get_topic_read_text(key, language)
