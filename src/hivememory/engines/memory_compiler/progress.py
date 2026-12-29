"""写一条进展的生成材料：已有进展的正文，与要整理的一段整轮原文。

直接从进展条目与话题时间线上的整轮编译，同样的输入总得到同样的文本。原文与感知的计量都不受这里
影响：节选只出现在交给模型的文本中。

一轮标上它在话题时间线上的位置，结局不是 completed 时在轮首注明。事件按原顺序呈现：

- 用户、助手与子 Agent 的消息照实际出现的位置全文呈现，没有用户消息的一轮不补造请求；子 Agent
  自己的过程不在原文中，交回的消息是它唯一留下的内容。思考去掉首尾空白后呈现，空白的思考不呈现；
- 记忆能力只留一行：READ 写目标，SEARCH 写查询，RUN 写目标与已知的结局。READ、SEARCH 读回的是
  已有记忆，带进材料会被再次整理；WRITE、UPDATE、CALL 与解析不了的指令不呈现；
- 外部工具（即使与能力动词同名）写出完整参数，记有结局时其后是结果：没有记下结局不等于没有完成，
  不作断言；空结果写明为空，报错的结果单独标出。单条结果超过上限时保留首尾、省略中段，报错常在
  末尾。其余内容没有总量上限。
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from hivememory.core.models import TurnEvent
from hivememory.memory_library.short_term.models import ProgressEntry
from hivememory.memory_library.topics.models import TopicInteraction

# 单条外部工具结果首尾一共保留这么多字符，省略标记另计。
_RESULT_MAX_CHARS = 800


def compile_progress_material(
    entries: Sequence[ProgressEntry], rows: Sequence[TopicInteraction]
) -> tuple[str, str]:
    """``(已有进展, 这段原文)``：已有进展按编号每条一项，还没有进展时为空串；原文按位置每轮一段。"""
    previous = "\n\n".join(f"- {entry.text}" for entry in entries)
    turns = "\n\n".join(_turn_text(row) for row in rows)
    return previous, turns


def _turn_text(row: TopicInteraction) -> str:
    interaction = row.interaction
    lines = [f"[Turn {row.position}]"]
    if interaction.outcome != "completed":
        lines.append(f"[Outcome: {interaction.outcome}] This turn did not complete normally.")
    for event in interaction.turn_events:
        text = _event_text(event)
        if text is not None:
            lines.append(text)
    return "\n".join(lines)


def _event_text(event: TurnEvent) -> str | None:
    """一个事件在材料中的文本；不进入材料的事件为 ``None``。"""
    if event.kind == "user_message":
        return f"[User]: {event.content}"
    if event.kind == "assistant_message":
        return f"[Assistant]: {event.content}"
    if event.kind == "subagent_message":
        return f"[Subagent]: {event.content}"
    if event.kind == "thought":
        thought = event.content.strip()
        return _bullet(f"THOUGHT: {thought}") if thought else None
    if event.verb is not None:
        summary = _capability_summary(event)
        return None if summary is None else _bullet(summary)
    if event.tool_name is not None:
        return _bullet(_tool_text(event, event.tool_name))
    return None


def _capability_summary(call: TurnEvent) -> str | None:
    if call.verb == "READ":
        return f"READ: {', '.join(call.targets) or '(unknown)'}"
    if call.verb == "SEARCH":
        query = call.tool_args.get("query", "") if call.tool_args is not None else ""
        return f'SEARCH: "{query}"'
    if call.verb == "RUN":
        status = call.status if call.status is not None else "no result"
        return f"RUN: {', '.join(call.targets) or '(unknown)'} ({status})"
    return None


def _tool_text(call: TurnEvent, tool_name: str) -> str:
    head = f"TOOL: {tool_name}"
    if call.tool_args:
        head = f"{head} {json.dumps(call.tool_args, ensure_ascii=False)}"
    if call.result is None:
        return head
    label = "RESULT (error)" if call.status == "error" else "RESULT"
    return f"{head}\n{label}: {_clip_middle(call.result.strip()) or '(empty)'}"


def _clip_middle(text: str) -> str:
    if len(text) <= _RESULT_MAX_CHARS:
        return text
    tail = _RESULT_MAX_CHARS // 2
    head = _RESULT_MAX_CHARS - tail
    omitted = len(text) - _RESULT_MAX_CHARS
    return f"{text[:head]} …[{omitted} chars omitted]… {text[len(text) - tail :]}"


def _bullet(text: str) -> str:
    """列表项：首行加 ``- ``，其余行缩进到条目之下。"""
    first, *rest = text.split("\n")
    return "\n".join([f"- {first}", *(f"  {line}" for line in rest)])


__all__ = ["compile_progress_material"]
