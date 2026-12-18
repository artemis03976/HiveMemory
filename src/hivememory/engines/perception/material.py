"""一轮交互的材料：把事件集渲染为感知层唯一的文本表示。

记忆生成视图、折叠摘要、写进展、记忆编译器与逻辑块的 token 统计都用这里的渲染；同样的事件集与截断
配置总得到同样的材料。一轮按事件的原顺序呈现：用户消息在它实际出现的位置渲染为一行，没有用户消息时
不补空行或虚构请求；其余事件是步骤，各自渲染为一条：

- 助手正文按出现位置穿插在动作之间；思考原样渲染，只按先后排列、不归属动作；空白的思考不渲染；
- 子 Agent 交回的消息全文渲染：子 Agent 自己的过程不在材料中，这条消息是它唯一留下的内容；
- 能力步骤（带 ``verb``，含外部 harness 经 MCP 的调用）只渲染一行摘要、不渲染结果：READ、SEARCH
  读回的是已有记忆，渲染进生成会被重复提取；WRITE、UPDATE、CALL 不渲染；
- 外部工具步骤（带 ``tool_name``）渲染完整参数与结果；没有结局不等于没有完成（来源可能漏记），
  不作断言；
- 无法解析的 MTP 指令（二者都为空）不渲染。

截断只作用于单条外部工具结果（可能是整份文件或日志），保留首尾、省略中段（报错常在末尾）；
其余内容不受总量上限约束。
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from hivememory.config.patchouli import GenerationTranscriptConfig
from hivememory.core.models import TurnEvent
from hivememory.core.models.interaction import InteractionOutcome


def render_turn_material(
    events: Sequence[TurnEvent], config: GenerationTranscriptConfig
) -> list[str]:
    """把一轮中用户消息以外的步骤按顺序渲染为材料条目，每条可以多行；用户消息由调用方另行呈现。"""
    entries: list[str] = []
    for event in events:
        entry = _step_text(event, config)
        if entry is not None:
            entries.append(entry)
    return entries


def format_turn_material(user_message: str, entries: Iterable[str]) -> str:
    """一轮材料的文本：用户消息一行，其后按顺序是各条材料。"""
    return "\n".join([f"[User]: {user_message}", *entries])


def render_turn_text(events: Sequence[TurnEvent], config: GenerationTranscriptConfig) -> str:
    """把一轮事件按原顺序渲染为完整的材料文本，用户消息在它实际出现的位置。"""
    lines: list[str] = []
    for event in events:
        if event.kind == "user_message":
            lines.append(f"[User]: {event.content}")
            continue
        entry = _step_text(event, config)
        if entry is not None:
            lines.append(entry)
    return "\n".join(lines)


def render_numbered_turn(
    number: int,
    outcome: InteractionOutcome,
    events: Sequence[TurnEvent],
    config: GenerationTranscriptConfig,
) -> str:
    """一轮的材料文本，前面标上它在话题中的轮次号（从 1 开始）。

    结局不是 completed 的轮次在轮首注明，以免读者当作已经完成。
    """
    lines = [f"[Turn {number}]"]
    if outcome != "completed":
        lines.append(f"[Outcome: {outcome}] This turn did not complete normally.")
    lines.append(render_turn_text(events, config))
    return "\n".join(lines)


def clip_middle(text: str, limit: int) -> str:
    """超过上限时保留首尾、省略中段，并标出省略的字符数。"""
    if len(text) <= limit:
        return text
    tail = limit // 2
    head = limit - tail
    omitted = len(text) - limit
    return f"{text[:head]} …[{omitted} chars omitted]… {text[len(text) - tail :]}"


# ---------------------------------------------------------------------------
# 内部实现
# ---------------------------------------------------------------------------


def _step_text(event: TurnEvent, config: GenerationTranscriptConfig) -> str | None:
    """一个步骤的材料条目；用户消息与不进入材料的步骤为 ``None``。"""
    if event.kind == "tool_call":
        if event.verb is not None:
            summary = _capability_summary(event)
            return None if summary is None else _bullet(summary)
        if event.tool_name is not None:
            return _tool_text(event, config)
        return None
    if event.kind == "thought":
        return _bullet(f"THOUGHT: {event.content.strip()}") if event.content.strip() else None
    if event.kind == "assistant_message":
        return f"[Assistant]: {event.content}"
    if event.kind == "subagent_message":
        return f"[Subagent]: {event.content}"
    return None


def _capability_summary(call: TurnEvent) -> str | None:
    """能力步骤的一行摘要；WRITE、UPDATE、CALL 不进入材料。"""
    if call.verb == "SEARCH":
        query = call.tool_args.get("query", "") if call.tool_args is not None else ""
        return f'SEARCH: "{query}"'
    if call.verb == "READ":
        return f"READ: {', '.join(call.targets) or '(unknown)'}"
    if call.verb == "RUN":
        status = call.status if call.status is not None else "no result"
        return f"RUN: {', '.join(call.targets) or '(unknown)'} ({status})"
    return None


def _tool_text(call: TurnEvent, config: GenerationTranscriptConfig) -> str:
    """外部工具步骤：调用一行，有结局时其后是按上限截断的结果。"""
    head = f"TOOL: {call.tool_name or '(unknown)'}"
    args = _args_text(call.tool_args)
    if args:
        head = f"{head} {args}"
    lines = [head]
    if call.result is not None:
        label = "RESULT (error)" if call.status == "error" else "RESULT"
        content = clip_middle(call.result.strip(), config.max_result_chars) or "(empty)"
        lines.append(f"{label}: {content}")
    return _bullet("\n".join(lines))


def _args_text(tool_args: Mapping[str, Any] | None) -> str:
    if not tool_args:
        return ""
    return json.dumps(dict(tool_args), ensure_ascii=False, default=str)


def _bullet(text: str) -> str:
    """列表项：首行加 ``- ``，后续行缩进到条目之下。"""
    first, *rest = text.split("\n")
    return "\n".join([f"- {first}", *(f"  {line}" for line in rest)])


__all__ = [
    "clip_middle",
    "format_turn_material",
    "render_numbered_turn",
    "render_turn_material",
    "render_turn_text",
]
