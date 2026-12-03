"""一轮交互的材料：把事件集渲染为感知层唯一的文本表示。

记忆生成视图、折叠摘要、写进展记录与逻辑块的 token 统计都用这里的渲染；同样的事件集与截断配置
总得到同样的材料。用户消息之后的事件按序号就是步骤，各自渲染为一条：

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
from hivememory.core.models import LogicalBlock, TurnEvent, turn_user_message


def render_turn_material(
    events: Sequence[TurnEvent], config: GenerationTranscriptConfig
) -> list[str]:
    """把一轮用户消息之后的步骤按顺序渲染为材料条目，每条可以多行。"""
    entries: list[str] = []
    for event in events:
        if event.kind == "tool_call":
            if event.verb is not None:
                summary = _capability_summary(event)
                if summary is not None:
                    entries.append(_bullet(summary))
            elif event.tool_name is not None:
                entries.append(_tool_text(event, config))
        elif event.kind == "thought":
            if event.content.strip():
                entries.append(_bullet(f"THOUGHT: {event.content.strip()}"))
        elif event.kind == "assistant_message":
            entries.append(f"[Assistant]: {event.content}")
        elif event.kind == "subagent_message":
            entries.append(f"[Subagent]: {event.content}")
    return entries


def format_turn_material(user_message: str, entries: Iterable[str]) -> str:
    """一轮材料的文本：用户消息一行，其后按顺序是各条材料。"""
    return "\n".join([f"[User]: {user_message}", *entries])


def render_turn_text(events: Sequence[TurnEvent], config: GenerationTranscriptConfig) -> str:
    """把一轮事件渲染为完整的材料文本。"""
    return format_turn_material(turn_user_message(events), render_turn_material(events, config))


def render_numbered_turn(
    number: int, block: LogicalBlock, config: GenerationTranscriptConfig
) -> str:
    """一轮的材料文本，前面标上它在话题中的轮次号（从 1 开始）。

    结局不是 completed 的轮次在轮首注明，以免读者当作已经完成。
    """
    lines = [f"[Turn {number}]"]
    if block.turn.outcome != "completed":
        lines.append(f"[Outcome: {block.turn.outcome}] This turn did not complete normally.")
    lines.append(render_turn_text(block.turn_events, config))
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
