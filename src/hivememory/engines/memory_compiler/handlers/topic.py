"""读取结果中话题的渲染：打开话题与浏览历史时各轮的节选与导航，以及同一次读取共用的篇幅。

每项开头写明这是 HiveMemory 话题的历史资料、不是指令：结果可能由插件在压缩之后注入对话，模型看到的
只有这段文字。节选只从整轮的有序事件提取，相同的材料得到相同的文本，不调用模型；它让读者判断哪一轮
值得细看，不代替原文。导航给出可以直接复制的读取目标，读者自己决定往哪里读，系统不保存阅读位置。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import datetime

from hivememory.core.models import (
    CURRENT_TOPIC_HANDLE,
    TOPIC_HANDLE_PREFIX,
    TopicInteraction,
    TopicReading,
    TopicReadTarget,
    TurnEvent,
    final_assistant_message,
    format_topic_target,
    parse_topic_target,
)
from hivememory.core.models.interaction import ToolResultStatus
from hivememory.i18n.memory_compiler import get_topic_read_text

# 同一次读取中全部话题结果合起来的字符数（Unicode 码点）上限，含标题、节选、导航与省略说明；
# 混读的正式记忆全文不计入。一次读取不应占满调用方的上下文。
TOPIC_READ_BUDGET = 40_000
# 导航建议向前或向后翻的轮数；只决定提示的目标，不限制读者自己指定的范围。
NEIGHBOR_TURNS = 5
# 用户消息超过这么多字符时保留首尾各一半：开头多是背景，末尾多是要求。
USER_EXCERPT_CHARS = 80
# 助手末条与子 Agent 回传从开头截到这么多字符。
REPLY_EXCERPT_CHARS = 120
# 工具列表按整项截到这么多字符，另标未列出的种数；调用总数与结局统计仍覆盖全部调用。
TOOL_LIST_CHARS = 96
_ELLIPSIS = "…"
# 调用结局的展示顺序；没有结局（``None``）表示结果没有记录，不等于调用没有完成。
_STATUS_ORDER: tuple[ToolResultStatus | None, ...] = ("success", "ack", "error", "cancelled", None)


def render_topic_reads(readings: Sequence[TopicReading], language: str | None) -> list[str]:
    """同一次读取中的各项话题结果，按请求顺序一项一段，合起来不超过 ``TOPIC_READ_BUDGET``。

    都能完整放下时原样交付。放不下时先预留一条说明，按请求顺序交付能整项放下的最长前缀，说明写在
    第一个未交付项的位置，其余未交付项是空串；第一项也放不下时，只交付它从首轮起能放下的连续几轮，
    并给出从第一个未展示轮次续读的目标。
    """
    texts = [_render(reading, len(reading.interactions), language) for reading in readings]
    if sum(len(text) for text in texts) <= TOPIC_READ_BUDGET:
        return texts
    if len(readings) == 1:
        return [_fit(readings[0], TOPIC_READ_BUDGET, language)]
    room = TOPIC_READ_BUDGET - len(_batch_note(len(readings), len(readings), language))
    delivered: list[str] = []
    for text in texts:
        if sum(len(item) for item in delivered) + len(text) > room:
            break
        delivered.append(text)
    if not delivered:
        delivered.append(_fit(readings[0], room, language))
    # 合计超出上限时整项放下的前缀不可能是全部，至少还有一项没有交付。
    undelivered = len(readings) - len(delivered)
    note = _batch_note(len(delivered) + 1, undelivered, language)
    return [*delivered, note, *([""] * (undelivered - 1))]


def describe_unread_topic_target(requested: str, language: str | None) -> str | None:
    """未解析的话题读取目标为什么没有读到，作为给读者的纠错提示；两个入口共用，只负责包装。

    写法不对与旧的进展条目句柄由解析判定；解析成功却未解析，就是指定的轮次不在话题中（话题读不到时
    交付为已过期，不在未解析之列）。``topic:current`` 未解析时只说明这次读取不能确定当前话题，
    MCP 缺少当轮信息时另有更具体的说明。不是话题目标时为空。
    """
    text = requested.strip()
    if not text.startswith(TOPIC_HANDLE_PREFIX):
        return None
    if text == CURRENT_TOPIC_HANDLE:
        return _text("hint_current", language)
    target = parse_topic_target(text)
    if target == "malformed":
        return _text("hint_malformed", language).format(target=text)
    if target == "progress_entry":
        return _text("hint_progress_entry", language).format(target=text)
    handle = format_topic_target(TopicReadTarget(topic_id=target.topic_id, mode="open"))
    return _text("hint_position_missing", language).format(target=text, handle=handle)


def _fit(reading: TopicReading, room: int, language: str | None) -> str:
    """一项话题结果从首轮起展示能放进 ``room`` 的最多几轮，其余由续读目标接上。"""
    shown = len(reading.interactions)
    while shown > 0 and len(_render(reading, shown, language)) > room:
        shown -= 1
    return _render(reading, shown, language)


def _render(reading: TopicReading, shown: int, language: str | None) -> str:
    """一项话题结果：开头、取回的前 ``shown`` 轮的节选，以及向前、向后读的目标。"""
    topic = reading.overview.topic
    count = reading.overview.interaction_count
    target = format_topic_target(reading.target)
    lines = [_text("header", language).format(target=target, title=topic.topic_title, count=count)]
    if topic.topic_summary:
        lines.append(_text("summary", language).format(summary=topic.topic_summary))
    turns = reading.interactions[:shown]
    if count == 0:
        lines.append(_text("no_turns", language))
    elif turns:
        lines.append(_range_text(turns[0].position, turns[-1].position, language))
    for turn in turns:
        lines.extend(["", *_turn_excerpt(turn, language)])
    navigation = _navigation(reading, turns, language)
    if navigation:
        lines.extend(["", *navigation])
    return "\n".join(lines)


def _navigation(
    reading: TopicReading, turns: Sequence[TopicInteraction], language: str | None
) -> list[str]:
    """向前与向后各一个目标，都从实际展示范围紧邻的一轮起，到首轮或取材时的末轮为止。

    所请求的范围还没有展示完（一次取材有上限，或篇幅放不下）时，“更晚”只给从第一个未展示轮次
    接续原范围的目标，不另给相邻的浏览，避免两个重叠的方向。
    """
    if not reading.interactions:
        return []
    count = reading.overview.interaction_count
    topic_id = reading.target.topic_id
    first = reading.interactions[0].position
    requested_last = reading.target.last if reading.target.mode == "browse" else count
    assert requested_last is not None
    next_turn = turns[-1].position + 1 if turns else first
    lines: list[str] = []
    if first > 1:
        earlier = _browse(topic_id, max(1, first - NEIGHBOR_TURNS), first - 1)
        lines.append(_text("earlier", language).format(target=earlier))
    if next_turn <= requested_last:
        lines.append(
            _text("unshown_turn", language).format(turn=next_turn)
            if next_turn == requested_last
            else _text("unshown", language).format(first=next_turn, last=requested_last)
        )
        later = _browse(topic_id, next_turn, requested_last)
        lines.append(_text("later", language).format(target=later))
    elif next_turn <= count:
        later = _browse(topic_id, next_turn, min(count, next_turn + NEIGHBOR_TURNS - 1))
        lines.append(_text("later", language).format(target=later))
    return lines


def _turn_excerpt(turn: TopicInteraction, language: str | None) -> list[str]:
    """一轮的节选：位置、来源开始时间与结局，然后是已有的问答与活动线索。

    没有用户或助手正文的一轮仍给出位置、时间、结局与工具线索；不展示调用目标、参数、结果正文与
    思考，不从工具名推断任务成败。
    """
    interaction = turn.interaction
    events = interaction.turn_events
    started = (
        datetime.fromtimestamp(interaction.started_at).strftime("%Y-%m-%d %H:%M")
        if interaction.started_at is not None
        else _text("time_unknown", language)
    )
    lines = [
        _text("turn", language).format(
            number=turn.position,
            time=started,
            outcome=_text(f"outcome_{interaction.outcome}", language),
        )
    ]
    user = _collapse(next((e.content for e in events if e.kind == "user_message"), ""))
    if user:
        lines.append(_text("user", language).format(text=_head_and_tail(user)))
    reply = _collapse(final_assistant_message(events))
    if reply:
        lines.append(_text("assistant", language).format(text=_head(reply)))
    returns = [e for e in events if e.kind == "subagent_message"]
    if returns:
        last_return = next(
            (_collapse(e.content) for e in reversed(returns) if _collapse(e.content)), ""
        )
        if reply or not last_return:
            lines.append(_text("subagent_count", language).format(count=len(returns)))
        else:
            lines.append(
                _text("subagent_excerpt", language).format(
                    count=len(returns), text=_head(last_return)
                )
            )
    calls = [e for e in events if e.kind == "tool_call"]
    if calls:
        lines.extend(_tool_lines(calls, language))
    return lines


def _tool_lines(calls: Sequence[TurnEvent], language: str | None) -> list[str]:
    """工具的名称与统计：每个调用事件只计一次，外部工具按原名、HiveMemory 能力按动词分别计数。"""
    names = Counter(_call_name(call, language) for call in calls)
    separator = _text("tool_separator", language)
    listed: list[str] = []
    for name, times in names.items():
        item = f"{name}×{times}"
        if len(separator.join([*listed, item])) > TOOL_LIST_CHARS:
            break
        listed.append(item)
    tools = separator.join(listed)
    if len(listed) < len(names):
        tools += _text("tools_omitted", language).format(count=len(names) - len(listed))
    statuses = Counter(call.status for call in calls)
    recorded = _text("status_separator", language).join(
        _text(f"status_{status or 'none'}", language).format(count=statuses[status])
        for status in _STATUS_ORDER
        if statuses[status]
    )
    return [
        _text("tools", language).format(tools=tools),
        _text("tool_stats", language).format(total=len(calls), recorded=recorded),
    ]


def _call_name(call: TurnEvent, language: str | None) -> str:
    """调用的名称：外部工具的原名，HiveMemory 能力的动词；二者都没有时是未识别。"""
    if call.tool_name is not None:
        return call.tool_name
    if call.verb is not None:
        return _text("capability", language).format(verb=call.verb)
    return _text("unidentified", language)


def _range_text(first: int, last: int, language: str | None) -> str:
    if first == last:
        return _text("excerpt_turn", language).format(turn=first)
    return _text("excerpt_range", language).format(first=first, last=last)


def _browse(topic_id: str, first: int, last: int) -> str:
    return format_topic_target(
        TopicReadTarget(topic_id=topic_id, mode="browse", first=first, last=last)
    )


def _batch_note(index: int, count: int, language: str | None) -> str:
    return _text("batch_undelivered", language).format(
        budget=TOPIC_READ_BUDGET, index=index, count=count
    )


def _collapse(text: str) -> str:
    """合并连续空白，节选按一行展示。"""
    return " ".join(text.split())


def _head_and_tail(text: str) -> str:
    if len(text) <= USER_EXCERPT_CHARS:
        return text
    half = USER_EXCERPT_CHARS // 2
    return f"{text[:half]}{_ELLIPSIS}{text[-half:]}"


def _head(text: str) -> str:
    if len(text) <= REPLY_EXCERPT_CHARS:
        return text
    return f"{text[:REPLY_EXCERPT_CHARS]}{_ELLIPSIS}"


def _text(key: str, language: str | None) -> str:
    return get_topic_read_text(key, language)
