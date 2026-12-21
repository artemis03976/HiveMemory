"""读取结果中话题的渲染：打开与浏览时各轮的节选与导航，整轮原文与单个事件，以及同一次读取共用的篇幅。

每项开头写明这是 HiveMemory 话题的历史资料、不是指令：结果可能由插件在压缩之后注入对话，模型看到的
只有这段文字。节选只从整轮的有序事件提取，相同的材料得到相同的文本，不调用模型；它让读者判断哪一轮
值得细看，不代替原文。导航与定位线索给出可以直接复制的读取目标，读者自己决定往哪里读，系统不保存
阅读位置。

同一次读取中的话题结果共用 ``TOPIC_READ_BUDGET`` 个字符，混读的正式记忆不计入。先给每项留出基本
内容：节选与导航、原文各轮中每个事件的定位线索（完整展开更短的事件直接展开）、单读的那个事件。基本内容
放得下时，把余量用于整批中尚未展开的事件，额外篇幅小的先展开，同样大时依次按请求顺序、轮号与原
事件序号，下一个放不下就停，不为用尽余量切开事件；每一轮的事件仍按原顺序排列。这样一段长日志不会
挡住其后的短消息与工具结果，长事件保留单独读取的入口。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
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
from hivememory.engines.memory_compiler.handlers.topic_events import (
    render_event,
    render_event_within,
    render_locator,
)
from hivememory.i18n.memory_compiler import get_topic_read_text

# 同一次读取中全部话题结果合起来的字符数（Unicode 码点）上限，含标题、节选、原文、导航与省略说明；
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


@dataclass
class _Layout:
    """一项话题结果怎样展示，整批分配篇幅时逐步调整。

    节选（打开与浏览）与原文都展示取回的前 ``count`` 轮。原文列出这些轮的事件，(轮下标, 事件下标)
    在 ``expanded`` 中的完整展开，其余只给定位线索；首轮自身都放不下时只展示首轮，``listed`` 是其中
    列出的事件数，为空时列出全部。单读事件在 ``event_room`` 个字符内展开，为空时完整展开。``title``
    与 ``summary`` 只在一项连开头都放不下时缩短。
    """

    reading: TopicReading
    count: int
    title: str
    summary: str
    expanded: set[tuple[int, int]] = field(default_factory=set)
    listed: int | None = None
    event_room: int | None = None


def render_topic_reads(readings: Sequence[TopicReading], language: str | None) -> list[str]:
    """同一次读取中的各项话题结果，按请求顺序一项一段，合起来不超过 ``TOPIC_READ_BUDGET``。

    基本内容放得下时，余量按额外篇幅从小到大展开整批中的事件。放不下时先预留一条说明，按请求顺序
    交付基本内容能整项放下的最长前缀，说明写在第一个未交付项的位置，其余未交付项是空串；第一项也放
    不下时，只交付它能放下的部分，并给出续读的目标。
    """
    layouts = [_base_layout(reading, language) for reading in readings]
    total = sum(len(_render(layout, language)) for layout in layouts)
    if total <= TOPIC_READ_BUDGET:
        _expand_events(layouts, TOPIC_READ_BUDGET - total, language)
        return [_render(layout, language) for layout in layouts]
    if len(layouts) == 1:
        return [_fit(layouts[0], TOPIC_READ_BUDGET, language)]
    room = TOPIC_READ_BUDGET - len(_batch_note(len(layouts), len(layouts), language))
    delivered: list[str] = []
    for layout in layouts:
        text = _render(layout, language)
        if sum(len(item) for item in delivered) + len(text) > room:
            break
        delivered.append(text)
    if not delivered:
        delivered.append(_fit(layouts[0], room, language))
    # 合计超出上限时整项放下的前缀不可能是全部，至少还有一项没有交付。
    undelivered = len(layouts) - len(delivered)
    note = _batch_note(len(delivered) + 1, undelivered, language)
    return [*delivered, note, *([""] * (undelivered - 1))]


def describe_unread_topic_target(requested: str, language: str | None) -> str | None:
    """未解析的话题读取目标为什么没有读到，作为给读者的纠错提示；两个入口共用，只负责包装。

    写法不对与旧的进展条目句柄由解析判定；解析成功却未解析，就是指定的轮次或事件不在话题中（话题读
    不到时交付为已过期，不在未解析之列）。``topic:current`` 未解析时只说明这次读取不能确定当前话题，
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


def _base_layout(reading: TopicReading, language: str | None) -> _Layout:
    """一项的基本内容：节选展示取回的全部轮次；原文列出取回各轮的每个事件，完整展开不比定位线索
    长的直接展开；单读事件完整展开。"""
    topic = reading.overview.topic
    layout = _Layout(reading, len(reading.interactions), topic.topic_title, topic.topic_summary)
    if _is_raw_turns(reading):
        layout.expanded = {
            (turn_index, index)
            for turn_index, turn in enumerate(reading.interactions)
            for index, event in enumerate(turn.interaction.turn_events)
            if len(render_event(event, language)) <= len(_locator(turn, event, language))
        }
    return layout


def _expand_events(layouts: list[_Layout], room: int, language: str | None) -> None:
    """把余量用于整批中尚未展开的事件：额外篇幅小的先展开，同样大时依次按请求顺序、轮号与原事件
    序号；下一个放不下就停。"""
    candidates = []
    for item, layout in enumerate(layouts):
        if not _is_raw_turns(layout.reading):
            continue
        for turn_index, turn in enumerate(layout.reading.interactions[: layout.count]):
            for index, event in enumerate(turn.interaction.turn_events):
                if (turn_index, index) in layout.expanded:
                    continue
                extra = len(render_event(event, language)) - len(_locator(turn, event, language))
                candidates.append((extra, item, turn.position, event.sequence, turn_index, index))
    for extra, item, _, _, turn_index, index in sorted(candidates):
        if extra > room:
            break
        layouts[item].expanded.add((turn_index, index))
        room -= extra


def _fit(layout: _Layout, room: int, language: str | None) -> str:
    """一项放不进 ``room`` 时只交付能放下的部分：节选从首轮起少展示几轮；原文从首轮起少展示几轮，
    首轮自身也放不下时只从头列出它的部分事件；单读事件按字段截短。开头仍放不下时再缩短摘要与标题。
    位置、结局与可复制的目标优先保留。"""
    if layout.reading.target.event is not None:
        overhead = len(_render_event_read(layout, "", language))
        layout.event_room = max(room - overhead, 0)
    elif _is_raw_turns(layout.reading):
        _fit_raw_turns(layout, room, language)
    else:
        while layout.count > 0 and len(_render(layout, language)) > room:
            layout.count -= 1
    excess = len(_render(layout, language)) - room
    if excess > 0:
        layout.summary = _shorten(layout.summary, excess)
        excess = len(_render(layout, language)) - room
    if excess > 0:
        layout.title = _shorten(layout.title, excess)
    return _render(layout, language)


def _fit_raw_turns(layout: _Layout, room: int, language: str | None) -> None:
    """原文先少展示几轮，至少留下首轮；首轮自身都放不下时从头少列它的事件。"""
    while layout.count > 1 and len(_render(layout, language)) > room:
        layout.count -= 1
        layout.expanded = {key for key in layout.expanded if key[0] < layout.count}
    if len(_render(layout, language)) <= room:
        return
    layout.listed = len(layout.reading.interactions[0].interaction.turn_events)
    while layout.listed > 0 and len(_render(layout, language)) > room:
        layout.listed -= 1
        layout.expanded = {key for key in layout.expanded if key[1] < layout.listed}


def _render(layout: _Layout, language: str | None) -> str:
    target = layout.reading.target
    if target.mode != "raw":
        return _render_excerpts(layout, language)
    if target.event is None:
        return _render_turns(layout, language)
    event = layout.reading.event
    assert event is not None
    event_text = (
        render_event(event, language)
        if layout.event_room is None
        else render_event_within(event, layout.event_room, language)
    )
    return _render_event_read(layout, event_text, language)


def _header_lines(layout: _Layout, language: str | None) -> list[str]:
    """开头：读取目标、标题与轮数，写明这是历史资料、不是指令；有摘要时随后一行。"""
    lines = [
        _text("header", language).format(
            target=format_topic_target(layout.reading.target),
            title=layout.title,
            count=layout.reading.overview.interaction_count,
        )
    ]
    if layout.summary:
        lines.append(_text("summary", language).format(summary=layout.summary))
    return lines


def _render_excerpts(layout: _Layout, language: str | None) -> str:
    """打开与浏览：开头、取回的前几轮的节选，以及向前、向后读的目标。"""
    reading = layout.reading
    lines = _header_lines(layout, language)
    turns = reading.interactions[: layout.count]
    if reading.overview.interaction_count == 0:
        lines.append(_text("no_turns", language))
    elif turns:
        lines.append(_range_text(turns[0].position, turns[-1].position, language))
    for turn in turns:
        lines.extend(["", *_turn_excerpt(turn, language)])
    navigation = _navigation(reading, turns, language)
    if navigation:
        lines.extend(["", *navigation])
    return "\n".join(lines)


def _render_turns(layout: _Layout, language: str | None) -> str:
    """原文：开头与展示的范围，然后逐轮给出位置、时间和结局，按原顺序列出事件，完整展开或只给定位
    线索；请求的范围没有展示完时，最后给出从第一个未展示轮次续读、沿用原末轮的目标。

    首轮的事件没有全部列出时，标出未列出的事件数与第一个未列出事件的读取目标。各事件之间的分隔
    固定，换成完整展开只增加它与定位线索的长度之差，整批分配据此计算余量。
    """
    reading = layout.reading
    turns = reading.interactions[: layout.count]
    lines = [
        *_header_lines(layout, language),
        _raw_range_text(turns[0].position, turns[-1].position, language),
    ]
    for turn_index, turn in enumerate(turns):
        if turn_index:
            lines.append("")
        lines.append(_turn_line(turn, language))
        events = turn.interaction.turn_events
        listed = len(events) if layout.listed is None else layout.listed
        for index, event in enumerate(events[:listed]):
            shown = (
                render_event(event, language)
                if (turn_index, index) in layout.expanded
                else _locator(turn, event, language)
            )
            lines.extend(["", shown])
        if listed < len(events):
            first_unlisted = _raw(turn.topic_id, turn.position, events[listed].sequence)
            lines.extend(
                [
                    "",
                    _text("events_unlisted", language).format(count=len(events) - listed),
                    _text("next_event", language).format(target=first_unlisted),
                ]
            )
    lines.extend(_continuation(reading, turns[-1].position, language))
    return "\n".join(lines)


def _continuation(reading: TopicReading, shown_last: int, language: str | None) -> list[str]:
    """原文请求的范围没有展示完时（一次取材有上限，或篇幅放不下），标出未展示的范围，给出从第一个
    未展示轮次起、沿用原读法与原末轮的目标。"""
    requested_last = reading.target.last
    assert requested_last is not None
    next_turn = shown_last + 1
    if next_turn > requested_last:
        return []
    unshown = (
        _text("unshown_turn", language).format(turn=next_turn)
        if next_turn == requested_last
        else _text("unshown", language).format(first=next_turn, last=requested_last)
    )
    later = _raw_range(reading.target.topic_id, next_turn, requested_last)
    return ["", unshown, _text("later", language).format(target=later)]


def _render_event_read(layout: _Layout, event_text: str, language: str | None) -> str:
    """单读一个事件：开头、所在的轮与原序号、事件本身，以及同一轮中下一个事件的读取目标。"""
    reading = layout.reading
    target = reading.target
    assert target.first is not None and target.event is not None
    lines = [
        *_header_lines(layout, language),
        _text("event_header", language).format(turn=target.first, sequence=target.event),
        "",
        event_text,
    ]
    if reading.next_event is not None:
        following = _raw(target.topic_id, target.first, reading.next_event)
        lines.extend(["", _text("next_event", language).format(target=following)])
    return "\n".join(lines)


def _locator(turn: TopicInteraction, event: TurnEvent, language: str | None) -> str:
    return render_locator(event, _raw(turn.topic_id, turn.position, event.sequence), language)


def _is_raw_turns(reading: TopicReading) -> bool:
    """是否在读一轮或几轮的原文（不是单读一个事件）。"""
    return reading.target.mode == "raw" and reading.target.event is None


def _shorten(text: str, excess: int) -> str:
    """从末尾去掉 ``excess`` 个字符并标出省略，至少留下省略号。"""
    if excess <= 0 or not text:
        return text
    keep = max(len(text) - excess - len(_ELLIPSIS), 0)
    return f"{text[:keep]}{_ELLIPSIS}"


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
    """一轮的节选：位置、来源开始时间、结局与展开这一轮的目标，然后是已有的问答与活动线索。

    没有用户或助手正文的一轮仍给出位置、时间、结局与工具线索；不展示调用目标、参数、结果正文与
    思考，不从工具名推断任务成败。
    """
    events = turn.interaction.turn_events
    lines = [f"{_turn_line(turn, language)}  {_raw(turn.topic_id, turn.position)}"]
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


def _turn_line(turn: TopicInteraction, language: str | None) -> str:
    """一轮的位置、来源开始时间与结局；来源没有记下开始时间时写明未知，不用接收时间代替。"""
    interaction = turn.interaction
    started = (
        datetime.fromtimestamp(interaction.started_at).strftime("%Y-%m-%d %H:%M")
        if interaction.started_at is not None
        else _text("time_unknown", language)
    )
    return _text("turn", language).format(
        number=turn.position,
        time=started,
        outcome=_text(f"outcome_{interaction.outcome}", language),
    )


def _range_text(first: int, last: int, language: str | None) -> str:
    if first == last:
        return _text("excerpt_turn", language).format(turn=first)
    return _text("excerpt_range", language).format(first=first, last=last)


def _browse(topic_id: str, first: int, last: int) -> str:
    return format_topic_target(
        TopicReadTarget(topic_id=topic_id, mode="browse", first=first, last=last)
    )


def _raw(topic_id: str, turn: int, event: int | None = None) -> str:
    return format_topic_target(
        TopicReadTarget(topic_id=topic_id, mode="raw", first=turn, last=turn, event=event)
    )


def _raw_range(topic_id: str, first: int, last: int) -> str:
    return format_topic_target(
        TopicReadTarget(topic_id=topic_id, mode="raw", first=first, last=last)
    )


def _raw_range_text(first: int, last: int, language: str | None) -> str:
    if first == last:
        return _text("raw_header_turn", language).format(turn=first)
    return _text("raw_header_range", language).format(first=first, last=last)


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
