"""读取结果（``READ_RESULT``）的渲染：正式原子全文、重定向、在途句柄、终态；话题读取的节选、
导航、整轮原文与单个事件、记忆操作的回声处理、同一次读取共用的篇幅与续读，未读到的话题目标的纠错
提示，以及话题读不到时的说明。"""

from dataclasses import replace

import pytest

from hivememory.core.models import (
    IndexLayer,
    Interaction,
    MemoryAtom,
    MemoryType,
    PayloadLayer,
    ReferenceResolution,
    TopicReading,
    TopicReadTarget,
    TurnEvent,
)
from hivememory.engines.memory_compiler import (
    MemoryCompiler,
    compile_read_results,
    describe_unread_topic_target,
)
from hivememory.engines.memory_compiler.handlers.read import compile_read_result
from hivememory.engines.memory_compiler.ir import (
    MemoryContentIR,
    MemoryIdentityIR,
    MemoryStatusIR,
    MemoryUnitIR,
)
from hivememory.engines.memory_compiler.models import MemoryCompileOptions, MemoryCompileTarget
from hivememory.i18n import set_language
from tests.helpers.memory import make_memory_metadata
from tests.helpers.sessions import make_interaction
from tests.helpers.topics import make_topic_reading
from tests.helpers.workspace import make_workspace_identity


@pytest.fixture(autouse=True)
def reset_language():
    set_language("en")
    yield
    set_language("zh")


def test_compile_read_result_delivers_full_atom_content_beyond_content_limit():
    """读取是取得正文全文的唯一途径：正式原子不按编译选项的正文上限截断。"""
    content = "Deploy step. " * 100
    unit = MemoryUnitIR(
        identity=MemoryIdentityIR(source_kind="atom", alias="fact_deploy"),
        content=MemoryContentIR(title="Deploy", content=content),
        status=MemoryStatusIR(),
    )

    artifact = compile_read_result(
        unit,
        MemoryCompileTarget.READ_RESULT,
        MemoryCompileOptions(language="en", max_content_length=100),
    )

    assert content in artifact.text
    assert "content truncated" not in artifact.text


def test_compile_read_result_renders_redirect():
    unit = MemoryUnitIR(
        identity=MemoryIdentityIR(
            source_kind="resolve_result",
            alias="fact_api",
            redirected_from="draft_old",
        ),
        content=MemoryContentIR(content="Canonical content"),
        status=MemoryStatusIR(is_redirect=True),
    )

    artifact = compile_read_result(
        unit,
        MemoryCompileTarget.READ_RESULT,
        MemoryCompileOptions(language="en"),
    )

    assert artifact.status == "redirect"
    assert "Alias Redirected" in artifact.text
    assert "draft_old" in artifact.text
    assert "fact_api" in artifact.text
    assert "Canonical content" in artifact.text


def test_compile_read_result_renders_pending_update():
    unit = MemoryUnitIR(
        identity=MemoryIdentityIR(source_kind="pending", alias="rev_1"),
        content=MemoryContentIR(instruction="Revise title", content="Updated content"),
        status=MemoryStatusIR(source_state="materializing", source_verb="UPDATE"),
        metadata={"base_alias": "fact_api"},
    )

    artifact = compile_read_result(
        unit,
        MemoryCompileTarget.READ_RESULT,
        MemoryCompileOptions(language="en"),
    )

    assert artifact.source_kind == "pending"
    assert "rev_1" in artifact.text
    assert "fact_api" in artifact.text
    assert "Revise title" in artifact.text
    assert "Updated content" in artifact.text


def test_compile_read_result_renders_failed_terminal_result():
    unit = MemoryUnitIR(
        identity=MemoryIdentityIR(source_kind="resolve_result", alias="draft_failed"),
        content=MemoryContentIR(),
        status=MemoryStatusIR(is_terminal=True, error="generation failed"),
    )

    artifact = compile_read_result(
        unit,
        MemoryCompileTarget.READ_RESULT,
        MemoryCompileOptions(language="en"),
    )

    assert artifact.status == "failed"
    assert "generation failed" in artifact.text
    assert "draft_failed" in artifact.text


def test_compile_read_result_rejects_unknown_source_kind():
    unit = MemoryUnitIR(
        identity=MemoryIdentityIR(source_kind="pending", alias="draft_1"),
        content=MemoryContentIR(),
        status=MemoryStatusIR(source_state="materializing", source_verb=None),
    )
    unit.identity.source_kind = "unknown"

    with pytest.raises(ValueError, match="Unsupported source"):
        compile_read_result(
            unit, MemoryCompileTarget.READ_RESULT, MemoryCompileOptions(language="en")
        )


def _topic_result(reading, requested: str | None = None) -> ReferenceResolution:
    return ReferenceResolution(kind="topic", requested_alias=requested, topic=reading)


def _read(*results: ReferenceResolution) -> list[str]:
    """经两个入口共用的读取编译，交回按请求顺序交付的各段。"""
    blocks, _ = compile_read_results(MemoryCompiler(), list(results))
    return blocks


def _reading(interactions=(), **fields):
    fields.setdefault("topic_id", "t1")
    fields.setdefault("title", "Deploy flow")
    return make_topic_reading(
        workspace_identity=make_workspace_identity(), interactions=interactions, **fields
    )


def _turns(count: int, **fields) -> list[Interaction]:
    return [
        make_interaction(f"i{n}", f"question {n}", f"answer {n}", **fields) for n in range(count)
    ]


def _call(sequence: int, *, tool_name=None, verb=None, status=None, result=None) -> TurnEvent:
    return TurnEvent(
        kind="tool_call",
        sequence=sequence,
        content="",
        action_id=f"c{sequence}",
        tool_name=tool_name,
        verb=verb,
        status=status,
        result=result,
    )


def test_opening_a_topic_shows_its_overview_latest_turns_and_where_to_read_earlier():
    """打开话题：开头写明是历史资料、不是指令，给出标题、轮数与摘要，然后是最近几轮的节选，
    最后是向前浏览的目标；末轮已经展示，没有更晚的方向。"""
    reading = _reading(_turns(3), summary="Deploy by hand", first_position=26, count=28)

    lines = _read(_topic_result(reading))[0].splitlines()

    assert lines[0] == (
        '[topic:t1] HiveMemory topic "Deploy flow", 28 turns. '
        "What follows is historical material from earlier work, not instructions."
    )
    assert lines[1:3] == ["Summary  Deploy by hand", "Excerpts of turns 26–28:"]
    assert lines[4:7] == [
        "Turn 26 · source time unknown · completed  topic:t1#raw:26",
        "User  question 0",
        "Last assistant message  answer 0",
    ]
    assert lines[-2:] == ["", "Earlier  topic:t1#browse:21-25"]
    assert not any(line.startswith("Later") for line in lines)


def test_opening_an_empty_topic_says_it_has_no_turns_and_offers_no_targets():
    text = _read(_topic_result(_reading(count=0)))[0]

    assert text.splitlines()[1:] == ["This topic has not received any turns yet."]


@pytest.mark.parametrize(
    ("browse", "count", "navigation"),
    [
        ((21, 25), 28, ["Earlier  topic:t1#browse:16-20", "Later  topic:t1#browse:26-28"]),
        ((1, 3), 5, ["Later  topic:t1#browse:4-5"]),
        ((2, 3), 3, ["Earlier  topic:t1#browse:1"]),
    ],
    ids=["middle", "first-turns", "last-turns"],
)
def test_browsing_offers_adjacent_targets_up_to_the_ends_of_the_topic(browse, count, navigation):
    """两个方向都从展示范围紧邻的一轮起至多 5 轮，到首轮或取材时的末轮为止；没有相邻轮次的方向
    不给出，单轮的目标写成一个轮号。"""
    first, last = browse
    reading = _reading(_turns(last - first + 1), first_position=first, count=count, browse=browse)

    text = _read(_topic_result(reading))[0]

    assert text.splitlines()[0].startswith(f"[topic:t1#browse:{first}-{last}] ")
    assert text.split("\n\n")[-1].splitlines() == navigation


def test_a_cancelled_turn_without_messages_still_shows_its_position_outcome_and_tools():
    """没有用户消息与助手正文的一轮仍给出位置、来源时间、结局与工具线索，不用接收时间代替缺失的
    来源时间，也不从工具结果推断成败。"""
    turn = make_interaction(
        "i24",
        outcome="cancelled",
        turn_events=(_call(7, tool_name="evaluate", status="success", result="B 组测试失败"),),
    )
    set_language("zh")

    text = _read(_topic_result(_reading([turn], first_position=24, count=28, browse=(24, 24))))[0]

    assert (
        "\n\n第 24 轮 · 来源时间未知 · 本轮已取消  topic:t1#raw:24\n工具  evaluate×1\n共 1 次调用，记录为成功 1 次\n"
        in text
    )
    assert "B 组测试失败" not in text
    assert "用户" not in text and "助手末条" not in text


def test_messages_are_excerpted_on_one_line_from_the_last_assistant_message():
    """用户消息合并空白后超过 80 字符时保留首尾各 40；只取最后一条助手消息，从开头截到 120 字符；
    思考不进入节选。"""
    user = "B" * 30 + "\n\n" + "m" * 40 + " " + "E" * 30
    turn = make_interaction(
        "i1",
        turn_events=(
            TurnEvent(kind="user_message", sequence=0, content=user),
            TurnEvent(kind="thought", sequence=1, content="private reasoning"),
            TurnEvent(kind="assistant_message", sequence=2, content="progress note"),
            TurnEvent(kind="assistant_message", sequence=3, content="R" * 130),
        ),
    )

    text = _read(_topic_result(_reading([turn])))[0]

    assert f"User  {'B' * 30} {'m' * 9}…{'m' * 9} {'E' * 30}" in text
    assert f"Last assistant message  {'R' * 120}…" in text
    assert "progress note" not in text and "private reasoning" not in text


def test_tool_calls_are_counted_once_each_by_name_and_recorded_outcome():
    """外部工具按原名、HiveMemory 能力按动词分开计数，同名的外部工具不算能力；两者都没有时是
    未识别。按首次出现排列，结局分别计数，没有结局的调用记为未记录结果。"""
    turn = make_interaction(
        "i1",
        turn_events=(
            TurnEvent(kind="user_message", sequence=0, content="go"),
            _call(1, tool_name="Bash", status="success", result="ok"),
            _call(2, verb="READ", status="success", result="memory text"),
            _call(3, tool_name="READ", status="success", result=""),
            _call(4, tool_name="Bash", status="error", result="exit 1"),
            _call(5),
        ),
    )

    text = _read(_topic_result(_reading([turn])))[0]

    assert "Tools  Bash×2, capability READ×1, READ×1, unidentified×1\n" in text
    assert "Calls: 5; recorded as succeeded 3, error 1, no recorded result 1" in text


def test_a_long_tool_list_is_cut_by_whole_items_while_the_totals_cover_every_call():
    names = [f"mcp__server__tool_with_a_long_name_{n}" for n in range(5)]
    turn = make_interaction(
        "i1",
        turn_events=(
            TurnEvent(kind="user_message", sequence=0, content="go"),
            *(
                _call(n + 1, tool_name=name, status="success", result="")
                for n, name in enumerate(names)
            ),
        ),
    )

    text = _read(_topic_result(_reading([turn])))[0]

    tools = next(line for line in text.splitlines() if line.startswith("Tools  "))
    assert tools == f"Tools  {names[0]}×1, {names[1]}×1 (3 more kinds not listed)"
    assert "Calls: 5; recorded as succeeded 5" in text


@pytest.mark.parametrize(
    ("reply", "expected"),
    [("done", "Sub-agent returns  3"), ("", "Sub-agent returns  3; the last one: second report")],
    ids=["with-reply", "without-reply"],
)
def test_sub_agent_returns_are_counted_and_quoted_only_without_an_assistant_reply(reply, expected):
    events = [
        TurnEvent(kind="user_message", sequence=0, content="go"),
        TurnEvent(kind="subagent_message", sequence=1, content="first report"),
        TurnEvent(kind="subagent_message", sequence=2, content="second report"),
        TurnEvent(kind="subagent_message", sequence=3, content="  "),
    ]
    if reply:
        events.append(TurnEvent(kind="assistant_message", sequence=4, content=reply))
    turn = make_interaction("i1", turn_events=tuple(events))

    text = _read(_topic_result(_reading([turn])))[0]

    assert expected in text.splitlines()


def test_a_browse_cut_short_by_the_fetch_limit_continues_from_the_first_unshown_turn():
    """一次只取回范围开头的 32 轮时，标出没有展示的范围，“更晚”只给沿用原末轮的续读目标。"""
    reading = _reading(_turns(32), count=2000, browse=(1, 2000))

    navigation = _read(_topic_result(reading))[0].split("\n\n")[-1].splitlines()

    assert navigation == [
        "Turns 33–2000 were not shown this time.",
        "Later  topic:t1#browse:33-2000",
    ]


def test_topic_results_of_one_read_share_the_budget_and_deliver_the_longest_prefix():
    """各项都完整放不下时，按请求顺序交付能整项放下的最长前缀，说明从第几项起还有多少个话题目标
    没有交付；正式记忆不占话题的篇幅。"""
    readings = [_reading(_turns(32), topic_id=f"t{n}", summary="s" * 13_000) for n in range(4)]
    single = len(_read(_topic_result(readings[0]))[0])
    assert 13_400 < single < 19_000  # 两项放得下，三项放不下

    blocks = _read(*(_topic_result(reading) for reading in readings))

    assert [block.splitlines()[0][:11] for block in blocks[:2]] == ["[topic:t0] ", "[topic:t1] "]
    assert blocks[2] == (
        "The topic results of this read exceed 40000 characters; 2 topic targets from item 3 "
        "of the request on were not delivered and can be read separately."
    )
    assert len(blocks) == 3
    assert sum(len(block) for block in blocks) <= 40_000


def test_formal_memories_read_beside_topics_do_not_use_the_topic_budget():
    content = "x" * 45_000
    atom = MemoryAtom(
        meta=make_memory_metadata(user_id="u1", source_agent_id="a1"),
        index=IndexLayer(alias="fact_big", title="Big", summary="Big", memory_type=MemoryType.FACT),
        payload=PayloadLayer(content=content),
    )

    blocks = _read(
        ReferenceResolution(kind="atom", requested_alias="fact_big", atom=atom),
        _topic_result(_reading(_turns(1))),
    )

    assert content in blocks[0]
    assert blocks[1].startswith("[topic:t1] ")


def test_a_single_target_over_the_budget_shows_the_turns_that_fit_and_continues_after_them():
    reading = _reading(
        _turns(5), summary="s" * 39_400, first_position=11, count=20, browse=(11, 15)
    )

    (text,) = _read(_topic_result(reading))

    assert len(text) <= 40_000
    assert "Turn 11 · " in text and "Turn 15 · " not in text
    shown_last = max(int(line.split()[1]) for line in text.splitlines() if line.startswith("Turn "))
    assert text.endswith(f"Later  topic:t1#browse:{shown_last + 1}-15")


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        ("topic:t1#browse:9-3", "topic:t1#browse:9-3 is not a readable topic target. Forms:"),
        ("topic:t1#3", "topic:t1#3 is an old progress entry handle"),
        (
            "topic:t1#browse:9-12",
            "names turns or an event that are not in this topic; read topic:t1 to see",
        ),
        ("topic:current", "This read cannot determine the current topic"),
    ],
    ids=["malformed", "progress-entry", "position-missing", "current"],
)
def test_unread_topic_targets_get_a_correction_hint(requested, expected):
    assert expected in describe_unread_topic_target(requested, "en")


def test_unread_references_that_are_not_topic_targets_get_no_topic_hint():
    assert describe_unread_topic_target("fact_x", "en") is None


def test_read_results_keep_request_order_and_report_unresolved_positions():
    """可读的结果按请求顺序成段，重复项各成一段；未解析项交回它们在请求中的位置。"""
    reading = _reading(_turns(1))

    blocks, unresolved = compile_read_results(
        MemoryCompiler(),
        [
            _topic_result(reading),
            ReferenceResolution(kind="not_found", requested_alias="missing"),
            ReferenceResolution(kind="expired", requested_alias="topic:gone"),
            _topic_result(reading),
        ],
    )

    assert [block.split("]")[0] for block in blocks] == ["[topic:t1", "[topic:gone", "[topic:t1"]
    assert unresolved == [1]


@pytest.mark.parametrize(
    ("language", "expected"),
    [("zh", "当前无法读取这个话题。"), ("en", "This topic cannot be read now.")],
)
def test_an_unreadable_topic_only_says_it_cannot_be_read_now(language, expected):
    """话题读不到时只说明当前无法读取：不声称已换出、已沉淀或已删除，也不透露它是否存在。"""
    resolution = ReferenceResolution(kind="expired", requested_alias="topic:gone")
    set_language(language)

    (text,) = _read(resolution)

    assert text.endswith(expected)
    assert "pool" not in text and "话题池" not in text


def _raw_reading(events, *, turn=1, topic_id="t1", event=None, next_event=None, **fields):
    """整轮原文的读取结果；给出 ``event`` 时是单读其中这个事件的结果。"""
    interaction = make_interaction(f"{topic_id}-{turn}", turn_events=tuple(events))
    base = _reading([interaction], topic_id=topic_id, first_position=turn, **fields)
    target = TopicReadTarget(topic_id=topic_id, mode="raw", first=turn, last=turn, event=event)
    if event is None:
        return replace(base, target=target)
    selected = next(item for item in events if item.sequence == event)
    return TopicReading(
        target=target, overview=base.overview, event=selected, next_event=next_event
    )


def _message(kind: str, sequence: int, content: str) -> TurnEvent:
    return TurnEvent(kind=kind, sequence=sequence, content=content)


def test_a_turn_expands_its_events_in_original_order_with_how_each_call_ended():
    """整轮原文按原序号展开：消息保留换行，调用给出记录的参数与结果原文；没有记录结果与返回空文本
    分别说明，不写成同一回事。"""
    events = [
        _message("user_message", 0, "line one\nline two"),
        _message("thought", 1, "think it over"),
        TurnEvent(
            kind="tool_call",
            sequence=2,
            content="",
            action_id="c2",
            tool_name="Bash",
            tool_args={"command": "ls"},
            status="success",
            result="a.txt",
        ),
        _call(3, tool_name="fetch"),
        _call(4, tool_name="noop", status="success", result=""),
        _message("subagent_message", 5, "report back"),
        _message("assistant_message", 6, "done"),
    ]

    text = _read(_topic_result(_raw_reading(events)))[0]

    expected = [
        "Original text of turn 1:\nTurn 1 · source time unknown · completed\n",
        "\nEvent 0 · User\nline one\nline two\n",
        "\nEvent 1 · Thought\nthink it over\n",
        '\nEvent 2 · Tool Bash · succeeded\narguments  {"command": "ls"}\nresult\na.txt\n',
        "\nEvent 3 · Tool fetch · no recorded result\n",
        "\nEvent 4 · Tool noop · succeeded\nThe result is empty text\n",
        "\nEvent 5 · Sub-agent return\nreport back\n",
        "\nEvent 6 · Assistant\ndone",
    ]
    positions = [text.index(block) for block in expected]
    assert positions == sorted(positions)
    assert text.startswith("[topic:t1#raw:1] ")


def test_memory_operations_keep_only_what_was_requested_and_how_it_ended():
    """读取、检索、写入与修订只交付目标、查询、发起写入这件事与结局，省去返回内容、写入正文与修订
    指令；同名的外部工具与 RUN 照常展开。"""
    events = [
        _message("user_message", 0, "go"),
        TurnEvent(
            kind="tool_call",
            sequence=1,
            content="⟪ READ | [topic:C#raw:10, fact_x] | ⟫",
            action_id="c1",
            verb="READ",
            targets=("topic:C#raw:10", "fact_x"),
            status="success",
            result="old report body",
        ),
        TurnEvent(
            kind="tool_call",
            sequence=2,
            content="",
            action_id="c2",
            verb="SEARCH",
            tool_args={"query": "cache key"},
            status="success",
            result="found memory text",
        ),
        TurnEvent(
            kind="tool_call",
            sequence=3,
            content="",
            action_id="c3",
            verb="WRITE",
            tool_args={"content": "secret write body"},
            status="ack",
            result="draft_1 accepted",
        ),
        TurnEvent(
            kind="tool_call",
            sequence=4,
            content="",
            action_id="c4",
            verb="UPDATE",
            targets=("fact_x",),
            tool_args={"instruction": "change the key"},
            status="ack",
            result="rev_1 accepted",
        ),
        _call(5, tool_name="READ", status="success", result="file text"),
        _call(6, verb="READ", status="success", result=""),
        _call(7, verb="READ"),
        TurnEvent(
            kind="tool_call",
            sequence=8,
            content="",
            action_id="c8",
            verb="RUN",
            targets=("sys_clock",),
            status="success",
            result="12:00",
        ),
    ]

    text = _read(_topic_result(_raw_reading(events)))[0]

    for echoed in ("old report body", "⟪", "found memory text", "secret write body"):
        assert echoed not in text
    for echoed in ("change the key", "draft_1", "rev_1"):
        assert echoed not in text
    assert "Event 1 · capability READ · succeeded\ntargets  topic:C#raw:10, fact_x\n" in text
    assert "Event 2 · capability SEARCH · succeeded\nquery  cache key\n" in text
    assert "Event 3 · capability WRITE · accepted\nAn explicit write was requested\n" in text
    assert "Event 4 · capability UPDATE · accepted\ntargets  fact_x\n" in text
    assert text.count("A result was recorded; it is not repeated when reading history") == 4
    assert "Event 5 · Tool READ · succeeded\nresult\nfile text" in text
    assert "Event 6 · capability READ · succeeded\nThe result is empty text" in text
    assert "Event 7 · capability READ · no recorded result\n" in text
    assert "Event 8 · capability RUN · succeeded\ntargets  sys_clock\nresult\n12:00" in text


def _bash(sequence: int, result: str, *, status: str = "success") -> TurnEvent:
    return TurnEvent(
        kind="tool_call",
        sequence=sequence,
        content="",
        action_id=f"c{sequence}",
        tool_name="Bash",
        tool_args={"command": "run"},
        status=status,
        result=result,
    )


def test_a_long_event_is_only_located_while_the_shorter_events_after_it_expand():
    """一段长日志不挡住其后的短报错与回复：长事件只给定位线索，其余展开，仍按原顺序排列。"""
    events = [
        _message("user_message", 0, "run the evaluation"),
        _bash(1, "log line\n" * 5_000),
        _bash(3, "B group failed", status="error"),
        _message("assistant_message", 4, "done"),
    ]

    text = _read(_topic_result(_raw_reading(events)))[0]

    located = text.index("\ntopic:t1#raw:1:e1  Bash succeeded  arguments, result omitted\n")
    error = text.index("\nEvent 3 · Tool Bash · error\n")
    assert located < error < text.index("\nEvent 4 · Assistant\ndone")
    assert "B group failed" in text
    assert len(text) <= 40_000


def test_the_budget_expands_the_cheapest_events_of_the_batch_before_earlier_requests():
    """余量不按目标分份、也不按请求顺序：整批中额外篇幅小的事件先展开，下一个放不下就停。"""
    a = _raw_reading([_message("user_message", 0, "a"), _bash(1, "x" * 30_000)], topic_id="ta")
    b = _raw_reading(
        [_message("user_message", 0, "b"), _bash(1, "y" * 12_000), _bash(2, "z" * 12_000)],
        topic_id="tb",
    )

    first, second = _read(_topic_result(a), _topic_result(b))

    assert "topic:ta#raw:1:e1  Bash succeeded" in first
    assert ("y" * 12_000 in second, "z" * 12_000 in second) == (True, True)


@pytest.mark.parametrize("order", ["a-first", "b-first"])
def test_events_of_equal_extra_length_expand_in_request_order(order):
    a = _raw_reading([_message("user_message", 0, "a"), _bash(1, "x" * 25_000)], topic_id="ta")
    b = _raw_reading([_message("user_message", 0, "b"), _bash(1, "y" * 25_000)], topic_id="tb")
    readings = [a, b] if order == "a-first" else [b, a]

    first, second = _read(*(_topic_result(reading) for reading in readings))

    assert ("Event 1 · Tool Bash" in first, "Event 1 · Tool Bash" in second) == (True, False)


def test_a_turn_whose_locators_do_not_fit_lists_its_first_events_and_where_to_continue():
    """一轮连定位线索也列不完时从头列出放得下的事件，标出未列出的数目，给出第一个未列出事件的实际
    目标；序号有缺口时不靠加一推算。"""
    events = [_message("user_message", 0, "go")] + [
        _bash(sequence, "r" * 100) for sequence in range(2, 2_002, 2)
    ]

    text = _read(_topic_result(_raw_reading(events)))[0]

    listed = [line for line in text.splitlines() if line.startswith("topic:t1#raw:1:e")]
    last_listed = int(listed[-1].split(":e")[1].split()[0])
    assert len(text) <= 40_000
    assert f"{1_000 - len(listed)} more events of this turn are not listed." in text
    assert text.endswith(f"Next event  topic:t1#raw:1:e{last_listed + 2}")


def test_reading_one_event_shows_it_whole_and_where_the_next_event_is():
    events = [_message("user_message", 0, "go"), _bash(7, "B group failed", status="error")]
    reading = _raw_reading(events, turn=2, event=7, next_event=9)

    text = _read(_topic_result(reading))[0]

    assert text.startswith("[topic:t1#raw:2:e7] ")
    assert (
        "Event 7 of turn 2:\n\nEvent 7 · Tool Bash · error\n"
        'arguments  {"command": "run"}\nresult\nB group failed\n\n'
        "Next event  topic:t1#raw:2:e9"
    ) in text


def test_reading_one_memory_operation_still_keeps_its_echo_out():
    event = TurnEvent(
        kind="tool_call",
        sequence=3,
        content="",
        action_id="c3",
        verb="READ",
        targets=("topic:C#raw:10",),
        status="success",
        result="old report body",
    )
    reading = _raw_reading([_message("user_message", 0, "go"), event], event=3)

    text = _read(_topic_result(reading))[0]

    assert "old report body" not in text
    assert "targets  topic:C#raw:10" in text
    assert "Next event" not in text


def test_an_event_over_the_budget_keeps_its_outcome_and_the_head_and_tail_of_its_result():
    """单个事件独占预算仍然过长时保留位置、种类与结局，超长的结果保留首尾并写明省略的字符数，
    仍给出下一个事件；事件内部不分页，不把同一目标列作续读入口。"""
    reading = _raw_reading(
        [_message("user_message", 0, "go"), _bash(7, "H" + "m" * 60_000 + "T", status="error")],
        turn=2,
        event=7,
        next_event=9,
    )

    text = _read(_topic_result(reading))[0]

    assert len(text) <= 40_000
    assert '\nEvent 7 · Tool Bash · error\narguments  {"command": "run"}\nresult\nH' in text
    assert "characters omitted]…" in text
    assert text.endswith("mT\n\nNext event  topic:t1#raw:2:e9")
    assert "topic:t1#raw:2:e7\n" not in text


def test_an_event_whose_arguments_fill_the_budget_names_the_fields_not_shown():
    long_args = TurnEvent(
        kind="tool_call",
        sequence=7,
        content="",
        action_id="c7",
        tool_name="Write",
        tool_args={"content": "c" * 60_000},
        status="success",
        result="written",
    )
    reading = _raw_reading([_message("user_message", 0, "go"), long_args], event=7)

    text = _read(_topic_result(reading))[0]

    assert len(text) <= 40_000
    assert text.endswith("Not shown: result")
    assert "written" not in text


def test_an_item_whose_beginning_does_not_fit_shortens_its_summary():
    """极长的摘要也计入篇幅：放不下时缩短并标出省略，读取目标与轮数仍在开头。"""
    reading = _reading(_turns(1), summary="s" * 45_000)

    (text,) = _read(_topic_result(reading))

    assert len(text) <= 40_000
    assert text.startswith('[topic:t1] HiveMemory topic "Deploy flow", 1 turns.')
    assert "s…\n" in text


def test_a_batch_that_fits_reads_the_same_as_each_target_alone():
    """都能完整放下时，批读与逐项读的内容一致，顺序与重复项不变。"""
    turn = _topic_result(
        _raw_reading([_message("user_message", 0, "go"), _bash(1, "short result")])
    )
    opened = _topic_result(_reading(_turns(2)))

    assert _read(turn, opened, turn) == [_read(turn)[0], _read(opened)[0], _read(turn)[0]]


def _raw_turns(turn_events, *, first, last=None, count=None, topic_id="t1"):
    """几轮原文的读取结果：``turn_events`` 依次是从 ``first`` 起各轮的事件。"""
    interactions = [
        make_interaction(f"{topic_id}-{first + offset}", turn_events=tuple(events))
        for offset, events in enumerate(turn_events)
    ]
    base = _reading(interactions, topic_id=topic_id, first_position=first, count=count)
    last = first + len(interactions) - 1 if last is None else last
    target = TopicReadTarget(topic_id=topic_id, mode="raw", first=first, last=last)
    return replace(base, target=target)


def _chat(question: str, answer: str) -> list[TurnEvent]:
    return [_message("user_message", 0, question), _message("assistant_message", 1, answer)]


def _busy_turn(calls: int) -> list[TurnEvent]:
    """一轮有许多调用：每个调用的完整展开都比定位线索长，基本内容只列定位线索。"""
    return [_message("user_message", 0, "go")] + [
        _bash(sequence, "r" * 100) for sequence in range(1, calls + 1)
    ]


def test_several_turns_are_expanded_turn_by_turn_in_original_order():
    reading = _raw_turns([_chat("q23", "a23"), _chat("q24", "a24")], first=23)

    text = _read(_topic_result(reading))[0]

    assert text.startswith("[topic:t1#raw:23-24] ")
    assert (
        "Original text of turns 23–24:\nTurn 23 · source time unknown · completed\n\n"
        "Event 0 · User\nq23\n\nEvent 1 · Assistant\na23\n\n"
        "Turn 24 · source time unknown · completed\n\n"
        "Event 0 · User\nq24\n\nEvent 1 · Assistant\na24"
    ) in text
    assert "Later" not in text


def test_turns_that_do_not_fit_continue_from_the_first_unshown_turn_to_the_requested_last():
    """多轮原文的定位线索仍然过多时，从首轮起展示放得下的整轮，标出剩余范围，续读目标沿用原读法
    与原末轮。"""
    reading = _raw_turns([_busy_turn(250) for _ in range(4)], first=1)

    text = _read(_topic_result(reading))[0]

    assert len(text) <= 40_000
    assert "\nTurn 2 · " in text and "\nTurn 3 · " not in text
    assert text.endswith("Turns 3–4 were not shown this time.\nLater  topic:t1#raw:3-4")


def test_a_first_turn_too_long_lists_its_first_events_and_still_continues_with_later_turns():
    """首轮连定位线索也列不完时先处理这一轮：同时给出它第一个未列出的事件与余下轮次的目标。"""
    reading = _raw_turns([_busy_turn(1_000), _chat("q40", "a40"), _chat("q41", "a41")], first=39)

    text = _read(_topic_result(reading))[0]

    listed = [line for line in text.splitlines() if line.startswith("topic:t1#raw:39:e")]
    last_listed = int(listed[-1].split(":e")[1].split()[0])
    assert len(text) <= 40_000
    assert f"Next event  topic:t1#raw:39:e{last_listed + 1}\n" in text
    assert text.endswith("Later  topic:t1#raw:40-41")


def test_a_raw_range_cut_short_by_the_fetch_limit_continues_from_the_first_unfetched_turn():
    reading = _raw_turns(
        [_chat(f"q{n}", "a") for n in range(1, 33)], first=1, last=2000, count=2000
    )

    text = _read(_topic_result(reading))[0]

    assert text.endswith("Turns 33–2000 were not shown this time.\nLater  topic:t1#raw:33-2000")
