"""感知引擎：一轮原文的计量，以及按停顿、积量与明确截止划分进展范围。

阈值取随附配置的 1,800 秒与 32,768。时间线 ``_TIMELINE`` 与各轮的估算量沿用此前规则下的样例，
预期范围按同样的规则得出。
"""

from __future__ import annotations

import pytest

from hivememory.core.models import TurnEvent
from hivememory.engines.perception import (
    MemoryPerceptionEngine,
    PendingProgress,
    ProgressPlan,
    ProgressRange,
    estimate_turn_tokens,
)
from hivememory.memory_library.topics.models import TopicInteraction
from tests.helpers.topics import TOPIC_A, make_interaction

AFTER_SECONDS = 1800
AFTER_TOKENS = 32768


@pytest.fixture
def engine() -> MemoryPerceptionEngine:
    return MemoryPerceptionEngine(after_seconds=AFTER_SECONDS, after_tokens=AFTER_TOKENS)


def _row(position: int, received_at: float, amount: int) -> TopicInteraction:
    """估算量恰为 ``amount`` 的一轮：只有一条 ASCII 用户消息，四个字符折一个 token。"""
    message = TurnEvent(kind="user_message", sequence=0, content="x" * (4 * amount))
    return TopicInteraction(
        topic_id=TOPIC_A,
        position=position,
        received_at=received_at,
        interaction=make_interaction(f"i{position}", turn_events=(message,)),
    )


def _spans(ranges: tuple[ProgressRange, ...]) -> list[tuple[int, int, str]]:
    return [(item.first_position, item.last_position, item.reason) for item in ranges]


# 第 9～10 轮相隔 5 分钟，共 7,000；第 11 轮在停顿 55 分钟后到达，第 11～14 轮其间没有长停顿。
_TIMELINE = (
    _row(9, 0.0, 3000),
    _row(10, 300.0, 4000),
    _row(11, 3600.0, 12000),
    _row(12, 3720.0, 15000),
    _row(13, 3900.0, 9000),
    _row(14, 4020.0, 2000),
)


# ---- 一轮的计量 ----


def test_turn_amount_counts_raw_text_and_structured_calls_without_their_instruction():
    """消息与思考计正文；结构化调用计动词或工具名、目标、紧凑 JSON 参数与完整结果，不计指令原文；
    解析不了的调用计原文；没有结果的调用不补占位。"""
    events = [
        TurnEvent(kind="user_message", sequence=0, content="u" * 40),
        TurnEvent(kind="thought", sequence=1, content="t" * 40),
        TurnEvent(kind="assistant_message", sequence=2, content="a" * 40),
        # 记忆操作：指令原文不计；返回比生成材料的展示上限长得多，照样整段计入。
        TurnEvent(
            kind="tool_call",
            sequence=3,
            content="R" * 400,
            action_id="c1",
            verb="READ",
            targets=("mem_1",),
            tool_args={"b": [2, 1], "a": "世界"},
            status="success",
            result="r" * 4000,
        ),
        TurnEvent(
            kind="tool_call",
            sequence=4,
            content="x" * 60,
            action_id="c2",
            status="error",
            result="e" * 20,
        ),
        TurnEvent(
            kind="tool_call",
            sequence=5,
            content="",
            action_id="c3",
            tool_name="Bash",
            tool_args={"command": "ls"},
        ),
        TurnEvent(kind="subagent_message", sequence=6, content="s" * 40),
    ]

    # 其他字符：四段正文 160，READ 4，mem_1 5，参数 {"a":"世界","b":[2,1]} 中除两个汉字外 18，
    # 结果 4,000，解析不了的调用 60 与它的结果 20，Bash 4 与参数 {"command":"ls"} 16，共 4,287；
    # 汉字 2。整轮换算一次：4287 // 4 + 2 // 2。
    assert estimate_turn_tokens(events) == 1071 + 1


def test_turn_amount_is_estimated_once_for_the_whole_turn():
    """两段各 2 个字符，分别取整都不到 1；拼在一起是 4 个字符，折 1。"""
    events = [
        TurnEvent(kind="user_message", sequence=0, content="ab"),
        TurnEvent(kind="assistant_message", sequence=1, content="cd"),
    ]

    assert estimate_turn_tokens(events) == 1


# ---- 结束的段与留下的尾段 ----


def test_a_new_turn_after_a_pause_closes_the_earlier_range(engine):
    """第 11 轮晚了 55 分钟，前一段止于第 10 轮；第 11～13 轮积到 36,000，第 14 轮刚到，仍在积累。"""
    plan = engine.plan_progress_ranges(_TIMELINE, observed_at=4020.0)

    assert _spans(plan.ranges) == [(9, 10, "idle_timeout"), (11, 13, "volume_threshold")]
    assert plan.pending == PendingProgress(14, 14, 4020.0, 2000)


def test_a_tail_closed_by_the_observation_is_delivered_once(engine):
    """尚无第 11 轮时，只能按观测时刻判断停顿：9～10 结束后只出现在这一次的范围里，不再留作尾段，
    之后没有原文也没有尾段的划分为空。"""
    prior = engine.plan_progress_ranges(_TIMELINE[:2], observed_at=300.0)
    assert prior == ProgressPlan((), PendingProgress(9, 10, 300.0, 7000))

    closed = engine.plan_progress_ranges((), pending=prior.pending, observed_at=2101.0)
    after = engine.plan_progress_ranges((), pending=closed.pending, observed_at=2102.0)

    assert _spans(closed.ranges) == [(9, 10, "idle_timeout")]
    assert (closed.pending, after) == (None, ProgressPlan())


def test_later_turns_continue_from_the_previous_tail(engine):
    """接着上一次的尾段只计量新到的 11～13，结果与一次计量全部原文相同。"""
    prior = engine.plan_progress_ranges(_TIMELINE[:2], observed_at=300.0)

    plan = engine.plan_progress_ranges(_TIMELINE[2:5], pending=prior.pending, observed_at=3900.0)

    assert _spans(plan.ranges) == [(9, 10, "idle_timeout"), (11, 13, "volume_threshold")]
    assert plan.pending is None
    assert plan == engine.plan_progress_ranges(_TIMELINE[:5], observed_at=3900.0)


def test_an_explicit_cutoff_closes_only_the_tail(engine):
    """截止只结束尾段，不移动已经形成的边界；截止落在已经止住的末轮时不多交一段。"""
    prior = engine.plan_progress_ranges(_TIMELINE, observed_at=4020.0)

    cut = engine.plan_progress_ranges(
        (), pending=prior.pending, observed_at=4020.0, force_through=14
    )
    assert cut == ProgressPlan((ProgressRange(14, 14, 2000, "explicit"),))

    closed = engine.plan_progress_ranges(_TIMELINE[:5], observed_at=3900.0, force_through=13)
    assert closed == engine.plan_progress_ranges(_TIMELINE[:5], observed_at=3900.0)


@pytest.mark.parametrize(
    ("rows", "pending", "force_through"),
    [
        ((), None, 1),
        ((), PendingProgress(1, 2, 0.0, 1), 1),
        ((_row(1, 0.0, 1),), None, 2),
    ],
    ids=["nothing-measured", "before-the-end", "beyond-the-end"],
)
def test_a_cutoff_other_than_the_measured_end_is_refused(engine, rows, pending, force_through):
    with pytest.raises(ValueError):
        engine.plan_progress_ranges(
            rows, pending=pending, observed_at=0.0, force_through=force_through
        )


# ---- 阈值 ----


def test_the_pause_threshold_is_strictly_exceeded(engine):
    """恰好相隔 1,800 秒不算停顿：新一轮并入同一段，观测时刻也不结束尾段；多 1 秒才算。"""
    rows = (_row(1, 0.0, 1), _row(2, AFTER_SECONDS, 1))

    plan = engine.plan_progress_ranges(rows, observed_at=2 * AFTER_SECONDS)
    assert plan == ProgressPlan((), PendingProgress(1, 2, AFTER_SECONDS, 2))

    later = engine.plan_progress_ranges((), pending=plan.pending, observed_at=2 * AFTER_SECONDS + 1)
    assert _spans(later.ranges) == [(1, 2, "idle_timeout")]


def test_the_volume_threshold_is_strictly_exceeded(engine):
    """两轮恰好积到阈值不止住，第三轮的 1 越过阈值，止于越过的这一轮。"""
    rows = (_row(1, 0.0, AFTER_TOKENS - 1), _row(2, 1.0, 1), _row(3, 2.0, 1))

    plan = engine.plan_progress_ranges(rows, observed_at=2.0)

    assert plan == ProgressPlan((ProgressRange(1, 3, AFTER_TOKENS + 1, "volume_threshold"),))


def test_an_oversized_turn_stays_whole_and_leaves_no_remainder(engine):
    """超长的一轮不切开，与之前的轮次一起止住；下一段从零累计。"""
    rows = (_row(1, 0.0, 100), _row(2, 1.0, 10 * AFTER_TOKENS), _row(3, 2.0, 100))

    plan = engine.plan_progress_ranges(rows, observed_at=2.0)

    assert plan == ProgressPlan(
        (ProgressRange(1, 2, 100 + 10 * AFTER_TOKENS, "volume_threshold"),),
        PendingProgress(3, 3, 2.0, 100),
    )


@pytest.mark.parametrize(
    ("rows", "observed_at", "force_through", "expected"),
    [
        (
            (_row(1, 0.0, AFTER_TOKENS + 1), _row(2, AFTER_SECONDS + 1, 1)),
            AFTER_SECONDS + 1,
            None,
            [(1, 1, "volume_threshold")],
        ),
        ((_row(1, 0.0, AFTER_TOKENS + 1),), 0.0, 1, [(1, 1, "volume_threshold")]),
        ((_row(1, 0.0, 1),), AFTER_SECONDS + 1, 1, [(1, 1, "idle_timeout")]),
    ],
    ids=["volume-and-pause", "volume-and-cutoff", "pause-and-cutoff"],
)
def test_a_position_closes_once_by_the_first_reason(
    engine, rows, observed_at, force_through, expected
):
    """几个条件落在同一位置时只划一段，原因按积量、停顿、明确截止的顺序取第一个。"""
    plan = engine.plan_progress_ranges(rows, observed_at=observed_at, force_through=force_through)

    assert _spans(plan.ranges) == expected


def test_a_clock_moving_backwards_is_no_pause(engine):
    """第 2 轮的接收时间早于第 1 轮，观测时刻也早于末轮：都不算停顿，轮次仍按位置排列。"""
    rows = (_row(1, 10_000.0, 1), _row(2, 0.0, 1))

    plan = engine.plan_progress_ranges(rows, observed_at=-10_000.0)

    assert plan == ProgressPlan((), PendingProgress(1, 2, 0.0, 2))


# ---- 分批计量 ----


def test_measuring_in_batches_gives_the_ranges_of_one_pass(engine):
    """连续 18 轮各 7,006、没有停顿：一次计量、分三批与逐轮计量，串起各次结束的段都是 1～5、6～10、
    11～15，16～18 留作尾段；明确截止才把它结束。"""
    rows = tuple(_row(position, 60.0 * position, 7006) for position in range(1, 19))
    observed_at = rows[-1].received_at
    whole = engine.plan_progress_ranges(rows, observed_at=observed_at)

    assert [(item.first_position, item.last_position) for item in whole.ranges] == [
        (1, 5),
        (6, 10),
        (11, 15),
    ]
    assert whole.pending == PendingProgress(16, 18, observed_at, 3 * 7006)
    for batches in ((rows[:3], rows[3:9], rows[9:]), tuple((row,) for row in rows)):
        ranges: tuple[ProgressRange, ...] = ()
        pending = None
        for batch in batches:
            plan = engine.plan_progress_ranges(
                batch, pending=pending, observed_at=batch[-1].received_at
            )
            ranges, pending = ranges + plan.ranges, plan.pending
        assert ProgressPlan(ranges, pending) == whole

    cut = engine.plan_progress_ranges(
        (), pending=whole.pending, observed_at=observed_at, force_through=18
    )
    assert _spans(cut.ranges) == [(16, 18, "explicit")]
