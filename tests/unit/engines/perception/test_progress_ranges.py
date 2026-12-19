"""进展划批的单元测试：一轮原文的计量，以及按停顿、积量与明确截止把连续的整轮划成范围。

被测对象：``engines.perception.progress_ranges`` 的 ``progress_tokens`` 与 ``ProgressRangeScan``。
保护的契约：
- 一轮的积量只计原文：消息与思考的正文，结构化调用的动词或工具名、目标、紧凑 JSON 参数（非 ASCII
  字符不转义）与完整的结果，解析不了的调用计原文；不计结构化调用的指令原文，不受生成材料中工具结果
  展示上限的影响，整轮换算一次；
- 相邻两轮的停顿先于积量判断，越过积量阈值的一轮属于本段；两个阈值都是严格大于；
- 逐轮、分页或一次交入划出相同的范围与余段，跨页也检查相邻间隔；
- 尾段只按交入的末轮与观察时刻判断，时间差为负时按零计；
- 明确截止保留此前的自然边界，余段止于截止位置；同一轮也越过积量阈值时以积量说明；
- 缺轮、越过截止位置、或没有交到截止位置就结束时拒绝。
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from hivememory.core.models import TopicInteraction, TurnEvent
from hivememory.engines.perception.progress_ranges import (
    ProgressRange,
    ProgressRangeScan,
    progress_tokens,
)
from tests.helpers.sessions import make_interaction

_AFTER_SECONDS = 1800
_AFTER_TOKENS = 32768


def _at(clock: str) -> float:
    """当天的时刻（时:分 或 时:分:秒）换成秒。"""
    hours, minutes, *seconds = (int(part) for part in clock.split(":"))
    return float(hours * 3600 + minutes * 60 + (seconds[0] if seconds else 0))


def _turn(position: int, received_at: float, tokens: int) -> TopicInteraction:
    """只有一条用户消息的一轮，正文是 ``tokens`` 的四倍个 ASCII 字符，积量恰为 ``tokens``。"""
    return TopicInteraction(
        topic_id="t1",
        position=position,
        received_at=received_at,
        interaction=make_interaction(f"i-{position}", "a" * (tokens * 4)),
    )


def _scan(first_position: int, *, through: int | None = None) -> ProgressRangeScan:
    return ProgressRangeScan(
        first_position,
        after_seconds=_AFTER_SECONDS,
        after_tokens=_AFTER_TOKENS,
        through=through,
    )


# ========== 一轮原文的计量 ==========


def test_tokens_count_the_raw_text_and_structured_calls_without_their_instruction():
    events = [
        TurnEvent(kind="user_message", sequence=0, content="u" * 40),
        TurnEvent(kind="thought", sequence=1, content="t" * 40),
        TurnEvent(kind="assistant_message", sequence=2, content="a" * 40),
        # 结构化调用：指令原文不计；结果比生成材料的展示上限（800 个字符）长得多，照样整段计入。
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
        # 解析不了的调用：计原文与结果。
        TurnEvent(
            kind="tool_call",
            sequence=4,
            content="x" * 60,
            action_id="c2",
            status="error",
            result="e" * 20,
        ),
        TurnEvent(kind="subagent_message", sequence=5, content="s" * 40),
    ]

    # 其他字符：四段正文 160，READ 4，mem_1 5，参数 {"a":"世界","b":[2,1]} 中除两个汉字外 18，
    # 结果 4,000，解析不了的调用 60 与它的结果 20，共 4,267；汉字 2。整轮换算一次：4267 // 4 + 2 // 2。
    assert progress_tokens(events) == 1066 + 1


# ========== 停顿与积量 ==========

# 第 9～11 轮共 27,000，第 12 轮在 36 分钟后到达；第 12～15 轮共 33,000；第 16 轮 10:58 到达。
_TIMELINE = [
    _turn(9, _at("10:00"), 9000),
    _turn(10, _at("10:04"), 9000),
    _turn(11, _at("10:08"), 9000),
    _turn(12, _at("10:44"), 6000),
    _turn(13, _at("10:45"), 9000),
    _turn(14, _at("10:46"), 9000),
    _turn(15, _at("10:47"), 9000),
    _turn(16, _at("10:58"), 500),
]
_NATURAL_RANGES = (
    ProgressRange(9, 11, "idle_timeout", 27000),
    ProgressRange(12, 15, "volume_threshold", 33000),
)


def _pages(sizes: Sequence[int]) -> list[list[TopicInteraction]]:
    pages, start = [], 0
    for size in sizes:
        pages.append(_TIMELINE[start : start + size])
        start += size
    return pages


@pytest.mark.parametrize(
    "pages",
    [_pages([8]), _pages([1] * 8), _pages([3, 3, 2])],
    ids=["at-once", "turn-by-turn", "pages-split-at-the-pause"],
)
def test_pause_is_checked_before_volume_and_delivery_does_not_change_the_ranges(pages):
    scan = _scan(9)
    for page in pages:
        scan.add(page)

    ranges = scan.finish(_at("11:00"))

    assert ranges == _NATURAL_RANGES
    assert scan.pending == (16, 16)


@pytest.mark.parametrize(
    ("observed_at", "through", "tail"),
    [
        (_at("11:28"), None, None),
        (_at("11:28:01"), None, ProgressRange(16, 16, "idle_timeout", 500)),
        (_at("11:00"), 16, ProgressRange(16, 16, "explicit", 500)),
    ],
    ids=["pause-equal-to-the-threshold", "pause-over-the-threshold", "explicit-cutoff"],
)
def test_tail_closes_only_after_a_longer_pause_or_an_explicit_cutoff(observed_at, through, tail):
    scan = _scan(9, through=through)
    scan.add(_TIMELINE)

    ranges = scan.finish(observed_at)

    assert ranges == _NATURAL_RANGES + ((tail,) if tail else ())
    assert scan.pending == (None if tail else (16, 16))


def test_turn_over_the_volume_threshold_forms_a_range_by_itself():
    scan = _scan(1)
    scan.add([_turn(1, _at("10:00"), 40000), _turn(2, _at("10:01"), 100)])

    assert scan.finish(_at("10:02")) == (ProgressRange(1, 1, "volume_threshold", 40000),)
    assert scan.pending == (2, 2)


def test_negative_time_differences_count_as_no_pause():
    scan = _scan(1)
    # 第 2 轮的接收时间早于第 1 轮一小时，观察时刻也早于第 2 轮：都不算停顿，也不按时间重排。
    scan.add([_turn(1, _at("10:00"), 100), _turn(2, _at("09:00"), 100)])

    assert scan.finish(_at("08:00")) == ()
    assert scan.pending == (1, 2)


def test_nothing_new_forms_no_range():
    scan = _scan(5)
    scan.add([])

    assert scan.finish(_at("12:00")) == ()
    assert scan.pending is None


# ========== 明确截止 ==========


@pytest.mark.parametrize(
    ("through", "expected"),
    [
        (
            26,
            (
                ProgressRange(9, 13, "volume_threshold", 35030),
                ProgressRange(14, 18, "volume_threshold", 35030),
                ProgressRange(19, 23, "volume_threshold", 35030),
                ProgressRange(24, 26, "explicit", 21018),
            ),
        ),
        (13, (ProgressRange(9, 13, "volume_threshold", 35030),)),
    ],
    ids=["remainder-closes-at-the-cutoff", "cutoff-on-a-volume-boundary"],
)
def test_explicit_cutoff_keeps_the_natural_boundaries_before_it(through, expected):
    scan = _scan(9, through=through)
    scan.add(
        _turn(position, _at("10:00") + position * 60, 7006) for position in range(9, through + 1)
    )

    assert scan.finish(_at("10:00") + through * 60) == expected
    assert scan.pending is None


# ========== 拒绝越过缺口 ==========


@pytest.mark.parametrize(
    ("through", "turns"),
    [
        (None, [_turn(1, 0.0, 10), _turn(3, 1.0, 10)]),
        (1, [_turn(1, 0.0, 10), _turn(2, 1.0, 10)]),
    ],
    ids=["missing-turn", "beyond-the-cutoff"],
)
def test_turns_that_skip_a_gap_or_pass_the_cutoff_are_rejected(through, turns):
    scan = _scan(1, through=through)

    with pytest.raises(ValueError):
        scan.add(turns)


def test_finishing_before_the_cutoff_is_rejected():
    scan = _scan(1, through=3)
    scan.add([_turn(1, 0.0, 10), _turn(2, 1.0, 10)])

    with pytest.raises(ValueError):
        scan.finish(None)
