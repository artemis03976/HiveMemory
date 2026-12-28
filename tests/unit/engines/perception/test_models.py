"""进展划分在进展写到某一轮之后保留哪些部分：写满的整段移除，写到段内时整份重算。"""

from __future__ import annotations

import pytest

from hivememory.engines.perception import PendingProgress, ProgressPlan, ProgressRange

# 9～10 停顿止住，11～13 积量止住，14～15 仍在积累。
_RANGES = (
    ProgressRange(9, 10, 7000, "idle_timeout"),
    ProgressRange(11, 13, 36000, "volume_threshold"),
)
_PLAN = ProgressPlan(_RANGES, PendingProgress(14, 15, 4100.0, 3000))


@pytest.mark.parametrize(
    ("plan", "covered", "expected"),
    [
        (_PLAN, 8, _PLAN),
        (_PLAN, 10, ProgressPlan(_RANGES[1:], _PLAN.pending)),
        (_PLAN, 13, ProgressPlan((), _PLAN.pending)),
        (_PLAN, 12, ProgressPlan()),
        (_PLAN, 14, ProgressPlan()),
        (ProgressPlan(_RANGES), 13, ProgressPlan()),
    ],
    ids=[
        "nothing-written",
        "first-range-written",
        "all-ranges-written",
        "inside-a-range",
        "inside-the-tail",
        "everything-written",
    ],
)
def test_written_ranges_are_dropped_and_a_write_inside_one_starts_over(plan, covered, expected):
    assert plan.remaining_after(covered) == expected
