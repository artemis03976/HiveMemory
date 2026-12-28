"""进展范围的划分结果：可以交付的一段、尚在积累的尾段，以及可以接着计算的整体划分。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

type ProgressRangeReason = Literal["volume_threshold", "idle_timeout", "explicit"]


@dataclass(frozen=True)
class ProgressRange:
    """话题时间线上首尾都包含、可以写成一条进展的整轮范围，连同这段的积量与它止住的原因。

    同一位置上几个条件同时成立时，原因按积量、停顿、明确截止的顺序取第一个；原因只解释边界，不影响
    范围本身。
    """

    first_position: int
    last_position: int
    amount: int
    reason: ProgressRangeReason


@dataclass(frozen=True)
class PendingProgress:
    """已经计量、尚未止住的尾段：首末位置、末轮的首次接收时间与已有的积量。"""

    first_position: int
    last_position: int
    last_received_at: float
    amount: int

    def span(self, reason: ProgressRangeReason) -> ProgressRange:
        return ProgressRange(self.first_position, self.last_position, self.amount, reason)


@dataclass(frozen=True)
class ProgressPlan:
    """从一段连续原文算出的划分：原文已经确定边界的各段，以及其后的尾段。

    只记下原文本身决定的边界。因为观察时刻或明确截止才结束的尾段仍留在 ``pending``，下一次按当时的
    原文与观察重新判断。
    """

    ranges: tuple[ProgressRange, ...] = ()
    pending: PendingProgress | None = None

    @property
    def last_position(self) -> int | None:
        """已经计量的末轮；还没有计量任何一轮时为 ``None``。"""
        if self.pending is not None:
            return self.pending.last_position
        return self.ranges[-1].last_position if self.ranges else None

    def remaining_after(self, covered: int) -> ProgressPlan:
        """进展已经写到 ``covered`` 时，这份划分中仍然成立、可以接着计算的部分。

        写满的整段按段移除。剩下的第一段不从 ``covered`` 的下一轮开始时（例如写到了某段中间），后面
        每个积量边界都随起点改变，无法由旧段的总量推出，返回空的划分，由调用方从 ``covered`` 之后
        重新计量。
        """
        first = self.ranges[0] if self.ranges else self.pending
        if first is None or first.first_position == covered + 1:
            return self

        ranges = tuple(item for item in self.ranges if item.last_position > covered)
        first = ranges[0] if ranges else self.pending
        if first is None or first.first_position != covered + 1:
            return ProgressPlan()
        return ProgressPlan(ranges, self.pending)


__all__ = ["PendingProgress", "ProgressPlan", "ProgressRange", "ProgressRangeReason"]
