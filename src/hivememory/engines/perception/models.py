"""进展范围的划分结果：这一次结束的各段，以及尚在积累、下一次接着计量的尾段。"""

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
    """一次划分：旧尾段与这一次计入的整轮，恰好分成这一次结束的各段与一个可选的尾段。

    结束的段只出现在 ``ranges``，不论是因为原文、观测时刻还是明确截止而结束；没有结束的部分只出现在
    ``pending``，下一次划分接着它计量。
    """

    ranges: tuple[ProgressRange, ...] = ()
    pending: PendingProgress | None = None


__all__ = ["PendingProgress", "ProgressPlan", "ProgressRange", "ProgressRangeReason"]
