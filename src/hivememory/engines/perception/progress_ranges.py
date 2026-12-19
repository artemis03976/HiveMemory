"""进展的划批：按原文的积量与停顿，把话题时间线上连续的整轮划成一条条进展的范围。

划分只取决于各轮的原文与首次收下的时间、观察的时刻、明确要求的截止位置与两个阈值：同样的输入总是
划出同样的范围与余段，与由哪个模型来写、什么时候执行、每次交入几轮都无关。

- 停顿：下一轮与本段上一轮相隔超过 ``after_seconds`` 时，本段止于上一轮，这一轮开始新的一段。交入的
  最后一轮就是观察时确认的末轮时，观察时刻与它相隔超过阈值，余段止于末轮。时间差为负时按零计，不按
  时间重排。
- 积量：计入完整一轮后积量首次超过 ``after_tokens``，本段止于这一轮；越过阈值的一轮属于本段，超长的
  单轮也不拆开。
- 明确截止：交到截止位置时，此前自然形成的各段不变，剩下的余段止于这一轮。同一轮也越过积量阈值时，
  以积量说明这个边界，截止已由这一段满足。

两个阈值都用严格大于，恰好相等不算满足。一段止住之后，下一段从下一轮起重新累计，也不比较两段之间的
间隔。读完一页、到了调用方限定的读取上限或样本结束，都不是停顿。
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from hivememory.core.models import TopicInteraction, TurnEvent
from hivememory.utils.token_estimator import estimate_tokens

type ProgressRangeReason = Literal["idle_timeout", "volume_threshold", "explicit"]


def progress_tokens(events: Sequence[TurnEvent]) -> int:
    """一轮原文计入积量的 token 估算。

    用户、助手与子 Agent 的消息和思考计正文。结构化的工具调用计动词或工具名、各个目标与参数（紧凑的
    JSON，对象按键排序，数组保持顺序，非 ASCII 字符不转义），不再计调用原文；解析不了的调用计原文。
    两种调用都计实际留下的完整结果，缺的字段不补占位。标识、时间、轮号与角色标签不计。

    各部分直接相连，整轮换算一次。计量不经过生成材料的渲染，所以不受工具结果的展示上限、模板与模型的
    影响。
    """
    parts: list[str] = []
    for event in events:
        if event.kind != "tool_call":
            parts.append(event.content)
            continue
        name = event.verb or event.tool_name
        if name is None:
            parts.append(event.content)
        else:
            parts.append(name)
            parts.extend(event.targets)
            if event.tool_args is not None:
                parts.append(
                    json.dumps(
                        event.tool_args,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                )
        if event.result is not None:
            parts.append(event.result)
    return estimate_tokens("".join(parts))


@dataclass(frozen=True)
class ProgressRange:
    """划出的一段：话题时间线上的整轮闭区间、它止住的原因与积量。"""

    first_position: int
    last_position: int
    reason: ProgressRangeReason
    tokens: int


class ProgressRangeScan:
    """按位置扫描一次：交入连续的整轮，交完后检查尾段，交回划出的各段与余段。

    扫描只记每轮的积量与接收时间，不保留原文，调用方可以读一页、交一页、释放一页；逐轮、分页还是一次
    交入，结果都相同。扫描不读话题与短期库：起点、观察时刻与截止位置都由调用方给出。
    """

    def __init__(
        self,
        first_position: int,
        *,
        after_seconds: float,
        after_tokens: int,
        through: int | None = None,
    ) -> None:
        """``first_position`` 是第一轮要交入的位置；``through`` 是明确要求整理到的位置，不能在起点之前。"""
        if through is not None and through < first_position:
            raise ValueError("explicit cutoff must not precede the first position")
        self._after_seconds = after_seconds
        self._after_tokens = after_tokens
        self._through = through
        self._next_position = first_position
        self._ranges: list[ProgressRange] = []
        # 余段：第一轮的位置（没有余段时为 None）与已经积下的量；上一轮的接收时间只在有余段时读。
        self._start: int | None = None
        self._tokens = 0
        self._last_received_at = 0.0

    @property
    def pending(self) -> tuple[int, int] | None:
        """还没有划出的余段的首末位置；没有余段时为 None。"""
        if self._start is None:
            return None
        return self._start, self._next_position - 1

    def add(self, interactions: Iterable[TopicInteraction]) -> None:
        """按位置交入一页整轮。

        位置必须紧接上一次交入的末轮，也不能越过截止位置，否则以 ``ValueError`` 拒绝：划分不能越过缺口。
        """
        for item in interactions:
            if item.position != self._next_position:
                raise ValueError(
                    f"progress scan expected position {self._next_position}, got {item.position}"
                )
            if self._through is not None and item.position > self._through:
                raise ValueError("progress scan received a turn beyond the explicit cutoff")
            if self._start is not None and self._idle_since(item.received_at):
                self._close("idle_timeout")
            if self._start is None:
                self._start = item.position
            self._tokens += progress_tokens(item.interaction.turn_events)
            self._last_received_at = item.received_at
            self._next_position += 1
            if self._tokens > self._after_tokens:
                self._close("volume_threshold")
            elif item.position == self._through:
                self._close("explicit")

    def finish(self, observed_at: float | None) -> tuple[ProgressRange, ...]:
        """结束扫描，交回划出的各段。

        ``observed_at`` 只在交入的最后一轮就是观察时确认的末轮时给出，这时才检查尾段的停顿；读到页尾或
        读取上限时给 None。给出截止位置时必须已经交到它，否则以 ``ValueError`` 拒绝。
        """
        if self._through is not None and self._next_position <= self._through:
            raise ValueError("progress scan finished before the explicit cutoff")
        if observed_at is not None and self._start is not None and self._idle_since(observed_at):
            self._close("idle_timeout")
        return tuple(self._ranges)

    def _idle_since(self, at: float) -> bool:
        return max(0.0, at - self._last_received_at) > self._after_seconds

    def _close(self, reason: ProgressRangeReason) -> None:
        """余段止于最后交入的一轮。"""
        assert self._start is not None
        self._ranges.append(
            ProgressRange(self._start, self._next_position - 1, reason, self._tokens)
        )
        self._start = None
        self._tokens = 0


__all__ = ["ProgressRange", "ProgressRangeReason", "ProgressRangeScan", "progress_tokens"]
