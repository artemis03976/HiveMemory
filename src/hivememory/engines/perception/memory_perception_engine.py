"""感知引擎：按原文计量一轮交互，按停顿与积量把连续整轮划成要写成进展的范围。"""

from __future__ import annotations

import json
from collections.abc import Iterable

from hivememory.core.models import TurnEvent
from hivememory.engines.perception.models import PendingProgress, ProgressPlan, ProgressRange
from hivememory.memory_library.topics.models import TopicInteraction
from hivememory.utils.token_estimator import estimate_tokens


def estimate_turn_tokens(events: Iterable[TurnEvent]) -> int:
    """一轮原文的估算 token 数，供按积量划分进展范围。

    按事件顺序直接拼接以下内容，整轮只估算一次；估算按字符数取整，逐段取整再相加会得到不同的结果。

    - 用户、助手与子 Agent 的消息和思考取正文；
    - 结构化的工具调用取动词或工具名、按原序排列的目标与紧凑 JSON 参数（对象按键排序、数组保持
      顺序、非 ASCII 字符不转义），不再计调用原文；动词与工具名都没有的调用（解析不了的 MTP 指令）
      取调用原文；
    - 两种调用都计实际留下的完整结果，包括记忆操作的返回。没有结果的部分不补占位，标识、时间与
      角色标签都不计。

    计量只看原文，不经过生成材料的渲染，因此不受工具结果的展示上限、提示词与模型的影响。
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
                        event.tool_args, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                    )
                )
        if event.result is not None:
            parts.append(event.result)
    return estimate_tokens("".join(parts))


class MemoryPerceptionEngine:
    """按停顿与积量划分进展范围。

    不持有书库、总线或跨调用的状态；上一次的划分由调用方保存并交回，引擎只计量接在它之后的整轮。
    """

    def __init__(self, *, after_seconds: int, after_tokens: int) -> None:
        self._after_seconds = after_seconds
        self._after_tokens = after_tokens

    def plan_progress_ranges(
        self,
        rows: Iterable[TopicInteraction],
        *,
        observed_at: float,
        previous: ProgressPlan = ProgressPlan(),
        force_through: int | None = None,
    ) -> tuple[ProgressPlan, tuple[ProgressRange, ...]]:
        """接着 ``previous`` 计入 ``rows``，返回下一次可以接着用的划分，以及这一次可以交付的各段。

        ``rows`` 是紧接 ``previous`` 已计量末轮之后、位置连续的整轮，这里不再核对；计入之后的末轮
        就是这一次观察确认的时间线末轮，``observed_at`` 是这一次观察的时刻。每轮只计量一次：

        1. 新一轮与尾段末轮的首次接收时间相隔超过停顿阈值时，尾段止于上一轮；
        2. 计入这一轮后积量超过积量阈值时，止于这一轮。单轮再长也不切开，止住后从零累计。

        两个阈值都取严格大于，时间差为负不算停顿。交付的是划分中已经止住的各段；尾段与
        ``observed_at`` 相隔超过停顿阈值时按停顿一并交付，否则给了 ``force_through`` 时按明确截止
        交付。这样结束的尾段只在这一次交付，仍作为尾段留在返回的划分中。``force_through`` 只能是
        计入之后的末轮，否则以 ``ValueError`` 拒绝。
        """
        pending = previous.pending
        closed: list[ProgressRange] = []
        for row in rows:
            # 新一轮的到来先证明上一段是否已经停下。
            if pending is not None and self._idle(pending.last_received_at, row.received_at):
                closed.append(pending.span("idle_timeout"))
                pending = None

            amount = estimate_turn_tokens(row.interaction.turn_events)
            if pending is None:
                pending = PendingProgress(row.position, row.position, row.received_at, amount)
            else:
                pending = PendingProgress(
                    pending.first_position, row.position, row.received_at, pending.amount + amount
                )
            if pending.amount > self._after_tokens:
                closed.append(pending.span("volume_threshold"))
                pending = None

        plan = ProgressPlan(previous.ranges + tuple(closed), pending)
        if force_through is not None and force_through != plan.last_position:
            raise ValueError("cutoff must be the observed end")

        ready = plan.ranges
        if pending is not None:
            if self._idle(pending.last_received_at, observed_at):
                ready += (pending.span("idle_timeout"),)
            elif force_through is not None:
                ready += (pending.span("explicit"),)
        return plan, ready

    def _idle(self, last_received_at: float, now: float) -> bool:
        return now - last_received_at > self._after_seconds


__all__ = ["MemoryPerceptionEngine", "estimate_turn_tokens"]
