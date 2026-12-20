"""感知引擎：交互的摄入与一次性沉淀的折叠，以及按材料积量与停顿划分进展范围。"""

from __future__ import annotations

import time
from collections.abc import Sequence

from hivememory.config.patchouli import GenerationTranscriptConfig, PerceptionEngineConfig
from hivememory.core.models import (
    ActorIdentity,
    InteractionMeasure,
    LogicalBlock,
    TopicFold,
    TurnRecord,
    topic_fold_summary,
)
from hivememory.core.models.topic import topic_folded_until
from hivememory.core.protocol.models import InteractionPayload
from hivememory.engines.perception.fold_summary import FoldSummaryWriter
from hivememory.engines.perception.material import render_turn_text
from hivememory.engines.perception.models import ProgressRange, ProgressRangeReason
from hivememory.utils.token_estimator import estimate_tokens


class MemoryPerceptionEngine:
    """把交互载荷归并为逻辑块并估算 token，为一次性沉淀判断并写出折叠，按积量与停顿划出进展范围。

    不持有运行时状态，折叠的写回、取材与各项编排不在这里。
    """

    def __init__(
        self,
        config: PerceptionEngineConfig,
        transcript_config: GenerationTranscriptConfig | None = None,
        fold_summary_writer: FoldSummaryWriter | None = None,
    ) -> None:
        self.config = config
        # 与记忆生成视图同一个工具结果上限。
        self._transcript_config = transcript_config or GenerationTranscriptConfig()
        # 组合根只在一次性沉淀要折叠时给出；没有时引擎不提供折叠。
        self._fold_summary_writer = fold_summary_writer

    def build_block(
        self,
        payload: InteractionPayload,
        from_actor: ActorIdentity,
    ) -> LogicalBlock:
        """纯函数：把一份交互载荷归并为本轮逻辑块。

        ``block_id``/``created_at`` 是 retry 时重新生成的随机值，不参与 retry 等价性判断。
        """
        turn = TurnRecord(
            outcome=payload.outcome,
            identity=from_actor,
            turn_events=tuple(payload.turn_events),
        )
        # 按生成实际看到的整轮材料统计，折叠阈值因此直接反映生成的输入。
        total_tokens = estimate_tokens(render_turn_text(turn.turn_events, self._transcript_config))
        return LogicalBlock(turn=turn, total_tokens=total_tokens)

    def plan_progress_ranges(
        self,
        measures: Sequence[InteractionMeasure],
        *,
        observed_at: float,
        after_seconds: float,
        after_tokens: int,
        force_through: int | None = None,
    ) -> tuple[ProgressRange, ...]:
        """把一段连续整轮划成要写进展的范围，交回首尾都包含的各段；没有形成边界的尾段不交回。

        ``measures`` 是从起点起位置连续递增的逐轮计量，末轮就是观察时确认的时间线末轮，``observed_at``
        是同一次观察的时刻。按位置逐轮完整计入这一轮的估算量，再看这一轮之后是否止住本段：

        1. 积量：累计首次超过 ``after_tokens`` 时止于这一轮，单轮再长也不切开；
        2. 停顿：与下一轮的首次接收时间相隔超过 ``after_seconds``；末轮用 ``observed_at`` 代替下一轮。
           时间差为负时不算停顿，也不改变轮次的先后；
        3. 明确截止：到了 ``force_through`` 时即使积量与停顿都不足也止住。截止只能是末轮，只结束尾段，
           不改变此前已经形成的边界。

        两个阈值都取严格大于；几个条件落在同一轮时只交回一段，原因取上面顺序中第一个成立的。止住之后
        从下一轮重新累计。划分只取决于这些输入：同样的整轮、观察与阈值，逐轮检查与一次检查积压得到同样的
        范围。位置不连续，或给了截止却不是末轮时以 ``ValueError`` 拒绝。
        """
        if any(
            measure.position != measures[0].position + offset
            for offset, measure in enumerate(measures)
        ):
            raise ValueError("measures must cover consecutive positions")
        if force_through is not None and (not measures or measures[-1].position != force_through):
            raise ValueError("force_through must be the last position of the measures")

        ranges: list[ProgressRange] = []
        first: int | None = None
        tokens = 0
        for index, measure in enumerate(measures):
            if first is None:
                first, tokens = measure.position, 0
            tokens += measure.estimated_tokens
            following = (
                measures[index + 1].received_at if index + 1 < len(measures) else observed_at
            )
            reason: ProgressRangeReason | None = None
            if tokens > after_tokens:
                reason = "volume_threshold"
            elif following - measure.received_at > after_seconds:
                reason = "idle_timeout"
            elif measure.position == force_through:
                reason = "explicit"
            if reason is not None:
                ranges.append(ProgressRange(first, measure.position, reason, tokens))
                first = None
        return tuple(ranges)

    async def fold(
        self,
        interactions: Sequence[LogicalBlock],
        folds: Sequence[TopicFold],
    ) -> TopicFold | None:
        """为一次性沉淀折叠，返回这一次的折叠记录；不需要折叠时返回 ``None``。

        最后一次折叠之后的原文超过 ``fold_token_threshold`` 时，只为其中除最近
        ``fold_retain_recent_blocks`` 轮之外的轮次写摘要；不超过、或都在保留的轮次里时不折叠。
        """
        writer = self._fold_summary_writer
        if writer is None:
            raise RuntimeError("fold requested but no fold summary writer is assembled")
        folded_until = topic_folded_until(folds)
        unfolded = interactions[folded_until:]
        if sum(block.total_tokens for block in unfolded) <= self.config.fold_token_threshold:
            return None
        to_fold = unfolded[: -self.config.fold_retain_recent_blocks]
        if not to_fold:
            return None
        summary = await writer.generate_summary(
            to_fold,
            first_turn_number=folded_until + 1,
            earlier_summary=topic_fold_summary(folds),
        )
        return TopicFold(
            folded_block_ids=tuple(block.block_id for block in to_fold),
            summary=summary,
            folded_at=time.time(),
        )


__all__ = ["MemoryPerceptionEngine"]
