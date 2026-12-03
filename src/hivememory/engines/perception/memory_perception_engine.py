"""短期记忆的摄入与折叠引擎。"""

from __future__ import annotations

import time
from collections.abc import Sequence

from hivememory.config.patchouli import GenerationTranscriptConfig, PerceptionEngineConfig
from hivememory.core.models import (
    ActorIdentity,
    LogicalBlock,
    TopicFold,
    TurnRecord,
    topic_fold_summary,
)
from hivememory.core.models.topic import topic_folded_until
from hivememory.core.protocol.models import InteractionPayload
from hivememory.engines.perception.fold_summary import FoldSummaryWriter
from hivememory.engines.perception.material import render_turn_text
from hivememory.utils.token_estimator import estimate_tokens


class MemoryPerceptionEngine:
    """把交互载荷归并为逻辑块并估算 token，为一次性沉淀判断并写出折叠。

    不持有运行时状态，折叠的写回与各项编排不在这里。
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
