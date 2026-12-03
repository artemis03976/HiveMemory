"""短期记忆的摄入与折叠引擎。

``MemoryPerceptionEngine`` 把 ``InteractionPayload`` 归并为不可变 ``LogicalBlock``、按本轮渲染出的
材料估算 token，并提供一次性沉淀的折叠：判断阈值、选出要折叠的轮次、用它持有的写作者写摘要。
它不持有 Store / Journal / Queue，不写进展记录，不实现话题路由、沉淀与折叠的写回（感知的职责），
也不导入 ``hivememory.patchouli.*``，可被其他 runtime 复用、可单元测试。
"""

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
    """短期记忆的摄入与折叠。

    职责：``InteractionPayload`` → ``LogicalBlock`` 的纯函数构造与 token 估算；一次性沉淀的折叠
    （:meth:`fold`）。

    不职责：不持有 Store / Journal / Queue 等运行时状态；不写进展记录；不实现接收交互、沉淀与
    折叠写回的编排；不解释触发原因。
    """

    def __init__(
        self,
        config: PerceptionEngineConfig,
        transcript_config: GenerationTranscriptConfig | None = None,
        fold_summary_writer: FoldSummaryWriter | None = None,
    ) -> None:
        self.config = config
        # 与记忆生成视图同一个工具结果上限：块的 token 统计按生成实际看到的材料计算。
        self._transcript_config = transcript_config or GenerationTranscriptConfig()
        # 折叠摘要的写作者：组合根只在一次性生成且提取器开着时给出；没有时引擎不提供折叠。
        self._fold_summary_writer = fold_summary_writer

    def build_block(
        self,
        payload: InteractionPayload,
        from_actor: ActorIdentity,
    ) -> LogicalBlock:
        """纯函数：把一份交互载荷归并为本轮不可变逻辑块。

        ``block_id``/``created_at`` 由模型默认值生成，是 retry 时重新生成的
        随机标识，不参与 retry 等价性判断。
        """
        turn = TurnRecord(
            outcome=payload.outcome,
            identity=from_actor,
            turn_events=tuple(payload.turn_events),
        )
        # 统计的是生成实际看到的整轮材料，折叠阈值因此直接反映生成的输入。
        total_tokens = estimate_tokens(render_turn_text(turn.turn_events, self._transcript_config))
        return LogicalBlock(turn=turn, total_tokens=total_tokens)

    async def fold(
        self,
        interactions: Sequence[LogicalBlock],
        folds: Sequence[TopicFold],
    ) -> TopicFold | None:
        """为一次性沉淀折叠：``interactions`` 与 ``folds`` 是沉淀冻结的交互与折叠记录。

        最后一次折叠之后的原文的 token 总量超过 ``fold_token_threshold`` 时，把其中除最近
        ``fold_retain_recent_blocks`` 轮之外的轮次折叠：只为这几轮写摘要，接在此前的摘要之后，
        返回这一次的折叠记录；不超过、或超过但都在保留的轮次里时返回 ``None``。摘要的写法见
        写作者，模型写不成时只留标题与代码取出的部分，折叠照常进行。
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
