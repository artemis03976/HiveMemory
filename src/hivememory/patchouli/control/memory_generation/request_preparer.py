"""生成队列执行每个任务时的第一步：按任务来源准备生成请求。"""

from __future__ import annotations

import dataclasses

from hivememory.config.patchouli import GenerationTranscriptConfig
from hivememory.core.models import topic_fold_summary
from hivememory.core.models.topic import topic_folded_until
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.control.memory_generation.models import (
    MemoryGenerationSource,
    MemoryGenerationTaskSpec,
)
from hivememory.patchouli.runtime.bus import PatchouliBus
from hivememory.prompts.transcript import GenerationTranscriptBuilder


class MemoryGenerationRequestPreparer:
    """生成队列执行任务时准备生成请求：接纳只冻结原材料，执行那一刻才确定的部分在这里补上。

    沉淀按沉淀方式组装生成材料，再并入话题当前生成的记忆；主动写入（WRITE）的材料在接纳时已经
    构造，只并入话题当前生成的记忆；UPDATE 与 MERGE 原样通过。
    """

    def __init__(
        self,
        *,
        bus: PatchouliBus,
        transcript_config: GenerationTranscriptConfig,
        settle_reads_toc: bool,
        settlement_folds: bool,
    ) -> None:
        self._bus = bus
        # 生成材料只有工具结果按配置的上限截断，感知的 token 统计使用同一个上限。
        self._transcript_builder = GenerationTranscriptBuilder(transcript_config)
        # 沉淀是否按目录读取：组合根装配了馆长时为真，与生成引擎在同一次装配中决定。
        self._settle_reads_toc = settle_reads_toc
        # 一次性沉淀是否折叠：只在一次性生成且提取器开着时为真（馆长读原文，提取器关闭时不读材料）。
        self._settlement_folds = settlement_folds

    async def prepare(self, spec: MemoryGenerationTaskSpec) -> MemoryGenerationTaskSpec:
        """返回准备好的任务规范。"""
        if spec.source == MemoryGenerationSource.SETTLE:
            spec = await self._with_settlement_material(spec)
        if spec.source in {MemoryGenerationSource.SETTLE, MemoryGenerationSource.WRITE}:
            spec = await self._with_topic_generated_memories(spec)
        return spec

    async def _with_settlement_material(
        self, spec: MemoryGenerationTaskSpec
    ) -> MemoryGenerationTaskSpec:
        """由冻结的交互与折叠记录推出沉淀的生成材料，按沉淀方式取舍：

        - 按目录读取（馆长结算）：材料是全部交互、不带折叠摘要，请求保留进展记录；目录各项的轮次
          与段标签都按全部交互计，已经折叠的轮次也能读回原文；
        - 一次性生成：材料是各次折叠的摘要加最后一次折叠之后的原文。要折叠时按 ``topic.fold`` 交回
          的全部折叠记录组装（感知执行时读话题当前的折叠），否则用冻结的记录。请求不带进展记录，
          否则引擎会按主动写入的背景渲染它。

        同一话题的沉淀在生成队列中依次执行，同一话题不会同时有两次折叠。
        """
        frozen = spec.interaction_input
        if frozen is None:
            raise RuntimeError("settlement work is missing its frozen interactions")
        if self._settle_reads_toc:
            context = self._transcript_builder.build_context(frozen.interactions)
            request = spec.request.model_copy(update={"context": context})
            return dataclasses.replace(spec, request=request)
        folds = frozen.folds
        if self._settlement_folds:
            folds = await self._bus.request(
                PatchouliLocalRoutes.TOPIC_FOLD,
                spec.topic_id,
                belong_to=spec.belong_to,
                interactions=frozen.interactions,
                folds=frozen.folds,
            )
        context = self._transcript_builder.build_context(
            frozen.interactions[topic_folded_until(folds) :],
            fold_summary=topic_fold_summary(folds),
        )
        request = spec.request.model_copy(update={"context": context, "progress_record": ()})
        return dataclasses.replace(spec, request=request)

    async def _with_topic_generated_memories(
        self, spec: MemoryGenerationTaskSpec
    ) -> MemoryGenerationTaskSpec:
        """经 ``topic.get_generated_memories`` 读取本话题当前生成的记忆并入请求。

        在执行时、准备的最后读取：同一话题先后派发的写入，前一条完成后，后一条执行时才看得到它。
        同一话题的沉淀依次执行，前一次在自己的 handler 里记下生成的记忆后才轮到后一次；退役话题的
        日志在最后一次沉淀完成前不删除、重启时随日志重放，所以随退役的最后一次沉淀一定读得到前面的
        沉淀写下的记忆。写入不按话题排序：沉淀开始时仍在执行的同话题写入不在记录中，与被动草稿之间
        照旧按查重处理。沉淀的请求另带冻结时的那份：升级之前保存的沉淀，话题不在池里，只有这一份。
        """
        recorded = await self._bus.request(
            PatchouliLocalRoutes.TOPIC_GET_GENERATED_MEMORIES,
            spec.topic_id,
            belong_to=spec.belong_to,
        )
        if not recorded:
            return spec
        ids = spec.request.topic_generated_memory_ids | recorded
        request = spec.request.model_copy(update={"topic_generated_memory_ids": ids})
        return dataclasses.replace(spec, request=request)


__all__ = ["MemoryGenerationRequestPreparer"]
