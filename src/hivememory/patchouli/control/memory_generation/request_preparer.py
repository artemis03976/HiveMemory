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

    每个任务不论来源都先经过这里，来源之间的差别都收在这一步：

    - 沉淀：按沉淀方式组装生成材料（一次性生成需要时先经 ``topic.fold`` 请感知折叠），再并入话题
      当前生成的记忆；
    - 主动写入（WRITE）：材料在接纳时已经构造，这里只并入话题当前生成的记忆；
    - 主动更新（UPDATE）与合并（MERGE）：原样通过。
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
        # 一次性沉淀是否折叠：组合根只在一次性生成且提取器开着时为真，馆长按目录读原文，提取器关闭
        # 时一次性生成不读材料，两者都不折叠。折叠本身是感知的能力，经 ``topic.fold`` 请求。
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

        - 按目录读取时（馆长结算），材料是全部交互，不带折叠摘要，请求保留进展记录：目录各项的
          轮次与段标签都按全部交互计，已经折叠的轮次也能读回原文；
        - 一次性生成时，材料是各次折叠的摘要加上最后一次折叠之后的原文。需要折叠时先经
          ``topic.fold`` 请感知折叠，材料按它交回的全部折叠记录组装：感知在执行时读话题当前的
          折叠记录（冻结之后同一话题前面的沉淀可能已经折过），最后一次折叠之后的原文超过折叠
          阈值时再为其中除保留的最近几轮之外的轮次写摘要、写回话题，写没写回这次生成都用它；
          不需要折叠（提取器关闭）时照样以冻结的记录构造材料。请求不带进展记录，否则引擎会按
          主动写入的背景渲染它。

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

        在执行时而不是接纳时读取，并放在准备的最后：同一话题先后派发的写入，前一条完成后，后一条
        执行时才能看到它。话题已经退役、日志还在时同样读得到；沉淀的请求另带着冻结材料时的那份，
        升级之前保存的沉淀的话题不在话题池里，只有这一份。生成 lane 只让同一话题的沉淀依次执行，
        写入不按话题排序：沉淀开始时仍在执行的同话题写入不在记录中，它与被动草稿之间照旧按查重
        处理。同一话题的沉淀按话题顺序键依次执行，前一次在自己的 handler 里记下生成的记忆之后才
        轮到后一次；退役话题的日志只在最后一次沉淀完成、没有未沉淀的交互时才删除，重启时随日志
        重放，所以随退役执行的最后一次沉淀一定读得到排在它前面的沉淀写下的记忆。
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
