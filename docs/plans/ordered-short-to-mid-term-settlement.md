---
title: 短期向中期的有序沉淀
status: draft
owner: patchouli
scope: ordered-short-to-mid-term-settlement
code_paths:
  - src/hivememory/patchouli/services/perception.py
  - src/hivememory/patchouli/services/topic_maintenance.py
  - src/hivememory/patchouli/services/topic_lifecycle.py
  - src/hivememory/engines/perception/models.py
  - src/hivememory/patchouli/control/memory_generation/queue.py
  - src/hivememory/patchouli/control/memory_generation/coordinator.py
  - src/hivememory/patchouli/control/memory_generation/controller.py
  - src/hivememory/memory_library/short_term/store.py
last_reviewed: 2026-12-17
---

# 短期向中期的有序沉淀

**同一话题中，准备沉淀到第 N 轮，就先取得恰好止于第 N 轮的连续进展，再冻结这次中期生成所用的材料。** 这个顺序约束同一批交互向上交接，前台仍可继续工作，其他话题也能独立推进。

## 今天会发生什么

开发线上的[话题系统](../patchouli/README.md#34-话题时间线上的交互归属与话题池)独立接收交互，进展写作和中期生成没有装配。旧[话题扫描](../../src/hivememory/patchouli/services/perception.py)启动写进展的后台任务后，直接判断是否沉淀。即使写进展的阈值更低，一次大交互也能同时触发两者。日常实例中有个话题在 13:49:38 已捕获 13 轮原文，唯一一条覆盖这 13 轮的进展到 13:49:54 才写成。馆长这次拿不到那条目录，后来写成也不会改变已冻结的输入。

[进展写入](../architecture/short-term-memory.md#43-写进展记录)失败后通常要等新交互才再试。旧[生成队列](../../src/hivememory/patchouli/control/memory_generation/queue.py)能让同一话题的多次沉淀依次执行，[生成控制器](../../src/hivememory/patchouli/control/memory_generation/controller.py)在沉淀失败或用户取消后也会记下沉淀进度。队列顺序和任务终态都不能证明对应进展已经写成。

## 一次交接怎样算完成

假设评测 A 准备沉淀到第 13 轮，进展只写到了第 8 轮。自动维护在排队时可以合并新增材料，但一旦承诺交付截至第 13 轮的进展，就必须保住这条边界。

候选做法是经 Patchouli 局部总线向短期记忆请求“交付 A 截至第 13 轮的进展”。短期记忆负责复用已有结果、安排补写并返回结果或明确的缺口。调用方不取队列中的任务标识，不轮询执行状态。等待期间不占用中期生成名额。

| 短期收到请求时 | 怎样处理 |
|---|---|
| 已有一条进展恰好止于 13，之后还有别的条目 | 返回截至该条的连续目录，后面的条目不进入本批 |
| 第 9～13 轮正在写 | 等这次追加成功，重复请求共用结果。若在途范围只到 11，成功后再补第 12～13 轮 |
| A 还在等待，或尚未达到自动触发条件 | 先约定截止位置并请求补齐。即使第 14、15 轮随后到达，也留给下一批 |
| 第 9～15 轮已一起开始写或已经写成，目录中没有止于 13 的条目 | 明确报告原截止位置无法满足。不能把写到 15 当作已经取得截至 13 的目录，也不能裁剪摘要冒充旧进展 |
| 补写失败或取消 | 保留尚未完成的范围，不以任务结束放行沉淀。恢复或结束方式见阻塞问题 |

短期确认交付前要能守住截止位置。若请求到达前已经跨过该位置，是否按新的范围另行发起沉淀由发起方判断，不静默扩大原请求。只有取得对应目录后，才冻结中期可用的材料并交给生成。馆长可以按目录回读原文，一次性生成仍按自己的方式取材。后续沉淀按话题内的顺序处理，不能因为后一批覆盖得更远就跳过前一批。

停顿、积量和手动要求沉淀都遵循相同的次序。话题池换出不触发沉淀，也不解除已约定的交接。验证时让进展晚于沉淀触发，等待期间追加第 14、15 轮并换出 A。核对其他话题照常接收、本批只补写一次、交付前没有冻结中期输入、交付后目录和原文都止于 13。另核对已跨过截止位置、补写失败和重启后仍有未完成交接的情况。

中期成功处理后可能没有值得写入的知识。这个结果要与失败、取消及明确放弃区分。未来若向长期沉淀，也应等所依赖的中期处理完成。本次只处理被动沉淀的次序，不改变主动 WRITE、UPDATE 的派发时机，不决定历史存储形态，也不实现长期层。背景见[三层记忆的向上沉淀](../ideas/memory-three-tier-architecture.md#41-向上短--中-与-中--长的同构代谢)和[资料交接与冻结](../ideas/PatchouliPageFoldingRawEvidenceDesign.md#52-从-topic-资料到-artifact)。

## 阻塞问题

### progress-before-settlement：进展写不成时，待沉淀的范围怎样恢复或结束

话题可能再也收不到新交互。保留材料等待下一次显式重试，可以控制模型费用，但需要明确换出和重启后谁继续保留已约定的截止位置。允许后台有限重试能减少人工介入，也要明确停止条件和耗尽后的处置。若用户明确放弃，需让未完成的范围可辨认，不能当作成功或无产出。未配置进展写作者时，一次性生成原本仍可运行，也需决定这种配置如何满足交接约束。
