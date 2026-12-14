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
  - src/hivememory/patchouli/control/memory_generation/coordinator.py
  - src/hivememory/patchouli/control/memory_generation/controller.py
  - src/hivememory/memory_library/short_term/store.py
last_reviewed: 2026-12-13
---

# 短期向中期的有序沉淀

**同一话题中，准备沉淀到第 N 轮，就先让短期进展覆盖到第 N 轮，再冻结这次中期生成所用的材料。** 这个顺序约束同一批交互向上交接，前台仍可继续工作，其他话题也能独立推进。

## 今天会发生什么

[话题扫描](../../src/hivememory/patchouli/services/perception.py)启动写进展的后台任务后，直接判断是否沉淀。即使写进展的阈值更低，一次大交互也能同时触发两者。日常实例中有个话题在 13:49:38 已捕获 13 轮原文，唯一一条覆盖这 13 轮的进展到 13:49:54 才写成。馆长这次拿不到那条目录，后来写成也不会改变已冻结的输入。

[进展写入](../architecture/short-term-memory.md#43-写进展记录)失败后通常要等新交互才再试。[沉淀](../architecture/short-term-memory.md#45-沉淀)另有自己的进度，生成失败或取消也能推进完成位置。只看任务是否结束，无法判断这批材料是否已成功整理。

## 一次交接怎样算完成

假设准备沉淀前 10 轮，进展只写到了第 8 轮。

1. 先确定这次处理到第 10 轮。第 9～10 轮需要的进展正在写，就等它成功追加。还没有开始写，就先补齐。已覆盖的部分不重写。
2. 等待期间第 11、12 轮仍可进入话题。本次只使用截至第 10 轮的原文和对应进展，不能借一条已经混入第 11、12 轮内容的摘要来解释前 10 轮。后到的交互留给下一批。
3. 短期整理完成后再把这批材料交给中期。馆长可以按目录回读原文，一次性生成仍按自己的方式取材。后续沉淀按话题内的顺序处理，不能因为后一批覆盖得更远就跳过前一批。

空闲、积量、手动沉淀和池满退役都要遵循相同的交接次序。重复扫描不能重复派发仍在处理的范围。[退役](../architecture/short-term-memory.md#46-退役与删除)与[重启恢复](../architecture/short-term-memory.md#7-保存与重启)需要分清进展写到哪里、哪些材料还在处理、哪些已有结果，避免漏掉未完成的工作。

验证时让进展写入晚于沉淀触发，在它完成前检查中期没有收到这批材料，完成后再核对实际收到的目录和原文范围。还要核对池满时为其他话题腾出位置的过程，避免新交互在提交时等待旧话题的模型调用。

中期成功处理后可能没有值得写入的知识。这个结果要与失败、取消及明确放弃区分。未来若向长期沉淀，也应等所依赖的中期处理完成。本次只处理被动沉淀的次序，不改变主动 WRITE、UPDATE 的派发时机，不决定历史存储形态，也不实现长期层。背景见[三层记忆的向上沉淀](../ideas/memory-three-tier-architecture.md#41-向上短--中-与-中--长的同构代谢)和[资料交接与冻结](../ideas/PatchouliPageFoldingRawEvidenceDesign.md#52-从-topic-资料到-artifact)。

## 阻塞问题

### progress-before-settlement：进展写不成时，待沉淀的范围怎样恢复或结束

话题可能再也收不到新交互。保留材料等待下一次显式重试，可以控制模型费用，但需要明确池满和关闭时谁继续持有它。允许后台有限重试能减少人工介入，也要明确停止条件和耗尽后的处置。若用户明确放弃，需让未完成的范围可辨认，不能当作成功或无产出。未配置进展写作者时，一次性生成原本仍可运行，也需决定这种配置如何满足交接约束。
