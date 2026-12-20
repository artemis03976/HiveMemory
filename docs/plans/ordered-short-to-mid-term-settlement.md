---
title: 短期向中期的有序沉淀
status: draft
owner: patchouli
scope: ordered-short-to-mid-term-settlement
code_paths:
  - src/hivememory/engines/perception/models.py
  - src/hivememory/patchouli/control/memory_generation/queue.py
  - src/hivememory/patchouli/control/memory_generation/coordinator.py
  - src/hivememory/patchouli/control/memory_generation/controller.py
  - src/hivememory/memory_library/short_term/store.py
last_reviewed: 2026-12-19
---

# 短期向中期的有序沉淀

**中期要沉淀到第 N 轮，可以使用已有进展和目录未覆盖的原文。** 有序交接要处理的是本批确实依赖的短期任务何时完成。中期的截止位置本身不要求短期在第 N 轮生成一条进展。前台仍可继续工作，其他话题也能独立推进。

## 今天会发生什么

开发线上的[话题系统](../patchouli/README.md#34-话题时间线上的交互归属与话题池)独立接收交互，短期已能按指定范围写进展，中期生成没有装配。旧话题扫描（`patchouli/services/perception.py`，删除前最后版本见 `0d304b3f`）启动写进展的后台任务后，直接判断是否沉淀。即使写进展的阈值更低，一次大交互也能同时触发两者。日常实例中有个话题在 13:49:38 已捕获 13 轮原文，唯一一条覆盖这 13 轮的进展到 13:49:54 才写成。馆长这次拿不到那条目录，后来写成也不会改变已冻结的输入。

[馆长材料](../../src/hivememory/prompts/transcript/generation.py)允许目录为空，此时未整理部分可以包含全部交互。旧[生成队列](../../src/hivememory/patchouli/control/memory_generation/queue.py)能让同一话题的多次沉淀依次执行，[生成控制器](../../src/hivememory/patchouli/control/memory_generation/controller.py)在沉淀失败或用户取消后也会记下沉淀进度。队列顺序和任务终态都不能证明对应进展已经写成。

## 一次交接怎样算完成

评测 A 准备沉淀到第 13 轮，进展只写到了第 8 轮。候选做法是经 Patchouli 局部总线核对本批所需的目录和在途进展。调用方只等待确实依赖的结果，不轮询队列或占用中期生成名额。等待期间允许话题换出、继续接收第 14、15 轮，但不扩大本批。

| 交接时的情况 | 候选处理 |
|---|---|
| 已有一条进展恰好止于 13，之后还有别的条目 | 使用截至该条的连续目录，后来的条目不进入本批 |
| 本批依赖正在写的第 9～11 轮进展 | 等这项任务提交后使用目录，另交付第 12～13 轮原文，无须为尾段补写 |
| 没有依赖的在途进展，或短期未启用 | 使用范围内已有的进展和未覆盖的原文。没有目录时仍可交付原文 |
| 一条进展覆盖第 9～15 轮 | 不裁剪这条摘要冒充截至 13 的认识。沿用此前目录，按本批范围取第 9～13 轮原文 |
| 所依赖的写作失败或取消 | 不能把任务结束当成进展已经写成。恢复或结束方式见阻塞问题 |

馆长可以按目录回读原文，一次性生成仍按自己的方式取材。后续沉淀按话题内的顺序处理，不能因为后一批覆盖得更远就跳过前一批。验证时分别覆盖无须等待、正在等待、已跨过截止位置、写作失败及重启接续，检查手动要求沉淀不会额外触发短期整理。

中期成功处理后可能没有值得写入的知识。这个结果要与失败、取消及明确放弃区分。未来若向长期沉淀，也应等所依赖的中期处理完成。本次只处理被动沉淀的次序，不改变主动 WRITE、UPDATE 的派发时机，不决定历史存储形态，也不实现长期层。背景见[三层记忆的向上沉淀](../ideas/memory-three-tier-architecture.md#41-向上短--中-与-中--长的同构代谢)和[资料交接与冻结](../ideas/PatchouliPageFoldingRawEvidenceDesign.md#52-从-topic-资料到-artifact)。

## 阻塞问题

### progress-before-settlement：进展写不成时，待沉淀的范围怎样恢复或结束

仅讨论中期已经明确依赖某项短期写作、这项写作随后失败的情况。等待显式重试能控制费用，但话题可能再也没有新交互。有限次自动重试需要约定耗尽后的处置。改用未覆盖原文继续沉淀能避免长期等待，但会缺少这次原本要取得的进展。需明确何时允许这样交付，以及换出和重启后如何核对原约定。
