---
title: 生成任务的材料引用与按需装配
status: draft
owner: patchouli
scope: memory-generation-task-material
depends_on:
  - docs/plans/topic-history-preservation.md
code_paths:
  - src/hivememory/engines/perception/models.py
  - src/hivememory/patchouli/control/memory_generation/models.py
  - src/hivememory/patchouli/control/memory_generation/coordinator.py
  - src/hivememory/patchouli/control/memory_generation/queue.py
  - src/hivememory/patchouli/control/memory_generation/request_preparer.py
  - src/hivememory/patchouli/services/memory_generation.py
last_reviewed: 2026-12-14
---

# 生成任务的材料引用与按需装配

**生成任务在接纳时固定取材范围，执行时再按引用装配材料。** 等待执行的任务只需保存这次要做的事和取得材料的依据。话题后来追加、退役或丢弃，都不能改写已接纳任务的取材范围。

[生成协调器](../../src/hivememory/patchouli/control/memory_generation/coordinator.py)构造的 [`MemoryGenerationTaskSpec`](../../src/hivememory/patchouli/control/memory_generation/models.py)在沉淀时携带全部交互，主动写入时同时携带最近几轮原文和已构造的上下文。

用 64 轮合成交互和五条进展验证[队列编解码](../../src/hivememory/patchouli/control/memory_generation/queue.py)，每轮回答为 1,024 个英文字母。SETTLE 载荷约 107 KiB，其中交互块约 105 KiB。只带最近五轮的 WRITE 载荷仍约 16 KiB。这里测量的是任务编码大小，[当前正常关闭时](../patchouli/generation.md#62-提交阶段关闭时保存与启动时继续)不保存 SETTLE。

## 接纳时固定什么，执行时再读什么

任务保留身份、归属、发起者、来源、话题、写入意图及本次操作需要的指令和附件关联。能从话题历史按范围取回的原文、进展、折叠正文和可据此重建的上下文不随任务重复保存。

| 材料 | 怎样确定 |
|---|---|
| 交互原文 | 接纳时固定起止位置。沉淀覆盖本批可用的全部交互。若主动写入选中第 8～12 轮，排队期间追加到第 15 轮也不能滑到第 11～15 轮 |
| 进展目录 | 单独固定接纳时已经写成的条目。后来补写的进展即使完全落在原文范围内，也不能补进旧任务 |
| 折叠 | 馆长按目录选读原文。一次性生成可在[准备请求](../../src/hivememory/patchouli/control/memory_generation/request_preparer.py)时沿用或新增折叠，只能覆盖已固定的交互。候选做法是同时记下实际采用的折叠记录，便于核对取材 |
| 本话题已生成的记忆、修订基础 | 沿用[执行时的读取](../patchouli/generation.md#42-本话题生成的记忆)。沉淀与 WRITE 能看到此前已完成的写入，UPDATE 按原指令读取[当前基础记忆](../../src/hivememory/patchouli/services/memory_generation.py) |

例如，接纳覆盖前 10 轮的沉淀时，进展只到第 8 轮。任务还在排队，第 9～10 轮的进展写成了。执行时若按原文末轮筛选最新目录，这条迟到的进展也会入选。单独固定接纳时的目录，才能准确重建当时的材料。

## 验证与边界

- 在相同配置与相同取材条件下，对照现有方式核对馆长可读的目录与原文、一次性生成的折叠与后续原文、主动写入的背景与段标签。排队后再追加交互、补写进展，按引用读回仍遵守原范围。
- 保持轮数和指令不变，增加每轮原文长度。新任务的编码大小不应随正文等量增长。核对任务经过队列编解码或重试后取材范围不变，旧版关闭时保存的任务仍可用自带材料执行。
- 主动写入时可能还没有已接收的交互，允许背景为空。已引用的材料缺失、越界、归属不符或校验失败时须明确报错，不能改取最新材料或按空背景继续。

本次保持主动写入的派发时机、取材策略和 ACK 语义，MERGE 不引入交互材料。不改变哪些任务会在关闭时保存、如何重启恢复，也不规定版本来源的存储格式。背景见[完整资料与一次性生成的材料](../ideas/PatchouliPageFoldingRawEvidenceDesign.md#4-完整资料与一次性生成的材料)。

## 阻塞问题

没有。
