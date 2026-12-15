---
title: 生成任务的持久化与恢复
status: draft
owner: patchouli
scope: memory-generation-task-recovery
depends_on:
  - docs/plans/memory-generation-task-material.md
code_paths:
  - src/hivememory/patchouli/control/memory_generation/controller.py
  - src/hivememory/patchouli/control/memory_generation/saved_work.py
  - src/hivememory/patchouli/control/memory_generation/queue.py
  - src/hivememory/patchouli/services/topic_working_set.py
  - src/hivememory/patchouli/services/topic_lifecycle.py
  - src/hivememory/patchouli/services/memory_generation.py
  - tests/integration/patchouli/test_memory_generation_pipeline.py
last_reviewed: 2026-12-14
---

# 生成任务的持久化与恢复

**重启后，Patchouli 能分清哪些生成任务已经接纳、哪些已经提交、哪些仍需按原范围继续。** 仅凭话题收到的交互和上次完成的位置，无法还原每次交给生成队列的工作。

[正常关闭时](../patchouli/generation.md#62-提交阶段关闭时保存与启动时继续)，控制器等已开始的提交完成，保存尚未提交的 WRITE、UPDATE 和 MERGE。未完成的 SETTLE 由话题扫描或[退役话题的恢复](../../src/hivememory/patchouli/services/topic_lifecycle.py)重新发起。[在途位置](../../src/hivememory/patchouli/services/topic_working_set.py)只在进程内记下最远的一轮。[保存文件](../../src/hivememory/patchouli/control/memory_generation/saved_work.py)先删除再逐项接纳，恢复途中崩溃还可能丢失工作。

## 两次交接怎样恢复

话题前 8 轮已经沉淀。生成队列先后接纳两次沉淀，分别覆盖前 10 轮和前 12 轮。第 9～10 轮的进展在两次接纳之间才写成。用户在第 15 轮丢弃话题，随后正常关闭后端，此时两项任务都还没开始提交。

重启后先处理到第 10 轮的任务，再处理到第 12 轮的任务。只有后一次能读到那条进展。第 13～15 轮保留原文，不能借恢复的机会送去生成。即使保存两个结束轮号，也不足以知道每次可用的进展目录。

**候选做法**。生成侧逐项保存已接纳工作的身份、顺序、材料引用和处理结果。恢复时先核对原任务和已经提交的结果，再结合话题的离池原因与沉淀完成位置，判断哪些交互仍待交接，避免恢复和话题扫描各发起一次沉淀。

## 验证与边界

- 在[生成流水线](../../tests/integration/patchouli/test_memory_generation_pipeline.py)中按上例关闭并重启，再分别验证活跃话题和正常退役话题。区分等待执行、提交前中断、已经提交以及明确取消或失败。已结束的工作不能仅因重启而再做一遍。
- 验证主动写入恢复后仍结算到[原写入意图](../workspace/read-view-and-write-intents.md#31-写盘读回与保留期)，合并不会重复写回。材料缺失或提交结果无法确认时要能查明原因，不能扩大取材范围或盲目重跑。

本次只处理生成队列已经接纳的工作。交接前是否等待进展写成、交互提交队列的持久化、模型调用中途续跑和通用工作队列存储均不在范围内。其他状态的恢复见[持久化与故障恢复治理](../governance/reliability/durability-and-recovery.md)。

## 阻塞问题

### generation-task-durability：生成任务的恢复承诺是否覆盖进程崩溃

只保证正常关闭并成功保存后的恢复，可以沿用现有关闭流程，进程异常退出仍可能丢失已接纳的工作。若要求接纳后即使进程崩溃也能恢复，就要在确认接纳前持久化任务，并验证恢复中再次中断、记忆已提交但沉淀进度尚未写下等情况。主动写入还需与 Workspace 核对[写入意图的保存边界](../workspace/read-view-and-write-intents.md#6-已知限制)。两种选择下，主动写入的 ACK 都不表示正式记忆已经提交。
