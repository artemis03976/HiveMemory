---
title: 中期记忆重新接入时复核通用工作队列的职责
status: todo
owner:
  - system
  - patchouli
scope: work-queue-runtime-responsibilities
code_paths:
  - src/hivememory/components/work_queue/
  - src/hivememory/infrastructure/work_queue/in_memory_store.py
  - src/hivememory/patchouli/control/memory_generation/queue.py
  - src/hivememory/patchouli/control/memory_generation/controller.py
  - src/hivememory/patchouli/short_term/runtime.py
related_docs:
  - docs/components/runtime-and-bus.md
  - docs/patchouli/generation.md
  - docs/todo/work-queue-runtime-lane-topology.md
last_reviewed: 2026-12-19
---

# 中期记忆重新接入时复核通用工作队列的职责

## 问题与证据

[v0.6.1 的历史方案](../archive/plans/v0.6.1-local-work-queue-runtime.md#1-背景)希望交互提交与记忆生成共享执行机制。现在交互直接写入话题时间线。[中期生成队列](../../src/hivememory/patchouli/control/memory_generation/queue.py)是保留的唯一业务使用方，开发线尚未装配。中期记忆重新接入时，需要结合实际任务重新判断，哪些能力值得留在通用层，哪些只服务于记忆生成。

现有 [WorkQueueRuntime](../../src/hivememory/components/work_queue/runtime.py) 同时承担并发控制、唤醒、延迟重试与取消，也要求每项工作具备独立身份、版本化载荷和执行记录。短期进展的整批接纳与同题顺序依赖揭示了两处差异。

- [内存工作存储](../../src/hivememory/infrastructure/work_queue/in_memory_store.py)逐项检查容量。只剩一个名额时连续提交两项，第一项可以成功，第二项会被拒绝。短期要求同一批全部接纳或全部拒绝。
- 开启同键排序后，A1 等待重试时 A2 不能越过它，B1 可以执行。A1 进入失败或死信终态后，A2 可被取走。短期进展要求先确认 A1 写成，自动重试耗尽后仍要保住这个依赖。

## 影响范围

直接复用整套运行时，短期可能还要在队列外维护接纳范围与失败阻塞。完全分开实现，又可能重复维护消费者、等待与关闭逻辑。中期还要保留[任务查询、取消、提交副作用与恢复](../patchouli/generation.md#6-后台任务与终态)的业务承诺。

## 完成条件

- 按接入时实际存在的短期和中期任务，对照接纳单位、执行顺序、失败后能否继续、取消与关闭、结果查询和恢复要求，说明各项状态的唯一所有者。
- 根据真实复用点决定保留现有通用队列、只共享部分执行机制，或将完整任务管理收归中期生成。记录取舍，以及既有行为由谁保证。若需要跨模块改造，另行提取计划。

## 追踪

在[中期生成重新接入](../ideas/memory-write-side.md#41-中期生成的重新接入)时复核，不阻塞短期进展生成。单个运行时是否管理多条 lane 仍由[多 lane 拓扑技术债](./work-queue-runtime-lane-topology.md)跟踪。
