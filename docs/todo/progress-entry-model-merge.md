---
title: 进展条目与旧话题快照的坐标
status: todo
owner: patchouli
scope: progress-entry-and-legacy-topic-snapshot-consumers
code_paths:
  - src/hivememory/core/models/topic.py
  - src/hivememory/memory_library/short_term/models.py
  - src/hivememory/gateway/context.py
  - src/hivememory/engines/gateway/topic_router.py
related_docs:
  - docs/architecture/data-model.md
  - docs/ideas/memory-read-side.md
last_reviewed: 2027-01-01
---

# 进展条目与旧话题快照的坐标

## 问题与影响

冻结原型 `18154947` 已记录这项差异。[进展库](../patchouli/memory-library.md#短期进展)交付的 [ProgressEntry](../../src/hivememory/memory_library/short_term/models.py) 有条目编号、首末位置、首末交互标识和末事件序号。[旧话题模型](../../src/hivememory/core/models/topic.py)中的 `TopicProgressEntry` 使用前缀长度等旧字段，`TopicData` 与 `TopicSnapshot` 仍携带整份进展。[Gateway](../../src/hivememory/gateway/context.py) 仍引用旧模型。当前话题库没有维护另一份进展。

例如目录只有两条，分别覆盖 1～8 与 9～14。若本批只复核到第 13 轮，把 13 当作条目编号上限会把两条进展都选进来，第二条已经包含第 14 轮。若为了复用旧馆长而把当前条目重新装回整题快照，既可能混入第 14 轮，也会让只需要末条的读者取得全部历史。

## 完成条件

- 核对路由、概况、详情和生成材料各自实际消费的字段。由进展库提供同一份条目事实，在消费边界按需投影。保留包分层，Core 不导入存储实现。
- 用上例核对末条、连续目录、跨界排除与回查原事件。缺少进展库、没有条目和读取故障有不同结果。
- 清点旧类型的调用方和测试，无消费者的模型可退役。有兼容需求时明确投影范围和失去的信息，不能再产生一份独立演化的进展。
