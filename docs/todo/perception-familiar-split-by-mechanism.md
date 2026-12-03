---
title: PerceptionFamiliar 按机制拆分
status: todo
owner: patchouli
scope: split-perception-familiar-by-mechanism
code_paths:
  - src/hivememory/patchouli/services/perception.py
  - tests/integration/patchouli/test_perception.py
related_docs:
  - docs/architecture/short-term-memory.md
  - docs/patchouli/perception.md
last_reviewed: 2026-12-03
---

# PerceptionFamiliar 按机制拆分

## 影响范围

Patchouli 的感知：`PerceptionFamiliar`（`patchouli/services/perception.py`）、它的装配，以及 `tests/integration/patchouli/test_perception.py`。

## 现象与证据（2026-11-30）

- 话题的全部机制都在一个类里：接收与建立话题，沉淀、退役、为新话题腾位置与删除，写进展记录、命名与话题扫描，启动时读回，记下本话题生成的记忆与写回的折叠，以及写进展记录与命名的执行（每个话题至多一件在做、结束时发事件、关闭时取消）。折叠只在一次性生成沉淀时由生成任务请感知进行（[短期记忆](../architecture/short-term-memory.md#44-折叠)第 4.4 节）：感知请引擎写摘要，再写回折叠记录，这一项不在话题的维护里。2026-12-03 时共 32 个方法，文件 1,028 行，其中模块开头的触发表说明 177 行；测试文件 1,704 行。
- 话题的维护离开交互提交队列之后，维护的执行（约 80 行）落进了这个类。它管理后台任务的生命周期，与其余对话题状态的操作性质不同。

## 影响

读一种机制要在整个类里找它的触发规则与代码；每新增一种话题的维护（例如已经加入的[话题命名](../architecture/short-term-memory.md)第 4.7 节），这个类都会继续变大。

## 完成条件

- 按机制拆开，例如：接收与建立话题；话题的生命周期（沉淀、退役、为新话题腾位置、删除）；话题的整理（写进展记录、命名与它们的执行）。每一部分的触发规则与它的代码放在一起，模块开头的触发表随之拆开。
- 拆分之前先定下各部分怎样共用话题的存储、占用与驻留记录，不引入只转发一次的门面。
- 较小的先行做法：只把维护的执行（开始一件、同一话题至多一件、发事件、关闭时取消）移进单独的类，感知保留两个触发点与写进展记录、命名这两个操作；约 80 行离开感知。
- 测试随归属迁移，按拆出的部分组织，不在原文件留下重复的用例。
