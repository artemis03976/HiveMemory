---
title: 话题系统：交互归属管理与话题池
status: draft
owner: patchouli
scope: topic-assignment-and-pool
code_paths:
  - src/hivememory/memory_library/topics/store.py
  - src/hivememory/patchouli/services/perception.py
  - src/hivememory/patchouli/services/topic_working_set.py
  - src/hivememory/patchouli/services/topic_lifecycle.py
  - src/hivememory/workspace/process/threads.py
  - src/hivememory/workspace/process/runner.py
  - src/hivememory/workspace/capability/root/topic.py
  - src/hivememory/workspace/capability/root/passive_routing.py
  - src/hivememory/system/services/import_bus/ingestor.py
last_reviewed: 2026-12-15
---

# 话题系统：交互归属管理与话题池

## 一轮工作还在进行，话题已经换出

会话甲在 10:00 开始一轮评测。Agent 调用 WRITE 时已经确定这一轮属于话题 A。随后用户在会话乙先后处理了 B～F，五个位置的话题池换出了 A。到 12:00，甲才交回评测结果。

**这轮结果应当追加到 A，池中仍是 B～F。** 如果用户又发起一轮，确认继续评测，A 才重新换入。即使短期记忆和中期生成都没有运行，话题系统也应当独立完成这件事。

## 现有机制缺在哪里

[独立时间线](../patchouli/memory-library.md#16-话题时间线独立保存的交互原文)已经能在给定话题后接收整轮，凭交互标识查回原文和位置。困难在于整轮交付之前，几个调用方已经需要同一个归属。

- [Controller 的主线程与子线程](../../src/hivememory/workspace/process/threads.py)共用进程里的派发话题。[Import Bus](../../src/hivememory/system/services/import_bus/ingestor.py)另记轮内已确定的话题。查询同一轮的归属时，调用方还要分辨该查轮内登记还是[已收下的交互](../../src/hivememory/workspace/capability/root/passive_routing.py)。
- [为一轮确定话题](../../src/hivememory/workspace/capability/root/topic.py)时已经有交互标识，但确认或建立话题时没有把它交给 Patchouli。[感知](../../src/hivememory/patchouli/services/perception.py)在提前确认和整轮写回时都会刷新访问，目标已经离池时又可能找不到它。
- [驻留记录](../../src/hivememory/patchouli/services/topic_working_set.py)还承担进展失败和在途沉淀的跟踪。[池满腾位](../../src/hivememory/patchouli/services/topic_lifecycle.py)可能要等生成队列接纳沉淀，无法单独换出 A 并继续接收它的结果。

## 让同一轮只确定一次归属

按[话题系统的分工](../ideas/topic-system.md#41-同一轮只确定一次归属)，Controller 复用 `process_id`，Import Bus 从来源身份与外部会话、轮次推导标识。两种入口都以 `interaction_id` 认出同一轮。Gateway 负责选择，Patchouli 的话题系统在所属 Workspace 内统一管理这一轮的归属。外部会话只需交付自身的交互信息，无须为路由跟踪话题。

1. **取得归属。** 已经确定的直接沿用。尚未确定时，同一轮的并发请求共用一次确定过程。确认已有话题或成功建立新话题，才取得具体的 `topic_id`。仅有“新开”的路由决定不会产生访问。确定失败可以重试，不留下错误归属或改变池中次序。
2. **更新注意范围。** 每轮首次确认成功时刷新一次访问。话题可以为空，确认时不预占时间线位置。池满换出只腾位，保留已确认的归属。换入换出不触发、等待或取消记忆加工。池容量按 Workspace 分开计算。候选做法是沿用五个位置和最近最少使用（LRU）替换，只保留近期话题的标识与访问次序。
3. **接收整轮。** 轮内已取得话题的，按原归属追加，即使目标已换出。外部 harness 此前没有写入、更新或读当前话题时，在回流时首次确认并刷新一次。成功追加才得到轮次位置与接收时间。重复取用、写回已确定的一轮、核对重交都不产生第二次访问。
4. **查询交互归属。** 给定获准访问的 Workspace 和 `interaction_id`，返回已确认的 `topic_id` 或未知。调用方无须分辨这一轮还在运行还是已经交付。查询不触发路由、不创建话题、不刷新访问时间，也不把已换出的话题换回。

## 怎样独立验证

在同一次运行中，使用独立时间线和可控的路由选择，分别验证轮内确定和轮末首次回流。用同一份评测材料做两组独立回放，固定其他会话的切换顺序，只改变甲首次确认归属的时刻。观察话题归属、池中次序和实际回读结果。

| 场景 | 应当看到的结果 |
|---|---|
| 两个线程同时为同一轮请求新话题 | 只建立一个话题。交付前可以取得相同的归属，时间线仍为空 |
| 首次确定失败，随后重试 | 失败时池中次序不变。重试成功后仅刷新一次访问 |
| A 被换出，甲在轮内再次取用 A，随后写回并重交 | 仍交到 A，只追加一轮。换出不等待记忆加工，写回和重交都不把 A 换回 |
| 甲直到轮末才首次出现 | 若此刻确认归入 A，A 在此刻进入近期范围，重交不再改变次序 |
| A 已换出，分别在甲写回前后查这一轮的归属 | 两次都返回 A，只有写回后才能按位置读到这一轮。两次查询都不使 A 换入 |
| 查询归属未知的交互 | 返回未知，不触发路由或创建话题，池中成员和次序不变 |
| 查询池中最久未访问的话题所含交互，再让新话题入池 | 查询不刷新访问。采用 LRU 时，原本最久未访问的话题仍会换出 |
| 为另一轮确认归属 A | A 重新换入，沿用原来的话题身份和时间线 |
| 另一个 Workspace 同时切换话题 | 两边的候选和容量互不影响，不能凭交互标识取得另一边的归属 |

## 范围

本次只验证运行时的交互归属管理与话题池。验证时直接给出路由选择。怎样识别会话上一轮、是否从历史补入候选、如何判断接续以及路由失败时怎样降级，均留给路由策略。

本次不设计持久化或跨重启恢复，不改原始交互存储契约。线上入口切换、旧日志迁移、记忆加工调度和轮内事件接收均不在范围内。现有入口用于核对两种调用方式及其约束。

## 阻塞问题

没有。
