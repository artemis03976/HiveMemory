---
title: 用户消息为空的一轮不开新话题
status: todo
owner: gateway
scope: new-topics-only-from-explicit-user-requests
code_paths:
  - src/hivememory/gateway/workflow/topology.py
  - src/hivememory/patchouli/services/perception.py
  - integrations/hivememory/connector/
related_docs:
  - docs/gateway/analysis.md
  - docs/system/import-bus.md
  - docs/architecture/short-term-memory.md
  - docs/plans/topic-routing-and-naming.md
last_reviewed: 2026-12-01
---

# 用户消息为空的一轮不开新话题

一个新话题只能由明确的用户请求开启。用户消息为空的一轮不是用户请求，不应该新建话题。

## 问题与证据（2026-12-01）

用户消息为空的一轮，是外部 harness 中被后台通知、子 Agent 交回、另一个会话发来的消息唤醒的续作。这样的一轮不调用话题路由，按规则续接本会话上一轮所在的话题；会话的第一轮，或者上一轮的话题已经不在话题池中时，规则新建一个话题，标题是默认的“新建话题”，摘要为空（[Gateway 分析](../gateway/analysis.md)第 3 节）。

- **日常实例**（2026-11-12～11-29 的运行时事件，逐轮核对）：空消息规则新建了 24 个无标题话题，其中 19 个在会话的第一轮，5 个是因为上一轮的话题已经被当时的空闲退役移出话题池；空闲只沉淀、不退役之后，后一种不再发生。
- **离线回放**（2026-11-21～11-24 的 373 轮，现行路由从空的话题池逐轮跑，只按容量退役）：每条轨迹 4 个无标题话题，全部来自第一轮就是空消息的会话，即被另一个会话发起的会话与由后台通知开头的会话。这些会话后来有了非空的用户消息、由路由判断时，8 轮中只有 0～1 轮回到它们自己的话题。

## 影响

- 会话从第一轮起落在一个没有描述的话题上。之后的非空轮次由路由判断时认不出它，去了别处或另建话题，同一件工作被拆进几个话题。
- 没有名字的话题占着话题池的一个位置，直到被挤出。

## 待决定

用户消息为空的一轮，在没有可以续接的话题时落在哪里。

## 完成条件

- 用户消息为空的一轮不再新建话题；没有可以续接的话题时，按选定的去处处理；
- 规则在决定话题的那一层有测试覆盖；
- Gateway 分析、Import Bus 与短期记忆的文档写明：新话题只由明确的用户请求开启。

## 与话题路由计划的关系

[话题路由：选择与命名分开](../plans/topic-routing-and-naming.md)让 Patchouli 在话题收到第一轮交互之后为它命名。这条 Todo 完成之前，空消息规则建立的话题仍按那份计划命名：命名之前摘要为空，第一轮交互应用之后由 Patchouli 读回复写出标题与摘要。
