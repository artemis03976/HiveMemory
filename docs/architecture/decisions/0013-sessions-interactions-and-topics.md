---
title: ADR-0013 会话、交互与话题
status: accepted
owner: project
scope: sessions-interactions-and-topics
decided_at: 2026-12-26
last_reviewed: 2026-12-27
---

# ADR-0013：会话、交互与话题

## Context

[会话改造前](../../archive/plans/v0.7.0-conversation-session.md#1-背景和问题)，Alice 从路由命中的话题取得摘要和最近几轮，Gateway 也用话题历史理解当前请求。路由一变，前台上下文就跟着变。同一话题里夹着别的对话时，连“刚才那个”都可能指向另一个窗口里的内容。提交 `7bfdcc7b` 将两者所需的对话历史改由会话提供。

## Rationale

假设上午在会话甲定了评测方案，接着讨论出差。下午换到会话乙，补上评测结果。恢复甲时，最后谈的是出差。复盘评测时，方案和结果应该连起来读。两种顺序都值得保留，但不能用其中一种推断另一种。

[第五代架构的设计说明](../../ideas/fifth-generation-architecture.md#39-上下文与记忆材料分离)还指出两种用途对历史的处理要求不同。执行者可能为了腾出窗口而压缩上文，记忆加工却需要核实被省略的原话。反过来，整理某项工作的资料也不该改变用户回到原窗口时看到的顺序。让两边各自组织同一轮定稿的原文，才能分别决定怎样使用、保留多久。

一轮交互可能同时提到几件事。若每件事都追加一次，重交时就得区分已有记录和新增归属，后续加工也容易把同一次陈述算成多份依据。保留一个实际写入位置，其他讨论引用所需片段，就能同时表达归属和相关性。

## Decision

**会话保留前台对话的连续性。** 由管理该会话的一方决定怎样继续对话。HiveMemory 管理的会话由 Workspace 保存原文，执行单元可以提交压缩检查点。切换话题不切换会话，压缩、关闭或重新打开窗口也不改写书库已经接收的材料。

**交互保留来源方定稿的一轮。** 同一轮可以在会话里回放，也可以作为记忆材料交付。两边按同一交互标识核对这轮事件及其结局，可以各自保存原文。来源会话在外部时，书库同样可以接收带有来源会话和参与者的交互，无需创建一份本地会话来承载它。

**话题按讨论的承接关系组织已收下的交互。** 一个会话能推进多个话题，一个话题能跨会话延续。每一轮写成后只在一个话题占一个位置，按实际追加顺序排列。其他讨论可以引用它。已有的派发目标、会话内的序号和来源时间都不能代替写成的位置。

## Alternatives

**直接沿用会话分组。** 取一个会话就能按原顺序回放，省去逐轮判断归属。但出差讨论会混进评测。即使再按换题位置切成连续片段，仍无法把乙的结果接到甲的方案之后。以下用两个已建立的空话题和三轮封口交互说明两种顺序。

```python
assert plan.session_id == trip.session_id != result.session_id

# 反例  把同一会话中的出差讨论也交给评测话题
# topics.append_interaction(workspace, trip, evaluation)

# 正例  甲先后讨论两件事，乙接着甲的评测方案工作
plan_row, _ = topics.append_interaction(workspace, plan, evaluation)
trip_row, _ = topics.append_interaction(workspace, trip, travel)
result_row, _ = topics.append_interaction(workspace, result, evaluation)
assert (plan_row.position, trip_row.position, result_row.position) == (1, 1, 2)
```

**话题只保存指向会话原文的指针。** 这样能少存一份内容，代价是外部会话失联或本地会话删除时，书库也失去了已经接收的依据。

## Consequences

前台可以保留一轮回答，即使书库没有收下它。后台依据已交付的原文加工记忆，无须反查执行者的上下文。前台需要话题资料时可以显式取用。两边各自维护顺序，核对同一轮要凭交互身份，不能用两个列表的下标对齐。

## Status

Accepted（2026-12-26）。本决定区分三种记录，不规定话题路由算法、各层记忆的取材方式或会话压缩策略。当前分支可以独立验证会话和话题库，宿主尚未将两者接通。

## Related documents

- [会话资源](../../workspace/sessions.md)与[独立会话的上下文测试](../../../tests/integration/workspace/test_session_context.py)
- [交互原文](../../../src/hivememory/core/models/interaction.py)、[话题时间线](../../../src/hivememory/memory_library/topics/models.py)与[追加和重交测试](../../../tests/unit/memory_library/topics/test_store.py)
- [ADR-0005　资源身份与生命周期](./0005-resource-identity-and-lifecycle.md)与[ADR-0011　原生运行与外部接入](./0011-native-and-external-integration.md)
