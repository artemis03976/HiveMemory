---
title: ADR-0005 资源身份与生命周期
status: accepted
owner: project
scope: resource-identity-and-lifecycle
decided_at: 2026-12-26
last_reviewed: 2026-12-26
---

# ADR-0005：资源身份与生命周期

## Context

[v0.7.0 版本重构前](../../archive/plans/v0.7.0-a2-pre-memory-version-and-lifecycle.md#1-问题与当前证据)，一次引用也会重置记忆的更新时间，仅凭这个时间看不出正文何时改过。提交 `a37ca361` 将内容修订和使用状态分开。

## Rationale

假设上次实验采用了 30 秒的超时阈值，之后团队把它改为 60 秒。下次运行要找到修订后的设置，复盘上次实验却要知道当时采用的值。稳定标识让两次查找指向同一项设置，版本区分两份正文，使用记录把实验与实际采用的那一版联系起来。

别名只在查找范围内有意义。若两份实验记录都写着 `timeout`，离开各自的 Workspace 就分不清它们引用的是否为同一项设置。让正式标识在实例内唯一，来源记录就能稳定地指明对象。知道标识仍须核对归属和访问权限。

## Decision

**以独立管理的对象界定资源。** 记忆、话题、来源资料等可以在不同任务中被反复使用。使用它们的 Agent、会话或任务结束，不决定这些资产何时消失。资源也可以有较短的寿命，例如附件工作集中的资产随存储实例清理。队列项或跟踪记录即使带有标识，也不会因此成为这套资源模型的管理对象。

同一实例的两个 Workspace 可以各有一条名为 `timeout` 的记忆，但它们有不同的记忆标识。Workspace 限定别名的查找范围，也用于核对[资源归属](./0006-resource-ownership-and-workspace.md)。它不会让同一个正式标识代表两条记忆。

**区分资源、内容修订和使用记录。** 修订同一条设置，保留记忆身份，推进内容版本。一次读取、评分或可见范围的变化不会产生新版正文。需要复盘时，记录实际采用的版本。基于这次实验另行形成一份独立维护的排障手册，则给它自己的身份，保留与原资料的来源关系。

**用领域事实建立资源之间的关系。** 话题可以在第一轮交互写入前建立，也可以接收其他交互。话题和交互各有身份，不从交互标识派生话题标识。建题只证明话题存在。要认定一轮已写入哪个话题，以时间线实际收下的记录为准。

## Alternatives

**每次修订都另建一条记忆。** 旧引用可以直接指回原文，但查询方还得判断多条记忆中哪条接替了哪条。对于持续维护的同一项设置，保留身份即可延续原有引用。

**所有引用都指向最新内容。** 日常查找无需指定版本，复盘时却可能误用新阈值。下面以记录实验依据为例。

```python
# 反例  无法区分改动前后的阈值
source = MemoryInputRef(memory_id=str(memory.id), used_as="citation")

# 正例  在使用时记录内容版本
source = MemoryInputRef(
    memory_id=str(memory.id), version=memory.meta.version, used_as="citation"
)
```

**从交互标识派生话题标识。** 提交 `4205f38a` 采用了这个做法。建题后、写入前中断，用同一轮交互重试新开就能找回原话题。但这把一次建题请求的重试方式写进了话题身份。假如甲触发建题，乙先写入，甲最后放弃，话题要和乙的记录一起保留，甲却从未成为它的成员。话题能独立存在，认定交互归属也只需要实际写入的记录。

## Consequences

引用某一版与保留那一版是两项不同的承诺。需要重现旧内容时，还要能取到相应的版本记录或当时的快照。

独立建题允许出现空话题。已写成的交互重交时可以认出原记录。这项保证不延伸到重启后找回尚未写入这一轮的空话题。

## Status

Accepted（2026-12-26）。适用于核心资源的身份和关联，不规定各类资料的保留期限或各层记忆的存储格式。

**实现偏差。** 当前 [`TopicStore.append_to_new_topic`](../../../src/hivememory/memory_library/topics/store.py) 仍从交互标识派生话题标识。该行为与本决定冲突，不应沿用。

## Related documents

- [持久化资产与临时上下文](../../VISION.md#31-持久化资产与临时上下文)
- [记忆与内容版本](../../../src/hivememory/core/models/memory.py)、[来源引用与版本记录](../../../src/hivememory/core/models/artifact.py)
- [话题与时间线记录](../../../src/hivememory/memory_library/topics/models.py)、[交互原文](../../../src/hivememory/core/models/interaction.py)
- [当前建题方式与本决定的差异](../../patchouli/memory-library.md#16-话题库每个话题一份完整的原文)
- [标识与引用的工程规范](../../governance/data-model/identifiers.md)
