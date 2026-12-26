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

上次实验采用了 30 秒的超时阈值，之后团队把它改为 60 秒。下次运行要找到修订后的设置，复盘上次实验却要知道当时采用的值。若每次改动都产生一条无关的新记忆，旧引用找不到修订后的决定。若只保留最新值，又会把 60 秒当作上次实验的依据。

## Decision

**以独立管理的对象界定资源。** 记忆、话题、来源资料等可以在不同任务中被反复使用。使用它们的 Agent、会话或任务结束，不决定这些资产何时消失。资源也可以有较短的寿命，例如附件工作集中的资产随存储实例清理。队列项或跟踪记录即使带有标识，也不会因此成为这套资源模型的管理对象。

同一实例的两个 Workspace 可以各有一条名为 `timeout` 的记忆，但它们有不同的记忆标识。Workspace 限定别名的查找范围，也用于核对[资源归属](./0006-resource-ownership-and-workspace.md)。它不会让同一个正式标识代表两条记忆。

**区分资源、内容修订和使用记录。** 修订同一条设置，保留记忆身份，推进内容版本。一次读取、评分或可见范围的变化不会产生新版正文。需要复盘时，记录实际采用的版本。基于这次实验另行形成一份独立维护的排障手册，则给它自己的身份，保留与原资料的来源关系。

**用领域事实建立资源之间的关系。** 话题可以在第一轮交互写入前建立，也可以接收其他交互。话题和交互各有身份，不从交互标识派生话题标识。建题只证明话题存在。要认定一轮已写入哪个话题，以时间线实际收下的记录为准。

## Consequences

一份记忆可以供多个执行者使用，提示词节选、检索摘要和读取副本都能指回同一项资产。引用某一版与保留那一版是两项不同的承诺。需要重现旧内容时，还要能取到相应的版本记录或当时的快照。

独立建题允许出现空话题。重交已经写成的交互可以认出原记录，不能据此承诺在重启后找回尚未写入这一轮的空话题。

## Alternatives

**复盘时按当前内容解释历史引用。** 下面两条引用都能指明哪一条记忆，只有后者还说明当时采用了哪一版。

```python
# 反例  无法区分改动前后的阈值
source = MemoryInputRef(memory_id=str(memory.id), used_as="citation")

# 正例  在使用时记录内容版本
source = MemoryInputRef(
    memory_id=str(memory.id), version=memory.meta.version, used_as="citation"
)
```

**由第一轮交互决定话题身份。** 甲先建题，乙先交付，甲后来放弃写回。话题和乙的记录都应保留，甲也不会仅因触发建题而占据时间线上的位置。

## Status

Accepted（2026-12-26）。适用于核心资源的身份和关联，不规定各类资料的保留期限或各层记忆的存储格式。

## Related documents

- [持久化资产与临时上下文](../../VISION.md#31-持久化资产与临时上下文)
- [记忆与内容版本](../../../src/hivememory/core/models/memory.py)、[来源引用与版本记录](../../../src/hivememory/core/models/artifact.py)
- [话题与时间线记录](../../../src/hivememory/memory_library/topics/models.py)、[交互原文](../../../src/hivememory/core/models/interaction.py)
- [当前建题方式与本决定的差异](../../patchouli/memory-library.md#16-话题库每个话题一份完整的原文)
- [标识与引用的工程规范](../../governance/data-model/identifiers.md)
