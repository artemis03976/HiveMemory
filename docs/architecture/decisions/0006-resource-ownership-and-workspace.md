---
title: ADR-0006 资源归属与 Workspace
status: accepted
owner: project
scope: resource-ownership-and-workspace
decided_at: 2026-12-26
last_reviewed: 2026-12-26
---

# ADR-0006：资源归属与 Workspace

## Context

[AE2 的子网类比](../../ideas/ae2-hivememory-architecture-analogy.md#23-子网作为封装与能力边界)给出了一个出发点。接入网络的设备可以更换，网络里的资源仍留在原处。对应到 HiveMemory，执行任务的 Agent 可以更换，积累的知识仍有稳定的归属。这个类比启发了资源与使用者的划分，不能据此推定跨 Workspace 的访问规则。

早期 Workspace 实现（`e22ff916`）已经按 Workspace 隔离话题和来源资料，并在记忆模型中分别表达所属 Workspace 与域内读取策略。后来 Agent 图纸从中期记忆库移出，改为全局管理（`65b79c2e`）。两类资料都能持久保存，归属范围却不同。

## Rationale

选择归属域要同时保住两种关系。同一项工作可以换人接手，同一位用户也可以把互不相干的工作分开。前者要求资料的归属比某一次执行更稳定，后者要求归属比用户身份更具体。

设想甲和乙共同完成实验。甲发起写入，乙提供数据，后来用户只允许乙读取结论。变化的是参与者或读者，实验仍在原来的工作范围内。反过来，甲在另一个 Workspace 做实验，即使用户、Agent 和存储位置都相同，也不应自动取得前一项工作的资料。决定两次操作是否面对同一组资源，靠的是操作所指向的 Workspace。

## Decision

**Workspace 是资源归属域。** 用户拥有 Workspace，记忆、话题、来源资料（Artifact）和会话各自归属于唯一的 Workspace。创建时根据操作的目标 Workspace 确定归属。即使最初的执行者已经离开，后续读取、加工和交接仍沿用该资源的归属。

来源记录保留参与和贡献事实，可见性策略限定谁能读，管护职责决定谁维护正式内容。这三者的调整都不转移资源归属。

**Agent 以使用者身份进入 Workspace。** Agent 在实例内全局定义。图纸（Agent Profile）即使由同一座书库持久保存，仍按 Agent 管理。存放位置和是否持久化都不足以判定一项数据属于 Workspace。

## Alternatives

**只按用户归属。** 这足以让多位 Agent 共享资料。要隔离同一用户的两项工作，还得给记忆、话题和会话分别补上共同的分组条件。Workspace 把这个条件直接表达为资源归属。

**一座书库对应一个归属域。** 物理分库便于隔离存储，但会把共用存储或更换介质变成归属问题，也无法解释书库之外的会话和库内资料为何属于同一工作范围。

**把记忆归给写入者。** 个人笔记可以这样组织。共同成果却会因甲或乙代为提交而改变归属，自动从交互中提取的记忆甚至会归给系统。

下面只判断一条记忆是否属于操作目标，读取权限另行判断。

```python
# 反例  乙接手实验后，甲发起写入的记忆被排除在外
in_workspace = memory.meta.provenance.source_agent_id == actor.agent_id

# 正例  甲和乙面对同一份实验记录
in_workspace = memory_belongs_to_workspace(memory, target_workspace)
```

## Consequences

同一用户、同一 Agent 在两个 Workspace 中可以面对不同的资料。即使记忆标为 `PUBLIC`，交付前也要核对归属。当前的[隔离测试](../../../tests/unit/core/test_memory_access.py)单独构造了第二个 Workspace，产品尚未提供 [Workspace 创建与切换入口](../../workspace/identity-and-authorization.md)。

归属可以从确定的关系取得。例如话题库只在话题上保留归属，时间线上的交互经所在话题确定归属。另一个 Workspace 重交同一轮时，不能向它返回原记录，也不能当作新的一轮再收一次。

## Status

Accepted（2026-12-26）。

## Related documents

- [资源归属与寻址](../../workspace/identity-and-authorization.md#5-资源归属与寻址)
- [记忆元数据](../../../src/hivememory/core/models/memory.py)与[归属判断](../../../src/hivememory/core/memory_access.py)
- [话题与交互的跨 Workspace 隔离测试](../../../tests/unit/memory_library/topics/test_store.py)
- [ADR-0004　记忆库的管护权与书库的独立运行](./0004-memory-library-custody-criteria-and-independence-contract.md)
- [ADR-0005　资源身份与生命周期](./0005-resource-identity-and-lifecycle.md)
