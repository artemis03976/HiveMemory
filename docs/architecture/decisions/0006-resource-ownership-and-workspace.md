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

两个 Agent 在同一个 Workspace 里共同完成一次实验。甲发起写入，结论包含乙的工作。后来用户把可读取这条记忆的 Agent 限定为乙。若把记忆归给能读它的 Agent，一次权限调整就会变成一次资产转移。

## Decision

**Workspace 是资源归属域。** 用户拥有 Workspace，记忆、话题、来源资料（Artifact）和会话各自归属于唯一的 Workspace。创建时根据操作的目标 Workspace 确定归属。即使最初的执行者已经离开，后续读取、加工和交接仍沿用该资源的归属。

在实验的例子中，甲发起写入，甲和乙贡献内容，读取策略指定乙。这些事实都不能决定记忆归哪个 Workspace。Patchouli 对正式记忆负有管护责任，记忆仍归实验所在的 Workspace。

**Agent 以使用者身份进入 Workspace。** Agent 在实例内全局定义。图纸（Agent Profile）即使由同一座书库持久保存，仍按 Agent 管理。存放位置和是否持久化都不足以判定一项数据属于 Workspace。

## Consequences

更换执行者、补充来源记录或调整可见范围都不改变资源归属。即使同一用户拥有两个 Workspace，向其中一个公开记忆也不会让另一个获得它。

共用存储时，单凭记录标识找到数据还不够，交付前仍要核对归属。归属可以从确定的关系取得。例如话题库只在话题上保留归属，时间线上的交互经所在话题确定归属。另一个 Workspace 重交同一轮时，不能向它返回原记录，也不能当作新的一轮再收一次。

## Alternatives

**把记忆归给写入者。** 同一份实验结论由甲提交就归甲，由乙提交就归乙。若由系统从交互中提取，还会把共同成果归给系统。

下面只判断一条记忆是否属于操作目标，读取权限另行判断。

```python
# 反例  乙接手实验后，甲发起写入的记忆被排除在外
in_workspace = memory.meta.provenance.source_agent_id == actor.agent_id

# 正例  甲和乙面对同一份实验记录
in_workspace = memory_belongs_to_workspace(memory, target_workspace)
```

## Status

Accepted（2026-12-26）。

## Related documents

- [资源归属与寻址](../../workspace/identity-and-authorization.md#5-资源归属与寻址)
- [记忆元数据](../../../src/hivememory/core/models/memory.py)与[归属判断](../../../src/hivememory/core/memory_access.py)
- [话题与交互的跨 Workspace 隔离测试](../../../tests/unit/memory_library/topics/test_store.py)
- [ADR-0004　记忆库的管护权与书库的独立运行](./0004-memory-library-custody-criteria-and-independence-contract.md)
- [ADR-0005　资源身份与生命周期](./0005-resource-identity-and-lifecycle.md)
