---
title: ADR-0011 原生运行与外部接入
status: accepted
owner: project
scope: native-and-external-integration
decided_at: 2026-12-26
last_reviewed: 2026-12-26
---

# ADR-0011：原生运行与外部接入

## Context

外部编程工具先查阅了评测规范，几小时后交来整轮记录。记录里有当时的检索请求、工具结果和用户的后续决定。这时重新检索可能得到另一版规范。若为整理这份记录再运行一次 Alice，产生的回答和操作也从未在原会话发生。

## Decision

**区分谁驱动任务和谁提供记忆。** 原生对话由 HiveMemory 驱动，Alice 在任务进程中执行。以插件接入时，外部环境负责它的会话、执行与停止。即使完全不用 Alice，也应能独立使用记忆能力、交回已经发生的交互。知道某个外部会话的标识，不会使 HiveMemory 取得它的控制权。

**主动调用和事后回流各有自己的结果。** 正在工作的 Agent 可以通过 MCP 发起操作，等待该次操作的结果。Import Bus 面对的是已经发生的一轮，负责接收外部材料并交付，不能重放其中的工具请求，也无需再次生成回答。一次工具调用成功不能证明整轮已送达。重交整轮也不会重新取得当时的操作权限。

**两种接入共享同一套记忆。** 来源负责把自己的记录转换为可核对的交互事实，保留来源会话、参与者和原有事件顺序。接入方式不另立记忆库、版本历史或可见性规则。相同资料经不同入口使用，受同一资源策略约束。外部环境没有提供的细节不能按 Alice 的执行习惯补写。

## Consequences

外部环境可以只调用工具，或直到整轮结束才第一次接入。Patchouli 不能依赖一定存在的本地进程、Alice 帧或先前的工具调用。代价是插件模式下无法仅凭交回的事件还原对方的完整运行状态，也无法替对方停止任务。

## Alternatives

**用重新执行来还原历史。** 假设 `turn` 是一份 `ImportedTurn`，其中有一次 READ。下面只展示如何取出记录，转换成功不代表书库已接收。

```python
events = turn.to_turn_events()
reads = [e for e in events if e.verb == "READ"]

# 反例  读到的是今天的版本，甚至可能已经无权读取
# for e in reads:
#     result = await submit(ResolveReferencesRequest(aliases=e.targets))

# 正例  保留当时实际交来的工具结果，缺失时也保留这个事实
history = [(e.targets, e.result) for e in reads]
```

## Status

Accepted（2026-12-26）。重建分支的 MCP 目前只注册检索和读取，Import Bus 尚未接通整轮交付。将外部环境作为进程中的 CPU 驱动仍是候选方案。

## Related documents

- [开放记忆基础设施与原生运行时](../../VISION.md#33-开放记忆基础设施与原生运行时)
- [外部轮次模型](../../../src/hivememory/system/services/import_bus/models.py)与[事件转换测试](../../../tests/unit/system/services/import_bus/test_models.py)
- [MCP 工具入口](../../../src/hivememory/mcp_server/server.py)与[Patchouli 当前实现](../../patchouli/README.md#当前实现)
- [ADR-0009　Workspace 与执行者的资源操作](./0009-workspace-capabilities-and-resource-operations.md)与[ADR-0010　任务进程与可替换的执行单元](./0010-task-process-and-replaceable-executors.md)
