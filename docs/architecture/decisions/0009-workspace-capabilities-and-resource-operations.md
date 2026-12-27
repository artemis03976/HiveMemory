---
title: ADR-0009 Workspace 与执行者的资源操作
status: accepted
owner: project
scope: workspace-capabilities-and-resource-operations
decided_at: 2026-12-26
last_reviewed: 2026-12-26
---

# ADR-0009：Workspace 与执行者的资源操作

## Context

v0.7.0 的[迁移记录](../../archive/plans/v0.7.0-alice-capability-migration.md#1-背景和问题)记载，Alice 的部分操作已进入能力层，MTP SEARCH 却仍直达 Patchouli，CALL 还用着 Alice 自己的图纸缓存。`4a1c4357` 将检索和图纸解析迁入 Workspace，`43830235` 进一步分开了 Agent 操作、系统管理与任务进程的阶段调用。

同一个 Agent 还可以从外部通过 MCP 读取记忆。同一 Workspace 中，怎样让两种协议既保留各自的表达方式，又对同一条引用给出一致的业务结论？

## Rationale

[第五代架构](../../ideas/fifth-generation-architecture.md#31-workspace-是唯一的能力提供者)希望换入口时仍能使用同一套资源能力。只统一权限检查还不够。假如 MTP READ 先查写入意图，MCP 的 `memory_read` 却只查正式记忆，同一笔尚未结算的写入就可能在一边可读，在另一边查无此项。

Workspace 负责操作授权，也管理意图登记和读取视图。把完整的读取操作放在这里，既能核对本次访问，又能解释引用指向的内容，外部请求无须依附某个执行者的任务进程。至于正式内容是否写成，只有管护它的 Patchouli 能确认。

## Decision

**Workspace 统一提供面向使用者的资源操作。** 协议适配器把输入转换成操作请求，按各自的协议呈现结果。执行线程通过绑定的提交函数发起操作，MCP 用本次请求认证得到的工作身份提交，无须创建任务进程。操作入口将两种提交交给同一套 Agent 能力处理。执行者和协议适配器都不能绕过入口直接查询 Patchouli、读取缓存或借用管理接口。

**提供操作不转移业务事实的管护权。** Workspace 负责引用解析与交付，Patchouli 负责正式记忆与检索排序。Workspace 不能用缓存中恰好存在的条目代替检索。

**同一份数据可以服务不同的操作。** 以 Agent 图纸为例，管理者新建图纸走 Workspace 的系统管理入口，任务进程为本轮加载用户选定的图纸是系统阶段调用，Agent 发起 CALL 时解析被调用方则是调用者自己的操作。前两项由系统执行，不能替 Agent 完成第三项。

## Alternatives

**把所有读取交给 Patchouli。** 书库可以统一查询正式内容。若还要回答尚未结算的意图，就得反过来依赖执行侧的登记表，或在库内维护第二份进度。前者让书库依赖宿主，后者又要解决两份进度不一致时以谁为准。

**让各入口共用一个读取组件。** 这能消除重复查询代码。若适配器仍要自己决定何时授权、何时查意图，修改交付规则时就要逐一核对所有入口。若共享组件统一承担这些判断，且执行者只能通过它读取，它就承担了 Workspace 的这项职责。

下面用两种入口读取同一组引用，反例中的直接查询为示意。

```python
async def read_from_mtp(context, aliases):
    return await context.submit_operation(ResolveReferencesRequest(aliases=tuple(aliases)))

async def read_from_mcp(entry, actor, aliases):
    # 反例  绕开 Workspace，也就看不到意图登记
    # return await query_storage(aliases)

    # 正例  沿用同一项读取操作
    request = ResolveReferencesRequest(aliases=tuple(aliases))
    return await entry.execute_request(request, actor=actor)
```

两种提交都按原顺序取得逐项结果，保留缺失项和重复项。MTP 可以把部分缺失列为警告，MCP 可以把未解析的引用列在正文末尾。

## Consequences

各协议可以提供不同的操作集合。新增操作要在 Workspace 与相应管护方之间明确分工，单改一种协议不能增加资源能力。正式记忆库未接通时，所有需要回源的入口都应报告不可用，不能把它解释为引用不存在。

这个决定只约束 Workspace 资源的使用。系统配置、运行观测和执行环境的本地工具可以有各自的调用路径。

## Status

Accepted（2026-12-26）。重建分支的两种入口已共用检索与读取操作。写入意图用于说明两种设计的差异，当前未接通正式记忆的写入与回源。

## Related documents

- [Workspace 的三个调用面](../../workspace/capability.md#1-三个调用面)与[操作入口](../../../src/hivememory/workspace/capability/operations.py)
- [MTP 读取](../../../src/hivememory/agent_runtime/mtp/verbs/read.py)、[MCP 接入](../../../src/hivememory/mcp_server/server.py)与[操作分派测试](../../../tests/integration/workspace/test_operation_requests.py)
- [ADR-0004　记忆库的管护权与书库的独立运行](./0004-memory-library-custody-criteria-and-independence-contract.md)与[ADR-0008　使用者对资源的访问与授权](./0008-resource-access-and-authorization.md)
