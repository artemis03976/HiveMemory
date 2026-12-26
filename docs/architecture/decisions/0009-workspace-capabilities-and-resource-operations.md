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

同一个 Agent 在同一个 Workspace 里，既可以通过 Alice 的 MTP READ 读取一条引用，也可以从外部通过 MCP 的 `memory_read` 读取它。假如前者先查写入意图，后者直接查正式记忆库，一笔尚未结算的写入就可能在一个入口可读，在另一个入口查无此项。只统一权限检查还不够。

## Decision

**Workspace 统一提供面向使用者的资源操作。** 协议适配器把输入转换成操作请求，按各自的协议呈现结果。执行线程通过绑定的提交函数发起操作，MCP 用本次请求认证得到的工作身份提交，无须创建任务进程。操作入口将两种提交交给同一套 Agent 能力处理。执行者和协议适配器都不能绕过入口直接查询 Patchouli、读取缓存或借用管理接口。

**提供操作不转移业务事实的管护权。** 例如读取引用时，Workspace 负责解析引用，按本次访问交付写入意图或正式记忆。正式内容是否已经写成、检索命中如何排序，仍由 Patchouli 裁定。Workspace 不能把意图登记当成正式写入，也不能用缓存中恰好存在的条目代替检索。

**同一份数据可以服务不同的操作。** 以 Agent 图纸为例，管理者新建图纸走 Workspace 的系统管理入口，任务进程为本轮加载用户选定的图纸是系统阶段调用，Agent 发起 CALL 时解析被调用方则是调用者自己的操作。前两项由系统执行，不能替 Agent 完成第三项。

## Consequences

各协议可以提供不同的操作集合。这个决定只约束 Workspace 资源的使用。它不要求系统配置、运行观测或执行环境的本地工具都经 Workspace 调用。

新协议可以复用既有操作，缺少的能力也要由 Workspace 与相应的资源管护方提供。正式记忆库未接通时，需要回源的读取应报告不可用，任何入口都不能把它解释为引用不存在。

## Alternatives

**让每种协议各自查询资源。** 这样做能少经过一层，却要分别实现引用解析、缓存失效和交付规则。下面用两种入口读取同一组引用，反例中的直接查询为示意。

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

## Status

Accepted（2026-12-26）。重建分支的两种入口已共用检索与读取操作。写入意图用于说明两种设计的差异，当前未接通正式记忆的写入与回源。

## Related documents

- [Workspace 的三个调用面](../../workspace/capability.md#1-三个调用面)与[操作入口](../../../src/hivememory/workspace/capability/operations.py)
- [MTP 读取](../../../src/hivememory/agent_runtime/mtp/verbs/read.py)、[MCP 接入](../../../src/hivememory/mcp_server/server.py)与[操作分派测试](../../../tests/integration/workspace/test_operation_requests.py)
- [ADR-0004　记忆库的管护权与书库的独立运行](./0004-memory-library-custody-criteria-and-independence-contract.md)与[ADR-0008　使用者对资源的访问与授权](./0008-resource-access-and-authorization.md)
