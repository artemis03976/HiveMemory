---
title: ADR-0008 使用者对资源的访问与授权
status: accepted
owner: project
scope: workspace-operation-authorization-and-resource-access
decided_at: 2026-12-26
last_reviewed: 2026-12-26
---

# ADR-0008：使用者对资源的访问与授权

## Context

同一 Workspace 中，甲和乙都获准读取记忆。甲读过一条只对甲可见的记忆，乙随后请求同一条，命中了甲预热的缓存。乙有读取能力，却无权取得这条正文。反过来，若 Workspace 撤回甲的读取权限，即使记忆仍对甲可见，甲的下一次读取也应被拒绝。

## Decision

### Workspace 决定使用者能做什么

接入时由 System 核验调用来源及其能声明的身份，由 Workspace 决定是否准入。一个 Agent 可以获准进入，操作白名单仍为空。Agent Profile 不赋权。

每次操作时，Workspace 重新核对准入是否有效、目标是否为驻留的 Workspace，以及当前用户是否拥有该 Workspace，再按实际执行者授权。

- **Agent 操作**以该 Workspace 当前访问登记的白名单为准。允许检索并不自动允许按引用读取。
- **系统操作**只允许保留的 `system` 通过 root 授权。即使一个 Agent 拥有全部 Agent 操作，也无权改写访问登记。

### 交付资源时检查本次访问

操作授权通过后才为这一次调用组装 `IdentityScope`。交付 Workspace 资源时，资源管护方先核对资源归属与目标 Workspace，再按该资源适用的策略检查本次访问。读取视图从缓存交付副本时也执行同样的检查。

例如，正式记忆的 `PUBLIC`、`PRIVATE`、`TEAM` 策略分别允许本 Workspace 内的所有 Agent、指定 Agent 或指定团队读取。它们不适用于话题，也不授予修改或执行权限。用户通过 root 管理自己的记忆时可查看各个可见范围的内容，仍须满足归属限制。来源记录、线程中的操作快照和上次授权的结果都不能代替本次检查。

## Consequences

工作 actor 可以在任务中持续使用，访问登记的调整从下一次操作授权起生效。代价是每次操作都要查询登记，命中缓存仍要检查可见性。后台任务可以保留所需的归属和来源事实，不能携带工作 actor 或操作范围延续一次授权。

## Alternatives

**在进入 Workspace 时固定权限。** 这会让一个仍在执行的任务继续使用已经撤销的权限。下面以 actor API 读取引用为例。

```python
async def read_references(authorizer, reader, actor, aliases):
    # 反例  同一线程沿用上一次的授权
    # return await reader.resolve_references(aliases, scope=previous_scope)

    # 正例  每次操作先授权，再由读取视图检查各项资源
    scope = authorizer.authorize_agent(actor, WorkspaceOperation.MEMORY_READ, actor.workspace)
    return await reader.resolve_references(aliases, scope=scope)
```

**按 Workspace 分区后直接返回缓存结果。** 分区可以避免取到其他 Workspace 的副本，仍不能区分同一 Workspace 中的甲和乙。

## Status

Accepted（2026-12-26）。适用于经 Workspace 发起的资源访问。当前操作目标限于工作 actor 驻留的 Workspace。

## Related documents

- [认证与访问登记](../../workspace/authentication.md)与[身份与授权](../../workspace/identity-and-authorization.md)
- [Workspace 操作授权](../../../src/hivememory/workspace/authorization.py)与[授权测试](../../../tests/unit/workspace/test_access.py)
- [读取视图](../../../src/hivememory/workspace/resolution/memory.py)与[共享缓存可见性测试](../../../tests/unit/workspace/resolution/test_memory_reader.py)
- [ADR-0006　资源归属与 Workspace](./0006-resource-ownership-and-workspace.md)与[ADR-0007　Agent 与工作身份](./0007-agent-and-actor-identity.md)
