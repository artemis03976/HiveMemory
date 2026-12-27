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

早期 Agent 的操作同时受 Workspace 白名单和图纸中的 MTP 设置约束。只有 Alice 理解图纸里的动词，外部执行者没有对应的检查。[操作白名单改造](../../archive/plans/v0.7.0-agent-operation-whitelist.md#1-背景和问题)把操作许可收回到 Workspace（`2baaad3b`）。后来 `808585c7` 让[访问登记支持运行时修改](../../archive/plans/runtime-access-registration.md#1-背景和问题)，用户可以不重启后端就收回一项权限。

旧版 MTP 命中在途写入意图时漏查了作用域，知道别名的调用方可能看到其他执行者的意图。`21665fd0` 为[意图命中路径](../../archive/todo/mtp-cache-scope-revalidation.md#问题与证据)补上了这项核对。当时正式记忆缓存已有可见性检查，保护不了这条独立的交付路径。

## Rationale

[第五代架构 Idea](../../ideas/fifth-generation-architecture.md#35-两阶段认证与两阶段授权)按谁掌握判断依据划分职责。准入确定谁可以进入 Workspace，无法预知下一次操作发生时的白名单，也无法预知它会命中哪一条记忆。

假设甲和乙都获准读取，乙命中了甲预热的缓存。若这条记忆只对甲可见，乙仍不能取得正文。允许乙也读这条记忆，改的是资源策略。若收回甲的读取许可，改的则是访问登记，甲仍可留在 Workspace 工作。两项判断能独立改变，交付时必须同时满足。

## Decision

### Workspace 决定使用者能做什么

接入时由 System 核验调用来源及其能声明的身份，由 Workspace 决定是否准入。一个 Agent 可以获准进入，操作白名单仍为空。Agent Profile 不赋权。

每次操作时，Workspace 重新核对准入是否有效、目标是否为驻留的 Workspace，以及当前用户是否拥有该 Workspace，再按实际执行者授权。

- **Agent 操作**以该 Workspace 当前访问登记的白名单为准。允许检索并不自动允许按引用读取。
- **系统操作**只允许保留的 `system` 通过 root 授权。即使一个 Agent 拥有全部 Agent 操作，也无权改写访问登记。

### 交付资源时检查本次访问

操作授权通过后才为这一次调用组装 `IdentityScope`。交付 Workspace 资源时，资源管护方先核对资源归属与目标 Workspace，再按该资源适用的策略检查本次访问。读取视图从缓存交付副本时也执行同样的检查。

例如，正式记忆的 `PUBLIC`、`PRIVATE`、`TEAM` 策略分别允许本 Workspace 内的所有 Agent、指定 Agent 或指定团队读取。它们不适用于话题，也不授予修改或执行权限。用户通过 root 管理自己的记忆时可查看各个可见范围的内容，仍须满足归属限制。来源记录、线程中的操作快照和上次授权的结果都不能代替本次检查。

## Alternatives

**在进入 Workspace 时固定权限。** 同一任务始终按同一份许可运行，省去每次查登记的开销。代价是撤权必须等任务结束，或另行追踪并撤销已发出的许可。下面以 actor API 读取引用为例。

```python
async def read_references(authorizer, reader, actor, aliases):
    # 反例  同一线程沿用上一次的授权
    # return await reader.resolve_references(aliases, scope=previous_scope)

    # 正例  每次操作先授权，再由读取视图检查各项资源
    scope = authorizer.authorize_agent(actor, WorkspaceOperation.MEMORY_READ, actor.workspace)
    return await reader.resolve_references(aliases, scope=scope)
```

**按 Agent 分别缓存可见结果。** 只按 Workspace 分区无法区分甲和乙。若再按 Agent 分区，便可复用对私有记忆的判断，代价是同一份记忆可能要保留多份结果。团队可见性还取决于本次操作的团队身份。调整可见范围时，得找全受影响的使用者并撤销旧判断。

## Consequences

工作 actor 可以在任务中持续使用。修改 Workspace 操作白名单，从下一次操作授权起生效。后台任务可以保留所需的归属和来源事实，不能携带工作 actor 或操作范围延续一次授权。

每次操作都要查询登记，命中共享缓存仍要检查可见性。记忆自身的策略改变时，仍须更新旧副本或使其失效，否则逐次判断用的还是旧策略。

## Status

Accepted（2026-12-26）。适用于经 Workspace 发起的资源访问。当前操作目标限于工作 actor 驻留的 Workspace。

## Related documents

- [认证与访问登记](../../workspace/authentication.md)与[身份与授权](../../workspace/identity-and-authorization.md)
- [Workspace 操作授权](../../../src/hivememory/workspace/authorization.py)与[授权测试](../../../tests/unit/workspace/test_access.py)
- [读取视图](../../../src/hivememory/workspace/resolution/memory.py)与[共享缓存可见性测试](../../../tests/unit/workspace/resolution/test_memory_reader.py)
- [ADR-0006　资源归属与 Workspace](./0006-resource-ownership-and-workspace.md)与[ADR-0007　Agent 与工作身份](./0007-agent-and-actor-identity.md)
