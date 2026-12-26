---
title: ADR-0007 Agent 与工作身份
status: accepted
owner: project
scope: agent-and-actor-identity
decided_at: 2026-12-26
last_reviewed: 2026-12-26
---

# ADR-0007：Agent 与工作身份

## Context

`writer` 请 `reviewer` 检查一份方案。Alice 可以在同一个任务进程里运行这两个 Agent，甚至使用同一模型。若整轮只认主线程的身份，`reviewer` 查阅资料时就会借用 `writer` 的权限。若允许执行者交回一份图纸指定身份，它又能自行决定代表谁操作。

## Decision

**Agent 在实例内全局定义。** `agent_id` 标识 Agent。图纸（Agent Profile）描述它的人设、模型和运行参数，执行环境负责运行它。更换模型或执行环境不改变 Agent 的身份。启用图纸只让它可供执行时选用，不授予 Workspace 准入资格或操作权限。

**工作身份由认证侧确认。** 调用来源（principal）说明请求从哪里来。同一来源可以代表不同 Agent，同一 Agent 也可以经不同来源接入。认证侧先核对来源能否代表声明的用户和 Agent，再检查 Workspace 准入。通过后得到工作 actor，记录来源、主体身份（用户、Agent 及可选的团队）和驻留的 Workspace。驻留说明在哪里工作，操作目标另行判断。CPU 只能提交操作参数，不能凭图纸、提示词或观测标签自报身份。

**委派时区分发起调用与执行任务。** CALL 由调用方发起。被调用方沿用同一来源、用户和驻留 Workspace，须单独通过准入。子线程以被调用方自己的身份操作。即使两者共用一轮执行，调用方的权限也不会传给被调用方。

**历史参与者与当前操作者分开。** 交互保留实际参与的用户和 Agent。向 Patchouli 提交这轮记录是系统操作，由保留的 `system` 身份执行。`system` 不能充当交互参与者或 CALL 目标。记录中的参与者也不能凭这条记录代表系统提交交互。

## Consequences

同一份图纸可以配合不同的 Workspace 访问登记使用。管理者修改全局图纸会影响随后解析它的调用，不能靠编辑图纸单独调整某个 Workspace 的权限。

进程内要区分各线程的工作 actor。没有任务进程的入口也要在请求内确认身份。工作 actor 只在相应的进程、线程或入口调用链内使用，不能存入历史记录供以后复用。

## Alternatives

**只切换图纸，沿用主线程的提交函数。** 假设只有 `writer` 有权读取某份资料。即使 `reviewer` 已经通过准入，它发起的读取仍应被拒绝。下面的 `caller` 是 `writer` 的操作提交函数。

```python
async def read_as_reviewer(caller, read_request):
    reviewer = await caller.derive_child(DeriveCallThreadRequest(agent_alias="reviewer"))
    try:
        # return await caller(read_request)  # 反例  借用 writer 的权限
        return await reviewer(read_request)  # 正例  以 reviewer 的身份读取
    finally:
        reviewer.end()
```

## Status

Accepted（2026-12-26）。

## Related documents

- [Agent 图纸](../../../src/hivememory/core/models/agent.py)与[认证和访问登记](../../workspace/authentication.md)
- [执行线程](../../workspace/execution-threads.md)、[子线程准入](../../../src/hivememory/workspace/authentication.py)与[委派权限隔离测试](../../../tests/integration/alice/orchestration/call/test_operation_requests.py)
- [交互的参与者](../../../src/hivememory/core/models/interaction.py)与[接收交互的系统身份检查](../../../src/hivememory/patchouli/application/topics.py)
- [ADR-0008　使用者对资源的访问与授权](./0008-resource-access-and-authorization.md)
