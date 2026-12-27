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

在同一个任务进程中，`writer` 可以请 `reviewer` 检查方案。两者甚至可以共用一个模型。执行时应该以谁的身份读取资料，交回记录时又是谁在操作？

[旧版 CALL](../../archive/plans/v0.7.0-execution-thread-layer.md#1-背景和问题) 的子帧换了人设和模型，提交操作却沿用主线程的身份。被调用方能读到调用方的私有记忆，反而读不到自己的。`141b0f80` 引入子线程，CALL 由调用方发起，子线程的操作以被调用方的身份授权和记录。

[交互提交](../../archive/plans/unified-identity-authorization-entry.md#1-背景和问题)遇到了相反的混淆。当时从操作身份推断对话参与者，为了留下正确的参与者，系统只好以 Agent 的身份提交交互。`1234ed14` 将两者分开，系统可以用自己的身份提交记录，发言仍记在实际参与者名下。

图纸曾存放在中期记忆库，预检索是否命中会影响 Agent 能否出现在调用菜单里。`65b79c2e` 将[图纸移出中期库](../../archive/plans/v0.8.0-agent-profile-store.md#1-背景和问题)，改为全局管理。外部来源也曾能声明同一用户的任意 Agent，`808585c7` 让[接入登记](../../archive/plans/runtime-access-registration.md#1-背景和问题)可以限定这一范围。

## Rationale

[身份与访问体系的设计依据](../../ideas/identity-and-access-model.md#8-例外暂缓与已知限制)把执行环境和 Agent 分开。调整图纸只改变 `reviewer` 怎样工作，历史记录仍要指向同一位参与者。若换一个程序来接入，图纸无法证明该程序有权代表它。认证侧要把本次接入来源、它可以代表的主体和获准进入的 Workspace 联系起来，才能确认工作身份。

同一工作身份可以持续使用，但一次操作究竟代表谁，要看实际由谁执行。委派时，发起 CALL 和接手任务后读取资料分属两个 Agent。交回历史时，提交记录的一方又可以和参与对话的人不同。用进程发起者或历史参与者统一代替操作者，都会错认其中一方。

## Decision

**Agent 在实例内全局定义。** `agent_id` 标识 Agent。图纸（Agent Profile）描述它的人设、模型和运行参数，执行环境负责运行它。更换模型或执行环境不改变 Agent 的身份。启用图纸只让它可供执行时选用，不授予 Workspace 准入资格或操作权限。

**工作身份由认证侧确认。** 调用来源（principal）说明请求从哪里来。同一来源可以代表不同 Agent，同一 Agent 也可以经不同来源接入。认证侧先核对来源能否代表声明的用户和 Agent，再检查 Workspace 准入。通过后得到工作 actor，记录来源、主体身份（用户、Agent 及可选的团队）和驻留的 Workspace。驻留说明在哪里工作，操作目标另行判断。CPU 只能提交操作参数，不能凭图纸、提示词或观测标签自报身份。

**委派时区分发起调用与执行任务。** CALL 由调用方发起。被调用方沿用同一来源、用户和驻留 Workspace，须单独通过准入。子线程以被调用方自己的身份操作。即使两者共用一轮执行，调用方的权限也不会传给被调用方。

**历史参与者与当前操作者分开。** 交互保留实际参与的用户和 Agent。向 Patchouli 提交这轮记录是系统操作，由保留的 `system` 身份执行。`system` 不能充当交互参与者或 CALL 目标。记录中的参与者也不能凭这条记录代表系统提交交互。

## Alternatives

**用调用来源直接标识 Agent。** 若一个接入程序只运行一个 Agent，凭来源就能确定它代表哪个 Agent，登记也更简单。一旦同一个程序同时服务 `writer` 和 `reviewer`，就得为同一程序登记多个来源，或让两个 Agent 共用身份。保留来源与主体的区分，既可限制来源能代表谁，也能让同一 Agent 换入口继续工作。

**只切换图纸，沿用主线程的提交函数。** 如果目的只是换一种审阅口吻，这能省去子线程的准入与管理。委派给另一个 Agent 则要保留它自己的访问边界。假设只有 `writer` 有权读取某份资料，即使 `reviewer` 已经通过准入，它发起的读取仍应被拒绝。下面的 `caller` 是 `writer` 的操作提交函数。

```python
async def read_as_reviewer(caller, read_request):
    reviewer = await caller.derive_child(DeriveCallThreadRequest(agent_alias="reviewer"))
    try:
        # return await caller(read_request)  # 反例  借用 writer 的权限
        return await reviewer(read_request)  # 正例  以 reviewer 的身份读取
    finally:
        reviewer.end()
```

## Consequences

同一份图纸可以配合不同的 Workspace 访问登记使用。管理者修改全局图纸会影响随后解析它的调用，不能靠编辑图纸单独调整某个 Workspace 的权限。

进程内要区分各线程的工作 actor，委派结束时也要结束对应的线程。没有任务进程的入口要在请求内确认身份。工作 actor 只在相应的进程、线程或入口调用链内使用，不能存入历史记录供以后复用。

## Status

Accepted（2026-12-26）。

## Related documents

- [Agent 图纸](../../../src/hivememory/core/models/agent.py)与[认证和访问登记](../../workspace/authentication.md)
- [执行线程](../../workspace/execution-threads.md)、[子线程准入](../../../src/hivememory/workspace/authentication.py)与[委派权限隔离测试](../../../tests/integration/alice/orchestration/call/test_operation_requests.py)
- [交互的参与者](../../../src/hivememory/core/models/interaction.py)与[接收交互的系统身份检查](../../../src/hivememory/patchouli/application/topics.py)
- [ADR-0008　使用者对资源的访问与授权](./0008-resource-access-and-authorization.md)
