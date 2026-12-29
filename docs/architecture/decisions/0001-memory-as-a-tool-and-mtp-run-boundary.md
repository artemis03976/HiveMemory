---
title: ADR-0001 Memory-as-a-Tool 与 MTP RUN 的边界语义
status: accepted
owner: project
scope: memory-as-a-tool-asset-consumption-and-executable-boundary
decided_at: 2026-09-07
last_reviewed: 2026-12-26
related_docs:
  - docs/VISION.md
  - docs/contracts/mtp.md
  - docs/patchouli/memory-compiler.md
  - docs/archive/legacy-architecture/patchouli/artifacts.md
  - docs/archive/ideas/memory-as-tool-skill-plugin-boundary.md
---

# ADR-0001：Memory-as-a-Tool 与 MTP RUN 的边界语义

## Context

记忆里有一段 `print(6 * 7)`。Agent 可以查阅它、解释它，或在自己掌管的环境里验证它。一旦 HiveMemory 接受“运行这条记忆”，就要回答另一些问题。究竟运行哪份内容？使用哪个工具和环境？谁允许这次执行？

曾经用 `CODE_SNIPPET` 选择运行目标。但同一份资料里可以同时有步骤、示例和警告，甚至专门列出一段不该运行的代码。类型无法告诉宿主该执行哪一段。

## Decision

**Agent 可以主动使用记忆。** Memory-as-a-Tool 让 Agent 在工作中按需查找、阅读资料，提出写入或修订意图。Skill 和 Plugin 是外部环境组织与使用能力的方式，同一份知识可以服务两者，无需各建一类记忆。消费方式也不赋予执行资格。

**查阅、修改与执行是不同操作。** 在 MTP 中，`READ` 交付可读内容，`CALL` 委派另一位 Agent，执行工具用 `RUN`。对记忆别名发起 `RUN` 要单独获得操作许可，解析目标仍须符合资源访问策略。反过来，允许解析执行目标也不授予 `READ` 权限。即使正文声明适用环境，也不能直接把正文当作宿主获准运行的命令。

**宿主执行记忆必须有可核验的结构化依据。** 索引负责定位，正文说明用途与条件，引用关联实际工具或资料。执行依据须锁定引用内容及其版本、所用工具或解析器的版本、适用环境与可信来源。运行时按本次调用核对权限、参数和隔离限制，执行结果和结构化失败都要能追溯到此次调用，不能把原始错误输出直接交给模型。引用本身、图纸和过去的授权结论都不能替代本次判断。

## Consequences

改写操作手册不会顺带部署新工具。外部环境读完说明后自行操作，执行责任留在该环境。代价是即便某段代码恰好能在本机运行，缺少执行依据时，HiveMemory 也要拒绝把该记忆当成工具。

当前 MTP 可以在 Alice 本地执行已注册的 `sys_*` 工具。这条路径不使用 `memory.run`，也不借用 `system` 身份的 root 权限。记忆目标目前一律不可运行。`RUNNABLE_TOOL` 只保留了编译目标名称，调用会被拒绝。

## Alternatives

**将可读代码直接交给解释器。** 这会让一段示例在没有执行依据时获得执行资格。下面给测试环境提供一条包含上述代码的可见记忆，并授予执行者 READ 与 RUN 许可。例子检验目标解析后的行为，无须接通正式记忆库。

```python
async def check_target(runtime, context, alias):
    read = await runtime.execute_mtp(f"⟪ READ | {alias} | ⟫", context)
    run = await runtime.execute_mtp(f"⟪ RUN | {alias} | ⟫", context)
    assert read.response_status == "success"
    # 反例  assert run.response_content == "42"
    # 正例  解析成功仍不能执行记忆正文
    assert run.response_status == "error"
    assert "[Not Runnable]" in run.formatted_response
```

## Status

Accepted（2026-09-07）。2026-12-26 复核。保留原决定对执行依据的要求。旧设计以 `RUNNABLE_TOOL` 表达这种依据，专用编译目标的使用、可执行资料的载体和系统工具的治理仍需另行裁定。

## Related documents

- [项目愿景](../../VISION.md#memory-as-a-tool)与[ADR-0012　记忆资产与消费视图](./0012-memory-assets-and-consumption-views.md)
- [MTP RUN](../../contracts/mtp.md#33-run)、[运行时分派](../../../src/hivememory/agent_runtime/mtp/verbs/run.py)与[独立授权测试](../../../tests/integration/mtp/test_process_operations.py)
- [编译目标处理](../../../src/hivememory/engines/memory_compiler/handlers/targets.py)与[编译测试](../../../tests/unit/engines/memory_compiler/test_compiler.py)
- [MaaT 与 Skill/Plugin 边界的早期方案（已归档）](../../archive/ideas/memory-as-tool-skill-plugin-boundary.md)
