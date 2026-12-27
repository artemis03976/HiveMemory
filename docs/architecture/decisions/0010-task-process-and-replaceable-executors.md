---
title: ADR-0010 任务进程与可替换的执行单元
status: accepted
owner: project
scope: task-process-and-replaceable-executors
decided_at: 2026-12-26
last_reviewed: 2026-12-26
---

# ADR-0010：任务进程与可替换的执行单元

## Context

用户在 Alice 写到一半时按下停止，希望保留已经得到的回答。另一轮里，交付方在收尾前断开，本轮输出应当丢弃。两次执行都可能返回相同的部分正文和 `cancelled`。谁知道该保留哪一轮？

v0.7.0 的 `3be3bc6e` 将对话编排和运行登记迁入 Workspace，以进程表管理任务，并引入执行单元（CPU）端口。据[当时的调查](../../archive/plans/v0.7.0-task-process-owned-execution.md#1-背景和问题)，交付方仍在逐项拉取输出，两次拉取之间收到的停止请求要等下次拉取才生效。`aa79698e` 改由进程自己推进执行，交付方订阅输出或等待结果。

## Rationale

[第五代架构](../../ideas/fifth-generation-architecture.md#32-一切任务都是进程)要求一次任务从登记到退出有人负责。任务可以在 CPU 启动前就占用会话、租借附件，也可以在 CPU 已交回答案后才遇到写回失败。连接可能提前断开，执行阶段也只占任务的一部分，两者都无法保证从头到尾负责清理。

Workspace 管理会话、附件租借和执行线程，最适合为每轮任务记录停止原因和仍须释放的资源。要让[执行者可替换](../../ideas/fifth-generation-architecture.md#33-执行者可以替换)，进程还得知道这轮实际产出了什么，才能决定如何交付。若这些信息只能从 Alice 的帧中提取，换掉 Alice 就要重写收尾逻辑。因此由进程一侧定义 CPU 端口，规定它需要的输入与结果，模型循环留给执行单元。

## Decision

**Workspace 对它接手的任务负责到底。** 任务进程持有跨阶段的工作集，推进执行、处理停止并统一收尾。即使准备失败，仍由进程释放已取得的资源。一次管理操作或外部工具请求可以直接使用 Workspace 能力，无需虚构一次对话任务。

**进程驱动执行单元。** 进入执行阶段时，进程经 Workspace 定义的 CPU 端口交出本轮材料和执行线程。执行单元负责自己的模型循环、工具和上下文管理，经线程提交资源操作，交回实际发生的事件、输出与执行结局。一次任务由一个执行单元承接。CALL 在其中派生使用另一身份的子线程，不会另开一个任务进程。Gateway 和 Patchouli 都不需要理解 Alice 的帧或推理循环。

**执行结局与任务结局分别判断。** 进程根据停止原因和已有输出决定是否封口，再根据实际交付结果报告任务结局。停止一经接受，执行者收尾只能使用已有材料。已经交给其他组件并被接纳的工作不随进程退出撤回。

## Alternatives

**让请求处理函数依次调用各项服务。** 对只有一次请求和一次返回的任务，局部变量就能保存全部进度。流式交付可以暂停，停止又可以从另一个入口到达。若仍让请求逐步驱动执行，停止就要依赖交付进度。一旦服务能独立推进任务、响应停止并负责清理，它就承担了这里所说的进程职责。

**让执行单元写回会话。** 它可以直接取得部分正文，但还要理解用户停止和交付方断开的区别。每换一种执行单元就得重新实现这些规则，准备阶段失败时还得另找一处收尾。

**只用执行状态决定是否保留输出。** 下面比较哪些结果值得进入封口判断。真正写回还要由进程确认可以进入收尾阶段。

```python
# 反例  用户停止时丢掉部分回答，断连时又可能保留已经完成的回答
def should_seal(result):
    return result.status is CPUExecutionStatus.COMPLETED

# 正例  执行单元报告产出，进程掌握停止原因
def should_seal_turn(record, result):
    return result.has_output and not record.discards_output
```

## Consequences

替换执行单元时，注册、停止、会话写回与资源释放可以原样复用。代价是执行单元要把自身的事件和结局转换为进程能理解的结果。流式展示的最后一段文字不足以还原执行结局。即使执行完成、会话写入成功，进程也不能代替 Patchouli 确认已收下交互。

## Status

Accepted（2026-12-26）。适用于 HiveMemory 负责驱动的任务。执行者可替换是端口的设计要求，不承诺已经支持由宿主驱动任意外部执行环境。

## Related documents

- [任务进程](../../workspace/task-process.md)与[执行线程](../../workspace/execution-threads.md)
- [CPU 端口](../../../src/hivememory/workspace/contracts/cpu.py)、[进程编排](../../../src/hivememory/workspace/process/runner.py)与[停止判定](../../../src/hivememory/workspace/process/table.py)
- [替换 CPU 的测试](../../../tests/unit/workspace/process/test_cpu_port.py)与[停止、会话保留和交付失败测试](../../../tests/integration/workspace/test_session_completion.py)
