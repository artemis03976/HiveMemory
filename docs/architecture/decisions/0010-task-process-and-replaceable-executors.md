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

用户在 Alice 写到一半时按下停止，希望保留已经得到的回答。另一轮里，交付方在收尾前断开，进程要丢弃本轮输出。两次执行都可能返回相同的部分正文和 `cancelled`。如果让 Alice 自己写会话，它就得知道谁要求停止、这一轮是否还应交付。每换一个执行者，都要重新实现这些判断。

## Decision

**Workspace 对它接手的任务负责到底。** 任务进程从登记到关闭持有跨阶段的工作集，协调会话占用、附件租借、执行线程、停止与收尾。即使准备失败、执行者尚未启动，也有明确的一方释放资源。一次管理操作或外部工具请求可以直接使用 Workspace 能力，无需虚构一次对话任务。

**进程驱动执行单元。** 进入执行阶段时，进程经 Workspace 定义的 CPU 端口交出本轮材料和执行线程。执行单元负责自己的模型循环、工具和上下文管理，经线程提交资源操作，交回实际发生的事件、输出与执行结局。一次任务由一个执行单元承接。CALL 在其中派生使用另一身份的子线程，不会另开一个任务进程。Gateway 和 Patchouli 都不需要理解 Alice 的帧或推理循环。

**执行结局与任务结局分别判断。** 进程根据停止原因和已有输出决定是否封口，再根据实际交付结果报告任务结局。停止一经接受，执行者收尾只能使用已有材料。已经交给其他组件并被接纳的工作不随进程退出撤回。

## Consequences

替换执行单元时，注册、停止、会话写回与资源释放可以原样复用。代价是执行单元要把自身的事件和结局转换为进程能理解的结果。流式展示的最后一段文字不足以还原执行结局。即使执行完成、会话写入成功，进程也不能代替 Patchouli 确认已收下交互。

## Alternatives

**用执行成功决定是否保留输出。** 下面只比较执行返回后，哪些结果值得进入封口判断。真正写回还要由进程确认可以进入收尾阶段。

```python
# 反例  用户停止时丢掉部分回答，断连时又可能保留已经完成的回答
def should_seal(result):
    return result.status is CPUExecutionStatus.COMPLETED

# 正例  执行单元报告产出，进程掌握停止原因
def should_seal_turn(record, result):
    return result.has_output and not record.discards_output
```

## Status

Accepted（2026-12-26）。适用于 HiveMemory 负责驱动的任务。执行者可替换是端口的设计要求，不承诺已经支持由宿主驱动任意外部执行环境。

## Related documents

- [任务进程](../../workspace/task-process.md)与[执行线程](../../workspace/execution-threads.md)
- [CPU 端口](../../../src/hivememory/workspace/contracts/cpu.py)、[进程编排](../../../src/hivememory/workspace/process/runner.py)与[停止判定](../../../src/hivememory/workspace/process/table.py)
- [替换 CPU 的测试](../../../tests/unit/workspace/process/test_cpu_port.py)与[停止、会话保留和交付失败测试](../../../tests/integration/workspace/test_session_completion.py)
