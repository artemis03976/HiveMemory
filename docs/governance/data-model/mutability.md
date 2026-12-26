---
title: 数据的可变性、写入权与边界交付
status: governance
owner: project
scope: data-model-mutability-and-boundary-projection
related_docs:
  - docs/architecture/data-model.md
  - docs/architecture/boundaries.md
  - docs/governance/baselines/data-model-phase-i-inventory.md
last_reviewed: 2026-12-26
---

# 数据的可变性、写入权与边界交付

一轮执行还在更新进度，已经交给后台任务的记录却要保留提交时的内容。判断哪些数据可以共享，先看谁有权改变正式状态，再看一次修改会影响哪些读者。

## 1. 可变性与写入权

1. **按语义选择可变性。** 值、事件和已经形成的事实保持稳定。执行帧、累积器等工作状态可以随处理过程变化。
2. **写入权归状态所有者。** 正式变更经过所有者提供的入口。调用方即使能修改手中的副本，也无权直接改写原件。
3. **变更要维护业务不变量。** 由掌握规则的操作完成变更。原地修改和构造新值都要保证变更合法。

例如，一次工具调用只能补全一次结局，状态和结果必须同时记录。执行帧可以替换列表里的事件，让持有旧事件的读者仍能看到补全前的内容。

```python
call = events[index]  # 尚未记录结局的工具调用

# 反例  只复制和替换字段，留下了成功却没有结果的事件
invalid = call.model_copy(update={"status": "success"})

# 正例  校验这次调用能否补全，再用新事件更新执行帧
events[index] = call.with_outcome("success", result)
```

实现见 [TurnEvent](../../../src/hivememory/core/models/interaction.py) 与[执行帧中的调用结局处理](../../../src/hivememory/agent_runtime/runtime.py)。

## 2. 边界交付

1. **明确交付时点。** 快照保留约定时刻的内容，当前值以每次读取为准。需要持续观察变化时，由所有者控制访问入口和有效期。
2. **隔离可变引用。** 保存或分发数据时，提交方后续的修改不能改变已接收的事实。接收方修改自己的副本，也不能影响所有者或其他接收方。
3. **按共享范围选择隔离方式。** 不可变值可以共享。读者只需部分字段时可以提取这些值，需要独立修改时可以交付副本。序列化也能保留快照。逐层深复制会增加开销，重点检查仍有其他写入者的嵌套数据。

假设后台任务只需要提交时各步骤的状态。两种写法都用了元组，第一种仍然共享可变的步骤记录。

```python
steps = [{"status": "running"}]
shallow = tuple(steps)                              # 反例
snapshot = tuple(step["status"] for step in steps)  # 正例

steps[0]["status"] = "done"
assert shallow[0]["status"] == "done"
assert snapshot == ("running",)
```

## 3. 验证隔离

[原子缓存](../../../src/hivememory/workspace/cache/atom.py)在写入和读取时分别复制包含可变字段的记忆。[缓存测试](../../../tests/unit/workspace/cache/test_atom_cache.py)从两个方向验证隔离。写入后修改源对象，缓存应保留写入时的内容。读取后修改返回值，下一位读者应读到未受影响的内容。

评审缓存、事件分发和异步任务时，沿实际调用链检查引用保留到何时。更换容器或序列化方式时，还要核对已有的传输格式与持久化数据能否继续读取。模型现状见[数据模型与可变性边界](../../architecture/data-model.md)，早期调查见[模型与边界清单](../baselines/data-model-phase-i-inventory.md)。
