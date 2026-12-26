---
title: ADR-0001 数据的可变性、写入权与边界交付
status: accepted
owner: project
scope: data-model-mutability-and-cross-boundary-projection
decided_at: 2026-07-29
last_reviewed: 2026-12-26
---

# ADR-0001：数据的可变性、写入权与边界交付

## Context

执行过程中需要不断更新进度，已交付的历史记录却应保持稳定。判断一次修改是否安全，要看谁有权改变正式状态，以及哪些读者会看到这次变化。

## Decision

1. **可变性服从语义。** 值、事件与已形成的事实保持稳定。执行帧、累积器等工作状态可以随处理过程变化。
2. **写入权归状态所有者。** 正式变更经过所有者提供的入口。取得数据不会自动获得写入权。
3. **边界交付保证引用隔离。** 保留或分发数据时，提交方之后的修改不能改写已接收的事实。接收方修改自己的副本，也不能影响所有者或其他接收方。
4. **交付具有时间语义。** 快照保留约定时刻的内容，当前值以每次读取为准。需要持续访问变化中的状态时，由所有者控制访问入口和有效期。
5. **状态变化维护业务不变量。** 有业务含义的变更由掌握规则的操作完成。原地修改或构造新值都要保证变更合法。
6. **按实际需要选择隔离方式。** 看哪些嵌套数据仍可修改、谁持有它们的引用。不可变值可以共享，需要独立修改时可交付副本，也可通过序列化保留快照。

## Consequences

同一份数据可以供多个组件安全复用。逐层复制会增加开销，直接共享则要确认后续修改不会改变其他读者应当看到的结果。新增缓存、订阅者或异步任务时，尤其要留意引用会被保留多久。

## Alternatives

**只冻结外层容器。** 假设要记录提交时各步骤的状态。两种写法都用了元组，第一种仍共享可变的步骤记录。

```python
steps = [{"status": "running"}]
shallow = tuple(steps)                              # 反例
snapshot = tuple(step["status"] for step in steps)  # 正例

steps[0]["status"] = "done"
assert shallow[0]["status"] == "done"
assert snapshot == ("running",)
```

**用复制代替状态校验。** 一次工具调用只能补全一次结局，状态和结果要同时记录。执行帧可以更新自己的事件列表，同时保留原事件的含义。

```python
call = events[index]
# 反例  新对象可以有成功状态却没有结果
invalid = call.model_copy(update={"status": "success"})

# 正例  检查能否补全结局，再替换列表中的事件
events[index] = call.with_outcome("success", result)
```

## Status

Accepted（2026-07-29）。2026-12-26 修订，明确写入权、引用隔离与交付时点。

## Related documents

- [数据模型与可变性边界](../data-model.md)
- [数据模型可变性治理](../../governance/data-model/mutability.md)
- [系统边界与所有权](../boundaries.md)
- [子系统公共契约](../../contracts/subsystem-contracts.md)
