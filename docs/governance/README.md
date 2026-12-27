---
title: Engineering Governance
status: current
owner: project
scope: cross-version-engineering-governance
last_reviewed: 2026-12-26
---

# Engineering Governance

这里的工程规范供设计、实现和评审时按问题查阅。涉及 HiveMemory 本身的取舍，例如记忆归谁管护、使用者如何取得权限，另查[架构决策](../architecture/decisions/README.md)和相应的[系统设计](../architecture/README.md)。

## 工程规范

| 设计时遇到的问题 | 查阅 |
|---|---|
| 哪些判断应当封装在一起？怎样复用已有结果，移除可选依赖？ | [组件设计与能力组合](./design/component-design.md) |
| 交付的是快照还是当前值？谁可以改动，能否共享引用？ | [数据的可变性、写入权与边界交付](./data-model/mutability.md) |
| 什么能标识同一个对象？局部序号、别名、句柄能用多久？ | [标识与引用](./data-model/identifiers.md) |
| 哪一步需要确认？收到回执或停止等待能说明什么？ | [调用、通知与完成确认](./reliability/communication-and-delivery.md) |
| 重交如何处理？何时需要排序、查重或保护并发写入？ | [幂等、重试与并发保护](./reliability/idempotency-and-retry.md) |
| 哪些状态必须恢复？恢复承诺覆盖哪些故障？ | [耐久性与故障恢复](./reliability/durability-and-recovery.md) |
| 哪些身份信息可以传播？缓存命中和执行外部内容要检查什么？ | [身份隔离与执行安全](./security/identity-and-execution-safety.md) |
| 故障怎样记录，哪些内容不该进入观测数据？ | [日志与运行时事件](./observability/logs-and-events.md) |
| 在哪里验证行为，怎样避免重复覆盖与无效断言？ | [测试设计规范](./testing/test-design-standards.md) |

## 如何维护

工程规范标为 `governance`。直接说明要保护的性质、适用条件和取舍。容易误用的地方用简短的正反例展示后果。现状、缺口或未排期的改进可以按需说明，与已经生效的规范分开。无需为每个主题制定成熟度等级或分期改造方案。

具体机制由对应的系统文档说明，跨边界承诺查[公共契约](../contracts/README.md)。尚待选择的方向放入 [Idea](../ideas/README.md)，已决定的交付放入 [Plan](../plans/README.md)，小范围缺陷放入 [Todo](../todo/README.md)。治理中发现的问题不自动进入[路线图](../ROADMAP.md)。

## 调研基线

[Baselines](./baselines/README.md) 保存 HiveMemory 自身某一时点的调查证据，标为 `baseline`，填写 `snapshot_at`。旧清单按原日期冻结，需要重新调查时另建基线并说明替代关系。当前行为以相应实现和事实文档核对。外部系统与论文调研放在 [Research](../research/README.md)。
