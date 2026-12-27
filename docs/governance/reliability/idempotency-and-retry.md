---
title: 幂等、重试与并发保护
status: governance
owner: system
scope: operation-identity-idempotency-retry-and-concurrency
code_paths:
  - src/hivememory/memory_library/topics/store.py
  - src/hivememory/infrastructure/work_queue/in_memory_store.py
related_docs:
  - docs/governance/data-model/identifiers.md
  - docs/governance/reliability/communication-and-delivery.md
  - docs/governance/reliability/durability-and-recovery.md
last_reviewed: 2026-12-27
---

# 幂等、重试与并发保护

一轮交互已经写入话题，回执在途中丢失。重交这一轮，应能认出首次写入。另一轮也要追加到同一个话题，两次写入都应保留，还要各占一个位置。前者要防止同一操作重复生效，后者要保护不同操作的写入顺序。

## 识别同一次操作

发起方在重试时复用稳定的[操作标识](../data-model/identifiers.md)，保留决定操作含义的输入。异步交付时要防止后续修改改变[已提交的快照](../data-model/mutability.md)。外部标识只在约定的来源范围内有效。每次尝试可以有自己的运行编号，同一资源也可以先后接受多次不同的修改。

状态所有者负责判断哪些输入算重交、哪些构成冲突。入口提前查重可以节省工作。采用至少一次投递时，同一请求可能在入口之后重复执行，处理方仍要在写入处保证幂等。

以[话题库](../../../src/hivememory/memory_library/topics/store.py)为例。重交已写成的一轮时，库先核对所属 Workspace，再比较封口内容。内容相同就返回首次记录，内容不同就拒绝。直接使用查到的记录会把[内容冲突](../../../tests/unit/memory_library/topics/test_store.py)当成成功。

```python
# 反例
record = store.get_interaction(workspace, interaction.interaction_id)
if record is None:
    record, _ = store.append_interaction(workspace, interaction, topic_id)

# 正例
record, appended = store.append_interaction(workspace, interaction, topic_id)
```

幂等要求重复执行后业务状态和对外副作用与执行一次等价。返回值可以反映本次尝试的差异，例如重交时 `appended` 为 `False`。需要重现首次结果时，保留足以查回它的事实。

## 何时可以重试

| 上一次的结果 | 处理方式 |
| --- | --- |
| 确认未生效 | 短暂故障可在约定范围内有限重试。输入、身份或权限错误需要先解决原因。 |
| 确认已生效 | 按契约返回已有结果或告知已经处理。 |
| 无法确认，或只完成了部分写入 | 查验权威记录。能安全重放时沿用原操作标识，否则明确告知结果仍不确定，避免重新执行已完成的部分。 |

超时或断连本身不能证明写入失败。一次外部调用可以重试，包含它的整项任务却可能已经产生了其他副作用。接纳与完成各自承诺什么，见[调用、通知与完成确认](./communication-and-delivery.md)。

查重依据要覆盖承诺的重试期限。要求跨重启识别重交时，进程内记录不够。能从已保存的业务事实重建索引时，优先复用这些事实。需要另存幂等记录时，尽量与业务写入一同提交，跨存储则要能核对哪一步已经生效。允许少量重复或遗漏的统计与观测信号无须逐条登记。

只对承诺可恢复的操作，默认采用至少一次投递，由处理方凭稳定的操作标识安全重放。恢复范围见[耐久性与故障恢复](./durability-and-recovery.md)，早期调查见[业务操作清单](../baselines/idempotency-i0-operations-inventory.md)。

## 并发保护

单进程内的异步操作也可能交错。先指出哪两次操作会破坏什么约定。契约已有要求，或在实际运行、测试中复现了竞态，就由状态所有者在共同写入处保护相应的不变量。

- **顺序。** 按业务要求确定哪些操作必须排队。例如同一个顺序键下，若后项不能越过正在重试的前项，就要保留前项的位置。无关操作可以独立推进。
- **原子性。** 两个写入者都读到旧版本时，只按操作标识查重仍可能丢失一次修改。根据冲突语义选择串行更新、提交时核对版本或合并变更。
- **范围。** 优先复用已有的写入入口和保护机制。不要为理论上的并发给所有读写加锁，或让每个调用方各自维护一份去重表。改变部署方式或增加写入路径时，重新核对保护范围。

例如[进程内工作队列](../../../src/hivememory/infrastructure/work_queue/in_memory_store.py)在记录保留期间按 `work_id` 拒绝重复入队，开启按键排序时用 `ordering_key` 控制[领取次序](../../../tests/unit/infrastructure/work_queue/test_in_memory_store.py)。即使工作项携带 `idempotency_key`，队列也无法据此判断业务写入是否已经完成。
