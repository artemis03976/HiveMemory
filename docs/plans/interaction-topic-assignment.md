---
title: 交互归属的统一确认与写回
status: draft
owner: patchouli
scope: interaction-topic-assignment
code_paths:
  - src/hivememory/patchouli/services/topics.py
  - src/hivememory/patchouli/runtime.py
  - src/hivememory/memory_library/topics/store.py
  - src/hivememory/memory_library/topics/models.py
  - src/hivememory/core/models/interaction.py
related_docs:
  - docs/ideas/topic-system.md
  - docs/ideas/patchouli-minimal-architecture.md
  - docs/patchouli/README.md
  - docs/patchouli/memory-library.md
last_reviewed: 2026-12-25
---

# 交互归属的统一确认与写回

## 1. 原文写回前，这一轮属于哪个话题

用户要求跑一组新评测。主线程先保存实验条件，CALL 子线程随后补写结果，两小时后才交回整轮原文。即使这期间别的会话已经转去讨论其他事情，本轮的操作与原文仍应落在同一个话题 A。哪怕这两个线程都没有主动写入，开始执行时也应该有具体的话题。

独立运行的 Patchouli 已能[接收一轮封口的交互](../patchouli/README.md#接收一轮交互)。[话题使魔](../../src/hivememory/patchouli/services/topics.py)拿到完整的 `Interaction` 后才执行话题选择。[话题库](../../src/hivememory/memory_library/topics/store.py)能按交互标识查回已写成的一轮。缺口在这两小时里，话题系统还无法回答本轮属于哪里。

**本次让话题系统在原文到达前记住归属，写成后由时间线保留归属。** 只需给定话题选择，就能在独立的 Patchouli 中验证这段[交互生命周期](../ideas/topic-system.md#23-一轮交互何时算收下)。

## 2. 话题独立建立，交互按写成顺序追加

话题可以先于任何交互存在。假设甲请求新开 A，乙从另一个会话接着 A 做测量。两个任务都在运行时，A 的时间线仍然为空。乙先交回，成为第 1 轮。甲虽然最先进入 A，交回时却是第 2 轮。

[TopicStore](../../src/hivememory/memory_library/topics/store.py) 只提供两种写操作。

- **`create` 建立话题。** 给定所属 Workspace 与初始元信息，由库独立生成 UUIDv4 作为 `topic_id`，记录建立时间，返回实际建立的 `Topic`。建题不需要 `interaction_id` 或交互原文，不登记归属，不预占位置。标题留空，初始摘要可取已有用户请求的前 500 个字符，没有可用请求时留空。
- **`append` 追加原文。** 给定所属 Workspace、具体话题和封口的 `Interaction`，首次写成才分配位置与接收时间。沿用现有的归属核对、交互查重和内容冲突检查，目标不存在时不顺带建题。

移除 `append_to_new_topic` 和从交互标识派生话题标识的规则。新开与续接最后都调用同一个 `append`。已保存的话题沿用原标识，无须改写 JSONL 或变更索引格式。书库的装配与开闭仍归 `MemoryLibrary`。

## 3. 使魔如何保管本轮归属

`TopicRuntime` 只按 `interaction_id` 暂存待写回的 Workspace 和 `topic_id`。同一话题可以有多轮同时进行。运行时不保存原文、授权信息或执行进度，也不持有话题库。

`TopicFamiliar` 负责一读一写。

- **`lookup` 查询归属。** 按交互标识先查待写回归属，再查已写成的记录。两处都没有才回答未知。查询不建题、不登记归属。跨 Workspace 或暂时无法核实都应报错。
- **`receive` 接收交互。** 先核对已有归属。已知就沿用，只有未知时才执行给定的选择，核对续接目标或调用 `create` 新开，成功后记住归属。并发交付同一轮时，所有成功调用沿用首次确定的话题。调用方无须先查再确认。

本次只有两种输入。**没有原文**时，凭交互标识和话题选择即可取得具体话题。**带有封口原文**时，沿用 `Interaction` 自带的交互标识，向确定的话题追加，写成后释放本轮的临时归属并返回实际回执。初始摘要只是建题元信息，不把用户请求提前写成一轮，也不接收部分事件。

[Controller 与 Plugin](../ideas/topic-system.md#41-同一轮只确定一次归属) 能看到本轮的时机不同。Controller 在请求获准后、Actor 执行前就让本轮进入话题。Plugin 可能到轮内操作时才见到本轮，也可能直到整轮回流才见到。后一种情况在一次接收中确定归属并写回，无须补发开始信号。即使此时已看到整轮，参与路由的本轮新材料仍限于用户消息。

## 4. 重启后以写成的原文为准

**保留已写成交互的跨重启去重，取消建题操作的跨重启幂等性保证。** 话题 A 的建立记录只能证明 A 存在。重启后要认定交互 I 属于 A，必须能在 A 的时间线上找到 I。

| 再次收到 I 时 | 处理结果 |
|---|---|
| 本次运行中已登记 I 属于 A，追加曾失败或结果不明 | 保留归属，沿用 A 核对并写回。即使再次要求新开，也不另建话题 |
| 重启前建好了 A，核实 I 尚未写成 | 待写回归属已丢失。明确指定 A 仍可续接，再次要求 `NEW_TOPIC` 可以新建 B。保留 A 及其已有内容 |
| I 已写入 A，重启后重交或回执丢失 | 在建题前认出 I。内容一致就返回首次话题、位置与接收时间，`appended=False`。内容不同则报告冲突。两者都不新建话题或重复追加 |

允许中断后留下空话题，也接受 A 已被其他交互续接时，后续工作可能分落在 A 和 B。无需持久化待写回归属、补偿删除或另设建题去重记录。即使没有收到回执，也要先核实原文是否写成。存储故障不能当作从未接收。

取消或失败时，已有的部分输出仍可按实际结局封口后交回。只有明确放弃交付且没有在途写回时，才提前释放本轮的临时归属，保留话题和已接纳的写入。实例停止时清空剩余的临时归属。

## 5. 如何独立验证

只装配话题业务，使用真实的话题使魔、运行时和话题库。

1. 不提供交互标识也能独立建题。按甲乙两轮的例子核对执行前归属、写成顺序和重交结果。乙先写成不影响甲的归属。另让一轮新开后明确放弃，话题仍在，时间线为零轮。
2. 在 I 写成前中断追加，分别在本次运行内和重启后重试。前者仍沿用已登记的 A。后者若确认 I 未写成，查询应为未知，允许重新选择。检查原话题未被改写，I 最终只写成一份。
3. 拆开[现有的中断重交用例](../../tests/integration/patchouli/test_topics.py)。建题后、原文写成前中断，不再要求重启后复用同一个话题。原文已落盘而索引尚未更新，或回执丢失，仍须核对首次结果，不多建话题。同步调整[话题库测试](../../tests/unit/memory_library/topics/test_store.py)，保留内容冲突、跨 Workspace 拒绝和核对失败时不建题的覆盖。

## 6. 范围之外

[现有整轮接收入口](../contracts/subsystem-contracts.md#37-接收一轮交互)的参数与回执形状保持不变。**公开路由留到宿主接入时设计。** 本次不改 Controller、Gateway、Import Bus、MCP 或 Workspace 的调用流程。话题池、无明确请求时的路由策略、流式接收、空话题清理、命名、交互提交队列和三级记忆均不纳入。

## 阻塞问题

没有。
