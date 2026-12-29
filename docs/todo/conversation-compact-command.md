---
title: Conversation Compact Command
status: todo
owner: workspace-alice
scope: conversation-compact-command-for-cpu-context
related_docs:
  - docs/ideas/short-term-memory-and-context-compaction.md
  - docs/ideas/external-session-and-topic-projection.md
  - docs/ideas/task-process-table-and-registration-entry.md
  - docs/ideas/external-actor-registration-and-runtime-access.md
  - docs/ideas/PatchouliPageFoldingRawEvidenceDesign.md
  - docs/gateway/commands.md
  - docs/contracts/subsystem-contracts.md
last_reviewed: 2026-12-07
---

# 会话 `/compact` 指令

## 定位（owner，2026-10-01）

ConversationSession 落地后，前台对话与后台的记忆 Topic 管理是两项各自独立的工作：

- **compact 归属前台**：压缩的对象是 CPU 基于会话派生的上下文。用户发出的 `/compact` 指令，对外部 Actor 是触发其 harness 自带的压缩，对 Alice 则需要 Alice 自己实现压缩。
- **后台的记忆 Topic 管理使用折叠**：折叠只为一次性生成压缩沉淀材料，一次性生成每次沉淀只调用一次模型，Topic 的材料太长时先把较早的轮次压成摘要再生成（[短期记忆（重建前）](../archive/legacy-architecture/patchouli/short-term-memory.md#44-折叠)第 4.4 节）。这是另一个问题，候选优化见[短期记忆 Idea](../ideas/short-term-memory-and-context-compaction.md#61-折叠)，不在本 Todo 范围内。

本 Todo 由原“Topic `/compact` 系统指令接入”（`docs/todo/topic-compact-command-ingress.md`，重写前最后版本见 commit `74b5056`）重写。原问题——用户能从聊天前端用 `/compact` 压缩上下文——仍然有效，但形式发生了变化：压缩对象从 Patchouli 的 Topic 工作集改为 CPU 的会话上下文。原设计中经 Gateway dispatcher 执行命令、由前端传播 `current_topic_id`、调用 Patchouli Topic manual compact 的路径不再成立：dispatcher 已删除，前端回归会话模型后已取消“当前 Topic”概念。

## 问题与证据（2026-10-16 复核）

- 内置命令中没有 `/compact`。Gateway 只解析命令、不执行，内置命令暂时不可用；命令在任务进程中何时、由谁运行尚未决定（[任务进程 Idea](../ideas/task-process-table-and-registration-entry.md) Q-5a，[Gateway 全局命令](../gateway/commands.md)）。
- ConversationSession 已落地；Alice 从输入清单取得完整会话原文与检查点，构建压缩后的执行视图，Session 原文不变。
- CPU 端口（`workspace.contracts.CPUPort`）只有执行入口 `execute`，没有压缩操作，也没有声明是否支持压缩的方式（[子系统公共契约](../contracts/subsystem-contracts.md)第 4 节）。
- Alice 的自动会话压缩已经完成，当前算法见 [Agent Runtime](../alice/agent-runtime.md#31-会话上下文视图)；手动命令尚未接线。对外部 harness 的触发仍取决于其驱动协议或 SDK。
- 会话操作中的压缩已决定由 CPU 负责，作用于 CPU 自己基于 Session 派生的上下文视图，Session 记录保持原样（[短期记忆 Idea](../ideas/short-term-memory-and-context-compaction.md#81-已完成的范围)）。

## 影响

- 用户目前没有手动压缩会话上下文的入口，Alice 只在消息视图超过触发比例时自动压缩（[Agent Runtime](../alice/agent-runtime.md#31-会话上下文视图)第 3.1 节）。
- 如果不区分前台与后台，`/compact` 容易被实现为压缩 Topic 工作集，混淆两种对象，也会让前台的压缩改动后台记忆生成的资料。

## 约束

- `/compact` 是确定性的系统控制消息：由 Gateway 解析，命中后短路，不进入检索、Actor 执行或记忆生成；`PASSIVE_MEMORY` 不得产生该命令。
- 压缩只作用于 CPU 的上下文视图，不改写 ConversationSession 记录，也不改写 Patchouli 的 Topic 及其折叠记录。
- 前端不得自行解析和执行 `/compact`；任务进程只经 CPU 端口与 CPU 交互，不出现针对具体 CPU 的分支。
- 调用方依赖结构化的 status 与 error code，不解析本地化 message。

## 依赖

- 已完成的 ConversationSession 与前端会话模型；
- 命令的运行位置（命令系统接回，Q-5a）；
- Alice 自动压缩已完成，见[归档计划](../archive/plans/v0.7.0-alice-session-compaction.md)；手动入口随命令系统接回，复用现有强制压缩参数，不另建摘要算法（owner，2026-10-16）；
- 外部 harness 的 controller 模式接入（候选方向，版本待定）。

## 待决问题

只列选项，不代表倾向。

1. `/compact` 如何到达 CPU：
   - 经任务进程把命令交给该会话所用的 CPU；
   - 作为不建立进程的直接操作执行；
   - 其他。
2. CPU 端口如何表达压缩：
   - 在端口上增加压缩操作；
   - 在 CPU 描述中声明是否支持压缩，不支持时由进程返回稳定的拒绝结果；
   - 其他。
3. CPU 不支持压缩时，用户看到什么结果。
4. 压缩完成后前端如何感知：命令终态中的结构化 data，或其他方式。

## 完成条件

- 用户在会话中输入 `/compact` 后，当前会话所用 CPU 的上下文被压缩：Alice 使用自己的压缩实现，外部 Actor 触发其 harness 的压缩；
- 不支持压缩的 CPU 返回稳定的结构化结果，不伪装为成功；
- ConversationSession 记录、Topic 与它的折叠记录不因 `/compact` 改变；
- 命令短路与 `PASSIVE_MEMORY` 约束有测试守护；
- 落地时同步 [Gateway 全局命令](../gateway/commands.md)、[子系统公共契约](../contracts/subsystem-contracts.md)等事实文档。
