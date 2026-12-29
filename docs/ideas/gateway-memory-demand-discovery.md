---
title: Gateway：在工作中发现记忆需求
status: idea
horizon: long-term
owner: gateway
scope: discovering-memory-needs-during-agent-work
code_paths:
  - src/hivememory/gateway/service.py
  - src/hivememory/gateway/context.py
  - src/hivememory/gateway/analysis/resolver.py
  - src/hivememory/workspace/process/runner.py
  - src/hivememory/mcp_server/server.py
related_current:
  - docs/gateway/README.md
  - docs/gateway/analysis.md
  - docs/architecture/boundaries.md
  - docs/workspace/task-process.md
  - docs/workspace/capability.md
  - docs/contracts/mcp.md
  - docs/system/import-bus.md
related_docs:
  - docs/archive/legacy-architecture/patchouli/retrieval.md
  - docs/VISION.md
  - docs/ideas/memory-read-side.md
  - docs/ideas/memory-three-tier-architecture.md
  - docs/ideas/external-actor-registration-and-runtime-access.md
  - docs/ideas/long-running-agent-intra-turn-context-folding.md
last_reviewed: 2026-12-13
---

# Gateway：在工作中发现记忆需求

**工作中刚刚发生的变化，是否让某条旧知识值得重新参与下一步判断？**

在[读取与工作的双循环](./memory-read-side.md#12-读取与工作的双循环)里，agent 可以随时提出新的问题。更困难的情形是，agent 还不知道有这样一个问题可问。本文探讨是否由 Gateway 帮助发现这种需求、提出查找方向，并在有了依据之后判断是否值得提示。这是长期候选方向，职责归属、可见信息和介入时机都待验证。

## 1. 同一份报告，为什么会引出不同的下一步

假设用户让 agent 整理一份例行的检索报告。统计过程中发现，多次检索都是换个问法才找到了想要的内容。仅凭这份报告，agent 已经能完成用户要求的统计。

再考虑三种不同的历史。

- 用户曾决定等有足够的真实漏读案例，再评估查询改写。报告里的样本可能让这项评估值得重提。
- 当时只有助手建议这样做，用户没有采纳。不能把建议说成用户一直在等的工作。
- 用户后来已经做过评估，或明确搁置了这个方向。重复旧提议可能干扰眼下的工作。

第一种情形还要核对两次查询是否在找同一件事，真正漏掉的材料是否在当时已经存在。若核对后仍有依据，可以随报告指出“这些样本可能满足此前重评查询改写的条件”，附上原决定和样本。是否开始评估是另一项决定。

这里可以检验[记忆驱动的主动性](../VISION.md#23-记忆驱动的主动性)。定时任务能决定什么时候生成报告。过去留下的目标、当时搁置的理由和眼下的新证据，才使这份报告多出一个值得考虑的行动方向。

## 2. Gateway 现在能看到什么

[Gateway 的入口分析](../gateway/analysis.md#1-分析链路)已经判断一条用户消息属于哪项工作。普通主动对话还会做意图分析、改写查询、提取关键词并形成检索计划。[预检索](../../src/hivememory/workspace/process/runner.py)使用是否跳过检索的判断、改写后的查询和关键词。被动导入只用话题路由，不执行预检索。

入口所见的[最近轮次和话题背景](../gateway/analysis.md#2-两阶段话题上下文)不含执行中刚刚返回的工具结果。一次入口决策无法提前知道报告会出现哪些样本。若把发现需求交给 Gateway，需要在工作过程中提供新的判断机会，保留已经完成的入口决策。

[当前职责边界](../gateway/README.md#2-当前职责与非职责)把一轮交互的长期保存价值交给 Patchouli。这里要研究的是此时查阅已有记忆的价值。即使一条临时观测不值得长期保存，它也可能使某项旧决定立刻变得相关。

## 3. 发现需求与决定介入（候选）

只有当前观测，难以知道库里有过什么约定。只有历史约定，也难以知道重提的时机是否到了。可以把判断分成两次，允许在任一步保持沉默。

1. **是否值得查。** 根据当前目标、刚发生的变化和读者已知的内容，提出一个具体且可核实的问题。例如“此前有没有约定在积累这类样本后重做评估？”若只是熟悉的词又出现了一次，或 agent 已经在查同一件事，就不额外发起探索。
2. **是否值得告诉 agent。** 取得获准访问的材料后，先看它能改变哪一项判断、是否还来得及改变，以及读者是否已经知道。值得提示时，给出新观测与旧约定的联系、适用范围和出处。依据不足或已被取代时，放弃建议。

先查的方向可能来自执行中的新观测，也可能来自记忆一侧已有的明确条件。例如前台知道报告出现了新样本，库里则知道哪个决定正在等样本。可以比较两种做法。一种只根据观测发问，另一种还参考少量获准查看的历史约定。后者还要承担条件过时、重复提醒与隐私暴露的风险。

### 3.1 谁负责哪一项判断

| 参与方 | 候选分工 |
|:---|:---|
| Gateway | 判断当前变化可能牵涉什么旧知识，建议查找方向。若有可用的依据，再判断提示是否会给当前工作增加信息 |
| Patchouli | 在获准范围内检索、展开并组织知识，提供版本、适用条件与来源。维护记忆和判断是否写入仍由它负责 |
| Workspace | 在自有运行时编排跨子系统的调用，按执行者的权限提交检索与读取，管理执行生命周期 |
| Alice 或外部 harness 中的 agent | 结合当前工作解释提示，决定是否继续阅读、调整计划或提出新的行动建议。外部上下文与工具调用时机由 harness 控制 |

沿用[系统的所有权边界](../architecture/boundaries.md#1-如何判断边界)，Gateway 只为这次判断使用必要的上下文。工作进度、已交付材料与已处理的提醒应从工作所在一侧取得，不在 Gateway 维护一套平行的工作历史。若需要补查，仍经[能力层](../workspace/capability.md)按执行者授权，检索和证据解释留给 Patchouli。提示本身不授予执行、写入或启动新任务的权限。

### 3.2 何时有条件介入

- **自有运行时**可以研究[执行阶段](../workspace/task-process.md#7-actor-阶段)中，工具结果已经返回、下一步行动尚未决定的时刻。若结果到达时任务已结束或判断已改变，就不再交付过时的提示。
- **插件模式**由外部 harness 控制前台。agent 可以主动使用 [MCP 工具](../contracts/mcp.md#3-工具)。要在[插件模式下交付提示](./external-actor-registration-and-runtime-access.md#e-7-plugin-模式下记忆到达-harness-的方式)，接入方还需及时提供新线索，并能在行动前把提示送回执行者。[整轮导入](../system/import-bus.md#1-为什么一次接收一整轮)可以支持事后复核，不能向已经结束的这一轮补送提醒。

## 4. 哪些问题决定是否值得由 Gateway 承担

[读取链路的对照](./memory-read-side.md#72-工作中途重新读取是否改变了行动)检验系统辅助有没有增益。即使有增益，还要单独判断 Gateway 是否最适合承担这两次判断。

| 未知项 | 可以怎样比较 | 什么结果会改变设计 |
|:---|:---|:---|
| 谁先看得出需要补查？ | 对同一批工作，比较 agent 自行发现、运行时按明确的条件直接提示、Gateway 根据有限观测建议补查 | 若简单条件已覆盖有价值的情形，保留入口职责即可。若需要理解跨工作联系，再衡量独立判断的收益 |
| 需要看多少信息？ | 保持当前报告相同，改变历史中约定的状态。再固定约定，改变报告里是否真的出现了符合条件的样本 | 两边任一条件不成立时都应避免误报。若需要复制整段运行上下文才能判断，优先让掌握现场信息的执行者判断 |
| 第二次判断能否减少打扰？ | 在相同候选上，比较直接交付、由 Gateway 判断后提示、留给 agent 按需查找 | 看及时发现的有效约束或新机会、重复和误导性提示、被打断的工作及额外等待。若筛选没有净收益，就省去这次判断 |

对新行动方向，要分别记录提示是否有根据、读者是否认同，以及后来得到的结果。发现一个值得重提的问题有独立价值，不能用自动启动了多少任务来衡量。
