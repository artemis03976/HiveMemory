---
title: Ideas
status: current
owner: project
scope: unimplemented-design-rules-and-index
last_reviewed: 2026-12-12
---

# Ideas

本目录保存尚未决定做的方向：问题具体的候选方向，以及长期假设。决定要做的方向移入 [Plans](../plans/README.md)，在那里以未成型的计划继续设计。Idea 不代表项目承诺；它不能用未来类名、配置草案或阶段编号替代当前设计，更不能因为已有少量基础设施就被解释为功能已经排期。写法与分类见文末的“规则”，本索引按 `horizon` 分区。

外部系统、论文与技术方案的独立调研需求和报告统一收录于 [Research](../research/README.md)；本目录保留 HiveMemory 的设计，通过链接引用调研资料。

已实现、被替代或不再跟踪的 Idea 登记在 [Archived Ideas](../archive/ideas/README.md)。

## 候选方向（`candidate`）

| Idea | 简述 |
|:---|:---|
| [全链路原始资料保存](./PatchouliPageFoldingRawEvidenceDesign.md) | 从会话到话题再到 Artifact 的原始资料保存 |
| [身份与访问体系](./identity-and-access-model.md) | 身份、认证与授权的单独主线 |
| [长时间运行 Agent 的 Turn 内上下文折叠](./long-running-agent-intra-turn-context-folding.md) | 长 turn 内的原子事件流、分段、封口与恢复 |
| [轻量化：模型依赖、运行内存与包体](./lightweight-footprint.md) | 减少模型依赖、常驻内存与安装包体积 |
| [记忆置信度：起始值与浮动](./memory-confidence.md) | 置信度的起始值由来源推出，并由带证据的事件推动浮动 |
| [记忆核心：v0.8.2 之后的候选演进切片](./memory-core-evolution-slices.md) | 承接三层架构与 v0.8.2 现状，将记忆核心后续演进拆分为可独立验证的候选切片与升级门槛 |
| [记忆核心：类型体系](./memory-type-system.md) | 记忆类型的用途、划分与回放检验 |
| [记忆核心：读取链路](./memory-read-side.md) | 读取与工作的双循环，怎样组合互补的记忆，并在新证据改变问题时重新查证 |
| [查询长度与分数阈值](./query-length-and-score-thresholds.md) | agent 写的短查询稳不稳，固定的余弦阈值在不同长度的查询上是否还是同一个意思 |
| [短期记忆：话题的进展及其维护](./short-term-memory-and-context-compaction.md) | 话题作为前台可读的进展记录：话题的进展、什么时候写一条、沉淀与退役、折叠与读回，两种模式的分工，从 V1 到 V2 的演进 |
| [话题命名的更新：话题漂移多少还算原话题](./topic-naming-and-drift.md) | 让话题的标题与摘要随进展更新，先要回答话题漂移到什么程度还算原话题 |

## 长期方向与概念（`long-term`）

| Idea | 简述 |
|:---|:---|
| [孵化场、试验场与垃圾回收场：低成本地定型、验证与搁置想法](./experiment-field.md) | 项目的开发规范：孵化场定型模糊的想法，试验场在冻结的真实数据上验证机制并承载 v0.8 评测，垃圾回收场冷藏说不清的想法与失败的方案 |
| [外部 Actor 的接入登记与运行时访问](./external-actor-registration-and-runtime-access.md) | 外部 harness 与 agent 的接入登记和运行时访问 |
| [执行环境](./execution-environment.md) | 执行任务的 CPU 与执行环境 |
| [外部会话消息的接收与 Topic 投影](./external-session-and-topic-projection.md) | 外部会话的输入、交接与话题投影 |
| [任务进程表与任务请求唯一注册入口](./task-process-table-and-registration-entry.md) | 任务进程表、注册入口与四阶段骨架的演进 |
| [第五代架构：Workspace 网络](./fifth-generation-architecture.md) | 第五代架构的核心理念及其检验问题 |
| [AE2 与 HiveMemory 的架构同构性](./ae2-hivememory-architecture-analogy.md) | 以 AE2 的子网、Pattern 与合成 CPU 类比 HiveMemory 的架构方向 |
| [生命力分数长期演进](./VitalityScoringLongTermEvolutionIdeas.md) | 生命力评分、衰减与复习时机怎样利用真实使用数据校准 |
| [记忆核心：三层架构、同构代谢与工作态驱动](./memory-three-tier-architecture.md) | 短期、中期、长期的职责重定、冷热归档与长期层剥离、短→中→长同构代谢，以及工作态驱动的双向联动 |
| [记忆核心：记忆的维护与演化](./memory-maintenance.md) | 怎样复核已入库的知识，区分纠错、条件变化与冲突，保留判断的依据 |
| [Gateway：在工作中发现记忆需求](./gateway-memory-demand-discovery.md) | 工作中出现新线索时，Gateway 能否帮助判断何时值得回查记忆、何时值得提示执行者 |
| [Agent 轨迹与多 Agent TDA](./TDA_Agent_Research_Ideas.md) | 用拓扑数据分析解释 agent 轨迹的成功、成本与失败 |
| [Memory-Centric Agent TDA](./TDA_Memory_Centric_Agent_Ideas.md) | 多视图记忆图能否形成优于平面检索的信号 |

这里的材料均不代表路线图承诺，也不能作为当前能力引用。

## 规则

### Idea 写什么

Idea 的读者是判断一个方向值不值得做的人。它写到自己实际的成熟度：观察到的问题与证据、假设与潜在价值、可能的路径、主要未知项与验证方式。

- 设计陈述写的是要实现的设计，不宣称已经实现，也不用确定语气宣称功能一定会实现；已经实现的部分以当前事实文档为准，Idea 链接过去，不再复述。
- owner 已经作出的决定写成设计陈述，放在它约束的那一部分：不带日期，不写“取代某项决定”，被取代的内容直接改写；不设决定一览、变更记录或讨论经过，历史由版本控制保留。
- 候选设计显式标“候选”。未知项写背景、选项与影响，一个主题只设一项。

### 不写进 Idea 的

- 讨论过程、各轮解读、试过又放弃的做法与回放过程：写进 `.hivememory/fields/` 的工作笔记，它不提交，也不受文档治理，写法见[孵化场、试验场与垃圾回收场](./experiment-field.md)。其他 Idea 不链接这些笔记，也不链接或依据那份 Idea。
- 外部系统与论文的事实：放进 [Research](../research/README.md)，Idea 只链接。
- 阶段划分、交付、验收与文档更新清单：属于 [Plan](../plans/README.md)。

### 分类

Idea 以 frontmatter 的 `horizon` 字段分为两类，本索引按此分区：

| `horizon` | 含义 |
|:---|:---|
| `candidate` | 问题具体、尚未决定做的功能或技术方向 |
| `long-term` | 长期方向、研究假设或概念性指导 |

类别变化只修改字段与本索引，不移动文件。

### 进入 Plans

owner 决定要做一个方向时，它的 Idea 移入 `plans/`，成为未成型的计划：`status` 改为 `draft`，去掉 `horizon`；阻塞它成型的未知项按 [Plans](../plans/README.md) 的格式整理为阻塞问题，入链随之更新。之后按 Plans 的规则成型与实施。进入之前，Idea 不拆成没有独立完成语义的 Todo。

### 退回与归档

- 决定暂时不做、方向仍然成立的计划移回本目录，做法见 [Plans](../plans/README.md) 的“离开本目录”。
- 已经实现、被替代或不再跟踪的 Idea 整体移入 `archive/ideas/`（[Archive](../archive/README.md)）。
