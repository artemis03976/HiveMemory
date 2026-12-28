---
title: Ideas
status: current
owner: project
scope: unimplemented-design-rules-and-index
last_reviewed: 2026-12-27
---

# Ideas

这里保存候选方向与长期假设。一篇 Idea 可以在几次交付之后仍有未解的问题。它本身不代表排期或实施承诺。已决定解决的具体问题见 [Plans](../plans/README.md)，近期先看什么见 [ROADMAP](../ROADMAP.md#近期工作)。本索引按 `horizon` 分区。

外部系统、论文与技术方案的独立调研需求和报告统一收录于 [Research](../research/README.md)；本目录保留 HiveMemory 的设计，通过链接引用调研资料。

已实现、被替代或不再跟踪的 Idea 登记在 [Archived Ideas](../archive/ideas/README.md)。

## 候选方向（`candidate`）

| Idea | 简述 |
|:---|:---|
| [Patchouli 的最小架构与组件职责](./patchouli-minimal-architecture.md) | 从空装配推演门面、运行时与书库的职责，检验增减业务能力时其他组件能否独立工作 |
| [原始资料保存：交互、话题归属与生成来源](./PatchouliPageFoldingRawEvidenceDesign.md) | 接收交互时保全原文，生成时固定来源范围，区分历史保留和读取授权 |
| [身份与访问体系](./identity-and-access-model.md) | 身份、认证与授权的单独主线 |
| [长时间运行 Agent 的 Turn 内上下文折叠](./long-running-agent-intra-turn-context-folding.md) | 长 turn 内的原子事件流、分段、封口与恢复 |
| [轻量化：模型依赖、运行内存与包体](./lightweight-footprint.md) | 减少模型依赖、常驻内存、安装包体积与启动耗时 |
| [记忆置信度：起始值与浮动](./memory-confidence.md) | 置信度的起始值由来源推出，并由带证据的事件推动浮动 |
| [记忆核心：v0.8.2 之后的候选演进切片](./memory-core-evolution-slices.md) | 记忆核心中可以分别验证的问题、各自的依据与前提 |
| [记忆核心：类型体系](./memory-type-system.md) | 记忆类型的用途、划分与回放检验 |
| [记忆核心：读取链路](./memory-read-side.md) | 读取与工作的双循环，怎样组合互补的记忆，并在新证据改变问题时重新查证 |
| [查询长度与分数阈值](./query-length-and-score-thresholds.md) | agent 写的短查询稳不稳，固定的余弦阈值在不同长度的查询上是否还是同一个意思 |
| [Artifact 如何为各层记忆保存证据](./cross-layer-artifact-evidence.md) | 从进展和记忆版本回查同一份证据，区分附件来源校验、记录完整性与原文保全 |
| [工具调用结果在记忆加工中的计量、表达与取用](./tool-results-in-memory-processing.md) | 工具输出怎样影响进展划分，各层先看什么、何时展开原文核对 |
| [记忆核心：感知系统](./memory-perception.md) | 从时间线增长、停顿与明确委托发现工作，按各层目的衡量积累、划定范围并形成生成任务 |
| [记忆核心：生成系统](./memory-write-side.md) | 从任务出发选取材料、写进展或复核知识，核对草稿、提交改动并保留证据 |
| [记忆操作回流后的回声处理](./memory-operation-echo.md) | 原始交互完整保存，回查、计量与生成怎样区分记忆操作带回的内容和新证据 |
| [短期记忆：话题的进展及其维护](./short-term-memory-and-context-compaction.md) | 怎样从进展和后续原文恢复当前状态，何时值得写一条，如何处理持续增长的目录和轮内进展 |
| [话题命名的更新：话题漂移多少还算原话题](./topic-naming-and-drift.md) | 让话题的标题与摘要随进展更新，先要回答话题漂移到什么程度还算原话题 |

## 长期方向与概念（`long-term`）

| Idea | 简述 |
|:---|:---|
| [孵化场、试验场与垃圾回收场：低成本地定型、验证与搁置想法](./experiment-field.md) | 项目的开发规范：孵化场定型模糊的想法，试验场在冻结的真实数据上验证机制并承载 v0.8 评测，垃圾回收场冷藏说不清的想法与失败的方案 |
| [外部 Actor 的接入登记与运行时访问](./external-actor-registration-and-runtime-access.md) | 外部 harness 与 agent 的接入登记和运行时访问 |
| [执行环境](./execution-environment.md) | 执行任务的 CPU 与执行环境 |
| [话题系统：交错对话中的上下文连续性](./topic-system.md) | 一轮交互怎样在执行前进入话题、在话题换出后写回，外部回流如何沿用同一归属。比较直接查原文、沿话题展开和接入记忆的效果 |
| [外部会话消息的接收与 Topic 投影](./external-session-and-topic-projection.md) | 外部会话的输入、交接与话题投影 |
| [任务进程表与任务请求唯一注册入口](./task-process-table-and-registration-entry.md) | 任务进程表、注册入口与四阶段骨架的演进 |
| [第五代架构：Workspace 网络](./fifth-generation-architecture.md) | 第五代架构的核心理念及其检验问题 |
| [AE2 与 HiveMemory 的架构同构性](./ae2-hivememory-architecture-analogy.md) | 以 AE2 的子网、Pattern 与合成 CPU 类比 HiveMemory 的架构方向 |
| [生命力分数长期演进](./VitalityScoringLongTermEvolutionIdeas.md) | 生命力评分、衰减与复习时机怎样利用真实使用数据校准 |
| [记忆核心：三层架构、同构代谢与工作态驱动](./memory-three-tier-architecture.md) | 按工作连续性、跨工作复用和跨周期延续划分三层，对照原型中短期进展、中期记录与派生索引的存储边界 |
| [MemoryCompiler 如何统一表达话题交互与三层记忆](./memory-compiler-cross-layer-views.md) | 比较不同来源怎样进入统一中间表示，按读取、生成与维护的需要呈现材料和依据 |
| [记忆核心：记忆的维护与演化](./memory-maintenance.md) | 怎样复核已入库的知识，区分纠错、条件变化与冲突，保留判断的依据 |
| [Gateway：在工作中发现记忆需求](./gateway-memory-demand-discovery.md) | 工作中出现新线索时，Gateway 能否帮助判断何时值得回查记忆、何时值得提示执行者 |
| [Agent 轨迹与多 Agent TDA](./TDA_Agent_Research_Ideas.md) | 用拓扑数据分析解释 agent 轨迹的成功、成本与失败 |
| [Memory-Centric Agent TDA](./TDA_Memory_Centric_Agent_Ideas.md) | 多视图记忆图能否形成优于平面检索的信号 |

这里的材料均不代表路线图承诺，也不能作为当前能力引用。

## 规则

### Idea 写什么

Idea 帮助读者判断一个方向值不值得做。把需要一起理解的问题写在同一篇里，保留已有的观察与证据、假设、预期价值、可选路径、主要未知项和验证方式。同一方向有了新的例子或读法，优先补充原文，不随 PR 的划分拆篇。

- 设计陈述写的是要实现的设计，不宣称已经实现，也不用确定语气宣称功能一定会实现；已经实现的部分以当前事实文档为准，Idea 链接过去，不再复述。
- owner 已经作出的决定写成设计陈述，放在它约束的那一部分：不带日期，不写“取代某项决定”，被取代的内容直接改写；不设决定一览、变更记录或讨论经过，历史由版本控制保留。
- 候选设计显式标“候选”。未知项写背景、选项与影响，一个主题只设一项。

### 不写进 Idea 的

- 讨论过程、各轮解读、试过又放弃的做法与回放过程：写进 `.hivememory/fields/` 的工作笔记，它不提交，也不受文档治理，写法见[孵化场、试验场与垃圾回收场](./experiment-field.md)。其他 Idea 不链接这些笔记，也不链接或依据那份 Idea。
- 外部系统与论文的事实：放进 [Research](../research/README.md)，Idea 只链接。
- 工作的优先顺序和理由写在 [ROADMAP](../ROADMAP.md#近期工作)。某次交付的范围、阻塞问题、实施阶段、验收与文档更新清单写在 [Plan](../plans/README.md)。

### 分类

Idea 以 frontmatter 的 `horizon` 字段分为两类，本索引按此分区：

| `horizon` | 含义 |
|:---|:---|
| `candidate` | 问题具体、尚未决定做的功能或技术方向 |
| `long-term` | 长期方向、研究假设或概念性指导 |

类别变化只修改字段与本索引，不移动文件。

### 进入 Plans

owner 决定解决一个可以独立验证的问题时，按 [Plans 的草稿写法](../plans/README.md#从问题到草稿)提取这一项。同一篇 Idea 可以支持多份计划，一份计划也可以引用几篇 Idea 作为背景。未选定的路径仍是候选，不能用它们约束实施，也不拆成无法独立验收的 Todo。

- **提取其中一项时**，把这次的目标、边界和阻塞问题写进草稿。原文保留仍有价值的假设、取舍和验证思路，无需逐篇添加指向计划的链接、同步进度或复述实施细节。
- **整篇只讲这一项时**，可将原文移入 `plans/`，改为 `draft`，去掉 `horizon`，按计划规则整理正文、阻塞问题、索引与入链。
- **回改 Idea 时**，只修订问题、假设或取舍有变化的部分。多篇共用的判断只在一处展开，其他地方按需引用。失效的事实、链接和索引照常修正。

### 退回与归档

- 计划后移仍保留在 Plans。只有重新考虑是否要做，才把值得保留的内容并回对应 Idea，做法见 [Plans](../plans/README.md#离开本目录)。
- 已经实现、被替代或不再跟踪的 Idea 整体移入 `archive/ideas/`（[Archive](../archive/README.md)）。
