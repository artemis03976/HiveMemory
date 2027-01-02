---
title: HiveMemory Roadmap
status: current
owner: project
scope: releases-and-planned-capabilities
updates:
  - docs/PROJECT.md
  - docs/plans/
  - docs/governance/
  - docs/ideas/
  - docs/todo/
  - docs/archive/plans/
last_reviewed: 2027-01-01
---

# HiveMemory 开发路线图

想知道接下来从哪里开始，先看[近期工作](#近期工作)。[Plans](./plans/README.md)按成熟度列出已决定解决的问题，[Ideas](./ideas/README.md)保留候选方向与假设。历史交付见[发布历史](#2-发布历史)与[计划归档索引](./archive/plans/README.md)。

取舍遵循[真实使用优先于架构完整](./VISION.md#51-设计原则)。可以先比较几项工作的价值，再决定提取哪一项。推荐顺序可随证据调整，计划准入见[第 4.1 节](#41-计划的准入)。

## 1. 状态口径与当前状态

| 状态 | 含义 |
|:---|:---|
| Released | 已有对应 Git tag 的发布版本 |
| Current Development | 当前开发版本，主体可能已合并但尚未发布 |
| Completed | 版本或事项内容已收尾；是否已发布仍以 Git tag 为准 |
| Candidate | 候选方向，范围仍可调整，不绑定版本 |
| Unscheduled | 已确认问题或方向，但尚未进入具体版本承诺 |
| Partially Landed | 一部分已进入当前实现，其余仍未完成 |
| Deferred | 已明确后置，不属于近期承诺 |

- **最近已发布**：`v0.8.2`（Git tag，2026-12-06），话题路由（第 3.5 节，[收尾审计](./archive/plans/v0.8.2-release-closeout-audit.md)）。
- **当前内容基线**仍为 `v0.8.2`。重建分支的实现范围见 [Patchouli](./patchouli/README.md#当前实现)，下一个版本的目标尚未确定。
- **规范代码版本**：`0.8.2`，由 `src/hivememory/_version.py` 唯一声明，Python 包、前端清单与锁文件保持一致。
- **v1.0 已确定的范围**：桌面客户端，以及 Claude Code、DeepSeek Harness、Codex 与 pi 四个 harness 的 plugin 模式接入。从 v1.0 起，每个版本的 GitHub Release 附上本机打的桌面安装包；此前的版本照常只发布工作流生成的 Python 包与前端产物（owner，2026-11-21）。

### 近期工作

**本阶段在 `dev/patchouli-rebuild` 上优先验证 Patchouli 的架构。** 第一次原型已冻结在 `prototype/memory-redesign-1`。话题和短期记忆各自能运行，组合时书库却要借话题线程才能开馆。这次从数据及其读写语义出发，让相邻领域逐步用上已有能力，再从实际组合中确定对外接口。可以先做几个领域各自的一小部分，无须等一个系统全部完成。

**已有基础。** [Patchouli](./patchouli/README.md#当前实现) 已能独立启停，按配置装配各库。可接收已封口的交互，按周期把话题写成[短期进展](./patchouli/generation.md)。话题库交付各话题的末位，[感知](./patchouli/perception.md)比较两次观测、只交出新结束的段，前一批还在写时短期把新的一批排在后面按序写成；状态丢失或重启之后，从短期已经接手的位置补读。中期记录可独立读写与搜索。Lab 能在自己装配的独立实例上导入一份已分好话题的原文，按选定的观测时刻无模型查看划分，换模型分别写进展，之后按编号回查进展与它依据的原文（[Lab 回放](./help/lab-replay.md)）。chat 和 Import Bus 尚未交付整轮，中期生成与检索编排尚未接入。日常实例仍从主线打包。

**先设计[中期记忆生成材料的构建](./plans/mid-term-memory-generation.md)。** 拆开话题原文、短期进展和中期记录后，生成入口已不能直接取得一份完整的话题快照。草稿以 Lab 指定第 7～13 轮为例，无需启动模型或队列，核对这次要复核的范围、能展开的原文、进展目录与读到的已有记忆版本。[感知怎样为不同目的划定范围](./ideas/memory-perception.md#33-两次观测之间留下什么)与[不同委托怎样使用资料](./ideas/memory-write-side.md#22-不同委托怎样使用同一份资料候选)仍在 Idea 中讨论。这个试读例子不限定所有委托的入口。

**下一份计划处理中期生成队列。** 用独立构建的材料检验任务怎样交接。例如第 7～10 轮还在处理时又收到第 7～13 轮的请求，怎样认出在途工作、避免重复处理，又不把在途算作完成。届时对照[短期与中期的任务承诺](./ideas/patchouli-minimal-architecture.md#41-哪些任务可以共用执行机制候选)，结合[任务的材料引用](./plans/memory-generation-task-material.md)核对接纳时固定什么、执行时再读什么。两项工作都还没有进入实施。

[生成系统](./ideas/memory-write-side.md)保留主动写入与被动沉淀的衔接、生成模式和提交范围等候选设计。休眠、复活与合并等出现实际调用方再设计。Profile 预设如何分发、发布时是否默认启用仍待决定。

话题池和宿主接入可以等。接入时再结合 Controller 与 Plugin 的真实调用确定公开路由。引入话题池时，用[换出后写回](./ideas/topic-system.md#73-用一轮交互检验组件边界)检验归属与近期访问能否分开。

原型的[最小架构](./ideas/patchouli-minimal-architecture.md)、[话题系统](./ideas/topic-system.md)和[分层存储设计](./ideas/memory-three-tier-architecture.md#34-短期库与中期库分别保存什么)已经迁入。旧时间线曾在主线实施（PR #286），重建分支已撤销该实现。原有时间线、拆分旧短期库和持续保存三份计划已[退出实施目录](./archive/plans/README.md#v082-之后版本未定)。

**另有两项需要做的工作。**

- [Lab 中期回放、提示词评测与工作台](./plans/lab-tools-on-production-implementation.md)等中期生成恢复后再推进。届时还要复核[试验实例](../src/hivememory_lab/instance.py)对 Qdrant 和旧配置段的依赖。
- [停用一层与暂停加工](./ideas/memory-three-tier-architecture.md#35-停用一层与暂停加工候选)、接续已接纳的任务与调用方获知可用能力，等相关业务恢复时再处理。[旧资料的离线接续](./ideas/PatchouliPageFoldingRawEvidenceDesign.md#94-旧资料怎样安全接续候选)要按实际备份核对，未排期。

#### 重建之前登记的工作

**旧计划中的独立问题保留为草稿，暂不沿用原实施顺序。** [日常评测的 64 轮样本](./ideas/topic-system.md#33-哪些事实要经得起重启)说明原文、进展和生成版本需要分别保存。能按固定范围回查原文后，仍要回答以下问题。相关草稿中的生成链路以拆除前的系统为背景，待对应能力重建时复核。

- [记忆生成的来源引用](./plans/memory-generation-source-references.md)。从某一版记忆核对当时的来源范围和引用片段。话题继续增长，旧依据仍能核实。
- [生成任务的材料引用与按需装配](./plans/memory-generation-task-material.md)。用话题历史装配生成材料，验证任务不再携带整份原文，排队期间的追加也不会改变原范围。
- [生成任务的持久化与恢复](./plans/memory-generation-task-recovery.md)。逐项恢复已经接纳的工作，验证两次沉淀不会被合成一次，丢弃后的剩余交互不会被顺带提炼。
- [短期向中期的有序沉淀](./plans/ordered-short-to-mid-term-settlement.md)。只等待本批明确依赖的在途进展。目录未覆盖的部分可以读原文，沉淀截止不强制短期补写。

**用日常样本分别验证[接续工作和核对决定](./ideas/memory-read-side.md#41-两条读法共用一份证据)。** 历史能保留后，试着从已退役话题接续没有写成记忆的工作。版本有了出处后，[对照当前记忆、旧版本与原文](./ideas/memory-read-side.md#73-历史预测与反馈各有什么收益和代价)，看补读原话能否纠正判断。分别记录资料是否保存、前台能否取得、读到以后能否继续。若资料已经齐全，困难集中在前台找不到或读不到，优先从下表提取读取工作。

来源引用与任务取材都需要能稳定定位原文，各自维护版本依据与任务输入。逐项恢复任务需要先能按引用重建材料。有序沉淀处理接纳前的等待，普通换入换出不触发沉淀。

**坏轮次处理后置（Deferred）。** 等原文与进展的保存方式稳定后，单独验证一轮受损时如何只隔离该轮，保住其余轮次的顺序、引用与可读性。

[连接器跨文件补发](./system/import-bus.md#84-结束判定与游标)已按同一外部会话内的先后处理。多个会话进入同一话题时，回查以话题实际接收的顺序为准。

**后续读取方向仍为 Candidate。** 前四项检验[从工作找结论与从结论查依据](./ideas/memory-read-side.md#41-两条读法共用一份证据)，第五项延伸到[馆长修订](./ideas/memory-write-side.md#42-自主生成的阅读与修订范围)。下表只比较前台与馆长怎样使用材料。

| 建议顺序 | 读者能独立完成什么 | 取舍与提取条件 |
|:---|:---|:---|
| 1. 从记忆查原话 | 定位引入变化的那一版，核对它实际引用的片段 | 先核对来源可见性。缺少精确引用时，只能说明生成可用的交互范围 |
| 2. 凭旧话题句柄接着做 | [Claude Code 压缩后（重建前）](./archive/legacy-architecture/patchouli/short-term-memory.md#63-推送会话压缩之后的指针)仍可能给出已退役话题的句柄。目标是凭它读回上次停下的位置 | 先核实前台在什么情况下仍能取得句柄、可以读哪些原文。回查不应使话题重新参与路由 |
| 3. 没有句柄也能找回工作 | 新会话里凭对象名、报错或时间找到旧工作，继续未完的步骤 | 先比较查原文和查进展。如果实际使用中很少拿到旧句柄，应把保存与找回放在一起验证 |
| 4. 从工作反查结论 | 从旧讨论找到引用过它的版本，再核对现行结论 | 同一话题内生成的记忆未必引用过这段话。先按已有轮次和事件范围核对，查找代价过高时再考虑反向索引 |
| 5. 馆长修订前核对旧依据 | 改写记忆前识别仍有效的旧条件，减少误改 | 先找到因遗漏旧条件而误改的样本，再看改善是否值得额外的读取成本。可以独立验证 |

[主动写入的背景](./ideas/memory-write-side.md#32-发起时能看到什么候选)和[没有明确请求时的话题归属](./plans/topic-opened-by-explicit-request.md#5-阻塞问题)各有独立的设计问题。给定归属即可验证话题写回与重交，无须同时解决这两项。近期目标不包含长期记忆生成、Gateway 主动提示或通用索引。

## 2. 发布历史

| 版本 | 核心结果 | 当前依据 |
|:---|:---|:---|
| `v0.1.0-beta` / `v0.1.1` | 记忆 MVP、API、基础前端与早期冷热路径 | Git tag；后续设计已演进 |
| `v0.2.0` | 多 Agent 隔离、Agent Profile 记忆化 | Git tag |
| `v0.3.0` | CALL、PendingAtom、Alice Orchestrator、MemoryCompiler | [Alice](./alice/README.md)、[MTP](./contracts/mtp.md) |
| `v0.4.0` | chat run / memory task 取消控制与 RuntimeEvent | [路由与事件](./contracts/routes-and-events.md) |
| `v0.5.0` | artifact/provenance、MemoryLibrary、async-native、模型注册 | [System](./system/README.md)、[Patchouli（重建前）](./archive/legacy-architecture/patchouli/overview.md) |
| `v0.6.0` | System Gateway、全局命令、主动/被动入口契约 | [Gateway](./gateway/README.md)、[Import Bus](./system/import-bus.md) |
| `v0.6.1` | Local Work Queue Runtime、交互提交统一接入、记忆生成队列 | [Runtime](./components/runtime-and-bus.md#3-进程内工作队列) |
| `v0.6.2` | Workspace MVP、端到端 scope、Chat Attachments、V1 Memory 迁移 | [Workspace](./workspace/README.md)、[收尾审计](./archive/plans/v0.6.2-release-closeout-audit.md) |
| `v0.7.0` | Workspace 网络与任务进程：唯一注册入口、两阶段认证与授权、能力层、执行线程、会话资源、写入意图实时派发、记忆内容版本 | [Workspace](./workspace/README.md)、[收尾审计](./archive/plans/v0.7.0-release-closeout-audit.md) |
| `v0.7.1` | plugin 模式接入 Claude Code：Import Bus 对话回流与 MCP 记忆访问 | [Import Bus](./system/import-bus.md)、[MCP 记忆访问](./contracts/mcp.md)、[收尾审计](./archive/plans/v0.7.1-release-closeout-audit.md) |
| `v0.7.2` | 生成质量：生成材料不再按单轮截断、一个话题提取多条记忆、查重命中后先落库再合并、Claude Code 经 MCP 写入与更新记忆 | [记忆生成（重建前）](./archive/legacy-architecture/patchouli/generation.md)、[收尾审计](./archive/plans/v0.7.2-release-closeout-audit.md) |
| `v0.7.3` | 主动写入与被动提取的收敛（过渡措施）：话题内主动写入优先、生成失败带原因码、主动写入沿用 agent 的标题 | [记忆生成（重建前）](./archive/legacy-architecture/patchouli/generation.md#42-本话题生成的记忆)、[收尾审计](./archive/plans/v0.7.3-release-closeout-audit.md) |
| `v0.8.0` | 生成核心的升级：记忆类型的收敛、AgentProfileStore、生成的记忆指向交互轮次、馆长 agent 与写入时的编辑集修订；试验场与第一次 HaluMem 评测 | [记忆生成（重建前）](./archive/legacy-architecture/patchouli/generation.md)、[收尾审计](./archive/plans/v0.8.0-release-closeout-audit.md) |
| `v0.8.1` | 短期记忆：话题的进展记录、沉淀与退役、话题跨重启保存、折叠作为系统内部的材料压缩、拉取与压缩后只推指针、按量补齐生成触发；馆长改用原生工具调用、按目录读取原文 | [短期记忆（重建前）](./archive/legacy-architecture/patchouli/short-term-memory.md)、[收尾审计](./archive/plans/v0.8.1-release-closeout-audit.md) |
| `v0.8.2` | 话题路由：路由只做选择、新话题收到交互之后由 Patchouli 命名；路由关闭模型思考，按上下文独立性判断、单列本会话上一轮的话题，候选话题带最后一轮，提示词按前缀缓存排布；交互提交队列只管交互，折叠只为一次性生成服务；后端重启之后仍能续接上一轮的话题，由另一个会话开出的会话以开始请求开启第一轮 | [Gateway 分析](./gateway/analysis.md#3-topic-router只做选择)、[短期记忆（重建前）](./archive/legacy-architecture/patchouli/short-term-memory.md#5-一轮交互属于哪个话题)、[收尾审计](./archive/plans/v0.8.2-release-closeout-audit.md) |

各版本的计划见 [Archived Plans](./archive/plans/README.md)。过去文档中的 `v0.5.1` 至 `v0.5.3` 是 v0.5 开发期的内部批次，不是发布标签；旧文档中出现的、后来撤销或改排的版本号（例如 `v0.7.2` Deep Research、`v0.8.x` 产品化窗口）以本文为准，不重写历史。

## 3. v0.8：记忆核心（v0.8.0、v0.8.1、v0.8.2 已收尾）

v0.8 围绕记忆核心展开。[短期记忆（重建前）](./archive/legacy-architecture/patchouli/short-term-memory.md)以话题承载工作进展。发布 v0.8.2 后，中期记录改由 SQLite 保存，Qdrant 提供可重建的检索索引。旧系统把低活跃记忆留在中期库中休眠。[重建分支的中期库](./patchouli/memory-library.md#中期记录与检索索引)已能独立读写记录、按需装配索引，尚未接回休眠与复活。长期层的职责见[三层架构](./ideas/memory-three-tier-architecture.md#31-剥离冷热存储与长期记忆)。

- **重新设计机制，不为症状打补丁**：为一个机制找补缺陷，相当于无限制地允许它复杂化。
- **被动生成的质量是现象，根因在结构上**：一次结算可以产出多条记忆之后，模型倾向于保留每个细节，较长的对话产出三四条甚至更多；碎片多了，系统就依赖查重大量合并，数量一大，查重的失衡就暴露出来。根因是记忆系统的主体设计在最初的原型完成后几乎没有变化，又等到项目基建完善才被验证。查重的判定信号重要，但只是下游策略（[查重 Todo](./todo/generation-dedup-decision-signal.md)）。
- **目标是全自主地维护记忆库**：原型证明了能保留重要证据并反哺 agent，但质量与自主程度离目标还很远；维护固然重要，但写入从一开始就决定了维护的难度。
- **两种交互形式都在范围内**：chatbot 式的交互天然像流水账，倾向于记住“用户说的”；agent 工作式的交互要记的是工作要点。两侧的信息同样重要。

写入侧由生成核心延伸到被动生成与主动写入的衔接，剩余取舍见[生成系统 Idea](./ideas/memory-write-side.md#4-主动写入与被动沉淀在哪里汇合)。读取侧的历史回查、材料选择与使用反馈见[读取链路 Idea](./ideas/memory-read-side.md)。跨工作纠错、取代与冲突见[记忆的维护与演化](./ideas/memory-maintenance.md)。近期优先考虑的工作见[第 1 节](#近期工作)。

### 3.1 v0.8.0 的版本目标

生成核心的升级：类型的更迭与 Patchouli 馆长 agent。owner 于 2026-11-21 决定以已经完成的方向收尾。一个版本围绕一个功能，由几份能各自验收的计划完成。

### 3.2 v0.8.0 已完成的方向

| 方向 | 结果 | PR |
|:---|:---|:---|
| 记忆类型的收敛 | 去掉 WORK_IN_PROGRESS；CODE_SNIPPET 与 URL_RESOURCE 合并为资源记忆；关闭 RUN 的用户工具路径；已有记忆按 owner 逐条决定迁移 | #225 |
| AgentProfileStore | Agent Profile 移出中期库，以文件保存并热重载；可用 agent 的列表常驻提示词 | #226 |
| 生成的记忆指向交互轮次 | 事件记下来自本轮第几次模型响应，段由事件派生，记忆的版本记录引用段 | #228 |
| 馆长 agent | 话题结算可选馆长：先看本话题生成的记忆与库中相关记忆再写；与一次性生成并存为用户选项 | #231 |
| 试验场第一版 | 隔离的试验实例与 HaluMem 的驱动、评分器与报告；在 Medium 的 5 个用户上对照一次性生成与馆长；评测之前修复英文提取提示词中的中文 Schema 说明 | #234 |
| 写入时的更新 | 馆长可以修订读过的记忆；馆长的修订、主动 UPDATE 与查重提名的合并改用编辑集，索引的修改幅度由编辑集的结构限制；三条路径提交前按同一条规则重读与重放；合并按 Workspace 依次执行、沿吸收关系改指 | #236 |

当时的实现见[记忆生成（重建前）](./archive/legacy-architecture/patchouli/generation.md)、[MemoryLibrary 与存储层（重建前）](./archive/legacy-architecture/patchouli/memory-library.md)，计划见 [Archived Plans](./archive/plans/README.md#v080)。复核的固定流程在分支上实现后不合并。本地提示词工作台（#232）用于在导出的结算材料上对照馆长与一次性生成的提示词，不进入产品。试验场是 v0.8 评测的承载（[孵化场、试验场与垃圾回收场](./ideas/experiment-field.md)第 6 节），第一次评测的结果见[HaluMem 第一次评测](./evaluation/halumem-2026-11-21.md)，用法见[在 HaluMem 上评测记忆生成](./help/halumem-evaluation.md)。

### 3.3 v0.8.0 未纳入的事项与验收

- v0.8.0 发布时未纳入的设计见[历史收尾审计](./archive/plans/v0.8.0-release-closeout-audit.md)第 4 节。主动写入的材料与读取策略分别见[生成系统](./ideas/memory-write-side.md#3-主动写入的背景)和[读取链路](./ideas/memory-read-side.md)。
- 验收方式仍是候选：单轮不交记忆税，长程看演化质量与人工介入（[记忆评测](./evaluation/memory-evaluation.md)第 2 节）；留存率与人工介入量没有在新机制上复测。

### 3.4 v0.8.1：短期记忆（已收尾）

版本目标：短期记忆以话题为载体，话题的进展回答“进行到哪一步”：一项工作做到哪了，或一段对话聊到哪了。版本开始时话题只写不读，只被 Patchouli 用来生成记忆；话题停下一段时间就结算，又把连续的对话切成几个话题，后台的话题反而比前台的会话更不连贯。设计要点：

- 话题的进展由已整理的部分（只增的进展记录，每一条指回原文）与未整理的原始交互记录组成；话题停下或积够一定的量时写一条，一轮之内什么时候写暂缓。
- 结算拆成沉淀与退役：话题停下够久或积够一定的量只触发沉淀，退役只由容量与明确的结束触发。
- 折叠是系统内部的材料压缩：每条折叠记录只存这一次的结构化摘要，折叠摘要不给前台与 Gateway；馆长沉淀时按进展记录组成的目录读原文。之后折叠只为一次性生成服务（第 3.5 节）。
- 拉取是基线：被路由回已有话题时由 agent 拉取当前话题；推送只在会话压缩之后做，只推送一个话题句柄的指针；话题的归属按需确定，每轮至多一次，不单独在轮首路由。

设计与开放问题见[短期记忆：话题的进展及其维护](./ideas/short-term-memory-and-context-compaction.md)。2026-11-28 收尾，owner 决定以已经完成的方向收尾：结算拆成沉淀与退役、话题跨重启保存与存储介质、话题的进展记录、拉取当前话题与压缩后只推指针、话题折叠的重构、按量补齐生成触发、写进展记录与沉淀合成一个话题扫描、馆长改用原生工具调用与按目录读取原文，事实见[短期记忆（重建前）](./archive/legacy-architecture/patchouli/short-term-memory.md)与[记忆生成（重建前）](./archive/legacy-architecture/patchouli/generation.md#馆长)，方向表见[收尾审计](./archive/plans/v0.8.1-release-closeout-audit.md#2-版本内容核对)第 2 节。未纳入的事项见同一审计第 4 节：折叠的去留已在 v0.8.2 开发期间决定（第 3.5 节），一次性生成的重构版本未定；两种接入模式的统一（候选）与兼容长 turn 的 V2 还没有计划。

### 3.5 v0.8.2：话题路由（已收尾）

版本目标：话题路由的有效性与准确度。短期记忆以话题为载体之后，一轮交互归进哪个话题，决定了写进展记录与沉淀时哪些轮次在同一份材料里。离线回放与日常实例都显示，无标题的话题主要出在路由给不出标题的地方：第一轮就是空消息的会话（被另一个会话发起，或由后台通知开头），这一轮唯一的内容是回复，而回复要等这一轮结束才有。设计要点：

- 路由与命名分开（已完成）：路由只为一轮交互选择话题；新话题以这一轮的用户消息建立，收到第一轮交互之后由 Patchouli 读回复命名一次，路由凭命名写下的标题与摘要认出它。
- 交互提交队列只管交互（已完成）：话题的维护离开队列，由感知直接执行；命名照同样的方式作为话题的一种维护。
- 折叠只为一次性生成服务（已完成）：折叠离开话题的生命周期，只在一次性生成沉淀时、在生成任务里压缩材料并写回话题，后一次沉淀接着前面的折叠往后折；话题的维护只剩写进展记录与命名，都不占用话题。主动写入改读话题的进展记录与最近几轮，写进展记录直接读原文；馆长沉淀与记忆提取关闭时不折叠。话题路由的诊断实验（历史导入）排在它之后。
- 菜单为每个话题带上最后一轮（已完成）：路由的菜单为每个候选话题带上最新的一轮，说明话题眼下在做什么；菜单与会话最近轮次改用 XML 分块。
- 按上下文独立性判断、单列上一轮的话题与压缩会话轮次（已完成）：离开前文也能单独回顾的事才是新话题，模型先判断这一轮继续、开启还是回到，再选话题；本会话上一轮所在的话题单独给出；固定说明独占 system，候选按标识排序，以命中前缀缓存；一轮回复的节选只取最后一条助手消息，会话最近几轮由路由渲染时截短，插件只上传原文。

2026-12-06 收尾，owner 决定以已经完成的方向收尾：上面五个方向，加上路由关闭模型思考（PR #259）、后端重启之后仍能续接上一轮所在的话题（PR #273）、由另一个会话开出的会话以开始请求开启第一轮（PR #274），以及话题路由的诊断工具：历史会话记录导入试验实例、路由轨迹的回放、路由事件带上 token 用量与缓存命中。事实见[短期记忆（重建前）](./archive/legacy-architecture/patchouli/short-term-memory.md)（命名见第 4.7 节，折叠见[第 4.4 节（重建前）](./archive/legacy-architecture/patchouli/short-term-memory.md#44-折叠)，路由读到什么、怎样判断见第 5 节）、[记忆生成（重建前）](./archive/legacy-architecture/patchouli/generation.md#32-mode-b主动-write)、[Gateway 分析](./gateway/analysis.md#3-topic-router只做选择)与 [Import Bus](./system/import-bus.md)，方向表见[收尾审计](./archive/plans/v0.8.2-release-closeout-audit.md#2-版本内容核对)第 2 节，完成的计划见 [Archived Plans](./archive/plans/README.md#v082)。未纳入的事项见同一审计第 4 节：第一个导入轮次没有请求的会话还剩派生会话与无处续接的一轮（[未成型计划](./plans/topic-opened-by-explicit-request.md)），以及查询分析的提示词命中前缀缓存（[Todo](./todo/query-understanding-prefix-cache.md)）。

## 4. 版本之外的工作与候选方向

### 4.1 计划的准入

一个版本围绕一个主要验证目标，可以由多份计划依次交付。确定优先顺序、决定解决问题和开始实施是三次不同的选择。

- 只想比较先后时，在[近期工作](#近期工作)标为 Candidate，写清优先理由与改变顺序的条件。
- owner 决定解决一个可独立验证的问题后，先[提取或沿用草稿](./plans/README.md#从问题到草稿)，在其中细化设计、解决阻塞问题，无须先确定版本或方案。
- [计划成型](./plans/README.md#成型时补齐的内容)表示具备实施条件。owner 另行选择何时实施，同一时间至多一份。必要的交付依赖见[计划之间的约束](./plans/README.md#计划之间的约束)。

### 4.2 目标总览

| 方向 | 状态 | 目标结果 | 入口 |
|:---|:---:|:---|:---|
| `v0.8.0` 生成核心的升级 | Released（2026-11-21） | 类型的更迭、馆长 agent 与写入时的编辑集修订；被动生成与主动写入的版本未定 | 第 3 节 |
| `v0.8.1` 短期记忆 | Released（2026-11-28） | 话题成为前台可读的进展记录：话题的进展、沉淀与退役、折叠与推送；沉淀时馆长按进展记录组成的目录读原文 | 第 3.4 节；[短期记忆 Idea](./ideas/short-term-memory-and-context-compaction.md) |
| `v0.8.2` 话题路由 | Released（2026-12-06） | 一轮交互归进正确的话题：路由与命名分开，按上下文独立性判断、单列上一轮的话题，提示词按前缀缓存排布 | 第 3.5 节 |
| 记忆核心三层架构 | Candidate | 区分短期进展、中期知识和跨周期原则，检验怎样从已有记忆提炼新认识，以及当前工作怎样影响材料选择 | [三层架构](./ideas/memory-three-tier-architecture.md) |
| 记忆读取链路 | Candidate | 从当前工作出发，按需查找、展开与核实材料，验证历史回查和使用反馈的价值 | [近期工作](#近期工作)、[读取链路 Idea](./ideas/memory-read-side.md) |
| 身份与访问体系 | Candidate / 单独主线 | 发布前打好地基：调用方证明、登记生效时点等仍未决定的项 | 第 4.3 节；[身份与访问体系 Idea](./ideas/identity-and-access-model.md) |
| 观测与日志 | Unscheduled / 版本之外 | 存量日志收敛的剩余部分 | [日志与运行时事件](./governance/observability/logs-and-events.md) |
| 冷启动、历史导入与外源文档资产化 | Candidate | 冷启动种子、历史对话导入、文档解析与来源保全 | 第 4.4 节 |
| MTP READ 专项编译与来源表达 | Candidate | 按资源类型、版本、定位与预算编译 READ 输出，给出可核验引用 | 第 4.5 节 |
| Deep Research MVP | Candidate | 研究状态、来源、证据、发现与报告闭环，执行提供者可替换 | 第 4.6 节 |
| 记忆价值体系重新设计 | Candidate | owner 重新设计价值体系，不在现有信号上增补 | 第 4.7 节 |
| 前端可靠性与资源体验 | Partially Landed | 状态可信性、资源操作、来源与导入体验 | 第 4.8 节 |
| controller 模式的外部 harness 接入 | Candidate | 外部 harness 作为执行环境运行用户选择的 agent | 第 5.6 节 |
| Alice 高级编排、高级记忆生命周期、执行基座与沙箱 | Deferred | 见各节 | 第 5.2 至 5.4 节 |

### 4.3 版本之外的工作

- **身份与访问体系**：单独的主线，最好在发布前打好地基。统一身份授权入口、Import Bus 的授权进入能力层、WorkspaceAsset 的归属拆分、交互提交收束与话题按需创建、管理页修改记忆可见性均已完成；HTTP 管理接口要求管理凭据，后端只监听本机，管理凭据只留在桌面客户端与后端的内存中。仍未决定的项见[身份与访问体系 Idea](./ideas/identity-and-access-model.md)。
- **观测与日志**：运行时事件写入单独的事件记录文件、失败事件带稳定原因码、日志带 trace、事件生产端收敛均已完成；存量日志收敛（W5）只完成了一部分（[日志与运行时事件](./governance/observability/logs-and-events.md)）。
- **HiveMemory 使用手册 skill**：跨 harness 通用，随插件加载，在使用中逐步完善（中英文两份 skill 在 [`integrations/hivememory/skill-languages/`](../integrations/hivememory/skill-languages/zh/SKILL.md)，后端启动时按语言设置写入插件目录）。
- **已完成**：DeepSeek Harness、Codex 与 pi 的 plugin 模式接入、Electron 桌面客户端与桌面端安装插件、日常实例与开发实例分开、写入句柄的可靠性、统一语言设置、前端 UI 优化与空入口接线、主配置的个人覆盖与热更新、访问登记的运行时管理、轻量化的第一批等，见 [Archived Plans](./archive/plans/README.md#版本之外)。

### 4.4 冷启动、历史导入与外源文档资产化（候选）

- **冷启动与历史对话导入**：解决“空库如何首次产生价值”和“既有会话如何保真迁入”。冷启动只让用户显式选择少量事实、偏好或资料作为种子，不把默认示例当作用户事实；历史导入保留来源、会话与轮次标识、发生时间、说话者及分支关系，助手的推测或旧结论不能直接升级成用户当前事实。harness 插件安装之前的会话从未导入。
- **导入过程**支持预览、来源与 Workspace 选择、稳定导入标识、去重、进度与失败报告，以及只保留证据、稍后提炼记忆；不按实时顺序把全部历史重放进当前活动话题。承诺重启续跑之前，先交付导入 checkpoint 与所需的任务持久化。
- **外源文档摄入**：先形成原始 Artifact，再产生 representation、chunk、locator 与 evidence，最后按策略提炼记忆；本地文档的解析不依赖 Alice 或通用代码执行。
- **依赖**：批量自动物化依赖记忆价值体系（第 4.7 节）；历史导入承接外部 Actor 接入契约的身份、来源与提交语义。验收至少包含重复导入、部分失败、来源回查、跨 Workspace 隔离、旧信息与当前事实冲突，以及中断后的可解释处理。

### 4.5 MTP READ 专项编译与来源表达（候选）

在完整记忆历史与外源文档的来源、表示与版本契约之上，扩展 MemoryCompiler 对文档、代码、历史证据等资源的定向读取、片段定位、token 预算和引用呈现。结果应说明读到哪个资源与版本、选择了哪个片段、引用如何回到原始证据，以及截断、缺失来源与无权限如何表达；不在文本末尾追加一个链接了事，也不建立第二套 provenance。READ 截断正文的缺陷已修为交付全文，按 token 预算截断并给出读取其余内容的方式仍属本方向。

### 4.6 Deep Research MVP（候选）

研究领域持有 request、source、evidence、finding 与 report；协调器负责推进、重试与进度，执行 adapter 提供搜索、抓取、文件读取或分析，研究状态不依赖 Alice 的 frame。首个 MVP 选择一个有预算和停止条件的真实研究任务，交付来源采集、证据定位、发现记录、报告 Artifact、取消与失败披露；只为验证过的研究流程增加最小协调状态，不预先建设通用 DAG 平台。跨进程恢复的范围在计划中冻结，在此之前只承诺进程内的暂停与继续。

### 4.7 记忆价值体系：重新设计（候选）

owner 重新设计价值体系，不在现有信号上增补。现状：入口不再产生价值信号，`worth_saving` 已移除，价值由写入者判定；正式记忆的生命周期评分另有依据（[Lifecycle（重建前）](./archive/legacy-architecture/patchouli/lifecycle.md)）。约束：入口信号不能替代 Patchouli 的最终决定，也不单独成为删除来源证据的依据；新体系不追溯性批量删除旧记忆，任何存量重评或迁移另有预览、审计和回滚范围。

### 4.8 前端与 Todo

前端的可靠性与资源体验随受影响的 API 并行交付：统一身份状态、真实/过期/错误的区分与失败披露；记忆库的语义检索、可见性策略、附件与来源检查、导入预览与失败重试。界面、主题与空入口已随前端 UI 优化完成，动效、响应速度与自适应布局等细节见 [Todo](./todo/README.md)。Todo 排期按核对后的状态与实际依赖吸收，跨系统范围扩大时建立 Plan，不借“清理 Todo”引入未评审的新状态机。

### 4.9 依赖与验收门槛

```text
v0.7.3（已发布）
   |
   +-> v0.8.0（已发布）生成核心的升级：类型 / AgentProfileStore / 轮次指向 / 馆长 / 编辑集修订；试验场第一版承载评测
          -> v0.8.1（已发布）短期记忆：话题的进展 / 沉淀与退役 / 折叠 / 推送 / 馆长按目录读原文
          -> v0.8.2（已发布）话题路由：选择与命名分开 / 上下文独立性与上一轮的话题 / 交互队列只管交互 / 折叠只为一次性生成

v0.8 原拟写入顺序（版本未定）  生成核心 -> 被动生成 -> 主动写入。重建分支的近期安排见第 1 节。

候选方向之间的依赖（判断一份计划能否立即执行，不表示排期）：
外部 Actor 的身份 / 来源 / 提交语义 -> 历史导入契约与批次能力
记忆价值体系 -> 冷启动与历史导入的批量自动物化
完整记忆历史 + 文档来源 / 版本 -> MTP READ 专项编译
可靠执行提供者 + 证据 / READ + 研究状态恢复契约 -> Deep Research
任务进程表与唯一注册入口 + 外部 Actor 接入契约 + 身份与访问体系的地基 -> controller 模式
前端可靠性与资源体验 -> 随受影响的 API 并行交付
```

按 [Plans 的成型条件](./plans/README.md#成型时补齐的内容)确定交付范围与验收承诺。涉及跨重启恢复、强隔离或 Actor 替换时，承诺须有对应的实现证据。界面、接纳回执与日志不能代替实际结果。

## 5. 产品化与后置方向

### 5.1 Electron 桌面客户端

Completed，当前事实见[桌面客户端](./frontend/desktop-client.md)：托盘常驻的安装版持有本机后端与 Qdrant，只有桌面窗口能管理；不签名、不自动升级、不做备份，删除记忆数据需要二次确认；任何正常退出都保存话题与待生成的工作，下次启动后继续。安装包随 v1.0 发布。崩溃或强制结束时的丢失不在已完成的范围内，按[耐久性与故障恢复](./governance/reliability/durability-and-recovery.md)另行处理。

### 5.2 Alice 高级编排

Deferred。plan-and-execute、多角色协作、parallel specialists、review loop 和任务图需符合[Alice 的能力取舍标准](./VISION.md#34-alice-存在的理由)，并与“外部 harness + 同一 Patchouli 记忆库”比较。优先验证能证明记忆作为状态与控制输入有价值的能力。

### 5.3 高级记忆生命周期

Deferred。记忆的分裂与合并、完整 rollback、branch invalidation、provenance reverse index 和 L3 复活，等待真实演化与恢复需求。落库后如何复核结论、处理取代与冲突，见[记忆的维护与演化](./ideas/memory-maintenance.md)。记忆价值体系的重新设计不等于提前实现全部生命周期能力。

### 5.4 执行基座与不可信代码沙箱

Deferred。目标是统一执行 provider 的环境绑定、输出、退出码、结构化结果、超时、取消和清理语义：Workspace 声明资源与可用能力，执行 provider 兑现文件、网络、进程与资源限制，Actor 选择调用。受信任执行、工具 API 限制与 OS 级强隔离必须区分，工作目录、prompt 或 Python 包装层不足以限制任意代码；第一版无法实施相应隔离时，不接纳要求该隔离等级的任务。RUN 的用户工具路径已关闭，可运行这条轴见[类型体系](./ideas/memory-type-system.md)第 6.2 节。

### 5.5 未排期的其他工作包

| 事项 | 状态与进入条件 | 入口 |
|:---|:---|:---|
| 自定义入口拦截规则 | Unscheduled；需真实外部接入场景、配置所有者和验收样本 | 待建立 |
| 领域持久化与恢复 | 导入、Research、桌面化按各自承诺提取最小切片，通用 checkpoint/saga 平台不提前展开 | [Durability Governance](./governance/reliability/durability-and-recovery.md) |
| 领域幂等与 reconciliation | 新的提交/导入入口先明确所需的业务幂等，再独立设计存量领域操作的补偿 | [Idempotency Governance](./governance/reliability/idempotency-and-retry.md) |
| 数据模型可变性治理 | 按具体 DTO/聚合风险分批 | [Mutability Governance](./governance/data-model/mutability.md) |
| 跨用户认证及权限治理 | 外部 connector 先落实所需的身份映射，不能把 scope 字段当作认证 | [Identity Governance](./governance/security/identity-and-execution-safety.md)、[身份与访问体系 Idea](./ideas/identity-and-access-model.md) |
| 通用长期 workflow / DAG | Research 先验证最小真实流程，再决定是否提炼通用机制 | [功能决策门槛](./VISION.md#52-功能决策门槛) |
| Conversation Branching | 依赖来源、生命周期和真实编辑需求 | [原始资料保存 Idea](./ideas/PatchouliPageFoldingRawEvidenceDesign.md#8-与编辑回退和分支的关系)第 8 节、[Issue #6](https://github.com/artemis03976/HiveMemory/issues/6) |

### 5.6 controller 模式的外部 harness 接入

Candidate。controller 模式把 Codex、Claude Code、pi 一类成熟的 harness 作为执行环境纳入：用户在对话开始前分别选择 agent 与执行环境，请求经唯一注册入口登记为任务进程，交给该 harness 执行；HiveMemory 控制任务边界（actor 选择、输入、生命周期与取消、执行轨迹回流），不控制 harness 内部的 loop、工具与上下文压缩。步骤分析与阻塞问题见[外部 Actor Idea](./ideas/external-actor-registration-and-runtime-access.md)，执行环境的选择见[执行环境 Idea](./ideas/execution-environment.md)，接口资料见[接口调研快照](./research/harness-interface-survey-snapshot.md)。验收必须形成真实闭环：外部 harness 经能力层检索已有记忆并实际用于任务，写入意图经能力层提交，交互记录进入记忆库，下一次会话能召回新知识并定位来源；仅转发请求、采集日志或返回 memory context 不足以证明接入完成。

## 6. 长期方向与评估

长期取舍遵循[项目愿景](./VISION.md#33-开放记忆基础设施与原生运行时)。先证明开放记忆基础设施的实际价值，再验证 Alice 的原生运行能否带来额外收益。更换模型和 harness 时，用户应能保留知识资产。Actor 可替换也不表示其执行过程或能力可以完全等价迁移。按[四级对照基线](./VISION.md#四级对照基线)评估跨会话复用、来源可查、错误与重复记忆、用户修正成本、执行可靠性、延迟和资源开销。新增功能、抽象层数和目录重排本身不作为成功指标。

## 7. 路线图维护规则

1. 只有 Git tag 对应的版本标为 Released。
2. 当前版本写明目标和验收方向。近期顺序按第 4.1 节维护，候选方向不预先分配版本号，详细设计只维护一份。
3. 只有完整完成实现、测试、迁移与审查的内容晋升到当前事实文档，完成的计划在收尾时删除；本文中完成的项目链接 PR、归档索引或发布记录，不复述实施过程。
4. 部分落地保持 Partially Landed，Deferred 项只有满足触发条件才启动。
5. PROJECT、Architecture、System 与子系统索引的行为说明按文档治理收口门禁更新；调整候选排期不提前向事实层推广设计。
6. 工作收尾或发现反例时，用真实使用、导入样本和运行故障复核下一项的价值。只更新受影响的目标、顺序与依据，说明尚缺的前提。
