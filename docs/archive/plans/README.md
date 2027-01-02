---
title: Archived Plans
status: current
owner: project
scope: completed-or-superseded-plans
last_reviewed: 2027-01-01
---

# Archived Plans

本目录保存 2026-11-18 之前已经完成或被替代、且当前事实已经合并进规范文档的实施计划，它们保持冻结。每条登记一行：归档日期、实现所在的 PR（未合并时为提交）与替代它的当前文档；实施过程、验收与决定见各计划自身的状态行与实施记录。

此后完成的计划在收尾时删除，不再存入本目录（[文档治理规范](../../DOCUMENTATION.md)第 10 节），只在对应版本下登记一行：标题、完成日期、PR，以及删除前最后版本所在的 commit。计划正文用 `git show <commit>:docs/plans/<文件名>` 取回（计划与实施在同一个 PR 中时经该 PR 的提交取回），验收结果与实施中的发现见该 PR 合并到主线的提交说明，仍约束当前设计的决定已写进当前事实文档或 ADR。

## v0.8.2 之后（版本未定）

- 话题系统：交互时间线的建立与回读，2026-12-23。原实现见 PR #286，重建分支将保留的设计并入[话题时间线与原文](../../ideas/topic-system.md#33-哪些事实要经得起重启)。删除前最后一版 `a66b8d92`。
- 话题系统与短期记忆的分离，2026-12-23。旧库拆分方案作废，职责边界并入[话题与记忆加工](../../ideas/topic-system.md#7-让记忆加工成为可插拔的能力)。删除前最后一版 `a66b8d92`。
- 话题历史的持续保存，2026-12-23。保留与重交约定并入[话题系统](../../ideas/topic-system.md#43-回执丢失后怎样认出重交)。删除前最后一版 `a66b8d92`。
- 记忆核心：写入链路。2026-12-15 随 PR #287 退回 Idea（原稿 `9f6360f2`），撤销该 PR 时一并恢复。2027-01-01 重建分支恢复原决定，内容分入[生成系统](../../ideas/memory-write-side.md)与[感知系统](../../ideas/memory-perception.md)。原 `path-meet` 见[主动写入的背景](../../ideas/memory-write-side.md#32-发起时能看到什么候选)。重建分支删除前最后一版 `93bcf1f8`。
- 短期向中期的有序沉淀，2027-01-01。退回[生成系统 Idea](../../ideas/memory-write-side.md#是否需要有序沉淀)。删除前最后一版 `c9c013f6`。

- Lab 话题原文导入与短期记忆回放：Lab 在自己装配的独立 Patchouli 上把一份已分好话题的原文导入实验目录，按来源话题回读，中断后从头重交；自行选定观测时刻、构造观测并请求规划，在空的临时进展库上无模型预览划分；逐项请求单条写作，按运行记录续跑、按停止线收住，关掉模型与感知后按编号回查进展与原文；Patchouli 交出自己的局部总线与只给话题库的接收时钟，划分到任务的转换由生产与 Lab 共用，新增按编号读出进展条目的局部路由：2026-12-31，PR #315；计划与实施在同一个 PR 中，计划正文在该 PR 的提交 `bacc7d27`；[Lab 回放](../../help/lab-replay.md)、[Patchouli](../../patchouli/README.md#独立运行与接入宿主是同一个入口)、[感知](../../patchouli/perception.md#推进)、[记忆生成](../../patchouli/generation.md#参考)
- 话题时间线观测、感知划分与短期进展任务交接：话题库按 Workspace 交出各话题末位的只读快照，读者比较两次观测取得各自的增量；感知把观测、规划与推进分开，只交出新结束的段，状态丢失时从短期的已安排位置补读；同一话题的新批次排在已有任务之后，短期分别回答已安排与已写的位置：2026-12-31，PR #314；计划与实施在同一个 PR 中，计划正文在该 PR 的提交 `448ec110`；[感知](../../patchouli/perception.md)、[记忆生成](../../patchouli/generation.md#已安排位置)、[MemoryLibrary](../../patchouli/memory-library.md#话题原文)、[运行时机制](../../components/runtime-and-bus.md#3-进程内工作队列)
- 恢复短期记忆生成系统：周期检查从话题索引列出有原文的 Workspace，逐个规划，把同一话题的任务整批交给进展生成控制器；消费者在领取时取材，经单步的馆长调用一次模型写成一条进展，暂时失败按 30 秒、300 秒重试，超窗与其他失败暂停这个话题到运行结束；规划、单条写作与周期加工可以分别装配，宿主交出模型服务、解析入口与调度器：2026-12-29，PR #311；计划与实施在同一个 PR 中，计划正文在该 PR 的提交 `a8c65b0e`；[记忆生成](../../patchouli/generation.md)、[感知](../../patchouli/perception.md#周期检查)、[Patchouli](../../patchouli/README.md#当前实现)、[System 组合根](../../system/composition.md#13-llm-bundle)
- 通用任务队列轻量化重构：进程内队列直接交付已稳定的值，由消费者主动领取，按键保序、异键轮转，整批接纳，交还时移除、延迟重试或暂停，支持撤下未领取的项、等待整体收尾与关闭；撤掉多 lane Runtime、编解码、工作记录与专用内存存储：2026-12-28，PR #310；计划与实施在同一个 PR 中，计划正文在该 PR 的提交 `2ee40c3e`；[运行时机制](../../components/runtime-and-bus.md#3-进程内工作队列)
- 恢复感知系统并组装短期进展生成任务：话题库按归属扫描时间线的增长、按位置交付连续整轮；感知按原文估算量、停顿与积量划分进展范围，复用未写原文的划分，按需交回进展生成任务；使魔总是装配，局部路由随提供能力的库接通，两级路由只在运行期间挂载：2026-12-28，PR #309；计划与实施在同一个 PR 中，计划正文在该 PR 的提交 `de5f9d84`；[感知](../../patchouli/perception.md)、[MemoryLibrary](../../patchouli/memory-library.md#话题原文)、[Patchouli](../../patchouli/README.md#配置决定装配哪些业务)
- 短期记忆库与中期记忆库的存储恢复：进展库与中期记录库按配置单独或组合装配，中期可选 Qdrant 检索索引；记录库是唯一的事实，记录与索引各自封装，中期更新收敛为内容修订与元数据更新，休眠、复活与合并留在三层架构 Idea：2026-12-27，PR #308；计划与实施在同一个 PR 中，计划正文在该 PR 的提交 `0624ec34`；[MemoryLibrary](../../patchouli/memory-library.md#短期进展)、[Patchouli](../../patchouli/README.md#当前实现)
- 交互归属的统一确认与写回：话题标识独立生成，话题库在开馆期间登记原文到达前的归属，整轮交付不必先登记，重启后只凭写成的原文认定归属；话题库合并为一个具体的 `TopicStore`，移除存储端口：2026-12-27，PR #307；计划与实施在同一个 PR 中，计划正文在该 PR 的提交 `c33b182c`；[MemoryLibrary](../../patchouli/memory-library.md#话题原文)、[Patchouli](../../patchouli/README.md#接收一轮交互)、[子系统契约](../../contracts/subsystem-contracts.md#37-接收一轮交互)
- 话题库的重建与交互接收：每个话题一份 JSONL 原文，全库一份可重建的索引；独立运行的 Patchouli 按调用方明确的目标接收一轮交互，中断或丢失回执后重交，仍只有一个话题、一轮原文：2026-12-25，PR #304；计划与实施在同一个 PR 中，计划正文在该 PR 的提交 `18840408`；[MemoryLibrary](../../patchouli/memory-library.md#话题原文)、[Patchouli](../../patchouli/README.md#接收一轮交互)、[数据模型](../../architecture/data-model.md#410-话题时间线interaction-与-topicinteraction)
- Agent Profile 的独立装配与管理：只启用这项业务时，独立实例与完整宿主都能创建、管理图纸并按别名解析，关闭后回到空书库、已有文件保留；Server 启动时不再写入预设：2026-12-23，PR #303；计划与实施在同一个 PR 中，计划正文在该 PR 的提交 `cdfac34a`；[Patchouli](../../patchouli/README.md#当前实现)、[MemoryLibrary](../../patchouli/memory-library.md#图纸文件)、[图纸解析](../../patchouli/README.md#图纸管理与解析)
- Patchouli 的独立装配与基础生命周期：空 Patchouli 经同一个入口独立运行与接入宿主，宿主与 Server 在装配、启停中断时释放资源、保全写入意图：2026-12-23，PR #302；计划与实施在同一个 PR 中，计划正文在该 PR 的提交 `61adb3fd`；[Patchouli](../../patchouli/README.md#当前实现)、[System 组合根](../../system/composition.md#2-启动顺序)
- 记忆核心：中期库的形状、索引与维护（拆分），2026-12-12。存储见 PR #280，候选设计分入[读取链路](../../ideas/memory-read-side.md)、[生成系统](../../ideas/memory-write-side.md)和[记忆的维护与演化](../../ideas/memory-maintenance.md)。删除前最后一版 `827ff6d4`，主线拆分前版本 `341c9269`。
- 记忆核心：SQLite 记录系统底座与派生热索引：SQLite 成为中期记忆的唯一记录系统，Qdrant 退为按当前状态对账、可随时重建的派生索引，归档与复活改为状态切换，合并单事务提交，显式删除留下记录：2026-12-11，PR #280；计划与实施在同一个 PR 中，计划正文在该 PR 的提交 `e2da62ba`；[MemoryLibrary 与存储层](../legacy-architecture/patchouli/memory-library.md#12-中期记录系统与派生索引)、[记忆生命周期](../legacy-architecture/patchouli/lifecycle.md#5-archive-与-revive)
- 记忆生成：共享的原则提示词与提示词小评测集：五种生成模式共享一份原则提示词，写入三条“不要写”；几组代码各跑几次、成本低的提示词对照评测：2026-12-10，PR #278；计划与实施在同一个 PR 中，计划正文在该 PR 的提交 `c6b0dd73`；[记忆生成](../legacy-architecture/patchouli/generation.md#3-三种生成模式)、[提示词小评测集](../../help/prompt-evaluation.md)

## v0.8.2

- [v0.8.2 版本收尾审计](./v0.8.2-release-closeout-audit.md)：2026-12-06，PR #275；[PROJECT](../../PROJECT.md)
- 交互提交队列只管交互：折叠与写进展记录离开队列，由感知直接执行，交互等正占着话题的折叠：2026-11-30，PR #261；删除前最后版本在 `f608a099`；[短期记忆](../legacy-architecture/patchouli/short-term-memory.md#44-折叠)
- 话题路由：选择与命名分开：路由只为一轮交互选择话题，新话题由 Patchouli 在收到第一轮交互之后命名：2026-12-01，PR #263；删除前最后版本在 `1cfb4ac5`；[短期记忆](../legacy-architecture/patchouli/short-term-memory.md#47-命名)、[Gateway 分析](../../gateway/analysis.md#3-topic-router只做选择)
- 历史会话记录导入：让原始记录进入话题：原始会话记录按时间导入试验实例，话题机制照生产跑一遍；配置只由 HiveMemory 决定：2026-12-02，PR #265；删除前最后版本在 `04a554e4`；[把历史会话记录导入试验实例的话题](../../help/history-import.md)、[运行时事件与可观测性](../../components/observability.md)、[配置](../../system/configuration.md#2-来源与优先级)
- 短期记忆：折叠只为一次性生成服务：折叠离开话题的生命周期，只在一次性生成沉淀时、在生成任务里压缩材料；主动写入改读进展记录与最近几轮，写进展记录读原文：2026-12-03，PR #266；删除前最后版本在 `804fe4e8`；[短期记忆](../legacy-architecture/patchouli/short-term-memory.md#44-折叠)、[记忆生成](../legacy-architecture/patchouli/generation.md#31-mode-a被动观察--archive)
- 话题路由：菜单为每个话题带上最后一轮：候选话题带上最后一轮的节选，与会话最近几轮组成 T 型上下文，菜单与会话最近轮次改用 XML 分块：2026-12-04，PR #267；删除前最后版本在 `6d21c7b0`；[Gateway 分析](../../gateway/analysis.md#3-topic-router只做选择)、[短期记忆](../legacy-architecture/patchouli/short-term-memory.md#5-一轮交互属于哪个话题)
- 话题路由：按上下文独立性判断、单列上一轮的话题与压缩会话轮次：离开前文也能单独回顾的事才是新话题，模型先判断意图再选话题，单列本会话上一轮所在的话题，固定说明独占 system；一轮回复的节选只取最后一条助手消息，会话最近几轮由路由渲染时截短，插件只上传原文：2026-12-06，PR #270；计划与实施在同一个 PR 中，计划正文在该 PR 的提交 `38bddb24`；[Gateway 分析](../../gateway/analysis.md#3-topic-router只做选择)、[短期记忆](../legacy-architecture/patchouli/short-term-memory.md#5-一轮交互属于哪个话题)、[Import Bus](../../system/import-bus.md)

## v0.8.1

- [v0.8.1 版本收尾审计](./v0.8.1-release-closeout-audit.md)：2026-11-28，PR #256；[PROJECT](../../PROJECT.md)
- 结算拆成沉淀与退役：空闲时只沉淀，话题留在话题池：2026-11-24，PR #240；删除前最后版本在 `e580a3b4`；[短期记忆](../legacy-architecture/patchouli/short-term-memory.md#45-沉淀)、[记忆生成](../legacy-architecture/patchouli/generation.md#42-本话题生成的记忆)
- 话题跨重启保存：关闭时保存话题池，本话题的写入记录交还给话题：2026-11-24，PR #241；删除前最后版本在 `bcd3f35f`；[短期记忆](../legacy-architecture/patchouli/short-term-memory.md#7-保存与重启)、[记忆生成](../legacy-architecture/patchouli/generation.md#42-本话题生成的记忆)
- 短期记忆代码整理：写回由存储层保证，折叠摘要改名，清理遗留：2026-11-25，PR #242；删除前最后版本在 `fc3e7b57`；[短期记忆](../legacy-architecture/patchouli/short-term-memory.md)
- 话题的存储介质：每个话题一条只追加的日志，沉淀进度在生成完成时推进：2026-11-25，PR #243；删除前最后版本在 `c1c8f45e`；[短期记忆](../legacy-architecture/patchouli/short-term-memory.md)、[记忆生成](../legacy-architecture/patchouli/generation.md#42-本话题生成的记忆)
- 话题的进展记录：话题停顿时写一条，话题池展示：2026-11-26，PR #244；删除前最后版本在 `1f89d932`；[短期记忆](../legacy-architecture/patchouli/short-term-memory.md)、[前端管理页面](../../frontend/management-views.md#12-短期话题池)
- 短期记忆代码可读性整理：统一用词，话题的位置与触发规则写在一处：2026-11-26，PR #245；删除前最后版本在 `0aed01f3`；[短期记忆](../legacy-architecture/patchouli/short-term-memory.md)
- 压缩后推送与按句柄拉取：agent 经 READ 读话题，Claude Code 压缩之后注入进展记录的索引：2026-11-26，PR #246；删除前最后版本在 `ab450ea1`；[MCP 记忆访问](../../contracts/mcp.md)、[架构概览](../../architecture/overview.md)
- 拉取当前话题与压缩后只推指针：topic:current 按需确定话题，会话压缩之后只推送句柄：2026-11-26，PR #248；删除前最后版本在 `1adeb4d2`；[读取视图与写入意图](../../workspace/read-view-and-write-intents.md)、[架构概览](../../architecture/overview.md)
- 话题折叠的重构：折叠作为系统内部的材料压缩，写进展记录共用工作视图：2026-11-27，PR #251；删除前最后版本在 `b8f64a72`；[短期记忆](../legacy-architecture/patchouli/short-term-memory.md#44-折叠)
- 按量补齐短期记忆的生成触发：进展记录与沉淀也按积累的材料量生成：2026-11-27，PR #252；删除前最后版本在 `da947f46`；[短期记忆](../legacy-architecture/patchouli/short-term-memory.md#45-沉淀)
- 馆长改用原生工具调用：动作不再从文本中解析：2026-11-28，PR #253；删除前最后版本在 `734d1409`；[记忆生成](../legacy-architecture/patchouli/generation.md#馆长)
- 馆长按目录读取原文：沉淀时以进展记录为目录，按需读回一条的原文：2026-11-28，PR #255；删除前最后版本在 `e6b43fd9`；[记忆生成](../legacy-architecture/patchouli/generation.md#馆长)

## v0.8.0

- [v0.8.0 版本收尾审计](./v0.8.0-release-closeout-audit.md)：2026-11-21，PR #238；[PROJECT](../../PROJECT.md)
- 写入时的更新：馆长修订、主动 UPDATE 与合并改用编辑集：2026-11-21，PR #236；删除前最后版本在 `dbc1e8ab`；[记忆生成](../legacy-architecture/patchouli/generation.md#34-编辑集修订已有记忆的共同形式)、[对照已有记忆](../../ideas/memory-write-side.md#41-对照已有记忆)
- 试验场第一版：在 HaluMem 上评测一次性生成与馆长：2026-11-20，PR #234；删除前最后版本在 `8ba22fc3`；[在 HaluMem 上评测记忆生成](../../help/halumem-evaluation.md)、[HaluMem 第一次评测](../../evaluation/halumem-2026-11-21.md)
- 馆长 agent：话题结算可选馆长，先看本话题的写入与库中相关记忆再写：2026-11-19，PR #231；删除前最后版本在 `96e7a701`；[记忆生成](../legacy-architecture/patchouli/generation.md#31-mode-a被动观察--archive)、[System 配置](../../system/configuration.md)
- 生成的记忆指向交互轮次：事件记下模型响应，记忆引用到段：2026-11-18，PR #228；删除前最后版本在 `84d95b22`；[记忆生成](../legacy-architecture/patchouli/generation.md#22-段标签与记忆引用)、[感知与短期话题](../legacy-architecture/patchouli/perception.md#2-结构化摄入)
- [AgentProfileStore：Agent Profile 移出中期记忆库，以文件保存并热重载](./v0.8.0-agent-profile-store.md)：2026-11-18，PR #226；[MemoryLibrary 与存储层](../legacy-architecture/patchouli/memory-library.md#15-agent-profile人偶图纸)、[任务进程](../../workspace/task-process.md#6-cpu-分配)
- [记忆类型的收敛：去掉 WORK_IN_PROGRESS、合并资源记忆与已有记忆的迁移](./v0.8.0-memory-type-convergence.md)：2026-11-17，PR #225；[Patchouli 生成](../legacy-architecture/patchouli/generation.md#3-三种生成模式)、[MTP 契约](../../contracts/mtp.md#33-run)

## v0.7.3

- [v0.7.3 版本收尾审计](./v0.7.3-release-closeout-audit.md)：2026-11-04，PR #179；[PROJECT](../../PROJECT.md)
- [主动写入沿用 agent 的标题](./v0.7.3-write-title-kept.md)：2026-11-03，PR #178；[Patchouli 生成](../legacy-architecture/patchouli/generation.md#32-mode-b主动-write)、[MCP 记忆访问](../../contracts/mcp.md#3-工具)
- [生成任务失败带原因码](./v0.7.3-generation-failure-reason-codes.md)：2026-11-03，PR #177；[Patchouli 生成](../legacy-architecture/patchouli/generation.md#61-失败原因码)、[事件契约](../../contracts/routes-and-events.md#44-失败与降级观测)
- [话题内主动写入优先](./v0.7.3-topic-active-write-precedence.md)：2026-11-03，PR #176；[Patchouli 生成](../legacy-architecture/patchouli/generation.md#42-本话题生成的记忆)

## 版本之外

- [写入句柄的可靠性](./write-intent-handle-reliability.md)：2026-11-12，PR #221；[读取视图与写入意图](../../workspace/read-view-and-write-intents.md#31-写盘读回与保留期)、[Patchouli 生成](../legacy-architecture/patchouli/generation.md#6-后台任务与终态)
- [统一语言设置与外部 Agent 文字的英文版](./language-setting-unification.md)：2026-11-12，PR #220；[全局 i18n](../../system/i18n.md)、[配置指南](../../help/configuration.md#54-语言)
- [日常实例与开发实例分开](./daily-and-dev-instance-separation.md)：2026-11-12，PR #219；[安装与启动](../../help/setup.md#47-与桌面安装版同时开发)、[桌面客户端](../../frontend/desktop-client.md)
- [桌面端安装插件](./desktop-plugin-installation.md)：2026-11-12，PR #218；[桌面客户端](../../frontend/desktop-client.md#8-打包与升级)、[管理页面](../../frontend/management-views.md#35-插件)
- [管理页修改记忆可见性](./memory-visibility-management.md)：2026-11-11，PR #217；[管理页面](../../frontend/management-views.md#111-可见范围)、[MemoryLibrary](../legacy-architecture/patchouli/memory-library.md#12-中期记录系统与派生索引)
- [前端 UI 优化与空入口接线](./frontend-ui-and-entry-wiring.md)：2026-11-11，PR #216；[前端](../../frontend/README.md)、[管理页面](../../frontend/management-views.md)
- [Electron 桌面客户端](./desktop-client.md)：2026-11-10，PR #214；[桌面客户端](../../frontend/desktop-client.md)、[使用桌面客户端](../../help/desktop-client.md)
- [退出时保存待生成的记忆工作](./shutdown-pending-generation-persistence.md)：2026-11-10，PR #213；[Patchouli 生成](../legacy-architecture/patchouli/generation.md#62-提交阶段关闭时保存与启动时继续)、[Patchouli](../legacy-architecture/patchouli/overview.md#42-维护任务与关闭)
- [主配置的个人覆盖与热更新](./config-overrides-and-hot-reload.md)：2026-11-09，PR #210；[System 配置](../../system/configuration.md#21-个人覆盖与保存)、[配置指南](../../help/configuration.md#5-主配置与生效边界)
- [访问登记的运行时管理](./runtime-access-registration.md)：2026-11-09，PR #209；[认证与访问登记](../../workspace/authentication.md#2-两类访问登记)、[管理页面](../../frontend/management-views.md#33-接入与权限)
- [Claude Code 唤醒后的续作导入](./claude-code-wake-turns.md)：2026-11-08，PR #203；[Import Bus](../../system/import-bus.md#83-轮次的切分与映射)、[Gateway 分析](../../gateway/analysis.md#3-topic-router只做选择)
- [dsh 插件并入统一插件目录](./dsh-unified-plugin-dir.md)：2026-11-08，PR #202；[Import Bus](../../system/import-bus.md#9-deepseek-harness-插件)、[接入 DeepSeek Harness](../../help/deepseek-harness-plugin.md)
- [pi 插件接入](./pi-plugin-integration.md)：2026-11-08，PR #201；[Import Bus](../../system/import-bus.md#11-pi-扩展)、[接入 pi](../../help/pi-plugin.md)
- [Codex 插件接入](./codex-plugin-integration.md)：2026-11-08，PR #199；[Import Bus](../../system/import-bus.md#10-codex-插件)、[接入 Codex](../../help/codex-plugin.md)
- [全局运行页](./run-view.md)：2026-11-07，PR #195；[全局运行页](../../frontend/run-view.md)
- [Runtime Event 体系完善](./runtime-event-system.md)：2026-11-07，PR #193；[运行时事件与可观测性](../../components/observability.md#11-一次运行)、[事件契约](../../contracts/routes-and-events.md#4-runtimeevent-观测契约)
- [交互提交收束与话题按需创建](./interaction-submission-and-topic-on-demand.md)：2026-11-06，PR #186；[任务进程](../../workspace/task-process.md)、[能力层](../../workspace/capability.md)、[Import Bus](../../system/import-bus.md)
- [WorkspaceAsset 的归属拆分](./workspace-asset-ownership-split.md)：2026-11-06，PR #185；[WorkspaceAsset](../../workspace/assets.md#3-身份与归属)、[身份与授权](../../workspace/identity-and-authorization.md)
- [Import Bus 的授权移入能力层](./import-bus-authorization-in-capability-layer.md)：2026-11-06，PR #184；[Import Bus](../../system/import-bus.md#41-认证与授权)、[能力层](../../workspace/capability.md)
- [统一身份授权入口](./unified-identity-authorization-entry.md)：2026-11-06，PR #184；[身份与授权](../../workspace/identity-and-authorization.md#4-操作授权)、[认证与访问登记](../../workspace/authentication.md#3-工作-actor)
- [HTTP 管理面的管理凭据](./http-management-credential.md)：2026-11-05，PR #182；[认证与访问登记](../../workspace/authentication.md#1-两阶段认证)、[安装与启动](../../help/setup.md#43-启动后端)
- [dsh 子 Agent 会话不再独立导入，交回的消息进入父会话的一轮](./dsh-subagent-sessions.md)：2026-11-02，提交 4a16b46a；[Import Bus](../../system/import-bus.md#93-轮次的切分与映射)、[数据模型](../../architecture/data-model.md#49-交互记录turnevent-与-interactionpayload)
- [模型选择统一为 ModelSelection，组件模型只经注册表解析](./llm-config-retirement.md)：2026-11-01，PR #167；[System 配置与注册表](../../system/configuration.md#3-registry-解析)、[System 组合根](../../system/composition.md#13-llm-bundle)
- [DeepSeek Harness 插件接入](./dsh-plugin-integration.md)：2026-11-01，PR #158；[Import Bus](../../system/import-bus.md#9-deepseek-harness-插件)、[接入 DeepSeek Harness](../../help/deepseek-harness-plugin.md)

## v0.7.2

- [v0.7.2 版本收尾审计](./v0.7.2-release-closeout-audit.md)：2026-11-01，PR #156；[PROJECT](../../PROJECT.md)
- [一个话题提取多条记忆](./v0.7.2-multi-memory-extraction.md)：2026-11-01，PR #155；[Patchouli 生成](../legacy-architecture/patchouli/generation.md#31-mode-a被动观察--archive)
- [查重与更新：先落库再合并](./v0.7.2-dedup-merge.md)：2026-10-31，PR #154；[Patchouli 生成](../legacy-architecture/patchouli/generation.md#4-查重与合并)、[读取视图与写入意图](../../workspace/read-view-and-write-intents.md)
- [plugin 模式开放 WRITE 与 UPDATE](./v0.7.2-plugin-write-update.md)：2026-10-31，PR #152；[MCP 记忆访问](../../contracts/mcp.md)、[Import Bus](../../system/import-bus.md#47-写入与读当前话题时确定话题)
- [生成材料修正与 Topic 之后的原始证据保存](./v0.7.2-generation-material-and-raw-evidence.md)：2026-10-31，PR #150；[感知与短期话题](../legacy-architecture/patchouli/perception.md)、[Patchouli 生成](../legacy-architecture/patchouli/generation.md)

## v0.7.1

- [v0.7.1 版本收尾审计](./v0.7.1-release-closeout-audit.md)：2026-10-30，PR #148；[PROJECT](../../PROJECT.md)
- [工具解析链路重写：`TurnEvent` 作为唯一的交互原子事件](./v0.7.1-tool-call-parsing-chain.md)：2026-10-30，PR #147；[数据模型](../../architecture/data-model.md)、[感知与短期话题](../legacy-architecture/patchouli/perception.md)
- [推理模型的空闲卸载与按需加载](./v0.7.1-model-idle-unload.md)：2026-10-29，PR #144；[Patchouli](../legacy-architecture/patchouli/overview.md#41-模型驻留与空闲卸载)
- [记忆访问：Claude Code 经 MCP 工具检索与读取记忆](./v0.7.1-memory-access-mcp.md)：2026-10-29，PR #143；[MCP 记忆访问](../../contracts/mcp.md)、[认证与访问登记](../../workspace/authentication.md)
- [Import Bus 重设计：以 Claude Code 对话回流为第一条真实路径](./v0.7.1-import-bus-redesign.md)：2026-10-21，PR #137；[Import Bus](../../system/import-bus.md)

## v0.7.0

- [v0.7.0 版本收尾审计](./v0.7.0-release-closeout-audit.md)：2026-10-19，PR #135；[PROJECT](../../PROJECT.md)
- [执行线程的正式定义](./v0.7.0-execution-thread-definition.md)：2026-10-19，PR #133；[执行线程](../../workspace/execution-threads.md)
- [任务进程拥有执行流](./v0.7.0-task-process-owned-execution.md)：2026-10-19，PR #133；[任务进程](../../workspace/task-process.md)
- [LLM 访问收敛到 infrastructure 服务接口](./v0.7.0-llm-access-port.md)：2026-10-18，PR #129；[System 组合根](../../system/composition.md#13-llm-bundle)、[Agent Runtime](../../alice/agent-runtime.md#4-模型选择与-mtp-生成器)
- [异常体系与边界错误呈现收敛](./v0.7.0-error-model-convergence.md)：2026-10-18，PR #128；[错误模型](../../contracts/error-model.md)
- [提示词编译前移至任务进程](./v0.7.0-cpu-prompt-compilation.md)：2026-10-17，PR #127；[CPU 契约](../../contracts/subsystem-contracts.md#41-cpu-端口)、[任务进程](../../workspace/task-process.md#51-主动链路)
- [Alice 与 agent_runtime 结构重构](./v0.7.0-alice-agent-runtime-restructure.md)：2026-10-17，PR #127；[Alice](../../alice/README.md)、[Agent Runtime](../../alice/agent-runtime.md)
- [Alice 会话压缩](./v0.7.0-alice-session-compaction.md)：2026-10-17，PR #126；[Agent Runtime](../../alice/agent-runtime.md)、[会话资源](../../workspace/sessions.md)
- [会话与 Alice 迁移](./v0.7.0-conversation-session.md)：2026-10-15，PR #122；[会话资源](../../workspace/sessions.md)、[Chat 视图](../../frontend/chat-view.md)
- [写入意图实时派发](./v0.7.0-intent-inflight-dispatch.md)：2026-10-13，PR #120；[读取视图与写入意图](../../workspace/read-view-and-write-intents.md)、[MTP 契约](../../contracts/mtp.md)
- [总线路由类型化与 mypy 门禁](./v0.7.0-typed-bus-routes.md)：2026-10-12，PR #117；[运行时机制](../../components/runtime-and-bus.md)、[路由与事件](../../contracts/routes-and-events.md)
- [执行线程层](./v0.7.0-execution-thread-layer.md)：2026-10-11，PR #116；[执行线程](../../workspace/execution-threads.md)
- [线程 context 取代执行凭据](./v0.7.0-thread-context.md)：2026-10-11，PR #115；[执行线程](../../workspace/execution-threads.md)
- [Agent 操作白名单](./v0.7.0-agent-operation-whitelist.md)：2026-10-11，PR #114；[能力层](../../workspace/capability.md)、[MTP 契约](../../contracts/mtp.md)
- [能力层分层：root API 与 actor API](./v0.7.0-capability-surface-split.md)：2026-10-10，PR #113；[能力层](../../workspace/capability.md)
- [Alice 的能力层调用迁移](./v0.7.0-alice-capability-migration.md)：2026-10-09，PR #111；[能力层](../../workspace/capability.md)、[Alice](../../alice/README.md)
- [写入意图登记迁入 workspace 与读取缓存失效](./v0.7.0-intent-registry-and-read-cache.md)：2026-10-07，PR #109；[读取视图与写入意图](../../workspace/read-view-and-write-intents.md)
- [身份与访问体系第二批](./v0.7.0-identity-access-batch-2.md)：2026-10-04，PR #107；[身份与授权](../../workspace/identity-and-authorization.md)
- [A1 访问边界返工](./v0.7.0-a1-access-boundary-rework.md)：2026-10-04，PR #106；[身份与授权](../../workspace/identity-and-authorization.md#2-访问边界两阶段认证与两阶段授权)、[认证与访问登记](../../workspace/authentication.md)
- 任务进程方向的五批：[落位与进程标识](./v0.7.0-task-process-table.md)、[prepare 拆分与 CPU 输入清单](./v0.7.0-task-process-prepare-split.md)、[结算阶段的中立输入](./v0.7.0-task-process-finalize-neutral-input.md)、[CPU 端口与测试 CPU](./v0.7.0-task-process-cpu-port.md)、[命令只解析不执行](./v0.7.0-task-process-command-parse-only.md)：2026-09-28 至 10-01，PR #105；[任务进程](../../workspace/task-process.md)、[Gateway 全局命令](../../gateway/commands.md)
- [A2-P 记忆内容版本与 Lifecycle](./v0.7.0-a2-pre-memory-version-and-lifecycle.md)、[A2-P 时间语义与可控时钟](./v0.7.0-time-semantics-and-controllable-clock.md)：2026-09-24，PR #102；[数据模型](../../architecture/data-model.md)、[Lifecycle](../legacy-architecture/patchouli/lifecycle.md)
- [A1 Workspace 访问边界与授权](./v0.7.0-a1-workspace-access-boundary.md)：2026-09-19，PR #100；[身份与授权](../../workspace/identity-and-authorization.md#2-访问边界两阶段认证与两阶段授权)

## v0.6.2

- [v0.6.2 版本收尾审计](./v0.6.2-release-closeout-audit.md)：2026-09-14，PR #99；[PROJECT](../../PROJECT.md)
- [W1 Chat Attachments](./v0.6.2-w1-chat-attachments.md)：2026-09-14，PR #97；[Chat 附件链路](../../system/attachments.md)
- [Workspace Runtime 聚合与缓存所有权迁移](./v0.6.2-workspace-runtime-cache-migration.md)：2026-09-13，PR #98；[读取视图与写入意图](../../workspace/read-view-and-write-intents.md)、[System 组合根](../../system/composition.md)
- [用户身份上下文与裸 user_id 兼容投影收敛](./v0.6.2-identity-projection-cleanup.md)：2026-09-06，PR #96；[身份与授权](../../workspace/identity-and-authorization.md)
- [V1 Memory 与 Artifact Legacy 数据迁移及 legacy 分支删除](./v0.6.2-v1-memory-legacy-migration.md)：2026-09-06，PR #96；[数据模型](../../architecture/data-model.md)、[MemoryLibrary](../legacy-architecture/patchouli/memory-library.md)
- [Perception Topic Buffer 边界重组](./perception-topic-buffer-boundary-refactor.md)：2026-09-05，PR #95；[感知与短期话题](../legacy-architecture/patchouli/perception.md)
- [ShortTermMemoryStore 边界收敛](./short-term-memory-store-boundary-cleanup.md)：2026-09-02，PR #95；[MemoryLibrary](../legacy-architecture/patchouli/memory-library.md)
- [W0 Workspace MVP](./v0.6.2-workspace-mvp.md)：2026-09-01，PR #94；[Workspace](../../workspace/README.md)

## v0.6.1 及更早

- [Local Work Queue Runtime](./v0.6.1-local-work-queue-runtime.md)：2026-08-16，PR #88；[运行时机制](../../components/runtime-and-bus.md)
- [RuntimeEvent 生产端发布抽象重构](./runtime-event-publishing-refactor.md)：2026-08-13，PR #86，部分落地；[RuntimeEvent 观测契约](../../contracts/routes-and-events.md#4-runtimeevent-观测契约)、[生产端迁移 Todo](../../governance/observability/logs-and-events.md)
- [Chat Run 取消重构最小闭环](./chat-run-cancellation-unified.md)：2026-08-05，PR #82；[任务进程](../../workspace/task-process.md)
- [Alice 父子 Agent 进程调度流程收口](./alice-parent-child-run-scheduler.md)、[Alice Agent Runtime 控制流重构](./alice-agent-runtime-control-flow-refactor.md)：2026-08-03 至 08-05，PR #81；[Alice](../../alice/README.md)、[Agent Runtime](../../alice/agent-runtime.md)
- [文档体系迁移清单](./documentation-migration-inventory.md)：2026-07-30，PR #78；[文档治理规范](../../DOCUMENTATION.md)
- 文档迁移逐篇审计：[清单第 4～6 节](./documentation-migration-audit-sections-4-6.md)、[第 7 节](./documentation-migration-audit-section-7.md)、[第 8 节](./documentation-migration-audit-section-8.md)、[第 9～10 节](./documentation-migration-audit-sections-9-10.md)、[`docs/mod`](./documentation-migration-audit-docs-mod.md)、[最终收口](./documentation-migration-finalization-audit.md)：2026-07-29，PR #77
- [历史实施计划](./implementation/README.md)：原 `docs/mod/` 迁入的已完成或被替代的实施稿

## 删除的计划

未完成实施即作废的计划不进入本目录，直接删除，历史由版本控制保留：

- v0.7.0 期间删除的 A2 未完成部分、A5、A6、WRX-0 清单与计划 A 协调入口与边界宪章：删除前的最后版本见 commit `dda9d9d`，处置记录见 commit `6add90f` 版本的《Workspace 网络与任务进程架构》Idea 第 5.5 节；
- 占位计划“话题折叠、Actor 上下文与原始证据统一改造”：2026-10-01 退回 Idea 后删除，删除前的最后版本见 commit `74b5056`，后台部分并入 [Page Folding Raw Evidence](../../ideas/PatchouliPageFoldingRawEvidenceDesign.md)，前台部分并入[长时间运行 Agent 的 Turn 内上下文折叠](../../ideas/long-running-agent-intra-turn-context-folding.md)；
- 未成型的计划“记忆核心：评测集”：它不对应一个 PR，而是随每次评测增长的评测方法与读数，2026-12-11 改为单独的 Evaluation 目录后删除，删除前主线上的最后版本见 commit `f7b65edb`。评判方式、各层的覆盖与未排期的评测工作并入[记忆评测](../../evaluation/memory-evaluation.md)，每次评测的读数写成同目录的评测记录，外部评测集并入[记忆评测集调研](../../research/memory-evaluation-benchmarks-survey.md)。
