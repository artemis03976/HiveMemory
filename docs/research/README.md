---
title: Research
status: current
owner: project
scope: external-systems-papers-and-technical-research
last_reviewed: 2026-12-29
---

# 调研资料

本目录集中保存对外部 Memory、Agent 系统、harness、论文和相关技术方案的调研需求与报告。需求规定研究范围、问题、取证与交付要求；报告积累来源、版本、机制比较、实验结果及对 HiveMemory 的启发。报告中的外部能力和适配建议不代表 HiveMemory 已有能力或已作出的设计决定。

调研同样遵守[文档治理规范](../DOCUMENTATION.md)的事实与计划分离和晋升门禁；本目录特有的规则见下文“编写规则”一节。

## 调研需求

| 需求 | 对应报告与验证状态 |
|:---|:---|
| [外部 harness 接口调研需求](./harness-interface-survey.md) | [2026-10-20 调研快照](./harness-interface-survey-snapshot.md)已完成资料调研；模型实测待验证，随 controller 模式退回候选方向暂缓（2026-10-20）。 |
| [DeepSeek Harness 插件接入调研需求与报告](./deepseek-harness-plugin-survey.md) | 同文第 7 节已形成 2026-11-01 证据快照；27 项能力、hook 对应、路径比较与接入要求已核对，无真实凭据机制探针通过。接入路径由 owner 选为原生插件，已于 2026-11-01 实施（[归档计划](../archive/plans/dsh-plugin-integration.md)）。 |
| [Codex 插件接入调研需求与报告](./codex-plugin-survey.md) | 同文第 7 节已形成 2026-11-07 证据快照；固定 rust-v0.167.0，32 项能力、hook 对应、两条路径与原生记忆共存已作答。2026-11-08 以同版本 CLI 在 Windows 原生补做机制实测（第 7.9 节，模拟模型与 MCP）；中断、fork/回退、桌面版与真实后端仍未实测。接入路径由 owner 选为沿用 Claude Code 的形态（2026-11-08）。 |
| [pi 插件接入调研需求与报告](./pi-plugin-survey.md) | 同文第 7 节已形成 2026-11-07 证据快照；固定 v1.5.0，31 项能力、事件对应、三条路径与会话树影响已作答。2026-11-08 以同版本在 Windows 原生补做机制实测（第 7.8 节，模拟模型与服务）；界面显示、强制结束、并发进程与真实后端仍未实测。接入路径由 owner 选为扩展自带记忆工具，与 dsh 相同（2026-11-08），已实施（[归档计划](../archive/plans/pi-plugin-integration.md)）。 |

## 报告索引

| 主题 | 报告 | 证据日期 | 范围与验证边界 |
|:---|:---|:---|:---|
| Agent harness 接口与接入 | [外部 harness 程序化接口调研快照](./harness-interface-survey-snapshot.md) | 2026-10-20 | Codex、Claude Code、pi 与 ACP；接口对比、会话、取消、输入、权限、MCP 与许可。资料核对及本地版本/离线 schema 检查；模型实测待验证。调研需求见[外部 harness 接口调研需求](./harness-interface-survey.md)。 |
| Agent harness 插件接入 | [DeepSeek Harness 插件接入调研](./deepseek-harness-plugin-survey.md#7-调研结果) | 2026-11-01 | dsh 0.2.2-alpha.2 固定源码、插件/MCP/会话/skill 与 HiveMemory 适配要求；本地脚本化模型及 HTTP MCP 探针通过；之后选定原生插件并实施（[归档计划](../archive/plans/dsh-plugin-integration.md)）。 |
| Agent harness 插件接入 | [Codex 插件接入调研](./codex-plugin-survey.md#7-调研结果) | 2026-11-07、2026-11-08 | rust-v0.167.0 固定源码与当日官方文档；插件、可信参数改写、终态/历史读取、Windows 与原生记忆。2026-11-08 在 Windows 原生以模拟模型与 MCP 实测安装、两份清单并存、hook 信任、参数改写、审批、会话记录、续会话与子 Agent；中断、fork/回退与间接调用回声仍有边界。 |
| Agent harness 插件接入 | [pi 插件接入调研](./pi-plugin-survey.md#7-调研结果) | 2026-11-07、2026-11-08 | v1.5.0 固定源码/文档；原生扩展、内建 MCP、参数改写、最终空闲事件、会话树与 Honcho 样本。2026-11-08 在 Windows 原生以模拟模型与服务实测本地包安装、工具注册时机、事件顺序与结束原因、`appendEntry` 与回溯、技能展开、`/tree`、fork 与 clone、非交互退出；界面显示与并发进程仍有边界。 |
| Agent 上下文与记忆管理 | [Agent Harness 会话压缩技术调研](./agent-context-compaction-research.md) | 2026-10-16 | Claude Code、Codex、Hermes、pi、OpenCode V2 的固定源码/文档快照；预算、历史投影、检查点、取消与恢复。保留当时的适配建议，未做真实长会话质量对比。 |
| 记忆系统设计 | [记忆核心的外部参考](./memory-core-external-references.md) | 2026-11-14、2026-11-15 | 八个记忆项目的写入路径与保存形态（依据 DeeperResearch 工作区的调研报告，不是源码）、VCPToolBox 的 Rust 运行时与 OneRing（基线 `73fd165`）、Anthropic 与 Perplexity 的文章、Obelisk 与 Nowledge Mem（仓库说明、演讲材料与论文摘要）；为 v0.8 记忆核心的讨论供料 |
| 记忆系统设计 | [从 Routed Continual Learning 看经历的组织与记忆维护](./routed-continual-learning.md) | 2026-12-28 | 核对论文 v1 的方法与实验，按图 5 分任务比较历史分组和机制选择的收益。讨论跨话题取材与维护的驱动方式，整合归属哪一层仍开放。未核对论文源码或复现实验。 |
| 记忆系统设计 | [从 SkillCompiler 看流程性记忆的提炼与选择性编译](./skillcompiler-procedural-memory.md) | 2026-12-29 | 核对论文 v1 正文与附录，用测试结果比较的例子推演怎样从 Agent 执行轨迹提炼流程、编译并验证其中的确定步骤。未核对作者源码或复现实验。 |
| Agent 上下文与记忆管理 | [GrepMem 无索引历史回查调研与适配备忘](./grepmem-lossless-history-recall.md) | 2026-11-28 | 论文 *Forget Freely, Grep Later*（`arXiv:2611.25123v1`，2026-11-18）全文与附录核对；有损压缩配无损纯文本日志与 `grep_history`、五项基准与 RL 对比、与 HiveMemory v0.8.1 进展目录的对照及话题内 `grep` 适配备忘（未复现源码与实验）。 |
| 话题路由 | [Decision Model 技术调研与 HiveMemory 话题路由评估](./decision-models-for-topic-routing.md) | 2026-11-29 | 核对 Jev、Gemini Decision 1、OpenAI Decisions 的接口与公开实验，对照 v0.8.1 路由契约、历史误并案例和 36 项本地测试，提出区分误并、误拆与候选缺失的回放方法。真实模型路由质量待测。 |
| 记忆评测 | [记忆评测集调研](./memory-evaluation-benchmarks-survey.md) | 2026-11-16 | 对话记忆与 agent 工作流的公开评测集：测什么、规模、发布与已知问题。依据论文摘要与数据页，没有读全文，也没有复现数字；MERIT 一行另按代码仓库核对（2026-12-10）。HiveMemory 的选用与读数见 [Evaluation](../evaluation/README.md)。 |
| 检索 | [单向量嵌入检索的结构性限制与使用信号](./single-vector-retrieval-limits-and-usage-signals.md) | 2026-12-10 | 单向量相似度检索的结构性限制、查询与文档两侧的改写、隐式反馈与去偏的论文结论（一篇读了方法一节，四篇核对摘要与主要结论，其余未逐篇核对），以及 2026-12-09 在本机对三个嵌入模型做的查询长度对照试验（替身数据）。 |

新报告按主题加入本索引；Memory 系统设计、Agent 架构、检索与存储、论文与算法等方向均可在此积累。报告增多后再按稳定主题拆分子目录。

## 与其他目录的关系

| 内容 | 归属 |
|:---|:---|
| 外部系统或论文的实际调研、横向比较与实验记录 | 本目录 |
| 独立的调研需求、取证范围与交付要求 | 本目录，与对应报告相互链接 |
| HiveMemory 的开放假设、架构类比与候选设计 | [Ideas](../ideas/README.md) |
| 已决定要做的设计与实施方案 | [Plans](../plans/README.md) |
| 对 HiveMemory 自身治理问题的代码调查和风险基线 | [Governance Baselines](../governance/baselines/README.md) |
| HiveMemory 自身的评测方法与每次评测的读数 | [Evaluation](../evaluation/README.md) |
| HiveMemory 当前职责、契约与实现行为 | [项目总览](../PROJECT.md)中的当前设计入口 |

AE2 架构类比、TDA 研究假设等仍保留在 Ideas，由各自文档继续维护开放问题。

## 编写规则

**状态与元数据**：

- 报告编写时使用 `draft`，形成可引用的调研快照后使用 `baseline`，并填写 `snapshot_at`、`owner`、`scope`、`last_reviewed` 和相关文档入口；不使用 Idea 的 `horizon`。`snapshot_at` 是证据日期，`last_reviewed` 可以记录后来的分类或链接维护，不代表重新核验过外部系统。引用历史 HiveMemory 代码时，以 `source_commit` 标明对应的本地代码基线。
- 调研需求编写中使用 `draft`，有效时使用 `current`。需求的 `current` 只表示范围、取证和交付要求有效，不表示报告、实测或验收已经完成；未实测和未知项仍须保留。

**每份报告至少说明**：

- 研究问题、对象、范围和取证方法；
- 来源链接、版本或固定提交、访问日期与 `snapshot_at`；
- 已确认的外部事实、比较结果与关键限制；
- 文档声明、源码核对、实际运行分别验证了什么，未实测或无法确定的项明确标出；
- 对 HiveMemory 的适配分析、可借鉴之处与不适用边界；
- 仍需验证的问题，以及承接活动设计的 Idea、Plan 或其他相关文档。

**与本项目设计的边界**：调研可以记录分析和建议，但必须与外部事实区分；它不代表路线图承诺、owner 决定或 HiveMemory 当前能力。持续演进的本项目候选设计、目标接口和实施步骤放在 Idea 或 Plan，不能借本目录绕过晋升门禁。调研需求与对应报告同存于本目录并相互链接，发起调研的 Idea、Plan 或治理文档保留背景与入口；主要内容是开放假设或架构类比的文档归属 Idea。

**命名与冻结**：报告按主题使用英文小写 kebab-case 文件名。同一主题需要重新调查时，另建带日期的快照并注明替代关系，保留旧证据的时间边界。已冻结的报告只修复事实错误、断链和追溯元数据；外部项目发布新版本或本项目完成相应功能，都不构成改写旧调研结论的理由。`baseline` 只表示冻结已取得的证据与未知项，不表示所有实测均已完成。
