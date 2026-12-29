---
title: 执行环境
status: idea
horizon: long-term
owner: project
scope: execution-unit-selection-harness-permissions-cpu-outputs-and-shared-agent-runtime
code_paths:
  - src/hivememory/workspace/contracts/
  - src/hivememory/workspace/process/
  - src/hivememory/alice/interface/
  - src/hivememory/agent_runtime/
  - src/hivememory/infrastructure/llm/base.py
  - src/hivememory/server/models/chat.py
related_docs:
  - docs/architecture/decisions/0010-task-process-and-replaceable-executors.md
  - docs/ideas/memory-write-side.md
  - docs/ideas/fifth-generation-architecture.md
  - docs/archive/ideas/execution-thread-definition.md
  - docs/ideas/task-process-table-and-registration-entry.md
  - docs/ideas/external-actor-registration-and-runtime-access.md
  - docs/ideas/external-session-and-topic-projection.md
last_reviewed: 2026-12-28
---

# 执行环境

## 0. 文档性质

执行环境的可替换性涉及两个问题。第 1、2 节讨论用户选择哪个执行单元来运行 Agent，涉及身份组合、CPU 输出和外部 harness 的工具权限。第 3 节讨论项目内部怎样驱动一次模型调用或一段 Agent 循环，以及如何替换模型使用工具的协议。两处选择可以分别演进。候选设计标“候选”，当前的 CPU 边界见[子系统公共契约](../contracts/subsystem-contracts.md#4-cpu-端口与-alice-实现)。

- **理念与用语**：理念见[第五代架构 Idea](./fifth-generation-architecture.md)第 3.3 节“执行者可以替换”；执行一侧的用语（CPU、执行单元、驱动、执行线程、操作适配器、请求入口）见同文第 2 节。
- **编号**：前提与问题沿用原编号；前提 2 与 T-5b（跨 Workspace 目标的表达）在[身份与访问体系 Idea](./identity-and-access-model.md#7-受限穿透访问)第 7 节。

## 1. 前提

**前提 9：agent 与执行环境解耦**。外部 harness 不是一个单独的 agent，而是一个执行环境（执行环境即执行单元面向用户的称呼）。理论上可以在外部 harness 之上再应用 Agent Profile（例如作为系统提示词），外部协议是否支持另当别论。用户在前端或任何交互环境中分别选择要使用的 agent 与执行环境。

- 分析：agent 的身份、访问登记、记忆可见性与权限都只跟随 agent，由 HiveMemory 强制执行，与执行环境无关；更换执行环境不改变 agent 能看到什么、能做什么。
- 分析：Profile 中的执行参数（人设提示词、`model`、`temperature`、`top_p`）能否生效取决于执行环境，对外部 harness 只能尽力应用；应用结果的承载见第五代架构 Idea P-10a。按 ACP 仓库文档（2026-10-06 核对），`session/new` 的参数为 `cwd`、`mcpServers` 等，未见系统提示词字段；模型只能在 harness 自己声明的配置项（`configOptions` 中 `category` 为 `model` 的选项）中经 `session/set_config_option` 选择。人设只能作为首轮 prompt 内容或各 harness 私有的扩展注入，约束力弱于系统提示词。
- 分析：Alice 成为可选的执行环境之一；同一个 Agent Profile 可以在不同执行环境中运行，便于对照评估。交互记录或记忆来源可以记录所用的执行环境，作为观测与评估信息；来源不参与授权。
- 这一条决定了[外部 Actor Idea](./external-actor-registration-and-runtime-access.md#e-6-actor-与执行单元的对应) E-6a。

**前提 10：执行环境的选择**。只有用户能选择执行环境，并且只能在对话开始前选择。

- 选择执行环境不是 workspace 的能力：不设对应的 actor 操作，能力层也不提供这一方法，actor 无法在执行中选择或更换执行环境；
- owner 倾向：它大概率成为系统层级的控制，在 CPU 分配时决定实际使用的 backend（T-8）；
- 执行环境在对话内固定，CALL 派生的子线程无法为自己选择另一个执行环境；据此外部 Actor Idea E-6b 不允许 CALL 的目标位于另一个执行单元，一个任务进程只对应一个执行单元。

**前提 11：CPU 由执行身份与执行环境动态组装**。以 AE2 的视角，一个 CPU 归属于一张网络；但 agent 的定义是全局的，它作为工作者进入 Workspace（Agent Profile 不按 Workspace 分目录，见 [MemoryLibrary](../patchouli/memory-library.md#图纸文件)），所以 CPU 不是 Workspace 预先持有的固定实体，而要在使用时组装，大致是执行身份加执行环境。

- 现状：CPU 分配只组装了其中一半：进程注册时认证执行者，PREPARE 解析它的 Profile，CPU 分配把图纸、操作快照与编译好的提示词交给唯一的 CPU 端口（当前为 Alice，[任务进程](../workspace/task-process.md#6-cpu-分配)第 6 节）。执行环境只有一个，另一半还没有可选项；它从哪里来由 T-8 的承载位置决定，组合是否有效由 T-7 决定。
- 分析：[AE2 Idea](./ae2-hivememory-architecture-analogy.md#33-alice-与-crafting-cpu) 第 3.3 节把 Alice 类比为 Crafting CPU。按本条，“CPU 属于网络”在 HiveMemory 中对应组装出来的 CPU 在一个 Workspace 中工作，而不是 Workspace 拥有 CPU。

## 2. 开放问题

每个问题只列出选项及其影响，选项顺序不代表倾向。只有 Alice 一个执行环境时，选择机制没有可验收的对象；前提 9、10 已确定执行环境与 agent 的关系，之后接入外部执行环境不需要再改动拓扑。controller 模式是候选方向；重新排期时，T-7、T-8、T-11 阻塞首个外部驱动的纯文本闭环，T-10 在出现工具事件的步骤之前决定（[外部 Actor Idea](./external-actor-registration-and-runtime-access.md#controller-模式的步骤分析退回候选方向)）。plugin 模式下 HiveMemory 不选择执行环境，本文的问题都不涉及。

### T-7 agent 与执行环境组合的有效性

按前提 9，用户分别选择 agent 与执行环境，并非每个组合都有效。例如 Profile 指定的模型不在 harness 声明的模型配置项中；harness 无法注入人设；执行环境要求的工作目录等条件不满足。

- **T-7a 校验时点**：注册入口创建进程之前 / PREPARE 开始时，在预检索之前（与 Profile 解析当前的时点相同） / 执行开始后由执行单元报告 / 其他。影响：Profile 属于 CPU 分配，但在 PREPARE 开始时解析，是因为主线程以这份图纸派生，预检索与已有话题的确认都由主线程执行（[任务进程 Idea](./task-process-table-and-registration-entry.md) 2.2）；PREPARE 不建立话题（[任务进程](../workspace/task-process.md#53-话题何时确定)第 5.3 节），它的副作用是预检索与已有话题的驻留刷新，组合在 PREPARE 之后才被判定无效，会留下这些副作用。
- **T-7b 无法完全应用时的处理**：拒绝请求 / 降级运行并报告未生效的项（第五代架构 Idea P-10a） / 按 Profile 字段区分：模型不可用时拒绝，人设无法注入时降级 / 其他。

### T-8 执行环境选择的承载与系统层级的控制

前提 10 已决定只有用户能选择执行环境、只能在对话开始前选择，且不是 workspace 的能力；owner 倾向由系统层级控制。现在 chat 请求只携带 `agent_id`，组合根只注入 Alice 一个执行单元。

- **T-8a 选择的承载位置**：作为会话的属性在对话开始时确定，此后各任务进程从会话取得 / 每次请求都携带，由入口校验它与对话开始时的选择一致 / 其他。影响：会话模型见[外部会话与 Topic 投影 Idea](./external-session-and-topic-projection.md#01-会话模型与-topic-池) 0.1；无论哪一项，选择都要作为任务参数到达 CPU 分配，并记入进程记录（[任务进程 Idea](./task-process-table-and-registration-entry.md) 2.3）。
- **T-8b 默认值**：系统默认的执行环境（当前为 Alice） / Agent Profile 中声明的偏好 / 用户设置 / 其他。影响：由 Profile 声明偏好会让 agent 与执行环境重新部分耦合（前提 9）。
- **T-8c 系统层级控制的形态**：哪些执行环境可用、对哪些用户可用：由 System 在启动时随 harness 登记的执行侧面装载（[外部 Actor Idea](./external-actor-registration-and-runtime-access.md) 1.2、E-1），CPU 分配按用户的选择取得驱动 / 按用户登记可用的执行环境 / 其他。影响：向前端列出可选执行环境的接口属于 System 层面的 API，不经 workspace（[能力层](../workspace/capability.md#1-三个调用面)第 1 节）。

### T-10 CPU 输出与会话历史的词汇归属

**背景**：CPU 的输入侧已经中立：HiveMemory 的提示词内容在 CPU 边界前编译定稿，CPU 只负责布局与自身的工具教学、历史管理（[子系统契约](../contracts/subsystem-contracts.md#41-cpu-端口)第 4.1 节）。会话历史也已经中立：两种来源写出同形的 `TurnEvent`，下游不判断来源（[数据模型](../architecture/data-model.md)）。输出侧还有两处以 Alice 的词汇为准，外部执行环境接入后没有自己的位置：

- **交互事件**：CPU 经事件 sink 推送 `dict[str, Any]`，进程把字典原样转交客户端 SSE，不做解释。前端依赖的 `token`、`mtp_start`、`mtp_result`、`sub_agent_start`、`sub_agent_end`、`context_compaction` 及其字段由 Alice 的交互输出端口定义（[路由与事件契约](../contracts/routes-and-events.md#25-cpu-端口与交互输出)第 2.5 节），名称本身带着 MTP 与 CALL 的概念；
- **失败原因**：`CPUFailureReason` 中的 `compaction_failed`、`turn_context_budget_exceeded` 描述 Alice 自己的会话压缩与轮内守卫。controller 模式下 harness 自管上下文与压缩（[外部 Actor Idea](./external-actor-registration-and-runtime-access.md#11-两种接入模式owner2026-09-27) 1.1），这类原因无从产生，其他失败也没有对应的中立分类。

进程封口、会话写入与 finalize 依赖的 `CPUExecutionResult` 字段（`status`、`final_text`、`turn_events` 的结构、`has_output`）已经是类型化契约，不在本问题范围内。

- 选项：
  - workspace 定义中立的交互事件与失败原因，各执行单元映射过去，进程把中立事件投影为 SSE；
  - 把 Alice 现有的词汇定为公开契约，外部驱动翻译为同一词汇，无法提供的事件缺省，失败原因只使用适用的值；
  - 各执行环境声明自己的词汇，进程透传并标注来源，前端与下游按执行环境分别解释；
  - 其他。
- 影响：第一项需要迁移 SSE 契约与前端，Alice 的流式适配器改为产出中立类型，Alice 特有的信息（MTP 原文、CALL 边界、压缩阶段）要么进入中立模型的扩展字段，要么只留在 Alice 内部；第二项不改现有代码与前端，但事件名称与外部 harness 的概念不符，翻译规则按 harness 分别维护；第三项让前端与下游都要随每个新执行环境改动，与前提 9“更换执行环境不改变 agent 能看到什么”的取向相悖。server 层与 SSE 投影脱节的既有模型见 [v0.7.0 代码收敛清单](../archive/todo/v0.7.0-code-convergence.md)第 1.5 条。
- 决定的时点：只有 Alice 一个执行环境时，三项的可观察行为相同；纯文本闭环只回传正文与终态字段，三项的行为仍然相同；harness 主动使用记忆后，能力层操作出现在交互事件中，需要在 controller 模式的驱动计划之前决定。

### T-11 harness 自身工具的权限应答与工作目录

**背景**：controller 模式下外部 harness 继续使用自己的工具和执行环境（[ROADMAP](../ROADMAP.md) 第 5.6 节），编码类 harness 的工具会修改文件、执行命令，作用于工作目录。harness 在执行这类工具前可能请求授权，例如 ACP 的 `session/request_permission` 由客户端应答（外部 Actor Idea E-5 的依据）；由执行单元无人值守地驱动 harness 时，没有人直接回答这些请求。这关系到 HiveMemory 把宿主机的哪些部分交给 harness。

- **T-11a 权限请求的应答**：驱动一律拒绝 / 按 harness 登记中配置的策略自动应答 / 转交 HiveMemory 前端由用户确认 / 其他。影响：一律拒绝最保守，但编码类任务可能无法完成；自动允许等于把宿主机交给 harness 的工具，需要与[执行安全治理](../governance/security/identity-and-execution-safety.md)中受信任执行与强隔离的区分一致；转交用户需要新的交互事件和等待语义，与 T-10 以及停止时的取消（任务进程 Idea Q-8b）相关。
- **T-11b 工作目录**：在 harness 登记中固定一个目录 / 按 Workspace 或会话分配独立目录 / 用户选择执行环境时指定 / 其他。影响：工作目录是 T-7 中组合有效性的条件之一，指定位置与 T-8a 的承载位置相关；按会话分配需要定义目录的创建、保留与清理。

## 3. Agent Runtime 与可替换的执行环境（远期候选）

**项目内部的 Agent 能否共用单步执行和循环驱动，同时各自决定模型怎样使用工具？** 即使用户只能选择 Alice 一个执行单元，这个问题也存在。Patchouli 的[馆长](./memory-write-side.md#13-patchouli-共享的模型执行引擎-librarian)写短期进展只需调用一次模型，自主复核知识时则可能反复查阅原文、对照记忆和提出修订。

### 3.1 为什么不能直接复用现有循环

v0.7.0 将对话任务交给 Workspace 进程推进，[CPU 端口](../architecture/decisions/0010-task-process-and-replaceable-executors.md)让进程可以独立于 Alice 管理任务。执行单元内部仍有另一层绑定。[包分层](../../tests/unit/architecture/test_package_layers.py)把 `agent_runtime` 与 Alice 视为同一个子系统。[`MTPGenerator`](../../src/hivememory/agent_runtime/model/generator.py) 为请求设置 MTP 停止符，[`AgentLoopExecutor`](../../src/hivememory/agent_runtime/loop.py) 推进 Alice 的帧，遇到 CALL 就挂起交还 Alice 编排。让馆长直接运行在这个循环里，会把 Patchouli 的内部工具和写入过程带进 Alice 的帧。

例如，模型只返回正文时，Alice 在没有 MTP 指令的情况下可以结束当前帧。原型 `18154947` 的[馆长循环（重建前）](../archive/legacy-architecture/patchouli/generation.md#馆长)要求模型通过 `finish` 表示完成，收到纯正文会耗用一步、反馈错误并在预算内继续。一次回复还能带来多个工具调用，分别消耗步数。若公共循环把“没有调用工具”解释成成功，或把一次请求固定算作一步，复核就可能提前结束或超出预算。

### 3.2 共用驱动，按任务选择协议

候选方向是从 Alice 中分离出项目内各类 Agent 都能使用的 `agent_runtime`。单步执行交回一次模型响应。Agent Loop 重复使用同一单步能力，根据本次执行环境对响应的解释推进工具执行、结果回填和下一次生成。MTP 与原生 JSON 工具调用各自提供一套可替换的执行环境。工具集、步数预算和结束条件由具体任务给出。

| 调用方 | 执行方式 | 怎样解释模型响应 |
|---|---|---|
| Alice 执行对话 | 循环，使用 MTP | 从文本中识别指令，按 MTP 回填。CALL 的派生与恢复由 Alice 编排 |
| 馆长写进展 | 单步，无工具 | 按进展输出模型解析 JSON 正文，直接交回短期使魔 |
| 馆长自主复核知识 | 循环，使用原生 JSON 工具调用 | 按调用标识交回每项结果，按本次复核的完成条件或预算结束 |

单步返回 JSON 正文和模型发出工具调用是两件事。现有[模型服务](../../src/hivememory/infrastructure/llm/base.py)的 `json_output` 和 `tools` 也互斥。运行时能直接交回单步结果，写进展就无须模拟 `finish` 或启动只跑一轮的循环。

**共享驱动不改变业务归属。** Alice 仍经执行线程提交资源操作。Patchouli 决定馆长能查阅的材料、可以调用的内部工具和最终写回的内容。馆长无需成为 Alice 的帧或供用户选择的 CPU。外部 harness 也可以继续自行驱动循环。前提 9、10 关于用户选择执行单元的约定不变。

可以用同一段“查阅原文后修正缓存条件”的工作检验拆分。先让 Alice 用 MTP、馆长用原生工具分别完成各自的任务，再保持工具权限不变，替换其中一方的调用协议。观察哪些变化只涉及指令识别与反馈，哪些还要求改写任务结算、记忆授权或另一方的循环。若两边最终只共用一次模型请求，现有模型服务已能提供这项能力。Patchouli 的生成恢复可以独立于这项探索推进。

## 4. 相关文档

| 文档 | 关系 |
|:---|:---|
| [第五代架构 Idea](./fifth-generation-architecture.md) | 3.3 的理念、第 2 节的执行一侧用语；P-10a 与 T-7b 相互约束 |
| [执行线程](../workspace/execution-threads.md)（已归档的[执行线程 Idea](../archive/ideas/execution-thread-definition.md)） | 执行线程的定义与生命周期（当前事实）；执行环境只决定线程在哪个 CPU 中运行，不改变线程的身份与能力（前提 9） |
| [身份与访问体系 Idea](./identity-and-access-model.md) | 受限穿透访问；前提 2 与 T-5b（跨 Workspace 目标的表达）在其第 7 节 |
| [任务进程 Idea](./task-process-table-and-registration-entry.md) | Profile 的解析时点（2.2）与 CPU 分配记入进程记录（2.3） |
| [外部 Actor Idea](./external-actor-registration-and-runtime-access.md) | harness 登记的两个侧面（1.2）；controller 模式下 harness 自管上下文，是 T-10 的背景（1.1）；外部执行单元不识别子线程（E-5）；外部 harness 是执行环境（E-6a） |
| [外部会话与 Topic 投影 Idea](./external-session-and-topic-projection.md) | 会话模型，T-8a 的承载位置之一 |
