---
title: System Boundaries
status: current
owner: system
scope: subsystem-ownership-and-dependencies
code_paths:
  - src/hivememory/system/
  - src/hivememory/gateway/
  - src/hivememory/patchouli/
  - src/hivememory/alice/
  - src/hivememory/core/protocol/
  - src/hivememory/core/models/identity.py
  - src/hivememory/core/models/workspace.py
  - src/hivememory/core/models/topic.py
  - src/hivememory/core/access.py
  - src/hivememory/components/
  - src/hivememory/config/
  - src/hivememory/workspace/
related_contracts:
  - docs/contracts/subsystem-contracts.md
  - docs/contracts/routes-and-events.md
related_docs:
  - docs/workspace/README.md
  - docs/architecture/data-model.md
  - docs/system/import-bus.md
last_reviewed: 2026-12-21
---

# 系统边界与所有权

本文定义 System、Workspace、Gateway、Patchouli、Alice 之间当前生效的责任、状态所有权和依赖方向。Workspace 既是横跨这些边界的资源归属坐标，也是与三个子系统同层的包，承载认证入口、能力层（只供 `system` 的 root API 与供 actor 的 actor API）、读取视图与 WorkspaceAsset 设施；它没有独立生命周期宿主，由组合根装配。其完整当前语义见[Workspace](../workspace/README.md)，包的分层规则见[系统架构概览](./overview.md)第 3 节。具体公开输入输出由[子系统契约](../contracts/subsystem-contracts.md)定义。

这里的“边界”不是为了让目录看起来整齐，也不是把一套进程内实现包装成微服务。它要解决的是一个更直接的问题：当一次交互同时经过入口判断、记忆检索、Agent 执行和长期沉淀时，究竟由谁作决定、由谁保存状态、又由谁对失败负责。如果这个问题没有唯一答案，同一份状态就会在多个 Runtime 中出现副本，业务顺序会散落到 HTTP router、事件订阅者和领域对象里，局部修复最终会改变整条链路的语义。

当前边界是在项目多次演进和解耦中逐步形成的。早期 Gateway、Patchouli、Alice 的部分职责曾经依附于更大的引擎或对象图；随着命令、外部交互导入、PendingAtom、取消和观测能力加入，直接持有另一个子系统 Runtime 的方式开始制造循环依赖，也让“谁是权威所有者”变得模糊。因此，本文保留的不只是当前目录关系，更是这些关系背后的约束：跨边界只传递完成一次交接所需的公共事实，领域状态留在其所有者内部，跨子系统用例由各自的应用层明确编排。

## 1. 如何判断边界

一个能力应该属于哪个子系统，首先看它在回答什么问题，而不是看哪个模块最方便调用它：

- System 回答“各组件如何装配和启停、外部 harness 的交互如何导入”；
- Workspace 回答“actor 能执行什么操作、任务进程如何执行和关闭”；
- Gateway 回答“输入意味着什么、接下来应该采取什么入口决策”；
- Patchouli 回答“长期知识是什么、如何检索、提交和演化”；
- Alice 回答“Agent 如何在本轮上下文中行动、调用工具并形成执行结果”。

这些问题对应不同的状态寿命。System 持有整体生命周期与 Import Bus 的进程内控制状态；workspace 任务进程表持有 chat 进程控制状态；Gateway 的分析状态只服务于形成本次不可变决策；Patchouli 持有跨会话延续的记忆、话题和生成任务；workspace 持有跨任务进程保留的写入意图与派生读取视图；Alice 持有一次 run 内的 frame、工具调用和 ACK 别名清单。状态寿命不同，是职责不能简单合并的根本原因。

## 2. 边界原则

1. **应用层编排，子系统执行**：跨多个子系统的用户用例由应用层服务编排（chat 任务进程编排位于 `workspace.process`，Import Bus 位于 System），领域行为留在其所有者内部。
2. **公开契约跨边界，local bus 留在边界内**：调用方通过 public route、CPU 端口或操作入口交接，不能依赖另一个子系统的 local route 或 Runtime 组件。
3. **模型应依赖中立**：跨边界模型放在 `core/protocol` 或明确的公共 contract 模块中，不暴露具体引擎对象。
4. **状态只有一个所有者**：其他模块可以读取投影或发送命令，不能并行维护同一状态的第二份权威副本。
5. **观测不反向控制业务**：RuntimeEvent 可以描述运行过程，但订阅者和观测失败不能改变业务终态。

### 2.1 Workspace 是跨边界的归属坐标

`IdentityScope` 是一次操作携带的不可变 `ActorIdentity + WorkspaceIdentity`。它由授权点传到资源 owner 的公共边界与 Gateway，只在该操作的调用链内使用。Patchouli 在公共边界拆为资源归属 `belong_to: WorkspaceIdentity` 与发起者 `from_actor: ActorIdentity`，内部调用、引擎、存储、记录和后台任务分别携带所需字段，不继续传递或重建 scope；它不把 Gateway、Patchouli、Alice 或共享 runtime 复制成按 Workspace 分区的实例。

当前资源所有权仍由领域 Store 分别维护：Topic、Memory、Artifact 属于 Patchouli，`WorkspaceAssetStore`（`workspace.assets`）是进程级唯一的运行时 working set，由组合根装配并在关闭时最后清空。Topic 的 `topic_id` 在领域上全局唯一，公共调用方通过 `IdentityScope + topic_id` 访问，内部使用 `belong_to + topic_id`；短期存储按全局 `topic_id` 存放话题，读取与写入时核对 Workspace 归属。WorkspaceAssetStore 的旧身份端口与 System 兼容适配器是当前迁移例外（见 [WorkspaceAsset](../workspace/assets.md#3-身份与归属)）。cache、queue、registry、scheduler、runtime 和 EventBus 继续保持进程级共享；其中 `RuntimeEvent.workspace_id` 只是可选观测标签。

公共模型在这里相当于一张“交接单”：它应说明上一阶段已经确认了什么、下一阶段可以依赖什么，却不允许接收方通过模型继续操纵发送方的内部对象。将公共模型做成 frozen 或依赖中立结构，目的正是防止 workflow state、存储客户端和引擎实体沿调用链泄漏，最终形成无法辨认的共享内部状态。

访问控制的所有权同样分属两处：System 持有调用来源接入登记与 Principal authentication（`system.access`，第 1 阶段：登记、adapter、外部来源的接入凭据、可代表的用户与能否声明 `system`）；workspace 持有统一认证网关与第 2 阶段的准入（`workspace.authentication`，产出工作 actor）、第 3 阶段的操作授权（`workspace.authorization`）与访问注册表（`workspace.registry`）。访问值类型与端口协议（`WorkspaceOperation`、工作 actor `WorkingActor`、`CallerPrincipal`、`PrincipalAuthenticator` 与子工作 actor 的准入端口）位于 `core.access`。操作授权在 workspace 的授权点完成，按谁在执行这项操作区分：actor 执行期间的操作（actor API，含任务进程以主线程提交的预检索）以 `authorize_agent` 检查 actor 操作白名单；系统级操作（root API、任务进程的系统阶段与取消；任务进程与 Import Bus 的交互提交与确定话题都经 root API）以 `authorize_root` 只接受保留的 `system`，交互中的 Agent 作为参与者显式传递；它们都把组装的 `IdentityScope` 交给公共 route；资源 owner 拆分身份后独立执行资源规则：先检查 Workspace 硬边界，再按 policy 判断发起者的可见性，来源字段不参与授权。Patchouli 与 Gateway 不接收工作 actor，也不依赖 workspace 的认证与授权实现。依赖方向为 `system → workspace → core`；workspace 不导入 System。完整模型见[身份与授权](../workspace/identity-and-authorization.md#2-访问边界两阶段认证与两阶段授权)第 2 节。

local bus 则是一个子系统内部的组合机制。它允许所有者替换内部实现，却不承诺跨子系统稳定性。一旦其他子系统直接依赖 local route，所谓内部重构就会变成隐蔽的公共契约变更，因此跨边界能力必须显式提升为公共 route、公共模型或全局事件。

## 3. 责任矩阵

| 边界 | 负责 | 明确不负责 |
|:---|:---|:---|
| System | 组合根与门面、配置加载、生命周期、共享设施实例的装配与关闭、Provider/Model 注册表、接入登记与 Principal authentication、Import Bus、就绪检查 | 查询分析、记忆算法、Agent loop、MTP 具体执行、Workspace 准入与行为白名单（归 workspace）、运行时机制实现（归 components） |
| Workspace | 认证入口与准入、逐次行为授权、能力层（root API 与 actor API）、写入意图登记、读取视图（派生缓存与 resolver）、WorkspaceAsset working set 与上传/解析交接、任务进程表与 chat 任务进程编排（`process`） | 记忆算法与 canonical 存储、接入登记、Agent loop |
| Gateway | 入口拦截、命令解析（不执行）、话题/查询分析、检索计划、保守降级 | 记忆存储、检索执行、回复生成、interaction 提交 |
| Patchouli | 记忆/话题/Profile、检索、感知、生成、生命周期、交互的提交与应用、话题的确认与建立 | 入口命令、顶层 chat 编排、Agent 生成循环 |
| Alice | Agent run、frame 编排、MTP/工具执行与 CALL 编排 | 长期记忆所有权、Gateway 分析、chat 任务进程编排、HTTP 生命周期 |
| Core contracts | 依赖中立的数据模型、协议枚举、稳定常量、访问值类型与端口协议 | 业务编排、I/O 与运行时状态 |
| Components | 进程内运行时机制：总线、调度器、work queue、运行时事件、串行门、trace context、取消收尾 | 业务状态与业务判断 |

## 4. System 边界

System 是舞台管理者：它装配所有参与者，知道它们按什么顺序启动和关闭，并提供入口使用的门面；它并不替参与者完成领域工作。System 位于依赖图顶点，除入口外不被任何包导入；它拥有的能力（接入登记、模型注册表等）若被下层需要，由下层以端口协议声明、System 实现并注入。跨子系统用例由应用层编排：Import Bus 由 System 编排，chat 任务进程编排位于 `workspace.process`；入口只调用门面提供的服务，避免 transport adapter 成为第二套业务实现。

### 4.1 拥有的状态

- `HiveMemorySystem` 启停状态与根配置；
- Import Bus 按外部会话的串行门与在途导入计数；它不持有提交队列或跨请求的业务状态，一轮是否已经收下以 Patchouli 的话题时间线为准；
- `RuntimeEventBus` 与全局维护调度器实例（机制实现位于 `components`）；
- Provider / Model 注册信息与调用来源接入登记；
- 共享设施的关闭收尾：关闭时最后依次关闭 workspace 读取视图与清空 `WorkspaceAssetStore`（二者归属 workspace）。

### 4.2 允许的依赖

System 可以依赖任何下层包完成装配，也可以通过全局路由调用公共能力。HTTP router 经门面取得服务（workspace root API 与任务进程编排、System Import Bus），而不是直接依赖子系统 Runtime；actor API 只由操作入口持有，server 不导入它。MCP 入口（`mcp_server`）经门面取得同一个操作入口，只用其请求级提交，也不导入 actor API。

### 4.3 禁止的越界

- 在 server router 中重新实现预检索、Actor 执行或交互提交；
- 从应用服务直接调用另一个子系统的 Familiar、Controller 或 local bus；
- 把 RuntimeEvent 当成可靠命令或业务返回值；
- 由 Scheduler 实现 Patchouli 维护算法。

## 5. Gateway 边界

Gateway 的价值在于把不稳定、可能降级的入口分析收敛为一个可供下游执行的决定。它可以使用话题候选和记忆上下文帮助判断，但不能因为“看见了知识”就取得知识所有权，也不能因为“决定了下一步”就亲自执行下一步。这样才能让入口策略演进，而不牵动存储和 Agent loop。

### 5.1 输入与输出

Gateway 的唯一公开业务入口是 `gateway.public.process`。输入包括消息、`IdentityScope`、`GatewayIngressMode`、可选 `request_timeout_ms`、最近轮次 `session_turns`（每轮只有用户与助手文本，以及该轮实际所在话题的 `topic_id`）与可选的用户指定话题 `designated_topic_id`；输出为命令终态或普通决策终态。Chat application 通过取消自己创建的 Gateway task 中断调用，不向 Gateway 传递控制句柄。

`GatewayDecision` 只表达下游需要的稳定事实：目标话题、查询重写、关键词、记忆写入信号、检索计划和主意图。Workflow 的 step、snapshot、fallback 原因与内部分析对象不越过公共边界。

### 5.2 降级边界

- 候选话题失败：使用空候选集；
- 话题路由失败：上一轮所在的话题仍在本次候选话题中时续接它，否则选择 `NEW_TOPIC`；
- 用户指定的话题不在本次候选话题中：不降级，以 `DesignatedTopicUnavailableError` 拒绝这一轮，不替用户改选话题；
- 已路由话题加载失败：使用空话题上下文；
- 查询分析失败：保留原始查询，使用 `RAG + HYBRID`；
- step 投影、状态提交或终态不变量失败：不使用局部 fallback，整个 workflow 失败；
- 外层 task cancellation：原生 `asyncio.CancelledError` 直接传播，不转为 Gateway 业务错误或 fallback；
- 总 deadline 耗尽：只有剩余步骤都有安全 fallback 时才能继续形成保守终态，否则抛出 `GatewayTimeoutError`。

这些降级并不是把所有异常吞掉。候选集、辅助上下文和单项分析失败时，Gateway 仍可能形成保守而完整的决定；一旦 workflow 无法满足终态不变量，再继续返回“看起来可用”的结果只会把程序错误伪装成正常决策，因此必须让整次处理失败。

### 5.3 模式边界

`ACTIVE_CHAT` 允许命令识别和分发；`PASSIVE_MEMORY` 禁止命令分支，也不运行查询分析。两种模式共用决策 workflow 的话题前缀，但后续由不同的应用服务（chat 任务进程与 Import Bus）消费：Import Bus 只使用决定中的话题路由，不执行检索。

## 6. Patchouli 边界

Patchouli 是长期知识事实的核心。检索、话题、Profile、Interaction 和记忆生成虽然处于不同流程，但共同决定“系统以后相信什么、能够找回什么”。这些状态必须在同一个所有权边界内演化，否则短期执行结果会绕过感知、来源和生命周期规则，直接成为另一份长期事实。

公开用例需要组合多项领域能力时，由 [Patchouli 应用服务](../patchouli/README.md#公开结果由谁组装)在授权范围内组装结果。调用方负责自己的提示词、传输格式和界面展示。

### 6.1 拥有的状态

- MemoryAtom、索引、payload、版本与 artifact 引用；
- 话题时间线（交互原文与话题元信息）、话题池与尚未写成的归属登记，语义缓冲及 TopicAssetBinding；
- 短期库中的进展条目与尚在排队或写作的进展任务；
- Workspace-owned Topic、Memory、Artifact 的归属校验与领域生命周期；
- Agent Profile 的文件存储（AgentProfileStore，不是记忆）；
- 记忆生成任务与维护状态；
- 检索缓存、生命周期统计和引用/反馈记录。

### 6.2 预检索、话题与交互提交的边界

Patchouli 在主动链路两端各提供一组公开能力，中间由任务进程把本轮快照编译为输入清单交给 CPU（当前为 Alice）：

- **预检索**：任务进程以主线程经操作入口进入 actor API 的检索，Patchouli 按执行者的可见性返回未编译的检索原子，经 workspace 读取视图交付，actor API 随检索为交付的记忆记录命中。Agent Profile 解析、附件租借与编译、记忆与中立提示词编译、输入清单组装属于 workspace 任务进程的 CPU 分配，不在 Patchouli 边界内完成。记忆系统重设计开发线上的版本中任务进程不调用预检索。
- **话题准备**：公开路由按这一轮的交互标识确认归属：这一轮已有归属时沿用；否则确认 scope 归属下的已有话题，或以给出的这一轮用户消息为初始请求，建立由交互标识推出的新话题。只有首次确认刷新话题池，池满时最久没用的话题只从池中换出。返回真实话题标识；新话题的标题与摘要由 Patchouli 在它收到交互之后命名，Gateway 不写。它只由 root API 的“为一轮确定话题”调用：任务进程在 PREPARE 确认已有话题、在第一次写入时建立新话题，Import Bus 在外部 harness 写入时为一轮确定话题。
- **交互提交**：公开提交路由接收当次 root 授权的 `IdentityScope`、一份不可变的交互（交互标识、来源会话、显式的参与者与封口的 `InteractionPayload` 内容）与首次确认的目标（已确定的话题，或 `NEW_TOPIC`），把确认归属与追加作为一次完整操作交给话题线程，等待这一轮写进话题时间线，返回实际所在的话题、本次是否新增与是否新建了话题。原样重交返回原结果，同一标识的内容不同以冲突拒绝；没有交给话题线程（满额或正在关闭）与交出之后没能确认写成（等待到期或存储故障）是两种错误，归类只在 Patchouli 做一次。它只由 root API 的提交交互调用，任务进程与 Import Bus 共用。查询一轮归属、存储健康各有一条公开路由，同样只经 root API 调用；主动写入经独立的意图路由实时派发。

交互记录由提交方封口（主动链路是任务进程，导入链路是 System 的 Import Bus），两者调用 core 中同一个封口函数 `seal_interaction`，Patchouli 的公开路由因此不接收任何执行者专属的运行结果；trace 归约规则只有 core 中的一份，由封口函数调用。任务进程与 Import Bus 都经 root API 交接，不持有提交队列。

这一设计允许执行者专注执行，又确保长期状态的创建与结算仍经过 Patchouli。话题只在写入或提交交互时建立，没有为本轮预先建立、事后补偿的临时副作用；已经存在或已经产生内容的长期状态不会因为本轮执行失败而被调用方撤销，建立后没有接收交互的话题留在话题时间线，池满时只从话题池换出。完整契约见[子系统公共契约](../contracts/subsystem-contracts.md)。记忆系统重设计开发线上的实际装配范围见 [Patchouli](../patchouli/README.md#43-开发线上装配的能力)。

### 6.3 禁止的越界

- Patchouli 不调用 Alice 生成回复；
- Patchouli 不重新执行 Gateway 查询分析；
- 外部调用方不直接操作 MemoryLibrary、Familiar 或生成 Controller；
- Patchouli local PendingAtom 事件只有经 Bridge 转发后才是全局事件。

## 7. Alice 边界

Alice 是知识的使用者和行动者。它可以在一次 run 中读取记忆、建立 PendingAtom、执行工具和调度子 frame，但这些都是为了完成当前任务而存在的运行时视图。将临时执行状态与长期知识分开，既能让 Agent 在单轮内保持连贯，也能让正式生成独立于执行者推进；已接纳的显式写入不受后续 run 失败或取消影响。

### 7.1 拥有的状态

- 一次 Agent run 的 frame、消息、turn events 和终态；
- Agent loop 的迭代与流式执行资源；task cancellation 的业务裁决属于任务进程编排（`workspace.process`），Agent 执行只负责原生传播与本地 unwind；
- Koakuma 的 MTP parser、frame 动词检查与 syscall registry；
- 当前 frame 收到的 WRITE/UPDATE ACK 别名清单；
- CALL 的父子 frame 调度。

### 7.2 依赖方向

Alice 直接消费含只读 `ExecutionLabels`、已解析语言与定稿提示词文本的 `CPUInputManifest`，负责工具教学、历史视图与固定文本布局。CPU 端口的主线程（线程描述与不透明的线程句柄）独立于清单交给 CPU：清单回答“处理什么”，线程描述回答“谁来处理”（图纸、操作快照与观测标签）。`AliceCPU` 以 `workspace.contracts.ThreadOperationSubmitter` 把它与公共 `OperationEntry` 绑定为提交函数；CALL 经提交函数的 `derive_child` 取得以被调用方身份运行的子线程提交函数；MTP 与 CALL 仅构造请求，READ、SEARCH、RUN 的记忆目标、WRITE、UPDATE 与 CALL 目标读取统一进入 workspace actor API，各自检查一项 actor 操作。主、子 frame 各自持有所属线程的提交函数，标签取各自线程的描述，不持有线程句柄、工作 actor 或 `IdentityScope`，也不能用标签改变资源授权目标；子线程随 CALL 返回结束，Actor 阶段结束后全部线程结束，此后的提交都以线程已结束拒绝。

模型解析经 `agent_runtime.ModelResolver` 端口使用 System 的模型注册表，由组合根注入。

写入意图登记与完整引用解析由 workspace 唯一拥有。完整原子的派生缓存也归 workspace，按源 Workspace 键控并在交付时重新授权；Profile 由 workspace 的 Profile 读取器每次直接读文件，不缓存；Alice 不持有 Profile resolver 或缓存。

Patchouli 结算意图后，经全局事件更新 workspace 登记；canonical 变更事件内联失效 workspace 读取缓存。Alice 只消费操作请求返回的独立解析结果，不订阅结算事件，也不持有写入意图状态。

### 7.3 禁止的越界

- Alice 不持有 Patchouli Runtime、Service 或存储客户端；
- MTP WRITE/UPDATE 不在 Koakuma 内直接写入正式记忆；
- Alice 不决定一个已完成 run 是否提交为交互；
- CALL 不能从深度大于等于 1 的子 frame 再递归发起。

## 8. 数据所有权

| 数据或状态 | 权威所有者 | 跨边界形式 |
|:---|:---|:---|
| `GatewayExecutionState` | Gateway | 不公开；只投影 `GatewayProcessResult` |
| `GatewayDecision` | Gateway 形成，调用链只读消费 | frozen 公共模型 |
| `CPUInputManifest` | workspace 任务进程编译提示词并组装，CPU 原样消费固定文本、自管历史与工具教学 | `workspace.contracts` 中的 frozen Pydantic 模型 |
| `CPUPort` | workspace 定义，CPU 实现（当前为 Alice 的 `AliceCPU`），组合根注入任务进程 | `workspace.contracts` 中的协议；任务进程只经它调用 CPU |
| `CPUExecutionResult` | CPU 组装（当前为 Alice），任务进程消费 | `workspace.contracts` 中的 frozen Pydantic 模型，不含执行者专属的统计 |
| `InteractionPayload` | 提交方以 core 的 `seal_interaction` 组装并封口（主动：任务进程；导入：System Import Bus），Patchouli 消费 | 公共协议模型，不由 router 拼装，提交不改写 |
| `Interaction` / `MemoryGenerationTaskSpec` / `MemoryGenerationTask` | Patchouli | 交互以显式的参与者为 `identity`，写进所属 Workspace 的话题时间线；生成任务独立保存必需的 `belong_to` 与 `from_actor`；scope 与工作 actor 不进入记录或队列 |
| `PendingAtomMaterializeTask` | Patchouli 意图提交服务内部构造，生成链消费 | 只读请求独立保存 `belong_to` 与 `from_actor`，不交接 Alice 的运行时 scope |
| `MemoryAtom` / Topic | Patchouli | 公共模型或受控路由返回值 |
| `WorkspaceAsset` working set | Workspace（组合根装配） | `core.ports.workspace_assets` 窄化端口、`WorkspaceAssetRef` 与 lease |
| `WorkspaceIdentity` / `ActorIdentity` / `IdentityScope` | Core value object；授权点组装操作 scope，资源 owner 拆分归属与发起者 | 不可变公共模型，不构成独立运行时状态；scope 不随记录或后台任务保存 |
| PendingAtom 运行时状态 | Workspace 写入意图登记 | 分开保存归属、发起者与进程关联；Patchouli 结算事件回传 |
| `ReferenceResolution` | Workspace 读取视图投影 | core 中立结果；意图与原子交付独立副本 |
| 工作 actor（`WorkingActor`） | workspace 认证一侧构造；进程记录持有执行者与系统的 root 工作 actor，线程记录持有各线程的工作 actor，入口与 Import Bus 的调用链持有请求的工作 actor | 普通冻结值，只交给操作授权者；不进入资源 owner、CPU 可见的对象、记录或事件，构造与持有位置由架构测试限定 |
| 线程句柄（`ThreadHandle`） | workspace 任务进程的线程表登记线程时创建，按对象身份核对 | 与线程描述一起作为执行线程交给 CPU 驱动并绑定为提交函数，不含身份；子线程的工作 actor 经被调用方准入得到；存活由线程表判定（子线程随 CALL 返回结束，Actor 阶段收尾兜底结束全部线程） |
| `OperationRequest[R]` / `OperationEntry` / `OperationSubmitter` | workspace 定义，actor API 执行，CPU 驱动绑定提交函数 | 只传操作参数与类型化结果，资源授权保持在 actor API 和资源 owner |
| `ExecutionLabels` | 注册认证通过后创建，进程事件绑定载体持有 | CPU 清单、主子 frame 与运行事件共享只读标签，不携带授权身份 |
| 任务进程控制（chat run 的 phase/outcome/stop reason/active_task） | Workspace 任务进程表（`workspace.process`） | 编排内部状态与 RuntimeEvent 投影 |
| Import Bus 的串行门与在途导入计数 | System | 编排器内部状态，结局只投影为 RuntimeEvent；一轮是否已经收下以 Patchouli 话题时间线为准 |
| 根配置 / 配置段 | System 加载（`config.app`）/ 各组件接收自己的段（`config.<section>`） | 组合根按段注入；下层不持有根配置 |
| RuntimeEvent | System 观测设施 | best-effort 事件信封 |

## 9. 允许的调用方向

```text
Server adapters -> 门面提供的服务（workspace root API 与任务进程 / System Import Bus）
上述服务 -> GlobalSystemBus public routes
workspace 认证入口 -> System Principal authentication（经 core.access 端口注入）
Gateway -> Patchouli public read routes (话题上下文)
任务进程 -> Gateway public routes、Patchouli 模型预取、Profile 读取视图与 AssetStore reader (以 root 授权，不经能力层)
任务进程 -> workspace root API (话题确认与建立、存储健康、交互提交) 与 OperationEntry (以主线程提交预检索)
System Import Bus -> workspace root API (提交交互、为在途轮次确定话题)
Alice -> OperationSubmitter -> workspace OperationEntry -> workspace actor API
workspace root API / actor API -> Patchouli public routes (授权后组装当次 IdentityScope)
Patchouli -> GlobalEvents -> workspace (意图结算与canonical读取失效)
Subsystem -> RuntimeEventSink (观测旁路)
```

包之间的导入方向另由分层规则约束（见[系统架构概览](./overview.md)第 3 节）。任何反向调用都需要先确认是否在制造循环所有权。新跨边界能力应使用公共契约；执行者的资源操作扩展操作请求与入口，其余公开业务调用使用 public route/model，不注入对方 Runtime 对象。

## 10. 公共模型的当前限制

`core/protocol/models.py` 仍保留部分历史兼容：`TopicData` 在运行时以 `Any` 避免循环导入。这不改变当前调用契约，但说明公共模型的依赖中立化尚未完全结束。修改这些模型时必须同时运行 core、Gateway、Patchouli、Alice 与 System 契约测试。

## 11. 如何发现边界矛盾

评审新能力时，可以先用以下问题检查它是否正在破坏边界。任何一个问题得到肯定答案，都不一定意味着实现必然错误，但必须给出新的所有权理由并同步修改契约：

1. 这项改动是否在另一个子系统中建立了同一长期状态的第二份权威副本？缓存和运行时投影是否被误当成正式事实？
2. 调用方是否必须直接持有另一个子系统的 Runtime、Service、Controller、存储客户端或 local bus 才能完成工作？
3. 这次交接需要一个确定返回值，却为了“解耦”改成了无人对结果负责的 Pub/Sub 事件吗？反过来，一个纯通知是否不必要地阻塞了发布者？
4. 新的公共模型是在传递稳定事实，还是把可变 workflow state、引擎实体或回调能力泄漏给了接收方？
5. fallback 是否仍能形成满足不变量的保守结果，还是正在掩盖装配错误、投影错误或程序缺陷？
6. WRITE/UPDATE 返回的 PendingAtom ACK 是否被当成正式记忆已经持久化？结算事件是否被误解为 Alice 取得了长期所有权？
7. RuntimeEvent、日志或 UI 观测是否开始反向决定业务是否成功？

这些检查的目的，是尽早暴露设计矛盾，而不是等循环依赖或数据分叉已经出现后再靠目录移动修复。

## 12. 边界变更要求

以下变化必须同步更新本文和 Contracts：

- 状态所有者变化；
- 新增跨子系统直接依赖；
- 公开 route、事件、输入输出或终态变化；
- 预检索、确定话题与交互提交的顺序，取消或启停顺序变化；
- local 能力升级为公共能力；
- RuntimeEvent 开始参与业务控制。
- Workspace-owned 资源的所有权或复合寻址变化；
- 共享基础设施开始按 Workspace 复制或分区。

主要验证入口：`tests/unit/architecture/test_package_layers.py`、`tests/unit/system/contracts/`、`tests/unit/system/application/`、`tests/unit/gateway/`、`tests/unit/patchouli/`、`tests/unit/alice/`、`tests/unit/workspace/`、`tests/unit/system/access/`，以及 `tests/integration/system/test_workspace_access_propagation.py`、`tests/integration/patchouli/test_memory_workspace_isolation.py`、`tests/integration/workspace/test_application_access_boundary.py`。
