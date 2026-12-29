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
last_reviewed: 2026-12-29
---

# 系统边界与所有权

本文说明 System、Workspace、Gateway、Patchouli 和 Alice 如何分工。包的依赖方向见[系统架构概览](./overview.md)，公开输入输出见[子系统契约](../contracts/subsystem-contracts.md)。

[Patchouli 正在重建](../patchouli/README.md#当前实现)。下文涉及预检索、话题确定、宿主交互提交和记忆加工的完整流程沿用拆除前的基线。

这里的“边界”不是为了让目录看起来整齐，也不是把一套进程内实现包装成微服务。它要解决的是一个更直接的问题：当一次交互同时经过入口判断、记忆检索、Agent 执行和长期沉淀时，究竟由谁作决定、由谁保存状态、又由谁对失败负责。如果这个问题没有唯一答案，同一份状态就会在多个 Runtime 中出现副本，业务顺序会散落到 HTTP router、事件订阅者和领域对象里，局部修复最终会改变整条链路的语义。

当前边界是在项目多次演进和解耦中逐步形成的。早期 Gateway、Patchouli、Alice 的部分职责曾经依附于更大的引擎或对象图；随着命令、外部交互导入、PendingAtom、取消和观测能力加入，直接持有另一个子系统 Runtime 的方式开始制造循环依赖，也让“谁是权威所有者”变得模糊。因此，本文保留的不只是当前目录关系，更是这些关系背后的约束：跨边界只传递完成一次交接所需的公共事实，领域状态留在其所有者内部，跨子系统用例由各自的应用层明确编排。

## 1. 如何判断边界

一个能力应该属于哪个子系统，首先看它在回答什么问题，而不是看哪个模块最方便调用它：

- System 回答“各组件如何装配和启停、外部 harness 的交互如何导入”；
- Workspace 回答“actor 能执行什么操作、任务进程如何执行和关闭”；
- Gateway 回答“输入意味着什么、接下来应该采取什么入口决策”；
- Patchouli 回答“长期知识是什么、如何检索、提交和演化”；
- Alice 回答“Agent 如何在本轮上下文中行动、调用工具并形成执行结果”。

同一次对话中，Workspace 的任务进程决定何时停止和收尾，Alice 管理本轮的帧与工具调用。对话结束后，Workspace 的会话系统仍可保留这一轮。交互一旦交给 Patchouli 并被接收，话题系统就能独立维护它在话题中的位置。详见[任务进程与执行单元](./decisions/0010-task-process-and-replaceable-executors.md)和[会话、交互与话题](./decisions/0013-sessions-interactions-and-topics.md)。

## 2. 边界原则

1. **应用层编排，子系统执行**：跨多个子系统的用户用例由应用层服务编排（chat 任务进程编排位于 `workspace.process`，Import Bus 位于 System），领域行为留在其所有者内部。
2. **公开契约跨边界，local bus 留在边界内**：调用方通过 public route、CPU 端口或操作入口交接，不能依赖另一个子系统的 local route 或 Runtime 组件。
3. **模型应依赖中立**：跨边界模型放在 `core/protocol` 或明确的公共 contract 模块中，不暴露具体引擎对象。
4. **状态只有一个所有者**：其他模块可以读取投影或发送命令，不能并行维护同一状态的第二份权威副本。
5. **观测不反向控制业务**：RuntimeEvent 可以描述运行过程，但订阅者和观测失败不能改变业务终态。

### 2.1 Workspace 是跨边界的归属坐标

**话题、记忆和来源资料（Artifact）属于各自的 Workspace，管理这些资源的系统属于 Patchouli。** 多个 Workspace 可以共用一套话题系统，各自的话题仍按归属隔离。见 [ADR-0006](./decisions/0006-resource-ownership-and-workspace.md) 和 [ADR-0004](./decisions/0004-memory-library-custody-criteria-and-independence-contract.md)。

以[接收交互](../../src/hivememory/patchouli/application/topics.py)为例，Patchouli 在公开入口核对 `IdentityScope` 中的系统身份，把目标 `WorkspaceIdentity`、请求的话题标识和交互交给话题系统。按标识找到已有话题后，[话题库](../../src/hivememory/memory_library/topics/store.py)仍要核对它是否属于该 Workspace。交互中记录的参与者不决定话题归属。

System 核验调用来源，Workspace 负责准入和逐次操作授权。交付资源时还要核对资源归属，并执行相应的可见性策略。`IdentityScope` 限于本次操作，内部记录和后台任务只保留需要的归属与发起者信息。流程见[身份与授权](../workspace/identity-and-authorization.md#2-访问边界两阶段认证与两阶段授权)，取舍见 [ADR-0008](./decisions/0008-resource-access-and-authorization.md)。

### 2.2 跨边界交付

公共模型只携带接收方需要的数据，避免把工作流状态、存储客户端或引擎实例交给调用方。

local bus 则是一个子系统内部的组合机制。它允许所有者替换内部实现，却不承诺跨子系统稳定性。一旦其他子系统直接依赖 local route，所谓内部重构就会变成隐蔽的公共契约变更，因此跨边界能力必须显式提升为公共 route、公共模型或全局事件。

## 3. 责任矩阵

| 边界 | 负责 | 明确不负责 |
|:---|:---|:---|
| System | 组合根与门面、配置加载、生命周期、共享设施实例的装配与关闭、Provider/Model 注册表、接入登记与 Principal authentication、Import Bus、就绪检查 | 查询分析、记忆算法、Agent loop、MTP 具体执行、Workspace 准入与行为白名单（归 workspace）、运行时机制实现（归 components） |
| Workspace | 认证入口与准入、逐次行为授权、能力层（root API 与 actor API）、写入意图登记、读取视图（派生缓存与 resolver）、WorkspaceAsset working set 与上传/解析交接、任务进程表与 chat 任务进程编排（`process`） | 记忆算法与 canonical 存储、接入登记、Agent loop |
| Gateway | 入口拦截、命令解析（不执行）、话题/查询分析、检索计划、保守降级 | 记忆存储、检索执行、回复生成、interaction 提交 |
| Patchouli | 话题系统、记忆的存储与加工、来源资料管理、图纸管理与解析 | Workspace 准入与操作授权、入口命令、顶层 chat 编排、Agent 生成循环 |
| Alice | Agent run、frame 编排、MTP/工具执行与 CALL 编排 | 正式记忆的存储与维护、Gateway 分析、chat 任务进程编排、HTTP 生命周期 |
| Core contracts | 依赖中立的数据模型、协议枚举、稳定常量、访问值类型与端口协议 | 业务编排、I/O 与运行时状态 |
| Components | 进程内运行时机制：总线、调度器、work queue、运行时事件、串行门、trace context、取消收尾 | 业务状态与业务判断 |

## 4. System 边界

System 是舞台管理者：它装配所有参与者，知道它们按什么顺序启动和关闭，并提供入口使用的门面；它并不替参与者完成领域工作。System 位于依赖图顶点，除入口外不被任何包导入；它拥有的能力（接入登记、模型注册表等）若被下层需要，由下层以端口协议声明、System 实现并注入。跨子系统用例由应用层编排：Import Bus 由 System 编排，chat 任务进程编排位于 `workspace.process`；入口只调用门面提供的服务，避免 transport adapter 成为第二套业务实现。

### 4.1 拥有的状态

- `HiveMemorySystem` 启停状态与根配置；
- Import Bus 按外部会话的串行门与在途导入计数；它不持有提交队列或跨请求的业务状态，导入进度以 Patchouli 交互提交队列的状态为准；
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

Patchouli 负责话题和记忆系统的运行。上层经 [Workspace 的资源操作](./decisions/0009-workspace-capabilities-and-resource-operations.md)使用资料，Patchouli 负责确认交互实际写到了哪里、正式内容是否已经写成。

### 6.1 业务系统与存储职责

- 话题系统维护每个话题的原文、交互位置和索引，读写时核对 Workspace 归属。
- 图纸系统与话题系统共用书库，按 Agent 保存和解析全局图纸。
- 短期进展从话题原文规划和生成。中期记录可以独立读写，选装索引只提供库内检索。中期生成、对外检索、版本历史和来源追踪尚未接通。装配关系见 [Patchouli](../patchouli/README.md#配置决定装配哪些业务)。

### 6.2 预检索、话题与交互提交的边界

拆除前的主动链路在准备和收尾两个阶段调用 Patchouli，中间由任务进程把本轮快照编译为输入清单交给 CPU。

- **预检索**：任务进程以主线程经操作入口进入 actor API 的检索，Patchouli 按执行者的可见性返回未编译的检索原子，经 workspace 读取视图交付，actor API 随检索为交付的记忆记录命中。Agent Profile 解析、附件租借与编译、记忆与中立提示词编译、输入清单组装属于 workspace 任务进程的 CPU 分配，不在 Patchouli 边界内完成。
- **话题准备**：公开路由以 scope 的归属确认已有话题并刷新驻留，或以给出的这一轮用户消息建立新话题（池满时先让最久没用的话题沉淀并退役），返回真实话题标识；新话题的标题与摘要由 Patchouli 在它收到交互之后命名，Gateway 不写。它只由 root API 的“为一轮确定话题”调用：任务进程在 PREPARE 确认已有话题、在第一次写入时建立新话题，Import Bus 在外部 harness 写入时为一轮确定话题。
- **交互提交**：公开提交路由接收封口的 `InteractionPayload`、当次 root 授权的 `IdentityScope`、显式的参与者与请求的话题（已确定的话题，或 `NEW_TOPIC`），以参与者为发起者创建 submission、原样提交感知链，接纳后等待应用到终态或时限，返回结局（进度、成功时实际所在的话题、失败时的异常类名）。它只由 root API 的提交交互调用，任务进程与 Import Bus 共用，接纳失败、应用失败与超时的归类只在 Patchouli 做一次。存储健康有一条公开路由，同样只经 root API 调用；主动写入经独立的意图路由实时派发。

交互记录由提交方封口（主动链路是任务进程，导入链路是 System 的 Import Bus），两者调用 core 中同一个封口函数 `seal_interaction`，Patchouli 的公开路由因此不接收任何执行者专属的运行结果；trace 归约规则只有 core 中的一份，由封口函数调用。任务进程与 Import Bus 都经 root API 交接，不持有提交队列。

这一设计允许执行者专注执行，又确保长期状态的创建与结算仍经过 Patchouli。话题只在写入或交互应用时建立，没有为本轮预先建立、事后补偿的临时副作用；已经存在或已经产生内容的长期状态不会因为本轮执行失败而被调用方撤销，建立后没有接收交互的话题在停下超过沉淀阈值或池满时由 Patchouli 退役。完整契约见[子系统公共契约](../contracts/subsystem-contracts.md)。

### 6.3 禁止的越界

- Patchouli 不调用 Alice 生成回复；
- Patchouli 不重新执行 Gateway 查询分析；
- 外部调用方不直接操作 MemoryLibrary、Familiar 或生成 Controller；
- Patchouli local PendingAtom 事件只有经 Bridge 转发后才是全局事件。

## 7. Alice 边界

Alice 通过绑定到执行线程的提交函数请求 Workspace 资源操作。读取结果和工具输出进入本轮帧，写入意图由 Workspace 登记。Alice 可以记录已收到的回执，不能据此判断正式记忆已经写成。

### 7.1 拥有的状态

- 一次 Agent run 的 frame、消息、turn events 和终态；
- Agent loop 的迭代与流式执行资源；task cancellation 的业务裁决属于任务进程编排（`workspace.process`），Agent 执行只负责原生传播与本地 unwind；
- Koakuma 的 MTP parser、frame 动词检查与 syscall registry；
- 当前 frame 收到的 WRITE/UPDATE ACK 别名清单；
- CALL 的父子 frame 调度。

### 7.2 依赖方向

Alice 直接消费含只读 `ExecutionLabels`、已解析语言与定稿提示词文本的 `CPUInputManifest`，负责工具教学、历史视图与固定文本布局。CPU 端口的主线程（线程描述与不透明的线程句柄）独立于清单交给 CPU：清单回答“处理什么”，线程描述回答“谁来处理”（图纸、操作快照与观测标签）。`AliceCPU` 以 `workspace.contracts.ThreadOperationSubmitter` 把它与公共 `OperationEntry` 绑定为提交函数；CALL 经提交函数的 `derive_child` 取得以被调用方身份运行的子线程提交函数；MTP 与 CALL 仅构造请求，READ、SEARCH、RUN 的记忆目标、WRITE、UPDATE 与 CALL 目标读取统一进入 workspace actor API，各自检查一项 actor 操作。主、子 frame 各自持有所属线程的提交函数，标签取各自线程的描述，不持有线程句柄、工作 actor 或 `IdentityScope`，也不能用标签改变资源授权目标；子线程随 CALL 返回结束，Actor 阶段结束后全部线程结束，此后的提交都以线程已结束拒绝。

模型解析经 `agent_runtime.ModelResolver` 端口使用 System 的模型注册表，由组合根注入。

Workspace 负责写入意图登记、完整引用解析和原子读取缓存。缓存按来源 Workspace 区分，交付时重新核对访问权限。读取图纸时，Workspace 的读取器每次经全局总线请求 Patchouli 解析，Alice 不持有读取器或缓存。

Patchouli 结算意图后，经全局事件更新 workspace 登记；canonical 变更事件内联失效 workspace 读取缓存。Alice 只消费操作请求返回的独立解析结果，不订阅结算事件，也不持有写入意图状态。

### 7.3 禁止的越界

- Alice 不持有 Patchouli Runtime、Service 或存储客户端；
- MTP WRITE/UPDATE 不在 Koakuma 内直接写入正式记忆；
- Alice 不决定一个已完成 run 是否应被提交到感知层；
- CALL 不能从深度大于等于 1 的子 frame 再递归发起。

## 8. 数据与状态的管理职责

下表列出各项状态由谁产生和维护。[资源所属的 Workspace](#21-workspace-是跨边界的归属坐标)由创建时的目标 Workspace 决定。

| 数据或状态 | 负责组件与职责 | 跨边界形式 |
|:---|:---|:---|
| `GatewayExecutionState` | Gateway | 不公开；只投影 `GatewayProcessResult` |
| `GatewayDecision` | Gateway 形成，调用链只读消费 | frozen 公共模型 |
| `CPUInputManifest` | workspace 任务进程编译提示词并组装，CPU 原样消费固定文本、自管历史与工具教学 | `workspace.contracts` 中的 frozen Pydantic 模型 |
| `CPUPort` | workspace 定义，CPU 实现（当前为 Alice 的 `AliceCPU`），组合根注入任务进程 | `workspace.contracts` 中的协议；任务进程只经它调用 CPU |
| `CPUExecutionResult` | CPU 组装（当前为 Alice），任务进程消费 | `workspace.contracts` 中的 frozen Pydantic 模型，不含执行者专属的统计 |
| `InteractionPayload` | 提交方以 core 的 `seal_interaction` 组装并封口（主动：任务进程；导入：System Import Bus），Patchouli 消费 | 公共协议模型，不由 router 拼装，提交不改写 |
| `InteractionSubmission` / `MemoryGenerationTaskSpec` / `MemoryGenerationTask` | Patchouli | 独立保存必需的 `belong_to` 与 `from_actor`（交互提交时取自显式的参与者）；scope 与工作 actor 不进入记录或队列 |
| `PendingAtomMaterializeTask` | Patchouli 意图提交服务内部构造，生成链消费 | 只读请求独立保存 `belong_to` 与 `from_actor`，不交接 Alice 的运行时 scope |
| 话题、记忆、来源资料 | Patchouli 的相应业务系统维护，资源各自属于唯一的 Workspace | 按本次操作的目标 Workspace 核对归属 |
| `WorkspaceAsset` working set | Workspace（组合根装配） | `core.ports.workspace_assets` 窄化端口、`WorkspaceAssetRef` 与 lease |
| `WorkspaceIdentity` / `ActorIdentity` / `IdentityScope` | Core value object；授权点组装操作 scope，业务系统按需取得归属与发起者 | 不可变公共模型，不构成独立运行时状态；scope 不随记录或后台任务保存 |
| PendingAtom 运行时状态 | Workspace 写入意图登记 | 分开保存归属、发起者与进程关联；Patchouli 结算事件回传 |
| `ReferenceResolution` | Workspace 读取视图投影 | core 中立结果；意图与原子交付独立副本 |
| 工作 actor（`WorkingActor`） | workspace 认证一侧构造；进程记录持有执行者与系统的 root 工作 actor，线程记录持有各线程的工作 actor，入口与 Import Bus 的调用链持有请求的工作 actor | 普通冻结值，只交给操作授权者；不进入管理资源的业务系统、CPU 可见的对象、记录或事件，构造与持有位置由架构测试限定 |
| 线程句柄（`ThreadHandle`） | workspace 任务进程的线程表登记线程时创建，按对象身份核对 | 与线程描述一起作为执行线程交给 CPU 驱动并绑定为提交函数，不含身份；子线程的工作 actor 经被调用方准入得到；存活由线程表判定（子线程随 CALL 返回结束，Actor 阶段收尾兜底结束全部线程） |
| `OperationRequest[R]` / `OperationEntry` / `OperationSubmitter` | workspace 定义，actor API 执行，CPU 驱动绑定提交函数 | 只传操作参数与类型化结果，actor API 检查操作权限，业务系统检查归属和可见性 |
| `ExecutionLabels` | 注册认证通过后创建，进程事件绑定载体持有 | CPU 清单、主子 frame 与运行事件共享只读标签，不携带授权身份 |
| 任务进程控制（chat run 的 phase/outcome/stop reason/active_task） | Workspace 任务进程表（`workspace.process`） | 编排内部状态与 RuntimeEvent 投影 |
| Import Bus 的串行门与在途导入计数 | System | 编排器内部状态，结局只投影为 RuntimeEvent；导入进度以 Patchouli 交互状态查询为准 |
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
6. WRITE/UPDATE 返回的 PendingAtom ACK 是否被当成正式记忆已经持久化？收到结算事件后，Alice 是否开始自行维护正式记忆？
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
