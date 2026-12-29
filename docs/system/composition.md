---
title: System Composition and Lifecycle
status: current
owner: system
scope: composition-root-and-lifecycle
code_paths:
  - src/hivememory/system/assembler.py
  - src/hivememory/system/system.py
  - src/hivememory/infrastructure/llm/
  - src/hivememory/core/contracts/subsystem.py
  - src/hivememory/config/app.py
  - src/hivememory/components/
  - src/hivememory/workspace/
  - src/hivememory/system/services/import_bus/
  - src/hivememory/server/app.py
  - src/hivememory/server/deps.py
related_contracts:
  - docs/contracts/subsystem-contracts.md
  - docs/contracts/routes-and-events.md
  - docs/architecture/boundaries.md
related_docs:
  - docs/workspace/README.md
  - docs/system/import-bus.md
last_reviewed: 2026-12-29
---

# System 组合根与生命周期

`HiveMemorySystem` 是进程内顶层宿主与入口使用的门面。它把 Gateway、Patchouli、Alice、workspace 设施、应用服务和共享运行时放到同一条可推理的生命周期里，但不替任何子系统执行领域工作。

[Patchouli 正在重建](../patchouli/README.md#当前实现)。下文装配图和启停顺序中涉及整轮导入、预检索、话题确定、交互提交和记忆结算订阅的部分保留自拆除前的基线。当前装配见 [`SystemAssembler`](../../src/hivememory/system/assembler.py)。

这个边界是项目从旧对象图中抽离出来的关键结果。若 HTTP router 或某个子系统自己装配依赖，就会出现多套总线、不同的取消状态和不一致的启停顺序；若 System 进一步拥有记忆算法、Gateway workflow 或 Agent loop，又会重新成为一个无法替换的全能总管。因此 System 只拥有组合关系、进程级状态与系统级能力，并位于依赖图顶点：它可以导入任何下层包完成装配，而除入口外没有包导入它。组件需要的配置由 System 从根配置（`config.app`）中取出对应配置段注入，组件不持有根配置。

## 1. 组合结构

`SystemAssembler.assemble()` 逐层生成中间产物，用它们构造 `HiveMemorySystem`，最后接管上次关闭时保存的写入意图：

```text
HiveMemorySystem.build(config)
  -> SystemAssembler
       -> runtime bundle
             GlobalSystemBus / GlobalMaintenanceScheduler（components）
             RuntimeEventBus / NullRuntimeEventSink（components）
             InMemoryWorkspaceAssetStore（workspace.assets；进程级唯一）
             WorkspaceReadView（写入意图登记与读取视图；这时还是空的，没有读回登记，也没有订阅）
       -> registries bundle
            ProviderRegistry
            ModelRegistry
       -> llm bundle
            LiteLLMService（infrastructure.llm；进程级唯一，Gateway / Alice 共享）
            Gateway 的请求参数（gateway.llm 经 ModelRegistry.resolve 解析）
       -> access-control bundle（两类登记分别从 configs/system_principals.yaml、configs/workspace_actors.yaml 装载）
            SystemActorAccessRegistry（from_config 装配，读取各来源的接入凭据）/ WorkspaceActorAccessRegistry
            WorkspaceAuthenticator（workspace.authentication；准入，产出工作 actor；子工作 actor 的准入）
            WorkspaceOperationAuthorizer（workspace.authorization；操作授权，只依赖访问注册表）
            ActorAuthenticationGateway（workspace.authentication，注入 SystemPrincipalAuthenticator 与 WorkspaceAuthenticator；同时实现子工作 actor 的准入端口）
       -> process-facilities bundle
            ProcessTable（workspace.process；在构建 actor API 之前创建，与注册入口共享）
            RootTopicService（workspace.capability.root；注入全局总线、操作授权者与 Gateway 请求时限；同一实例之后交给 HTTP 管理路由与 Import Bus 的编排器）
            ProcessThreads（workspace.process；进程线程管理，注入进程表、认证网关（子工作 actor 的准入端口）、操作授权者与 RootTopicService（为进程这一轮确定话题））
       -> capabilities bundle
            actor API：ActorMemoryService / ActorAgentService（workspace.capability.actor；注入操作授权者与统一读取视图，ActorMemoryService 另注入 ProcessThreads 作为线程端口）
            WorkspaceOperationEntry（workspace.capability；注入 actor API 与 ProcessThreads（线程端口）；线程提交接收线程句柄，请求级提交接收工作 actor，按请求类型直接分派到 actor API）
       -> subsystem bundle
            GatewaySystem / PatchouliSystem / AliceSystem（各自只接收自己的配置段，都注入共享 LLM 服务；Patchouli 另注入模型的解析入口、全局调度器与周期维护的配置段，Alice 另注入操作入口）
       -> service bundle
            CPUAllocator（workspace.process；注入操作授权者、Profile 读取端口（读取视图的 ProfileResolver）、AssetStore 只读 reader 与 memory_compiler / attachment_compiler 配置段）
            RootInteractionService（workspace.capability.root；注入全局总线、操作授权者与 Gateway 请求时限；同一实例交给执行器与 Import Bus 的编排器，不经门面）
            RootMemoryService（workspace.capability.root；注入操作授权者；同一实例交给执行器与门面）
            TaskProcessRunner（workspace.process，四阶段骨架；注入全局总线、CPU 端口（AliceSystem.cpu_port）、会话服务、CPUAllocator、ProcessThreads、操作入口（预检索）、RootInteractionService 与 RootMemoryService、操作授权者与 Gateway 请求超时）
            TaskProcessService（workspace.process，注册入口；注入 TaskProcessRunner、共享的进程表、会话服务、认证网关、操作授权者、系统自身的 principal 与 local adapter、root RuntimeEventPublisher）
            ImportBusService（system.application；注入认证网关、系统自身的 principal 与 local adapter，以及编排器 ImportBusIngestor，后者只取得 root API 的 RootInteractionService 与 RootTopicService、最近轮数、等待应用的时限与观测 sink）
            SystemReadinessService（system.application）
            root API：RootAgentProfileService / RootMemoryTaskService / RootSessionService / RootWorkspaceAssetService（workspace.capability.root；注入操作授权者，不接触读取视图），连同上面的 RootMemoryService 与 RootTopicService 交给门面
       -> HiveMemorySystem（以上产物交给门面）
       -> 接管写入意图：读回登记，再订阅失效与结算事件
```

八个 Bundle 是装配器的私有交接对象，不是公共协议。它们的作用是让依赖顺序显式可读：运行时先存在，注册表再解析模型配置，LLM 服务随后创建，Gateway 的请求参数同时解析，访问控制装载两类登记并组装认证网关与操作授权者，随后构建进程设施与 actor API、操作入口，Alice 构建时即可注入入口；root 话题 API 随进程设施构建，供进程线程管理为这一轮确定话题，其余 root API 在服务阶段构建：交互提交的 root API 只交给执行器与 Import Bus，记忆 root API 同时交给执行器与门面，管理用的 root API 经门面交给 HTTP 管理路由；子系统共享全局基础设施，服务最后只拿到公共总线、认证网关或操作授权者、必要配置与 AssetStore 读取端口。接入注册表由 `SystemActorAccessRegistry.from_config` 装配：登记了 `credential_env` 的来源在这时按与其他配置相同的来源读取凭据（进程环境变量优先，其次是 `.env`），环境变量为空时告警并照常装配（[认证与访问登记](../workspace/authentication.md#1-两阶段认证)）。认证网关注入任务进程的注册入口与 Import Bus 服务，并经 `HiveMemorySystem.access_gateway` 暴露给 server 与 MCP 入口，另以只含子工作 actor 准入的 `SubActorAdmission` 端口注入进程线程管理 `ProcessThreads`；系统自身的 principal（`SYSTEM_PRINCIPAL_ID`）与 `local` adapter 只由组合根引用，注入注册入口与 Import Bus 服务，两者以它认证系统的 root 工作 actor（[认证与访问登记](../workspace/authentication.md#5-系统自身的-principal)）；进程表与 `ProcessThreads` 在 actor API 之前构建，注入执行器（主线程）、操作入口与 actor API（线程解析、取得派发话题与子线程派生），无需延迟绑定；操作授权者注入 root API（`authorize_root`）、actor API（`authorize_agent`）、任务进程的执行器与 CPU 分配（Gateway、Profile 与附件的 `authorize_root`；预检索经操作入口由 actor API 授权）、注册入口（取消的 `authorize_root`）与进程线程管理（操作快照的只读查询）；Import Bus 服务不注入操作授权者，编排器需要授权的步骤经 root API；任务进程的编排依赖只交给执行器，注册入口只拿到执行器与生命周期依赖（[任务进程](../workspace/task-process.md)）；Gateway、Patchouli 与 Alice 不注入任何认证或授权对象（访问模型见[身份与授权](../workspace/identity-and-authorization.md#2-访问边界两阶段认证与两阶段授权)第 2 节）。

### 1.1 Runtime bundle

机制实现均位于 `components` 包，System 只创建实例并管理启停：

- `GlobalSystemBus`：跨子系统 public route 的 RPC/Pub/Sub 交接面；
- `GlobalMaintenanceScheduler`：在当前主 `asyncio` loop 调度维护任务；
- `RuntimeEventBus`：启用时保存有界观测事件和订阅队列；
- `NullRuntimeEventSink`：观测关闭时的无副作用替代实现；
- `InMemoryWorkspaceAssetStore`：workspace 的进程内 WorkspaceAsset working set，保存当前资产、representation、opaque ref 和 lease；不按 Workspace 复制实例，由组合根创建并在关闭时最后清理；
- `WorkspaceReadView` 提供 Workspace 的写入意图登记、原子读取缓存和读取器。图纸读取器通过全局总线请求 Patchouli 解析图纸，每次读取都重新请求。

组合根把同一个图纸读取器注入 `CPUAllocator` 和 `ActorAgentService`。前者在系统阶段授权后为主线程准备图纸，后者检查调用方的 `agent.call` 权限后读取被调用方的图纸。两条路径共用读取器，授权仍分别执行。Alice 经操作入口发起请求，不直接调用读取器。分工见 [ADR-0009](../architecture/decisions/0009-workspace-capabilities-and-resource-operations.md)。

任务进程经 `ProcessThreads` 管理执行线程，操作入口通过线程端口解析句柄。CPU 驱动把句柄绑定为操作提交函数。上传应用服务直接持有 `WorkspaceAssetStore` 命令端口，附件上传不经过全局总线。

观测设施和业务总线在装配阶段就分开，是为了让 RuntimeEvent 的失败不会阻塞一次正常业务调用。

组合根另创建共享 `ConversationSessionService`，把相同实例注入 `RootSessionService`、任务注册入口与执行器；它只接收 `WorkspaceSessionConfig`。root 会话服务由门面供 HTTP 管理路由取得。

### 1.2 Registry bundle

`ProviderRegistry` 保存 provider 凭证与环境配置的合并结果；`ModelRegistry` 根据模型引用解析 Gateway 的 LLM 配置。System 在子系统构建前完成这一步，解析结果随后转换为请求参数（第 1.3 节），使 Gateway 使用已经解析过的配置，而不是在请求路径里重新读取凭证。

注册表是 System 的全局资源，但它不拥有模型调用，也不决定某次请求使用哪条业务流程。具体运行时仍由 Gateway、Patchouli 或 Alice 按各自契约消费。

### 1.3 LLM bundle

System 只创建一个 `LiteLLMService`，它是 `infrastructure.llm.base.BaseLLMService` 的唯一实现，注入 Gateway、Patchouli 与 Alice。服务无状态：不读取配置、不持有默认模型或凭证，每次调用的模型、凭证与采样参数都由请求参数 `LLMRequestParams` 携带。服务不绑定配置是为了让共享实例不可能串用参数：按配置绑定实例再以单例共享时，后构造的组件会静默拿到先构造组件的模型与凭证；逐次携带参数从结构上排除这种情况。

组合根把 `gateway.llm`（`ModelSelection`）经 `ModelRegistry.resolve` 解析为请求参数，不写回配置对象（见 [System 配置与注册表](./configuration.md#3-registry-解析)）：选择中给出的 temperature、top_p 与 max_tokens 覆盖模型默认值，未给出的取模型定义的默认值；思考强度只在选择中给出时发送，停止序列不属于组件调参。配置为 `null` 时没有请求参数，Gateway 按无 LLM 降级。Alice 的请求参数逐帧由同一个 `resolve` 解析，见 [Agent Runtime](../alice/agent-runtime.md#4-模型选择与-mtp-生成器)。

组合根不解析 `patchouli.llm`。子系统选了哪些能力、其中哪些要用模型，由子系统自己的装配决定，宿主不掌握这份清单。宿主替它提前解析，配置里一个用不到、又已从模型清单中删掉的模型名就会让整个系统装配失败。所以组合根只把共享服务与注册表的 `resolve` 交给 Patchouli，由它在选用进展写作时自己解析一次（[记忆生成](../patchouli/generation.md#怎样装配)）；没有选用时，这一项填什么都不影响装配，选用了而模型不在清单里时装配失败。

服务接口只有一个入口 `complete(messages, params, *, stream=False)`：

- 完整调用返回 `LLMCompletion`（首个候选的文本、工具调用、模型服务返回的 assistant 消息原样、提供商报告的 finish_reason 与可缺省用量）；只有工具调用时文本为空串，既没有文本也没有工具调用时以 `ModelProviderError` 结束，空字符串仍是文本；
- 请求可以携带工具（`LLMRequestParams.tools`：名称、一句说明、参数的 JSON Schema），由模型决定调用哪些（`tool_choice` 固定为 `auto`：DeepSeek 在思考模式下不接受 `required`，`auto` 对各家都成立）；工具调用（`LLMToolCall`）带 id、名称与参数原文。调用方把交回的 assistant 消息原样追加进对话，为每个调用以 `tool_result_message` 交回一条 `tool` 消息，提供商要求回传的字段随之保留，调用方不需要知道是哪一家；`LLMToolCall.parsed_arguments` 把参数解析为 JSON 对象，不合法或顶层不是对象时为 `None`。工具与 JSON 输出互斥，同时给出时构造失败；流式调用不支持工具，带工具时直接拒绝。现在使用工具调用的只有馆长（[Patchouli 生成](../patchouli/generation.md)第 4 节）；
- 流式调用返回可关闭的异步生成器，首次拉取时才发出请求；中间项是非空文本增量，正常耗尽时最后一项携带 finish_reason。流在耗尽、被关闭或拉取时被取消都会关闭提供商响应，关闭失败只记录日志，不替换正在传播的异常或取消；
- 请求参数逐项传给 SDK，为 `None` 或为空的项不发送，凭证缺省时由 SDK 从环境变量读取；JSON 输出要求只在 SDK 明确报告不支持该参数时退回普通补全；
- SDK 异常只在实现中转换为 `core.errors` 的中立错误，完整调用、流式启动与流式拉取采用同一转换，程序错误与取消原样传播，见[错误模型](../contracts/error-model.md#46-模型调用错误)；
- 服务接口本身不重试。接口模块另提供 `complete_with_provider_retry(service, messages, params)`：建立在 `complete` 之上的完整调用，只对提供商失败重试一次（共两次请求），超窗、程序错误与取消不重试；是否采用由使用方决定，当前是 Patchouli 的记忆提取器与馆长（[Patchouli 生成](../patchouli/generation.md#51-重试边界)第 5.1 节）。
- 一项工作需要知道自己调用模型花了多少时，由发布它终态事件的一方建立用量合计 `ModelUsageTally`，以 `tally_model_usage` 设为当前的合计；这期间经 `complete` 完成的每次完整调用，都把提供商报告的用量按模型标识（`LLMRequestParams.model`）记入：调用次数、输入 token、其中命中提供商上下文缓存的部分与总 token。合计靠上下文变量找到，调用方不必逐层交回用量，引擎也不需要知道有人在统计；工作被超时、失败或取消打断时，已经完成的调用仍在合计里，这正是逐层交回做不到的：失败时用量会随异常丢失。提供商没有报告用量的调用、失败的调用与流式调用不记入。现在建立合计的是生成队列的每个任务与话题的每件维护，合计随它们的终态事件发出（[事件契约](../contracts/routes-and-events.md#4-runtimeevent-观测契约)）；话题路由的用量另由 Gateway 交回，写在它的终态事件里。

提供商 SDK 只在 `infrastructure/llm/` 中导入，接口模块 `base.py` 不依赖 SDK；除组合根外，引擎与子系统从 LLM 包只导入接口模块，不导入实现模块或包根。这三条由分层架构测试守护，使更换 SDK 或加入其他实现时，使用方不需要随之修改。

### 1.4 Subsystem bundle

Gateway、Patchouli 和 Alice 由 System 平级装配。System 协调它们的启停，业务如何装配由各子系统决定。例如，话题系统属于 Patchouli，启用话题库也由 Patchouli 的业务配置决定。即使没有启用任何业务，书库也能独立开闭。见 [ADR-0004](../architecture/decisions/0004-memory-library-custody-criteria-and-independence-contract.md)。

| 子系统 | System 负责的部分 | 子系统自己负责的部分 |
|:---|:---|:---|
| Gateway | 注入 `gateway` 配置段、共享 LLM 服务与 Gateway 请求参数、全局总线和观测 sink | GatewayRuntime、命令、上下文、workflow 与公共 process route |
| Patchouli | 注入 `patchouli` 配置段、全局总线、`shared.embedding.default` 的嵌入配置、共享 LLM 服务与注册表的 `resolve`、全局调度器与 `scheduler.tasks` | 按配置装配各项业务与书库里的库、书库的开闭与健康状态；目前有 Agent Profile 与接收交互两项业务，没有公开路由的短期进展库与中期记录库，以及在内部规划、写作与按周期自动加工短期进展的能力，默认都关闭；嵌入配置只在选中中期检索索引时使用，模型只在选用写作时解析，周期检查只在规划与写作都开启时登记到全局调度器（[Patchouli](../patchouli/README.md#当前实现)） |
| Alice | 注入 `alice` / `memory_compiler` 配置段、共享 LLM 服务、全局总线、模型解析端口（`ModelRegistry` 实现 `ModelResolver`）、操作入口（`WorkspaceOperationEntry` 实现 `OperationEntry`）和观测 sink | Agent run、frame、MTP 生成与执行、工具与 ACK alias 集合 |

子系统之间通过 `GlobalSystemBus` 调用公开路由。任务进程从组合根取得 Alice 的 CPU 端口，执行者通过 Workspace 的操作入口发起请求。

### 1.5 写入意图在装配的最后接管

上次正常关闭时，还没有结算的写入意图保存在一个文件里，供这次启动后继续结算（[读取视图与写入意图](../workspace/read-view-and-write-intents.md#31-写盘读回与保留期)）。读回它的同时会删除文件，此后内存里的登记就是唯一的副本。

读回因此放在装配的最后，等 `HiveMemorySystem` 构造完成之后才做。如果先读回、再构造其他组件，构造中途失败时，调用方手里没有可以停止的系统，登记就随这次失败一起丢失。现在的顺序给出两条保证：

- **接管之前失败**：文件原样留着，改正之后重新装配就能读回；
- **接管途中失败**：装配方关闭读取视图，撤销已经建立的订阅，把读回的登记完整写回原处。

构造期间没有子系统启动，不会产生结算。调用方拿到系统时订阅已经生效，即使还没有启动，结算也能找到上次保存的句柄。这些保证针对受控的失败与退出，进程崩溃时读回的登记仍会丢失。

## 2. 启动顺序

当前 `HiveMemorySystem.start()` 的有效顺序是：

```text
Gateway.start
  -> Patchouli.start
  -> Alice.start
  -> GlobalMaintenanceScheduler.start
  -> SYSTEM_READY
```

顺序背后的理由是：先挂载三个子系统的 route，使应用服务有可用的交接面；再启动调度器。Patchouli 在自己启动的最后一步把周期检查登记到调度器，调度器启动之后才开始检查，这时检查要用的路由与消费者都已就绪；停止时调度器先停下，Patchouli 停止时再撤销自己的登记。Import Bus 没有维护任务，也没有启动步骤，组合根构建完成后即可接收导入。`start()` 要求在运行中的 `asyncio` loop 内执行，因为维护调度器不创建隐藏 event loop。

重复 `start()` 不再重复挂载 route 或重启 scheduler，而是发布一次带 `already_started=true` 的生命周期观测并返回。已经停止的系统不能再启动，重启要重新装配。

**启动中断时，宿主先收尾，再传出原来的失败或取消。** 假设 Alice 启动到一半失败。这时 Gateway 与 Patchouli 已经启动，它们各自都不知道后面的步骤失败了，Alice 自己也可能已经取得一部分资源。宿主在进入一步之前就记下它的停止责任，所以失败的那一个也在收尾的范围内：依次停下 Alice、Patchouli 与 Gateway，再释放装配时取得的共享资源。调度器还没有进入启动，不会被停止，也不会报告为已停止。收尾沿用第 3 节的步骤与规则，调用方不需要再停止一次。

`system.start_failed` 在收尾之前发布，记录已经完成的步骤、失败的步骤与异常类名；启动被取消时同样发布。收尾中的错误只写入日志，不替换启动失败的原因。

## 3. 停止顺序

从未启动、启动中断与正常停止共用同一份有序步骤，每次只执行这个实例还欠着的那些。正常启动过的实例执行全部步骤：

```text
ActorAuthenticationGateway.close
  -> GlobalMaintenanceScheduler.stop
  -> ImportBusService.shutdown（停止接收，等待在途导入结束，含等待应用的时间；不排空提交队列）
  -> TaskProcessService.shutdown（关闭未启动的进程，以 system_shutdown 停止已启动的进程并等待进程 task 结束，超时后硬取消；进程在自己的 task 中收尾并释放会话认领）
  -> ConversationSessionService.close_and_clear
  -> Alice.stop
  -> Patchouli.stop
  -> Gateway.stop
  -> WorkspaceReadView.close（退订失效与结算事件，保存写入意图登记，清理派生缓存）
  -> WorkspaceAssetStore.close_and_clear
  -> SYSTEM_STOPPED
```

认证网关最先关闭：此后拒绝新的认证，新的请求、注册与导入都取不到工作 actor；已有进程持有注册时认证的工作 actor，照常收尾，子线程的准入不受网关关闭影响。工作 actor 不登记、不撤销，在途请求由随后各组件的关闭拒绝。操作授权者无状态，不需要关闭。先停调度器是为了阻止新的维护 tick；随后 Import Bus 等待在途导入结束：认证网关已经关闭，新的导入以 503 拒绝，门外等待的导入以 `shutting_down` 拒绝，正在处理的导入继续到应用确认，因为 Patchouli 的提交队列要到 Patchouli 停止时才排空（[Import Bus](./import-bus.md#61-关闭)）。全部任务进程关闭后清空会话，再停止 Alice；任务进程的交互提交由进程持有，进程 task 结束时提交已经结束，Patchouli 不再为它们另行等待。Patchouli 停止期间仍可能结算写入意图、读取附件，读取视图与附件工作集因此都排在它之后：关闭过程中结算的写入先落到登记上，再随登记一起保存。Gateway 撤销后，System 关闭读取视图，最后调用 `WorkspaceAssetStore.close_and_clear()`；Store 不调用 Patchouli controller 的 `wait_all`，也不查询 Topic 或 binding。

从未启动的系统没有子系统与调度器可停，只归还装配时取得的资源，步骤列表里也不出现它们。重复 `stop()` 是幂等的：已经完成的步骤不再执行，全部完成之后再调用，只发布带 `already_stopped=true` 的观测。

### 3.1 一步没有完成时，继续还是停下

一步出错之后，其余清理大多仍然可以安全完成。例如 Alice 停止时报错，此时任务进程都已结束，Patchouli 与 Gateway 照样要停，登记照样要保存；就此中断会留下仍然挂载的路由和没有写回的登记。所以默认的做法是记下错误、继续后面的步骤，最后抛出第一个错误。

有三步例外，没有完成就停在那里：

| 步骤 | 没有完成意味着什么 |
|:---|:---|
| Import Bus 等待在途导入 | 导入可能还在等 Patchouli 应用交互 |
| 任务进程关闭 | 进程可能还在使用会话、附件与各个子系统 |
| Patchouli 停止 | 它仍可能结算写入意图、读取附件 |

继续清理会抽走这些工作正在使用的资源，因此保留后面的全部资源，把未完成的清理写入日志。再次调用 `stop()` 只执行还没有完成的步骤，包括上次失败的那一步。

停止报错时发布 `system.stop_failed`，不发布 `system.stopped`，事件记录第一个失败的步骤与实际完成的步骤。停止途中被取消时向外传出的是取消，即使更早已有步骤报错；事件仍记第一个失败的步骤。字段含义见[事件契约](../contracts/routes-and-events.md#4-runtimeevent-观测契约)。

### 3.2 Server 取得系统之后的收尾

System 只能处理自己启动时的中断。它启动成功之后，Server 还要写插件文件、接上日志广播、创建后台任务，然后才接受请求；其中任何一步失败，System 都无从得知。所以从装配返回的那一刻起，收尾由 Server 负责，范围从启动系统之前开始，直到服务退出。

启动失败、被取消、接单期间被取消与正常退出走同一段收尾，一步出错或被取消，后面的照常执行：

1. 取消模型预热与桌面端插件更新这两个后台任务，等它们都退出。先等任务退出，系统停止时才不会还有任务在使用它。已经在线程里运行的插件安装命令会自己跑完，但不再写安装记录，下次启动会重新安装；
2. 停止系统，再解除进程内的单例引用。停止报错也解除，之后取不到这个旧实例。停止期间单例仍可取得，在途请求由已经关闭的认证网关拒绝；
3. 关闭日志广播，移除日志处理器。

中断时向外传出原来的失败或取消，收尾中的错误只写入日志。正常退出时，停止系统的错误在收尾做完之后传给入口。System 已经发出的 `SYSTEM_READY` 不会因为 Server 随后失败而撤回：它只说明子系统都已启动，不说明服务已经接单。

MCP 会话管理器包在这一切之外：装配系统之前进入，系统停止之后退出（[MCP 记忆访问](../contracts/mcp.md)）。它在任务组中运行，普通异常经过它传出时会包在异常组里，取消不受影响。

## 4. 健康状态与公共入口

`HiveMemorySystem.health()` 汇总：

- 当前 System 是否处于 started 状态；
- Gateway、Patchouli、Alice 各自的 `health()`；
- 推理模型是否就绪，取自 Patchouli 的健康状态；Patchouli 目前不报告模型状态，这一项因此为 `false`。

健康状态是观测和管理入口，不替代业务契约。模型尚未 ready 不等于所有 route 都不存在；反过来，健康返回 `ok` 也不保证一次具体检索或生成调用一定成功。

System 作为门面对外暴露服务属性和 registry/sink 查询，例如 `process_service`（workspace 任务进程编排）、`import_bus_service`（Import Bus：导入，与写入、读当前话题时确定话题）、`root_memory_service` 等 root API 服务、`operation_entry`（组合根装配的同一个操作入口，只供 MCP 入口调用其请求级提交 `execute_request`）、`access_gateway`、`runtime_events`、`model_registry`。actor API 只由操作入口持有，不经门面暴露（[MCP 记忆访问](../contracts/mcp.md#4-确定话题操作入口与授权)）。这些属性方便 HTTP 或其他 adapter 注入依赖，但 adapter 仍应调用服务，不应从属性继续下钻到子系统 Runtime。

## 5. 生命周期不变量与矛盾检查

- 所有 public route 的挂载和撤销必须由对应子系统宿主完成；
- 服务（chat 编排、Import Bus、能力层）不直接持有 Gateway/Patchouli/Alice 实例；
- 除入口外没有包导入 `system`；组件只接收自己的配置段，不持有根配置；
- 维护任务必须在 scheduler 注册，不能由业务组件偷偷创建第二个 interval loop；
- `SYSTEM_READY` 只在所有启动步骤完成后发布，RuntimeEvent 失败不能改变这个判断；
- 读回写入意图是装配的最后一步，它之后不再有可能失败的构造；
- 启动的每一步在进入之前就记下停止责任，新增的启动步骤也要在停止步骤中有对应的一步；
- `SYSTEM_STOPPED` 的观测摘要不等于 submission 已跨进程持久化：`import_bus_shutdown` 只报告 Import Bus 等待的在途请求，交互提交队列是进程内队列，由 Patchouli 停止时排空；
- `WorkspaceAssetStore.close_and_clear()` 必须晚于 Patchouli 停止；任一步骤失败时不得发布伪装成正常完成的 `SYSTEM_STOPPED`；
- 全进程只存在一个 WorkspaceAssetStore 与一个 WorkspaceReadView；写入意图登记、完整引用解析与原子读取缓存由 workspace 持有，结算订阅保留到 Patchouli 停止之后才撤销；
- registry 解析失败、子系统启停失败和业务请求失败不能被统一降级成健康 `ok`。

评审新的组合代码时，优先检查是否出现第二个 GlobalSystemBus、应用层直连子系统 Runtime、启动失败后仍接受请求，或把 RuntimeEvent 当作控制信号的情况。

## 6. 验证入口

- `src/hivememory/system/assembler.py`
- `src/hivememory/system/system.py`
- `src/hivememory/server/app.py`、`src/hivememory/server/deps.py`（Server 的收尾）
- `tests/unit/system/test_hivememory_system.py`（启动中断的收尾、停止出错后继续或停下、重复启停）
- `tests/unit/system/test_lifecycle.py`（停止期间的结算先落到登记再保存、取消优先于更早的错误）
- `tests/unit/system/test_assembler.py`（Gateway 的请求参数，Patchouli 的配置不影响装配，选用写作时清单外的模型让装配失败）
- `tests/integration/system/test_patchouli_generation.py`（宿主交出的模型服务、解析入口与调度器驱动 Patchouli 写进展，重新装配后接着写）
- `tests/unit/server/routers/test_app_lifespan.py`（Server 每种退出方式的收尾）
- `tests/unit/architecture/test_package_layers.py`（含 LLM SDK 与实现模块的导入边界）
- `tests/unit/workspace/assets/test_store.py`
- `tests/integration/system/test_workspace_asset_runtime.py`（对象图与停止顺序）
- `tests/unit/system/contracts/test_contracts.py`
- `tests/integration/system/test_startup_interruption.py`（真实宿主启动中断之后不遗留路由、订阅、任务与共享资源）
- `tests/integration/system/test_workspace_intent_subscription.py`（装配、启停与 Server 退出的各种中断之后，下一次装配都能读回登记）
