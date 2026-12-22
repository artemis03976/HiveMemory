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
related_contracts:
  - docs/contracts/subsystem-contracts.md
  - docs/contracts/routes-and-events.md
  - docs/architecture/boundaries.md
related_docs:
  - docs/workspace/README.md
  - docs/system/import-bus.md
last_reviewed: 2026-12-22
---

# System 组合根与生命周期

`HiveMemorySystem` 是进程内顶层宿主与入口使用的门面。它把 Gateway、Patchouli、Alice、workspace 设施、应用服务和共享运行时放到同一条可推理的生命周期里，但不替任何子系统执行领域工作。

这个边界是项目从旧对象图中抽离出来的关键结果。若 HTTP router 或某个子系统自己装配依赖，就会出现多套总线、不同的取消状态和不一致的启停顺序；若 System 进一步拥有记忆算法、Gateway workflow 或 Agent loop，又会重新成为一个无法替换的全能总管。因此 System 只拥有组合关系、进程级状态与系统级能力，并位于依赖图顶点：它可以导入任何下层包完成装配，而除入口外没有包导入它。组件需要的配置由 System 从根配置（`config.app`）中取出对应配置段注入，组件不持有根配置。

## 1. 组合结构

`SystemAssembler.assemble()` 按七步生成中间产物，最后交给 `HiveMemorySystem`：

```text
HiveMemorySystem.build(config)
  -> SystemAssembler
       -> runtime bundle
             GlobalSystemBus / GlobalMaintenanceScheduler（components）
             RuntimeEventBus / NullRuntimeEventSink（components）
             InMemoryWorkspaceAssetStore（workspace.assets；进程级唯一）
             WorkspaceReadView（写入意图登记与读取视图；子系统构建前订阅全局事件）
       -> registries bundle
            ProviderRegistry
            ModelRegistry
       -> llm bundle（在注册表预解析组件 LLM 配置之后）
            LiteLLMService（infrastructure.llm；进程级唯一，Gateway / Patchouli / Alice 共享）
            Gateway 与 Librarian 的请求参数（各自的 ModelSelection 经 ModelRegistry.resolve 解析）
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
            GatewaySystem / PatchouliSystem / AliceSystem（各自只接收自己的配置段与共享 LLM 服务；Alice 注入操作入口）
       -> service bundle
            CPUAllocator（workspace.process；注入操作授权者、Profile 读取端口（读取视图的 ProfileResolver）、AssetStore 只读 reader 与 memory_compiler / attachment_compiler 配置段）
            RootInteractionService（workspace.capability.root；注入全局总线、操作授权者与 Gateway 请求时限；同一实例交给执行器与 Import Bus 的编排器，不经门面）
            RootMemoryService（workspace.capability.root；注入操作授权者；同一实例交给执行器与门面）
            TaskProcessRunner（workspace.process，四阶段骨架；注入全局总线、CPU 端口（AliceSystem.cpu_port）、会话服务、CPUAllocator、ProcessThreads、操作入口（预检索）、RootInteractionService 与 RootMemoryService、操作授权者与 Gateway 请求超时）
            TaskProcessService（workspace.process，注册入口；注入 TaskProcessRunner、共享的进程表、会话服务、认证网关、操作授权者、系统自身的 principal 与 local adapter、root RuntimeEventPublisher）
            ImportBusService（system.application；注入认证网关、系统自身的 principal 与 local adapter，以及编排器 ImportBusIngestor，后者只取得 root API 的 RootInteractionService 与 RootTopicService、最近轮数、等待写成的时限与观测 sink）
            SystemReadinessService（system.application）
            root API：RootAgentProfileService / RootMemoryTaskService / RootSessionService / RootWorkspaceAssetService（workspace.capability.root；注入操作授权者，不接触读取视图），连同上面的 RootMemoryService 与 RootTopicService 交给门面
```

八个 Bundle 是装配器的私有交接对象，不是公共协议。它们的作用是让依赖顺序显式可读：运行时先存在，注册表再解析模型配置，LLM 服务随后创建并取得组件请求参数，访问控制装载两类登记并组装认证网关与操作授权者，随后构建进程设施与 actor API、操作入口，Alice 构建时即可注入入口；root 话题 API 随进程设施构建，供进程线程管理为这一轮确定话题，其余 root API 在服务阶段构建：交互提交的 root API 只交给执行器与 Import Bus，记忆 root API 同时交给执行器与门面，管理用的 root API 经门面交给 HTTP 管理路由；子系统共享全局基础设施，服务最后只拿到公共总线、认证网关或操作授权者、必要配置与 AssetStore 读取端口。接入注册表由 `SystemActorAccessRegistry.from_config` 装配：登记了 `credential_env` 的来源在这时按与其他配置相同的来源读取凭据（进程环境变量优先，其次是 `.env`），环境变量为空时告警并照常装配（[认证与访问登记](../workspace/authentication.md#1-两阶段认证)）。认证网关注入任务进程的注册入口与 Import Bus 服务，并经 `HiveMemorySystem.access_gateway` 暴露给 server 与 MCP 入口，另以只含子工作 actor 准入的 `SubActorAdmission` 端口注入进程线程管理 `ProcessThreads`；系统自身的 principal（`SYSTEM_PRINCIPAL_ID`）与 `local` adapter 只由组合根引用，注入注册入口与 Import Bus 服务，两者以它认证系统的 root 工作 actor（[认证与访问登记](../workspace/authentication.md#5-系统自身的-principal)）；进程表与 `ProcessThreads` 在 actor API 之前构建，注入执行器（主线程）、操作入口与 actor API（线程解析、取得派发话题与子线程派生），无需延迟绑定；操作授权者注入 root API（`authorize_root`）、actor API（`authorize_agent`）、任务进程的执行器与 CPU 分配（Gateway、Profile 与附件的 `authorize_root`；预检索经操作入口由 actor API 授权）、注册入口（取消的 `authorize_root`）与进程线程管理（操作快照的只读查询）；Import Bus 服务不注入操作授权者，编排器需要授权的步骤经 root API；任务进程的编排依赖只交给执行器，注册入口只拿到执行器与生命周期依赖（[任务进程](../workspace/task-process.md)）；Gateway、Patchouli 与 Alice 不注入任何认证或授权对象（访问模型见[身份与授权](../workspace/identity-and-authorization.md#2-访问边界两阶段认证与两阶段授权)第 2 节）。

### 1.1 Runtime bundle

机制实现均位于 `components` 包，System 只创建实例并管理启停：

- `GlobalSystemBus`：跨子系统 public route 的 RPC/Pub/Sub 交接面；
- `GlobalMaintenanceScheduler`：在当前主 `asyncio` loop 调度维护任务；
- `RuntimeEventBus`：启用时保存有界观测事件和订阅队列；
- `NullRuntimeEventSink`：观测关闭时的无副作用替代实现；
- `InMemoryWorkspaceAssetStore`：workspace 的进程内 WorkspaceAsset working set，保存当前资产、representation、opaque ref 和 lease；不按 Workspace 复制实例，由组合根创建并在关闭时最后清理；
- `WorkspaceReadView`：共享写入意图登记与读取视图（完整原子缓存、失效代次，以及记忆与 Profile 两个读取器；Profile 不缓存），L2 冷读经 `GlobalSystemBus` 调用 Patchouli backing 路由；Alice 全部资源读取（含 SEARCH、CALL Profile）经 actor API 使用该视图，CPU 分配的 Profile 解析与列出在 root 授权后直接使用该视图的 `ProfileResolver`。组合根创建后立即订阅 canonical 变更与三种写入意图结算事件，早于子系统构建及请求接收。

写入意图登记、完整引用解析与原子读取缓存由 workspace 唯一持有；Alice 不持有自己的资源缓存或 resolver。CPUAllocator 只依赖 Profile 读取协议，runner、操作入口与 actor API 只经 `ProcessThreads` 派生、解析与结束线程，不导入认证一侧；任务进程只导入能力层中的 root API，能力层不导入任务进程；CPU 驱动把不透明的线程句柄绑定为操作提交函数。WorkspaceAsset 命令端口由上传应用服务直接持有，附件上传不经过全局总线。

观测设施和业务总线在装配阶段就分开，是为了让 RuntimeEvent 的失败不会阻塞一次正常业务调用。

组合根另创建共享 `ConversationSessionService`，把相同实例注入 `RootSessionService`、任务注册入口与执行器；它只接收 `WorkspaceSessionConfig`。root 会话服务由门面供 HTTP 管理路由取得。

### 1.2 Registry bundle

`ProviderRegistry` 保存 provider 凭证与环境配置的合并结果；`ModelRegistry` 根据模型引用解析 Gateway/Librarian 的 LLM 配置。System 在子系统构建前完成这一步，解析结果随后转换为请求参数（第 1.3 节），使 Gateway 和 Patchouli 使用已经解析过的配置，而不是在请求路径里各自重新读取凭证。

注册表是 System 的全局资源，但它不拥有模型调用，也不决定某次请求使用哪条业务流程。具体运行时仍由 Gateway、Patchouli 或 Alice 按各自契约消费。

### 1.3 LLM bundle

System 只创建一个 `LiteLLMService`，它是 `infrastructure.llm.base.BaseLLMService` 的唯一实现，注入 Gateway、Patchouli 与 Alice。服务无状态：不读取配置、不持有默认模型或凭证，每次调用的模型、凭证与采样参数都由请求参数 `LLMRequestParams` 携带。服务不绑定配置是为了让共享实例不可能串用参数：按配置绑定实例再以单例共享时，后构造的组件会静默拿到先构造组件的模型与凭证；逐次携带参数从结构上排除这种情况。

组合根把 `gateway.llm` 与 `patchouli.llm`（`ModelSelection`）各自经 `ModelRegistry.resolve` 解析为请求参数，不写回配置对象（见 [System 配置与注册表](./configuration.md#3-registry-解析)）：选择中给出的 temperature、top_p 与 max_tokens 覆盖模型默认值，未给出的取模型定义的默认值；思考强度只在选择中给出时发送，停止序列不属于组件调参。配置为 `null` 的组件参数为 `None`：Gateway 按无 LLM 降级，Patchouli 不为话题命名。Alice 的请求参数逐帧由同一个 `resolve` 解析，见 [Agent Runtime](../alice/agent-runtime.md#4-模型选择与-mtp-生成器)。

服务接口只有一个入口 `complete(messages, params, *, stream=False)`：

- 完整调用返回 `LLMCompletion`（首个候选的文本、工具调用、模型服务返回的 assistant 消息原样、提供商报告的 finish_reason 与可缺省用量）；只有工具调用时文本为空串，既没有文本也没有工具调用时以 `ModelProviderError` 结束，空字符串仍是文本；
- 请求可以携带工具（`LLMRequestParams.tools`：名称、一句说明、参数的 JSON Schema），由模型决定调用哪些（`tool_choice` 固定为 `auto`：DeepSeek 在思考模式下不接受 `required`，`auto` 对各家都成立）；工具调用（`LLMToolCall`）带 id、名称与参数原文。调用方把交回的 assistant 消息原样追加进对话，为每个调用以 `tool_result_message` 交回一条 `tool` 消息，提供商要求回传的字段随之保留，调用方不需要知道是哪一家；`LLMToolCall.parsed_arguments` 把参数解析为 JSON 对象，不合法或顶层不是对象时为 `None`。工具与 JSON 输出互斥，同时给出时构造失败；流式调用不支持工具，带工具时直接拒绝。现在使用工具调用的只有馆长（[Patchouli 生成](../patchouli/generation.md)第 4 节）；
- 流式调用返回可关闭的异步生成器，首次拉取时才发出请求；中间项是非空文本增量，正常耗尽时最后一项携带 finish_reason。流在耗尽、被关闭或拉取时被取消都会关闭提供商响应，关闭失败只记录日志，不替换正在传播的异常或取消；
- 请求参数逐项传给 SDK，为 `None` 或为空的项不发送，凭证缺省时由 SDK 从环境变量读取；JSON 输出要求只在 SDK 明确报告不支持该参数时退回普通补全；
- SDK 异常只在实现中转换为 `core.errors` 的中立错误，完整调用、流式启动与流式拉取采用同一转换，程序错误与取消原样传播，见[错误模型](../contracts/error-model.md#46-模型调用错误)；
- 服务接口本身不重试。接口模块另提供 `complete_with_provider_retry(service, messages, params)`：建立在 `complete` 之上的完整调用，只对提供商失败重试一次（共两次请求），超窗、程序错误与取消不重试；是否采用由使用方决定，当前是 Patchouli 的记忆提取器与馆长（[Patchouli 生成](../patchouli/generation.md#51-重试边界)第 5.1 节）。
- 一项工作需要知道自己调用模型花了多少时，由发布它终态事件的一方建立用量合计 `ModelUsageTally`，以 `tally_model_usage` 设为当前的合计；这期间经 `complete` 完成的每次完整调用，都把提供商报告的用量按模型标识（`LLMRequestParams.model`）记入：调用次数、输入 token、其中命中提供商上下文缓存的部分与总 token。合计靠上下文变量找到，调用方不必逐层交回用量，引擎也不需要知道有人在统计；工作被超时、失败或取消打断时，已经完成的调用仍在合计里，这正是逐层交回做不到的：失败时用量会随异常丢失。提供商没有报告用量的调用、失败的调用与流式调用不记入。现在建立合计的是话题的每次命名，合计随 `topic.named` 的终态事件发出（[事件契约](../contracts/routes-and-events.md#4-runtimeevent-观测契约)）；话题路由的用量另由 Gateway 交回，写在它的终态事件里。

提供商 SDK 只在 `infrastructure/llm/` 中导入，接口模块 `base.py` 不依赖 SDK；除组合根外，引擎与子系统从 LLM 包只导入接口模块，不导入实现模块或包根。这三条由分层架构测试守护，使更换 SDK 或加入其他实现时，使用方不需要随之修改。

### 1.4 Subsystem bundle

三个子系统以平级宿主装配：

| 子系统 | System 负责的部分 | 子系统自己负责的部分 |
|:---|:---|:---|
| Gateway | 注入 `gateway` 配置段、共享 LLM 服务与 Gateway 请求参数、全局总线和观测 sink | GatewayRuntime、命令、上下文、workflow 与公共 process route |
| Patchouli | 注入 `patchouli` / `shared` / `scheduler` 配置段、共享 LLM 服务与 Librarian 请求参数、全局总线、维护调度器、观测 sink、AssetStore 只读 reader（供 Artifact promotion） | 话题系统（交互的接收、归属与话题池）、按配置启用的短期记忆、Agent Profile；开发线上的版本只装配这几项，中期记忆与记忆加工的装配代码保留、不调用（[Patchouli](../patchouli/README.md)） |
| Alice | 注入 `alice` / `memory_compiler` 配置段、共享 LLM 服务、全局总线、模型解析端口（`ModelRegistry` 实现 `ModelResolver`）、操作入口（`WorkspaceOperationEntry` 实现 `OperationEntry`）和观测 sink | Agent run、frame、MTP 生成与执行、工具与 ACK alias 集合 |

System 不通过这些宿主的具体 Runtime 互相串联；跨边界链路由服务（chat 编排、Import Bus、能力层）通过 `GlobalSystemBus` 发起。

## 2. 启动顺序

当前 `HiveMemorySystem.start()` 的有效顺序是：

```text
Gateway.start
  -> Patchouli.start
  -> Alice.start
  -> GlobalMaintenanceScheduler.start
  -> SYSTEM_READY
```

顺序背后的理由是：先挂载三个子系统的 route，使应用服务有可用的交接面；再启动调度器。Patchouli 启动时先开启话题线程（逐项执行全部 Workspace 话题读写的一条工作线程），在这个线程上打开书库中的话题库，再挂载路由；话题根目录下直接留有旧版本的话题日志时，话题库拒绝打开，Patchouli 启动随之失败，不把这个目录当作空库打开。开发线上的 Patchouli 只在短期记忆能加工时注册感知的周期检查，没有任务时调度器照常启动。Import Bus 没有维护任务，也没有启动步骤，组合根构建完成后即可接收导入。`start()` 要求在运行中的 `asyncio` loop 内执行，因为维护调度器不创建隐藏 event loop。

重复 `start()` 不再重复挂载 route 或重启 scheduler，而是发布一次带 `already_started=true` 的生命周期观测并返回。启动失败会发布 `system.start_failed`，保留已完成步骤和第一个未完成步骤后继续抛出原异常。

当前实现没有在 `start()` 失败后自动逆序回滚已启动的子系统；调用方不能把失败事件误读为已经完成清理。这个限制需要在后续生命周期增强中单独处理，不通过隐式补偿掩盖。

## 3. 停止顺序

当前 `stop()` 的有效顺序是：

```text
ActorAuthenticationGateway.close
  -> GlobalMaintenanceScheduler.stop
  -> ImportBusService.shutdown（停止接收，等待在途导入结束，含等待写成的时间；不等话题线程）
  -> TaskProcessService.shutdown（关闭未启动的进程，以 system_shutdown 停止已启动的进程并等待进程 task 结束，超时后硬取消；进程在自己的 task 中收尾并释放会话认领）
  -> ConversationSessionService.close_and_clear
  -> Alice.stop
  -> Patchouli.stop
  -> Gateway.stop
  -> WorkspaceReadView.close
  -> WorkspaceAssetStore.close_and_clear
  -> SYSTEM_STOPPED
```

认证网关最先关闭：此后拒绝新的认证，新的请求、注册与导入都取不到工作 actor；已有进程持有注册时认证的工作 actor，照常收尾，子线程的准入不受网关关闭影响。工作 actor 不登记、不撤销，在途请求由随后各组件的关闭拒绝。操作授权者无状态，不需要关闭。先停调度器是为了阻止新的维护 tick；随后 Import Bus 等待在途导入结束：认证网关已经关闭，新的导入以 503 拒绝，门外等待的导入以 `shutting_down` 拒绝，正在处理的导入继续到写成确认，因为 Patchouli 的话题线程要到 Patchouli 停止时才关闭（[Import Bus](./import-bus.md#61-关闭)）。全部任务进程关闭后清空会话，再停止 Alice；任务进程的交互提交由进程持有，进程 task 结束时提交已经结束。Alice 停止时卸载自己的 run route；此后 Patchouli 才停止：先等已交给话题线程的接收与确认结束（包括调用方已经超时或离开的操作，它们的建题事件与命名判断照常发出），再取消在途的话题命名，再等话题线程上剩余的操作结束；卸下公共入口与局部路由之后，在同一个线程上关闭话题库，最后退出线程。原文随写随落盘，关闭时没有需要保存的交互。Gateway 撤销后，System 关闭 workspace 运行时（停止新读、取消结算与 canonical 变更订阅、清理派生缓存，不触碰 canonical 数据），最后调用 `WorkspaceAssetStore.close_and_clear()`；Store 不调用 Patchouli controller 的 `wait_all`，也不查询 Topic 或 binding。

重复 `stop()` 会保持幂等：scheduler 已停止时不重复等待，未启动的系统仍会等待 Import Bus 的在途导入并发布 `already_stopped=true`。`system.stopped` 与 `system.stop_failed` 的 `import_bus_shutdown` 字段报告 Import Bus 开始关闭时的在途请求数（`waited_requests`）。任一步骤失败都会发布 `system.stop_failed`，记录已完成步骤、失败步骤、scheduler 状态和 Import Bus 的等待结果后抛出异常。

对于从未成功启动的 System，`stop()` 在关闭认证网关、等待 Import Bus 在途导入、关闭任务进程并清空会话后，即可关闭读取视图、清空 AssetStore 并返回，不会伪造 Alice、Patchouli 或 Gateway 已完成停止；正常已启动实例才执行上面列出的完整逆序。

## 4. 健康状态与公共入口

`HiveMemorySystem.health()` 汇总：

- 当前 System 是否处于 started 状态；
- Gateway、Patchouli、Alice 各自的 `health()`；
- Patchouli 模型是否 ready。

开发线上的 Patchouli 不装配推理模型，模型是否 ready 的查询随中期记忆一起断开，`health()` 与 `/health/ready` 调用时报错（[Patchouli](../patchouli/README.md)）。

健康状态是观测和管理入口，不替代业务契约。模型尚未 ready 不等于所有 route 都不存在；反过来，健康返回 `ok` 也不保证一次具体检索或生成调用一定成功。

System 作为门面对外暴露服务属性和 registry/sink 查询，例如 `process_service`（workspace 任务进程编排）、`import_bus_service`（Import Bus：导入，与写入、读当前话题时确定话题）、`root_memory_service` 等 root API 服务、`operation_entry`（组合根装配的同一个操作入口，只供 MCP 入口调用其请求级提交 `execute_request`）、`access_gateway`、`runtime_events`、`model_registry`。actor API 只由操作入口持有，不经门面暴露（[MCP 记忆访问](../contracts/mcp.md#4-确定话题操作入口与授权)）。这些属性方便 HTTP 或其他 adapter 注入依赖，但 adapter 仍应调用服务，不应从属性继续下钻到子系统 Runtime。

## 5. 生命周期不变量与矛盾检查

- 所有 public route 的挂载和撤销必须由对应子系统宿主完成；
- 服务（chat 编排、Import Bus、能力层）不直接持有 Gateway/Patchouli/Alice 实例；
- 除入口外没有包导入 `system`；组件只接收自己的配置段，不持有根配置；
- 维护任务必须在 scheduler 注册，不能由业务组件偷偷创建第二个 interval loop；
- `SYSTEM_READY` 只在所有启动步骤完成后发布，RuntimeEvent 失败不能改变这个判断；
- `SYSTEM_STOPPED` 的观测摘要不说明交互是否写成：`import_bus_shutdown` 只报告 Import Bus 等待的在途请求；已交给话题线程的操作由 Patchouli 停止时等它们写完，没有写成的轮次不跨进程保存，由调用方以原标识重发；
- `WorkspaceAssetStore.close_and_clear()` 必须晚于 Patchouli 停止；失败时不得发布伪装成正常完成的 `SYSTEM_STOPPED`；
- 全进程只存在一个 WorkspaceAssetStore 与一个 WorkspaceReadView；写入意图登记、完整引用解析与原子读取缓存由 workspace 持有，结算订阅保留到 Patchouli 停止之后才撤销；
- registry 解析失败、子系统启停失败和业务请求失败不能被统一降级成健康 `ok`。

评审新的组合代码时，优先检查是否出现第二个 GlobalSystemBus、应用层直连子系统 Runtime、启动失败后仍接受请求，或把 RuntimeEvent 当作控制信号的情况。

## 6. 验证入口

- `src/hivememory/system/assembler.py`
- `src/hivememory/system/system.py`
- `tests/unit/system/test_hivememory_system.py`
- `tests/unit/system/test_lifecycle.py`
- `tests/unit/system/test_assembler.py`（组件 LLM 请求参数各自独立）
- `tests/unit/architecture/test_package_layers.py`（含 LLM SDK 与实现模块的导入边界）
- `tests/unit/workspace/assets/test_store.py`
- `tests/integration/system/test_workspace_asset_runtime.py`（对象图与停止顺序）
- `tests/unit/system/contracts/test_contracts.py`
- `tests/integration/system/test_workspace_intent_subscription.py`（构建即订阅与停止即取消订阅）
