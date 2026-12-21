---
title: Routes and Events
status: current
owner: system
scope: global-routes-and-events
code_paths:
  - src/hivememory/server/deps.py
  - src/hivememory/core/contracts/route.py
  - src/hivememory/patchouli/contracts/public_routes.py
  - src/hivememory/gateway/contracts/public_routes.py
  - src/hivememory/alice/interface/cpu.py
  - src/hivememory/alice/interface/output.py
  - src/hivememory/server/routers/chat.py
  - src/hivememory/server/models/chat.py
  - src/hivememory/server/routers/import_bus.py
  - src/hivememory/server/models/import_bus.py
  - src/hivememory/system/services/import_bus/events.py
  - src/hivememory/core/contracts/events.py
  - src/hivememory/core/contracts/runtime_events.py
  - src/hivememory/components/bus/
  - src/hivememory/components/events/bus.py
  - src/hivememory/components/events/operations.py
  - src/hivememory/components/scheduler/async_scheduler.py
  - src/hivememory/alice/events.py
  - src/hivememory/workspace/process/events.py
related_contracts:
  - docs/contracts/subsystem-contracts.md
  - docs/contracts/error-model.md
  - docs/contracts/mcp.md
related_docs:
  - docs/workspace/README.md
  - docs/system/import-bus.md
last_reviewed: 2026-12-21
---

# 公开路由与事件

本文是进程内跨子系统路由名、事件名和投递语义的规范入口；第 6 节同时固化共享身份交接、会话管理、Chat SSE 与导入入口的 HTTP 契约。

全局总线的目标是解除对象图耦合：Gateway 与 workspace 可以请求 Patchouli 的公共能力，却不需要持有它的 Runtime、Service 或存储对象。它不是为了把单体进程伪装成分布式系统，也不提供网络消息中间件的可靠性语义。明确这一点很重要，否则调用方容易把一次普通函数交接误写成无人负责的事件流，或反过来依赖总线并未承诺的持久化、重试和 exactly-once。

## 1. 总线语义

`GlobalSystemBus` 继承 `AsyncSystemBus`，只服务跨子系统公开能力。

选择 RPC 还是 Pub/Sub，取决于发布者是否必须得到一个确定结果。需要数据、确认或失败传播时使用 RPC；只需告知其他所有者“某件事已经发生”，且发布者不依赖订阅结果时使用 Pub/Sub。两者都能减少直接对象依赖，但不能互相替代。

### 1.1 RPC

- `register(route, handler)`：一个 route 对应一个 handler；重复注册会覆盖并记录 warning；
- `unregister(route)`：移除 handler，不存在时为 no-op；
- `request(route, *args, **kwargs)`：调用 handler 并等待结果；
- 未注册 route：抛出 `KeyError`；
- handler 应为 async；当前实现为兼容测试和适配器，也会直接返回非 awaitable 值。

RPC 不提供持久化、重试、跨进程投递或版本协商。

RPC 的等待关系也意味着责任关系：handler 的返回值或异常直接决定本次调用能否继续。将需要确定结果的检索、话题准备或交互提交改为 Pub/Sub，会让顶层链路无法知道工作何时完成，也无法可靠决定下一步。

### 1.2 Pub/Sub

- `subscribe(event, callback)`：同一事件可以有多个 async subscriber；
- `publish(event, ...)`：按订阅列表逐个等待 callback；
- 没有订阅者：静默 no-op；
- 单个 subscriber 异常：记录错误并继续，不传播给 publisher；
- `unsubscribe`：只移除指定 callback。

Pub/Sub 是通知语义，不能用于要求调用方获得确定返回值的工作流。

订阅者失败不传播给 publisher，是为了让通知的次要消费者彼此隔离；代价是事件不能承担必须成功的业务提交。若业务正确性依赖某个 subscriber 完成，就应将那一步建模为 RPC 或由明确所有者编排，而不是继续增加隐式订阅顺序。

## 2. 规范路由名

公开 route 的名称与签名由提供方 `contracts/public_routes.py` 中的 `PatchouliRoutes`、`GatewayPublicRoutes` 声明。调用方直接导入这些类型化 route；core 的 `Route` / `route` 只提供依赖中立的泛型原语。静态注册、调用与绑定表检查，以及运行时参数检查的分工见[运行时机制](../components/runtime-and-bus.md#1-globalsystembus)。

一个公开调用的契约由三部分共同构成：route 字符串确定能力身份，handler 参数名和调用形式确定交接方式，公共模型确定输入输出语义。只同步其中一项仍可能让注册方与调用方在运行时分叉，因此参数重命名、模型字段变化和 route 重命名都属于契约变更。

开发线上的 Patchouli 只装配话题系统与 Agent Profile 存储。下列 Patchouli 路由全部注册，哪些依赖没有装配的内部能力、调用时报错，见[子系统公共契约](./subsystem-contracts.md#34-其他公开能力)。

### 2.1 Gateway

| Route | Handler | 输入摘要 | 输出 |
|:---|:---|:---|:---|
| `gateway.public.process` | `GatewayService.process` | message、`IdentityScope`、ingress mode、`session_turns: tuple[GatewaySessionTurn, ...] = ()`、可选 `request_timeout_ms`、可选 `designated_topic_id`（用户指定的话题；不在候选中时抛 `DesignatedTopicUnavailableError`） | `GatewayProcessResult`（命令结果只携带解析结果） |

### 2.2 Patchouli Chat / Retrieval

| Route | Handler | 输入摘要 | 输出 |
|:---|:---|:---|:---|
| `patchouli.public.memory.retrieve` | `MemoryManagementService.retrieve` | `RetrievalRequest`（含 `identity_scope`） | `list[MemoryAtom]`（按领域排序） |
| `patchouli.public.memory.retrieve_by_aliases` | `retrieve_by_aliases` | aliases、`IdentityScope` | `list[MemoryAtom]`（只含实际可读的原子） |
| `patchouli.public.memory.read` | `read_memory` | memory id、`identity_scope`、refresh | `MemoryAtom \| None`（未知或不可见均为 `None`） |
| `patchouli.public.record_memory_citation` | `PatchouliService.record_memory_citation` | memory id、`IdentityScope`、source | 记录结果 |
| `patchouli.public.memory.record_retrieval_hits` | `PatchouliService.record_retrieval_hits` | memory ids、`IdentityScope`、source | `None`；逐条记录 HIT，同一批去重，单条失败只记日志 |
| `patchouli.public.storage.available` | `PatchouliService.storage_available` | 无 | `bool`：记忆存储是否可用，供提示词的离线提示；开发线上的版本不装配中期记忆，固定为 `false` |

交互与主动意图提交：

| Route | Handler | 输入摘要 | 输出 |
|:---|:---|:---|:---|
| `patchouli.public.interaction.submit` | `InteractionSubmissionService.submit_interaction` | `identity_scope`（归属）、一份不可变的 `Interaction`（交互标识、来源会话、参与者与封口内容）、`target_topic_id`（这一轮还没有归属时的首次确认目标：已有话题或 `NEW_TOPIC`）、`origin`（观测标签）、可选 `timeout_seconds`（从交给话题线程时起算，为空时等到结束） | 写成时返回 `InteractionSubmitResult`（`interaction_id`、实际所在的话题、这次是否新增 `appended`、这次是否实际建立了话题 `new_topic`）；没有交给话题线程抛 `InteractionAdmissionUnavailableError`，交出后等待到期或存储没能确认写成抛 `InteractionApplyUnavailableError`，同一标识内容不同抛 `TopicConflictError`，目标话题不存在抛 `ResourceNotFoundError` |
| `patchouli.public.memory_intent.submit` | `submit_memory_intent` | `identity_scope`、`MemoryIntent` | `MemoryIntentSubmissionResult`（accepted / rejected / unknown；仅 accepted 带任务坐标） |

上表路由只接收调用方授权点组装的 `IdentityScope`，本身不做操作授权。`memory_intent.submit` 的生产调用方是 workspace actor API 的 WRITE/UPDATE：`MemoryIntent.intent_id` 与 `pending_alias` 必填，沿用登记值；话题是 actor API 为这次写入取得的派发话题。Patchouli 在内部构造物化任务，唯一调用 local `GENERATION_SUBMIT_ACTIVE`，每次一个意图，返回接纳、明确拒绝或未知结果。明确拒绝结算 FAILED；未知结果不提前结算，既有任务保留结算权。

交互提交、话题准备与交互归属查询（第 2.4 节）、存储健康的生产调用方都是 root API，由任务进程与 Import Bus 以系统的 root 工作 actor 调用，每个 root 方法在入口 root 授权一次，方法内依次调用的路由沿用同一个 scope：提交交互（`RootInteractionService.submit_interaction`）对外部交互先以 `topic.of_interaction` 查这一轮的归属，未知时才经 Gateway 路由，再以 `interaction.submit` 提交一次并等待写成；为一轮确定话题（`RootTopicService.determine_topic`）以 `topic.prepare` 确认或建立话题，为外部交互确定话题前同样先查归属；`RootMemoryService.storage_available` 调用 `storage.available`。`memory.record_retrieval_hits` 的生产调用方是 actor API 的检索：`memory.search` 授权、交付结果之后，以同一 scope 为这一批记忆记录命中。重发与幂等规则见[子系统公共契约](./subsystem-contracts.md#36-交互提交与重发)第 3.6 节。提交 handler 经 Patchouli 本地路由把这一轮交给话题线程，写进话题时间线（[Patchouli](../patchouli/README.md#34-话题时间线上的交互归属与话题池)）。交互不携带物化任务；归属取自 scope，参与者写在交互本身：交互提交由系统执行，scope 的 actor 是 `system`，交互记录的发起者仍是参与的 Agent；调用方不能从交互或 topic id 反推作用域。`chat.run.completed` 和 SSE `done` 都不携带记忆任务 ID；任务通过 `memory.task.*` 事件及 list/get 查询观察。

Patchouli 公共 handler 验证 scope 后拆分身份，内部服务、引擎与存储只接收 `belong_to` 和需要的 `from_actor`。scope 不跨 root 方法调用保存：任务进程的确定话题、存储健康与交互提交各自在 root API 入口以系统的 root 工作 actor 授权，交互的参与者（本轮的执行 Agent）显式传入。

### 2.3 Patchouli Memory

| Route | Handler | 输入摘要 | 输出 |
|:---|:---|:---|:---|
| `patchouli.public.memory.create` | `create_memory` | `identity_scope`、`MemoryCreation`（创建材料；`access_policy` 为 `None` 时为 PUBLIC） | 持久化后的 `MemoryAtom` |
| `patchouli.public.memory.list` | `list_memories` | `identity_scope`、query、filters、limit、exclude、cursor、refresh | `MemoryListPage`：一页记忆、下一页游标与总数。没有 query 时按存储顺序翻页，排除的类型在存储侧过滤，总数按同一过滤条件计数；有 query 时按相关度返回、不翻页，总数是本次条数 |
| `patchouli.public.memory.get` | `get_memory` | memory id、`identity_scope`、refresh | `MemoryAtom | None` |
| `patchouli.public.memory.update` | `update_memory` | memory id、`identity_scope`、`MemoryEdit`（部分编辑，`None` 表示不修改；修改策略不产生新版本） | `MemoryAtom | None` |
| `patchouli.public.memory.delete` | `delete_memory` | `identity_scope`、memory id | `bool` |
| `patchouli.public.memory.record_feedback` | `record_feedback` | memory id、`identity_scope`、positive、source | 记录结果 |

创建与编辑路由只接收材料（`patchouli.contracts.memory_management`），原子由 Patchouli 构造或修改：记忆 ID、时间戳、来源记录（取发起者）、默认访问策略与生命周期都在提交边界确定，字段非法以 `InvalidMemoryFieldError` 拒绝。

### 2.4 Patchouli Tasks / Profiles / Topics / Readiness

| Route | Handler | 输入摘要 | 输出 |
|:---|:---|:---|:---|
| `patchouli.public.memory_task.list` | `list_memory_tasks` | `identity_scope` | 本 Workspace 的 task 列表 |
| `patchouli.public.memory_task.get` | `get_memory_task` | task id、`identity_scope` | task；越域与不存在统一抛 `ResourceNotFoundError` |
| `patchouli.public.memory_task.cancel` | `cancel_memory_task` | task id、`identity_scope` | `bool`；越域与不存在统一抛 `ResourceNotFoundError` |
| `patchouli.public.agent_profile.create` | `create_agent_profile` | `agent_id`、`fields`（title、summary、persona、model、temperature、top_p、enabled 中给出的部分） | `StoredAgentProfile`（Profile 与文件的修改时间）；同名已存在抛 `AgentProfileExistsError`，标识或字段不合格抛 `InvalidAgentProfileError` |
| `patchouli.public.agent_profile.update` | `update_agent_profile` | `agent_id`、`changes`（同上，只改给出的字段；`agent_id` 不可改） | `StoredAgentProfile`；不存在抛 `ResourceNotFoundError` |
| `patchouli.public.agent_profile.delete` | `delete_agent_profile` | `agent_id` | `bool`（是否确有 Profile 被删除） |
| `patchouli.public.agent_profile.list` | `list_agent_profiles` | 无 | 按 `agent_id` 排序的 `StoredAgentProfile` 列表，含停用的；不合格的文件不在其中 |
| `patchouli.public.agent_profile.seed_presets` | `seed_preset_agent_profiles` | 无 | 写入的 `agent_id` 列表；写入缺少的预设 Profile 文件，已有同名文件的跳过，不经授权；只供初次部署 |
| `patchouli.public.get_agent_profile` | `get_agent_profile` | agent alias | 可以执行的 `AgentProfile`；缺失抛 `ResourceNotFoundError`，文件不合格或已停用抛 `ProfileResolutionError`（[错误模型](./error-model.md#45-memory-输入校验与存储错误)） |
| `patchouli.public.topic.list_active` | `list_active_topics` | `identity_scope`、`include_empty` | `tuple[TopicListItem, ...]`：目标 Workspace 话题池中的话题，最近访问的在前；每项是概况、末轮节选、进展条数与末条正文，每个话题至多读末轮与末条进展；短期记忆停用、短期库没有打开或末条越过概况的末轮时条数与末条为 `None`，还没有进展时条数为 0；调用方是 Gateway 的候选话题与管理页 |
| `patchouli.public.topic.get_detail` | `get_topic_detail` | `identity_scope`、topic id | `TopicDetail`：概况、末轮（用户消息与全部助手正文）与所用模型、短期记忆写成的全部进展、进展还没有覆盖的最近至多 3 轮节选，以及派生的未整理轮数；拿不到进展时进展、节选与未整理轮数为 `None`；越域与不存在的抛 `ResourceNotFoundError`；池外的话题同样可读，纯读，不算访问；调用方是管理页 |
| `patchouli.public.topic.get_data` | `get_topic_data` | `identity_scope`、topic id、`recent_limit` | `TopicRecentInteractions \| None`：话题元信息与按时间线顺序的最近至多 `recent_limit` 轮交互，空话题或上限为零时不读正文；只要话题在目标 Workspace 的时间线中就交出，换出不影响，越域与不存在的为 `None`；纯读，不算访问；调用方是 Gateway 的查询分析 |
| `patchouli.public.topic.read_history` | `read_history` | `identity_scope`、`target: TopicReadTarget`（话题标识、读法 `open`/`browse`/`raw`、可选首末轮与事件序号） | `TopicReading \| None`：取材时的话题概况，加上打开时的最近 3 轮、浏览或原文时指定范围开头至多 32 轮，或单读的事件与同一轮中下一个事件的序号；指定的轮次或事件不在话题中时只交回概况；越域与不存在的为 `None`；池外的话题同样可读；纯读，不算访问、不换入话题、不触发加工；调用方是 Workspace 的读取视图 |
| `patchouli.public.topic.of_interaction` | `topic_of_interaction` | `identity_scope`、interaction id | `str \| None`：这一轮已经确认或已经写成的话题标识，归属未知时为 `None`；已写成的由话题时间线回答，进程重启之后同样查得到，只确认过的只在进程内；不路由、不建题、不算访问；调用方是 root API：提交或确定话题前查外部交互这一轮的归属，以及路由前查上一轮所在的话题 |
| `patchouli.public.topic.prepare` | `TopicManagementService.prepare_topic` | `identity_scope`、interaction id、`target_topic_id`、这一轮的 `user_message` | 真实话题标识：这一轮已有归属时沿用；否则已有话题须存在（不存在抛 `ResourceNotFoundError`，换出不影响），`NEW_TOPIC` 取由交互标识推出的话题，还不存在时以标题“新建话题”、摘要为 `user_message`（合并空白、截到 200 字）建立；只有首次确认刷新话题池，池满时换出最久没有访问的话题；不检索 |
| `patchouli.public.topic.settle_and_retire` | `settle_and_retire_topic` | `identity_scope`、`topic_id` | `TopicSettleResult` |
| `patchouli.public.topic.delete` | `delete_topic` | `identity_scope`、topic id | `TopicDeleteResult` |
| `patchouli.public.models.warmup` | `warmup_models` | 无 | `None`；依次加载启用的推理模型，失败只记录日志 |
| `patchouli.public.models.prefetch` | `prefetch_models` | 无 | `None`；在后台开始加载尚未加载的推理模型并立即返回，只保证加载已经开始；已加载或正在加载的模型不受影响 |
| `patchouli.public.models.ready` | `is_models_ready` | 无 | `bool`：每个启用的推理模型至少成功加载过一次，且当前不处于加载失败状态；空闲卸载不改变结果 |
| `patchouli.public.models.failed` | `failed_models` | 无 | `list[str]`：最近一次加载失败的推理模型名；重新开始加载后不再列出 |

### 2.5 CPU 端口与交互输出

Alice 经 [CPU 端口](./subsystem-contracts.md#4-cpu-端口与-alice-实现)交接，不注册全局执行路由。执行过程中，Alice 经进程给出的事件 sink 推送 `token`、`mtp_start`、`mtp_result`、`sub_agent_start`、`sub_agent_end`、`context_compaction` 交互事件，结束时以返回值交回 `CPUExecutionResult`。每个交互事件带 run-local `stream_sequence`；frame/CALL 事件还带 `agent_run_id/frame_id/action_id` 等关联字段，类型化结果不附加交互元数据。

交互流的 Agent 展示优先使用当前 Profile 的来源 alias，空值才回退注册标签；`agent.run.*` 与 `chat.run.*` 观测中的 Agent/Workspace 则使用同一次注册的 `ExecutionLabels`。Profile 展示名不会改变授权身份或事件标签。

Alice 不缓存交互事件，背压由进程的输出通道施加：通道写满时 sink 等待，Alice 随之暂停。停止以原生取消到达 Alice，Alice 收尾后返回带部分输出与已完成检查点的 cancelled 结果。客户端的 `done` 由任务进程从结果投影（第 6 节），不属于 Alice 的内部事件。Alice 的资源操作经 workspace 的公共 `OperationEntry` 与请求契约，操作入口本身不注册全局路由。

## 3. 全局业务事件

当前 `GlobalEvents` 包含 canonical 失效、PendingAtom 结算通知与结算后的改指：

| Event | Publisher | Subscriber | Payload |
|:---|:---|:---|:---|
| `patchouli.events.memory.changed` | PatchouliBridge | workspace CacheInvalidator | `payload: MemoryChangeEvent`（`belong_to`、`memory_id`、`operation: upsert/patch/delete`） |
| `patchouli.events.pending_atom.settled` | PatchouliBridge | workspace WriteIntentRegistry | `settlement`（含 `pending_alias`、`intent_id`） |
| `patchouli.events.pending_atom.failed` | PatchouliBridge | workspace WriteIntentRegistry | `pending_alias`、`intent_id`、`reason`（生成任务失败的原因码，接纳前的拒绝为空） |
| `patchouli.events.pending_atom.cancelled` | PatchouliBridge | workspace WriteIntentRegistry | `pending_alias`、`intent_id` |
| `patchouli.events.pending_atom.merged` | PatchouliBridge | workspace WriteIntentRegistry | `settlement`（`MERGED`，指向保留的记忆，含 `pending_alias`、`intent_id`）、`absorbed_memory_uuid` |

中期库的 upsert、patch_payload、delete、archive、revive 与 commit_merge 在提交调用的 finally 中各内联发布变更通知（commit_merge 为保留与被吸收的两条各发一次），包括提交失败与删除未命中；只改 `meta.lifecycle` 动态状态的 patch_payload 不发布；通知不证明提交成功。store 只依赖注入发布端口，本地发布器与 bridge 顺序 await 转发，写入返回前失效订阅者已执行。订阅者先清原子及 alias、清源 Profile，再推进 Workspace 代次，之后不回填值；普通订阅异常由总线记录，不反向改变存储结果。首版不补齐未送达或重试。

结算的权威发布方是 Patchouli，事件名使用发布方的命名空间，由 bridge 从 Patchouli 本地总线以同名转发到全局总线、交给 workspace 登记。四个事件都携带 `pending_alias` 与 `intent_id`：alias 永不复用，intent_id 再区分过时事件，登记只在两者都匹配时迁移状态。settled、failed、cancelled 是终态通知，每个 alias 至多发布一次；merged 是合并任务成功后的改指，发生在句柄已以 `CREATED` 结算之后，不占用这一次终态，登记只对仍以 `CREATED` 指向 `absorbed_memory_uuid` 的句柄替换结算，不迁移状态（[读取视图与写入意图](../workspace/read-view-and-write-intents.md)）。主动生成任务规范中的两者总是同时出现，缺一即构造失败。登记不回填 canonical 缓存，正式物化写入触发上述失效。

## 4. RuntimeEvent 观测契约

RuntimeEvent 不通过 `GlobalSystemBus` 发布，而通过独立 `RuntimeEventSink`。信封字段分为：

独立旁路的原因是观测不能参与业务控制。RuntimeEvent 需要支持缓冲、回放、慢订阅者隔离和 best-effort 投递，这些语义与业务 RPC 和所有权通知不同；如果把它们混在同一事件流中，UI 断连或观测 sink 失败就可能反向阻塞一次正常 chat，业务消费者也可能误把丢失的观测事件当成未发生的业务事实。

- 标识与排序：`event_id`、进程内 `sequence`、UTC `timestamp`；
- 追踪：`trace_id`、`span_name`、`task_type`；
- 来源：`source`、`subsystem`、`component`、`severity`；
- 关联 id：process（`process_id`，任务进程唯一标识）、agent run、task、agent、frame、topic、atom；
- 可选观测标签：`workspace_id`；
- 描述：`status`、`reason`、`message`、`data`。

`RuntimeEvent.workspace_id` 只帮助日志、UI 和运维按资源归属筛选观测，不参与 route、订阅、sequence、授权、幂等或缓存分区。Workspace 的完整身份与资源所有权仍由[身份与授权](../workspace/identity-and-authorization.md)和领域所有者解释。

事件目录。分组键说明一条事件归入哪一次运行，规则见[运行时事件与可观测性](../components/observability.md#11-一次运行)第 1.1 节：

| 事件族 | 类型 | 生产方 | 分组键 | 终态 |
|:---|:---|:---|:---|:---|
| Chat | `chat.run.created`、`status`、`cancel_requested`、`cancelled`、`completed`、`failed`（信封 `topic_id` 在本轮话题确定之后才带上：已有话题在 PREPARE 确认，新话题在第一次写入时建立或在交互写成之后） | 任务进程 | 进程的 `trace_id`；另带 `process_id` | `completed`、`cancelled`、`failed` |
| Agent | `agent.run.started`、`completed`、`cancelled`、`failed`（信封 `topic_id` 取输入清单的话题，Gateway 指向新话题时为空），`agent.context.compaction`、`agent.context.budget_exceeded` | Alice | 所在进程的 `trace_id`；另带 `process_id`、`agent_run_id` | `completed`、`cancelled`、`failed` |
| Gateway | `gateway.workflow.started`、`completed`、`failed`（逐步结果汇总在终态事件中，不逐步发事件），`gateway.analysis.capability.completed` | Gateway workflow 与查询分析 | 所在运行的 `trace_id` | `completed`、`failed`；取消直接离开 Gateway，不发终态 |
| Import Bus | `import.turn.accepted`、`duplicate`、`skipped`、`deferred` | Import Bus | 这一轮导入的 `trace_id` | 每轮一个结局 |
| Actor 操作 | `actor.operation` | 操作入口 | 所在运行的 `trace_id`；线程提交另带 `process_id` | 一次操作一个事件，`status` 为 `completed`、`rejected` 或 `failed` |
| 话题 | `topic.created`、`topic.named`；`topic.settled`、`topic.deleted`、`topic.folded`、`topic.progress_recorded` | 话题系统发布前两种；其余由 Patchouli 感知层发布，开发线上的版本不装配感知，不发布 | `topic_id`；在运行内发生时带所在运行的 `trace_id` | `settled`、`deleted`；写进展记录与命名开始时一个 `started`，写下或失败时一个结局；一次性沉淀写回折叠时只有结局；结局的 `status` 为 `completed` 或 `failed` |
| Memory Task | `memory.task.*` | 生成任务 controller | `task_id` | `completed`、`cancelled`、`failed` |
| Work Queue | `work.*` | Work Queue Runtime | `task_id`（work id） | `succeeded`、`cancelled`、`dead_lettered`；`rejected` 单独出现 |
| Maintenance | `maintenance.task.completed`、`failed` | 维护调度器 | 单条 | — |
| System lifecycle | `system.starting`、`ready`、`start_failed`、`shutting_down`、`stopped`、`stop_failed` | System | 单条 | `ready`、`start_failed`、`stopped`、`stop_failed` |
| Subsystem operation | `subsystem.operation.started`、`completed`、`failed` | 操作观测（Patchouli 关闭时的 drain） | 单条 | `completed`、`failed` |
| Stream continuity | `event.stream.gap` | 事件总线，只发给请求回放的订阅者 | — | — |

`system.stopped` 与 `system.stop_failed` 的 `data` 包含 `steps`、`completed_steps`、`scheduler_stopped` 与 `import_bus_shutdown`；后者是 Import Bus 关闭时等待的结果（`{"waited_requests": 关闭开始时的在途导入数}`），停止在它之前失败时为 None。

`gateway.workflow.completed` 与 `failed` 的 `data` 带各步耗时 `step_durations_ms` 与降级 `fallbacks`（第 4.4 节）。话题路由由模型选出话题时另带 `topic_routing_usage`：`prompt_tokens`（输入 token 数）、`cached_prompt_tokens`（其中命中提供商上下文缓存、按缓存价计费的部分，提供商没有报告时为 0）与 `total_tokens`；没有调用模型（规则续接、指定话题、路由禁用、命令）或路由降级（包括模型的回复没有通过校验）时没有这一项。事件不带提示词与模型输出。

`import.turn.*` 由 Import Bus 在一次导入的结局处发布，`task_type` 为 `background`（导入没有用户在 HiveMemory 一侧等待），`agent_id` 与 `workspace_id` 取交互的参与者与目标 Workspace，只作观测标签。`data` 只携带 `source`、`external_conversation_id`、`external_turn_id`、`interaction_id` 与事件数量 `event_count`，不携带用户消息、回复、思考、工具参数或工具结果的正文：`accepted` 在这一轮新增进话题时间线之后发布，信封 `topic_id` 是实际所在的话题，`data` 另带 `outcome` 与 `is_new_topic`（这次接收是否实际建立了话题；话题已在经 MCP 写入时为这一轮建立的，为 false）；`duplicate` 是核实过的原样重交；`deferred` 是可重试失败或与环境无关的写入失败，`severity=warning`。编排器关闭中在串行门处的拒绝（`shutting_down`）、认证与授权失败、已经证实的内容冲突（`interaction_differs`），以及原样传播的契约错误与程序错误不发布 `import.turn.*`。

`actor.operation` 由操作入口在一次 actor 操作结束时发布，`subsystem=workspace`、`component=operation_entry`；`agent_id` 与 `workspace_id` 是工作 actor 的 Agent 与驻留 Workspace，只作标签，执行线程的提交另带 `process_id`，MCP 的请求级提交没有。`data` 带 `operation`（`WorkspaceOperation` 的值）、`entry`（`thread` 或 `request`）、`duration_ms` 与按操作的摘要：检索为 `result_count`；读取为 `requested_count` 与 `delivered_count`（解析为正式记忆、重定向或读到话题的数量）；RUN 为 `resolution`（解析结果的 kind）；写入与更新为 `pending_alias`；CALL 为 `callee_agent_id`。`rejected` 的领域错误带受约束的 `details.reason` 时另带 `error_reason`（如同为 `workspace.operation_denied` 的 `operation_not_allowed` 与 `root_required`），`details` 的其余字段不进入事件；`failed` 另带 `error_class`。事件不带检索文本、记忆正文或请求参数。

`topic.created` 与 `topic.named` 由话题系统发布，`subsystem=patchouli`，`component` 分别为 `topics` 与 `topic_naming`，信封带 `topic_id` 与 `workspace_id`。`topic.created` 只在一次确认或接收实际建立话题时发布一次，`data.created_by` 为 `interaction`（接收交互时建立）或 `prepare`（为一轮确认话题时建立）；沿用已有归属、确认已有话题与原样重交都不发布。接收与确认在调用方离开之后照常完成，事件随之发出。`topic.named` 在话题第一轮交互写成后异步命名开始时先发布一次，`status` 为 `started`，`data` 为空，它在这一轮写成之后发出，与提交结果没有先后保证；写下或失败时再发布一次，结局在信封的 `status`：`completed`，或 `failed`（`severity=warning`，`reason` 为 `topic_naming_failed`，`data.error_class` 为异常类名）；`data.duration_ms` 为耗时。没有写下东西的命名只有开始事件、不发结局：命名期间元信息已被改动、模型给出的与原值相同，以及关闭时被取消。外面据开始事件与结局知道一件维护是否还在做（历史导入据此等维护做完），事件不决定任何业务结果。`topic.named` 的 `data` 不带标题与摘要。

`topic.settled`、`topic.deleted`、`topic.folded` 与 `topic.progress_recorded` 由 Patchouli 感知层发布，`component=perception`，开发线上的版本不装配感知、不发布它们。`topic.settled` 在沉淀被生成队列接纳或话题退役时发布（不是生成完成时），`data` 带 `reason`（结算原因：`idle_timeout` 停下、`volume_threshold` 按量、`manual_settle`、`lru_eviction`）、`generation_submitted`（已完成与在途的沉淀之后没有新交互、不提交生成时为 false）与 `retired`（这次是否随之退役、离开话题池；停下或按量的沉淀为 false，LRU、手动结算，以及空话题在空闲时的退役为 true）；`topic.deleted` 是不经结算的删除，`data` 为空。`topic.progress_recorded` 与命名一样先有开始事件、再有结局（失败的 `reason` 为 `progress_record_failed`）。`topic.folded` 只在一次性生成沉淀、生成任务请感知折叠并把这一次的折叠写回话题时发布，它不是话题的维护，没有开始事件：写下为 `completed`，磁盘写不下、写回失败为 `failed`（`severity=warning`，`reason` 为 `topic_fold_failed`，`data.error_class` 为异常类名）；`data.duration_ms` 是写这一次摘要的耗时；话题已经删除、不写回时不发布，退役话题在日志删除之前照常写回。

生成任务与话题维护的终态事件带上这项工作调用模型的用量 `model_usage`：`memory.task.completed`、`cancelled` 与 `failed`，以及 `topic.progress_recorded`、`topic.named` 的 `completed` 与 `failed`。它按模型标识（请求参数中的模型，如 `deepseek/deepseek-flash`）分开，每个模型一项：`calls`（提供商报告了用量的完整调用次数）、`prompt_tokens`、`cached_prompt_tokens`（其中命中提供商上下文缓存、按缓存价计费的部分，提供商没有报告时为 0）与 `total_tokens`。生成任务的用量包括准备材料时的折叠、提取输出不合格后带着错误的重试，以及提供商失败后重试成功的那次调用；失败、超时与取消时是中断之前已经完成的调用。没有调用模型时没有这一项。提供商失败的调用与流式调用拿不到用量，不计入，所以它是这项工作花费的下界，精确的花费以提供商的账单为准。用量只在事件中，不进入任务快照与任务查询接口；怎样汇总见 [System 装配](../system/composition.md#13-llm-bundle)第 1.3 节。

### 4.1 投递语义

- `RuntimeEventBus.emit()` 尽力而为，内部失败只记录 warning；
- 每次 emit 会覆盖 timestamp 并分配递增 sequence；
- 总线保留有界 ring buffer，支持 replay last 或从 `last_event_id` 后回放；`/runtime-events/stream` 不带回放点的新连接按查询参数 `replay_last`（正整数，缺省 100）回放最近的事件，超过缓冲大小时回放整个缓冲，带回放点的续传回放其后的全部，不受它影响；
- 找不到客户端提供的 `last_event_id` 时，先生成 `event.stream.gap`；
- 订阅没有尽头，`/runtime-events/stream` 只在客户端断开或服务器开始关闭时结束（sse-starlette 的 `EventSourceResponse`，与 chat 的流相同），空闲时每 15 秒发送一行 SSE 注释保活，EventSource 会忽略它。服务器关闭时要先等进行中的请求结束才执行应用的关闭流程，流不随关闭结束会让关闭一直停在等待连接上，还没执行的生成工作也就无法保存；
- 每个订阅者队列有界，满时丢弃最旧事件；
- RuntimeEvent 不承诺跨进程连续、持久化或 exactly-once。

### 4.2 与 Agent 交互输出流的边界

Alice CPU 端口的交互输出与 `/runtime-events/stream` 是两条独立通道：

- 交互输出只属于一次 Agent run，承载 token、MTP、CALL 边界、压缩进度，执行结果以返回值交回；进程的输出通道写满时通过背压等待，交付方离开会以停止请求取消该 run；
- RuntimeEvent 是全局扁平观测流，承载 `agent.run.started/completed/cancelled/failed` 等生命周期摘要，允许缓冲、回放和慢订阅者丢弃旧事件；
- 两条流可以通过 `process_id/agent_run_id` 关联展示，但不得自动互相桥接；
- RuntimeEvent 的缺失或 transport 故障不能改变 Agent 结果，交互输出也不替代结构化 `TurnEvent` 与权威 run 状态。

### 4.3 上下文预算观测

`agent.context.compaction` 在压缩开始/结束记录与交互进度相同的统计（第 6.1 节），外层 `status` 表示阶段；结束可带 `reason`（摘要拒绝、超时或预算失败的稳定标识）。`agent.context.budget_exceeded` 在根或 CALL 子 frame 被轮内守卫拦截时发布：`status=blocked`、`severity=warning`、`reason=turn_context_budget_exceeded`，`data` 仅含 `estimated_tokens` 与 `input_token_limit`，关联字段包含 `frame_id`。两者均关联本次 process/run，不携带摘要、历史或异常正文，不决定检查点接受与业务终态。

### 4.4 失败与降级观测

| 事件/字段 | 公开值与含义 |
|:---|:---|
| `import.turn.deferred.reason` | `gateway_unavailable`（Gateway 整体抛出可恢复异常）、`capacity_rejected`（话题线程上未完成的操作已达上限，这一轮没有交出）、`topic_storage_unavailable`（话题存储读写失败、目录被占用或写入结果不明）、`apply_pending`（交给话题线程后等待到期）、`shutting_down`（提交时 Patchouli 已停止接收）或 `apply_failed`（与环境无关的写入失败，例如目标话题不存在）；`data.error_class` 为引发推迟的异常类型名 |
| `import.turn.duplicate.reason` / `import.turn.skipped.reason` | 分别为 `interaction_already_accepted`（这一轮此前已经写成）与 `no_output` |
| Gateway workflow failed 的 `reason` | `gateway_timeout`、`dependency_unavailable` 或 `workflow_failed`；message 为固定失败说明 |
| Gateway workflow 终态事件的 `data.fallbacks` | 发生过的降级，每项为 `step_id` 与 `reason`，`reason` 为 `request_deadline_exceeded`、`step_timeout` 或 `dependency_unavailable`；没有降级时为空列表。同一 `data` 中的 `step_durations_ms` 是按执行顺序的各步耗时 |
| 查询分析 capability 的 `data.error` | 失败为 `query_understanding_failed`，成功为 None |
| Work Queue 接纳观测的 `reason` | `unknown_lane`、`runtime_stopped`、`unknown_payload_codec`、`capacity_rejected`、`duplicate_work_item`；未确认接纳为 `admission_unknown` |
| 生成 lane 的 `work.failed.reason` 与 `memory.task.failed.reason` | `merge_aborted.<memory_missing、not_mergeable、version_changed 或 model_output_invalid>`、`model_context_window_exceeded`、`model_provider_failed`、`memory_generation_timed_out`、其他领域错误的 `code`，其余为 `memory_generation_failed`（[Patchouli 生成](../patchouli/generation.md#61-失败原因码)第 6.1 节）；`memory.task.failed` 的 `data.error_class` 为异常类名，取消终态的 `reason` 为取消原因 |
| `maintenance.task.failed.reason` | `maintenance_task_failed`；`data.error_class` 为维护回调抛出的异常类名，堆栈由调度器写入日志 |
| `system.start_failed.reason` / `system.stop_failed.reason` | `start_step_failed` / `stop_step_failed`；`data.failed_step` 为第一个未完成的步骤，`data.error_class` 为异常类名 |
| `subsystem.operation.failed.reason` | `operation_failed`；`data.error_class` 为异常类名，异常由操作观测重新抛出 |
| `actor.operation` 的 `reason` | `status=rejected`（`severity=warning`）时为领域错误码，如 `workspace.operation_denied`，错误带原因时 `data.error_reason` 为它；`status=failed`（`severity=error`）时为 `actor_operation_failed`，`data.error_class` 为异常类名，异常原样抛给提交方 |
| `agent.run.failed.reason` | CPU 失败原因码（[错误模型](./error-model.md#22-agent-run)的四类预算原因），没有时为 `agent_run_failed`；帧执行失败或 run 抛出异常时 `data.error_class` 为异常类名 |
| `chat.run.failed.reason` | Actor 上报的 CPU 失败原因码（没有时为 `agent_run_failed`）、Workspace 错误码或 `task_process_failed`；前两种的 `message` 同为该码（Actor 没有上报原因码时为空），Workspace 错误带原因时 `data.error_reason` 为它（如 Profile 解析失败的 `type_mismatch`）；`task_process_failed` 的 `message` 为固定说明、`data.error_class` 为异常类名 |

`data.error_class` 只作 Python 类型诊断，不是稳定机器分类或重试依据；上述事件不包含异常正文。`WORK_REJECTED` 的未知原因只说明 enqueue 没有确认成功，不证明 work 没有入库；调用方仍以返回值、异常和 Store 记录为准。编码失败在接纳前，已接纳 payload 解码失败仍进入 dead letter，执行重试仅由 lane 的 classifier 决定。

API 请求错误共用 `ErrorResponse`，校验 422 的 detail 是字符串、字段说明在 issues；SSE 开始后使用独立的流内 code/message 投影，保持事件名和终态顺序。结构与迁移见[错误模型](./error-model.md#7-http-api-与客户端呈现)。

## 5. `SystemEvent` 的状态

`SystemEvent` / `SystemEventType` 是保留的冻结生命周期模型，当前有契约测试，但实际系统生命周期观测使用 `RuntimeEventType.SYSTEM_*`。在新的生产者出现前，不应把 `SystemEvent` 推断为正在运行的第二套事件流。

## 6. HTTP 入口的身份交接与管理读取边界

本节固化 HTTP 身份选择、会话管理、Chat SSE、导入与 MCP 入口的契约；身份选择转换为进入上述 route 的 `IdentityScope`，因为它是所有总线调用共享的前置契约。完整的认证与授权模型见[身份与授权](../workspace/identity-and-authorization.md#2-访问边界两阶段认证与两阶段授权)第 2 节。

- 用户导向身份选择为 `user_id + workspace_id` 基础选择，Agent action（Chat、导入）由请求体附加具体 `agent_id`；基础选择只经统一请求头 `x-user-id`/`x-workspace-id` 承载，Chat/stop、导入请求体与 Topic、会话等管理路由都不接受 body 或 query 中的 user 与 Workspace 字段。
- `server/deps.py resolve_request_identity_claims` 是唯一解析入口，只产出身份声明（actor 声明与请求进入的 Workspace），不组装 `IdentityScope`；只含空白的身份请求头拒绝（400）；未知 Workspace 拒绝（404）；Agent action 缺失具体 `agent_id` 或显式使用保留的 `system` 返回 400；非 Agent action 使用保留 `SYSTEM_AGENT_ID = "system"`（"没有具体 Agent 作为操作来源主体"，不得成为 `MemoryAccessPolicy` target）。
- 声明交给统一认证网关认证，得到工作 actor：Chat 由任务进程的注册入口认证执行者与系统的 root 工作 actor 并创建进程；管理操作、`/chat/stop` 与导入在入口认证，得到只在本次调用内使用的工作 actor。进入上述 route 的 `IdentityScope` 由授权点以执行者授权后组装。
- Chat 请求体的 `message` 不能为空（空串以 422 拒绝），每轮交互记录因此都以序号 0 的用户消息事件开头；`session_id` 绑定会话资源，缺省自动创建；不进入身份构造，交互提交的标识仍使用进程 ID；可选的 `topic_id` 为这一轮指定话题（空串以 422 拒绝），经任务进程交给 Gateway 的 `designated_topic_id`，同样不进入身份构造，话题已不在候选话题中时这一轮以 `error` 事件（`gateway.topic.designated_unavailable`）结束、不提交（[任务进程](../workspace/task-process.md#51-主动链路)）；`ActorIdentity` 仅包含 `user_id`、`agent_id` 与可选 `team_id`。
- `/chat/stop` 不是 Agent action：注册入口以请求方 (user, `system`) 的工作 actor 对进程的 Workspace 执行 root 授权，授权拒绝与不存在统一按 `not_found` 返回，取消与事件发布使用进程注册时绑定的观测标签，不从当前选择重新构造身份。
- 外部入口（导入与 MCP）不使用 server 的 principal：请求以 `X-Principal-ID` 声明调用来源、以 `Authorization: Bearer` 携带接入凭据，`resolve_principal_claim` 解析声明（缺省返回 400 `request.principal_required`），`bearer_credential` 取出凭据，两者交给统一认证网关核对；server 的 principal 只用于前端的管理、chat 与取消路由（[认证与访问登记](../workspace/authentication.md)）。
- `/api/` 下除导入之外的 HTTP 与 WebSocket 路由，在进入路由之前先核对管理凭据，缺少或不一致时以 401 `request.management_credential_invalid` 拒绝，WebSocket 以 1008 关闭；它不改变上述身份声明与认证（[认证与访问登记](../workspace/authentication.md#1-两阶段认证)第 1 节）。
- 导入以请求声明的 principal、凭据与 (user, 具体 Agent) 声明经 `import` adapter 认证，证明来源与参与的 Agent；Import Bus 服务再以系统自身的 principal 认证系统的 root 工作 actor，交给编排器；编排器经 root API 执行每一步，由 root API 在方法入口组装 `IdentityScope`：不检查参与 Agent 的操作白名单，目标只能是参与者驻留的 Workspace（[身份与授权](../workspace/identity-and-authorization.md#4-操作授权)）。认证前不组装 scope，没有例外入口。
- MCP 入口（`POST /mcp`）以请求头声明的 principal、凭据与 (user, 具体 Agent) 经 `mcp` adapter 认证，每次工具调用认证一次，契约见 [MCP 记忆访问](./mcp.md)。
- 访问登记的管理路由分两组。接入登记属于 System：`GET /api/v1/access/principals` 与 `PUT /api/v1/access/principals/{principal_id}`（启停、adapter 与可声明的 Agent），与提供商、模型接口一样不经认证网关、只由管理凭据保护，不读取身份请求头；外部来源的登记与删除只经下面的插件路由。访问记录经 root API：`GET /api/v1/access/actors`，用户级记录 `PUT/DELETE /api/v1/access/actors/user`，精确记录 `PUT/DELETE /api/v1/access/actors/agents/{agent_id}`，以请求的 (user, `system`) 工作 actor 授权，只作用于它驻留的 Workspace。接入登记的响应只给凭据来源（`env`、`generated` 或 `null`）与打码值，不返回凭据明文，进程内来源标为 `editable: false`。禁用的访问记录不能带操作白名单，请求以 422 拒绝；冲突与不存在的映射见[错误模型](./error-model.md#44-workspace-与访问边界错误)。
- 外部 harness 插件的管理路由（`server/routers/plugins.py`）只由管理凭据保护：`GET /api/v1/plugins` 返回插件目录、版本与四个支持的 harness 的状态；`POST /api/v1/plugins/{harness}/install`（`harness` 为 `claude-code`、`codex`、`pi`、`dsh`，其他值 422）代为运行 harness 的插件命令，成功后登记接入来源、为缺省 Agent 补访问记录（经 root API，以请求的 (user, `system`) 工作 actor 授权）并把凭据写进 Windows 用户环境变量，请求体 `run_plugin_commands: false` 表示用户已手动装好插件、只做后面几步；`POST /api/v1/plugins/{harness}/uninstall` 卸载插件并删除来源、凭据与写入的环境变量，访问记录保留。插件命令失败不是 HTTP 错误：两个动作都以 200 返回状态与 `failure`（`unavailable`、`harness_missing`、`settings_unreadable`、`command_failed`、`command_timeout`、`unexpected_output`，带失败的命令与输出的最后几行；`settings_unreadable` 是 Claude Code 的用户设置文件读不懂、没有改动，输出中是文件位置）；安装失败时什么都不登记，卸载时接入总会删除。
- 管理读取（Memory/Topic 管理）按 owner-management 语义执行：在 Workspace ownership hard boundary 通过后可读取该 Workspace 的 `PUBLIC/PRIVATE/TEAM` 全部 Memory，不执行 Agent 可见性过滤；Agent retrieval 仍按 `MemoryAccessPolicy` 过滤，`system` 不承担权限绕过语义。
- Memory task list 按快照的必需 `belong_to` 过滤；get/cancel 对越域与不存在统一抛 `ResourceNotFoundError`，HTTP 统一映射为 404，任务 ID 不授予观察或取消能力。
- 响应 DTO 中的 `user_id`（如 `MemoryResponse.user_id`）保留为对外 owner 展示兼容字段，来源是 `workspace_identity.owner_user_id`；前端不得把它反推为下一次 actor 选择。

### 6.1 会话管理与 Chat SSE

会话 HTTP 由 `server/routers/sessions.py` 经门面取得 `RootSessionService`，沿用请求认证与 root 授权。POST/GET `/api/v1/sessions` 创建（201）/列出摘要；GET/PATCH/DELETE `/api/v1/sessions/{session_id}` 读取全量历史/以 `{title}` 重命名/删除（204）。创建体同为 `{title}`，允许空标题，首轮写入时自动取用户消息前 80 字。标题最多 200 字。会话不属于 Agent，不增加 actor 操作。响应是 `server/models/session.py` 的投影，不含 Workspace 归属：摘要为 `session_id`、`title`、`created_at`、`updated_at`、`turn_count` 与 `active_process_id`（非空表示正被任务进程占用）；完整读取另含 `turns` 与可空的 `compaction_checkpoint`（结构见[子系统契约](./subsystem-contracts.md#421-会话压缩检查点)）。每轮只返回 `interaction_id`、`agent_id`（仅用于历史展示）、`topic_id`（交互实际所在的话题，没有写成时为 `null`）、`created_at` 与载荷中的 `outcome`、`user_message`、`assistant_final_text`、`turn_events`；用户消息与回复正文从轮次事件读取（`assistant_final_text` 为全部助手正文按序号以空行拼接，没有时为空串）。轮次事件取 `TurnEvent` 的这些字段：`kind`、`sequence`、`content`、`action_id`、`tool_name`、`verb`、`targets`、`tool_args`、`status`、`result`、`produced_aliases`，不含只供记忆生成使用的响应序号 `response_index`；一次工具调用与它的结局在同一个 `tool_call` 事件上，没有结局时三个结局字段缺省（[数据模型](../architecture/data-model.md#49-交互记录turnevent-与-interactionpayload)）。列表摘要不含轮次或检查点。

Chat SSE 订阅任务进程的输出通道：进程在自己的 task 中运行，客户端断连时交付以 `client_disconnected` 退订并请求停止，与用户停止走同一条路径，发布 `chat.run.cancel_requested` 与带生效阶段的 `chat.run.cancelled`，本轮输出被丢弃；进入 FINALIZE 后的断连不影响提交。响应不等待进程关闭，详见[任务进程](../workspace/task-process.md#111-流式交付)。

Chat 首个 `process_id` SSE 事件携带 `{process_id, session_id}`。`memory_refs` 保留；不再发布 `topic_info`。有输出的 completed/cancelled/failed 的 done 包含 `topic_id`：交互写成后实际所在的话题，与会话本轮标注相同；没有 `pool_topics`。无输出的 done 不含 `final_text` 与 `topic_id`；交互没有写成时进程按失败收口，交付 `error` 事件而不是 done。前端通过独立 Topic 列表接口管理短期话题。取消、失败有输出时先提交交互、等待写成再交付终态，详见[任务进程](../workspace/task-process.md#8-封口部分输出与结算)。

failed done 保留 `reason=agent_run_failed`，CPU 有稳定原因时另带 `failure_reason`；`chat.run.failed` 的 `reason` 与 `message` 使用该码（第 4.4 节），不下发异常正文。四类预算原因见[错误模型](./error-model.md#22-agent-run)。done 不包含 `turn_events` 或 `compaction_checkpoint`；检查点以会话读取结果为准，压缩结束事件不代表会话已接受。

Alice 在创建根 frame 前可推送 `context_compaction`，经 CPU 事件 sink 与任务进程原样交付；它与其他交互事件一样只受通道背压，不等待交付方确认：

| 字段 | 含义 |
|:---|:---|
| `status` | `started`、`completed`、`abandoned`（放弃摘要但视图仍可用）或 `failed` |
| `layer` | `reduction` 或 `summary` |
| `tokens_before` / `tokens_after` | 完整视图的估算 token；开始时相等 |
| `covered_turns` | 当前减重边界累计覆盖轮数 |
| `summarized_turns` | 结束时的累计摘要覆盖轮数 |
| `summary_status` | 结束时为 `not_needed`、`completed` 或 `abandoned` |
| `elapsed_ms` | 结束时的压缩耗时 |

事件沿用 run 的 `stream_sequence`，开始时 `layer=reduction`、覆盖轮数为 0；正常完成压缩产出开始和结束，取消或程序异常可只有开始。它不进入 `turn_events`，不构成本轮输出，也不单独触发封口。

### 6.2 Import Bus 导入

`POST /api/v1/import/turns`（`server/routers/import_bus.py`）接收外部 harness 一轮已经结束的交互的完整记录，交给 System 的 Import Bus；不返回记忆上下文。一次请求只对应一轮，不跨请求累积。请求模型拒绝未知字段：

| 字段 | 说明 |
|:---|:---|
| `source` | 来源标识，1–64 个小写字母、数字或连字符，例如 `claude-code` |
| `external_conversation_id`、`external_turn_id` | harness 的会话标识与该轮标识（各 1–256 字符），同一轮重发时不变 |
| `agent_id` | 连接器代表的具体 Agent，只作为认证声明，不进入导入记录 |
| `outcome` | `completed`、`cancelled` 或 `failed` |
| `user_message` | 该轮的用户消息；服务端写成序号为 0 的 `user_message` 事件 |
| `events` | 用户消息之后的事件，与 `TurnEvent` 同形（[数据模型](../architecture/data-model.md#49-交互记录turnevent-与-interactionpayload)），`sequence` 从 1 起严格递增；`kind` 为 `assistant_message`、`thought`、`subagent_message` 或 `tool_call`，另有 `content`；`subagent_message` 是 harness 中被委托的子 Agent 结束时交回的消息，只带 `content`。助手正文、思考与工具调用可以带 `response_index`（来自这一轮第几次模型响应，从 1 起；一轮之内要么三种事件都带、要么都不带，随 `sequence` 单调不减），harness 没有记下响应边界时不带。工具调用必带轮内唯一的 `action_id`，带 `tool_name`、`tool_args`，有结局时带成对的 `status`（`success`，出错为 `error`）与 `result`。`verb` 只接受 `SEARCH`、`READ`、`WRITE`、`UPDATE`，只为 HiveMemory 自身 MCP 工具的调用设置（[MCP 记忆访问](./mcp.md#6-连接器调用名轮次信息与回声标记)），与 `tool_name` 互斥；`READ` 与 `UPDATE` 必须带非空的 `targets`。不接受 `produced_aliases`：写入与更新返回的 pending alias 只留在工具结果中 |
| `model_used` | 实际使用的模型名，可为空；回复正文不单独上传，由事件中的助手正文得到 |
| `recent_turns` | 该轮之前最近的若干轮（`user_message`、`assistant_text`、可选的 `external_turn_id`；`assistant_text` 是该轮最后一条助手消息），只供 Gateway 路由，不进入交互载荷 |

请求以 `X-Principal-ID` 声明连接器的 principal、以 `Authorization: Bearer` 携带接入凭据；用户与 Workspace 选择仍只来自统一请求头。

请求体上限 `import_bus.max_request_bytes`（默认 8 MiB）在框架读取并解析请求体之前判定：声明的 Content-Length 超出时不读取请求体，没有声明时边读边计数，超出即以 413 拒绝，过大且不是合法 JSON 的请求也是 413 而不是 422。

响应为 200，`status` 为 `accepted`（这一轮这次新增进话题时间线）、`duplicate`（此前已经写成，这次是核实过的原样重交）或 `skipped`（用户消息之外没有输出，不提交），并带推导出的 `interaction_id` 与这一轮所在的话题 `topic_id`（跳过时为空）；话题标识只是句柄，不暴露 Gateway 决定或记忆上下文，读话题仍要经 MCP 授权。确认只在交互写成之后给出（等待时限 `import_bus.apply_wait_seconds`，默认 30 秒，从交给话题线程时起算）。失败经错误信封区分是否可重试：

| 情况 | 状态码 | `error` / `reason` | 可重试 |
|:---|:---:|:---|:---:|
| 缺少 principal 声明、Agent 缺失或为 `system`、身份请求头只含空白 | 400 | `request.principal_required` / `request.agent_required` / `request.agent_reserved` / `request.identity_empty` | 否 |
| 未知 Workspace | 404 | `request.workspace_not_found` | 否 |
| 凭据缺失或不一致 | 403 | `workspace.admission_denied` / `invalid_credential` | 否；修正凭据后补发 |
| 未获准入（其他接入或 Workspace 准入失败） | 403 | `workspace.admission_denied` | 否 |
| 请求体超过上限 | 413 | `request.body_too_large` | 否 |
| 请求校验失败 | 422 | `request.validation_failed` | 否 |
| 认证网关已关闭（服务关闭中） | 503 | `workspace.admission_denied` / `authentication_gateway_closed` | 是 |
| Gateway 暂不可用、话题线程满额、话题存储故障或无法核实写入、交出后等待到期、导入服务关闭中 | 503 | `import_bus.unavailable` / `gateway_unavailable`、`capacity_rejected`、`topic_storage_unavailable`、`apply_pending`、`shutting_down` | 是；重发以同一 `interaction_id` 由时间线核对，此前写成的返回 `duplicate`，不会写成两份 |
| 同一 `interaction_id` 已对应内容不同的交互 | 422 | `workspace.topic.conflict` / `interaction_differs` | 否；首次收下的一轮保留，连接器记下拒绝后继续 |
| 与环境无关的写入失败，例如目标话题不存在 | 500 | `import_bus.apply_failed` | 有限次 |
| 其他未分类错误 | 500 | `server.internal_error` | 有限次 |

分类与原因码的归属见[错误模型](./error-model.md#43-import-bus)，编排见 [Import Bus](../system/import-bus.md)。

## 7. 设计矛盾检查

评审新的 route 或 event 时，应检查：

1. 调用方是否必须获得确定结果？如果是，为什么选择不会传播 subscriber 失败的 Pub/Sub？
2. 这是否只是观测信息？如果是，为什么要进入会影响业务顺序的 GlobalSystemBus，而不是 RuntimeEventSink？
3. route、handler 参数名和公共模型是否作为一个整体更新，还是出现了代码能注册、调用方却按旧语义传参的情况？
4. 新事件的发布者是否真正拥有被声明的事实，订阅者是否只维护投影而没有取得权威所有权？
5. 外部模块是否开始引用 local route，或为了绕过公共模型而直接持有另一个 Runtime？
6. 实现是否依赖未承诺的持久化、自动重试、跨进程连续或 exactly-once？
7. RuntimeEvent 丢失、重复或 sink 失败时，业务结果是否仍然完全由返回值、异常和权威状态决定？

## 7. 变更规则

- 新公开 route 在提供方 `contracts` 中以 `@route(name)` 声明名称与异步签名，输入输出引用公共契约；所有调用方直接导入该声明，绑定表用 `RouteBinding.of` 构造；
- route handler 的参数名也是调用契约的一部分；
- 新跨子系统通知应先判断需要 RPC 返回值还是 Pub/Sub；
- 新观测事件加入 `RuntimeEventType`，不得通过 `data` 中的临时字符串模拟事件类型；
- 删除或重命名 route/event 前必须更新所有注册方、调用方、测试和本文；
- local route 不记录在本规范中，也不得被外部模块直接引用。

主要验证入口：`scripts/typecheck_bus_routes.py`、`tests/unit/system/contracts/test_public_routes.py`、`tests/unit/components/events/test_bus.py`、`tests/unit/components/bus/test_async_bus.py`；导入入口与 `import.turn.*`：`tests/unit/server/routers/test_import_bus.py`、`tests/unit/system/services/import_bus/test_ingestor.py`。
