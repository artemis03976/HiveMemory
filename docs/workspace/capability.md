---
title: 能力层
status: current
owner: workspace
scope: capability-surfaces-actor-operations-root-api-and-operation-entry
code_paths:
  - src/hivememory/workspace/capability/
  - src/hivememory/core/access.py
  - src/hivememory/workspace/contracts/operations.py
related_contracts:
  - docs/contracts/subsystem-contracts.md
  - docs/contracts/mtp.md
  - docs/contracts/mcp.md
  - docs/contracts/routes-and-events.md
related_docs:
  - docs/workspace/identity-and-authorization.md
  - docs/workspace/execution-threads.md
  - docs/workspace/read-view-and-write-intents.md
  - docs/system/attachments.md
last_reviewed: 2026-12-21
---

# 能力层

能力层是 workspace 对外提供资源能力的地方。它对外有两个互不导入的 API 面：只供保留 `system` 的 root API，与只经操作入口供 actor 使用的 actor API；任务进程另有少量不经能力层的阶段调用。三者都是授权点，能力层的 API 代表谁在执行这项操作：每个方法在入口以执行者调用 `WorkspaceOperationAuthorizer` 的两个授权方法之一——actor 执行期间的操作以 `authorize_agent`，系统级操作以 `authorize_root`（[身份与授权](./identity-and-authorization.md#4-操作授权)）。System 的 Import Bus 服务只认证系统自身、不授权：导入，以及写入与读当前话题时确定话题，都经 root API，由 root 方法在入口授权。

## 1. 三个调用面

| 调用面 | 代码 | 执行者与授权 | 检查（共用的准入与目标检查之外） | 调用方 |
|:---|:---|:---|:---|:---|
| actor API | `workspace/capability/actor/` | 执行线程或请求的工作 actor，`authorize_agent`，目标取驻留 Workspace | 访问登记白名单包含该 actor 操作 | 只有操作入口 `WorkspaceOperationEntry`（第 6 节）；执行线程经线程提交（CPU 的请求与任务进程的预检索），MCP 入口经门面取得同一入口的请求级提交 |
| root API | `workspace/capability/root/` | 请求的 `system`，`authorize_root`，目标由请求给出 | actor 是保留的 `system`；不读取白名单 | 门面暴露给 server 的 HTTP 管理入口；任务进程（话题确认与建立、存储健康与交互提交）；Import Bus 编排器（交互提交，与写入和读当前话题时确定话题）；后两者由组合根注入 |
| 阶段调用 | `workspace/process/`（`TaskProcessRunner` 的 Gateway、`CPUAllocator` 的 Profile、可用 agent 列表与附件、注册入口的取消） | `authorize_root` | 不检查 actor 操作 | 任务进程自身的编排（[任务进程](./task-process.md#52-阶段调用)） |

**为什么分成三个调用面**：能力层最初从 System 层的应用服务原样迁入，管理方法与 actor 方法混在同一批服务中，管理能力是可以登记给任何 actor 的普通 operation；actor 一侧的方法也与 actor 能做的事对不齐，任务进程的阶段调用还借用 actor 的 operation，没有检索许可的 Agent 在准备阶段就会失败。现在的划分按“谁在做这件事”区分：

- **actor 操作**是 actor 在 Workspace 中主动执行的事，与 MTP 动词一一对应，白名单只表达这一类；操作授权只在 actor 执行期间生效。任务进程的预检索也是执行者自己的 actor 操作：它以主线程经操作入口提交，与 Alice 的 SEARCH 是同一条路，按执行者的白名单授权、按执行者的可见性过滤，预检索因此不会让其他 Agent 的 PRIVATE 记忆进入输入清单。检索许可不包含读取许可：没有 READ 的 actor 能否进一步读取预检索结果，不由预检索负责；
- **root 能力**是管理员（root）对 Workspace 的管理，类似操作系统中 root 账户与普通账户的关系：它不是 actor 操作，不能登记给任何 actor，root 只有保留的 `system` 一个；交互提交与为一轮确定话题同属 root 能力，Agent 不能拥有，任务进程与 Import Bus 共用同一组 root 方法；
- **阶段调用**是任务进程不经能力层的少数跨边界调用：Gateway 读话题、Profile、可用 agent 列表与附件由系统以 root 工作 actor 执行，不以 Agent 的许可为前提，也不受 Agent 的可见性约束；取消是用户下达的指令，同样以 root 授权。

`system` 还有第二种用法：非主动路径（手动、idle、LRU、shutdown 结算）的发起者（[身份与授权](./identity-and-authorization.md#62-后台任务和重试)）。这种用法只经资源 owner 的普通可见性规则读取，从不经过 root API，两者分属不同入口。

## 2. actor 操作目录

`WorkspaceOperation`（`core.access`）只有六项，每项对应一种请求和一个 actor API 方法；某 actor 实际获准的集合只由访问注册表表达。各项互不隐含，新增操作不自动加入已有白名单：

| operation | MTP 动词 | 请求 | actor API 方法 | 说明 |
|:---|:---|:---|:---|:---|
| `memory.read` | READ（CALL 的 `context_refs` 也以此请求逐项解析） | `ResolveReferencesRequest` | `ActorMemoryService.resolve_references` | 交付正式原子时记录引用；也解析话题读取目标，读话题不记录引用；请求级提交给出确定话题的回调时，`topic:current` 在授权之后为这一轮确定话题再读（[读话题历史](../patchouli/README.md#读者凭话题句柄阅读历史)） |
| `memory.search` | SEARCH | `RetrieveRequest` | `ActorMemoryService.retrieve` | 结果预热原子缓存；为交付的记忆记录检索命中（第 7 节），不记录引用 |
| `memory.run` | RUN 的记忆目标 | `ResolveRunTargetRequest` | `ActorMemoryService.resolve_run_target` | 交付中立解析结果，不记录引用：解析到的记忆一律被 Actor 的工具运行时以不可运行拒绝；话题目标在授权之后识别，不读话题，只交回不带话题的 `topic` 结果；`sys_*` 系统工具在 Alice 本地执行，不经能力层 |
| `memory.write` | WRITE | `SubmitWriteIntentRequest` | `ActorMemoryService.submit_write_intent` | ACK 表示已登记并被生成队列接纳 |
| `memory.update` | UPDATE | `SubmitUpdateIntentRequest` | `ActorMemoryService.submit_update_intent` | 基础原子按正式原子 policy 验证；话题不能作为基础，授权之后识别、按基础不存在拒绝，不读话题、不确定话题；不记录引用 |
| `agent.call` | CALL（只有 Alice 使用） | `DeriveCallThreadRequest` | `ActorAgentService.resolve_call_target` | 授权后解析 CALL 目标 Profile，只交回图纸；子线程由操作入口在同一次提交内交给线程表派生（[执行线程](./execution-threads.md#6-call-派生与子线程)）；内置 Profile 同样授权 |

开发线上的版本不装配中期记忆与记忆生成（[Patchouli](../patchouli/README.md)）：授权照常进行，读取话题照常，检索、读取正式记忆、写入与更新在交给 Patchouli 时报错；存储健康固定回答不可用，提示词的离线提示让 Agent 不发出这些操作，并说明已知的话题仍可以读取。

RUN 不要求 READ，WRITE 不授予 UPDATE；只持有 `agent.call` 的 actor 能创建子帧，但没有 `memory.read` 时 `context_refs` 解析失败并被跳过，共享上下文中不出现这些记忆。子帧的操作按被调用方自己的白名单授权，与调用方是否持有对应操作无关。Alice 把线程描述中的操作快照翻译为 MTP 动词（RUN 始终可用），只用于提示词与 frame 执行策略，见 [MTP 契约](../contracts/mtp.md#4-权限)第 4 节。写入意图的登记、派发与回读见[读取视图与写入意图](./read-view-and-write-intents.md)。

## 3. root API

管理方法与原管理用例一致，另有任务进程与 Import Bus 共用的系统操作：提交交互、为一轮确定话题，以及任务进程的存储健康。每个方法在入口 root 授权一次，方法内部依次调用的公开路由不再各自授权。授权为 root 授权：只接受保留的 `system`，任何具体 Agent 即使持有全部 actor 操作也以 `root_required` 被拒绝，`system` 也不需要（不能配置）白名单。管理读取经 Patchouli 公开路由直接读取，不进入 actor 读取视图的缓存。

| 服务 | 方法 | 行为 |
|:---|:---|:---|
| `RootMemoryService` | `create_memory`、`list_memories`、`get_memory`、`update_memory`、`record_feedback`、`delete_memory`、`storage_available` | 以授权返回的 `IdentityScope` 经 Patchouli public route 执行；创建与编辑只提交 API 字段（含可选的读取策略 `access_policy`，root API 不核对策略指向的 Agent），原子由 Patchouli 构造与校验，root API 不组装 `MemoryAtom`。列表查询显式排除 `AGENT_PROFILE`，避免普通记忆管理与 Profile 资产混为一类；不存在的 get/update 使用共享的 `ResourceNotFoundError`。`storage_available` 读取存储是否可用，只供任务进程使用（存储健康决定提示词的离线提示），没有 HTTP 管理路由 |
| `RootAgentProfileService` | `create_agent_profile`、`update_agent_profile`、`delete_agent_profile`、`list_agent_profiles` | 授权后把字段转交 Patchouli 的 Profile 管理路由，字段校验与文件读写都由 Patchouli 负责；`agent_id` 创建后不可改，Profile 不承载运行时权限 |
| `RootSessionService` | `create_session`、`list_sessions`、`get_session`、`rename_session`、`delete_session` | 委托共享会话服务（[会话资源](./sessions.md)） |
| `RootAccessService` | `list_records`、`put_record`、`delete_record` | 管理目标 Workspace 的访问记录（准入与 actor 操作白名单），不新增可登记给 actor 的管理 operation。列表不含保留的 `system` 记录，它也不能修改或删除：root 授权以它准入 `system`。编辑写回登记文件，授权者在下一次授权时按新内容判定（[认证与访问登记](./authentication.md#2-两类访问登记)第 2 节） |
| `RootTopicService` | `list_active_topics`、`get_topic_detail`、`settle_and_retire_topic`、`delete_topic`、`determine_topic` | 授权后以返回的 scope 经 Patchouli topic route 交给 Topic 所有者，不根据 ID 或缓存自行判断 Workspace 可见性和生命周期。`determine_topic` 为一轮确认或建立话题，只返回真实话题标识，不检索：话题来源是任务进程的 Gateway 决定，或一轮待路由的外部交互（`PassiveTurnRouting`：用户消息、最近几轮，以及续接上一轮所需的话题或交互标识）。后者先按交互标识向 Patchouli 查这一轮的归属（已经确认、尚待写入，或已经写进时间线），已知时直接返回，未知时才以 PASSIVE_MEMORY 模式请求 Gateway 路由；然后带着交互标识经 Patchouli 的话题准备路由确认：这一轮已有归属时沿用，否则确认已有话题并刷新话题池，或以这一轮的用户消息建立新话题（池满时最久没有访问的话题移出话题池）：外部交互取它自己的用户消息，Gateway 的决定不带原始消息，由调用方以 `user_message` 给出，任务进程给出请求的消息。`settle_and_retire_topic` 与 `delete_topic` 依赖记忆加工，开发线上的版本调用时报错（[Patchouli](../patchouli/README.md)）。它供任务进程的线程表与 Import Bus 的编排器使用，没有 HTTP 管理路由 |
| `RootMemoryTaskService` | `list_memory_tasks`、`get_memory_task`、`cancel_memory_task` | Patchouli 将 scope 的目标 Workspace 与任务的 `belong_to` 比对；不存在与越域任务统一隐藏，HTTP 查询和取消都映射为同一 404。不从任务对象推导第二套状态机 |
| `RootWorkspaceAssetService` | `upload_asset` | 编排附件的接收、原子注册和请求内解析，保留首次创建/重放回执语义；在接收与注册副作用之前执行 root 授权，注册与解析交接只使用授权返回的 scope；链路事实见 [Chat 附件链路](../system/attachments.md) |
| `RootInteractionService` | `submit_interaction` | 交互提交的唯一入口，任务进程与 Import Bus 共用：授权后把交互标识、来源会话、参与者与封口载荷组合成一份不可变的交互，交给 Patchouli 并等待它写进话题时间线，成功时返回交互标识、实际所在的话题、这次是否新增（原样重交时为否）与这次是否新建了话题。交互中的 Agent 作为参与者显式传递、写进交互本身，scope 只提供归属。话题来源三选一：已确定的话题、Gateway 的决定（目标为 `NEW_TOPIC` 时话题在写入时以这一轮的用户消息建立）、一轮待路由的外部交互。待路由的交互先按交互标识查这一轮的归属，已知时不再路由，未知时才以 PASSIVE_MEMORY 路由；已知归属也提交完整的交互，由时间线核对是否原样重交，同一标识写成过不同的内容时报告冲突。这一轮已有归属时 Patchouli 沿用它，不按这次提交的目标重新确认。等待时限从交给话题线程时起算，为空时等到结束（任务进程不设时限，导入设时限）；没有交给话题线程、交出后没能确认写成、写入被拒分别以不同的异常传出，调用方据此区分原因（[Import Bus](../system/import-bus.md)、[任务进程](./task-process.md#8-封口部分输出与结算)） |

管理读写按 owner-management 语义执行：在 Workspace 归属硬边界之内访问该 Workspace 的全部 Memory，不执行 Agent 级 `MemoryAccessPolicy` 可见性过滤（[MemoryLibrary](../patchouli/memory-library.md)）。这些服务的“拥有”只指顶层用例入口，不改变后端状态的所有权：例如 `RootMemoryTaskService` 可以取消任务，但任务生命周期仍由 Patchouli 负责。记忆任务是后台系统的任务，不暴露给 Agent：任务的列表、查询与取消只在 root API，没有对应的 actor 操作或 MTP 动词。

附件上传同样遵守这一边界：`upload_asset()` 只是用例入口，文件名规则、受限读取和 SHA-256 计算由附件接收函数实现，解析接纳、来源校验和失败/取消收尾由 `AttachmentParseService` 实现。用例层决定上传串行门覆盖整个请求，并保留 Store 返回的 `created` 标记；它不实现解析算法，也不维护另一份资产状态。

初次部署写入预设 Agent 不经能力层：System 在模型预热之后经 Patchouli 的预设写入路由直接写入，不认证、不授权（[桌面客户端](../frontend/desktop-client.md#7-推理模型与首次部署)）。

**System 层面的 API**：模型、Provider、配置、运行时事件与日志与 Workspace 资源无关，HTTP 路由直接经门面调用 System 的注册表与服务，不经认证网关、root API 或操作授权。workspace 只负责与 Workspace 资源相关的请求。

## 4. 两种读取视角

| | actor 读取（actor API） | 管理读取（root API） |
|:---|:---|:---|
| 方法 | `resolve_references`、`resolve_run_target`、`retrieve`、`resolve_call_target`（解析目标 Profile） | `get_memory`、`list_memories`、`list_agent_profiles`、`list_active_topics` |
| 可见性 | 按原子的 `MemoryAccessPolicy` 对当前 actor 授权，不可见与不存在都按不存在处理 | owner 管理语义：整个 Workspace 可见，只校验 Workspace 归属 |
| 读取路径 | workspace 读取视图（L0 意图登记、L1 原子缓存、L2 冷读回填；Profile 不缓存） | 经 Patchouli 公开路由直接读取，不进入缓存 |

行为许可与资源许可必须同时满足：有 `memory.read` 仍可能被 PRIVATE 记忆拒绝，PUBLIC 记忆也不会使没有读取许可的 actor 获得读取能力。读取视图的结构见[读取视图与写入意图](./read-view-and-write-intents.md#1-读取视图)。

## 5. 授权点的共同约定

root API 与阶段调用只接收工作 actor、目标 Workspace 与业务参数；actor API 方法只接收请求对象与工作 actor（写入与更新另带线程句柄或确定派发话题的回调，请求级的读取可以另带确定话题的回调），目标取工作 actor 的驻留 Workspace（第 3 阶段只接受驻留目标）。各方法都在入口先调用对应授权，再用返回的 `IdentityScope` 构造领域对象并调用资源 owner，不向下传工作 actor；授权失败时不触达资源后端。附件上传只使用授权返回的 scope，检索请求由 actor API 用授权返回的 scope 构造。HTTP 管理路由只调用 root API，把请求的工作 actor 与它驻留的 Workspace（作为目标）交给它。

## 6. 操作入口

操作入口 `WorkspaceOperationEntry` 是 actor API 唯一的调用方，门面不暴露 actor API。它服务两类提交：执行线程的线程提交，与不建进程的外部入口的请求级提交。

执行者通过 `workspace.contracts` 的 `OperationRequest` 与提交函数 `OperationSubmitter` 提交操作，提交函数内部持有不透明的线程句柄；任务进程的预检索也以主线程的句柄经同一个 `execute` 提交。`WorkspaceOperationEntry` 实现公共 `OperationEntry`，线程提交只接收线程句柄：`execute` 在分派前调用线程表的 `resolve`，全部 actor 操作因此共用同一个存活判定（[执行线程](./execution-threads.md#3-生命周期与唯一的存活判定)）；线程已结束或进程已收到停止、已经关闭以 `ThreadEndedError` 拒绝，登记的不是这一个句柄以 `ScopeRequiredError` 拒绝，均没有副作用。解析结果带着线程的工作 actor，`execute` 只按请求类型把五项记忆请求与这个工作 actor 直接交给对应的 actor API 方法，不拆参数；写入与更新另带句柄，供登记前的同步段再解析一次线程。actor API 逐次授权并组装该次调用的 `IdentityScope`，资源 owner 仍执行归属与 actor policy 检查。CPU 一侧只持有句柄，取不到工作 actor，也就无法调用请求级提交。

请求级提交 `execute_request(request, *, actor, dispatch_topic=None)` 只供 MCP 入口调用，门面以 `operation_entry` 交出同一个入口：外部 harness 的任务对 HiveMemory 不可见，没有进程与线程，每次工具调用由入口认证一次，得到的工作 actor 只在本次调用内交给这里（[MCP 记忆访问](../contracts/mcp.md)）。它接受检索、读取、写入与更新四种请求，与 `execute` 共用同一分派表；可提交的请求类型只写在这一处（[子系统公共契约](../contracts/subsystem-contracts.md#46-操作请求与线程句柄)）。写入与更新登记意图后要以一个派发话题派发：线程提交经线程表取得进程这一轮的话题，请求级提交没有线程，由调用方给出 `dispatch_topic`——一个返回派发话题的异步回调。MCP 入口的回调经 Import Bus 为这一轮确定话题（[Import Bus](../system/import-bus.md#47-写入与读当前话题时确定话题)）。读 `topic:current` 也要这一轮的话题，同一个回调因此也交给读取。写入与更新必须给出回调；读取可以给出，actor API 只在引用含 `topic:current` 时调用它；检索不得给出；其余请求类型、或回调与请求类型不符时在分派前以 `TypeError` 拒绝，没有副作用。请求级提交不做存活判定。

actor API 的写入与更新接收线程句柄或派发话题的回调，二者恰有其一，否则是接线缺陷，以 `TypeError` 拒绝。两条路径的顺序相同：授权，UPDATE 解析基础原子，取得派发话题（线程提交向线程表要，请求级提交调用回调），无挂起点的同步段登记，派发（[读取视图与写入意图](./read-view-and-write-intents.md#3-写入意图登记)）。回调在授权之后才被调用，没有对应许可的写入因此不会路由、建立话题或触发 LRU 结算。读取不登记意图：`resolve_references` 在 `memory.read` 授权之后、引用含 `topic:current` 时调用回调一次，换成真实句柄再解析（[短期记忆](../architecture/short-term-memory.md#61-拉取按句柄读话题)第 6.1 节），未获准的读取同样不会确定话题；线程提交的读取不带回调。给出回调时不解析线程，意图登记的进程与线程关联为空；派发、ACK、拒绝与结果未知的语义与线程路径相同。请求级提交到不了 RUN 与 CALL：经 `execute` 提交需要线程句柄，经 `execute_request` 提交时被类型表拒绝，CALL 的派生先判定调用方存活。

请求只携带操作参数，不暴露工作 actor，也不能切换目标 Workspace、指定 process_id 或派发话题；线程提交的意图登记的 `process_id`、`thread_id` 取自线程表的解析结果，派发话题取自线程表为进程这一轮确定的话题。登记线程不授予操作许可：每个 actor 请求仍按线程的工作 actor 在白名单上授权。

入口分派的每一次 actor 操作在结束时发一个 `actor.operation` 运行时事件：线程提交、请求级提交与 CALL 派生都发，`end_thread` 不发。结局在 `status`：返回为 `completed`，领域错误为 `rejected`（`reason` 为错误码），其他异常为 `failed`；取消不发。事件带操作种类、入口、耗时与按操作的摘要，`agent_id` 与 `workspace_id` 只作标签，线程提交另带线程解析得到的 `process_id`；工作 actor 本身与请求内容都不进入事件（[事件契约](../contracts/routes-and-events.md#4-runtimeevent-观测契约)第 4 节）。发事件的 `ActorOperationEventEmitter` 在 `workspace/capability/operation_events.py`，经构造参数注入入口，入口的方法集合不变。

CALL 的派生与子线程的结束是入口的另外两个生命周期方法 `derive_child_thread` 与 `end_thread`，同样接收线程句柄，不经 `execute`：`DeriveCallThreadRequest` 不是 `OperationRequest`。两者见[执行线程](./execution-threads.md#6-call-派生与子线程)。六项 actor 请求的参数与结果契约见[子系统公共契约](../contracts/subsystem-contracts.md#46-操作请求与线程句柄)。

## 7. 引用读取的副作用

引用读取的副作用由 actor API 拥有：READ（`resolve_references`）对实际交付的可读正式 atom 或 redirect 目标记录 `source="workspace.reference_read"` 的 citation，同次请求按正式 UUID 去重，缓存命中仍计数；pending、failed、discarded、expired、not_found、无可读目标的 redirect 与读到的话题不计数：话题不是记忆，读话题不构成对哪条记忆的使用。RUN（`resolve_run_target`）与 READ 共用同一读取视图解析目标，但不记录引用：没有记忆可以运行，解析到的记忆都会被 Actor 的工具运行时拒绝，不构成一次使用；CALL context_refs 经 READ 请求，是一次独立读取。UPDATE 基础校验与 SEARCH 不属于引用交付，不因此记录 citation。引用记录的普通失败只记录日志，不改变读取结果；取消继续传播，已经完成的 citation 不回滚。

检索命中同样由 actor API 记录：SEARCH（`retrieve`）在读取视图交付结果之后，以授权返回的 scope 把这一批记忆整批交给 Patchouli 的检索命中路由（来源 `workspace.search`），没有结果时不记录，同一批的去重由 Patchouli 完成。任务进程的预检索、Alice 的 SEARCH 与 MCP 的 `memory_search` 都经这里，命中与检索同时记录，不等 Actor 有输出，本轮之后失败、停止或没有输出也不撤回（[记忆检索](../patchouli/retrieval.md#7-访问与生命力副作用)）。root API 的管理读取是 owner 的管理，不记录命中。命中记录的普通失败只记录日志，不改变检索结果；取消继续传播。

## 8. 结构守护

架构测试限定：

- `authorize_agent` 只在 actor API 中调用（任务进程的预检索也经操作入口到达这里），`authorize_root` 只在 root API 与 `workspace/process/` 的 runner（Gateway）、CPU 分配与注册入口中调用，System 的服务不授权；操作集合的查询 `allowed_operations` 只在进程线程管理中调用；子工作 actor 的准入只由进程线程管理调用；
- `workspace.process` 在能力层中只导入 root API，预检索经操作入口的公共契约提交；能力层不导入 `workspace.process`，线程解析与取得派发话题经组合根注入的线程端口；
- 工作 actor 只由认证一侧构造，`IdentityScope` 只由授权者构造；
- Alice 除 CPU 驱动与组合入口外不引用线程句柄、执行线程或操作入口；CPU 可见的对象（输入清单、线程描述、提交函数交出的描述）不含工作 actor 与 `IdentityScope`；
- 入口的 `execute` 只把五项记忆请求直接分派到 actor API 方法，没有拆参 handler，请求级提交 `execute_request` 共用同一分派表，CALL 的派生与结束是入口的两个生命周期方法；
- actor API 只被操作入口导入（组合根装配除外）；`execute_request` 只由 MCP 入口调用；MCP 入口不导入 actor API、root API、任务进程与 Import Bus 的服务和编排器，在 Import Bus 中只导入在途轮次的输入模型，确定话题经门面取得的服务调用；
- 两个 API 目录互不导入，capability 父包只导出共享的读取 backing；server 只导入 root API，操作入口只导入 actor API；actor API 的公开方法、操作目录与请求类型保持一一对应。

不要新增可登记给 actor 的管理 operation，也不要让系统级操作借用 actor 操作。

## 9. 已知限制

- `sys_*` 系统工具不设 Agent 权限，所有 Agent 都可使用全部已注册系统工具（含文件写入与 Python 执行），执行安全的缺口见[身份与执行安全治理](../governance/security/identity-and-execution-safety.md)；
- 能否 CALL 某个 Agent 只取决于调用方的 `agent.call` 与被调用方的准入，没有“谁能调用谁”的细粒度策略；

## 10. 代码与测试入口

- [`workspace/capability/root/`](../../src/hivememory/workspace/capability/root/)（root API）、[`workspace/capability/actor/`](../../src/hivememory/workspace/capability/actor/)（actor API）、[`WorkspaceOperationEntry`](../../src/hivememory/workspace/capability/operations.py)、[`backing.py`](../../src/hivememory/workspace/capability/backing.py)；
- 公共契约：[`workspace/contracts/operations.py`](../../src/hivememory/workspace/contracts/operations.py)；操作目录：[`core/access.py`](../../src/hivememory/core/access.py)；
- 测试：`tests/unit/workspace/capability/root/`（含 [`test_interaction.py`](../../tests/unit/workspace/capability/root/test_interaction.py)：系统以参与者与封口载荷组成一份交互提交，已确定的话题与 Gateway 的决定直接作为目标、不经路由，待路由的轮次在 system 的 scope 下以 PASSIVE_MEMORY 路由，已知归属的轮次跳过路由、仍提交整轮，上一轮的话题按交互标识续接，路由失败时不提交；[`test_topic.py`](../../tests/unit/workspace/capability/root/test_topic.py)：Gateway 决定不经路由直接确认或建立话题，归属未知的轮次先路由再确认，已知归属的轮次直接返回、不路由）、`tests/unit/workspace/capability/actor/`（含 [`test_memory.py`](../../tests/unit/workspace/capability/actor/test_memory.py)：检索为交付的记忆整批记录命中、scope 来自操作授权，没有结果时不记录，记录失败不改变检索结果；`topic:current` 一次读取只确定一次话题、引用中没有它时不调用回调、确定话题失败时整次读取失败）、[`test_root_api_authorization.py`](../../tests/integration/workspace/test_root_api_authorization.py)（逐方法的 root 授权，含提交交互与确定话题：非 `system` 拒绝且不触达 owner，`system` 无白名单也能调用，目标不是驻留 Workspace 时先于任何路由拒绝）、[`test_operation_requests.py`](../../tests/integration/workspace/test_operation_requests.py)（含请求级的检索、读取、写入与更新，回调与请求类型不符时的拒绝，更新在基础冷读之后、登记之前确定话题，请求级读取 `topic:current` 在读取之前确定话题，被拒的请求不确定话题）、[`test_reference_citations.py`](../../tests/integration/workspace/test_reference_citations.py)（含话题句柄不记引用）、[`test_chat_mtp_operations.py`](../../tests/e2e/system/test_chat_mtp_operations.py)、[`test_chat_operation_whitelist.py`](../../tests/e2e/system/test_chat_operation_whitelist.py)（只有 SEARCH 的 Agent 完成 chat，预检索按执行者过滤；只授予 READ 与 SEARCH 的 Agent 输出 WRITE 时被拒绝且不登记意图）。
