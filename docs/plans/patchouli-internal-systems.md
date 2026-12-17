---
title: Patchouli 内部系统的组织与话题运行时
status: active
owner: patchouli
scope: patchouli-internal-systems
depends_on: []
code_paths:
  - src/hivememory/patchouli/system.py
  - src/hivememory/patchouli/runtime/core.py
  - src/hivememory/patchouli/runtime/bus.py
  - src/hivememory/patchouli/runtime/route_bindings.py
  - src/hivememory/patchouli/application/interaction_submission_service.py
  - src/hivememory/patchouli/application/topic_management_service.py
  - src/hivememory/patchouli/contracts/local_routes.py
  - src/hivememory/patchouli/contracts/public_routes.py
  - src/hivememory/patchouli/contracts/interaction_submission.py
  - src/hivememory/patchouli/services/topics.py
  - src/hivememory/patchouli/services/topic_runtime.py
  - src/hivememory/patchouli/services/topic_thread.py
  - src/hivememory/patchouli/services/topic_naming.py
  - src/hivememory/engines/perception/topic_writer.py
  - src/hivememory/memory_library/topics/
  - src/hivememory_lab/replay/topics.py
  - src/hivememory/system/services/import_bus/errors.py
related_contracts:
  - docs/architecture/boundaries.md
  - docs/contracts/subsystem-contracts.md
  - docs/contracts/routes-and-events.md
  - docs/contracts/error-model.md
updates:
  - docs/patchouli/README.md
  - docs/patchouli/memory-library.md
  - docs/help/topic-timeline-replay.md
  - docs/architecture/overview.md
  - docs/components/observability.md
  - docs/ROADMAP.md
last_reviewed: 2026-12-16
---

# Patchouli 内部系统的组织与话题运行时

## 1. 一轮交互的调用方离开以后，谁负责收尾

外部会话交回新话题的首轮交互。写入已经交给话题系统，连接器等待超时。原文随后写成，话题仍应有机会获得正式标题。此时停止 Patchouli，顶层只需要等话题系统安全关闭。哪些操作必须等到结束、哪些命名可以取消、何时能关闭话题库，应由话题系统自己决定。

按 2026-12-16 的开发分支提交 `4d018065` 核对，Controller 和 Import Bus 已能经公开提交入口将交互交给话题系统。两者共用话题时间线、局部路由和命名机制。重构所需的前提是目标分支具备这条可运行的链路。开始实施前复核第 6 节的定向测试，尤其是重启重发、调用方离开和关闭时仍有写入的场景。若起始分支缺少这些行为，先核对基线，接入缺口不在本 PR 中补做。

当前 [PatchouliRuntime](../../src/hivememory/patchouli/runtime/core.py) 分别装配话题线程、命名和话题使魔。[TopicFamiliar](../../src/hivememory/patchouli/services/topics.py) 追踪在途的接收与确认，[TopicNaming](../../src/hivememory/patchouli/services/topic_naming.py) 追踪命名任务，[TopicThread](../../src/hivememory/patchouli/services/topic_thread.py) 掌握未完成的存储操作和各 Workspace 的实例。[PatchouliSystem](../../src/hivememory/patchouli/system.py) 必须知道三者的关闭次序。修改一次交接或关闭规则，就要同时核对业务入口、话题内部和顶层容器。

只保证存储写完还不够。若调用方离开时一并取消了接收逻辑，原文仍能写成，后面的建题事件和首次命名却会落空。连接器重发同一轮，时间线会认出它是重交，命名要等下一轮新增才有机会启动。即使只服务一个 Workspace、完全关闭记忆加工，话题系统也有需要跨越单次调用的工作。

**交付目标是让 Patchouli 通过一个入口管理话题系统的启停，让其他 Familiar 通过局部路由使用话题能力。** 同一个 PR 内合并单库的两层对象，集中管理执行与收尾。调用方仍能按原契约确认归属、交回原文和回读，Lab 仍能独立回放。

## 2. 业务能力与运行状态分开组织

Familiar 按「能完成什么业务」划分，内部系统按「哪些状态必须一起维护」划分。一次检索可以使用多层记忆，同一层记忆也可以同时服务于检索、生成和维护。Familiar 与记忆层之间没有一一对应关系。

| 位置 | 职责 |
|---|---|
| `patchouli/system.py` 与 `patchouli/runtime/` | 顶层装配、路由挂载和生命周期。为话题提供配置和依赖，通过单一入口启动、关闭它 |
| `patchouli/application/` | 承接公开用例，处理调用身份、契约与错误转换，经过局部总线组合内部能力 |
| `patchouli/services/` | 各 Familiar 实现业务能力。保留 `services/topics.py` 中的 `TopicFamiliar`，负责话题确认、交互接收、归属查询、近期候选和选中话题的回读 |
| `patchouli/topics/` | 话题系统的内部实现。集中管理跨调用的归属与注意范围、话题库的使用、在途操作、异步命名和关闭次序 |
| `patchouli/control/` | 管理确实需要独立提交、调度和追踪的工作，如记忆生成任务。交回原文不新增业务队列 |
| `engines/` 与 `memory_library/` | 引擎执行算法，如根据材料生成标题与摘要。Store 负责原文、索引、追加查重与恢复。两者都不持有 Patchouli 总线 |

其他记忆层若也出现跨调用共享的状态和必须共同启停的资源，再按实际需要确定归属。本次只整理话题系统，不为三层记忆预建运行时、通用基类、注册机制或额外总线。

### 2.1 一个话题运行时管理全部 Workspace

`PatchouliRuntime` 装配一份 `topic_runtime`，将它交给 `topics`（话题使魔）。局部路由仍绑定到使魔，顶层只对 `topic_runtime` 调用 `start()` 和 `close()`。文件按以下职责组织。

| Patchouli 下的位置 | 负责的工作 |
|---|---|
| `services/topics.py` 中的 `TopicFamiliar` | 接受五项局部请求，选择操作和读取范围，根据真实结果决定建题通知、命名和返回值。使魔不持有各库、线程或任务集合 |
| `topics/runtime.py` 中的 `TopicRuntime` | 直接持有单工作线程执行器，负责交接、在途操作、按分区打开已有库、给出建库入口与关闭库，以及命名的生命周期。合入现有 `TopicThread` 的执行保护，不再保留独立的线程管理类 |
| `topics/state.py` 中的 `TopicState` 和同步操作 | 每个 Workspace 一份状态。确认、接收、查归属和回读在这里完成，包括没有库时的回答与首次建库。复用现有话题标识推导和 `ReceivedInteraction` 结果 |
| `topics/naming.py` 中的 `TopicNaming` | 管理每个话题的在途命名，经运行时提供的存储执行入口取材与写回，调用 [TopicWriter](../../src/hivememory/engines/perception/topic_writer.py) 生成标题和摘要 |

使魔负责解释一次操作的业务结果，运行时负责让这段处理在调用方离开后仍能完成。运行时不导入使魔，不持有总线，也不再复制一组与局部路由一一对应的业务方法。

### 2.2 每个已打开的话题库只保留一份状态

在开发分支上，[WorkspaceTopics](../../src/hivememory/patchouli/services/topic_thread.py) 处理尚未建库的情况，库打开后把确认与接收交给[按 Workspace 创建的 TopicRuntime](../../src/hivememory/patchouli/services/topic_runtime.py)。首次建库已经写下第一个话题，内层再次确认时会把它当作已有话题，外层还得合并两次判断才能正确报告本次建题。

**Workspace 在话题运行时中只提供分区键。** 合并上述两层，复用现有的状态和归属逻辑。运行时用 `dict[WorkspaceIdentity, TopicState]` 管理各 Workspace 的状态，键取完整的 Workspace 身份。每个 Workspace 只有一个私有的 `TopicState`，关闭时随库一起释放。沿用[现有模型的复用约束](../../AGENTS.md#5-python-后端规范)和[可变状态的所有权规则](../architecture/decisions/0001-data-model-mutability-and-boundary-projection.md#decision)，归属与话题池的变更集中在同一组同步操作中，不向总线交出可变状态。

| 状态 | 保存什么 | 何时变化 |
|---|---|---|
| `store: TopicStore \| None` | 该 Workspace 已打开的话题库句柄，还没有库时为空 | 运行时在第一次访问时打开已有库；还没有库时由第一次新开的确认经建库入口建库。原文与已写成的归属留在时间线 |
| `pending: dict[str, str]` | 已确认、尚未写成的交互标识到话题标识的映射 | 首次确认成功时登记，追加或核对重交成功后移除。追加失败或结果不明时保留，进程退出即丢失 |
| `recent: OrderedDict[str, None]` | 按访问先后排列的有限个话题标识 | 只有每轮首次成功确认归属才刷新。换出不影响 `pending` 和时间线。打开库时从近期话题表恢复，读失败从空池开始，写失败保留内存顺序，均告警 |

轮内提前确认和轮末首次交回使用同一套归属判断。

- **还没有打开库。** 运行时在第一次访问一个 Workspace 时建立它的状态。目录存在就先用 [TopicStore.open](../../src/hivememory/memory_library/topics/store.py) 核对完整归属并打开，目录残缺或归属不符时报告错误，下次访问再试。目录不存在时状态中没有库，同时带着运行时给出的建库入口。无库时的回答只在状态中写一次：查询按空回答，指定已有话题则报告找不到，均不建库。
- **确认归属。** 已开库时先查临时登记和时间线，已有归属就沿用。首次确认必须给出目标，指向已有话题时须核实它在本库中存在。选择新开时，由交互标识确定话题标识。无库时由确认操作经建库入口调用 `initialize`，随建库写下首条建题记录，新库直接成为这份状态的库。有库时仅在该话题不存在时建立。是否建题只在实际操作处判断一次：建库和建题在同一个确认操作中完成。首次确认成功后统一登记归属、刷新话题池，此时允许话题仍为空。
- **交回原文。** 在同一次同步操作内沿用或确认归属、追加并清除成功交付的登记。已确认的一轮即使话题换出也交回原处，不因写回重新换入。相同内容重交返回原位置和首次接收时间，不同内容沿用冲突错误。

话题池容量沿用 `perception.max_resident_topics`，每库分别计数。运行时把容量传给同步操作，超限只移出最久未访问的话题。只读查询、重复确认、已确认后的交回和命名均不算访问。

[Lab 回放](../../src/hivememory_lab/replay/topics.py) 用隔离目录中已打开的库构造自己的 `TopicState`，按现有容量参数复用确认、查询和接收逻辑，不经过无库的分支。整个命令在打开库的线程内同步完成，无需装配 Patchouli、另起线程或启动命名。

## 3. 通过局部总线使用别的系统

沿用[历史重构计划中的内部依赖方向](../archive/plans/implementation/patchouli-subsystem-refactor.md#42-分层模型)与现有 [PatchouliBus](../../src/hivememory/patchouli/runtime/bus.py)。[交互提交](../../src/hivememory/patchouli/application/interaction_submission_service.py)和[话题管理](../../src/hivememory/patchouli/application/topic_management_service.py)在公开边界校验调用身份，取出目标 Workspace，经[类型化局部路由](../../src/hivememory/patchouli/contracts/local_routes.py)调用使魔。应用服务不直接持有使魔、运行时或 Store。

| 谁在调用 | 调用路径 |
|---|---|
| Controller 或 Import Bus 交回一轮 | Workspace root API → 全局公开路由 → 交互提交应用服务 → PatchouliBus → TopicFamiliar → 话题运行时 |
| Patchouli 内的其他 Familiar 或控制面取用话题材料 | PatchouliBus → TopicFamiliar → 话题运行时 |

- **系统内部直接调用。** `TopicFamiliar` 可以持有话题运行时，话题系统按职责使用自己的 Engine 和 Store。接收时的归属确认、追加与清除临时登记需要连续完成，不拆成多次 RPC。
- **跨系统请求能力。** Familiar 之间、Familiar 与控制面之间经局部总线调用。其他系统不能取得话题运行时、工作线程或私有 Store。调用方传递目标 Workspace 和操作所需的标识、范围，取得结果或明确错误。局部路由不逐项转发 Store 方法，也不复制整套公开工作流。
- **通知只用于提醒。** 需要数据、失败传播或完成确认时用 RPC。原文新增后可以发布通知，接收方离线或漏收不改变写入结果。需要恢复的工作仍靠可回查的事实和各自的进度接续。RuntimeEvent 只用于观测。

保留以下[公开路由](../../src/hivememory/patchouli/contracts/public_routes.py)与[局部绑定](../../src/hivememory/patchouli/runtime/route_bindings.py)的签名、返回值和可见范围。交给话题工作线程的只有归属坐标与操作所需的业务数据，工作 actor 与 `IdentityScope` 留在调用边界。

| 公开入口 | 局部路由 | 调用方取得的结果 |
|---|---|---|
| `PREPARE_TOPIC` | `TOPIC_PREPARE` | 本轮确认的话题标识，可以早于首轮原文 |
| `INTERACTION_SUBMIT` | `TOPIC_RECEIVE_INTERACTION` | [InteractionSubmitResult](../../src/hivememory/patchouli/contracts/interaction_submission.py) 中的实际归属、是否新增、是否在这次接收时建题 |
| `TOPIC_OF_INTERACTION` | `TOPIC_OF_INTERACTION` | 已确认或已写成的归属，未知时为空 |
| `TOPIC_LIST_ACTIVE` | `TOPIC_LIST_ACTIVE` | 池内话题快照，按参数包含空话题，每个话题至多读取末轮 |
| `TOPIC_GET_DATA` | `TOPIC_GET_RECENT_INTERACTIONS` | 选中话题的元信息和最近至多指定轮数的原文，找不到时为空 |

以[写入链路中的评测 A](../ideas/memory-write-side.md#11-感知的职责)为例。话题能回答原文已有 13 轮，短期记忆掌握进展覆盖到第 8 轮，中期生成掌握沉淀到第 6 轮。感知分别取得这些事实来判断加工时机。短期需要材料时，通过话题能力按范围读第 9～13 轮。中期生成可以分别取得短期进展和话题原文。话题无需反向查询谁已经处理到哪里，也不因后台回读把 A 换回池中。这个场景用于说明边界，本次不实现记忆加工或为它预留路由。

## 4. 专用线程怎样执行一轮交互

### 4.1 为什么共用一条线程

[TopicStore](../../src/hivememory/memory_library/topics/store.py) 追加原文要同步落盘并提交索引事务。即使只查一次归属，首次打开库也可能需要从原文重建索引。在主事件循环上直接执行会拖延无关请求、流式输出和超时处理。每次临时借用共享线程池的线程又无法保证始终在打开连接的线程上使用这个库。

每个话题运行时直接持有一个 `ThreadPoolExecutor(max_workers=1)`。所有 Workspace 共享这个执行器，按交接次序逐项完成同步操作。一次接收只交接一次，归属、话题池和时间线的连续操作之间不让出控制权，无需给它们分别加锁。跨会话仍按实际追加顺序排定位置，提前确认不占位置。

| 执行位置 | 独占的可变状态 | 在这里完成的操作 |
|---|---|---|
| 主事件循环 | 接收开关、未完成的存储操作数、仍要处理结果的任务、在途命名 | 交接、异步等待、取消与超时、处理结果、调度命名和关闭 |
| 专用工作线程 | 各库的状态表、每库的 `pending` 和 `recent`、打开的 Store | 目录检查、开库和恢复、同步确认与接收、查询、取命名材料和写回、关库 |

这项选择的代价是一次慢盘操作也会推迟其他 Workspace 的话题请求。即使当前操作只是内存查询，也在同一线程读取，免得读到一轮确认的中间状态。模型调用、总线请求与等待外部响应都不占用该线程。

### 4.2 交接、写成与等待结束

1. **交接。** 事件循环检查运行状态与容量。沿用默认上限 256，等待执行和正在执行的存储操作合计，查询、确认、接收、命名取材和写回共用名额。未启动或满额时立即拒绝，正在关闭时拒绝外部操作（关闭期间命名的读写见第 4.3 节），不另设等待名单。检查、提交、登记在途工作之间没有 `await`。提交失败不占名额。
2. **执行。** 已交出的同步操作即使还在等候执行，也不随调用方取消。运行时在操作实际结束时归还名额，异常同样归还。原文与索引由 Store 确认后才能返回写成。执行器不产生业务任务标识、持久化收据、轮询接口或自动重试。
3. **处理结果。** 确认和接收由运行时持有独立任务，覆盖等待存储结果和使魔处理结果两步。使魔给出成功时的处理逻辑，运行时在事件循环中执行它。实际建题才发 `topic.created`，沿用 `prepare` 与 `interaction` 两种来源。只有 `appended` 为真才发起命名判断，随后交回结果。纯查询只需等待存储结果。
4. **等待者离开。** 取消向等待者传播，超时仍由提交应用服务转换。运行时保护已交出的操作和确认、接收的完整收尾，取走已无人等待的任务结果或异常。仍在等待的调用方照常收到成功结果或原有错误。容量跟随存储操作释放，正常关闭还要等结果处理完成。

### 4.3 命名与关闭

命名按完整 Workspace 身份与话题标识合并在途请求。没有模型、话题为空或已命名时跳过。工作线程读出当时的标题、摘要与开头至多三轮原文，释放名额后在工作线程外调用模型。模型返回后再交接一次写回，核对取材时的标题与摘要，两者一起更新。期间元信息已变就放弃本次结果。命名失败不影响交互接收，后续实际新增时仍可再试。保留现有 `topic.named` 观测语义，调用方不等待命名完成。

启动时先创建执行器，在工作线程上检查旧日志，再由 Patchouli 挂载路由。根目录留有旧版话题日志时拒绝启动，保留现场并释放执行器。按 Workspace 延迟开库，不在启动时遍历话题历史。

正常关闭沿用系统先收尾任务进程和外部导入、再停止 Patchouli 的顺序。Patchouli 调用一次话题运行时的 `close()`，完成后卸下路由。运行时内部按以下顺序关闭。

1. 拒绝新的外部操作，让已接纳的确认和接收处理完结果，包括调用方已经离开的操作。此时仍能执行建题通知与命名判断。外部操作指经使魔交来的确认、接收与查询。命名的取材与写回是运行时内部的交接，第 1、2 步照常接纳，满额时仍拒绝，因此关闭不会让在途命名因停止接收而记为失败。
2. 停止发起命名，取消并等候在途命名结束。尚在等待模型时可以放弃命名，已经交出的存储写回仍要执行到底。
3. 等剩余存储操作结束，包括纯查询和命名读写。关库不占普通操作名额。在原工作线程上逐库关闭 Store、释放目录锁并清空分区状态，最后退出执行器。慢盘时允许正常关闭等待，不提前销毁资源。

## 5. 契约、兼容与风险

### 5.1 调用方怎样判断是否写成

交互提交仍等待时间线确认。保留 `resource=topic_thread` 及其原因码，[提交服务](../../src/hivememory/patchouli/application/interaction_submission_service.py)与 [Import Bus](../../src/hivememory/system/services/import_bus/errors.py) 都用它区分交接被拒和存储故障。移除同名管理类不改变这项错误契约。

| 发生的情况 | 提交方可以确认的事 | 处理方式 |
|---|---|---|
| 未交接，容量已满或停止接收 | 本次操作没有交出 | 保留 `InteractionAdmissionUnavailableError`，原因分别为 `capacity_rejected`、`shutting_down` |
| 等待到期 | 本次还没有取得写成结果 | 保留 `InteractionApplyUnavailableError(wait_timeout)`，导入侧仍报 `apply_pending`，可按原交互重发 |
| 存储不可用、读写失败或写入结果不明 | 不能据此断定原文未写入 | 保留 `InteractionApplyUnavailableError(storage_unavailable)` 与导入原因 `topic_storage_unavailable`。由 Store 恢复索引后核对重交 |
| 交互已写成 | 按实际归属返回首次写成或原样重交 | 只有首次写成返回 `appended=True`。同标识不同内容仍报冲突，目标不存在仍报找不到，均不改写已有原文 |

首次建库失败时不登记半开的库。若目录已经留下，下次访问先按已有库打开，不能覆盖残缺目录。已有库的追加结果不明时，在本进程内保留已确认归属。重启后只凭时间线确认已写成的交互，未写成的临时登记和命名任务不恢复。原文写成与命名、观测事件之间没有跨重启的交付承诺。

### 5.2 兼容范围

- 保留话题根目录、完整 Workspace 身份的目录名推导、首条归属核对、目录独占、`records.jsonl` 格式、`topics.db` 索引和近期话题表。复用相同的交互标识、建题标识推导、位置与首次接收时间。线上库与 Lab 隔离目录均无须迁移。
- 只迁移内部 Python 入口和调用方。同步迁移回放工具与测试装配，保留 Lab 的 `runtime` 命令、输入、输出及错误定位。旧模块无需转发别名。局部和公开路由、权限、事件、配置与超时边界保持不变。
- 不改变路由算法、话题池容量策略或读取范围。不恢复进展写作、中期记忆、预检索或记忆生成，不调整 Profile，不升级日常实例。开发分支原有的断开项与本次回归分开核对。

主要风险是单线程上的慢操作会拖延后续话题请求，等待超时也无法缩短一次磁盘同步。用有界交接限制积压，在正常关闭时等待执行结束。验证时观察无关请求能否继续推进，不承诺不同库之间并行，也不把某台机器的耗时当作验收阈值。

## 6. 分阶段实施与验收

一个 PR 分两阶段，分别提交并由 owner 验收。开始时核对起始提交、工作树与现有行为。两阶段都保留 Controller 和外部导入的调用路径，不依赖下一阶段的未提交文件。按[测试归属规则](../governance/testing/test-design-standards.md#4-测试归属去重与演进)迁移已有用例，在负责判断的最低层补缺口。

### 6.1 阶段一，统一单库状态与归属判断

把 [WorkspaceTopics](../../src/hivememory/patchouli/services/topic_thread.py) 和[单库 TopicRuntime](../../src/hivememory/patchouli/services/topic_runtime.py) 合并到 `topics/state.py`。现有话题线程直接管理分区状态表。同步调整使魔的只读投影、命名取材和 Lab 回放。`NEW_TOPIC` 等原模块符号随使用方一起迁移，包括直接导入它的系统生命周期和话题访问测试。顶层装配、工作线程的交接与关闭方式暂时不变。

- 在[归属与话题池](../../tests/unit/patchouli/services/test_topic_runtime.py)和[空库与首建](../../tests/unit/patchouli/services/test_topic_thread.py)中核对空查询不建库，提前确认与直接交回均只报告一次建题。已确认的一轮在话题换出后仍回到原处，重交和回读不刷新池。跨 Workspace 不共享登记或历史。
- 用[真实存储](../../tests/integration/memory_library/topics/test_store.py)、[重发与并发交回](../../tests/integration/patchouli/test_workspace_interaction_retry.py)和[隔离回放](../../tests/integration/hivememory_lab/replay/test_topics.py)核对追加结果不明后的恢复、重启后的原位置和首次接收时间、同一轮只新增一次，以及两种确认时机的池顺序。

验收后线上与回放共用同一套同步逻辑。撤销本阶段提交即可恢复原来的单库对象和回放入口，保留期间新增的记录。

### 6.2 阶段二，统一交接、命名与启停

将执行器、分区状态表和使魔中的在途追踪收进 `topics/runtime.py`，将命名移到 `topics/naming.py`。同步调整使魔、顶层装配与启停、[测试装配](../../tests/helpers/topics.py)以及自行装配话题组件的[系统](../../tests/unit/system/test_lifecycle.py)和[访问边界](../../tests/integration/workspace/test_application_access_boundary.py)测试。保持第 3 节的路由边界。

- **阻塞与容量。** 用可控事件占住工作线程，再交出另一轮。主事件循环能处理无关回调。取消等待后名额仍占用，满额时立即拒绝，解除阻塞后已交出的操作执行完且名额可复用。另在命名模型等待期间读写其他话题，验证模型不占工作线程。
- **等待者离开。** 在[使魔用例](../../tests/unit/patchouli/services/test_topics.py)控制首轮写入时机，让调用方先离开再放行。正常运行时能回读一轮，建题事件发出一次，配置可用模型时命名一次。原样重交不重复触发。[命名用例](../../tests/unit/patchouli/services/test_topic_naming.py)覆盖元信息已变、模型失败与关闭取消。
- **启动与关闭。** 在 [Patchouli 启停](../../tests/unit/patchouli/test_patchouli_system.py)和系统生命周期中核对旧日志拒绝启动且原文件不变。关闭期间拒绝新交接，等待已交出的写入，释放目录锁后可重新打开库并核对重交。未完成的模型调用不能拖住关库或在关库后再写回。
- **跨边界核对。** 在[提交服务](../../tests/unit/patchouli/application/test_submission_services.py)守住第 5 节的错误区分。经[局部路由](../../tests/unit/patchouli/runtime/test_route_bindings.py)、[话题访问](../../tests/integration/patchouli/test_topic_access_chain.py)与[外部导入](../../tests/integration/system/test_import_bus_submission.py)核对代表性请求的实际归属、可见范围与重发结果。审查其他业务能力仍经总线访问话题。

撤销本阶段提交即可恢复分别启停的执行与命名组件，保留阶段一的状态合并。两阶段回退均不回滚数据。

### 6.3 验证命令与最终收尾

从仓库根目录运行。阶段一先跑第一组，阶段二和组合验收跑两组。使用临时目录、受控事件和模型替身，无需访问日常数据或启动 Qdrant。测试随被测职责移动时，同步修正入口引用。

```powershell
python -m pytest -q -m "not real_infra and not live_llm and not slow and not e2e" tests/unit/patchouli tests/integration/hivememory_lab/replay/test_topics.py tests/integration/memory_library/topics/test_store.py tests/integration/patchouli/test_workspace_interaction_retry.py tests/unit/system/test_lifecycle.py tests/integration/patchouli/test_topic_access_chain.py
python -m pytest -q -m "not real_infra and not live_llm and not slow and not e2e" tests/unit/system/services/import_bus/test_ingestor.py tests/integration/system/test_import_bus_submission.py tests/integration/workspace/test_application_access_boundary.py tests/unit/architecture/test_package_layers.py
```

组合验收时从公开入口重走首轮交回、等待者取消、原样重发、停止与重新打开的场景。以回执和实际回读为准。对照起始提交运行以下检查，单列已有失败和本次新增失败。

```powershell
python -m pytest -q tests/unit tests/integration -m "not real_infra and not live_llm and not slow and not e2e"
uv run --no-sync mypy --warn-unused-ignores src scripts/typecheck_bus_routes.py
ruff check .
black --check .
python scripts/status_map.py check
git diff --check
```

实现、验收和审查完成后，按[文档晋升门禁](../DOCUMENTATION.md#27-开发分支设计稿晋升门禁)在同一 PR 收尾。

- 在 [Patchouli](../patchouli/README.md) 说明使魔与内部系统的边界、单库状态和统一启停，更新话题机制与代码入口。[记忆库](../patchouli/memory-library.md)只同步谁打开和使用话题库。[回查话题时间线](../help/topic-timeline-replay.md)更新隔离回放与线上共用的同步入口。[系统架构概览](../architecture/overview.md)与[运行时事件与可观测性](../components/observability.md)只更新随模块迁移的代码与测试入口。
- 对照 `related_contracts` 复核归属校验、交互结果、错误原因与事件。保持外部行为不变，内部模块搬迁不修改公共契约或新增 ADR。
- 按[收尾规则](./README.md#离开本目录)清理本计划、索引和入链，登记归档索引，更新[近期工作](../ROADMAP.md#近期工作)。

## 实施与收尾记录

2026-12-16 在分支 `refactor/patchouli-internal-systems` 上开始实施，起点为 `4d018065`。实施前在起点上运行第 6.3 节的两组定向测试，分别 417 项与 62 项全部通过。

各阶段进度：

- 阶段一（统一单库状态与归属判断）：已实现、已验证，owner 已验收（提交 `aec66059`）。第 6.3 节第一组定向测试 420 项通过（话题状态新增没有库时的 3 项），第二组连同整个架构测试目录 108 项通过。后端快速全量 3805 项通过、9 项失败，失败的 9 项与起点相同，都断言开发分支已断开的预检索。ruff、black、`status_map.py check` 与 `git diff --check` 无报错；mypy 只报起点已有的 2 处，在工作区读话题句柄处。
  - 按代码落定：没有库时，状态中没有 Store，带着话题线程给出的建库入口；第一次新开的确认经它建库，新库直接成为这份状态的库，不把新建的状态交回线程登记。分区表因此也记着还没有库的 Workspace，与原来相同。第 2.1、2.2 节已按此改写。
- 阶段二（统一交接、命名与启停）：已实现、已验证，等待 owner 验收。第 6.3 节第一组定向测试 421 项通过（命名新增等模型时不占话题线程与名额的 1 项），第二组连同整个架构测试目录 108 项通过。后端快速全量 3806 项通过、9 项失败，失败的 9 项与起点相同。ruff、black、`status_map.py check` 与 `git diff --check` 无报错；mypy 只报起点已有的 2 处。
  - 按代码落定：使魔经 `TopicRuntime.run_detached(workspace, operation, finish)` 交出确认与接收，`finish` 在事件循环上发布建题事件、经 `start_naming` 请运行时开始命名并交回结果；查询经 `run`。命名持有运行时，取材与写回经 `run_internal` 交接，这是关闭前两步仍接纳的内部交接。话题线程的测试随归属并入 `tests/unit/patchouli/topics/test_runtime.py`，关闭用例扩展为调用方离开后仍处理完结果、关闭后重新打开并核对原样重交。
  - 关闭期间命名的读写照常接纳，这一点没有单独的测试：不接纳的后果只是停机时多一条命名失败的告警，难以稳定观察。
