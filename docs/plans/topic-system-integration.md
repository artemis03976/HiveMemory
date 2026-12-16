---
title: 话题系统的独立接入
status: planned
owner: patchouli
scope: topic-system-integration
code_paths:
  - src/hivememory/core/models/interaction.py
  - src/hivememory/core/models/topic.py
  - src/hivememory/core/protocol/sealing.py
  - src/hivememory/config/patchouli.py
  - src/hivememory/config/import_bus.py
  - src/hivememory/memory_library/library.py
  - src/hivememory/memory_library/topics/
  - src/hivememory/patchouli/system.py
  - src/hivememory/patchouli/runtime/core.py
  - src/hivememory/patchouli/runtime/bridge.py
  - src/hivememory/patchouli/runtime/route_bindings.py
  - src/hivememory/patchouli/services/topic_runtime.py
  - src/hivememory/patchouli/application/topic_management_service.py
  - src/hivememory/patchouli/application/interaction_submission_service.py
  - src/hivememory/patchouli/control/interaction_submission.py
  - src/hivememory/patchouli/contracts/public_routes.py
  - src/hivememory/patchouli/contracts/interaction_submission.py
  - src/hivememory/patchouli/contracts/errors.py
  - src/hivememory/workspace/capability/root/
  - src/hivememory/workspace/capability/actor/memory.py
  - src/hivememory/workspace/read_view.py
  - src/hivememory/system/assembler.py
  - src/hivememory/workspace/process/
  - src/hivememory/system/services/import_bus/ingestor.py
  - src/hivememory/system/services/import_bus/errors.py
  - src/hivememory/server/error_handlers.py
  - src/hivememory/i18n/http_errors.py
  - src/hivememory/gateway/context.py
  - src/hivememory/mcp_server/server.py
  - src/hivememory/agent_runtime/mtp/error_mapping.py
  - src/hivememory/server/routers/topics.py
  - frontend/src/components/memory/TopicPool.tsx
related_contracts:
  - docs/contracts/subsystem-contracts.md
  - docs/contracts/routes-and-events.md
  - docs/contracts/error-model.md
  - docs/contracts/mcp.md
  - docs/contracts/mtp.md
updates:
  - docs/PROJECT.md
  - docs/architecture/decisions/0002-unique-identities-and-minimal-concurrency.md
  - docs/architecture/overview.md
  - docs/architecture/boundaries.md
  - docs/architecture/data-model.md
  - docs/architecture/short-term-memory.md
  - docs/patchouli/README.md
  - docs/patchouli/memory-library.md
  - docs/patchouli/perception.md
  - docs/patchouli/retrieval.md
  - docs/patchouli/generation.md
  - docs/patchouli/memory-compiler.md
  - docs/components/runtime-and-bus.md
  - docs/components/observability.md
  - docs/governance/reliability/idempotency-and-retry.md
  - docs/governance/reliability/durability-and-recovery.md
  - docs/system/application-services.md
  - docs/system/attachments.md
  - docs/system/composition.md
  - docs/system/configuration.md
  - docs/system/import-bus.md
  - docs/workspace/README.md
  - docs/workspace/capability.md
  - docs/workspace/task-process.md
  - docs/workspace/execution-threads.md
  - docs/workspace/read-view-and-write-intents.md
  - docs/gateway/analysis.md
  - docs/contracts/subsystem-contracts.md
  - docs/contracts/routes-and-events.md
  - docs/contracts/error-model.md
  - docs/contracts/mtp.md
  - docs/contracts/mcp.md
  - docs/frontend/management-views.md
  - docs/help/configuration.md
  - docs/help/topic-timeline-replay.md
  - docs/help/history-import.md
  - docs/help/claude-code-plugin.md
last_reviewed: 2026-12-16
---

# 话题系统的独立接入

## 1. 话题已经换出，谁来接收第 13 轮

会话甲正在处理评测 A，已有 12 轮交互。上午十点，Controller 为一次长任务确认接续 A。用户转到会话乙，先后推进 B～F，容量为五的话题池换出了 A。中午，甲交回结果。即使这台实例没有开启任何记忆加工，用户也应该能在 A 的第 13 轮找到这份结果，池中仍是 B～F。

**让 Controller 和外部 harness 的真实交互写入同一套独立的话题时间线。** Patchouli 确认归属，按[首次确认](../ideas/topic-system.md#41-同一轮只确定一次归属)维护注意范围，收下封口原文，能够在进程重启后核对重发并按原范围回读。确认归属时允许话题为空，只有原文成功追加才取得位置。换出只改变候选集合。

**开发实例先只接收交互，暂停新进展、被动沉淀和 Agent 的主动 WRITE / UPDATE。日常实例保持原版本，不升级、不迁移。** 在开发实例中，用户可以继续讨论、查阅已启用的中期库。Agent 请求保存新结论时会得到明确的不可用结果，结束这一轮时仍能交回包括该次请求在内的原始事件。验收还要关闭中期库，验证只靠话题系统也能完成同一轮接收。开发实例从空的话题库开始，旧话题日志的迁入另立计划。

## 2. 现有链路在哪里依赖记忆加工

按 2026-12-16 的 `38046720` 核对。[TopicStore](../patchouli/memory-library.md#16-话题时间线独立保存的交互原文)和 [TopicRuntime](../patchouli/README.md#34-话题时间线上的交互归属与话题池)已能在隔离库中完成追加、归属确认和换入换出。真实入口仍有五处缺口。

1. [Patchouli 启动](../../src/hivememory/patchouli/system.py)先等[中期存储开馆](../../src/hivememory/memory_library/library.py)，再从短期日志恢复话题池。[Gateway 的候选与选中话题](../../src/hivememory/gateway/context.py)都经[检索服务](../../src/hivememory/patchouli/services/retrieval.py)读短期库。关掉短期会影响下一轮路由。
2. [进程线程表](../../src/hivememory/workspace/process/threads.py)缓存派发结果，[Import Bus](../../src/hivememory/system/services/import_bus/ingestor.py)另存 `_placements`。[root API](../../src/hivememory/workspace/capability/root/topic.py)已经知道交互标识，调用 `PREPARE_TOPIC` 时却没有把它交给 Patchouli。
3. [交互提交队列](../../src/hivememory/patchouli/control/interaction_submission.py)把原文交给 [PerceptionFamiliar](../../src/hivememory/patchouli/services/perception.py)。它估算生成材料的 token，构造逻辑块，写入混合了进展和沉淀的短期日志。池满时要先[交接沉淀并退役](../../src/hivememory/patchouli/services/topic_lifecycle.py)，已确认的一轮可能找不到原话题。
4. Controller 和 Import Bus 都要等交互应用完成才能确认成功。[提交入口](../../src/hivememory/workspace/capability/root/interaction.py)却依赖进程内的队列进度判重，可能跳过正文核对，重启后也认不出已经写成的交互。接入独立时间线后，只剩一次存储操作需要等待。[时间线追加](../../src/hivememory/memory_library/topics/store.py)已经按标识核对完整交互，只缺把首次追加和原样重交的区别交给调用方。
5. [WRITE 在登记前派发话题，UPDATE 还会先读取基础记忆](../../src/hivememory/workspace/capability/actor/memory.py)。等到生成队列拒绝时才停用，可能已经新建话题、登记句柄或失效缓存。[意图登记读回](../../src/hivememory/workspace/intents/registry.py)与[生成任务读回](../../src/hivememory/patchouli/control/memory_generation/saved_work.py)还会取走原文件，启动和关闭也必须一起调整。

## 3. 让话题系统先独立运行

### 3.1 运行实例与存储

[PatchouliSystem](../../src/hivememory/patchouli/system.py) 负责装配、公共路由与启停。Gateway 选择目标，Workspace 负责准入、逐次授权、来源身份与封口。话题管理服务和交互提交服务共用同一份话题运行时。确认归属、维护话题池和接收原文都不再经过 `PerceptionFamiliar`。切换后只有时间线写入原文，不双写短期日志，也不在话题库不可用时回落到旧路径。

沿用 `patchouli.perception.topic_dir` 作为话题根目录，用完整 `WorkspaceIdentity` 的摘要定位子目录，打开时核验原始记录中的归属。每个 Workspace 一份只追加的 `records.jsonl`，保存建立、元信息和原始交互。SQLite 索引 `topics.db` 可从原文完整重建。**原始交互的存储契约独立于读取策略，索引损坏不应造成原文丢失。** 原文目录不保存进展、加工位置或每话题附属文件。

- 由 Patchouli 管理一个专用于话题读写的串行工作线程。按 Workspace 打开一个 Store 并绑定一个运行时。打开、读取、确认、追加、恢复和关闭都在同一线程完成。一次确认或接收作为完整操作提交，不把查询、建题和刷新分派到不同线程。不给每个话题创建线程。
- 空 Workspace 查询返回空，首次真实新开时才随首条建立记录建库。建库与运行时共用[按交互标识推导话题标识的规则](../../src/hivememory/patchouli/services/topic_runtime.py)，初始化后执行正常确认，只访问一次。初始化结果不明时先以原身份打开、核对已有记录。目录残缺或归属不符明确失败，不能覆盖原目录或用虚构话题引导启动。
- 事件循环负责调度、授权交接和等待。工作线程只做同步的话题操作，不调用模型，不接收工作 actor 或 scope。存储执行与请求等待的边界见第 4.3 节。日志只记标识、阶段和原因，不记原文或附件令牌。
- 根目录下直接留有旧版本的话题日志（`.jsonl` 文件，含被拒绝后改名的）时，Patchouli 启动失败并报告这个目录，不按空库打开，也不读取、移动或改写这些文件。这样即使把本版本装到保留旧日志的数据根上，旧话题也不会被悄悄当作不存在。旧日志由单独的迁移转换（第 6 节）。

### 3.2 开发实例怎样装配

这个开发版本只有一条话题接收路径。短期写作、记忆生成队列和主动写入统一停用，不新增恢复旧写入路径的开关。新增一个 [Patchouli 配置项](../../src/hivememory/config/patchouli.py) `patchouli.mid_term_enabled`，默认 `true`，只决定是否装配已有中期库。两种配置都走同一套 Controller、Import Bus、Gateway 和话题运行时。

| 运行条件 | 装配与可观察行为 |
|---|---|
| 两种配置共用 | [System](../../src/hivememory/system/assembler.py) 装配认证、Workspace、Gateway、Agent 执行和 Patchouli。Patchouli 提供话题管理、交互接收、Agent Profile 和可选命名。停用感知扫描、进展写作、生成任务调度与恢复，不实例化旧短期库 |
| 中期启用 | 保留中期现有开馆、索引对账、检索、普通记忆读取、命中和引用记录。保留独立的 root 管理能力及其权限。管理页对正式记忆的直接操作仍走原管理路径，不转成 Agent 意图。启用的存储初始化失败按原规则报告 |
| 中期关闭 | 不创建中期记录库、Qdrant 客户端、索引、嵌入与重排模型，不启动相应的预热、对账和维护。Controller 跳过预检索，提示记忆不可用。中期访问经授权后明确拒绝，不返回空库或零命中。Profile、会话、附件、路由与命名仍可用 |

[运行时装配](../../src/hivememory/patchouli/runtime/core.py)把话题库与 Profile 的创建从中期存储初始化中分开。MemoryLibrary 不再强制构造短期库，只有中期启用时才装配其存储、检索与维护。[Profile 管理服务](../../src/hivememory/patchouli/application/agent_profile_management_service.py)直接从同一份 Profile 存储解析，移入[现有检索服务](../../src/hivememory/patchouli/services/retrieval.py)中的内置 Profile、禁用与缺失判断，去掉对检索使魔的依赖。命名复用已有 LLM 和超时配置，不构造折叠写作者。模型未配置时跳过命名。

由组合根把同一个中期启用值传给 Patchouli 和任务进程。单次请求的 `enable_memory_retrieval` 只能进一步关闭预检索。关闭中期时，`storage_available` 对记忆返回不可用，仍能进入执行和封口。开启中期时，健康检查只检查已装配的存储，不调用旧短期健康探针。已有实例若启用了中期，沿用原有的就绪要求，不在本次引入故障时自动切换的机制。

[路由装配](../../src/hivememory/patchouli/runtime/route_bindings.py)按能力绑定实际服务。停用能力的公共调用由原应用边界报告不可用，不把缺少路由当作正常结果。就绪、预热与关闭只遍历已装配的组件。记忆存储可用性只用于记忆操作和提示词，不能用它拒绝交互。话题库在首次访问时核对完整性，故障只影响相应 Workspace。未启用的中期模型不阻塞 `/health/ready`，开启后发生的故障不自动切换配置。

### 3.3 暂停写入时，调用方能看到什么

一轮新对话中，Agent 请求 WRITE，收到不可用提示后继续工作并交回最终结果。这次请求没有取得保存承诺，也没有为新话题提前占位。若本轮已在 PREPARE 确认 A，拒绝写入不撤回 A。两种情况下，实际发生过的交互仍按第 4 节提交。

- [线程提交与请求级提交](../../src/hivememory/workspace/capability/operations.py)共用 [actor API](../../src/hivememory/workspace/capability/actor/memory.py)。保留入口校验、线程存活检查和原有授权次序。WRITE 与 UPDATE 授权通过后立即抛出 `ResourceUnavailableError`，原因 `memory_generation_disabled`。检查早于 UPDATE 解析基础记忆、派发话题、意图登记、缓存失效和任务提交。未经授权仍返回原拒绝。Patchouli 的意图提交入口也不得接纳绕过该检查的请求。停用不设开关，两处都在授权之后直接拒绝。其后的派发话题、意图登记、缓存失效与任务提交代码原样保留、不再可达，留给写入重新接入，在交付说明中列出。
- [MCP](../../src/hivememory/mcp_server/server.py) 保留工具名及参数，返回 `isError` 和 `workspace.resource.unavailable`。[MTP](../../src/hivememory/agent_runtime/mtp/error_mapping.py) 返回 `ERROR / mtp.system.service_unavailable`。两端都说明本实例暂停生成，不返回 ACK、pending alias 或任务标识。工具说明与 Agent 提示同步，不能引导模型立即重试。失败的工具调用不改变 Import Bus 对整轮的确认。
- [进展句柄](../../src/hivememory/workspace/resolution/memory.py)暂不可读。授权后先识别合法的 `topic:<id>`、条目与带轮次的 `topic:current`，不调用确定话题的回调。混读时在[逐项解析结果](../../src/hivememory/core/models/reference.py)中增加 `unavailable`，两个协议端按请求顺序提示相应项停用，普通记忆照常交付和记录引用。没有可交付项且含停用项时整次返回不可用。错误格式与缺少轮次信息沿用原规则。不因停用而披露话题是否存在，也不借此开放原文读取。
- [管理与错误投影](../../src/hivememory/server/error_handlers.py)沿用 `503 / workspace.resource.unavailable`。为暂停生成、进展、关闭中期分别放行安全原因 `memory_generation_disabled`、`topic_progress_disabled`、`mid_term_disabled`，同步中英文说明。任务管理、手动沉淀并退役、丢弃及依赖沉淀的批量收尾明确不可用，不发布成功事件、不改动原文。普通换出照常进行。

### 3.4 已接纳的工作留在原处

停用期不消费、不覆盖、不过期清理既有工作。[System 装配](../../src/hivememory/system/assembler.py)跳过意图登记的 `load`，[读取视图关闭](../../src/hivememory/workspace/read_view.py)跳过 `save`。保留正式记忆读取和失效通知。Patchouli 跳过生成工作、任务历史和退役收尾的读回与保存，也不把停用解释为取消。旧意图文件、`pending_work_file`、`task_history_file` 及有关拒绝文件在重复启停后字节不变。旧 pending 句柄在无法核实时提示暂不可用，不伪造已结算或已过期。正式 alias 的解析优先于按句柄前缀判断。

停用期间新增的原文不产生进展、折叠、沉淀位置或生成 Artifact。没有安排加工的事实不能记为处理完成，也不在这次接入中决定日后是否补做。只保全已有的可核对资料，不承诺找回从未保存的在途工作。

## 4. 把一轮真实交互交给话题系统

### 4.1 首次确认与后续取用

[现有授权顺序](../workspace/capability.md)保持不变。本期被拒绝的记忆操作不再触发轮内确认。`determine_topic` 和 `submit_interaction` 各自在 root 入口授权一次，内部查询归属、路由与提交沿用本次 scope。Patchouli 在每条公开路由上核对目标 Workspace，只访问该 Workspace 的运行时与存储。调用方不接触 Store、工作线程或内部服务。

| 入口 | 如何认出同一轮 | 首次需要话题的时机 |
|---|---|---|
| [Controller](../../src/hivememory/workspace/process/runner.py) | `process_id` 即 `interaction_id`，来源为请求的 `session_id` | Gateway 选择已有话题时在 PREPARE 确认。新开时保留选择，直到有输出并应用整轮才建题 |
| [外部 harness](../system/import-bus.md#43-交互标识与串行) | 沿用已有来源、认证结果和外部轮次推导，来源会话取 `external_conversation_id` | 正常在回流时首次确认。即使之前尝试调用已停用的工具，也按同一条回流路径处理 |

- `TOPIC_OF_INTERACTION` 统一查询本轮待交付登记与已经写成的归属。读失败向上传播。查到话题不代表整轮已经写成，也不代表有权继续对它发起操作。
- `PREPARE_TOPIC` 增加必填交互标识，Patchouli 以它调用 `TopicRuntime.determine`。本轮已有归属时沿用，否则按选择确认。已有目标仅因换出不失效，目标缺失时拒绝，不自动改成新开。确认失败不改变池顺序。访问顺序只在首次确认时改变一次。本期只有 Controller 在 PREPARE 调用它。外部 harness 的轮内入口随第 3.3 节停用。[root 确定话题](../../src/hivememory/workspace/capability/root/topic.py)中保留的外部分支改用 `TOPIC_OF_INTERACTION` 查询归属，去掉按队列进度返回待定的分支。
- 进程的线程表只缓存本轮派发结果，主线程与 CALL 子线程不能各自选题。Import Bus 移除 `_placements`，保留外部会话串行、身份推导和回执。已知归属的后续请求无须再次调用模型。提交结果里的新开标记只在本次接收实际新建话题时为真，不从路由建议推断，也不为观测另存一份归属。话题在前一次尝试中已经建立、那次追加却没有写成时，重试成功的新开标记为假；这个标记只用于观测，不影响回执。
- 上一轮的交互标识只作为[路由材料](../../src/hivememory/workspace/capability/root/passive_routing.py)。有标识时由服务端查询，仍按 Gateway 当前候选规则使用。连接器无需保存或回传上一轮话题。查到池外 A 不自动推荐、续接或换入它。
- 临时登记只在原文写成时移除，不另设解除入口。导入无输出时直接 `skipped`，不触发新确认。进程退出时等本轮已发起的确认结束。Controller 在 PREPARE 确认后没有输出或放弃交付的轮次，登记留到进程重启：它的进程标识不会再被提交或查询，每条登记只是一对标识。外部轮次没有可靠的结束信号，同样保留到进程退出，不按池容量或超时猜测。登记不改变池顺序，也不阻止换出。

### 4.2 封口后直接交给话题运行时

继续共用[封口逻辑](../../src/hivememory/core/protocol/sealing.py)。提交方传入来源会话，root 在授权后将它与稳定的交互标识、参与者及 `InteractionPayload` 组合成一份 [Interaction](../../src/hivememory/core/models/interaction.py)。逐项带上事件与原序号、结局、模型和实际使用的附件引用。来源没有提供的开始、结束时间为未知。会话仍使用自己的封口结果。原文接收不再构造 `LogicalBlock` 或 `TurnRecord`，也不估算生成材料的 token。

**提交前只判断是否需要路由，提交成功只看时间线的追加结果。** 两个入口共用 [root 提交方法](../../src/hivememory/workspace/capability/root/interaction.py)。

1. Controller 带上已确认的话题或本轮已有的新开选择。外部回流先用 `TOPIC_OF_INTERACTION` 查本轮归属，只有未知时才请 Gateway 路由。已知归属也要提交完整交互。
2. root 调用一次 [`INTERACTION_SUBMIT`](../../src/hivememory/patchouli/contracts/public_routes.py)，传入本次授权的 scope、不可变交互、目标、观测来源和等待时限。标识与参与者取自交互。[Patchouli 提交服务](../../src/hivememory/patchouli/application/interaction_submission_service.py)核验目标 Workspace 后，把 [`TopicRuntime.receive`](../../src/hivememory/patchouli/services/topic_runtime.py) 作为一个完整操作交给话题线程，直接等待结果。执行时已有归属就沿用，否则按目标首次确认。两个请求即使选了不同目标，也以先确认的归属为准。
3. [`TopicStore.append`](../../src/hivememory/memory_library/topics/store.py)按 `interaction_id` 比较整份 `Interaction`。原文同步落盘且索引事务提交成功才算首次写成。原样重交返回原有话题、位置和首次接收时间。任一字段不同则保留原文并报告 `TopicConflictError`。路由建议和观测来源不参与比较。

`append` 随原有结果返回本次是否新增交互。`receive` 另外返回本次确认时是否新建了话题，这一点只有运行时知道。两者都不改原文格式。[公共提交结果](../../src/hivememory/patchouli/contracts/interaction_submission.py)只在成功时返回，包含交互标识、实际话题、新开标记和 `appended`。`appended=false` 表示已核实的原样重交。失败按类型传出。调用方无须再次查询原文。

删除 `InteractionSubmissionQueue` 及其专用信封、codec、工作记录、收据、自动重试与启停接线。移除 `INTERACTION_STATUS`、`INTERACTION_WAIT` 及其[绑定](../../src/hivememory/patchouli/runtime/bridge.py)，一并移除进度模型与 `previously_accepted`。不再为交互发布队列的 `WORK_*` 事件。共享工作队列设施与记忆生成队列的实现不变。

### 4.3 存储怎样执行，调用方怎样等待

例如，外部会话交回一轮时，话题线程还在读另一份资料。导入请求等到超时，连接器保留游标。即便这轮还没开始写，只要已经交给话题线程，它就会继续执行。原样重发时，后一次操作在同一线程上排在前一次之后。前一次写成就返回重复，确实没写成才追加。

- **限制未完成的操作数。** 话题线程按交接顺序逐项执行。沿用原提交队列的上限 256，统一计算等待执行和执行中的话题读写。事件循环在交接时检查容量和关闭状态，已满或已关闭立即拒绝，不另设等待名单。交接失败立即归还名额。确认归属不预留位置，跨会话按实际追加顺序排列。
- **等待与执行分开。** Patchouli 持有操作直到结束，完成时收取结果或异常、归还名额。只有实际新增交互才触发第 5.2 节的命名判断。调用方超时或取消只结束自己的等待，取消向上传播。即使请求已经离开，也不能取消已交给线程但尚未执行的操作。关闭按第 5.3 节收尾。
- **结果不明时沿用原标识。** 存储报告 `record_may_be_written=true` 时不能假定写入失败。下次读写前由 Store 按原文恢复索引，重交仍走同一个 `receive`。已确认的归属保留到核实写成。恢复失败明确报错，不当作未收过。不另存提交进度，也不自动重试提交。

### 4.4 调用方能确认什么

[Import Bus](../../src/hivememory/system/services/import_bus/ingestor.py)沿用同一外部会话串行和[连接器的游标规则](../../integrations/hivememory/connector/core/client.py)。`import_bus.apply_wait_seconds` 从把 `receive` 交给话题线程时起算，包含等候执行的时间。Gateway 仍用自己的时限。

| 结果 | 导入响应与重发 |
|---|---|
| 首次写成或原样重交 | 分别返回 `accepted` 或 `duplicate`，都带实际话题。首次响应丢失后重发也能确认，重启不改变这一判断 |
| 尚未交给线程 | 话题线程名额已满用 `503 / import_bus.unavailable`，原因 `capacity_rejected`，与 Controller 交接被拒的原因相同。停机和路由不可用分别沿用 `shutting_down` 与 `gateway_unavailable`。保留游标 |
| 存储故障或无法核实写入 | 存储不可读、写入失败（包括确认没有写成）、目录被占用或写入结果不明，都用 `503 / import_bus.unavailable`，原因 `topic_storage_unavailable`。这些故障与这一轮的内容无关，保留游标等待重发，不进入连接器对 500 的有限重试，避免一次磁盘故障让这一轮被记为拒绝 |
| 交给线程后等待超时 | `503 / import_bus.unavailable`，原因 `apply_pending`。保留游标，以原标识和原交互重发。`apply_pending` 只表示等待到期，没有可供轮询的任务 |
| 已证实同一标识对应不同的交互 | 仅 `interaction_differs` 映射为 `422 / workspace.topic.conflict`。连接器记录拒绝并继续，不能把存储故障当成内容冲突 |
| 与环境无关的应用失败 | 目标话题不存在等契约或程序错误沿用 `500 / import_bus.apply_failed`，由连接器按既有规则有限重试，之后记为拒绝 |

Controller 沿用[任务进程](../workspace/task-process.md)的停止与封口边界。有部分输出的用户停止仍提交，无输出、进入 FINALIZE 前断连或系统丢弃的轮次不提交。进入 FINALIZE 后等提交结束，不设等待时限。成功时会话写入实际话题。失败时会话仍保留本轮原文、话题为空，进程以 `ActiveInteractionFinalizationError` 收尾，区分交接前拒绝与交接后未能确认写成。通知、命名和缓存失败均不改变交互结果。

## 5. 路由、命名与管理

### 5.1 下一轮怎样取得候选

[Gateway 上下文提供方](../../src/hivememory/gateway/context.py)经 Patchouli 公共路由读取。话题管理服务和本地路由从同一运行时取得只读结果，移除到短期库和 `RetrievalFamiliar` 的话题查询依赖。

| 使用方 | 读取契约 |
|---|---|
| `TOPIC_LIST_ACTIVE` | 只枚举 `recent_topic_ids()` 中的标识，按最近访问优先返回。按现有规则为 Gateway 过滤空话题，管理页可以看见空话题。每项从概览和至多最后一轮取得标题、摘要、轮数、模型和末轮节选。没有用户消息时允许空节选 |
| `TOPIC_GET_DATA` | 只给选中话题的查询分析提供背景。调用方带现有最近轮数上限，返回话题元信息和按时间线顺序取得的最近交互，空话题或上限为零时不读取正文。新开选择没有现成资料。已选中后普通换出不影响这次读取 |
| `GET /api/v1/topics` | 沿用 root 授权和默认池内范围。使用实际轮数、末轮与元信息，最近接收时间为空时使用创建时间。进展、未整理轮数、累计 token 和未沉淀标志返回不可用值 `null`，前端不将它们显示为“零条”或“已完成” |

沿用 `TopicSnapshot` 表示列表，去掉必须从短期取得的数据依赖。详情使用话题与有界的 `TopicInteraction` 序列，调整公共契约、Gateway 状态投影与[查询分析](../../src/hivememory/engines/gateway/query_understanding.py)的输入，不把局部原文当作完整的 `TopicData`。Workspace 的话题句柄解析不复用这一内部路由。[Gateway](../../src/hivememory/gateway/workflow/workflow.py) 在 PASSIVE_MEMORY 中只需完成候选选择，跳过无人使用的选中话题详情读取。保留显式指定校验和原有降级边界。路由失败不能覆盖同轮已确认的归属。

[话题池](../../frontend/src/components/memory/TopicPool.tsx)、话题选择器和任务页同步处理不可用状态，关闭沉淀、丢弃及任务控制入口。停用期的 [Claude Code 压缩钩子](../../integrations/hivememory/connector/claude_code/hooks.py)不再注入提示读取进展的指针，仍保留导入游标与正常回流。已经发出的指针按第 3.3 节返回。管理操作的授权和可见范围不扩大。

### 5.2 命名只更新话题元信息

新建时使用“新建话题”和初始请求节选，没有请求时允许空摘要。首轮写成后，Patchouli 复用[命名逻辑](../../src/hivememory/engines/perception/topic_writer.py)，从时间线取最初至多三轮事件异步生成标题和摘要。按 Workspace 和话题合并在途命名，模型调用不占用话题线程。是否已经命名取自已成功写过的元信息更新，不能只按标题字面值判断。

通过 `update_metadata` 成组写入，检查开始命名时读到的元信息仍有效。过期结果不覆盖新值，换出不取消命名。若模型输出与初始值完全一致而未写成更新，仍保留初始状态。首次确认、重交和回查不重复触发。模型未启用或失败时保留初始摘要，后续新增交互可以重试。命名不启动进展写作，也不刷新话题访问时间。

话题运行时实际新建话题时发布 `topic.created`，命名写成或失败时发布 `topic.named`，前端运行页沿用这两个事件显示话题建立与命名。重交、回查和确认已有话题都不发布。事件只供观测，发布失败不影响确认、追加或命名的结果。

### 5.3 换出、重启与关闭

- 沿用 `max_resident_topics`，默认 5，要求正数。满时只换出最久未访问的标识。提前确认后迟交的第 13 轮不重新换入 A。另一个会话第一次确认自己的一轮才改变访问顺序。空话题同样允许换出，停顿不触发退役。
- **未交付的归属不落盘。** 已写成的归属由时间线恢复。重启后没有记录的轮次重新走正常确认，不能按空话题、会话或正文猜测归属。
- 保留[重启后接续的体验](../architecture/short-term-memory.md#7-保存与重启)。每个 Workspace 只缓存按访问先后排列的至多 K 个近期话题标识，K 为池容量。缓存放在 `topics.db` 的独立表里，不存交互标识、在途登记或正文。索引从原文重建时（升级索引版本，或与原文不符时自动重建）缓存随之清空，池从空开始，原文不受影响。确认后的缓存刷新不并入原文提交事务。打开时核对话题归属和可接续性，缓存缺失或不可读时从空池开始，不扫描历史猜测顺序。缓存失败只告警，不改变归属与追加结果。
- [系统停止](../../src/hivememory/system/system.py)先关闭外部接入并等待在途导入和任务进程收尾。Patchouli 停止接收新的话题操作与命名，取消并等待在途命名。等所有已交给线程的操作结束，包括调用方已经超时或取消的操作，再在原线程关闭各 Store、释放目录锁，最后退出线程。关闭资源不占用普通请求名额。启动中途失败也要释放已取得的资源。日志只记录 Workspace、标识、阶段、耗时和安全原因。

## 6. 存量资料

按 2026-12-16 核对，开发实例的话题目录中没有旧日志，日常实例的话题目录中有 5 个话题日志。旧版本在退役话题的最后一次沉淀完成后删除它的日志，留下的只有当时仍在目录中的话题。

本期开发实例从空的话题库开始，日常实例不运行这个版本，所以这次接入不转换任何旧日志，只守住第 3.1 节的边界：留有旧日志的根目录不会被当作空库打开。旧日志迁入时间线见[旧话题日志迁入话题时间线](./topic-log-migration.md)，在日常实例排期升级时实施，以日常话题目录的冻结副本为输入。

## 7. 同一个 PR 中怎样实施与验收

### 7.1 实施阶段

| 阶段 | 改动位置与内容 | 可以单独核对的结果 |
|---|---|---|
| 1. 暂停加工和写入 | Workspace actor API、System 装配、Patchouli 启停、MTP/MCP、错误投影和配置 | 授权顺序不变，合法写入明确被拒，两个启停周期都不消费旧工作。中期开关只影响独立的中期能力 |
| 2. 话题库与工作线程 | Store 与运行时交回追加结果，接入串行读写、容量限制、取消保护、关闭、话题池缓存和旧日志检查 | 空库能建题，派生索引可重建。等待者离开不丢写，关闭后可查回。根目录留有旧日志时拒绝启动 |
| 3. 实际交付 | 同步调整公共契约、路由绑定、root API、Controller 和 Import Bus，移除交互提交队列、进度查询与独立等待 | 两个入口直接等待话题接收，已确认的一轮能在池外写成。重交、冲突、超时与存储失败能从调用方区分 |
| 4. 让下一轮接得上 | Gateway、话题查询、异步命名、管理接口、前端、连接器和 Lab | 新一轮只比较近期候选，不依赖进展。停用项明确提示，旧句柄不扩大权限，批量收尾不会误报 |
| 5. 整体切换与收尾 | 清除旧在线接收、归属和池维护接线。旧短期存储的代码不再装配，留给迁移与短期重新接入，在交付说明中列出。按第 7.4 节修订 ADR-0002、契约和运行说明 | 真正关闭全部记忆加工，用两个入口完成第 1 节。核对正常关闭、异常重启与未升级实例的隔离 |

每一阶段同时更新受影响的类型化路由、调用方和原有测试。[交互队列专用测试](../../tests/unit/patchouli/control/test_interaction_submission.py)中仍适用的行为转到存储、提交服务和入口验证，随队列删除其余断言。保留共享工作队列、授权、生成算法和旧资料解码的独立测试。不要让测试专用的旧接收链绕开新的真实入口。

### 7.2 验收依据

用临时存储和隔离配置进行验证。Controller 经任务进程，外部交互经 Import Bus，均实际经过授权、提交服务、话题线程与时间线。模型和时钟可以受控替代。至少一组测试从服务启动开始，不手工预建话题、不注入假的短期库、生成队列或 Qdrant 客户端。断言业务结果、磁盘记录和回执，避免用事件日志代替确认。

| 验证入口 | 必须能观察到什么 |
|---|---|
| [启动与停止](../../tests/unit/patchouli/test_patchouli_system.py)、[Profile](../../tests/unit/patchouli/services/test_profile_resolution.py) | 中期关闭且没有向量服务时启动，Profile 与会话正常，模型就绪不等未装配模型。重复启停后意图、待生成工作、任务历史及有关拒绝文件的字节不变。根目录留有旧话题日志时启动失败，日志字节不变。开启中期时仍能检索、读取已有可见记忆，不能借关闭短期越权 |
| [MCP](../../tests/integration/system/test_mcp_memory_access.py)、[MTP WRITE](../../tests/integration/mtp/test_write_chain.py) 与 [UPDATE](../../tests/integration/mtp/test_update_chain.py) | 同一操作分别用有权和无权身份请求，得到停用与原权限错误。授权后更新不可读目标不泄露其存在。无新意图、ACK、缓存失效、话题或 LRU 访问。被拒后继续对话，回流仍首次写成。混读普通记忆和进展时逐项可辨 |
| [话题运行时](../../tests/unit/patchouli/services/test_topic_runtime.py)、[Controller](../../tests/integration/workspace/test_process_intents.py) 与[导入](../../tests/integration/system/test_import_bus_submission.py) | 空库首次确认只建一个话题。先确认 A 再换出，第 13 轮仍写到 A，池为 B～F。纯回流首次确认才刷新池。跨会话按实际接收排序。无输出、停止、断连分别遵守提交规则与临时登记的保留规则，主子线程共用归属 |
| [root 提交](../../tests/unit/workspace/capability/root/test_interaction.py)、[并发重交](../../tests/integration/patchouli/test_workspace_interaction_retry.py)与[错误映射](../../tests/unit/server/test_error_handlers.py) | 已知归属跳过路由，仍核对完整交互。同一标识并发只新增一次，原样重发返回原话题，改变路由建议不冲突，已写成后改变交互字段返回 422。满额与存储故障（包括确认没有写成）返回 503 并保留各自的原因，与环境无关的应用失败返回 500。越权不泄露话题 |
| [提交服务](../../tests/unit/patchouli/application/test_submission_services.py)、[导入](../../tests/integration/system/test_import_bus_submission.py)与[启停](../../tests/unit/patchouli/test_patchouli_system.py) | 用可控阻塞让一轮已交给线程但尚未开始写。等待超时或取消后仍占用名额，满额时新请求被拒。解除阻塞后操作完成、名额归还，正常关闭等到写完。超时响应保留导入游标，重发得到 `duplicate`，命名不重复触发。实际新建话题与命名各发布一次对应事件，重交不发布 |
| [真实存储](../../tests/integration/memory_library/topics/test_store.py) | 首次追加与重交可以区分。原文已落盘而索引提交失败时重交，恢复后仍只有一份原文。重启或重建索引后，原文、归属、位置与首次接收时间不变，重交仍能查重和识别冲突。话题池缓存随重建清空 |
| [话题列表](../../tests/unit/server/routers/test_topics.py)、[前端](../../frontend/tests/topic-pool.test.mjs)与[批量收尾](../../tests/unit/hivememory_lab/test_instance.py) | 管理页正确呈现空话题与停用状态，不把不可用数据当成零或已沉淀。命名失败仍可接收，过期结果不覆盖新元信息。历史增加到两千个话题时，正常路由只读取池内候选和有界节选，不装入全部正文 |

以上都从空库开始，覆盖不到真实交错会话中的下一轮路由、换出与命名。候选验收：实施后把 Lab 中冻结的交互转录经 Import Bus 回放进开发实例，观察这三项。这次回放是实验，运行前另写设计报告，经 owner 批准；结果不作为本计划的通过条件。

### 7.3 风险与范围

最直接的变化是开发实例无法再替用户保存新的 Agent 写入意图。启用中期检索也不恢复写入，必须在工具、前端和使用说明中明确。日常实例、连接器安装和已有数据不随本次开发切换。开发与日常实例不能共享导入游标，否则一端可能把另一端尚未收到的交互标记为已交付。

合并以后，主线在中期生成重新接入之前不能为日常实例打包，否则日常实例也会失去 Agent 写入与被动沉淀。这期间日常实例需要修复时，从本计划合并之前的主线提交拉分支打包。

同步存储使用单线程，慢盘可能拖延其他 Workspace 的话题操作。用受控阻塞验证事件循环仍能服务无关请求，模型调用不占用话题线程。取消等待无法解除慢盘阻塞，正常关闭也要等它结束。进程崩溃后只恢复实际写成的原文，不自动续跑未完成的提交。外部回流依靠原标识重发，Controller 不新增后台补交。

本次不做旧话题日志的迁入（另立计划）、解除临时登记的入口、池外搜索与复活、话题拆分、轮内事件流、原文全文检索、任意历史会话导入、坏轮次隔离或物理擦除。不设计进展存储、中期生成取材、加工待办、任务恢复与 Artifact 改造。原文写成只确认交互接收。

### 7.4 实施后的检查与文档收尾

按[测试设计规范](../governance/testing/test-design-standards.md#4-测试归属去重与演进)复用既有测试入口。先运行受影响目录，再执行以下检查。隔离实例的装配与路由验证不能依赖真实 LLM。需要真实向量服务的检查单列运行环境与结果，不能用关闭中期时的成功替代。

```powershell
python -m pytest -q tests/unit tests/integration -n auto -m "not real_infra and not live_llm and not slow and not e2e" --cov=hivememory --cov-fail-under=85
uv run --no-sync mypy --warn-unused-ignores src scripts/typecheck_bus_routes.py
ruff check .
black --check .
npm --prefix frontend run lint
npm --prefix frontend test
npm --prefix frontend run build
npm --prefix integrations/hivememory test
python scripts/status_map.py check
git diff --check
```

实现、验收和审查完成后，在同一 PR 内按[文档晋升门禁](../DOCUMENTATION.md#27-开发分支设计稿晋升门禁)更新 `updates`。以下三项随交互提交方式一同收尾。

- **并发与可靠性。** 修订 [ADR-0002](../architecture/decisions/0002-unique-identities-and-minimal-concurrency.md) 第 2 节及相应影响说明，保留全局唯一身份与按需保护原则，补记本次修订的理由。两个入口都等最终写成，时间线能够核对重交，交互无需独立的 WorkStore 状态、按键调度与自动重试。明确保留不可变交接、同一外部会话串行、话题线程有界执行、取消保护与正常关闭等待。[幂等与重试](../governance/reliability/idempotency-and-retry.md)、[耐久性与恢复](../governance/reliability/durability-and-recovery.md)同步说明重发与恢复边界，去掉交互依赖持久化工作队列的前提。
- **子系统和路由。** [子系统契约](../contracts/subsystem-contracts.md)与[路由和事件](../contracts/routes-and-events.md)同步第 4 节的归属查询、确认、提交输入和返回值，移除进度与等待路由、队列收据及对应事件。同步修正运行时、观测与启停说明。导入事件只报告本次请求的结果，不能代替提交返回值。
- **入口与错误。** [错误模型](../contracts/error-model.md)、[Import Bus](../system/import-bus.md)与[任务进程](../workspace/task-process.md)同步第 4.4 节。去掉重复结果因收据过期而缺少话题的例外。去掉 `queue_unavailable`：话题线程满额用 `capacity_rejected`，存储故障用 `topic_storage_unavailable`，同步原因白名单、事件和中英文提示，核对连接器按 HTTP 状态码处理重发与拒绝。Controller 保留失败码及 `interaction_admission`、`interaction_apply` 阶段。交接被拒时的 `InteractionAdmissionUnavailableError` 保留 `capacity_rejected`，停止接收时用 `shutting_down` 取代 `queue_stopped`。

核对 README、PROJECT 和 AGENTS 中的实际链路。机制文档说明独立话题、配置、启动和存量资料，工具契约与帮助文档列出停用能力和实例隔离要求。按[收尾规则](./README.md#离开本目录)处理计划、索引与依赖，再用实测结果复核[近期工作](../ROADMAP.md#近期工作)。
