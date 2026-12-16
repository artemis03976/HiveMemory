---
title: 话题系统的独立接入
status: draft
owner: patchouli
scope: topic-system-integration
code_paths:
  - src/hivememory/core/models/interaction.py
  - src/hivememory/core/models/topic.py
  - src/hivememory/core/protocol/sealing.py
  - src/hivememory/memory_library/topics/
  - src/hivememory/memory_library/short_term/topic_log.py
  - src/hivememory/patchouli/system.py
  - src/hivememory/patchouli/runtime/core.py
  - src/hivememory/patchouli/runtime/route_bindings.py
  - src/hivememory/patchouli/services/topic_runtime.py
  - src/hivememory/patchouli/application/topic_management_service.py
  - src/hivememory/patchouli/application/interaction_submission_service.py
  - src/hivememory/patchouli/control/interaction_submission.py
  - src/hivememory/workspace/capability/root/
  - src/hivememory/workspace/process/
  - src/hivememory/system/services/import_bus/ingestor.py
  - src/hivememory/gateway/context.py
related_contracts:
  - docs/contracts/subsystem-contracts.md
  - docs/contracts/routes-and-events.md
  - docs/contracts/error-model.md
  - docs/contracts/mcp.md
last_reviewed: 2026-12-16
---

# 话题系统的独立接入

## 1. 话题已经换出，谁来接收第 13 轮

会话甲正在处理评测 A，已有 12 轮交互。上午十点，Controller 为一次长任务确认接续 A。用户转到会话乙，先后推进 B～F，容量为五的话题池换出了 A。中午，甲交回结果。即使这台实例没有开启任何记忆加工，用户也应该能在 A 的第 13 轮找到这份结果，池中仍是 B～F。

**让 Controller 和外部 harness 的真实交互写入同一套独立的话题时间线。** Patchouli 确认归属，按[首次确认](../ideas/topic-system.md#41-同一轮只确定一次归属)维护注意范围，收下封口原文，能够在进程重启后核对重发并按原范围回读。确认归属时允许话题为空，只有原文成功追加才取得位置。换出只改变候选集合。

这条链路可以在隔离实例上通过真实入口独立验收。即使始终不开启短期进展、中期生成和长期加工，它也能持续整理交错的会话，保留可核对的历史。独立接入的验收与日常实例的升级分开。

## 2. 现有链路在哪里依赖记忆加工

按 2026-12-16 的 `5643340f` 核对。[TopicStore](../patchouli/memory-library.md#16-话题时间线独立保存的交互原文)和 [TopicRuntime](../patchouli/README.md#34-话题时间线上的交互归属与话题池)已能在隔离库中完成追加、归属确认和换入换出。真实入口仍有四处缺口。

1. [Patchouli 启动](../../src/hivememory/patchouli/system.py)先等[中期存储开馆](../../src/hivememory/memory_library/library.py)，再从短期日志恢复话题池。[Gateway 的候选与选中话题](../../src/hivememory/gateway/context.py)都经[检索服务](../../src/hivememory/patchouli/services/retrieval.py)读短期库。关掉短期会影响下一轮路由。
2. [进程线程表](../../src/hivememory/workspace/process/threads.py)缓存派发结果，[Import Bus](../../src/hivememory/system/services/import_bus/ingestor.py)另存 `_placements`。[root API](../../src/hivememory/workspace/capability/root/topic.py)已经知道交互标识，调用 `PREPARE_TOPIC` 时却没有把它交给 Patchouli。
3. 交互队列把原文交给 [PerceptionFamiliar](../../src/hivememory/patchouli/services/perception.py)。它估算生成材料的 token，构造逻辑块，写入混合了进展和沉淀的短期日志。池满时要先[交接沉淀并退役](../../src/hivememory/patchouli/services/topic_lifecycle.py)，已确认的一轮可能找不到原话题。
4. [提交入口](../../src/hivememory/workspace/capability/root/interaction.py)只查队列就可能返回此前已接纳。即使把队列末端接到独立时间线，同一标识换了正文也可能被当作重复，重启后原样重发又可能被重新路由、报成首次接收。原文只有一份仍不足以说明回执正确。

## 3. 让话题系统先独立运行

### 3.1 运行实例与存储

[PatchouliSystem](../../src/hivememory/patchouli/system.py) 负责装配、公共路由与启停。Gateway 选择目标，Workspace 负责准入、逐次授权、来源身份与封口。话题管理服务和交互提交处理器共用同一份话题运行时。确认归属、维护话题池和接收原文都不再经过 `PerceptionFamiliar`。切换后只有时间线写入原文，不双写短期日志，也不在话题库不可用时回落到旧路径。

沿用 `patchouli.perception.topic_dir` 作为话题根目录，用完整 `WorkspaceIdentity` 的摘要定位子目录，打开时核验原始记录中的归属。每个 Workspace 一份只追加的 `records.jsonl`，保存建立、元信息和原始交互。SQLite 索引 `topics.db` 可从原文完整重建。**原始交互的存储契约独立于读取策略，索引损坏不应造成原文丢失。** 原文目录不保存进展、加工位置或每话题附属文件。

- 由 Patchouli 管理一个专用于话题读写的串行工作线程。按 Workspace 打开一个 Store 并绑定一个运行时。打开、读取、确认、追加、恢复和关闭都在同一线程完成。一次确认或接收作为完整操作提交，不把查询、建题和刷新分派到不同线程。不给每个话题创建线程。
- 空 Workspace 查询返回空，首次真实新开时才随首条建立记录建库。由话题侧复用同一新开标识，初始化后执行正常确认，只访问一次。初始化结果不明时先以原身份打开、核对已有记录。目录残缺或归属不符明确失败，不能覆盖原目录或用虚构话题引导启动。
- 事件循环负责调度、授权交接和等待。工作线程不调用模型、不等待异步队列，不把工作 actor 或 scope 带入后台。等待者取消时传播取消，已开始的存储操作由所有者收尾。结果不明时按同一交互标识核对。日志只记标识、阶段和原因，不记原文或附件令牌。

### 3.2 关闭记忆加工时的运行边界

独立运行时，注册交互提交、话题管理、Gateway 所需的话题查询以及 Controller 所需的 Agent Profile 等能力。话题接收不以短期日志重放、中期记录库、Qdrant、嵌入模型、生成队列或定时扫描就绪为前提。Controller 在记忆检索未启用时跳过预检索，分别表达记忆能力与话题接收的可用性。路由与命名仍可使用各自的模型。

| 能力 | 断开期间的边界 |
|---|---|
| 话题管理与路由 | 保留空话题、池内列表、候选和按需回读。管理页显示实际轮数和话题信息，说明进展不可用，不虚构已沉淀状态 |
| 短期进展与被动沉淀 | 不启动加工，不推进处理位置。依赖进展的目录、条目和压缩后提示不能冒充仍可用，不把进展句柄改成无限制的原文读取 |
| 已有中期记忆 | 保留原有记录和权限。仅断开短期时，已启用的中期检索和读取仍可使用。完全关闭记忆时，话题接收不调用它们 |
| 手动操作与批量评测 | 普通换出不触发退役或丢弃。无法履行沉淀、退役或丢弃承诺的操作明确不可用，不报告成功、不删除原文。批量导入不能把交互队列排空报告为记忆生成完成 |

不要求整个系统在任意依赖意外损坏时自动降级。独立运行时明确关闭的能力与启用后故障要分开报告。切换前后都保留已接纳的意图与任务，新的主动写入在过渡期间如何受理见[阻塞问题](#阻塞问题)。

## 4. 把一轮真实交互交给话题系统

### 4.1 首次确认与后续取用

[现有授权顺序](../workspace/capability.md)保持不变。启用相应操作时，MCP 的写入、更新与读 `topic:current` 仍在 actor API 授权后才调用确定话题的回调。`determine_topic` 和 `submit_interaction` 各自在 root 入口授权一次，内部查重、查询归属和路由沿用本次 scope。Patchouli 在每条公开路由上核对目标 Workspace，调用方不接触 Store、工作线程或内部服务。

| 入口 | 如何认出同一轮 | 首次需要话题的时机 |
|---|---|---|
| [Controller](../../src/hivememory/workspace/process/runner.py) | `process_id` 即 `interaction_id`，来源为请求的 `session_id` | Gateway 选择已有话题时在 PREPARE 确认。新开时由首次写入确定，没有写入就在交互应用时确定 |
| [外部 harness](../system/import-bus.md#43-交互标识与串行) | 沿用已有来源、认证结果和外部轮次推导，来源会话取 `external_conversation_id` | WRITE、UPDATE 或读当前话题可提前确认。没有轮内操作时，回流才首次确定 |

- `TOPIC_OF_INTERACTION` 统一查询本轮待交付登记与已经写成的归属。读失败向上传播。查到话题不代表整轮已经写成，也不代表有权继续对它发起操作。
- `PREPARE_TOPIC` 增加必填交互标识。外部交互先查本轮，未知才需要路由。Gateway 返回后，Patchouli 在确认时再次检查，调用 `TopicRuntime.determine`。两个调用方都做过路由也只接受第一次成功确认。访问顺序只在此处或首次 `receive` 中改变一次。新建沿用确定性话题标识与初始请求摘要。
- 进程的线程表仍合并主线程与 CALL 子线程的并发请求，只缓存本轮派发结果。Import Bus 移除 `_placements`，保留外部会话串行、身份推导和回执。已知归属的后续请求无须再次调用模型。新开标记取实际首次确认结果，不从重试时的建议推断，不为观测另存一份归属。
- 上一轮的交互标识只作为[路由材料](../../src/hivememory/workspace/capability/root/passive_routing.py)。有标识时由服务端查询，仍按 Gateway 当前候选规则使用。连接器无需保存或回传上一轮话题。查到池外 A 不自动推荐、续接或换入它。
- 只有明确不再提交且没有被队列接管的轮次才能解除临时登记。例如进程结束且没有可提交输出，或导入明确终结为 `skipped`。收尾方等本轮已发起的确定操作结束，以 system 经 root API 和 Patchouli 的类型化路由按交互标识解除登记。Patchouli 核对未接纳后幂等清除，不删除空话题、不撤回主动写入。单个等待者取消、断连、超时、子线程退出、接纳失败或普通换出均不算结束。外部没有可靠结束信号时保留到进程退出，不按池容量或超时猜测。

### 4.2 封口、排队与确认

继续共用[封口逻辑](../../src/hivememory/core/protocol/sealing.py)。提交方传入来源会话，root 在授权后将它与稳定的交互标识、参与者及 `InteractionPayload` 组合成一份 [Interaction](../../src/hivememory/core/models/interaction.py)。逐项带上事件与原序号、结局、模型和实际使用的附件引用。来源没有提供的开始、结束时间为未知。会话仍使用自己的封口结果。原文接收不再构造 `LogicalBlock` 或 `TurnRecord`，也不估算生成材料的 token。

[公共提交契约](../../src/hivememory/patchouli/contracts/public_routes.py)、本地绑定、[队列与 codec](../../src/hivememory/patchouli/control/interaction_submission.py)一起切换。提交只带一份不可变交互、已授权归属、路由选择与既有调度信息。执行者仍是 system，交互中的 Agent 是参与者。排序键使用已知的真实话题，尚未确定的新开沿用现有新开通道。先确认不预留位置。跨会话的先后以时间线实际追加为准。

**提交前区分已写成、正在应用和仅有归属。** 在 Patchouli 的提交服务内共用一次核对逻辑。root 在需要路由前带封口交互查询 `INTERACTION_STATUS`，等待已接纳任务后再核对。只为轮内派发查状态时可以只给标识，不据此返回交付成功。

| 核对结果 | 处理 |
|---|---|
| 时间线已经收下这一标识 | 按 `lookup` 和 `append` 同一规则核对完整交互。相同返回实际话题，导入为 `duplicate`。不再路由、接纳、刷新访问或重复通知。若先前写入结果不明，一并解除已落实的登记 |
| 尚未写成，队列仍在处理 | 相同交互等原工作，超时保持 `pending`，导入仍为 `503 / apply_pending`。轮内已知归属可沿用，未知不抢先重新路由 |
| 未写成，队列无记录、已失败或仅剩 `unknown` | 有临时归属就用原话题，否则才取路由选择。队列允许已终结且查明确未落盘的尝试重新入队，过期旁路收据不得继续冒充成功 |
| 队列称成功却无法核实记录，或存储读取失败 | 报告存储不一致或暂不可用。导入返回 `503`，保留游标，不自动新开。不能把读取异常当成没有历史 |
| 同一标识对应不同的封口交互 | 保留首次记录并报告 `TopicConflictError`。仅对已证实的输入冲突，外部导入返回 `422 / workspace.topic.conflict`，按[连接器现有拒绝规则](../../integrations/hivememory/connector/core/client.py)记录该轮并继续，不能当成成功重交 |

队列接纳锁内仍核对 Workspace、身份和交互内容。对同一轮，路由建议的差别不构成正文冲突。两个请求都在入队前查到未知时，只有一个取得首次接纳，另一个跟随原收据并核对结果。已裁剪的工作项要连同旧收据一起处理，不能先看到 `unknown` 又在提交时拿回同一份过期收据。跨 Workspace 的队列命中仍拒绝，不返回对方的标识。

处理器调用 `TopicRuntime.receive`。**原文及索引确认成功就是交互应用成功。** 导入第一次成功返回 `accepted` 和实际话题。写入结果不明先恢复并核对原文，已确认归属不变，重试不重复追加。接纳拥塞与停止接纳沿用 `503`，实际应用失败沿用 `500 / import_bus.apply_failed`，不清除已有归属。只在提交成功时把实际话题交给会话，主动链路停止、无输出及提交失败按[任务进程](../workspace/task-process.md)现有约定收尾。等待者取消不取消已接纳的写入。

## 5. 维护话题本身

### 5.1 让下一轮能认出话题

[候选列表](../../src/hivememory/gateway/context.py)只取话题池中的标识，沿用现有空话题过滤规则。按需取标题、摘要与末轮节选。选中后只回读查询分析需要的最近几轮。短期进展可以缺席。调整 `TOPIC_LIST_ACTIVE`、`TOPIC_GET_DATA` 与本地读取入口，不用截断的原文伪造完整的 `TopicData`。回查、命名和重交都不刷新访问顺序。

新建时使用初始请求节选作为临时摘要，没有请求时允许为空。首轮写成后，[命名](../../src/hivememory/patchouli/services/topic_maintenance.py)从时间线取最初至多三轮，异步生成标题和摘要。写回核对原元信息，避免旧结果覆盖新值。模型未启用或失败时保留初始摘要，后续新交互可以重试。命名不依赖进展写作者，换出不取消命名，命名结局不改变交互回执。

### 5.2 换出、重启与关闭

- 按现有 `max_resident_topics` 控制容量，默认 5。首次确认已有话题或空话题都算访问。满时只移出最久未访问的标识，不等待旧工作、不触发沉淀、不删除原文。已确认的一轮交回时不重新换入。
- **未交付的归属不落盘。** 重启后已写成的交互由时间线回答，查无记录时才重新确定。空话题本身仍然存在，不能据此推测尚未交付的归属。
- 为保留[重启后续接的体验](../architecture/short-term-memory.md#7-保存与重启)，只缓存按访问先后排列的至多 K 个近期标识，K 为池容量。恢复时排除已结束或不可用的话题。缓存缺失允许从空池开始，不用接收时间猜测访问次序。缓存不参与查重，写缓存失败不改变原文回执。
- 开放入口前先具备核对已交付轮次和接收新交互的能力。关闭时停止接纳与新增命名，收尾命名并排空已接纳交互，最后在所属线程关库。关闭不触发记忆加工。

## 6. 迁移已有原文，保全其他资料

存量库按 Workspace 在副本上验证。只读核对[旧话题日志](../../src/hivememory/memory_library/short_term/topic_log.py)，不能直接调用会移动坏日志、清理退役文件的旧加载流程。不要从 Artifact 猜回已经消失的原文。

| 旧资料 | 接入时的处理 |
|---|---|
| 话题与原文 | 保留完整归属、话题标识、建立和命名信息。按旧话题内顺序保留交互、原事件序号、参与者、结局、模型、实际附件与首次接收时间，不虚构跨文件的全局顺序 |
| 缺少来源信息的旧轮 | 只在迁入时允许明确标记来源会话未知，重建索引后仍能识别。普通新交互仍须提供非空来源。缺少交互标识时用归属、话题和旧轮次标识推导稳定的迁入标识，注明无法与外部重发自动匹配，不按正文猜测 |
| 已有引用 | 保存旧轮次、块与新交互的对应关系，核对附件首次绑定和原有证据引用。保留旧快照、版本及校验值 |
| 已有工作 | 保全进展、折叠、处理位置、生成结果、已接纳任务与意图的原始资料和对应关系。不把停用期当作已处理，不在迁移时重新生成，不以恢复这些加工能力为验收条件 |
| 话题处置 | 已知退役或丢弃的约束继续有效。不能因重建索引、重发或恢复候选而重新开放。首次迁入只从允许接续的话题取至多 K 个初始候选 |

有真实标识的迁入轮重交，只有明确缺失的来源字段免比，其余逐项核对，不借重发改写旧记录。归属、冲突、旧引用或处置无法核实时报告具体位置，保留源文件，不开放未核实的切换结果。

切换前停止旧写入并备份，隔离转换后重新开库、重建索引、逐轮比较。全部核对通过后一次切换，只向新时间线写入。中断时保留原库与转换结果，避免半套数据对外可见或重复导入。首笔新写入前可以恢复完整旧备份，之后须保留并核对新增原文，不能直接回指旧库。日常实例不参加开发验收。

## 7. 怎样独立验收

使用隔离 Workspace 和真实文件，让 Controller 与 Import Bus 经过正常授权、路由、封口和交互提交服务。关闭全部记忆加工，验证到原文可按原位置读回为止。仅在回放工具中直接调用运行时不能覆盖以下问题。

| 场景 | 可观察的结果 |
|---|---|
| [首次使用](../../tests/unit/patchouli/services/test_topic_runtime.py) | 空库列候选为空，首次建题不多建占位话题。首轮命名失败仍可追加和回读，重启后能重新打开 |
| [Controller](../../tests/integration/workspace/test_process_intents.py) 与[导入](../../tests/integration/system/test_import_bus_submission.py) | 先确认 A 再换出，第 13 轮写入 A，池仍为 B～F。外部回流时才首次确定的另一轮，确认当时才刷新池。两个会话交错提交按实际追加次序排列 |
| [重交与失败](../../tests/unit/patchouli/control/test_interaction_submission.py) | 等待超时、并发重交、收据过期、重启或写入结果不明后，原样重交仍只有一轮并返回原话题。不同内容显式冲突，原文不能核实时不报成功。越权不建题、不泄露归属 |
| [迁移与恢复](../../tests/integration/memory_library/topics/test_store.py) | 旧库副本中断后能核对并继续切换，重建索引不改变原文、位置、首次接收时间与旧引用。关闭排空期间写成的交互可查 |
| 运行边界 | 下一轮能取得池内候选和最近原文。未开启进展、检索和生成服务也能接收。慢存储不阻塞事件循环，没有模型调用占用追加路径 |

不扩展话题路由策略、池外复活、历史全文检索、轮内事件流、旧会话批量导入、受损轮次隔离或物理擦除。不重做进展存储、生成取材、任务恢复或 Artifact。原文接收成功不承诺任何加工结果。

## 阻塞问题

### active-write-transition：断开短期记忆时，是否要求继续受理新的主动写入与更新

[现有主动写入](../../src/hivememory/patchouli/control/memory_generation/coordinator.py)从短期话题取最近原文和进展，生成前后还要查读、登记本话题生成的记忆。断开短期后，是否继续接纳 WRITE 和 UPDATE 会直接影响对外承诺。已接纳任务和意图在两种选择下都要保全。

- **候选 A，在独立接入实例中暂停新请求。** 授权后明确告知能力不可用，不登记新意图、不返回成功 ACK。可以先在隔离环境验证完整的交互链路。需要主动写入的日常实例暂不切换。
- **候选 B，切换时保留主动写入。** 需要同时保证取材、权限、已生成记忆关联和意图结算，不能把读取失败伪装成空背景。可以继续日常写入，但需要扩大交付范围，再评估能否独立完成。
