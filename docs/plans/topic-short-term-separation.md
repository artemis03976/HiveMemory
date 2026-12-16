---
title: 话题系统的线上接入与短期记忆分离
status: draft
owner: patchouli
scope: topic-short-term-separation
code_paths:
  - src/hivememory/core/models/interaction.py
  - src/hivememory/core/models/topic.py
  - src/hivememory/memory_library/library.py
  - src/hivememory/memory_library/topics/
  - src/hivememory/memory_library/short_term/
  - src/hivememory/patchouli/runtime/core.py
  - src/hivememory/patchouli/runtime/route_bindings.py
  - src/hivememory/patchouli/system.py
  - src/hivememory/patchouli/services/
  - src/hivememory/patchouli/application/interaction_submission_service.py
  - src/hivememory/patchouli/control/interaction_submission.py
  - src/hivememory/patchouli/control/memory_generation/
  - src/hivememory/workspace/capability/root/
  - src/hivememory/workspace/process/
  - src/hivememory/system/services/import_bus/ingestor.py
  - src/hivememory/gateway/context.py
  - src/hivememory/engines/perception/
  - src/hivememory_lab/instance.py
related_contracts:
  - docs/contracts/subsystem-contracts.md
  - docs/contracts/routes-and-events.md
  - docs/contracts/error-model.md
  - docs/contracts/mcp.md
updates:
  - docs/architecture/short-term-memory.md
  - docs/architecture/data-model.md
  - docs/architecture/overview.md
  - docs/patchouli/README.md
  - docs/patchouli/memory-library.md
  - docs/patchouli/perception.md
  - docs/patchouli/generation.md
  - docs/patchouli/retrieval.md
  - docs/patchouli/memory-compiler.md
  - docs/workspace/capability.md
  - docs/workspace/task-process.md
  - docs/workspace/execution-threads.md
  - docs/system/import-bus.md
  - docs/gateway/analysis.md
  - docs/contracts/subsystem-contracts.md
  - docs/contracts/routes-and-events.md
  - docs/contracts/error-model.md
  - docs/contracts/mcp.md
  - docs/frontend/management-views.md
  - docs/help/configuration.md
  - docs/help/topic-timeline-replay.md
  - docs/help/history-import.md
last_reviewed: 2026-12-15
---

# 话题系统的线上接入与短期记忆分离

## 1. 话题已经换出，谁来接收第 13 轮

用户在会话甲里让 Agent 重跑一组评测。话题 A 已经有 12 轮原文，进展写到了第 8 轮，沉淀完成到第 6 轮。上午十点，Agent 主动写下实验条件，确定这一轮属于 A。用户切到会话乙，先后推进 B～F。五个位置的话题池里已经没有 A。中午，甲才交回结果。

**这一轮必须交回 A。它能否写成，与 A 是否仍在眼前、短期记忆能否写进展、生成队列是否有空位无关。** 假设这段时间后台没有推进，写成后应能分别回答三个问题。

| 要回答的问题 | 依据 | 此刻的结果 |
|---|---|---|
| 这一轮接在哪里 | 话题时间线 | A 的第 13 轮。近期话题仍是 B～F |
| 这件事进展到哪里 | 已写成的进展和后续原文 | 接着第 8 轮读第 9～13 轮，写好新进展后可按范围查证 |
| 还有哪些材料值得检查 | 生成侧自己的处理位置 | 第 7～13 轮还没沉淀。进展写到 13 也不改变这个起点 |

即使 A 再也没有第 14 轮，后台也应当能发现、处理这批材料。反过来，若外部 harness 直到中午才交付这一轮，此前从没要求确定话题，那么在此刻首次确认 A 才算一次访问。两种情形在真实入口上应当重现[独立回放中的差别](../help/topic-timeline-replay.md#3-运行时回放)。

**本次让 Controller 和外部 harness 的交互都写入独立时间线。** 话题按[交互首次确认](../ideas/topic-system.md#41-同一轮只确定一次归属)管理归属与注意范围，短期只维护[进展及其依据](../ideas/short-term-memory-and-context-compaction.md#2-进展如何接上原文)，生成从已接收的范围取材。新旧 Workspace 共用一条路径，迁移、接入、读回与关闭在同一个 PR 中验收。

## 2. 为什么现在还做不到

按 2026-12-15 的 `2484e52a` 核对。沿这轮评测有四处依赖要一起解除。

1. **谁知道这一轮属于 A？** [任务进程](../../src/hivememory/workspace/process/threads.py)持有派发结果，[Import Bus](../../src/hivememory/system/services/import_bus/ingestor.py)另存 `_placements`。[root API](../../src/hivememory/workspace/capability/root/topic.py)已经知道交互标识，调用 `PREPARE_TOPIC` 时却没有传给 Patchouli。轮内确认与轮末收到都刷新访问。
2. **A 为什么让不出位置？** [话题工作集](../../src/hivememory/patchouli/services/topic_working_set.py)同时管理 LRU、占用、进展失败位置与在途沉淀。[腾位](../../src/hivememory/patchouli/services/topic_lifecycle.py)会等生成队列接纳，退役又会触发日志清理。[定时扫描](../../src/hivememory/patchouli/services/perception.py)只看未被占用的驻留话题。只删掉退役步骤，A 的待办就会消失。
3. **为什么追加原文还要读进展？** [旧日志](../../src/hivememory/memory_library/short_term/topic_log.py)混写建立、交互、命名、进展、折叠、沉淀、生成结果和退役。[短期存储](../../src/hivememory/memory_library/short_term/store.py)追加时重建整个 `TopicData`，[检索](../../src/hivememory/patchouli/services/retrieval.py)和启动恢复也依赖它。只把原文另写一份，线上依然离不开这份组合值。
4. **确认丢失后，谁能证明已经写成？** [提交入口](../../src/hivememory/workspace/capability/root/interaction.py)会把队列的 `unknown` 当成此前已接纳，成功时也可绕开正文比较。队列记录过期后又可能重新路由。即使下游能查重，入口仍可能误报成功或多建一个空话题。

[TopicStore](../patchouli/memory-library.md#16-话题时间线独立保存的交互原文)与 [TopicRuntime](../patchouli/README.md#34-话题时间线上的交互归属与话题池)已经能在单个打开的库中独立工作。线上要补的是**把实际交互交给它们，并让所有消费者都能在话题池之外工作**。不再实现第二套归属表、时间线或 LRU。

## 3. 分离后的职责与存储

### 3.1 每件事实只由一方回答

| 所有者 | 写下什么 | 可以据此决定什么 |
|---|---|---|
| Workspace 与接入方 | 来源会话、交互身份、已封口的执行结果 | 谁能操作、哪几次请求属于同一轮、何时可以提交。会话可记录实际结果 |
| Gateway | 给出已有话题或 `NEW_TOPIC` 的选择 | 哪些近期话题参与比较、建议接续谁。选择本身不建立话题 |
| Patchouli 的话题系统 | 话题与命名、原始交互和位置、用户对话题的处置 | 确认归属、维护注意范围、接收和按范围回读、判断是否仍可继续 |
| 短期记忆 | 只追加进展条目与它们连续覆盖的原文范围 | 下一条从哪里写起、读者还要补看哪些原文 |
| 沉淀与生成 | 完成位置、一次性生成的折叠、主动与被动生成的记忆标识及合并改指 | 尚需处理的增量、取材和本话题已生成的内容 |

[PatchouliSystem](../../src/hivememory/patchouli/system.py)负责装配、公共服务和启停。话题管理服务经本地路由使用同一份运行时。交互队列的应用处理器直接把整轮交给话题侧。`PerceptionFamiliar` 组织新材料的发现和加工，保留生成需要的折叠与结果交接。它不再决定归属、建立话题、维护 LRU 或写原文。

`TopicMaintenance` 的命名读话题、写元信息，进展写作读原文、写短期。两者共用现有写作者与任务收尾机制。`TopicLifecycle` 处理显式退役、丢弃和沉淀交接。原 `TopicWorkingSet` 的访问次序交给话题运行时，写进展失败的位置交给短期，在途位置交给沉淀调度。只为互斥操作保留按话题的短时占用，不能因为有工作在运行就把话题锁在池内。

### 3.2 磁盘上怎样分开

**原始交互记录的存储契约独立于读取策略。** 按轮次、进展范围或事件读取都不能要求重写既有原文。即使删除全部派生索引，也能恢复每一轮的原文、归属、位置和首次接收时间。

由 [MemoryLibrary](../../src/hivememory/memory_library/library.py) 并列提供话题、短期与生成侧的存储。沿用 `patchouli.perception.topic_dir`，下表以默认目录为例。`<ws>` 取完整 `WorkspaceIdentity` 三个字段固定次序编码后的摘要，目录名只用于定位。开库校验记录中的完整身份，不以路径、参与者或会话代替授权。

| 位置 | 保存的事实 | 丢失或不可读时 |
|---|---|---|
| `topics/<ws>/records.jsonl` | 每个 Workspace 一份只追加的建立、元信息与原始交互记录 | 按时间线已有规则报告失败，不从索引或记忆反推正文 |
| `topics/<ws>/topics.db` | 话题与交互索引，含按原始文件位置顺读新增交互的索引 | 完全由原始文件重建。重建不改变交互位置、首次接收时间和消费者进度 |
| `topics-state/<ws>/control.db` | 用户手动退役或丢弃的决定与截止位置。另存可丢弃的近期话题顺序 | 近期缓存缺失可冷启动。已有库的处置记录不可核实时，停止该库的线上接续、交付给读者和新加工，不能把丢弃当成从未发生 |
| `topics-state/<ws>/work.db` | 分表存放进展、生成侧处理记录，以及两者从时间线发现的待办 | 已写成的加工结果有独立价值。不能清空后冒充首次启用，故障只阻断依赖这些资料的操作 |

`topics-state` 取配置目录同级的 `<目录名>-state`，随自定义路径一起变化。原文目录不放进展、处理位置或每话题附属文件。短期与生成共用一个本地事务库，各自维护自己的表，任何一方写结果都不要求另一方先写成。两个状态库均与可重建的 `topics.db` 分开。这样短期存储离线时仍能遵守用户的丢弃决定，也能继续接收原文。备份、桌面清除数据与健康检查覆盖实际使用的目录。

**未交付的归属不落盘。** 只有 `TopicRuntime` 管理尚未交付的 `interaction_id → topic_id`。已收下的归属只从时间线取。每个 Workspace 的容量 K 取现有 `max_resident_topics`，默认 5，必须为正。为保留[重启后续接的能力](../architecture/short-term-memory.md#7-保存与重启)，只缓存按访问先后排列的至多 K 个话题标识，不含轮次、正文、进度或在途任务。这份缓存不能证明某轮曾经写成。

## 4. 把一轮真实交互交给话题系统

### 4.1 首次确认与后续取用

[现有授权顺序](../workspace/capability.md)保持不变。MCP 的写入、更新与读 `topic:current` 仍在 actor API 授权后才调用确定话题的回调。`determine_topic` 和 `submit_interaction` 各自在 root 入口授权一次，内部查重、查询归属和路由沿用本次 scope。Patchouli 在每条公开路由上核对目标 Workspace，调用方不接触 Store、工作线程或内部服务。

| 入口 | 如何认出同一轮 | 首次需要话题的时机 |
|---|---|---|
| [Controller](../../src/hivememory/workspace/process/runner.py) | `process_id` 即 `interaction_id`，来源为请求的 `session_id` | Gateway 选择已有话题时在 PREPARE 确认。新开时由首次写入确定，没有写入就在交互应用时确定 |
| [外部 harness](../system/import-bus.md#43-交互标识与串行) | 沿用已有来源、认证结果和外部轮次推导，来源会话取 `external_conversation_id` | WRITE、UPDATE 或读当前话题可提前确认。没有轮内操作时，回流才首次确定 |

- `TOPIC_OF_INTERACTION` 统一查询本轮待交付登记与已经写成的归属。读失败向上传播。查到话题不代表整轮已经写成，也不代表有权继续对它发起操作。
- `PREPARE_TOPIC` 增加必填交互标识。先查本轮，未知才需要路由。Gateway 返回后，Patchouli 在确认时再次检查，调用 `TopicRuntime.determine`。两个调用方都做过路由也只接受第一次成功确认。访问顺序只在此处或首次 `receive` 中改变一次。新建沿用确定性话题标识与初始请求摘要。
- 进程的线程表仍合并主线程与 CALL 子线程的并发请求，只缓存本轮派发结果。Import Bus 移除 `_placements`，保留外部会话串行、身份推导和回执。已知归属的后续请求无须再次调用模型。新开标记取实际首次确认结果，不从重试时的建议推断，不为观测另存一份归属。
- 上一轮的交互标识只作为[路由材料](../../src/hivememory/workspace/capability/root/passive_routing.py)。有标识时由服务端查询，仍按 Gateway 当前候选规则使用。连接器无需保存或回传上一轮话题。查到池外 A 不自动推荐、续接或换入它。
- 只有明确不再提交且没有被队列接管的轮次才能解除临时登记。例如进程结束且没有可提交输出，或导入明确终结为 `skipped`。收尾方等本轮已发起的确定操作结束，以 system 经 root API 和 Patchouli 的类型化路由按交互标识解除登记。Patchouli 核对未接纳后幂等清除，不删除空话题、不撤回主动写入。单个等待者取消、断连、超时、子线程退出、接纳失败或普通换出均不算结束。外部没有可靠结束信号时保留到进程退出，不按池容量或超时猜测。

### 4.2 封口、排队与确认

继续共用[封口逻辑](../../src/hivememory/core/protocol/sealing.py)。提交方传入来源会话，root 在授权后将它与稳定的交互标识、参与者及 `InteractionPayload` 组合成一份 `Interaction`。逐项带上事件与原序号、结局、模型和实际使用的附件引用。来源没有提供的开始、结束时间为未知。不要用提交时间、重试时间或随机生成的轮次标识填充正文。会话仍使用自己的封口结果。

[公共提交契约](../../src/hivememory/patchouli/contracts/public_routes.py)、本地绑定、[队列与 codec](../../src/hivememory/patchouli/control/interaction_submission.py)一起切换。提交只带一份不可变交互、已授权归属、路由选择与既有调度信息。执行者仍是 system，交互中的 Agent 是参与者。排序键使用已知的真实话题，尚未确定的新开沿用现有新开通道。先确认不预留位置。跨会话的先后以时间线实际追加为准。

**提交前区分已写成、正在应用和仅有归属。** 在 Patchouli 的提交服务内共用一次核对逻辑。root 在需要路由前带封口交互查询 `INTERACTION_STATUS`，等待已接纳任务后再核对。只为轮内派发查状态时可以只给标识，不据此返回交付成功。

| 核对结果 | 处理 |
|---|---|
| 时间线已经收下这一标识 | 按 `lookup` 和 `append` 同一规则核对完整交互。相同返回实际话题，导入为 `duplicate`。不再路由、接纳、刷新访问或重复通知。若先前写入结果不明，一并解除已落实的登记 |
| 尚未写成，队列仍在处理 | 相同交互等原工作，超时保持 `pending`，导入仍为 `503 / apply_pending`。轮内已知归属可沿用，未知不抢先重新路由 |
| 未写成，队列无记录、已失败或仅剩 `unknown` | 有临时归属就用原话题，否则才取路由选择。队列允许已终结且查明确未落盘的尝试重新入队，过期旁路收据不得继续冒充成功 |
| 队列称成功却无法核实记录，或存储读取失败 | 报告存储不一致或暂不可用。导入返回 `503`，保留游标，不自动新开。不能把读取异常当成没有历史 |
| 同一标识对应不同正文 | 保留首次记录并报告 `TopicConflictError`。仅对已证实的输入冲突，外部导入返回 `422 / workspace.topic.conflict`，按[连接器现有拒绝规则](../../integrations/hivememory/connector/core/client.py)记录该轮并继续，不能当成成功重交 |

队列接纳锁内仍核对 Workspace、身份和交互内容。对同一轮，路由建议的差别不构成正文冲突。两个请求都在入队前查到未知时，只有一个取得首次接纳，另一个跟随原收据并核对结果。已裁剪的工作项要连同旧收据一起处理，不能先看到 `unknown` 又在提交时拿回同一份过期收据。跨 Workspace 的队列命中仍拒绝，不返回对方的标识。

处理器调用 `TopicRuntime.receive`。**原文及索引确认成功就是交互应用成功。** 导入第一次成功返回 `accepted` 和实际话题。写入结果不明先恢复并核对原文，已确认归属不变，重试不重复追加。接纳拥塞与停止接纳沿用 `503`，实际应用失败沿用 `500 / import_bus.apply_failed`，不清除已有归属。只在提交成功时把实际话题交给会话，主动链路停止、无输出及提交失败按[任务进程](../workspace/task-process.md)现有约定收尾。等待者取消不取消已接纳的写入。

命名、发现待办、写进展和提交生成都在成功边界之外。首次写回后沿用已有异步命名策略，只更新标题与摘要，检查读到的元信息仍然有效。命名失败保留初始摘要，下一次新交互可以重试。缓存写失败、后台未启用或通知丢失不能把已经收下的交互改判为失败。

## 5. 短期和生成怎样知道 A 有新材料

### 5.1 先找到有增量的话题

取[写入链路中脏数据追踪的思路](../ideas/memory-write-side.md#2-脏数据追踪怎样发现候选)。第 13 轮写成后可以唤醒后台，但即使在唤醒前崩溃，重启后也要能发现它。

1. TopicStore 提供按 Workspace 追加顺序分批读取新增交互索引行的操作。取本批已确认的文件末端作为上界，使用现有 `record_offset` 顺序定位，补上相应的可重建索引。上界之后新来的交互留给下一批。只返回定位信息，按需读取新交互一次以估算材料量。
2. 写入链路在 `work.db` 的同一事务内登记本批涉及的话题并推进发现位置。按话题位置幂等记录最新轮数、最后一次新交互的接收时间和按轮累计的 token 估算。重复处理不重复计量。建立、命名与重交不增加材料。事务失败时不推进，恢复后从上一次提交的位置补读。已经退役或丢弃的话题按第 6.2 节过滤，不能因为正在补读就重新登记日常加工。
3. 一个发现位置服务两类待办。它只证明两方都可以找到材料。写进展和沉淀各自记下已完成的位置与尚未交接的增量。用索引取仍有增量的候选，普通扫描不枚举历史话题，也不反复读旧原文。若发现位置超出文件末端或原库不符，停止推进并报告，不自动重置后付费重跑。

索引进度、发现位置、话题内的加工位置分别回答“原文能否定位”“哪些变化已登记”“加工完成到哪一轮”。原始文件偏移只用于增量发现。进展、折叠和生成仍以话题内的稳定标识与位置引用原文。重建 `topics.db` 不清空任何加工记录。

### 5.2 何时开始处理

沿用 [`perception_scan`](../../src/hivememory/patchouli/system.py) 和[两组时长与积量配置](../../src/hivememory/config/patchouli.py)。每次扫描先补登记，再检查两类候选。关闭扫描只停止自动写进展与沉淀，登记与显式操作仍可按当前时间线取材。重新启用后从发现位置接上。

| 处理方 | 检查的增量 | 交接时固定什么 |
|---|---|---|
| 短期 | 上一条进展的末轮之后，到本次看到的末轮，例如 9～13 | 连续范围、首末交互标识、末事件序号和之前的进展 |
| 沉淀 | 已完成与已接纳的最大覆盖位置之后，例如 7～13 | 当前生成方式要求的全部材料，截止到第 13 轮。触发增量不裁剪生成上下文 |

两方各自满足**有增量，并且停顿或积量任一超过阈值**才触发。停顿从最后一轮首次收下的 `received_at` 算，重启不重新计时。积量用现有渲染估算，同一范围的累计值之差即可判断。二者同时满足沿用停顿原因。准备话题、普通换出、补读、命名和重复提交都不重置计时。

### 5.3 交接与完成各自推进

- **进展。** 每个话题至多一条正在写。取材后不持有接收占用。提交结果时核对上一条末端、原文范围和用户处置，符合才追加。第 14 轮已到也能写回 9～13，下一条从 14 开始。模型失败不推进，沿用本次运行内同一末端不反复付费重试的规则。未启用写作者不伪造空进展。
- **沉淀。** 冻结前按话题串行检查已完成、正在交接和已接纳范围。接纳失败只解除本次交接，保留待办。接纳后记录在途上限，完成才写处理位置。接纳和终态回调按同一批截止位置核对，早到的回调不能让已完成批次重新变成在途。第 14 轮可以在模型运行时继续追加。
- **终态。** 保留[现有完成规则](../../src/hivememory/patchouli/control/memory_generation/controller.py)。成功、无产出、失败和用户取消分别记录结局，按现有语义结束该批。关闭中断的工作不推进。同话题沿用生成队列顺序，较晚的回调不能越过尚未结束的前一批。结果未能落盘时报告故障，恢复后可能再次处理，不承诺生成恰好一次。
- **进展和沉淀独立完成。** 本次仍可在进展尚未完成时冻结已有目录和未整理原文。写进展不移动沉淀位置，沉淀也不关闭进展待办。一次性生成的折叠只覆盖原文前缀，馆长按进展范围读原文。生成任务沿用现有完整材料、同话题已生成记忆与合并改指、来源快照和恢复规则。

## 6. 读回、换出与用户操作

### 6.1 读者按用途取得材料

线上不再保存常驻的全量 `TopicData`。按完整 Workspace、话题和一次读取的末端定位资料。先确定原文上界，再取不越过它的进展与处理结果。跨库读取时遇到更新，仍可复现原范围。不得把超界的条目静默截短。

| 读者 | 本次取材与可见结果 |
|---|---|
| Gateway | [候选入口](../../src/hivememory/gateway/context.py)只枚举近期标识，按现有规则过滤空话题。取标题、摘要、最后一轮和可用的最后一条进展节选。选中后仅取查询分析需要的最近几轮。进展暂不可用时仍可用话题与原文路由 |
| 管理页 | 默认 `GET /api/v1/topics` 仍列池内话题，可见空话题。保留轮数、累计估量、最近写入时间、进展目录与未整理节选。展示排序与 LRU 分开。累计估量落后时仅补算选中话题缺少的范围。需要加工数据却读不到时明确报告不可用，不伪装成没有进展 |
| Agent READ | 保留[原有句柄与条目编号](../contracts/mcp.md)。目录读进展和未整理部分，指定条目按前一条末端与本条末端取原文。格式错误或条目不存在沿用 `not_found`，不可见沿用 `expired`。普通换出后的可见性见文末 |
| 主动 WRITE / UPDATE | [派发取材](../../src/hivememory/patchouli/control/memory_generation/coordinator.py)使用已确认归属，即使已换出也读得到最近交互及已有进展。空话题可有零轮背景，存储故障不能伪装成空话题。ACK 和主动写入的取消边界不变 |
| 进展、命名与沉淀 | 写进展只读未整理范围及必要的此前进展，命名只读已交付的材料。沉淀在冻结时才按需组装完整前缀，池成员关系不参与取材 |

调整 `TOPIC_LIST_ACTIVE`、`TOPIC_GET_DATA` 及本地 `TOPIC_GET` 的消费者。候选沿用 `TopicSnapshot`。最近几轮、目录与指定条目使用明确的读取范围，按需调整 Gateway、Workspace 引用解析与[话题渲染](../../src/hivememory/engines/memory_compiler/handlers/topic.py)的输入。不能把截断的片段冒充一份从第 1 轮开始的 `TopicData`。只有确实依赖完整前缀的旧生成逻辑才临时组装这个值。

旧消费者需要 `LogicalBlock`、`TurnRecord` 时，在取材处从 `Interaction` 投影。新交互以 `interaction_id` 作为稳定的轮次和块引用，时间取首次接收时间，事件原样传递，不能每次重读都生成随机标识。没有用户消息时节选允许为空。附件按实际使用记录与 `asset_id` 还原首次绑定，保留当时的交互标识与时间，不重新解析当前附件选择。旧引用的保留见第 8 节。

### 6.2 换出、退役和丢弃

只有用户的显式操作会结束一个话题的正常接续。普通换出不记录退役原因，不发送沉淀或删除事件。空话题也可按 LRU 换出，不因超时或缺少进展自动删除。后台工作无需先换入话题。

| 动作 | 之后的接续与处理 | 保留什么 |
|---|---|---|
| 普通换出 | 立即腾位，不等占用、模型或队列。已确认轮次照常交回，待办继续，另一轮实际确认接续才换回 | 原文、临时归属和全部已写结果 |
| 手动沉淀并退役 | 以操作时已收下的末轮为上限。还有未交接材料时先取得接纳，拒绝时保留原状。没有新增材料就直接退役。停止新接续并移出池 | 既有记录和这次截止位置，已接纳工作继续收尾 |
| 主动丢弃 | 写下禁止后续加工的决定再确认成功。移出池，停止新接续、命名、进展、沉淀和主动召回，不补最后一批 | 已经发生的记录和已生成记忆，已接纳任务按原范围结束，不撤销 |

手动操作与同一话题的确认、接收、加工交接和结果写回在提交变更时互斥。临界区只覆盖核对、必要的接纳和处置落盘，不等模型，不锁住其他话题的换入换出。手动沉淀忙碌或缺失分别返回 409、404，接纳失败沿用 `TopicSettleAdmissionError`。丢弃忙碌或目标不可见沿用 `removed=false`。交接已成功而退役落盘失败时明确报告未完成，重试先查原任务和已覆盖位置。丢弃后才返回的进展或命名结果不得复活话题。已接纳的生成可以完成，不能把原范围以后的材料带进去。

**显式结束之前已确认、之后才交回的一轮，仍按原归属保存原文。** 它不换回话题，不进入这次手动沉淀，也不另起一批加工。处置之后的新一轮不能借旧标识继续写入。曾经已交付的交互重发时，核对原结果不构成重新接续。主动操作派发前仍要检查处置，不能只信线程缓存中的话题标识。

例如，丢弃时已有 15 轮，前 8 轮已沉淀，到第 12 轮的任务已接纳。该任务按原材料完成。第 13～15 轮和先前已确认、丢弃后才交回的第 16 轮保留原文。即使在登记待办前停机，重启后也不能据此开始新的生成。

[话题池界面](../../frontend/src/components/memory/TopicPool.tsx)同步改掉“池满先沉淀”和“丢弃后片段被删除”的说明。手动操作要说明截止范围与已接纳任务的去向。保持管理权限与默认列表范围，不在本次增加历史浏览、恢复入口或已生成记忆清单。

### 6.3 批量试验不能只结算池里的五个话题

[Lab 的 `settle_and_drain`](../../src/hivememory_lab/instance.py)会遍历话题池再等待任务结束。假如导入了六个话题，A 换出后尚未到定时阈值，仅等现有任务清空会把 A 漏掉。

给[现有管理列表](../../src/hivememory/server/routers/topics.py)增加可选的 `include_unsettled=true`，仅经 root 管理入口使用。由 Patchouli 在本次查询中先将发现进度推进到请求时的时间线末端，再合并池内话题与池外有未完成沉淀的可处理话题，按标识去重。已丢弃与已退役的话题不在其中。管理者可按返回的标识显式沉淀并退役，期间不换入。读取失败要报告，不能返回一个看似完整的子集。

Lab 的显式收尾使用这个范围。历史导入平时观察话题池仍用默认列表。MERIT、HaluMem 与历史导入都要验证，关闭自动扫描或尚未到阈值时，也不会把“暂时没有排队任务”当成“全部交互都已经处理”。此选项不用于 Gateway 或 Agent 读取。

## 7. 运行、故障与重启

### 7.1 同一份运行时怎样接入异步系统

- 由 Patchouli 管理一个专用于话题读写的串行工作线程。按 Workspace 打开一个 Store 并绑定一个运行时。打开、读取、确认、追加、恢复和关闭都在同一线程完成。一次确认或接收作为完整操作提交，不把查询、建题和刷新分派到不同线程。不给每个话题创建线程。
- 空 Workspace 查询返回空，首次真实新开时才随首条建立记录建库。由话题侧复用同一新开标识，初始化后执行正常确认，只访问一次。初始化结果不明时先以原身份打开、核对已有记录。目录残缺或归属不符明确失败，不能覆盖原目录或用虚构话题引导启动。
- 事件循环负责调度、授权交接与等待。工作线程不调用模型、不等异步队列，不把工作 actor、scope 或连接传给后台任务。加工库读写在话题线程之外按事务串行，增量补读分批让出执行机会。等模型和定时器时不持有话题存储的占用。
- 等待者取消时传播取消，已开始的存储操作由所有者收尾，下一次按同一交互标识核对。单次操作的实际结果与等待者能否拿到回执分别处理。后台耗时和失败按 Workspace、话题、阶段、位置与稳定原因码观测，日志不写请求、正文或附件令牌。

### 7.2 启停和恢复

[启动与关闭](../../src/hivememory/patchouli/system.py)仍由 Patchouli 编排，保留现有整机就绪条件。话题侧本身的建立、路由材料与接收应能在不装配进展写作者和生成队列时独立验证。整机在 Qdrant 不可用时如何提供部分服务超出本次范围。

1. **启动。** 完成存量切换，按 Workspace 校验时间线与处置记录。先过滤已结束话题，再按最近顺序恢复至多 K 个有效标识。确认改变顺序后只更新这份有界缓存，失败记录告警，恢复时允许丢失最近一次刷新。缓存缺失从空池开始，不扫描历史猜测访问次序，也不以迟到写回重新排序。
2. **交互恢复。** 先具备查询与接收能力再开放入口。已交付轮次从可重建索引恢复，重发还须核对原文。只在轮内确认过、没有写成的归属不跨重启承诺。外部轮次在重启后首次回流且查无记录时重新走正常确定流程，不能从空话题或会话猜回旧归属。
3. **加工恢复。** 恢复已有进展和生成结果，按索引取未完成的待办，分批补读停机期间漏登记的交互。先核对丢弃与退役截止位置，再恢复生成侧已有的保存工作和未完成退役。普通沉淀的内存在途标记不能跨重启充当完成凭据。未完成的手动退役只补到记录的上限，不取后来交回的轮次。
4. **关闭。** 停止扫描与新增维护，取消并等待命名与进展。排空已接纳交互，不因关闭触发沉淀。按原规则收尾生成、保存可恢复工作，等所有写回和存储操作结束，最后在所属线程关库并释放锁。关闭过程中收到的原文由下次增量发现接手。

## 8. 怎样迁移线上旧日志

### 8.1 先保住原来的证据和引用

转换源是配置目录根部的 `<topic_id>.jsonl`。沿用[旧日志解码与重放规则](../../src/hivememory/memory_library/short_term/topic_log.py)，只读核对源文件。不能直接调用旧 `load()`，它会移动坏日志并删除已结清的退役文件。迁移不依赖日常实例，不从 Artifact 猜回已删除的记录。

| 旧资料 | 迁入方式 |
|---|---|
| 建立、命名 | 保留话题标识、完整归属、建立时间、原始标题与摘要、当前元信息和已命名判断。不调用模型重新命名 |
| 每轮交互 | 严格按同一话题原日志顺序编号。保留交互标识、参与者、事件和原序号、结局、模型、实际附件。`at` 用作首次接收时间，保留未知的来源时间。不同话题的文件间没有可证明的全局次序 |
| 旧轮次与块引用 | 在 `work.db` 按话题和位置保留原 `turn_id`、`block_id` 与对应新交互标识的映射，保留旧估量和块时间。已有进展、折叠、来源快照和保存工作仍能定位，不改写旧 Artifact、版本或校验值 |
| 进展与生成 | 迁移所有条目、覆盖位置、折叠范围与摘要、已完成沉淀位置、已生成记忆及合并改指。沿用旧累积折叠的重放语义，按各自末端补齐待办，不把旧材料整体当成新工作 |
| 驻留与退役 | 首次迁移按原有恢复规则从未退役的话题中取最近 K 项作为初始候选，超额只换出。已有退役记录保持关闭，未完成的最后一批按原原因与截止位置恢复 |

[旧交互行](../../src/hivememory/memory_library/short_term/topic_log.py)没有 `session_id`，`interaction_id` 也允许缺失。迁移专用写入路径允许明确保存“来源会话未知”，读回为 `None`。在原始记录中区分迁入轮与普通轮，索引重建后仍能认出。现有时间线记录仍能读，线上新交互和普通回放仍强制提供非空来源。缺少交互标识时，以完整归属、话题标识和旧轮次标识在迁移专用命名空间内推导稳定标识，标明无法与外部重发自动对应。不根据正文相似、时间接近或话题标识虚构来源会话。

有真实交互标识的旧轮重发时，只对迁移明确标注缺失的来源字段免比，仍核对原来保存的全部身份与正文，不借重交补写。新轮没有此例外。迁移时碰到同一标识重复归属、旧引用无法对应、原文无法解码或不能核实 Workspace 时，报告文件、位置与原因，保留现场，不能自行合并或跳过。

### 8.2 一次切换与退路

1. **接流量前预检。** 停止旧写入，以只读方式清点各 Workspace、源文件摘要、有效行数与残尾。已隔离文件保持原样并列入报告。只有文件末尾无换行的半行按旧规则不计入，备份保留原字节。
2. **在隔离目录转换。** 按 Workspace 分批输出，保留原始建立与接收时间，不能经普通追加接口重打时间。用目标库重新打开，重建一次话题索引。逐话题核对每轮内容与顺序、末轮、元信息、附件首次绑定、所有进展与折叠范围、沉淀位置、生成记忆集合与处置状态。
3. **核对后发布。** 在同一文件系统分步就位，全部目标验证且源摘要未变后，在状态目录原子发布切换完成标记。标记前不允许线上读写半套新库，标记后只打开新库。中断后依据标记及清单继续核验或重做暂存，不向已发布库重放旧日志。旧文件移入状态目录的只读备份，清理失败也不能二次导入。
4. **回退边界。** 新库接收第一轮前可停机恢复整套旧备份。已有新写入后禁止直接回指旧目录，保留两套资料和清单，先修复或核对增量。报告转换、遗漏来源、未完成退役、失败与备份位置，不输出原文。磁盘不足、权限或目标冲突都在开放接收前报告。

## 9. 实施与验收

### 9.1 范围与风险

本次只完成从真实交互到原文、进展和既有生成链的交接。避免双写和长期并存的两套线上入口。以下限制在验收时保留。

- 不调整模型路由策略，不增加池外候选搜索、历史复活、话题拆分或一轮多属。会话压缩和外部 harness 输入格式不变。
- 不接收轮内事件流，不改变主动写入和沉淀用什么内容生成，不把任务或 Artifact 改成来源引用，不要求沉淀等待进展，不重做生成队列的持久化。
- 原始记录只增不删。本次不做分卷、全库历史检索、受损轮次隔离或物理擦除。备份会增加磁盘占用，旧日志缺失的来源不可还原。
- 单线程存储可能排队，沉淀仍可能一次读取长话题的全部交互。验证时分别记录排队、读回量与生成耗时，不能把完整生成成本移到每次确认、追加或定时扫描上。

### 9.2 同一个 PR 内的实施次序

| 阶段 | 改动落点 | 独立审查依据 |
|---|---|---|
| 1. 存储与迁移 | `memory_library/topics`、`short_term`、书库装配、配置路径与清除入口 | 用旧库副本完成转换、核对、中断重入和索引重建。线上尚未切换 |
| 2. 接收与归属 | `TopicRuntime`、话题管理、提交队列、root 契约、Controller 和 Import Bus | 用真实文件与两个入口走完第 1 节。断开进展和生成后，原文仍能写成、重交和回读 |
| 3. 进展与生成 | 感知、维护、生命周期、生成取材与结果回写 | 让 A 在池外完成进展和沉淀。注入通知丢失、关闭、延迟回调和接纳失败，检查各位置 |
| 4. 读取与管理 | 检索、Gateway、Workspace、MCP、管理路由、前端与 Lab | 同一批资料按读者契约呈现。普通换出、手动退役和主动丢弃有可区分的结果 |
| 5. 整体切换与收尾 | Patchouli 启停、总线绑定、旧路径清理、测试与文档 | 同一版本以空库和存量库各启停两次，复查下方场景。旧日志只余迁移读取用途 |

### 9.3 验收依据

按[测试归属与去重规则](../governance/testing/test-design-standards.md#4-测试归属去重与演进)扩充各判断所在层的测试。下表描述需要观察到的结果，不要求每一层重复同一场景。

| 验证入口 | 必须观察到的结果 |
|---|---|
| [存储](../../tests/integration/memory_library/topics/test_store.py)与[旧记录](../../tests/unit/memory_library/short_term/test_topic_log.py) | 空库首轮、旧库迁移、末尾半行、转换中断、重建索引和错误 Workspace。原文与附件、旧条目、折叠和每个截止位置可核对，进展写回不改变原始文件 |
| [任务进程](../../tests/integration/workspace/test_process_intents.py)与[导入](../../tests/integration/system/test_import_bus_submission.py) | 主线程与子线程、MCP 提前确认、纯回流三条路径。A 先确认后换出仍接到第 13 轮，池为 B～F。轮末首次确认 A 时池为 C～F、A。两个会话倒序交回按实际接收排列 |
| [交互提交](../../tests/unit/patchouli/control/test_interaction_submission.py)与[重试](../../tests/integration/patchouli/test_workspace_interaction_retry.py) | 覆盖等待超时、失败、只剩旁路收据、队列已裁剪、落盘结果不明和重启。相同交互只有一次写成，不同正文显式冲突，原文不可核实时不报重复。拒绝授权不产生话题或登记 |
| [维护](../../tests/integration/patchouli/test_topic_maintenance.py)与[生命周期](../../tests/integration/patchouli/test_topic_lifecycle.py) | A 的进展写到 8、沉淀完成到 6。换出后仍能写 9～13、检查 7～13。第 14 轮到达不改变已冻结范围。用可控时钟分别验证停顿、积量、同时满足、零增量和禁用扫描。改写池满强制退役与删除原文的旧断言 |
| [生成](../../tests/integration/patchouli/test_memory_generation_pipeline.py)与关闭恢复 | 换出不影响两种生成取材、主动写入和已生成记忆的合并改指。中断在原文写成但尚未登记待办处，重启后不靠第 14 轮也能处理。丢弃并重启后未交接部分不再生成 |
| [读取链](../../tests/integration/patchouli/test_topic_access_chain.py)、[管理](../../tests/unit/server/routers/test_topics.py)与 [Lab](../../tests/unit/hivememory_lab/test_instance.py) | 进展条目回读恰好是原范围，读取不改变注意顺序。退役、丢弃与越权不可见。批量导入超过池容量后手动收尾不漏第一件工作。普通换出的句柄用文末选定的结果验收 |

用隔离 Workspace 的真实存储准备 2,000 个历史话题，仅让 A 有增量。核对一次扫描只检查待办与未发现的增量，已追平后的空扫描不读取历史正文。阻塞一次同步存储操作时，事件循环仍能处理无关请求。换出与原文追加不等待生成模型返回。验证均用临时库和可控协作者，不向日常实例写样本。

实施后执行以下检查。实际运行结果在实施记录中登记。

```powershell
python -m pytest -q tests/unit/memory_library tests/integration/memory_library tests/unit/patchouli tests/integration/patchouli -m "not real_infra and not live_llm and not slow and not e2e"
python -m pytest -q tests/unit/workspace tests/integration/workspace tests/unit/system/services/import_bus tests/integration/system/test_import_bus_submission.py tests/unit/mcp_server tests/unit/connectors tests/unit/server/routers -m "not real_infra and not live_llm and not slow and not e2e"
python -m pytest -q tests/unit/engines tests/unit/gateway tests/unit/hivememory_lab tests/integration/hivememory_lab/replay tests/unit/architecture -m "not real_infra and not live_llm and not slow and not e2e"
uv run --no-sync mypy --warn-unused-ignores src scripts/typecheck_bus_routes.py
ruff check .
black --check .
npm --prefix frontend run lint
npm --prefix frontend test
npm --prefix frontend run build
python scripts/status_map.py check
git diff --check
```

### 9.4 收尾

按[文档晋升门禁](../DOCUMENTATION.md#27-开发分支设计稿晋升门禁)完成实现、迁移、验收与审查后，再按 `updates` 更新当前文档。话题系统说明归属与注意范围，短期记忆说明进展与维护，生成说明取材与结果，契约说明授权、可见性、冲突和确认。同步配置、运维与界面提示，复核根目录协作规范中的线上流程。

在[近期工作](../ROADMAP.md#近期工作)按真实交付重新核对还有哪些历史保存和回查缺口，已验证的保留与查重不重复立项。按[计划收尾规则](./README.md#离开本目录)处理依赖、索引与归档。

## 阻塞问题

### swapped-topic-handle：普通换出后，已有话题句柄还能否读取

[现有契约](../architecture/short-term-memory.md#61-拉取按句柄读话题)只允许读池内话题。过去换出就退役，现在 A 可以在池外继续收到原文、写成进展。假如 Agent 在换出前拿到 A 的句柄，换出后再请求目录或第 3 条进展，返回内容还是过期提示，会直接改变使用者能读到的范围。

- **候选 A，持有具体句柄仍可读。** 通过现有操作授权和 Workspace 归属检查，且没有手动退役或丢弃时，允许读取原有目录与条目。压缩前留下的指针仍有效，但池容量不再限制凭已知标识可读的历史范围。
- **候选 B，继续只读池内。** 普通换出也返回过期提示，再次换入后可读。沿用当前可见边界，但另一会话切换工作会让手上仍在用的指针暂时失效，提示也不能再说一定已经沉淀。

两种做法都不通过读取刷新访问、补入候选或开放历史搜索。`topic:current` 在授权后先按本轮取得真实归属，后续读取遵守同一可见规则，不能借重复确定刷新访问。内部交付与加工按已确认的归属继续，不受这个选择影响。
