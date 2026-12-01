---
title: 话题路由：选择与命名分开
status: planned
target: v0.8.2
owner: gateway-patchouli
scope: topic-routing-selection-and-topic-naming
code_paths:
  - src/hivememory/engines/gateway/topic_router.py
  - src/hivememory/gateway/workflow/topology.py
  - src/hivememory/i18n/prompts.py
  - src/hivememory/workspace/capability/root/interaction.py
  - src/hivememory/workspace/capability/root/topic.py
  - src/hivememory/patchouli/control/interaction_submission.py
  - src/hivememory/patchouli/services/perception.py
  - src/hivememory/memory_library/topic_log.py
  - src/hivememory/engines/perception/progress_record.py
  - src/hivememory/patchouli/runtime/core.py
  - src/hivememory/core/contracts/runtime_events.py
  - frontend/src/stores/runs/groupRuns.ts
related_docs:
  - docs/gateway/analysis.md
  - docs/architecture/short-term-memory.md
  - docs/research/decision-models-for-topic-routing.md
  - docs/todo/cross-conversation-topic-placement.md
  - docs/todo/empty-message-turns-open-no-topic.md
updates:
  - docs/gateway/analysis.md
  - docs/gateway/workflow.md
  - docs/architecture/short-term-memory.md
  - docs/patchouli/perception.md
  - docs/contracts/subsystem-contracts.md
  - docs/contracts/routes-and-events.md
  - docs/system/import-bus.md
  - docs/contracts/mcp.md
  - docs/components/observability.md
  - docs/frontend/run-view.md
last_reviewed: 2026-12-01
---

# 话题路由：选择与命名分开

本文是 v0.8.2 的设计：话题路由只负责为一轮交互选择话题，新话题的标题与摘要改由 Patchouli 在话题收到交互之后写出。现行的路由规则以 [Gateway 分析](../gateway/analysis.md)第 3 节为准，话题本身以[短期记忆](../architecture/short-term-memory.md)为准。

**话题**是一段连续工作的交互所归入的单位，带一个标题和一句话摘要；**话题池**是一个 Workspace 中仍在接收交互的话题，至多 5 个，满了以后最久没有写入的话题退役。**话题路由**是 Gateway 为一轮交互在池中的话题与“新建”之间做出的选择；路由读到的每个候选话题是一行，写着它的标题与摘要，写过进展记录时再加最近一条的节选，这一行就是路由认出一个话题的全部依据。

## 1. 观察到的问题与证据

**现状**（以代码为准）：话题路由在一次模型调用里做两件事：在候选话题与新建之间选一个；选新建时，还要写出新话题的标题与一句话摘要。Patchouli 建立话题时原样存下这两项。话题的标题与摘要只在建立时写一次，此后没有任何途径修改：话题日志里只有建立记录带着它们。

有三种情况，话题建立时没有标题与摘要，标题是默认的“新建话题”、摘要为空：

- 用户消息为空的一轮不调用路由，按规则续接上一轮所在的话题；会话的第一轮，或者上一轮的话题已经不在池中时，规则只能新建；
- 路由失败（模型报错、输出不合格或超过时限），又没有可以续接的话题时，兜底新建；
- 写入记忆时为这一轮确定话题，路由同样失败时。

**证据一：日常实例**（2026-11-12～11-29 的运行时事件，逐轮核对）。18 天里有 33 个无标题话题：24 个来自空消息的规则，9 个来自路由失败的兜底。按成因：

- 19 个空消息规则与 2 个兜底发生在会话的第一轮，这条机制现在没有变；
- 5 个空消息规则与 6 个兜底，是因为上一轮的话题已经被当时的空闲退役或关闭时的结算移出话题池；空闲只沉淀、关闭时不结算之后，这种情况不再发生；1 个兜底的成因没有查到；
- 兜底大多是超时，来自 11-21 换模型之后默认开启的思考，已经由关掉 Gateway 模型的思考修正（#259）。

11-29 重装之后到 12-01，日常实例导入 70 轮，只新建了 1 个话题，有标题，路由超时 1 次；样本太少，看不出现在无标题话题出现得多频繁。

**证据二：离线回放**。在 2026-11-21～11-24 的 373 轮真实交互上，让现行的话题路由从空的话题池开始逐轮跑完，自己建话题、维护话题池；跑了 3 条轨迹，菜单不带进展记录的节选，不施加 3 秒的时限。结果：

- 每条轨迹建了 22～24 个话题，其中 4 个无标题，全部来自空消息的规则，而且都在**第一轮就是空消息的会话**上：被另一个会话发起的会话（第一轮是对方转来的请求），以及由后台通知开头的会话。
- 这几个会话后来有了非空的用户消息、由路由判断时，8 轮中只有 0～1 轮回到它们自己的话题，其余都去了别处。
- 窗口中 70 个空消息轮次都有回复，中位数 476 字。

**问题的根源**：路由不可能为这类话题命名。空消息不调用路由；就算调用，用户消息也是空的。这一轮唯一的内容是回复，而回复要等这一轮结束才有。话题的驻留只看写入的先后，标题本身不影响驻留；但一个话题没有描述，路由就认不出它，它收不到后来的轮次，写入落后，最后退役。

空消息的一轮本身该不该新建话题，由 [Todo](../todo/empty-message-turns-open-no-topic.md) 单独处理：新话题只由明确的用户请求开启。本计划不改空消息的规则（第 3.1 节）；在那之前，空消息规则建立的话题同样按第 3.2 节命名。

## 2. 假设与潜在价值

两件事的性质不同：

| | 路由（选哪个话题） | 命名（标题与摘要） |
|:---|:---|:---|
| 本质 | 在至多 5 个候选与新建之间选一个 | 用一两句话描述这个话题在做什么 |
| 最好的材料 | 本轮的用户消息与同一会话之前几轮 | 话题已经收到的完整交互，包括回复 |
| 什么时候必须完成 | 当下：主动对话在回复之前，写入记忆时在这一轮中途，导入时在导入那一刻 | 下一次路由读到候选之前 |
| 时限 | 在一轮交互的关键路径上，3 秒 | 不在关键路径上 |

绑在一次调用里，命名只能用用户消息、拿不到回复；走规则与兜底的话题一定无标题；路由的输出里有一段自由生成的文字，选新建时要多写一段，变慢，缺了标题或摘要还会被当作路由失败，转去兜底。

分开之后的潜在价值：

- **所有话题都有标题**：不论话题怎样建立，都经同一条路命名，命名读得到回复。
- **路由只剩选择**：输出更短；“新建缺标题或摘要”这一类路由失败消失；可以试只会分类的决策模型，或者把输出约束为候选的枚举（[Decision Model 调研](../research/decision-models-for-topic-routing.md)第 4 节）。
- **所有权更清楚**：Gateway 只产出路由的决定，话题的确认与建立属于 Patchouli；标题与摘要是话题本身的内容，现在却由 Gateway 写好、Patchouli 原样存下。

## 3. 设计

路由与新话题的命名分开：路由留在 Gateway，只做选择；新话题的标题与摘要由 Patchouli 写。第 3.2 节中命名之前的表示与写入时建立的话题是已定的设计，其余细节都是候选。

### 3.1 路由只选择（候选）

- 路由的提示词只要求选出已有话题或新建，不再要求标题与摘要；路由结果与 Gateway 的决定去掉这两项，路由也不再校验“新建必须带标题与摘要”。
- 空消息的规则、路由失败的兜底与用户指定话题的处理都不变：它们本来就不产生标题。
- 理由字段暂时保留：它不是话题的内容，是否保留与换用决策模型一起考虑。

### 3.2 Patchouli 为话题命名

- **命名之前**：话题建立时标题为“新建话题”，摘要取这一轮的用户消息，压成一行（截到约 200 字为候选）；用户消息为空时摘要为空。命名写下之后替换两者。话题是否已经命名，看日志中有没有命名记录，不比对标题。
- **触发**：话题还没有命名，并且已经收到至少一轮交互。不论话题是路由选新建、兜底、空消息规则建立的，还是写入记忆时建立的，都走这一条。
- **执行**：一轮交互应用到还没有命名的话题之后，命名作为话题的一种维护，由 Patchouli 直接执行；应用的结果不等命名。与写进展记录相同，命名只读已经收到的轮次、在日志末尾追加一条记录，不占用话题，交互不等它。话题的维护怎样执行见[短期记忆](../architecture/short-term-memory.md#44-折叠)第 4.4 节；同一话题至多一件维护在做的规则对命名同样适用。第一轮交互之后不会同时需要折叠：折叠要求工作视图在保留的最近 2 块之外还有可折叠的前缀，所以命名在第一轮之后几乎不会因为另一件维护在做而被跳过。
- **材料**：话题已经收到的轮次，用户消息与这一轮全部的回复，轮数与字数设上限，默认取最先的 3 轮、每段截到 2,000 字，与连接器为路由补上最近几轮时的截法相同。
- **模型**：与写进展记录相同，用 Patchouli 的组件模型，时限取折叠摘要的时限。折叠摘要配置为不调用模型的简单写法时，命名与写进展记录一样关闭，话题保持命名之前的标题与摘要。
- **提示词**：中英两份，按语言设置选用，与写进展记录相同。
- **写回**：话题日志增加一种记录，存标题、摘要与写下的时刻；读回话题时以最近一条为准，建立记录中的标题与摘要不改。话题已经退役或删除时不写。
- **失败**：模型失败或输出不合格时不写，话题保持命名之前的标题与摘要；下一轮交互应用到这个话题之后触发条件仍然成立，再做一次，不另做重试，也不由话题扫描补做。没有后续交互的话题保持命名之前的标题与摘要，直到退役。命名不影响交互的提交与应用；关机时与其他维护一样被取消。
- **事件**：命名写下时发出 `topic.named`，失败时同一事件带 failed 状态、原因码 `topic_naming_failed`、耗时与异常类名，与 `topic.folded`、`topic.progress_recorded` 同形；运行页把它归为一次话题运行。
- **只命名一次**：之后不随话题的进展改写（第 5 节）。
- **写入时建立的话题**：MCP 写入或读当前话题时、Alice 第一次写入时建立的话题，要到这一轮的交互应用之后才命名，一轮多长，这段时间就多长。这段时间里它以命名之前的标题与摘要示人：摘要就是这一轮的用户消息，其他会话的路由凭它认得出这个话题，这条写入的生成材料与来源记录带的也是它。不为这类话题另设命名的时机。
- **已有的无标题话题**：升级之后不补做；池中已有的无标题话题在下一轮交互应用之后按触发条件命名。

读标题与摘要的地方都读话题的当前值，不需要改：路由的候选菜单、读当前话题、查询分析、沉淀时的材料与来源记录，以及前端的话题列表。主动写入在写下那一刻取材料、捕获来源记录，写入落在命名之前时取到的是命名之前的标题与摘要。读当前话题只显示标题，命名之前显示“新建话题”，读它的是这一轮自己。

### 3.3 契约与兼容（候选）

- **公共契约**：Gateway 的决定与路由结果去掉新话题的标题与摘要。Patchouli 提交交互的公开路由去掉这两个参数，命名之前的摘要由 Patchouli 从交互中这一轮的用户消息取；为写入预先确定话题的公开路由，这两个参数换成这一轮的用户消息，由 root API 的确定话题转交：MCP 写入与读当前话题时来自插件补上的当前一轮，Alice 来自任务进程。这两个字段现在穿过 15 个文件；交给查询分析的上下文中两个同名字段只被写入、没有读取方，随之删除。
- **运行时事件**：多一种 `topic.named`（第 3.2 节）。
- **交互提交的载荷**：载荷带格式版本（现为 8），去掉两个字段时升一版。交互提交队列只在进程内，关机不保留排队的提交，升级时没有旧版本的载荷要读回。
- **话题日志**：多一种记录，格式版本不变，与此前增加进展记录这种记录时相同。新版本读旧日志不受影响；旧版本读到新日志时不认识这种记录，整个日志读不回，降级不受支持。
- **规模**（粗估）：新增约 150 行（命名的写作者与中英提示词、日志记录与读回、交互应用之后的触发），删除两个字段在 15 个文件中的传递与路由的一个校验分支，为写入预先确定话题的路由改传一个用户消息。

## 4. 阻塞问题

没有。

## 5. 非目标

- 话题的标题与摘要随话题的进展改写。
- 被另一个会话发起、或由后台通知开头的会话，第一轮仍然新建话题，不按回复路由到发起它的那个话题。导入时回复已经有了，这样的第一轮能不能按回复路由，是另一个问题。
- 换用决策模型：分开之后可以单独试验，不在这里决定。
- 跨会话的话题归属判断，见 [Todo](../todo/cross-conversation-topic-placement.md)。
- 用户消息为空的一轮是否新建话题：新话题只由明确的用户请求开启，见 [Todo](../todo/empty-message-turns-open-no-topic.md)。

## 6. 当前状态和缺口（2026-12-01 按代码核对）

- **路由**：`TopicRouterEngine` 的提示词（中英两份）要求选新建时同时给出标题与一句话摘要；`_validate_result` 在新建缺任一项时抛 `TopicRouterError`，转入续接上一轮的兜底。结果经 `TopicRoutingResult`、workflow 的状态与投影进入 `GatewayDecision` 的 `new_topic_title` 与 `new_topic_summary`；交给查询分析的 `UserQueryAnalysisContext` 也有这两个字段，只被写入，没有读取方。
- **交给 Patchouli 的两条路**：
  - 提交交互：root API 的 `RootInteractionService` 在目标为新建时转交这两项，经公开路由 `INTERACTION_SUBMIT` 进入交互提交队列的载荷（`schema_version = 8`），再到 `PerceptionFamiliar.receive_interaction`；
  - 为写入预先确定话题：`RootTopicService.determine_topic` 经公开路由 `PREPARE_TOPIC` 与本地路由 `TOPIC_PREPARE` 到 `PerceptionFamiliar.prepare_topic`。它的话题来源有两种：MCP 入口与 Import Bus 交来的 `PassiveTurnRouting`（带这一轮的用户消息 `message`），以及任务进程交来的 `GatewayDecision`（不带原始消息，任务进程的 `ProcessRequest.message` 有）。
- **建立话题**：两条路都到 `_ensure_topic`；缺省时用字面值“新建话题”与空摘要，写进 `TopicCreatedRecord`，此后没有任何途径修改。接收交互时，`build_block` 构造的 `LogicalBlock` 带 `user_message`；预先确定话题时手上只有标题与摘要。
- **话题的维护**：`_start_maintenance` 只认折叠与写进展记录两种，每个话题至多一件；`ProgressRecordWriter` 由 Patchouli runtime 在折叠摘要配置为模型写法时装配，时限取 `summary_timeout_seconds`（默认 60 秒），提示词经 `get_progress_record_prompt_text` 按语言取。
- **话题日志**：七种记录，`replay_topic_log` 逐条应用；`TopicData` 没有“是否已经命名”的读取值。
- **运行时事件与前端**：有 `topic.folded`、`topic.progress_recorded`；前端 `groupRuns` 的话题终态事件表与 `describeEvent` 认这两个。
- **缺口**：没有命名的写作者、命名记录、命名的触发与事件；预先确定话题时拿不到这一轮的用户消息。

## 7. 受影响的系统、契约和数据

| 范围 | 改动 |
|:---|:---|
| Gateway | 路由提示词只要求选择；`TopicRoutingResult`、校验、workflow 状态与投影、`GatewayDecision`、`UserQueryAnalysisContext` 去掉新话题的标题与摘要 |
| Workspace | `RootInteractionService` 不再转交两项；`RootTopicService.determine_topic` 转交这一轮的用户消息：`PassiveTurnRouting` 取它的 `message`，`GatewayDecision` 时由调用方传入，任务进程传 `ProcessRequest.message` |
| Patchouli 公开与本地路由 | `INTERACTION_SUBMIT` 去掉两个参数；`PREPARE_TOPIC` 与 `TOPIC_PREPARE` 的两个参数换成 `user_message` |
| Patchouli 内部 | 两个应用服务随路由改参数；交互提交载荷升到 `schema_version = 9`；`_ensure_topic` 以命名之前的表示建立话题；命名作为第三种话题维护；runtime 装配命名的写作者 |
| 话题日志与读取值 | 新记录 `TopicNamedRecord`（`kind = "named"`）；`TopicData` 增加“是否已经命名”的读取值 |
| i18n | 命名的提示词中英两份 |
| core 契约 | 运行时事件 `TOPIC_NAMED = "topic.named"` |
| 前端 | 事件类型、话题终态事件表、事件描述“话题命名” |

MCP 入口与 Import Bus 的调用方式不变：它们构造的 `PassiveTurnRouting` 已经带着这一轮的用户消息。

## 8. 兼容与迁移

- **旧话题日志**：建立记录照旧读回。“是否已经命名”的判定：日志中有命名记录，或建立记录的标题不是“新建话题”。后一条只为旧日志：改动之后建立的话题标题一律是“新建话题”，命名之后以命名记录为准；改动之前由路由写了标题的话题算已经命名，不会被重新命名；改动之前没有标题的话题在下一轮交互应用之后命名。
- **交互提交载荷**：升到 9。队列只在进程内，关机不保留排队的提交，升级时没有旧载荷要读回。
- **降级**：旧版本读到带命名记录的日志时整个日志读不回，不支持降级。
- **模型的旧输出**：路由模型仍给出标题或摘要时按多余字段忽略，不作为失败。

## 9. 实施阶段

四个阶段在同一个 PR 中依次提交，每个阶段结束时全部测试通过，可以单独审查。

1. **路由只选择，新话题以命名之前的表示建立**
   - Gateway：提示词、结果、校验、workflow 状态与投影、`GatewayDecision`、`UserQueryAnalysisContext` 去掉两项；
   - Workspace：root API 的提交交互不再转交，确定话题转交这一轮的用户消息，任务进程传 `ProcessRequest.message`；
   - Patchouli：两条公开路由与本地路由改参数，应用服务随之改，载荷升到 9；`_ensure_topic` 以“新建话题”与这一轮的用户消息建立话题，用户消息压成一行、截到 200 字；接收交互时取 `LogicalBlock.user_message`，预先确定话题时取传入的 `user_message`。
   - 审查要点：两个字段在 15 个文件中删干净；这一阶段结束时新话题都带“新建话题”与首条消息，还没有命名。
2. **话题日志的命名记录与读取值**
   - `TopicNamedRecord` 存标题、摘要与写下的时刻；`replay_topic_log` 应用它，读回的标题与摘要以最近一条为准，建立记录不改；
   - 短期存储增加追加命名记录的方法；
   - `TopicData` 的“是否已经命名”按第 8 节判定。
   - 审查要点：旧日志读回不变；已命名与未命名的判定覆盖新旧两种日志。
3. **命名的写作者与提示词**
   - `engines/perception` 下新增命名的写作者，形状照 `ProgressRecordWriter`：无状态，材料是话题最先 3 轮，每轮的用户消息与全部回复，每段截到 2,000 字；输出 JSON `{"title": ..., "summary": ...}`，任一项为空或形状不对时抛错；
   - i18n 增加中英两份提示词：标题要点出对象，摘要一句话说明这个话题在做什么；
   - Patchouli runtime 在折叠摘要配置为模型写法时装配它，与写进展记录同一个模型与时限。
   - 审查要点：提示词全文；不合格输出不会写进日志。
4. **命名作为话题的维护，事件与前端**
   - 感知：`_start_maintenance` 增加命名；一轮交互追加之后，话题还没有命名时开始一次命名，交互不等它；写回之前话题已退役或删除时不写；失败只记日志与事件，下一轮交互应用之后再判断；关机时与其他维护一样取消；
   - 运行时事件 `topic.named`：写下时 `status = completed`，失败时 `failed`、`severity = warning`、`reason = topic_naming_failed`，`data` 带 `duration_ms` 与 `error_class`；
   - 前端：事件类型、`groupRuns` 的话题终态事件表、`describeEvent` 的“话题命名”。
   - 审查要点：命名不占用话题、不延误交互的应用；同一话题至多一件维护的规则对命名成立。

## 10. 测试和验收标准

需要守住的不变量与归属层：

| 不变量 | 归属层 |
|:---|:---|
| 路由选新建时只返回话题标识，模型多给的标题与摘要被忽略，新建不再因缺标题而失败 | `tests/unit/engines/gateway/test_topic_router.py` |
| 新话题建立时标题是“新建话题”，摘要是这一轮的用户消息（压成一行、截到 200 字），用户消息为空时摘要为空；接收交互与预先确定话题两条路都如此 | `tests/integration/patchouli/test_perception.py` |
| 确定话题把这一轮的用户消息交给预先确定话题的路由：被动路由取 `message`，任务进程取请求的消息 | `tests/unit/workspace/capability/root/test_topic.py`、`tests/integration/workspace/test_process_threads.py` |
| 命名记录读回时以最近一条为准，建立记录不变；“是否已经命名”对新旧日志判定正确 | `tests/unit/memory_library/test_topic_log.py` |
| 命名的写作者：材料取最先 3 轮、每段截到 2,000 字；输出不合格时抛错 | `tests/unit/engines/perception/` 下命名写作者的测试 |
| 未命名的话题收到交互后命名一次，命名之后不再命名；失败不写，下一轮交互应用之后再试；话题退役或删除后不写；关机时取消；事件的结局正确；交互的应用不等命名 | `tests/integration/patchouli/test_perception.py` 的话题维护一组 |
| 交互提交载荷版本为 9 | `tests/unit/patchouli/control/test_interaction_submission.py` |
| `topic.named` 成一次话题运行，失败时运行为失败 | `frontend/tests/run-grouping.test.mjs` |

携带两个字段的其余测试（约 19 个文件）随契约改写，不保留旧契约的测试。

验证命令：

```bash
pytest tests/unit/engines/gateway tests/unit/gateway tests/unit/workspace tests/unit/patchouli tests/unit/memory_library tests/unit/engines/perception -q -m "not real_infra"
pytest tests/integration/patchouli tests/integration/workspace tests/integration/system -q -m "not real_infra"
pytest tests/unit tests/integration -m "not live_llm and not e2e and not slow and not real_infra" -n auto
ruff check . && black --check .
uv run --no-sync mypy --warn-unused-ignores src scripts/typecheck_bus_routes.py
cd frontend && npm run lint && npm test && npm run build
python scripts/status_map.py check
```

开发实例上的验收：导入一个首轮用户消息为空的会话，确认第一轮应用之后话题有了名字，下一轮非空的消息回到这个话题。

## 11. 风险

- **命名之前路由读到的是首条消息**：新话题在命名之前，候选菜单一行是“新建话题 | 首条消息”。日常数据中路由写的摘要中位 60 字，基本是首条消息的复述，信息量相近；这一点没有实测。
- **首条消息开头是大段粘贴**：截到 200 字后可能只剩粘贴的开头，命名之后替换。
- **模型调用增加**：每个新话题命名一次。11-12～11-29 日常实例约 150 个新话题，每天约 8 次组件模型调用。
- **命名的质量**：没有对照，标题要点出对象的要求写在提示词里，评审时看提示词全文。
- **不支持降级**：见第 8 节。

## 12. 完成时必须更新的当前文档

- [Gateway 分析](../gateway/analysis.md)第 3 节：路由只返回话题标识，不再校验标题与摘要；[Gateway 工作流](../gateway/workflow.md)：决定的字段；
- [短期记忆](../architecture/short-term-memory.md)：话题的建立与命名之前的表示，新增命名一节，规则与观测；
- [感知](../patchouli/perception.md)：话题维护与触发表；
- [子系统契约](../contracts/subsystem-contracts.md)、[路由与事件](../contracts/routes-and-events.md)：两条公开路由的参数，`topic.named`；
- [Import Bus](../system/import-bus.md)、[MCP 记忆访问](../contracts/mcp.md)：为写入确定话题时新话题怎样描述；
- [运行时事件与可观测性](../components/observability.md)、[全局运行页](../frontend/run-view.md)：`topic.named` 与“话题命名”；
- 其余只用一两句提到“路由写新话题的标题”的文档（例如 [架构边界](../architecture/boundaries.md)、[任务进程](../workspace/task-process.md)），收尾时按检索逐一核对。
