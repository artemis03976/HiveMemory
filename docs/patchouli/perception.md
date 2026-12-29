---
title: Patchouli Perception
status: current
owner: patchouli
scope: progress-planning-and-structured-ingestion
code_paths:
  - src/hivememory/engines/perception/
  - src/hivememory/patchouli/services/perception.py
  - src/hivememory/patchouli/contracts/progress_tasks.py
  - src/hivememory/memory_library/topics/index.py
  - src/hivememory/memory_library/topics/store.py
  - src/hivememory/memory_library/short_term/store.py
related_contracts:
  - docs/contracts/subsystem-contracts.md
related_docs:
  - docs/patchouli/memory-library.md
  - docs/architecture/short-term-memory.md
last_reviewed: 2026-12-29
---

# 感知：发现新增原文并规划进展

本文第一节描述当前实现：Patchouli 怎样找出各话题新收到的原文，对照已经写成的进展，划出现在可以写成一条进展的整轮范围，并由周期检查把它们交给写作。读完能回答：感知从哪里知道话题变了，为什么还要查已写的进展，一段在什么时候结束，同一段原文为什么不必反复计量，周期检查怎样找到要检查的 Workspace，以及关掉感知时其他部分会怎样。**第 1 节起描述拆除之前的交互接收**，供重建时核对，不能当作当前实现。

## 当前实现：规划进展生成任务

> 本节描述当前实现。

### 要解决的问题

话题库按话题保存每一轮原文，进展库保存已经写成的进展，每条进展覆盖一个话题中连续的几轮（[MemoryLibrary](./memory-library.md#16-话题库每个话题一份完整的原文)第 1.6、1.1 节）。两座库各管各的事实：话题库不知道进展写到了哪里，进展库也不重读原文。感知把两者对上，回答现在有哪些整轮可以写成一条进展。

这件事有三个难点。一个 Workspace 可能有几千个历史话题，每次都逐个检查，开销随历史增长；只看最近用过的话题，又会漏掉在别处收到新一轮的话题。一项工作可能连续几小时没有停顿，也可能谈到一半就停下：只等停顿，前者迟迟不整理；只看积了多少，后者最后那句“先别上生产”永远等不到整理。同一段原文还会被检查很多次，每次都从头计量，读取与计算就随积压一起增长。

感知只做规划。它交出一批进展生成任务，每项说明哪个 Workspace 的哪个话题、从第几轮到第几轮要写成一条进展。周期检查把各 Workspace 的任务交给进展的接纳；接纳、排队、写作与写回都不在这里（[记忆生成](./generation.md#当前实现写成短期进展)）。

### 一个例子

阈值取随附配置：停顿超过 1,800 秒，或一段原文的估算量超过 32,768。话题 A 的进展已经写到第 8 轮，第 9～14 轮陆续到来：

| 位置 | 首次接收（秒） | 估算量 |
|---:|---:|---:|
| 9 | 0 | 3,000 |
| 10 | 300 | 4,000 |
| 11 | 3,600 | 12,000 |
| 12 | 3,720 | 15,000 |
| 13 | 3,900 | 9,000 |
| 14 | 4,020 | 2,000 |

| 观察时刻与情况 | 感知读取的原文 | 交出的任务 |
|:---|:---|:---|
| 300，第一次看到 A 到第 10 轮 | 第 9～10 轮 | 无，积到 7,000，还在积累 |
| 3,900，A 新收到第 11～13 轮 | 只读第 11～13 轮 | 9～10（第 11 轮晚了 55 分钟）、11～13（积到 36,000） |
| 4,020，新收到第 14 轮 | 只读第 14 轮 | 同上，第 14 轮还在积累 |
| 4,200，进展已写到第 10 轮 | 不读 | 11～13 |
| 5,820，进展已写到第 13 轮 | 不读 | 无，第 14 轮之后恰好停了 1,800 秒 |
| 5,821 | 不读 | 14 |
| 进展写到第 14 轮之后 | 不读 | 无，A 不再是候选 |

表中进展的推进都来自别处的写入，感知自己从不写进展。重复检查、重交第 10 轮或重启之后，同样的原文、已写位置与观察时刻交出同样的任务。这些任务经周期检查交出之后怎样接纳、写成，见[记忆生成的例子](./generation.md#一个例子)。

### 基本概念

- **原文的估算量**：一轮原文为写进展贡献了多少，按固定的字符规则估算，中日韩文字两个字符折一个 token，其余四个字符折一个。消息与思考计正文；结构化的工具调用计动词或工具名、作用对象、紧凑的 JSON 参数与完整的结果，不计调用的指令原文；解析不了的调用计原文与结果；没有结果的调用不补占位。整轮拼好之后只估算一次，逐段取整再相加会得到不同的结果。估算只看原文，不受工具结果的展示上限、提示词与模型影响。
- **段**：话题时间线上首尾都包含、可以写成一条进展的连续整轮。
- **尾段**：已经计量、还没有止住的最后一段，记下首末位置、末轮的首次接收时间与已有的估算量。
- **划分**：从一段连续原文算出的结果，即原文已经确定边界的各段，加上其后的尾段。感知按话题保存它，下一次接着用。
- **候选**：还有原文没写成进展的话题。

### 怎样划分一段原文

划分逐轮进行，每轮只计量一次：

1. 新一轮到来时，先看它与尾段末轮的首次接收时间是否相隔超过停顿阈值。超过就说明前一段已经停下，尾段止于上一轮。
2. 再把这一轮计入尾段。积量超过积量阈值时，止于这一轮。单轮再长也不切开，止住之后下一段从零开始，超过的部分不结转。

两个阈值都取严格大于，恰好停 1,800 秒或恰好积到 32,768 都不止住。接收时间倒退（例如系统时钟回拨）不算停顿，轮次仍按位置排列。几个条件落在同一位置时只划一段，原因按积量、停顿的顺序取第一个。

**原文确定的边界与这一次观察才成立的结束分开记。** 第 11 轮确实晚了 55 分钟，前一段止于第 10 轮，这个边界由原文决定，以后每次都一样。若还没有第 11 轮，只能拿这一次的观察时刻判断第 10 轮之后是否停够了。停够了，这一次就把尾段一起交出，但划分里它仍是尾段。交出的任务还没有人接纳，下一次要按当时的原文与观察重新判断；若把这个结束写进划分，之后收到的第 11 轮就再也并不回这一段。

逐轮检查与隔很久检查一次得到相同的范围。连续 18 轮每轮 7,006、没有停顿时，不论每轮检查、分三批检查，还是到第 18 轮才检查，都划出 1～5、6～10、11～15，16～18 留待以后。

### 一次规划怎样进行

1. **先记观察时刻，再扫描。** 读取原文的耗时因此不算停顿。扫描向话题库要这个 Workspace 自上一次以来增长过的话题与末位，第一次规划时列出全部有交互的话题。扫描报告为停用的话题从候选中撤下，不再交出它的旧任务。
2. **批量查已写位置。** 增长过的话题与旧候选一起，向进展库查一次各自写到了哪里。没有增长的旧候选也要查：两次规划之间进展可能已经写成，上一批任务的一部分不必再交。全部写满的话题移出候选。已写位置超过话题末轮时报告冲突（`TopicConflictError`，`details.reason` 为 `progress_timeline_mismatch`），不截短进展，也不补造原文。
3. **接着旧划分，只读新增的原文。** 已经写满的整段从旧划分中直接去掉，进展恰好写到某段末尾时，其余各段与尾段照常复用。写到某段中间时，起点变了，后面每个积量边界都跟着变，无法由旧段的总量推出，就从已写位置之后重新读取、计量。然后只向话题库读旧划分之后的整轮，交给划分接着算。
4. **交出任务。** 每个话题按位置先后交出现在可以写的各段，不同话题之间不规定先后。任务只带归属、话题与首末位置；原文、已有进展、积量、触发原因与执行状态都不随任务交付，写作时按范围回读。

一次规划的所有读取都成功之后，才换上新的游标与划分：这一次取得的新末位都已计入，下次才能从新游标继续。扫描、查进度或读原文任一步失败，都原样报错，不交出空结果，这次观察也不记下。若这次读取才发现 A 的原文受损，话题库已经停用 A，下一次扫描会报告它停用，同一 Workspace 的 B 照常交出。

例子中各次规划实际读了什么：第一次查 A、B 的已写位置，读 A 的第 9～10 轮，计量两轮；之后每次只查 A；只有新收到原文或进展写到段内时才读原文；A 写满之后，没有增长的规划只扫描一次，不查进度。

### 周期检查

周期检查把规划变成持续的加工。调度器每隔一段时间唤起一次，这一次检查做三件事：

1. **列出要检查的 Workspace。** 原来的扫描要先指定 Workspace，只记本次运行接收过交互的归属又会漏掉再也没有新消息的历史话题。所以检查先向话题库要全部有原文的归属：只查索引，每个归属一次，空话题与只登记了归属、原文还没有到达的一轮都不算。有停用话题的归属照样列出，由随后的扫描报告它的末位为空，让规划撤下它的候选。
2. **逐个归属规划。** 用的就是上文的规划，观察照样按归属保存。同一话题的任务按交出的先后组成一批，不重新排序。
3. **把每一批交给接纳。** 接纳方只回答收不收：这个话题已有一批在途时整组不收。检查只数收下了几批，不记住交出过什么，下一次照常按原文与已写位置重新规划。

一次检查只等接纳的结果，不等写作。列不出归属时整次检查失败。某个归属的规划失败时，它沿用原来的观察，照常检查其他归属，最后把第一个失败报告给调度器，已经接纳的工作照常执行。检查正常结束时返回接纳的批数，没有工作时为 0，调度器在空转时据此不发事件。处理链里只有同步的读取、计算与接纳，一次检查从头到尾不让出事件循环。

只有规划与写作都装配了、并且开启了周期检查时，Patchouli 才在调度器上登记它（[记忆生成](./generation.md#怎样装配)）。关掉周期检查时，规划与写作仍然各自可用。

### 开关、启停与重启

规划由 `patchouli.perception.enabled` 开启，默认关闭。它需要同时启用话题与短期进展，缺一项时装配报错，不顺带启用它们。关闭时只撤下规划入口，话题库的扫描与按位置读取、进展库的批量查询照常由各自的使魔提供（[Patchouli](./README.md#配置决定装配哪些业务)）。

游标与划分只保存在内存里，只对一次开馆有效。Patchouli 停止时清空它们，重新启动后的第一次规划按话题末位与实际已写的位置从头算，交出的任务与清空之前相同。所以不需要保存跨开馆的游标，也不需要重试队列。

处理链只有同步的存储读取与内存计算，一次规划从头到尾不让出事件循环，同时到来的两次规划依次执行。

### 必须守住的规则

- 感知只读两座库，不写进展，也不记住交出过的任务。原文、已写位置与观察条件相同时，重复规划交出同样的任务。
- 因观察时刻才结束的尾段只交付，不写进划分。
- 每轮只计入一次，接着旧划分时只读其后的原文。改动划分规则时，要核对逐轮检查与一次检查仍得到相同的范围。
- 游标与划分在一次规划的读取全部成功之后才更新。
- 感知只经局部总线向话题使魔与短期使魔取材，不持有话题库或进展库。
- 周期检查只把任务交给接纳方，自己不排队，也不记住交出过的任务；一个归属规划失败不妨碍其他归属。

### 已知限制

- 对话与导入还没有接上，周期检查只会看到经接收入口写进话题库的原文。
- 每次检查列一次归属，但各归属的扫描分别取全库交互行的上界，有增长时可能重复扫过相同的索引行；归属越多，一次检查的开销越大。
- 估算量是固定的字符规则，不是模型的分词，工具密集的轮次会更早止住。是否限制工具结果的贡献还在研究（[感知 Idea](../ideas/memory-perception.md#31-同一份原文的不同用途)）。
- 进度的批量查询为每个话题绑定一个参数，候选数受本机 SQLite 变量数上限限制。
- 积压的原文在一次规划中同步读取与计算，积压越多，这一次占住事件循环越久。

### 参考

| 概念 | 代码中的名字 |
|:---|:---|
| 原文的估算量 | `estimate_turn_tokens` |
| 划分、段、尾段 | `ProgressPlan`、`ProgressRange`、`PendingProgress`；进展写到某一位置之后保留什么，见 `ProgressPlan.remaining_after` |
| 划分一段原文 | `MemoryPerceptionEngine.plan_progress_ranges`；它还接受明确截止（只结束尾段），规划入口不使用 |
| 规划与闭馆清空 | `PerceptionFamiliar.plan_progress_tasks`、`clear` |
| 周期检查 | `PerceptionFamiliar.scan`；列出归属 `TopicStore.list_workspaces` |
| 进展生成任务 | `ProgressTask` |
| 局部路由 | 规划 `patchouli.local.perception.plan_progress_tasks`；取材 `patchouli.local.topic.list_workspaces`、`patchouli.local.topic.scan_timelines`、`patchouli.local.topic.get_interactions` 与 `patchouli.local.short_term.last_positions`；交给接纳 `patchouli.local.progress.accept` |
| 配置 | `patchouli.perception.enabled`、`progress_record_after_seconds`（默认 1800）、`progress_record_after_tokens`（默认 32768）；周期检查 `scheduler.tasks.enable_perception_scan`（默认开启）与 `perception_scan_interval_seconds`（默认 30）。都在重启后生效（[System 配置](../system/configuration.md)） |

代码：[`engines/perception/`](../../src/hivememory/engines/perception/)、[`services/perception.py`](../../src/hivememory/patchouli/services/perception.py)、[`progress_tasks.py`](../../src/hivememory/patchouli/contracts/progress_tasks.py)。测试：划分与计量见 [`tests/unit/engines/perception/`](../../tests/unit/engines/perception/)，经真实局部总线与两座库的规划与周期检查见 [`test_perception.py`](../../tests/integration/patchouli/test_perception.py)，装配与启停见 [`test_system.py`](../../tests/unit/patchouli/test_system.py)，话题库的扫描与按位置读取见 [`tests/unit/memory_library/topics/`](../../tests/unit/memory_library/topics/)。

## 拆除之前的交互接收

以下各节描述拆除之前的实现，其中的代码入口与配置项大多已经不存在。

Perception 负责把一轮已经发生的交互转化为 Patchouli 可以持续维护的短期事实：保存结构化 turn，并把它追加进话题。它不猜测用户下一步要做什么，也不直接决定某段文字应成为哪条正式记忆。话题怎样记下进展、沉淀、退役、折叠与读回前台，见[短期记忆](../architecture/short-term-memory.md)。

“感知”在这里更接近记忆管理单元，而不是第二个 Gateway。Gateway 先解释入口，Alice 先完成 run，Perception 随后观察结果。这个先后关系防止记忆系统为了整理历史而重新取得入口决策或 Agent 执行权。

## 1. 模型分层

### 1.1 内容事实：TurnRecord

一轮交互的内容真相由 `core.models.TurnRecord` 表达，只有四项：本轮结局 `outcome`、`turn_id`、产出本轮的 `ActorIdentity`（不含 session），以及以序号 0 的用户消息开头的有序 `TurnEvent` 集。事件集是唯一的内容事实：用户消息取序号 0 的事件正文，回复正文是全部助手正文按序号以空行拼接，二者都在读取时从事件得到，不在记录中另存一份。

`TurnEvent` 有用户消息、助手正文、思考、子 Agent 交回的消息与工具调用五种；一次工具调用与它的结局是同一个事件，模型产生的事件记下来自本轮第几次模型响应（`response_index`），字段与一轮的不变量见[数据模型](../architecture/data-model.md#49-交互记录turnevent-与-interactionpayload)。事件集之外不保存由它归并的动作或轨迹：同一事实存两份时，两份会各自漂移，读取方也会从不同来源得到不一致的解读。Perception 不会从一段拼接文本逆向解析工具事实。

`TurnRecord.outcome` 保存 completed/cancelled/failed（默认 completed），从 `InteractionPayload` 原样转入。中断和失败只要有输出，也沿同一提交与幂等应用链形成 block；结局不是成功知识的标志，生成转写会注明不完整。会话上下文属于 workspace，Topic 仅作为记忆材料，不反向填充 Alice 的历史。

### 1.2 感知容器：LogicalBlock

`LogicalBlock` 在 TurnRecord 外只增加感知层元数据：block id、created time 与估算 token（`total_tokens`，第 3 节）。用户消息与回复正文是从事件读取的只读属性。它是不可变模型，表明同一轮内容事实进入短期话题后的感知视图；Gateway 的入口判断（意图、改写后的查询）不进入块。

可以简写为：

```text
LogicalBlock = TurnRecord + perception metadata
```

## 2. 结构化摄入

`InteractionPayload` 是主动链路与 [Import Bus](../system/import-bus.md) 共享的协议。交互内容只以 `turn_events` 表达，其余字段是本轮结局 `outcome`、执行者使用的模型 `model_used` 与实际使用的附件引用 `used_attachments`（Import Bus 的提交为空），它们不是对事件的解析；用户消息与回复正文是从事件读取的只读属性，不保存、不序列化。载荷构造时校验一轮事件集的不变量，违反时显式失败，不修补。两条链路都由 `core.protocol.sealing` 中同一个封口函数 `seal_interaction` 组装它，交给 Patchouli 的载荷因此同形；封口只组装、不解析事件，序号 0 的用户消息事件由提交方写出（Alice 执行循环、Import Bus 服务端），执行方只交出回复正文、没有写助手正文事件时，封口在末尾补一条助手正文事件，取本轮最后一个响应序号（本轮没有响应序号时不带），一轮的响应序号因此仍全有或全无。它不重复保存本轮 Workspace 身份；两条链路在资源 owner 边界拆分 `IdentityScope`，进入提交队列时由外层 `InteractionSubmission.belong_to` 与 `from_actor` 独立携带归属和本轮发起者。

`InteractionSubmission` 不携带话题的标题与摘要：目标为 `NEW_TOPIC` 时，新话题的摘要取自载荷中这一轮的用户消息，标题与摘要都由话题自身持有。`InteractionSubmissionCodec` 当前为 v9（事件可带响应序号），只注册当前布局：缺失字段、额外字段、旧 `identity_scope` 布局及嵌套对象不能规范往返的载荷均被拒绝。队列使用 `InMemoryWorkStore`，提交快照与幂等收据只驻留于当前进程，不提供旧版本队列载荷迁移或重启恢复。

队列按 `interaction_id` 幂等：等待中或已成功的交互以相同载荷重交时复用原收据，载荷不同明确冲突。为此保留的旁路索引只存编码载荷的摘要与归属，冲突比较不需要留住整份载荷。应用失败（工作项已到终态但没有成功）的交互允许以同一标识重新提交，载荷可以不同，例如原先指定的话题已退役或被删除、提交方重新路由后再交；新提交以递增的尝试号作为工作项标识入队。这条例外只放开已经失败的交互：等待中的交互重交会被判为重复或冲突，已成功的交互不会被第二份载荷重复应用。同一轮也不会被写入两次：把 block 写入话题是应用中最后一个可能失败的步骤，应用要么失败且没有写入，要么写入并成功，因此重新提交的只会是没有写入的交互，感知一侧不另设应用记录。在写入之后加入可能失败的步骤会破坏这一点。

公开提交路由 `patchouli.public.interaction.submit` 接纳交互后等待它应用到终态或时限，返回结局：成功时带实际所在的话题（`NEW_TOPIC` 已解析），应用失败时带异常类名，到时限仍未应用完成时为 `pending`，时限为空时等到终态；调用方取消等待不撤回已接纳的交互，它照常应用。`patchouli.public.interaction.status` 把队列中的工作状态归为四种进度：`pending`、`succeeded`（附实际所在的话题，`NEW_TOPIC` 已解析为实际话题）、`failed` 与 `unknown`（旁路索引仍在、工作记录已超出终态保留窗口，接纳过但结局不再可知），未被接纳时为空。`patchouli.public.interaction.wait` 在交互仍为 `pending` 时等待到终态或超时，超时时仍报告 `pending`，队列停止时返回停止那一刻的进度。两者都先校验归属，同名交互属于另一个 Workspace 时以 `WorkspaceMismatchError` 拒绝，不把其他 Workspace 的接纳当作重复。查询只覆盖队列的进程内保留窗口，窗口外的交互视为未接纳。公开提交路由在队列容量已满或已停止时以 `InteractionAdmissionUnavailableError` 拒绝，表示这次提交没有被接管，调用方可用同一标识重试。三条路由的生产调用方都是 root API 的提交交互与为一轮确定话题，查重与续接上一轮所在的话题在那里完成（[子系统公共契约](../contracts/subsystem-contracts.md#36-交互提交进度与等待)）。

当前布局、幂等拒绝与失败后重交的回归入口为 [InteractionSubmission 测试](../../tests/unit/patchouli/control/test_interaction_submission.py)，提交并等待应用的结局、进度查询与等待见[提交服务测试](../../tests/unit/patchouli/application/test_submission_services.py)；Import Bus 经过真实队列与感知存储的身份交接、查重与新话题的标题与摘要见 [Import Bus 集成测试](../../tests/integration/system/test_import_bus_submission.py)。

交互应用成功后，Perception 才会把用户明确使用的 `(asset_id, asset_ref)` 记录为 Topic 的 `TopicAssetBinding`。上传、候选列表或 UI 选择本身不会进入 Topic 事实。由此，感知层只接收已完成身份与资源前置校验的交接输入，不拥有 `WorkspaceAssetStore` 的生命周期。

```text
InteractionPayload（构造时已校验一轮的不变量）
  -> TurnRecord(outcome, identity, turn_events)
  -> 渲染整轮材料并估算 token（engines.perception.material）
  -> LogicalBlock
  -> ShortTermMemoryStore.append_interaction：日志追加一条 interaction 记录，
     读取值的交互记录随之追加   应用到此完成
  -> 话题还没有命名：开始一次命名（话题的维护，这一轮不等它）
     -> name_topic（命名，见短期记忆第 4.7 节）
```

任务进程与 Import Bus 以同一封口函数封口，经 root API 的提交交互调用同一条公开提交路由，载荷原样提交。两者先进入同一 `InteractionSubmissionQueue`，再由 `PerceptionFamiliar.receive_interaction()` 编排 `MemoryPerceptionEngine.build_block()`（纯算法）、占用（话题正被沉淀或删除占着时排队等，等待不计入应用的时限）与 Store 写入，不存在导入专用的扁平文本主链，也不存在中间感知层。应用在写入后即完成，不命名；话题还没有命名时，感知在这次写入之后另行开始一次命名，作为话题的维护直接执行，与写进展记录一样不占用话题，同一话题同时至多一件维护，这一轮不等它。感知自己从不触发折叠：折叠只在一次性生成沉淀时、由生成任务准备请求时经本地路由 `topic.fold` 请求，感知先读话题当前的折叠记录（同一话题排在前面的沉淀在冻结之后可能已经折过），感知引擎判断要不要再折叠并写好这一次的摘要，感知把它写回话题（退役话题在日志删除之前同样写回），并交回这次生成要用的全部折叠记录（`fold`，见[短期记忆](../architecture/short-term-memory.md#44-折叠)第 4.4 节）。

结构化摄入的边界来自外部 harness 的真实事件形态：Import Bus 接收的一轮整轮记录中，用户消息由服务端写为序号 0 的事件，其后是助手正文、思考与工具调用三类事件。两种来源写出的事件同形，来源之间真实存在的差异只体现为取值：调用 HiveMemory 能力（Alice 的 MTP 指令、外部 harness 经 HiveMemory MCP 工具的检索、读取、写入与更新）带动词与作用对象，外部工具带工具名，下游不判断来源。思考、工具调用与工具返回必须以 `TurnEvent` 保留，不能为了生成一段看似完整的 transcript 而提前丢弃。

对事件集的解读只在感知层进行一次：`engines/perception/material.py` 把一轮事件渲染为感知层唯一的材料文本，记忆生成视图（[记忆生成](./generation.md#21-材料与渲染)）、用模型写的折叠摘要、写进展记录与逻辑块的 token 统计都使用它，按同一个工具结果上限得到同样的材料。入口层与封口不另行构造第二套摘要，否则历史重放、主动生成与导入归档会拥有互相漂移的事实来源。

一轮的段也由感知层从事件推出（`engines/perception/segments.py`，纯函数，输入只有一轮满足不变量的事件）。生成的记忆要能指回一轮中的具体位置：一轮常有几十上百次工具调用，只引用到轮次时同一轮产出的多条记忆全都指向同一处；直接引用事件，模型又要在几十个条目里挑。段介于二者之间，是一个决定连同其后没有正文的若干响应：

- 第一段从用户消息开始，包含第一次响应；之后每次带正文或思考正文的响应开启新的一段，其余响应并入当前段；
- 一段已有 8 次响应（`SEGMENT_MAX_RESPONSES`）时，下一次响应开启新的一段，只在响应边界上切。这个上限只截断长尾：在 1,216 轮真实 Claude Code 记录上，每段响应数 P90 为 5，不设上限时最多 18；
- 子 Agent 交回的消息没有响应序号，并入其后的段，位于末尾时并入最后一段；
- 没有响应序号的轮次（Codex，以及加入响应序号之前的记录）整轮一段。

各段的事件序号区间首尾相接，覆盖整轮。段不保存，读取时计算：切段以原始交互记录为准，生成材料只是它的一个视图；规则以后调整时，已经保存的引用（轮次标识加事件序号区间）不受影响。段只用于生成材料的标签与记忆引用，渲染函数本身不带段标签，token 统计与折叠摘要不受影响。

目标话题属于提交前的路由决定，而不是应用时重新计算的感知结果：任务进程取自 Gateway 的话题路由，Import Bus 取自为这一轮确定的话题或提交前的 `PASSIVE_MEMORY` 路由，以 `requested_topic_id` 提交（[短期记忆](../architecture/short-term-memory.md#5-一轮交互属于哪个话题)第 5 节）。目标为 `NEW_TOPIC` 时，Perception 以命名之前的样子建立话题：标题“新建话题”，摘要是这一轮的用户消息，压成一行、截到 200 字；后续轮次的路由依赖候选话题的标题与摘要，它们在这一轮写入之后由命名换成描述这个话题的（[短期记忆](../architecture/short-term-memory.md)第 4.7 节）。应用失败的交互没有写入任何话题，重新提交时按提交方这一次交来的目标话题应用。Import Bus 拥有外部会话的串行、查重与确认，Gateway 只负责入口判断，两者都不持有话题内容。

## 3. MemoryPerceptionEngine

`MemoryPerceptionEngine` 是短期记忆的摄入与折叠引擎，职责只有两项：

- `build_block`: 把 `InteractionPayload` 转化为不可变 `LogicalBlock` 并估算 token。块的 `total_tokens` 是对整轮渲染材料的估算：用户消息、助手正文、思考、能力调用的一行摘要与外部工具步骤，只有外部工具结果按 `patchouli.generation.transcript.max_result_chars` 截断，折叠阈值因此直接反映生成实际看到的材料；能力调用读回的记忆不渲染，也不计入；
- `fold`: 为一次性沉淀折叠。输入冻结的交互与感知读到的话题当前的折叠记录：最后一次折叠之后的原文的 token 严格超过 `fold_token_threshold` 时，把其中除最近 `fold_retain_recent_blocks` 轮之外的轮次交给它持有的折叠摘要写作者写摘要，返回这一次的 `TopicFold`；不超过、或都在保留的轮次里时返回 `None`。写作者只在一次性生成且提取器开着时由组合根交给引擎，没有时引擎不提供折叠。感知只在生成任务经 `topic.fold` 请求时调用它。

什么时候折叠与命名、折叠摘要的写作者（由感知引擎持有）与话题的写作者（写进展记录与命名，由感知持有），见[短期记忆](../architecture/short-term-memory.md#44-折叠)第 4.4、4.7 与 10.1 节。

引擎总是建立，感知没有关闭开关。Engine 不持有 Store / Queue 与话题的写作者，也不导入 `hivememory.patchouli.*`，可被其他 runtime 复用、可单元测试。

## 4. 当前限制

- token 统计是对整轮材料（只截断工具结果）的估算，不是模型级精确 tokenizer 预算；
- 块的 token 统计计入完整的思考、工具参数与截断后的工具结果，工具密集的轮次会更早触发按量写进展记录、按量沉淀与一次性沉淀的折叠；单个轮次没有总量上限，写进展记录与用模型写折叠摘要时的输入同样包含这些材料，输入越大越可能触及 `summary_timeout_seconds` 或超出模型窗口：进展记录这一次写不成，折叠摘要只剩代码从原文取出的部分；
- 旧文档中的 `assistant_message` fallback、扁平 `context_messages` 和 Perception 私有 `InteractionPayload` 均已退出主路径。
