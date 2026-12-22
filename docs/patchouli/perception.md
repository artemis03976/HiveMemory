---
title: Patchouli Perception
status: current
owner: patchouli
scope: structured-ingestion-and-progress-discovery
code_paths:
  - src/hivememory/engines/perception/
  - src/hivememory/patchouli/services/perception.py
  - src/hivememory/patchouli/application/interaction_submission_service.py
  - src/hivememory/core/protocol/sealing.py
  - src/hivememory/core/models/interaction.py
related_contracts:
  - docs/contracts/subsystem-contracts.md
  - docs/system/import-bus.md
related_docs:
  - docs/patchouli/README.md
  - docs/architecture/short-term-memory.md
  - docs/workspace/README.md
last_reviewed: 2026-12-22
---

# 感知：交互的材料与新增交互的发现

感知层负责解读一轮已经发生的交互：两条提交链路共用的交互载荷与封口，把事件集渲染成唯一的材料文本，切出段，估算 token，并提供折叠与写作者等算法；它还在后台发现话题新增的交互，划出要写进展的范围交给短期记忆（第 4 节）。它不猜测用户下一步要做什么，也不直接决定某段文字应成为哪条正式记忆。话题怎样记下进展、沉淀、退役、折叠与读回前台，见[短期记忆](../architecture/short-term-memory.md)。

“感知”在这里更接近记忆管理单元，而不是第二个 Gateway。Gateway 先解释入口，Alice 先完成 run，感知随后观察结果。这个先后关系防止记忆系统为了整理历史而重新取得入口决策或 Agent 执行权。

**开发线上一轮交互由话题系统接收**，以 `Interaction` 原样写进话题时间线（[Patchouli](./README.md)）。上一个基线中由感知编排的接收（建块、占用话题、写进话题日志、开始命名、写回折叠与附件绑定）已随旧的短期链路删除；交互载荷与封口、材料渲染与切段照常使用，`MemoryPerceptionEngine` 的建块与折叠保留、没有装配，划分进展范围由感知使魔使用（第 4 节）。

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

`InteractionPayload` 是主动链路与 [Import Bus](../system/import-bus.md) 共享的协议。交互内容只以 `turn_events` 表达，其余字段是本轮结局 `outcome`、执行者使用的模型 `model_used` 与实际使用的附件引用 `used_attachments`（Import Bus 的提交为空），它们不是对事件的解析；用户消息与回复正文是从事件读取的只读属性，不保存、不序列化。载荷构造时校验一轮事件集的不变量，违反时显式失败，不修补。两条链路都由 `core.protocol.sealing` 中同一个封口函数 `seal_interaction` 组装它，交给 Patchouli 的载荷因此同形；封口只组装、不解析事件，序号 0 的用户消息事件由提交方写出（Alice 执行循环、Import Bus 服务端），执行方只交出回复正文、没有写助手正文事件时，封口在末尾补一条助手正文事件，取本轮最后一个响应序号（本轮没有响应序号时不带），一轮的响应序号因此仍全有或全无。它不重复保存本轮 Workspace 身份；root API 在授权之后把载荷与这一轮的交互标识、来源会话和参与的执行者组合成一份不可变的 `Interaction`，连同本次授权得到的 `IdentityScope` 交给 Patchouli 的公开提交路由，Patchouli 在边界拆出资源归属。

提交不经过队列：公开提交路由把这份 `Interaction` 交给话题系统，按交互标识写进话题时间线，同一标识原样重交返回首次写成的结果，内容不同报告冲突；调用方怎样等待、怎样区分交接前被拒与交接后没能确认写成，见[子系统公共契约](../contracts/subsystem-contracts.md)与 [Patchouli](./README.md)。

任务进程与 Import Bus 以同一封口函数封口，经 root API 的提交交互调用同一条公开提交路由，载荷原样提交，不存在导入专用的扁平文本主链。附件的使用引用随 `Interaction` 原样写进话题时间线；上一个基线中由感知在写入之后投影的 `TopicAssetBinding`，开发线上不建立（[附件](../system/attachments.md#6-interaction-binding)）。

结构化摄入的边界来自外部 harness 的真实事件形态：Import Bus 接收的一轮整轮记录中，用户消息由服务端写为序号 0 的事件，其后是助手正文、思考与工具调用三类事件。两种来源写出的事件同形，来源之间真实存在的差异只体现为取值：调用 HiveMemory 能力（Alice 的 MTP 指令、外部 harness 经 HiveMemory MCP 工具的检索、读取、写入与更新）带动词与作用对象，外部工具带工具名，下游不判断来源。思考、工具调用与工具返回必须以 `TurnEvent` 保留，不能为了生成一段看似完整的 transcript 而提前丢弃。

对事件集的解读只在感知层进行一次：`engines/perception/material.py` 把一轮事件渲染为感知层唯一的材料文本，记忆生成视图（[记忆生成](./generation.md#21-材料与渲染)）、用模型写的折叠摘要、写进展、记忆编译器读话题与逻辑块的 token 统计都使用它，按同一个工具结果上限得到同样的材料。完整材料按事件的原顺序呈现：用户消息在它实际出现的位置，由后台唤醒引发、没有用户消息的一轮不补一行空的请求；记忆生成视图另行呈现用户消息，只取其余步骤。带轮号的一层接收轮号、结局与事件，写进展与折叠摘要共用，结局不是 completed 的一轮在轮首注明。入口层与封口不另行构造第二套摘要，否则历史重放、主动生成与导入归档会拥有互相漂移的事实来源。

一轮的段也由感知层从事件推出（`engines/perception/segments.py`，纯函数，输入只有一轮满足不变量的事件）。生成的记忆要能指回一轮中的具体位置：一轮常有几十上百次工具调用，只引用到轮次时同一轮产出的多条记忆全都指向同一处；直接引用事件，模型又要在几十个条目里挑。段介于二者之间，是一个决定连同其后没有正文的若干响应：

- 第一段从用户消息开始，包含第一次响应；之后每次带正文或思考正文的响应开启新的一段，其余响应并入当前段；
- 一段已有 8 次响应（`SEGMENT_MAX_RESPONSES`）时，下一次响应开启新的一段，只在响应边界上切。这个上限只截断长尾：在 1,216 轮真实 Claude Code 记录上，每段响应数 P90 为 5，不设上限时最多 18；
- 子 Agent 交回的消息没有响应序号，并入其后的段，位于末尾时并入最后一段；
- 没有响应序号的轮次（Codex，以及加入响应序号之前的记录）整轮一段。

各段的事件序号区间首尾相接，覆盖整轮。段不保存，读取时计算：切段以原始交互记录为准，生成材料只是它的一个视图；规则以后调整时，已经保存的引用（轮次标识加事件序号区间）不受影响。段只用于生成材料的标签与记忆引用，渲染函数本身不带段标签，token 统计与折叠摘要不受影响。

目标话题属于提交前的路由决定，而不是应用时重新计算的感知结果：任务进程取自 Gateway 的话题路由，Import Bus 取自为这一轮确定的话题或提交前的 `PASSIVE_MEMORY` 路由，以 `target_topic_id` 交来（[短期记忆](../architecture/short-term-memory.md#5-一轮交互属于哪个话题)第 5 节）。目标为 `NEW_TOPIC` 时，话题系统以命名之前的样子建立话题：标题“新建话题”，摘要是这一轮的用户消息，压成一行、截到 200 字；后续轮次的路由依赖候选话题的标题与摘要，它们在这一轮写入之后由命名换成描述这个话题的（[短期记忆](../architecture/short-term-memory.md)第 4.7 节）。Import Bus 拥有外部会话的串行与确认（重复与否以话题时间线的追加结果为准），Gateway 只负责入口判断，两者都不持有话题内容。

## 3. MemoryPerceptionEngine

`MemoryPerceptionEngine` 是短期记忆的摄入、折叠与划分引擎，职责只有三项：

- `build_block`: 把 `InteractionPayload` 转化为不可变 `LogicalBlock` 并估算 token。块的 `total_tokens` 是对整轮渲染材料的估算：用户消息、助手正文、思考、能力调用的一行摘要与外部工具步骤，只有外部工具结果按 `patchouli.generation.transcript.max_result_chars` 截断，折叠阈值因此直接反映生成实际看到的材料；能力调用读回的记忆不渲染，也不计入；
- `fold`: 为一次性沉淀折叠。输入冻结的交互与话题当前的折叠记录：最后一次折叠之后的原文的 token 严格超过 `fold_token_threshold` 时，把其中除最近 `fold_retain_recent_blocks` 轮之外的轮次交给它持有的折叠摘要写作者写摘要，返回这一次的 `TopicFold`；不超过、或都在保留的轮次里时返回 `None`。写作者只在一次性生成且提取器开着时由组合根交给引擎，没有时引擎不提供折叠。生成任务经 `topic.fold` 请求折叠，开发线上这条局部路由没有绑定；
- `plan_progress_ranges`: 按积量与停顿把一段逐轮计量划成要写进展的范围（第 4.5 节）。

什么时候折叠、折叠摘要的写作者（由感知引擎持有）与话题写作者（命名与写进展，由 Patchouli 运行时构造一次、话题命名与短期写作共用），见[短期记忆](../architecture/short-term-memory.md#44-折叠)第 4.3、4.4、4.7 与 10.1 节。

感知没有关闭开关，周期检查只在短期记忆能写时注册（第 4.4 节）；开发线上的 Patchouli 运行时为感知使魔建立一个感知引擎，只用它划分范围，不建立折叠摘要写作者。Engine 不持有 Store / Queue 与话题的写作者，也不导入 `hivememory.patchouli.*`，可被其他 runtime 复用、可单元测试。

## 4. 发现新增交互与划出进展范围

### 4.1 要解决的问题

话题时间线只负责收下交互，短期记忆只负责把指定的整轮写成一条进展。两者之间还缺一个角色：用户离开一个话题之后，谁来发现它还有没整理的轮次、决定这几轮该不该写、写成几条。评测 A 的进展写到第 8 轮，第 9、10 轮做了初步测试，停了一段时间，第 11～13 轮发现旧缓存影响了结果，决定重跑，然后用户转去做别的事，A 被换出话题池。即使用户再也不回到 A，这五轮也应当被发现，在合适的时候写成进展。

感知承担这个角色。感知**使魔**按周期观察话题时间线，记住哪些话题还有没交出去的材料；感知**引擎**是一段纯计算，只看各轮的计量就判断在哪里止住一段。使魔把划出的范围组装成任务交给短期记忆，交出之后写不写得成由短期记忆负责（[短期记忆](../architecture/short-term-memory.md#43-写进展记录)第 4.3 节）。感知只读话题，不改变话题池、不确认归属，话题接收也不等它。

### 4.2 一个例子

停顿阈值为 30 分钟，积量阈值为 32768 token。A 的第 9、10 轮相隔 5 分钟，共 7000 token；第 11 轮在停顿 55 分钟之后到达；第 11～14 轮分别是 12000、15000、9000、2000 token，相邻两轮相隔都不长。短期记忆已经写到第 8 轮。

第 14 轮刚收到时的那次检查，感知从第 9 轮往后看：第 10 轮与第 11 轮相隔 55 分钟，超过 30 分钟，第一段止于第 10 轮；从第 11 轮重新累计，到第 13 轮积到 36000，第一次超过 32768，第二段止于第 13 轮；第 14 轮之后还没有下一轮，它到检查时刻的间隔也不到 30 分钟，没有止住。感知把第 9～10 轮与第 11～13 轮两项任务一次交给短期记忆，第 14 轮留着，30 分钟之后的某次检查再看它。

### 4.3 基本概念

- **新增交互**：只有话题时间线实际追加了一轮才算。建立空话题、提前确认归属、命名、换入换出、回读与原样重交都不增加材料。
- **计量**：一轮在时间线上的位置、首次收到的时间与原文的估算 token 数。估算在话题时间线收下这一轮时算一次，存在话题索引中（[记忆存储层](./memory-library.md#16-话题时间线独立保存的交互原文)）：消息与思考取正文，工具调用取动词或工具名、目标与参数，再加完整的工具结果。它不经过生成材料的渲染，所以不随工具结果的展示上限、提示词或模型变化。
- **已安排位置**：短期记忆已经连续承担到哪一轮，由短期记忆回答（[短期记忆](../architecture/short-term-memory.md#43-写进展记录)第 4.3 节）。
- **候选**：感知已经发现、还没交给短期记忆的话题，连同它发现的末轮。
- **发现游标**：每个 Workspace 已经登记到的最后一轮交互，下一次从它之后查新增。
- **观察时刻**：一次检查开始查询之前记下的时刻，代替还没到的下一轮，用来判断末轮之后停了多久。

### 4.4 周期检查

短期记忆能写时，Patchouli 向全局维护调度器注册感知的周期检查，默认每 30 秒一次；上一轮还没结束时跳过这一周期，不叠加。周期只决定什么时候看一眼，写不写由下面的划分决定：周期检查会有空的查询，新到的交互也可能等到下一次检查才被发现，后台写进展可以接受这段延迟，话题系统因此不必为它发通知。

每次检查逐个处理建立过话题的 Workspace：

1. **登记新增**。第一次遇到一个 Workspace 时，取全部话题的概况与同一次读取的末端；之后从发现游标起取增量，这次查询只读游标之后追加的交互，开销与新增的量成正比。空话题跳过，其余话题以它当前的末轮并入候选，重复发现取较大的位置。一个 Workspace 的变化全部登记之后才推进它的游标；取不到时保留游标与候选，这个 Workspace 这次不检查，下次从原位置重查。
2. **核对已安排位置**。合并这次新增的与以前留下的候选，向短期记忆一次取得它们的已安排位置。这次没有新增也要复查：等停顿的尾段要靠观察时刻向后推移才能止住。取不到时这次不检查这个 Workspace 的任何话题，不把未知的进度当作 0。
3. **划分**。已安排位置等于候选的末轮时，没有要检查的材料，话题移出候选；超过末轮时，短期库与话题时间线对不上，记下这一点，不改写任何一侧，留待下次；否则取已安排位置之后到末轮的计量交给引擎划分。
4. **提交**。引擎划出范围时，把这次划出的各段按位置排成一批，一次交给短期记忆。

候选只在一次检查返回之后才移出，游标只在登记之后才推进，所以检查在任何一步被取消（例如关闭时）都不留下需要收拾的状态。

| 这一次的结果 | 感知怎样处理 |
|---|---|
| 没有划出范围、取不到计量，或提交因为暂停之外的原因被拒绝 | 话题留在候选中，下次按短期记忆实际的已安排位置重新核对 |
| 提交因为这个话题已经停止自动尝试而被拒绝 | 话题移出候选。暂停持续到本次运行结束；之后再发现新增时重新登记，提交仍被拒绝，再次移出 |
| 整批接纳，还有没止住的尾段 | 话题留在候选中，下次从已安排位置之后接续 |
| 整批接纳，覆盖到候选的末轮 | 话题移出候选，不等写成；以后发现新增时重新登记 |

接纳没有结果不明的情况：提交在本次检查中直接执行，返回之前要么整批登记，要么什么都没留下。已经接纳的范围不会重复交出。

**重启之后**。游标与候选都只在内存中。重启后的第一次检查取全部概况，按短期库末条与话题时间线重新找出缺口，不需要读原文或进展的正文；离线期间到达的交互、上次没写成又没有任务接续的轮次，都回到检查范围。

### 4.5 划分规则

引擎拿到一段从已安排位置之后起、位置连续的计量，末轮就是这次确认的时间线末轮，加上观察时刻与两个阈值。它按位置逐轮完整计入这一轮的估算量，再看这一轮之后是否止住：

1. **积量**：累计首次超过积量阈值时，这一段止于这一轮。超长的一轮整轮属于一段，不在轮内切开。
2. **停顿**：与下一轮首次收到的时间相隔超过停顿阈值时，这一段止于这一轮；末轮用观察时刻代替下一轮。时间差为负（时钟回拨）时不算停顿，也不改变轮次的先后。
3. **明确截止**：只有 Lab 回放要求把样本尾段整理完时才给出，它只能是末轮，只结束尾段，不改变此前已经形成的边界。

两个阈值都取严格大于，恰好相等不算。几个条件落在同一轮时只交回一段，用来解释边界的原因按上面的顺序取第一个成立的。止住之后从下一轮重新累计。没有止住的尾段不交回，话题仍是候选。

引擎不读库、不取当前时间，也不保留上一次的状态，所以划分只取决于这几项输入：同样的交互，一轮一轮到达时逐次检查与积压之后一次检查得到同样的范围，写作的模型、输入窗口、已有进展的长度与工具结果的展示上限都不参与。已经交出的范围不会因为时钟回拨、阈值修改或后来追加的交互重新划分；关闭时也不为尾段补写。

**Lab 回放用同一套规则**。Lab 的短期回放（`plan` 列出范围，`write` 按范围写）在导出的话题样本上调用同一个引擎，用块的写入时间代替首次收到的时间，按话题索引相同的规则计量。样本结束只说明没有更多记录，不说明之后停了多久，所以默认观察时刻取末轮的时间，没止住的尾段列为余段；给出 `--force-tail` 时才把末轮当作明确截止。回放不写线上的话题库与短期库。

### 4.6 参考

| 概念 | 代码 |
|:---|:---|
| 感知使魔、周期检查与单题检查 | `PerceptionFamiliar.scan`、`check_topics`（`src/hivememory/patchouli/services/perception.py`），由 `PatchouliRuntime` 装配，`PatchouliSystem.start` 在短期可写、给了调度器并且开启扫描时以 `patchouli.perception_scan` 注册 |
| 划分 | `MemoryPerceptionEngine.plan_progress_ranges(measures, *, observed_at, after_seconds, after_tokens, force_through=None)`，交回 `ProgressRange`（`first_position`、`last_position`、`reason` 为 `volume_threshold`、`idle_timeout` 或 `explicit`、`tokens`；`engines/perception/models.py`） |
| 计量 | `InteractionMeasure`（`position`、`received_at`、`estimated_tokens`；`core/models/topic.py`），估算函数 `estimate_turn_tokens`（`core/models/interaction.py`）；经 `read_topic_interactions(bus, ranges, *, belong_to, view="measure")` 读取 |
| 发现 | 局部路由 `topic.list_workspaces`、`topic.list_overviews`（范围 `all` 与 `changed`） |
| 任务与提交 | `ProgressTask`；局部路由 `short_term.get_scheduled_until`、`short_term.submit_progress_tasks` |
| 阈值与周期 | `patchouli.perception.progress_record_after_seconds`（默认 1800，重启生效）、`progress_record_after_tokens`（默认 8192，随附配置 32768，从下一次检查生效）；`scheduler.tasks.enable_perception_scan`（默认开）、`perception_scan_interval_seconds`（默认 30） |
| 日志原因码 | `perception_workspaces_unavailable`、`perception_changes_unavailable`、`progress_schedule_unavailable`、`progress_measure_unavailable`、`progress_tasks_rejected`、`progress_timeline_mismatch` |
| Lab 回放 | `src/hivememory_lab/replay/short_term.py`（`plan`、`write`，`--force-tail`） |
| 测试 | [感知使魔](../../tests/unit/patchouli/services/test_perception.py)、[划分规则](../../tests/unit/engines/perception/test_memory_perception_engine.py)、[计量](../../tests/unit/core/models/test_interaction.py)、[短期写作集成测试](../../tests/integration/patchouli/test_short_term_writing.py)、[Lab 回放](../../tests/integration/hivememory_lab/replay/test_short_term.py) |

## 5. 当前限制

- token 统计是对整轮材料（只截断工具结果）的估算，不是模型级精确 tokenizer 预算；
- 块的 token 统计计入完整的思考、工具参数与截断后的工具结果，上一个基线中工具密集的轮次会更早触发按量写进展记录、按量沉淀与一次性沉淀的折叠；单个轮次没有总量上限，写进展与用模型写折叠摘要时的输入同样包含这些材料，输入越大越可能触及 `summary_timeout_seconds` 或超出模型窗口：这一条进展写不成、缺口留着，折叠摘要只剩代码从原文取出的部分；
- 划分进展范围的计量与块的 token 统计口径不同：前者按原文计，工具结果整段计入，不受展示上限影响，所以工具密集的轮次更早止住一段，而写作时模型看到的材料按展示上限截断；
- 周期检查每次都要列出建立过话题的 Workspace，任何一个的话题目录核对不了归属时这次整体失败，所有 Workspace 都不检查（[话题库首次建库失败后留下打不开的目录](../todo/topic-store-atomic-first-build.md)）；
- 旧文档中的 `assistant_message` fallback、扁平 `context_messages` 和 Perception 私有 `InteractionPayload` 均已退出主路径。
