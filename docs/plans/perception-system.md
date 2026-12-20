---
title: 新感知系统的建立
status: active
owner: patchouli
scope: perception-system
code_paths:
  - src/hivememory/core/models/interaction.py
  - src/hivememory/core/models/topic.py
  - src/hivememory/utils/token_estimator.py
  - src/hivememory/patchouli/system.py
  - src/hivememory/components/scheduler/async_scheduler.py
  - src/hivememory/config/runtime.py
  - src/hivememory/config/patchouli.py
  - src/hivememory/system/running_config.py
  - src/hivememory/patchouli/topics/
  - src/hivememory/patchouli/services/topics.py
  - src/hivememory/patchouli/application/topic_management_service.py
  - src/hivememory/patchouli/contracts/local_routes.py
  - scripts/typecheck_bus_routes.py
  - src/hivememory/patchouli/runtime/core.py
  - src/hivememory/patchouli/runtime/route_bindings.py
  - src/hivememory/memory_library/topics/index.py
  - src/hivememory/memory_library/topics/store.py
  - src/hivememory/engines/perception/
  - src/hivememory/patchouli/services/short_term.py
  - src/hivememory/patchouli/short_term/runtime.py
  - src/hivememory/memory_library/short_term/store.py
  - src/hivememory/memory_library/short_term/sqlite_storage.py
  - src/hivememory_lab/replay/short_term.py
updates:
  - README.md
  - docs/PROJECT.md
  - docs/architecture/overview.md
  - docs/architecture/short-term-memory.md
  - docs/patchouli/README.md
  - docs/patchouli/perception.md
  - docs/patchouli/memory-library.md
  - docs/components/runtime-and-bus.md
  - docs/system/configuration.md
  - docs/help/setup.md
  - docs/evaluation/memory-evaluation.md
last_reviewed: 2026-12-19
---

# 新感知系统的建立

## 1. 用户离开话题后，谁来发起下一次写作

评测 A 的进展写到第 8 轮。第 9、10 轮做了初步测试，停了一段时间，第 11～13 轮发现旧缓存影响了结果，决定重跑。用户随后转去处理别的工作，A 被换出话题池。即使用户再也不回到 A，系统也应该能发现这五轮材料，在合适的时机发起进展写作。

**感知新增交互，并驱动记忆加工。** 本次只面向短期记忆。感知使魔主动观察话题时间线，感知引擎判断是否触发、如何划批，使魔把划分结果组装成进展生成任务，提交给短期记忆系统。短期记忆接纳任务后自行取材、写作和保存进展。感知作为 Patchouli 内的一套机制，由使魔和引擎共同承担，不单独建立运行时。

本次交付止于进展写入独立短期库。可以通过库中条目和原文依据验证结果。话题归属、话题池、前台读取与外部协议保持原有职责。中期沉淀、通用工作队列改造、任务跨重启持久化、轮内切分和工具结果筛选均不在本次范围。线上只有周期检查发起加工，明确要求整理到指定轮次、运行期间对暂停话题的明确重试也不在本次范围。设计依据见[感知的职责](../ideas/memory-write-side.md#11-感知的职责)与[材料处理的客观性与确定性](../VISION.md#51-设计原则)。

## 2. 现在缺少哪一段

2026-12-19 按当前分支 `f44a560a` 核对，代码基线为 PR #292。合并目标 `dev/memory-redesign` 上的 PR #293 已由本分支的 `f0b66a80` 回退。话题时间线与独立短期库已经具备，下面的缺口可在同一个 PR 中从交互接收到进展落库独立验证。

[话题系统](../patchouli/README.md#35-读取话题概况增量与按位置回读)已经能列出话题库、发现池外增长的话题、按固定位置回读原文。[短期记忆](../patchouli/README.md#36-短期记忆按范围写进展)也能按指定范围写出一条进展。当前需要调用方直接指定首末轮，等待 [ShortTermFamiliar 写成条目](../../src/hivememory/patchouli/services/short_term.py)。没有调用方持续发现新增材料、确定范围并提交生成任务。

一次检查可能划出多段。[短期运行时](../../src/hivememory/patchouli/short_term/runtime.py)目前在同题已有写作时以 `short_term_busy` 拒绝下一次请求。若由感知逐条等待写成，一次慢调用就会拖住其他话题的检查。短期记忆需要能先接下整批工作，等前一条进展可读时再开始下一条。

在这两端之间，感知需要的是能用来判断边界的逐轮信息。一次增量查询只给出 A 当前到了第 13 轮，从末轮看不出第 10、11 轮之间曾经停顿。[交互索引](../../src/hivememory/memory_library/topics/index.py)已有逐轮位置和首次接收时间，缺少原文估算量。[按范围回读](../../src/hivememory/memory_library/topics/store.py)还会逐条加载原文。

还有一类缺口发生在两次检查之间。假设感知发现第 9～10 轮时还不够写一条进展。若 A 此后一直没有新增交互，增量查询就不会再返回 A。要在停顿后重新检查这两轮，感知必须记得 A 还有材料尚未交付。

现有的 [`advance_reason`](../../src/hivememory/engines/perception/models.py) 根据话题当前的空闲时长和全部未整理交互的积量返回一个原因。假如第 11 轮在停顿 55 分钟后刚刚到达，三轮合计也没有超过空间阈值，只看当前状态就会漏掉第 10 轮后的停顿。集中处理积压时，一次检查还可能遇到多处这样的边界。

目前只有 [Lab 短期回放](../../src/hivememory_lab/replay/short_term.py)在使用这条判断。[Patchouli 启动](../../src/hivememory/patchouli/system.py)会开启话题运行时、按配置打开短期库并挂载路由，尚未注册感知检查。现有维护任务注册方法会访问未装配的中期能力，不能整体启用。

## 3. 从新增交互到生成任务

### 3.1 感知使魔主动发现新增材料

`PerceptionFamiliar` 经 Patchouli 局部总线读取话题事实。只有时间线实际追加了交互才算新增。建立空话题、提前确认归属、命名、换入换出、回读和原样重交都不增加材料。话题接收不等待感知或短期写作。

#### 周期性主动拉取（默认实现）

短期可写且启用扫描时，Patchouli 向 System 持有的[全局维护调度器](../components/runtime-and-bus.md#2-globalmaintenancescheduler)注册一个 `patchouli.perception_scan` 回调。沿用[调度配置](../../src/hivememory/config/runtime.py)中的 `scheduler.tasks.enable_perception_scan` 和 `scheduler.tasks.perception_scan_interval_seconds`。扫描开关默认开启，**短期记忆默认关闭**。首次检查在首个调度周期到期时执行，默认每 30 秒一次。上一轮尚未结束时跳过本次调度，不叠加检查。

**调度周期决定何时唤醒使魔，感知引擎决定是否生成任务。** 周期性拉取会有空闲查询，也可能让新增材料等到下一次检查才被发现。后台写进展可以接受这段延迟，话题系统无需为此发布通知或维护等待中的读者。

#### 脏数据追踪

**脏数据是感知已经发现、尚未交给短期记忆承担加工责任的交互。** 短期记忆确认接纳任务后，任务覆盖的材料就可以从感知的检查范围中移除。写作是否完成由短期记忆掌握。

只有 `PerceptionFamiliar` 维护以下两份内存映射。话题系统和短期记忆都不保存脏话题名单，感知引擎也不持有跨次检查的状态。

| 状态 | 键 | 值与用途 |
|---|---|---|
| 发现游标 `cursor` | Workspace | 已登记的最后一条交互标识，供下次查询该库的增量。尚未核对的库没有这一项，核对过的空库末端为 `None` |
| 脏话题集合 `dirty_topics` | Workspace、话题标识 | 该话题已发现的最大轮次位置。留在集合中表示仍需检查，无须另设脏标记 |

周期检查通过 `topic.list_workspaces` 找到话题库，按库处理。

1. **登记变化。** 首次发现一个库时，用 `topic.list_overviews` 的 `all` 取得全部概况及同一次查询的末端。之后从游标用 `changed` 接续，这次查询只按原始文件偏移读取游标之后的交互，开销与新增量成正比，不随历史增长。跳过空话题，将非空话题的末轮并入脏话题集合，重复发现取较大位置。全部登记后才推进该库游标。拉取失败时保留原游标与候选，下次从原位置重查，不能据此认定话题仍在停顿。
2. **核对已安排位置。** 合并本轮新增和此前留下的话题，每个话题只检查一次。即使查询成功但增量为空，也要复查余段。感知经局部总线向短期使魔批量取得这些话题的已安排位置。
3. **取得待检查范围。** 已安排位置等于已发现末轮时，移除该话题。尚未追上时，只检查从已安排位置的下一轮到已发现末轮的材料。核对失败时保留候选，不能把未知进度当成 0。单个话题尚未交付的材料由集合保留，无须让整个库的发现游标等待写作。

查询库清单失败时保留已有状态，等待下次检查。单库拉取失败时跳过该库的停顿判断，其他库继续，失败的库沿用原游标。话题库只追加，游标只在本次运行中，起点交互不会消失。`changed` 即使报告起点不存在，也按拉取失败记录，不另行重建该库候选。进度查询失败只影响相应查询覆盖的话题，单题取材或提交失败不阻止其他话题。取消向上传播。

**已安排位置 `scheduled_until`** 表示短期记忆已经连续承担到哪一轮。只要还有已接纳且未完成的任务，就取最后一项的末轮，等待重试的任务也算在内。否则取[短期库](../../src/hivememory/memory_library/short_term/store.py)最后一条进展的末轮，尚无进展则为 0。短期使魔按需推导这个位置，双方都不另存副本。

例如，上次发现 A 到了第 10 轮，这次只新发现第 11～13 轮。若短期只写到第 8 轮且没有在途任务，仍需检查第 9～13 轮。若短期已接纳第 9～10 轮的任务，即使尚未写成，也从第 11 轮开始检查。

**重启或重新启用后重新核对。** 两份映射都不落盘。按话题概况与短期记忆仍承担的范围重新找出缺口，无须读取交互原文或全部进展正文。尚未写成且没有任务接续的材料会重新进入检查范围。

#### 交给感知引擎的材料

话题系统按指定范围提供每轮的位置、首次接收时间和估算 token 数（`position`、`received_at`、`estimated_tokens`）。三个值组成不可变的 `InteractionMeasure`，由话题读取、感知引擎和 Lab 共用。累计量只对每轮的估算值求和。

计量函数和 `TurnEvent` 放在同一层。按事件顺序直接拼接以下内容，每轮只调用一次 [`estimate_tokens`](../../src/hivememory/utils/token_estimator.py)。

- 消息与思考取正文。结构化工具调用取动词或工具名、按原序排列的目标、紧凑 JSON 参数（对象键排序、数组保序、非 ASCII 字符不转义）。已有结构化调用时不再计调用原文，无法解析时取调用原文。
- 两种调用都计入实际保存的完整结果。缺失的部分不补占位，不计标识、时间、角色标签、提示词和模型调用用量。

在 `TopicIndex.add` 写交互行时生成估算值，正常追加、补索引和从原文重建共用此处。它随交互行和索引进度一同提交，原样重交不重复计入。正常读取计量只访问索引。调整触发阈值只需重新比较，计量算法或估算器的结果发生变化时按[索引迁移规则](#52-数据兼容与风险)重建。

每次检查按范围重读这些轻量信息，允许等待停顿的余段被再次计算。感知不缓存逐轮材料、末轮接收时间、已计量位置、累计 token 数或下一次检查时刻。

#### 其他唤醒方式（参考方案）

以下方案均不纳入本次实施。唤醒方式可以改变检查时机，后续仍使用同一套发现、触发判断、划批和任务提交流程。

| 方案 | 适用场景与代价 |
|---|---|
| 追加通知配合周期检查 | 需要更快发现新增交互时，追加成功后只发出唤醒信号，连续通知可以合并。感知仍按游标拉取，漏掉通知由周期检查补上。交互提交不能等待订阅者完成检查。 |
| 等待时间线增长（长轮询） | 读者从已知末端请求增量，有变化立即返回，无变化时等待。能减少空闲查询，需要处理查询与进入等待之间的追加、取消和关闭，等待期间不能占用话题工作线程。 |
| 按最近到期时刻唤醒 | 根据各余段的末轮接收时间和停顿阈值安排下一次检查。期间有新交互时重新计算。可与追加通知或长轮询配合，减少定期复查，需要支持动态调整唤醒时刻。 |

### 3.2 感知引擎判断是否触发

**线上只按材料积量和停顿自然触发。** 明确截止只用于 Lab 回放把样本尾段整理完。两者共用 [`MemoryPerceptionEngine`](../../src/hivememory/engines/perception/memory_perception_engine.py) 的一个纯计算入口 `plan_progress_ranges`。引擎逐轮判断边界，直接返回零至多个首尾都包含的整轮范围。返回空序列表示本次不生成任务，无须先对整个话题做一次是否触发的判断。

| 调用 | 交给引擎的材料 | 如何处理末尾 |
|---|---|---|
| 感知的周期检查 | 从已安排位置的下一轮到本次观察确认的末轮 | 只按自然条件划分，未触发的余段继续等待 |
| Lab 回放指定 `--force-tail` | 从已整理位置的下一轮到样本末轮 | 保留此前自然形成的边界，余段止于样本末轮 |

**观察时刻与时间线末端成对使用。** 使魔在查询话题概况前记录 Unix 秒 `observed_at`，同时取本次使用的两个阈值。查询成功后，以这次确认的末轮为上限取材。成功的 `changed` 没有返回某个脏话题时，也确认了该题自游标以来没有新增。查询、取材和排队花掉的时间都不计入本次停顿。

周期检查对每个待检查话题执行同一段单题检查：核对已安排位置、取计量、划批、组装任务并提交。它是使魔的方法，不单独挂局部路由。

### 3.3 感知引擎划分加工范围

引擎的输入为连续的逐轮计量信息、观察时刻、[时间与空间阈值](../../src/hivememory/config/patchouli.py)（`progress_record_after_seconds`、`progress_record_after_tokens`）和可选的明确截止位置 `force_through`。所给材料的末轮就是本次观察确认的末轮，`force_through` 只由 Lab 的 `--force-tail` 传入，等于样本末轮。按话题内位置递增处理，位置有缺口或材料没有按约定止于截止位置时拒绝划分。引擎不读库、不取当前时间，也不保留跨次调用的扫描状态。

一次遍历只需记住本段起点和累计量。每读到一轮，完整计入该轮的估算量，再判断这一轮之后是否形成边界。

1. **空间。** 累计量首次超过阈值时，本段包含这轮。单轮再长也不在轮内切开。
2. **时间。** 有下一轮时，用下一轮与当前轮的首次接收时间之差判断停顿。到达所给材料的末轮时，才用观察时刻减去该轮接收时间。时间回拨不产生停顿，也不改变轮次顺序。
3. **明确截止。** 到达指定位置时，即使积量和停顿都不足，也在该轮结束本段。

两个自然阈值都取严格大于，恰好相等时该条件不触发。任一条件成立就交回一个范围，多个条件落在同一位置也只交回一次。给 Lab 解释边界时按上述顺序取第一个成立的原因，先看积量，再看停顿，最后才算明确补齐。从下一轮重新累计。没有形成边界的尾段不返回，周期检查仍保留该话题。明确截止只结束尾段，不改变此前已经形成的边界。

给定相同的交互序列、观察条件和阈值，逐轮检查与集中处理积压应得到相同的范围。已经接纳的边界不会因时钟回拨、阈值变更或后来追加的交互重新划分。写作模型、输入窗口、已有进展长度和工具结果的展示上限均不参与划分。系统关闭也不自动补齐尾段。

#### Lab 回放与线上共用划分规则

当前 [Lab 短期回放](../../src/hivememory_lab/replay/short_term.py) 先按生成视图估算每轮材料，逐轮调用 `advance_reason`，并用无限长的停顿补齐样本末尾。样本结束只能说明没有更多记录，无法证明此后停顿了多久。

- **共用输入与算法。** 保持 `topics` 导出格式。按样本中的轮次顺序，用块的写入时间 `created_at` 模拟首次接收时间，按话题索引相同的原文规则逐轮计量。`plan` 与 `write` 均先调用同一引擎取得范围，回放端不再单独判断触发。
- **区分自然结束和明确截止。** 默认观察时刻取样本末轮的接收时间，末轮仍可因积量形成边界。两个命令都提供 `--force-tail`，显式指定时才要求整理到样本末轮。输出列出划分范围、估算量和未划出的余段，区分明确补齐与自然停顿。将选项记入 `write` 的运行记录，避免不同截止条件混用同一份续跑结果。
- **按已划范围写作。** `plan` 只列出结果，不调用模型。`write` 按顺序用此前已写成的进展与本段原文写作，某段失败时记录失败并停止该话题的后续写作，不把失败段并入下一段。回放不写入线上话题库和短期库。

回放保留 `first_turn`、`last_turn`、`covered_tokens` 和按 `reason` 的统计。原因直接取引擎划出该范围时的判断（`volume_threshold`、`idle_timeout`、`explicit`），不进入生成任务。用样本观察时刻与未划范围代替模拟写入时刻 `at` 和 `after_last_turn`。旧结果保留供查阅，新旧口径不能续写到同一份结果中。

### 3.4 感知使魔组装任务并交给短期记忆

#### 一次划批，一次提交

`PerceptionFamiliar` 把引擎返回的每个整轮范围组装成一项不可变的 `ProgressTask`。每项只包含 Workspace 归属 `belong_to`、话题标识 `topic_id`、首轮 `first_position` 和末轮 `last_position`。范围在划定时冻结。任务不携带触发原因、交互原文或历史进展。

引擎没有划出范围时不提交。否则，使魔将同一 Workspace、同一话题、本次划出的所有任务按位置排列，经 Patchouli 局部总线一次提交给短期记忆。例如评测 A 划出第 9～10 轮和第 11～13 轮，就提交两项任务。第 14 轮尚未形成边界，留在感知的检查范围内。

感知通过 `get_scheduled_until` 批量取得已安排位置，通过 `submit_progress_tasks` 提交一个话题的有序任务序列，等到确认接纳即可返回。两项能力由短期使魔提供。`ShortTermFamiliar.write_progress_entry(task)` 只由短期消费者调用。

#### 短期记忆整批接纳，逐项写成

**一次提交要么全部接纳，要么一项都不接纳。** 一批只包含一个话题的一次划批结果。各话题单独提交，互不影响。短期使魔在接纳时做最终核对。

1. 整批非空，归属与话题一致。每段首末轮均为正数，首轮不大于末轮。相邻两段首尾相接，不能重叠、跳轮或倒序。
2. 重新核对短期当前的已安排位置。首项必须从该位置的下一轮开始。感知读到的位置只用来划批，接纳以短期此刻的状态为准。
3. 全部通过后才让整批任务可供执行，已安排位置一次推进到末项的末轮。任何一项不合法、接续冲突或短期无法接纳时，本次提交不留下任何任务，也不改变已有安排。

接纳不按话题串行。周期检查是唯一的提交方，调度器不让它重入，一次检查对每个话题至多提交一次，同一话题上不会有两笔接纳交错。已有队尾时直接核对，否则读取库中末轮。读库之后再检查关闭与暂停状态，此后的核对、登记整批和唤醒消费者之间不等待，取消只会落在登记之前，不留下半批。接纳不取原文、不调用模型、不等待任务完成。消费者只有在提交确认后才移除队首，因此队尾从内存转回库中末轮时，已安排位置不会倒退。

接纳成功表示本次运行中短期记忆已承担整批任务。每一项仍独立写成并提交进展。第一项成功、第二项失败时，保留第一条已写成的进展，第二项按原范围恢复。后续交互不能改变已接纳的范围。整批接纳不承诺跨重启保存任务，重启时按[脏数据追踪](#脏数据追踪)重新核对。

**周期检查按接纳结果更新脏话题集合。** 划出范围本身不改变集合，已接纳的范围不重复派发。

| 本次检查的结果 | 感知如何处理 |
|---|---|
| 未划出范围、读取交互索引失败，或整批因暂停以外的原因被拒绝 | 保留话题，下一次按短期实际已安排位置重新核对 |
| 整批因该话题已暂停被拒绝（`progress_paused`） | 移除话题。暂停持续到本次运行结束，期间发现新交互时重新登记，提交仍会被拒绝并再次移除。重启后按实际缺口重新找回 |
| 整批接纳，仍有未划批的余段或新发现的交互 | 保留已发现末轮，下次从已安排位置之后接续 |
| 整批接纳，已覆盖集合中的末轮 | 移除话题，无须等待生成完成。以后发现新交互时重新登记 |

提交没有"结果不明"这一种结局。本地总线在检查自己的任务中直接执行接纳，返回之前要么已经登记整批，要么什么都没有留下。检查只会在关闭时被取消，这时两份映射随本次运行丢弃，重启后按[脏数据追踪](#脏数据追踪)重新核对。

感知只提交到本次确认的末轮，已安排位置不会超过话题已收下的轮次。若短期的已安排位置超过本次确认的末轮，说明短期库与话题时间线不一致，报告 `progress_timeline_mismatch`，保留候选，不改写任何一侧的数据。

## 4. 短期记忆生成队列

**按批接纳，按话题保持顺序，按单条进展执行和恢复。** 评测 A 的第 9～10 轮写成后，第 11～13 轮才能把它作为已有进展读到。若第一项需要等待重试，A 的后项必须等，另一个话题 B 可以先写。感知在整批接纳后就能继续检查其他话题。

### 4.1 短期使魔与运行时的分工

| 环节 | `ShortTermFamiliar` 负责业务判断与执行 | `ShortTermRuntime` 提供运行环境 |
|---|---|---|
| 查询进度 | `get_scheduled_until` 结合待办末轮和短期库末条，给出每个话题已连续安排到的位置 | 提供该话题的待办末轮，队列为空时明确表示没有待办 |
| 接纳任务 | `submit_progress_tasks` 核对整批归属、连续性和接续位置 | 登记通过核对的原任务，唤醒消费者。关闭或该话题已暂停接纳时拒绝整批 |
| 写成一项 | `write_progress_entry(task)` 核对依据、取材、生成、提交，确认本项已经写成 | 选择可执行的队首，调用使魔的写作方法，成功后才移除该项 |
| 失败恢复 | 判断失败环节及能否重试 | 保留队首、记录失败次数与重试时刻，按时唤醒。停止自动尝试后保留到关闭 |

使魔持有短期运行时，通过它使用短期库和队列。装配时将同一使魔的单项写作方法交给消费者。运行时管理短期库与消费者的启停，不持有话题总线、写作者或提示词配置，也不构造任务或解释触发原因。感知只经局部总线查询进度、提交任务，无须查看队列内部状态。

查询进度时，短期使魔先取有待办的话题队尾，其余话题交给 `ShortTermMemoryStore` 和 `ShortTermStoragePort` 批量查末轮。`SQLiteShortTermStorage` 按 Workspace、话题和最大条目编号只投影 `last_position`，不加载正文、不另建进度表。批量结果只用于选材，冲突仍由接纳时的最终核对裁决。

### 4.2 同题依次写成，跨题轮转

每个实例只有一个短期写作消费者，一次执行一项。运行时按 `(Workspace, topic_id)` 保存待办。每个话题只需一个按序存放 `ProgressTask` 的双端队列、队首失败次数和下次重试时刻。失败次数大于零且没有下次重试时刻表示已暂停。接纳后无须另存批次。任务执行和等待恢复期间都留在队首，新批次只要接续成立且该题仍允许接纳，就能追加到队尾。队尾给出已安排位置，队列写空后移除该话题，改由短期库末条给出位置。

每次从一个可执行话题取队首尝试一次，然后轮到下一个可执行话题。跳过正在等待重试或已暂停的话题。假设 A、B、C 依次就绪，分别有三项、一项、两项工作，全部成功时依次执行 `A1 → B1 → C1 → A2 → C2 → A3`。这样，新工作无须等另一个话题的历史积压全部写完。跨话题不维护全局接纳序号。

没有可执行项时，消费者等待一次唤醒。存在延迟重试时，以最近的到期时刻限制等待时间。新任务和关闭都能提前唤醒它。醒来后重新选择可执行的队首，等待期间不占用写作名额，也不依赖感知的扫描周期。

消费者只在关闭取消它时退出。写作中传出的取消，如果消费者本身没有被取消，就来自写作所等待的依赖，按这一项的意外程序错误处理，不让消费者退出。消费者不在关闭中却结束（循环本身的程序错误）时，运行时记下错误日志（`short_term_consumer_stopped`），此后的查询进度与接纳都以 `consumer_stopped` 拒绝，不把任务排进没有人执行的队列，也不自动重启，重启后由感知找回缺口。

### 4.3 写作、失败与恢复

轮到某项时，使魔读取此前已写成的进展，经 `topic.read_interactions` 按冻结范围回读原文。沿用[当前写作入口](../../src/hivememory/patchouli/services/short_term.py)对上一条末轮交互标识与末事件序号的核对，核对用的上一轮不进入本次新增材料。以读到的末条为依据提交进展，确认写成后才能让同题下一项接续。

| 队首的结果 | 处理 |
|---|---|
| 写成 | 移除首项，清零该项的失败次数和等待时间 |
| 模型超时、可重试的提供方错误、回复无法解析或正文为空、取材读取失败、确认未写入的存储故障 | 首次失败后等 30 秒，第二次失败后等 5 分钟，第三次失败后停止自动尝试。延迟按单调时钟计算 |
| 输入超窗、材料缺失、接续依据冲突、意外程序错误或不是冲着消费者来的取消 | 记录失败环节与原因，保留原任务，直接停止自动尝试 |
| 提交结果仍不明（写入报告不明、回读本身失败） | 暂停该题。重启后已安排位置取自短期库末条：写成了就不再提交这一段，没写成就从末条之后重新提交 |

排队写作由队列统一安排延迟重试。进展写作沿用[写作者](../../src/hivememory/engines/perception/topic_writer.py)的共享模型服务、时限、渲染与解析，每次尝试最多调用一次模型。保留话题命名的调用级重试。使魔按失败环节分类，先排除 `ModelContextWindowExceededError` 再处理提供方错误，不把通用的参数错误当成模型返回空正文。

提交先沿用[短期库按编号回读](../../src/hivememory/memory_library/short_term/store.py)的判断。回读确认同一条目即成功，确认没有该条才按未写入处理，回读本身失败与取材读取失败分开。再试时末条仍停在任务起点前一轮且依据一致，或从第 1 轮开始且尚无条目时，允许重新写作；其他情况按冲突暂停。同一次运行中只有确认没有写下的提交会再试，不会遇到末条恰好就是这一项的情形；写成与否不明的一项停到重启，由已安排位置决定是否重新提交。存储层对编号和接续位置的事务校验继续生效。

**停止自动尝试只阻塞该话题，直到本次运行结束。** 保留失败首项和后续任务，继续回答已安排位置，以 `progress_paused` 拒绝该话题的新批次，感知据此把它移出脏话题集合。重启后待办清空，感知按短期库末条重新找回缺口并提交，相当于一次重试。持续性的故障（例如模型配置错误）每次重启后至多再走一遍上表的尝试。

### 4.4 启停与恢复边界

沿用[短期独立启停与拒绝行为](../patchouli/README.md#36-短期记忆按范围写进展)。Patchouli 运行时在构造时装配短期使魔与感知使魔；`PatchouliSystem.start` 协调启动顺序：开话题运行时、开短期库，短期可写时启动消费者，再按开库结果绑定并挂载局部路由，最后注册扫描。短期运行时自己保证消费者只启动一次、只在库已打开且没有开始关闭时启动；路由绑定只选择可用或拒绝的处理函数并完成绑定，不构造使魔、不启动任务。只注册感知检查，不连带启用中期维护、模型卸载或向量库。话题接收和命名沿用自身的启用条件。

| 实例条件 | 进展写作和感知 |
|---|---|
| 短期停用、开库失败或缺少写作者 | 不启动消费者、不注册扫描。相关局部入口按此顺序以 `ResourceUnavailableError` 拒绝，原因分别为 `short_term_disabled`、`short_term_storage_unavailable`、`short_term_writer_unavailable` |
| 短期可写，未提供调度器或关闭扫描 | 启动消费者，不注册扫描。没有自动发现，也就不产生新任务 |
| 短期可写，提供调度器且开启扫描 | 注册周期检查。首次检查覆盖离线期间及启动前积压的全部话题 |

任务接纳后，提交方离开不撤回任务。System 关闭时先停[全局维护调度器](../components/runtime-and-bus.md#23-启停与-drain)，之后才停 Patchouli。调度器在 `shutdown_wait_seconds` 内等在途检查结束，超时就取消它。因此检查在任一 `await` 处被取消都必须安全：接纳读库之后不再等待，取消只会落在登记之前，不留下半批；一个库的变化全部登记后才推进游标，两份映射都只在内存中，被打断的检查不留下需要收拾的状态。Patchouli 停止时扫描已不在运行，注销只移除登记。随后拒绝新的接纳（`shutting_down`），结束消费者，再依次关闭短期库、话题运行时和总线入口。取材与模型调用可取消，已开始的存储操作须等到结束，提交继续使用 `join_shielded` 保护。关闭不等待重试到期，也不强制生成余段。启动时调度器在 Patchouli 之后才启动，启动部分失败或被取消时扫描尚未运行，复用 Patchouli 的收尾路径，释放已取得的资源并传播原错误或取消。

待办、失败次数和重试时刻只保留在本次运行中。重启后由感知重新核对原文与进展，不能据此恢复原任务的重试次数。

## 5. 接口、数据与兼容边界

### 5.1 Patchouli 内部如何调用

以下均为 [Patchouli 局部路由](../../src/hivememory/patchouli/contracts/local_routes.py)。指定话题的请求须显式携带完整的 Workspace 归属 `belong_to`，队列也按该归属和话题共同隔离。不新增 HTTP、MCP、MTP 或跨子系统公共路由。

| 局部调用 | 成功时交回什么 |
|---|---|
| `topic.read_interactions(ranges, *, belong_to, view="full")` | 默认仍按段交回整轮原文。指定 `view="measure"` 时只交回同序的逐轮计量。一次读取只选一种视图 |
| `short_term.get_scheduled_until(topic_ids, *, belong_to)` | 每个指定话题到已安排位置的映射。没有进展且没有待办为 0 |
| `short_term.submit_progress_tasks(tasks)` | 任务中带归属。整批接纳成功返回 `None`，调用方据此确认自己提交的全部范围 |

保留话题系统的六条局部路由。两种读取共用范围校验与话题线程，沿 `TopicFamiliar → TopicRuntime → TopicState → TopicStore` 下达。原文视图交回 `tuple[TopicInteraction, ...]`，计量视图交回 `tuple[InteractionMeasure, ...]`。

路由声明只能有一个返回类型，如实写成这两种元组的并集。路由声明旁另设一个带重载的调用函数 `read_topic_interactions(bus, ranges, *, belong_to, view=...)`，按调用处 `view` 的字面量给出确定的返回类型，调用方都经它读取，不直接请求这条路由。读错视图的字段在静态检查时报错，直接请求得到并集，读任一侧独有的字段同样报错。这个函数只转发请求，存在的理由是携带路由声明表达不了的重载类型，docstring 写明这一点。结果符合所选视图由处理函数遵守契约保证，与总线出口对返回类型的信任相同，运行时不另作检查。总线的参数检查不检查 `Literal` 标注，使魔按两种视图穷举分派，其他取值以 `assert_never` 失败，与查询话题概况的范围写法相同。[总线类型门禁](../../scripts/typecheck_bus_routes.py)加一条故意读错视图字段的样例，重载被改宽时门禁失败。

任一段缺失或越界则整次失败，不截短、不刷新访问时间。管理页、路由候选与写作方继续读原文。

任务形状错误用 `ValueError` 拒绝。接纳位置冲突用 `TopicConflictError`，附当前已安排位置。暂停话题的新批次以 `ResourceUnavailableError`（`progress_paused`）拒绝。读写失败向调用方保留原有错误。扫描与消费失败按环节记录原因、Workspace、话题、涉及范围和尝试次数，不记录原文、进展正文或模型回复。

现有 `short_term.write_progress_entry` 返回已写成的条目，当前只有测试直接请求它。接入新使魔时同步撤下这条局部路由，避免绕开接纳顺序。更新类型化声明、[装配与绑定](../../src/hivememory/patchouli/runtime/route_bindings.py)、全部调用方和路由测试。原有写作依据与存储保证仍在单项执行时验证。

### 5.2 数据兼容与风险

- **索引升级。** 仅将每个 Workspace 的 `topics.db` 索引版本从 2 升至 3，在交互行保存非负的 `estimated_tokens`。沿用 [TopicStore 的重建流程](../../src/hivememory/memory_library/topics/store.py)，首次打开旧库时从 `records.jsonl` 重建，不用零值代替缺失的计量。原始记录、交互标识、接收时间、进展条目及短期库结构均不变。重建失败沿用现有开库错误，不能跳过损坏的轮次。
- **重建代价。** 即使短期停用，话题索引仍按统一口径建立。首次打开需要顺读原文，重建期间沿用话题线程的串行保护。[近期列表只保存在索引中](../../tests/unit/memory_library/topics/test_store.py)，升级与回退引起的重建都会使对应话题池从空开始。路由候选需重新积累，池外话题仍能按标识、概况和增量查询。升级和降级均用库副本验证。
- **历史积压与费用。** 已启用短期且配置写作者的实例升级后，默认会为历史缺口调用模型。要先观察积压可关闭扫描，用 Lab `plan` 对导出样本核对范围。只加载一个话题待检查范围的计量，排队只存引用。长工具结果可能增加批次，单轮超窗按写作失败处理，不截断原文或改变边界。
- **配置生效。** 沿用现有字段和默认值。停顿阈值为 1,800 秒，空间阈值代码缺省为 8,192 token，[随附配置](../../configs/config.yaml)为 32,768。按[运行配置](../../src/hivememory/system/running_config.py)，空间阈值从下一次检查生效，停顿阈值、扫描开关与周期、短期开关仍在重启后生效。无需重建索引或重写既有进展。

## 6. 怎样看出链路已经接通

以评测 A 为例，设停顿阈值为 30 分钟，空间阈值为 32,768 token。第 9～10 轮相隔 5 分钟，共 7,000 token。第 11 轮在停顿 55 分钟后到达，第 11～14 轮分别为 12,000、15,000、9,000、2,000 token，其间没有长停顿。

每次从短期已安排到第 8 轮开始，观察时刻取第 14 轮刚收到时。以下各行独立核对。

| 调用 | 本次生成任务覆盖的轮次 | 留待后续 |
|---|---|---|
| 周期检查 | 9～10、11～13 | 14 |
| Lab 回放指定 `--force-tail`，样本止于第 14 轮 | 9～10、11～13、14～14 | 无 |

对照逐轮接收、一次检查全部积压与 Lab 的 `plan`、`write` 时，让样本在第 8 轮恰好形成一个自然边界，按相同接收时间核对第 9 轮起的范围。默认回放应得到周期检查的结果，`--force-tail` 应得到表中第二行的结果。调整工具展示上限不改变划分。写作时，后一项能读到前一项写成的进展。话题换出或提交后再追加交互，都不改变已提交的范围。

若只收到第 9～10 轮，此后一直没有新交互，周期检查在停顿未超过 30 分钟时不提交任务。超过阈值后的首次成功检查应提交这一段，即使本轮增量为空。后续检查不重复提交已接纳的范围。

另取截至第 13 轮的材料，从已安排到第 8 轮开始，核对接纳与执行的区别。

- 第一次提交第 9～10 轮和第 12～13 轮，第二项跳过了第 11 轮。整批拒绝，已安排位置仍为 8，第一项也不能开始写作。
- 若短期已安排到第 10 轮，从第 9 轮开始的整批被拒绝，不接纳其中与已有安排不重叠的后半段。感知下次从第 11 轮重新检查。
- 整批接纳后，第一项写成、第二项写作失败。已写成位置为 10，已安排位置仍为 13，感知不重复派发。重启后即使 A 仍在池外，也能从已写成和仍有任务接续的范围之后找回缺口。

让多个话题同时就绪，核对消费者按话题轮转、同题按轮次顺序写成，同时最多写一项。再用可控时钟让 A 的首项连续失败，期间为 B 提交任务。B 应能在 A 等待期间写成，A 的后项始终不能越过首项。重试耗尽后仍能读到 A 的已安排末轮，A 的新批次以 `progress_paused` 被拒绝，感知把 A 移出脏话题集合。重启后从实际缺口重新提交，后项能取得前项写成的进展。另核对进展已写成但写入结果不明时不重复生成、关闭时不等重试且保住已开始的提交。

## 7. 实施与验收

一个 PR，五个验收点。选定实施时改为 `active`，补上实施与收尾记录，记下起始提交和工作树。每阶段把契约、实现、全部使用方与归属层测试一并提交，记录验证结果、偏差与回退边界，等 owner 明确验收后再推进。以下命令在仓库根目录的开发环境运行。使用临时库、可控时钟与可控的模型响应，按可观察的接纳结果、进展条目和时间线依据验收。

### 阶段一　按范围取得交互计量

**交付。** 实现原文计量、话题索引升级与范围读取的计量视图，同步局部契约、带重载的调用函数、绑定和类型门禁，现有原文读者改经调用函数读取。短期停用时也能读取计量。现有显式写作照常可用，尚不发起感知。

**验收。** 在计量函数验证结构化调用、完整工具结果与确定性。在话题存储用同一份原文比较新写、尾部补读、旧索引升级和全量重建。普通计量查询不读取交互正文，缺段整次失败。通过局部总线核对两种视图位置一致、跨 Workspace 隔离、重交及读取均不改变原有归属和访问语义。类型门禁确认两种视图各得其类型，读错视图的字段被拒绝。

```bash
python -m mypy --warn-unused-ignores src scripts/typecheck_bus_routes.py
python -m pytest -q tests/unit/core/models/test_interaction.py tests/unit/core/models/test_topic.py tests/unit/memory_library/topics tests/integration/memory_library/topics
python -m pytest -q tests/unit/patchouli/topics tests/unit/patchouli/services/test_topics.py tests/unit/patchouli/application/test_topic_management_service.py tests/integration/patchouli/test_topic_access_chain.py tests/integration/patchouli/test_short_term_writing.py tests/integration/workspace/test_application_access_boundary.py
```

**回退。** 停机后用上一验收点的代码打开副本，确认索引回建至版本 2、近期池为空，原文、原有游标接续和短期进展可用。回退代码无须回滚原文或短期库。

### 阶段二　用 Lab 验证感知引擎

**交付。** 在 `engines/perception` 实现无状态的 `plan_progress_ranges`，接通 Lab 的 `plan` 和 `write`。一并更新命令帮助、运行记录和结果统计，清理失去调用方的旧进展判断。保留旧日志导出、折叠和沉淀材料各自仍使用的逻辑。线上写作入口保持不变。

**验收。** 引擎单测负责第 6 节的边界、阈值相等、时钟回拨、超长单轮和实时与积压的等价条件。Lab 集成测试用同一导出样本对照自然结束、强制补尾、失败止于本段与续跑隔离，核对回放不写线上库。变更模型或展示上限，范围保持一致。

```bash
python -m pytest -q tests/unit/engines/perception tests/integration/hivememory_lab/replay
```

**回退。** 撤销本阶段提交，保留阶段一索引。不同算法的回放结果分开保存，不跨版本续写。

### 阶段三　检查一个话题并按序写成

**交付。** 先接通 `PerceptionFamiliar` 的单题检查、进度核对、划批和任务组装，再接通短期使魔的整批接纳、短期库批量查末轮与运行时的单消费者。单题检查不挂局部路由，本阶段由测试直接调用，阶段五起由周期检查调用。同步切换第 5.1 节的路由和所有绑定，保留开关、拒绝原因与关闭保护。此阶段遇到写作失败即保留队首、暂停该题，直到关闭。尚无自动重试或周期检查。

**验收。** 短期库验证末轮投影、编号接续和不确定提交的回读。使魔验证整批拒绝无副作用、接续不成立时整批拒绝。运行时验证同题有序、跨题轮转、失败隔离及取消收尾。集成测试对池外 A 调用单题检查，查进度、取计量与提交都经局部总线，让模型暂缓返回，先确认接纳至 13，再放行并核对两条进展的范围、原文依据及第二条看到的历史。

```bash
python -m pytest -q tests/unit/memory_library/short_term tests/unit/patchouli/short_term tests/unit/patchouli/services tests/unit/patchouli/runtime tests/unit/patchouli/test_patchouli_system.py tests/integration/patchouli/test_short_term_writing.py tests/unit/system/test_lifecycle.py
```

**回退。** 关闭实例并等已开始的提交结束，撤销本阶段提交恢复原来的按范围写作入口。保留已写成进展、计量索引与 Lab。内存待办会丢失，回退后只能按实际末条显式接续。

### 阶段四　失败后按原范围恢复

**交付。** 在使魔区分可重试、须核实和须暂停的失败，运行时按到期时刻调度。与写作者同时调整进展路径的调用级重试，保留命名行为。仍只由测试调用单题检查发起加工。

**验收。** 用可控时钟和执行信号验证第 4.3 节的延迟、次数、停止自动尝试与提前唤醒。让 A 在等待时接续新批次，B 仍可写成。覆盖超窗直接暂停、成功提交后回读失败再恢复、重试等待中关闭和提交期间取消。每次尝试最多调用一次模型，已核实写成的范围不再生成。

```bash
python -m pytest -q tests/unit/engines/perception/test_topic_writer.py tests/unit/patchouli/short_term tests/unit/patchouli/services tests/integration/patchouli/test_short_term_writing.py
```

**回退。** 停机后撤销本阶段提交，保留单题检查和整批接纳。失败即暂停到关闭，已写成条目不变，重启后须重新发起未完成范围的检查。

### 阶段五　用户离开后自动发现并接续加工

**交付。** 在同一感知使魔实现按库发现、脏话题追踪和周期检查。在 Patchouli 接入全局调度器，补齐启动失败、扫描取消与关闭次序。同步配置说明和默认配置注释，保持原有字段与生效方式。

**验收。** 使魔验证首次全量、后续增量、增量为空仍复查、查询失败保留候选、暂停话题移出集合和单题故障隔离。系统装配验证第 4.4 节的启停组合、不重入和无残留任务，在取计量、等待读库和提交之前分别取消在途检查，确认不留下半批。集成测试让 A 在短期停用时换出，启用后不发新请求，核对积压按历史停顿分段、尾段到期后只写一次。交错执行定期检查与新交互，再在部分写成时重启，确认只从实际缺口继续，话题仍能接收且不被换回。

```bash
python -m pytest -q tests/unit/patchouli/services tests/unit/patchouli/test_patchouli_system.py tests/unit/components/scheduler tests/unit/system/test_assembler.py tests/unit/system/test_lifecycle.py tests/unit/system/test_running_config.py tests/unit/system/test_patchouli_config.py
python -m pytest -q tests/integration/patchouli/test_short_term_writing.py tests/integration/patchouli/test_workspace_interaction_retry.py tests/integration/system/test_import_bus_submission.py
```

**回退。** 关闭扫描并重启可单独停用自动发现。撤销本阶段提交可回到阶段四，单题检查只由测试调用，线上不再产生新任务，已写成进展与两库格式均保留。重新启用时从全量概况找回缺口。

## 8. 整体验收与收尾

五阶段通过后，核对与合并目标的实际差异，以最终合并结果验证只有一套感知划批逻辑和一个短期写作消费者。

在组合后的实例重跑各阶段命令。以第 6 节的材料将逐轮接收、一次检查历史积压和 Lab 回放的结果并排核对。额外验证短期关闭或开库失败时 Controller 和 Import Bus 仍能接收交互，未接入中期记忆也能独立运行。

```bash
python -m pytest -q tests/unit tests/integration -m "not live_llm and not e2e and not slow"
python -m ruff check .
python -m black --check .
python -m mypy --warn-unused-ignores src scripts/typecheck_bus_routes.py
python scripts/status_map.py check
git diff --check
```

通过代码审查和[文档晋升门禁](../DOCUMENTATION.md#27-开发分支设计稿晋升门禁)后，按实际实现更新 `updates` 中的文档。感知机制归入 Patchouli 感知文档，短期接纳、执行与恢复归入短期记忆，派生计量和重建归入存储文档。其余入口只说明调用关系、启用条件、升级影响与回放方式。复核公共契约、配置示例和 `AGENTS.md` 中的开发线说明。

同一 PR 收尾时更新路线图与下一项工作的前提，移除计划索引和入链，删除本计划，在[已完成计划索引](../archive/plans/README.md)登记一行。重新检查链接、状态图和差异。

## 实施与收尾记录

2026-12-19 在分支 `codex/perception-redesign` 上开始实施，起点为 `857cfabd`，工作树干净。合并目标 `dev/memory-redesign` 上的 PR #293 已由 `f0b66a80` 回退。

各阶段进度：

- 阶段一（按范围取得交互计量）：已实现、已验证，owner 已验收（提交 `3691cd8b`）。第 7 节两组定向测试分别 148 项与 86 项通过。后端快速全量（另排除 `real_infra`）3791 项通过、9 项失败、1 项跳过，失败的 9 项都在工作区任务进程，断言开发分支已断开的预检索，起点上同样失败。ruff、black、`status_map.py check` 与 `git diff --check` 无报错；mypy 只报起点已有的 2 处，在工作区读话题句柄处，新加的门禁样例生效。用起点的代码打开升级后的库副本，索引从原文回建到版本 2，近期池为空，原文、从第一轮起的增量与之后的追加都可用。
  - 按代码落定：计量函数 `estimate_turn_tokens` 与 `TurnEvent` 同在 `core.models.interaction`，`InteractionMeasure` 是 `core.models.topic` 中的不可变数据类。`TopicStore.read_measures` 与原文读取共用一处范围核对，只读索引。调用函数 `read_topic_interactions` 放在 `patchouli.contracts.local_routes`，短期写作与话题管理改经它读取。
  - 与设计的出入：总线的参数检查不检查 `Literal` 标注，非法的 `view` 值不会在总线处被拒绝。改由使魔穷举分派，第 5.1 节已按此改写。
- 阶段二（用 Lab 验证感知引擎）：已实现、已验证，owner 已验收（提交 `7f3e17ec`）。第 7 节定向测试 73 项通过。后端快速全量 3803 项通过、9 项失败、1 项跳过，失败的 9 项与起点相同。ruff、black、`status_map.py check` 与 `git diff --check` 无报错；mypy 只报起点已有的 2 处。
  - 按代码落定：`MemoryPerceptionEngine.plan_progress_ranges` 交回 `ProgressRange`（首末位置、止住的原因与这段的积量），定义在 `engines/perception/models.py`。Lab 的 `plan` 改为同步命令，两个命令都按话题构造逐轮计量、以末轮接收时间为观察时刻调用同一引擎；输出每个话题新增 `observed_at` 与 `pending`，去掉 `at` 与 `after_last_turn`；`write` 的运行记录加入 `force_tail`，换了这个选项不能续写同一份输出。删除只剩 Lab 一个调用方的 `advance_reason`，`TriggerReason` 仍供沉淀材料与旧日志使用。Lab 的命令测试放在 `tests/integration/hivememory_lab/replay/test_short_term.py`。
  - 留到收尾：短期记忆机制文档的代码参考仍写着 `advance_reason`，按第 8 节随 `updates` 一并改写。
- 阶段三（检查一个话题并按序写成）：已实现、已验证，owner 已验收（提交 `47ebd94c`）。第 7 节定向测试 224 项通过。后端快速全量 3821 项通过、9 项失败、1 项跳过，失败的 9 项与起点相同；把 `RuntimeWarning` 当错误重跑 Patchouli 测试无告警。ruff、black、`status_map.py check` 与 `git diff --check` 无报错；mypy 只报起点已有的 2 处。
  - 按代码落定：单题检查是 `PerceptionFamiliar.check_topics(belong_to, ends, *, observed_at)`，一次检查一个 Workspace 中给出的几个话题：先一次取已安排位置，再逐题取计量、划批、提交，交回不再需要检查的话题，阶段五的周期检查按库调用它；本阶段感知使魔还没有装配进运行时，只由测试构造。`ProgressTask` 是 `core.models.topic` 中的不可变模型，构造时校验位置。短期运行时以 `serve` 启动唯一的消费者，`scheduled_tail` 给出队尾、`accept` 整批登记；本阶段任何写作失败都让这个话题暂停到关闭。短期库的 `last_positions` 按话题取最大的末轮，条目首尾相接、编号与末轮一同递增，结果与末条的末轮相同。撤下 `short_term.write_progress_entry` 与 `short_term_busy`，新增 `short_term.get_scheduled_until` 与 `short_term.submit_progress_tasks`；不可用时两条路由都按原因拒绝。
  - 留到收尾：Patchouli 与短期记忆机制文档仍描述旧的写作路由与 `short_term_busy`，按第 8 节随 `updates` 一并改写。
- 阶段四（失败后按原范围恢复）：已实现、已验证，owner 已验收（提交 `c48ae789`）。第 7 节定向测试 193 项通过。后端快速全量 3839 项通过、9 项失败、1 项跳过，失败的 9 项与起点相同；把 `RuntimeWarning` 当错误重跑 Patchouli 测试无告警。ruff、black、`status_map.py check` 与 `git diff --check` 无报错；mypy 只报起点已有的 2 处。
  - 按代码落定：短期使魔把写成一项分为取材、生成、提交三个环节，失败以 `ProgressAttemptError`（定义在短期运行时模块，带环节与能否再试，原始错误在 cause 链中）告诉运行时；写作者的其他错误原样传出，运行时按意外的程序错误直接停止。运行时记下首项的下次尝试时刻（单调时钟，可注入），延迟取模块常量 `RETRY_DELAYS`（30 秒、5 分钟），消费者最多等到最近的到期时刻。写作者写进展只调用一次模型，正文为空也报 `JSONParseError`，命名保留提供商失败时的一次重试；Lab 的预期失败随之不再含 `ValueError`。
  - 与设计的出入：去掉明确重试之后，同一次运行中不会再出现末条恰好就是待写一项的情形（只有确认没有写下的提交会再试），写成与否不明的一项停到重启，由已安排位置决定是否重新提交，因此没有实现"末条与任务首末轮完全相同时核实依据、跳过模型"的分支。"已核实写成的范围不再生成"由重启后感知读到的已安排位置保证，集成测试覆盖写下了却回读失败、重启后不再调用模型。第 4.3 节已按此改写。
- 阶段五（用户离开后自动发现并接续加工）：已实现、已验证，等待 owner 验收。第 7 节两组定向测试分别 267 项与 19 项通过（第二组另排除 `real_infra`）。后端快速全量 3856 项通过、9 项失败、1 项跳过，失败的 9 项与起点相同；把 `RuntimeWarning` 当错误重跑 Patchouli 测试无告警。ruff、black、`status_map.py check` 与 `git diff --check` 无报错；mypy 只报起点已有的 2 处。
  - 按代码落定：`PerceptionFamiliar.scan` 逐个话题库登记新增交互、检查候选，交回这次移出候选的话题标识，调度器只在非空时发出完成事件；观察时刻的时钟可注入（Unix 秒）。感知使魔在 `PatchouliRuntime` 中由 `_build_perception` 构造（感知引擎与其他引擎一样在构建器里导入），`short_term_writable` 汇总装配、开库与写作者三个条件；`PatchouliSystem.start` 在挂载公共入口之后注册 `patchouli.perception_scan`，沿用原有的按 owner 注销，中期记忆的维护任务仍不注册。配置字段与生效方式不变，`progress_record_after_*` 的说明、扫描开关的注释与随附配置的注释改为划批的含义。测试辅助 `open_topic_services` 可以传入首次接收时间的时钟，集成测试以可控时钟直接调用 `scan`，系统测试另以真实调度器跑一次周期检查。
  - 验收中的修正：短期使魔原先在路由绑定里构造，并在绑定时启动消费者，路由绑定承担了装配与启动。按四条分工改正：`PatchouliRuntime` 在构造时装配短期使魔，并以 `short_term_unavailable_reason` 唯一地给出不能写的原因；`PatchouliSystem.start` 在开库之后、挂路由之前启动消费者；`ShortTermRuntime.serve` 在消费者已经启动、库没有打开或已经开始关闭时以 `RuntimeError` 拒绝；`build_short_term_route_bindings` 只按原因选择拒绝函数或绑定已装配的使魔。测试辅助按同样的分工装配，绑定测试的替身改为只带原因与使魔。第 4.4 节已按此改写。修正后两组定向测试分别 267 项与 19 项通过，快速全量 3855 项通过、9 项失败与起点相同，ruff、black、mypy 结果不变。
  - 验收中的修正：单项写作传出 `CancelledError` 时消费者原先直接退出，运行时也不检查它是否存活：之后的接纳照常成功、队尾照样报告已安排，全部话题静默停写到重启，循环本身的程序错误也在关闭时被吞掉。改正为：`_attempt` 以当前任务的 `cancelling()` 区分，只有消费者自己被取消时才传播，否则按这一项的意外错误暂停该题；消费者挂结束回调，不在关闭中却结束时记 `short_term_consumer_stopped` 错误日志；`accept` 与 `scheduled_tail` 在消费者已经结束时以 `consumer_stopped` 拒绝。第 4.2、4.3 节已按此补写。运行时单测补泄漏取消与消费者意外结束两种情形，旧实现下两条都失败。
  - 验收中的修正：周期检查每 30 秒对每个库做一次 `changed` 查询，即使没有新增也查；`TopicIndex.topics_changed_after` 直接在交互表上按话题分组，查询规划为省去分组排序改用 `(topic_id, position)` 索引扫完整张表，不论起点在哪都要读全部历史（合成的 10 万行上每次约 527 ms，占用唯一的话题线程）。改为先以 `MATERIALIZED` 取出偏移之后的交互、再在这个小集合上分组，按偏移的辅助索引得以做范围查找（同规模下约 0.06 ms，从头查约 38 ms），结果与原查询逐行相同；辅助索引缺少时退回扫描，结果不变。只改查询，不改表结构与索引版本。第 3.1 节登记变化一步已补写。索引单测补一条查询计划不含 `SCAN interactions`，旧查询下失败。
  - 留到收尾：Patchouli、短期记忆、存储、运行时与总线、配置说明等事实文档，按第 8 节随 `updates` 一并改写。
