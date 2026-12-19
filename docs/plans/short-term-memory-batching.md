---
title: 进展记录的触发、划批与串行生成队列
status: active
owner: patchouli
scope: short-term-memory-batching
depends_on: []
updates:
  - docs/architecture/short-term-memory.md
  - docs/patchouli/README.md
  - docs/patchouli/perception.md
  - docs/system/configuration.md
  - docs/ROADMAP.md
code_paths:
  - src/hivememory/core/models/interaction.py
  - src/hivememory/core/models/topic.py
  - src/hivememory/memory_library/topics/store.py
  - src/hivememory/memory_library/short_term/store.py
  - src/hivememory/patchouli/contracts/local_routes.py
  - src/hivememory/patchouli/runtime/core.py
  - src/hivememory/patchouli/runtime/route_bindings.py
  - src/hivememory/patchouli/services/short_term.py
  - src/hivememory/patchouli/short_term/runtime.py
  - src/hivememory/patchouli/system.py
  - src/hivememory/components/serial_gate.py
  - src/hivememory/engines/perception/progress_ranges.py
  - src/hivememory/engines/perception/models.py
  - src/hivememory/engines/perception/memory_perception_engine.py
  - src/hivememory/engines/perception/material.py
  - src/hivememory/engines/perception/topic_writer.py
  - src/hivememory/config/patchouli.py
  - src/hivememory/system/running_config.py
  - src/hivememory/infrastructure/llm/base.py
  - src/hivememory/utils/token_estimator.py
  - src/hivememory_lab/replay/short_term.py
  - configs/config.yaml
related_contracts:
  - docs/VISION.md
  - docs/architecture/short-term-memory.md
  - docs/patchouli/README.md
  - docs/patchouli/memory-library.md
  - docs/system/configuration.md
  - docs/architecture/decisions/0002-unique-identities-and-minimal-concurrency.md
last_reviewed: 2026-12-18
---

# 进展记录的触发、划批与串行生成队列

## 1. 同一段工作应该留下几条进展

评测 A 已整理到第 8 轮。重新启用短期记忆时，第 9～28 轮都已写进话题时间线，合计约 14 万 token。用户可能希望后台接续整理，也可能明确要求“把刚才的讨论整理一下”。即使写作者还在忙，感知也应该能判断接下来哪些轮次属于同一条进展。

**感知判断何时写、写哪几轮。短期记忆接纳确定的范围，逐条写成进展。** 同一话题可以提前排入多项任务。排队时只冻结范围，轮到执行时才装配已有进展和本段原文。新交互只参与后续划分，换模型、排队耗时和上一条正文的长短都不能改变已划范围。

例如每轮材料估算为 7,006 token，间隔都很短，空间阈值为 32,768。四轮合计 28,024，第五轮达到 35,030。即使第一条尚未生成，也可以依次确定第 9～13、14～18、19～23、24～28 轮四项任务。若只收到第 26 轮且末尾刚有活动，自然触发只划到 23。此时用户明确要求整理到第 26 轮，就再形成第 24～26 轮这一项。

## 2. 现有链路缺少什么

实施起点按 2026-12-18 的开发分支提交 `1b321af0` 核对。

- [话题系统](../patchouli/README.md#35-读取话题概况增量与按位置回读)已有概况和按位置回读。[短期写作入口](../../src/hivememory/patchouli/services/short_term.py)能核对上一条依据、写指定范围并确认提交，但首末位置仍由调用方提供。[短期运行时](../../src/hivememory/patchouli/short_term/runtime.py)同题忙时立即拒绝，跨题可以并行。
- 旧[触发判断](../../src/hivememory/engines/perception/models.py)只回答整段积压是否值得处理。[旧计量](../../src/hivememory/engines/perception/memory_perception_engine.py)根据生成视图估算，工具截断和展示格式会影响结果。[回放工具](../../src/hivememory_lab/replay/short_term.py)还把样本结束视为无限长停顿。运行中的话题随时可能继续。
- [局部绑定](../../src/hivememory/patchouli/runtime/route_bindings.py)已在启动时区分停用、开库失败、没有写作者和能够写作。开发线尚无生产调用方持续发起进展写作。短期记忆可以先在一个明确指定的话题上验证整个过程，无须启动感知扫描、中期记忆或前台读取。

第三阶段按 2026-12-18 的 `ffee75c9` 复核。串行消费、有限重试和提交核对已有实现。剩下的缺口在任务形成与接纳的交接处。`ShortTermFamiliar.request_progress` 同时解释触发信号和恢复失败任务，运行时接纳时还要回调 `_plan` 才能取得待写的范围。这样调整触发条件会牵动写作使魔，接纳任务也要负责等待话题分页。第 5 节将单话题检查完整交给感知，短期记忆只接收已划定的范围。

**本次交付限定在 Patchouli 内部。** 发起一次整理，调用方能从接纳结果知道新安排了哪些范围，随后能从独立短期库核对逐条写成的进展及原文依据。先在 Lab 验证划分，再验证单项写作，最后由局部路由交付整条链路。三个阶段都能在隔离实例中验收。

## 3. 触发信号怎样确定边界（第一阶段）

### 3.1 哪些输入可以改变划分

按照[记忆材料处理的客观性与确定性原则](../VISION.md#51-设计原则)，固定起点、原始交互及首次接收时间、观察范围与时刻、外部触发事实、计量规则和有效阈值，应该能复现相同的任务范围和未划分余段。模型推断可以影响正文，调用失败可以影响完成进度，两者都无权重新解释材料的边界。

| 信号 | 边界在哪里 | 为什么 |
|---|---|---|
| 时间 | 相邻两轮间隔超过阈值时止于前一轮。已确认末轮之后停顿够久也止于该轮 | 一句“先别上生产”也可能需要在工作停下时单独记下 |
| 空间 | 计入完整一轮后，积量首次超过阈值就止于这一轮 | 持续工作可能一直没有停顿。越过阈值的一轮属于本批，超长单轮也不拆开 |
| 外部明确要求 | 将请求确认的截止位置 N 加为边界。先保留此前自然形成的各段，剩余不足阈值的部分也划到 N | 用户要求“整理到现在”时，以确认请求时收到的末轮为准。后来收到的交互留给后面的任务 |

时间与空间是自然触发条件。手动请求给出额外的截止事实，走同一套划分与写作流程。**只允许读到第 N 轮和明确要求整理到第 N 轮含义不同。** 分页、话题换出、关闭系统、中期准备沉淀到 N 都不自动产生外部要求。中期允许同时使用已有进展与目录尚未覆盖的原文。

### 3.2 观察时刻与时间线末端必须配对

[话题内位置](../../src/hivememory/core/models/topic.py)决定顺序，停顿按[首次追加](../../src/hivememory/memory_library/topics/store.py)时的 `received_at` 计算。重交、访问、命名、换入换出、写进展和重启都不重置计时。来源时间留给读者理解事情何时发生，集中补交时不据此倒排或还原原来的讨论节奏。

调用方在发起 [`topic.list_overviews`](../../src/hivememory/patchouli/contracts/local_routes.py) 前记录观察时刻，与该次返回的 `interaction_count`、`last_received_at` 一起使用。查询、排队和读原文的耗时不追加到本次停顿。要用更新的时间，先重新核对末轮。无须在话题系统增加时钟字段或新路由。

例如 10:09 查到 A 的末轮是 10:08 收到的第 11 轮。10:40 才开始加工，旧概况只能证明当时停了 1 分钟。若直接用 10:40 减去 10:08，就会误判停了 32 分钟。重新核对若发现第 12 轮在 10:20 已收到，两轮只隔了 12 分钟，末尾也只停了 20 分钟。

| 读到了哪里 | 可以作出的判断 |
|---|---|
| 读取页尾 | 保留上一轮接收时间和本段积量，继续读下一页。跨页也检查相邻间隔 |
| 人为限定的可读上限，早于确认的末轮 | 只采用范围内已经成立的边界。读取上限本身不产生停顿 |
| 与观察时刻配对的末轮 | 以观察时刻减去末轮接收时间判断尾段。没有新材料就不产生任务 |

### 3.3 空间积量只计原始材料

`progress_record_after_tokens` 规定新增材料积累到多少才触发一次整理。[随附配置](../../configs/config.yaml)为 32,768，时间阈值 `progress_record_after_seconds` 为 1,800 秒。[配置模型](../../src/hivememory/config/patchouli.py)中空间阈值的缺省值为 8,192。保留配置键、取值和[生效方式](../../src/hivememory/system/running_config.py)。每次检查开始时一次取定两个有效值，跨页沿用。运行中修改空间阈值从下一次检查起生效，时间阈值修改后重启生效。已接纳任务不重划。

直接从一轮的 [`TurnEvent`](../../src/hivememory/core/models/interaction.py) 取文本。用户、助手、子 Agent 消息和思考计原始正文。结构化工具调用计工具名或动词、各个目标和参数，不重复计指令原文。参数用紧凑 JSON 表达，对象按键排序，数组保持顺序，非 ASCII 字符不转义。无法解析的调用计指令原文。两种调用都计实际留下的完整结果。缺失字段不补占位符。标识、时间戳、轮号、角色标签、附件引用、提示词和已有进展不计入。

每轮按[固定字符估算规则](../../src/hivememory/utils/token_estimator.py)汇总上述文本的字符数，不添加分隔符。整轮换算一次，取 `CJK 字符数 // 2 + 其他字符数 // 4`，再逐轮累加。计量不调用生成渲染器，不读取 `generation.transcript` 的工具结果展示上限、模型分词器、模型窗口、输出参数或语言设置。原文不增加计量字段。完整工具结果可能比写作者看到的节选长很多，实施时用长日志样本核对调用次数。

### 3.4 按位置扫描一次

在 [`engines/perception/`](../../src/hivememory/engines/perception/) 内用纯计算解释信号。输入是连续位置、接收时间、每轮积量、配对的观察信息、有效阈值，以及可选的外部截止位置。调用方负责取材和提供时间。规则只交回连续整轮范围、触发原因与未划分余段，不访问话题池、队列或模型。

1. 从连续已安排范围之后的第一轮开始。没有已安排任务时，从短期库末条的 `last_position + 1` 开始，空库从 1 开始。新段积量归零，不比较前一段末轮与本段首轮的时间差。
2. **先检查间隔。** 若下一轮与本段上一轮相隔超过时间阈值，先结束上一段，再把这轮作为新段首轮。
3. **再加入整轮。** 积量首次超过空间阈值，就在该轮结束本段。若到达明确要求的截止位置，尚有余段就封到该轮。相同位置只形成一项任务。
4. **检查尾段。** 只有读到与观察时刻配对的真实末轮，才检查尾段停顿。未触发的余段保留，不能把读完一页、样本结束或达到可读上限当成已经停顿。

时间与积量都用严格大于，恰好相等时该条件未满足。负时间差按零计，不按时钟重排。同一轮越过积量阈值又命中外部截止时，以积量说明边界，外部要求已由该范围满足。已形成的边界不因随后发生的停顿或重复请求改写原因。遇到缺轮或读取失败不能越过缺口。

### 3.5 回放与第一阶段验收

[Lab 回放](../../src/hivememory_lab/replay/short_term.py)的 `plan` 和 `write` 共用上述算法，沿用导出轮次的写入时间模拟接收时间。默认以末轮的接收时间作为观察时刻，样本结束不产生停顿。两个命令都可以用 `--force-tail` 明确要求整理到末轮。保留输入格式和输出的位置、积量、原因字段，原因沿用 `idle_timeout`、`volume_threshold`，明确截止用 `explicit`，不借用中期的手动沉淀。回放写作失败时记录失败范围并结束该题，不能把它并入下一批。旧输出与新运行分开保存，不混作同一次续跑。

迁走 Lab 这个最后的调用方后，删除只判断整段的 `advance_reason` 及其导出。保留中期沉淀的原因枚举、材料结构和旧日志解码。只调整两项进展阈值的配置说明，不改折叠与沉淀的计量。

在[感知引擎测试](../../tests/unit/engines/perception/)中分别逐轮、分多页和一次交付下表的原文。固定信号和观察时刻，核对相同的首末位置、原因和余段。改变生成模板与工具展示上限，结果不变，计量不经过生成渲染。再单独改变阈值或增加用户请求，核对已冻结范围保持不变，后续材料按新条件划分。

| 输入 | 应得结果 |
|---|---|
| 第 9～11 轮于 10:00、10:04、10:08 收到，共 27,000。第 12 轮 10:44 到达，积量 6,000 | 两轮之间停了 36 分钟，先划出 9～11。不能先计第 12 轮再按 33,000 划批 |
| 第 13～15 轮各 9,000，间隔很短 | 从第 12 轮重新累计，到 15 共 33,000，划出 12～15 |
| 第 16 轮 10:58 收到，积量 500 | 11:00 和 11:28 观察均等待，11:28:01 可单独成段。若 11:00 已明确要求整理到 16，当时就成段 |

另验收首轮超量、时钟回拨、旧概况延迟使用、重复信号、无增量与跨页间隔。用同一份离线样本核对两种回放方式的尾段和长工具结果的积量。运行 `pytest tests/unit/engines/perception tests/unit/hivememory_lab tests/integration/hivememory_lab/replay tests/unit/system/test_patchouli_config.py -q`。本阶段不改变线上写作入口和存储，撤销本阶段提交即可回退。

## 4. 冻结一项任务，执行时装配材料（第二阶段）

划批后立即确定一项任务的范围。生成时只需按引用取回材料，等待期间不持有整份原文、进展目录、渲染结果或模型请求。一项任务只写一条，执行和重试都不能重新划批。

### 4.1 任务带什么

一项任务只由 `belong_to`、`topic_id`、`first_position` 和 `last_position` 确定，首末位置为同一话题内的整轮闭区间。第二阶段由现有按范围入口直接给出这四个值。第三阶段的短期运行时按话题保存冻结的范围（第 5.2 节），不可变的任务在这时随队列一起引入。触发原因只出现在划批结果与 Lab 输出中，不随任务保存，执行时也不按来源分支。无需复制旧 `TopicData`、建立独立任务编号或让话题系统记录加工状态。

例如 A 已提交到第 8 轮，可同时形成 A 的 9～13 和 14～18 两项任务。第二项排队时尚无第一项的正文。它需要在执行时读到刚刚写成的第 3 条进展，不能使用入队时的旧目录。第 19 轮即使已经收到，也不在这两项的依据里。

### 4.2 一项任务怎样写成

1. 从[短期库](../../src/hivememory/memory_library/short_term/store.py)读取该归属和话题的已有进展，核对实际末轮恰为任务起点减一。接不上就报告真实覆盖位置，不能自行改起点或跳过缺口。
2. 沿用[接续核对](../../src/hivememory/patchouli/services/short_term.py)，经 `topic.read_interactions` 一次取回任务范围。已有进展时同次多取上一条的末轮，只核对交互标识与末事件序号。缺失、越界或依据不符均在调用模型前失败。
3. 将已有进展和本段原文交给 [`TopicWriter`](../../src/hivememory/engines/perception/topic_writer.py)。沿用[生成材料的呈现规则](../../src/hivememory/engines/perception/material.py)，按真实轮号和事件次序组织一次消息。划批时读原文为计量，执行时回读为生成，两个时点允许各读一次。一次执行中不重复取材，提交复用本次取到的原始整轮。
4. 用读取时的末条、任务范围内的原文和正文追加一条进展。编号、原文依据和覆盖位置由 Store 核对。只有追加成功或按原编号确认本次提交已写成，才推进覆盖位置。`written_at` 记录实际写成时间。

### 4.3 模型只影响写作

沿用 [Patchouli 的装配](../../src/hivememory/patchouli/runtime/core.py)，`TopicWriter` 继续让话题命名与进展写作共用一份 [`BaseLLMService`](../../src/hivememory/infrastructure/llm/base.py)，只解除两者对同一份请求参数的绑定。它从装配交来的基础请求参数出发，为命名与进展写作各派生一份：两份都要求 JSON 输出、沿用现有时限，输出长度、温度等由两项任务各自决定，没有覆盖的字段取基础值。取值写在 `TopicWriter` 中各自任务旁边，不新增模型配置，不修改基础值，不调整 Gateway 和 Alice 的装配。`patchouli.llm` 对这些字段的覆盖因此不再作用于命名与进展写作。取值时按实际配置的模型核对，输出上限要容得下完整的输出，否则正常结果也会因截断按失败处理。这些参数只在执行时使用。`TopicWriter` 还承担两项任务不可替代的渲染，至少保留到[跨层表达](../ideas/memory-compiler-cross-layer-views.md)实施之后。

模型窗口和历史进展长度不参与触发、划批或入队。即使单轮极长或目录持续增长，也照原范围执行。提供商报告超窗、生成超时、明确报告输出截断（如 `finish_reason=length`）或正文校验失败时按写作失败处理，不得缩短范围、拆成多条、跳过首轮或清空旧进展。即使换模型重试，原任务的起止位置也不随之变化。第二阶段的单次写作沿用[现有调用重试规则](../../src/hivememory/infrastructure/llm/base.py)。第三阶段由短期运行时统一安排排队任务的重试（第 5.4 节）。

### 4.4 第二阶段的交付与验收

现有按范围入口把显式给出的归属、话题与首末位置交给单项执行过程，保留现有返回值、同题互斥、取消与关闭行为。这一阶段不引入队列。[短期写作集成测试](../../tests/integration/patchouli/test_short_term_writing.py)中池外写作、接续冲突、原文不符与提交结果核对的用例保持通过。在[模型替身测试](../../tests/unit/engines/perception/test_topic_writer.py)中，命名与进展写作的请求各自带着自己的参数；提供商报告输出截断时，两个写方法都按不合格输出报告失败。

运行 `pytest tests/unit/engines/perception tests/unit/memory_library/short_term tests/unit/patchouli tests/integration/patchouli/test_short_term_writing.py -q`。此时单次执行可独立验收，尚未改变排队行为。撤销本阶段提交保留第一阶段算法和已写成的进展。

## 5. 同一话题依次写成，其他话题可以先写（第三阶段）

评测 A 已写到第 8 轮。第 9～13 轮（A1）、14～18 轮（A2）按积量划出，19～22 轮（A3）来自一次明确要求。随后 B 也排入一项 B1。**A1 写成之前，A2 缺少一条必须读到的进展。B1 没有这个依赖。**

| 发生了什么 | 消费者接下来做什么 |
|---|---|
| A1 遇到模型超时 | A1 仍在 A 的首位，A2、A3 原样等待。等待重试期间先写 B1 |
| 若 A1 到期重试成功 | 短期库确认写到 13 才移除 A1。A2 取到这条新进展后写作，随后才轮到 A3 |
| 若 A1 用完尝试次数仍失败 | A 仍写到 8，已安排到 22。保留三项任务，包括 A3 的人工截止。其他话题照常执行 |

### 5.1 感知形成任务，短期记忆接纳并写成

给定话题 A，调用方只须说明是否有明确的截止要求。感知向短期记忆问“已经安排到哪一轮”，向话题系统问“原文到了哪一轮”，按第 3 节划好范围后一次交付。感知不查队列，短期记忆不解释时间、积量或外部触发信号。

| 组件 | 负责的工作 | 需要持有的资源 |
|---|---|---|
| `PerceptionFamiliar` | 检查指定话题、解释信号、计量划批、派发新任务 | 局部总线、感知配置、观察时钟、同题检查串行门和在途检查 |
| `ShortTermFamiliar` | 提供加工进度、接纳任务、恢复失败任务、写成一条进展 | `ShortTermRuntime`、共享的 `TopicWriter`、局部总线。通过 `runtime.store` 访问短期库 |
| `ShortTermRuntime` | 管理库的启停、冻结任务序列、消费者、重试时刻和关闭 | 短期库与运行中的任务状态。调度时使用单调时钟 |

在 [services](../../src/hivememory/patchouli/services/) 中恢复 `perception.py`，由 [PatchouliRuntime](../../src/hivememory/patchouli/runtime/core.py) 装配一个感知使魔。本阶段只检查调用方给出的话题，无须感知运行时、候选表或定时任务。感知经局部总线访问话题和短期记忆，不取得它们的使魔、运行时或 Store。

[局部路由](../../src/hivememory/patchouli/contracts/local_routes.py)与[绑定](../../src/hivememory/patchouli/runtime/route_bindings.py)按下表一起修改。每条都以 `topic_id` 和关键字参数 `belong_to` 指定同一归属下的话题。范围序列用 `tuple[tuple[int, int], ...]` 表达，按位置递增，每对位置是整轮闭区间。

| 局部路由 | 绑定方法 | 何时返回、返回什么 |
|---|---|---|
| `perception.schedule_progress` | `PerceptionFamiliar.schedule_progress` | 可选关键字参数 `force_through=None`。整批接纳后返回本次新安排的范围，无须生成时返回 `()` |
| `short_term.get_scheduled_until` | `ShortTermFamiliar.get_scheduled_until` | 返回已安排的末轮位置，无进展也无待办时返回 0 |
| `short_term.enqueue_progress` | `ShortTermFamiliar.submit_progress_tasks` | 接收本次确定的 `ranges`，整批入队后返回 `None`。失败时不接纳任何一项 |
| `short_term.retry_failed_progress` | `ShortTermFamiliar.retry_failed_progress` | 只恢复已停止自动尝试的首项。返回只含该项的范围序列，无需恢复时返回 `()` |

普通检查和明确截止共用第一条入口。明确重试直接交给短期使魔。三条短期路由都由使魔解释业务结果，运行时不直接承接路由。移除 `short_term.request_progress` 及其 `retry_failed` 参数，不保留绕过队列的同步写作入口。同步调整路由清单、调用方和测试，不新增公共路由、HTTP、MCP 或用户命令。

### 5.2 从一次检查到整批接纳

例如 A 原文已到 28，短期库写到 8，待办有 9～13 和 14～18。**已写成位置是 8，已安排位置是 18，感知从 19 开始。** 即使读原文期间两项都写成，已安排位置仍是 18，只是这次由库中末条给出。写作可以继续，不必等待感知读完。

**感知检查。** `PerceptionFamiliar` 是新进展任务的唯一派发方。普通检查和明确截止共用一把[按键串行门](../../src/hivememory/components/serial_gate.py)，按 `(belong_to, topic_id)` 从取得起点一直保护到本次交付返回。第二个同题请求进门后重新取得起点。不同话题可以同时检查，消费者和失败恢复都不占用这道门。

1. 校验截止参数，进门后一次取定两个有效阈值，再向短期使魔取得已安排位置。短期使魔取运行时待办末项的末轮，没有待办时取短期库末条的末轮。读库失败原样报告，短期不可用时不读话题。
2. 按第 3.2 节在查询 `topic.list_overviews("by_id", ...)` 前记录观察时刻。话题不存在时报 `ResourceNotFoundError`，已安排位置超过话题末轮时报 `TopicConflictError`（`progress_timeline_mismatch`）。
3. `None` 只按自然条件划批。`"latest"` 固定为这次确认的末轮，正整数 N 固定到第 N 轮，两者都保留此前的自然边界。非法参数或 N 超出末轮时报 `ValueError`。空话题的普通检查和 `"latest"` 请求都返回空序列。已安排到本次截止位置或更远时也返回空序列。
4. 从已安排位置的下一轮开始，经 `topic.read_interactions` 每页最多读取 20 轮，交给同一个 [ProgressRangeScan](../../src/hivememory/engines/perception/progress_ranges.py) 后释放原文。只在读到配对的末轮时给出观察时刻。所有页读完再交付划出的非空范围序列，未触发的余段留到下次检查。没有新范围时不请求入队。

**短期接纳。** `ShortTermFamiliar.submit_progress_tasks` 只接收确定的范围。运行时的 `accept` 不再接收划批回调。使魔核对序列非空、每段满足 `1 ≤ 首轮 ≤ 末轮`、段间紧邻，参数不成立时报 `ValueError`。接纳时无须再向话题读取原文或复算阈值。

- 短期使魔按查询起点的同一规则核对当前已安排位置。若分页期间该题的队列清空，必须从短期库末条重新确认。第一段须从该位置的下一轮开始。接不上时整批报 `TopicConflictError`（`progress_not_contiguous`），不裁剪、不跳段、不自动重划。
- 在取得起点和最终接纳时都检查关闭状态和首项能否继续。首项需要明确重试时以 `ResourceUnavailableError`（`resource=short_term`，`reason=progress_retry_required`）拒绝本次安排。等待自动重试时仍可追加，首项的次数和到期时间不变。
- 短期使魔把核对过的范围交给运行时。运行时按位置构造第 4.1 节的 `ProgressTask`，保留接纳先后并唤醒消费者。最后一次核对与整批入队之间不等待。读页失败、核对失败或入队前取消均不留下部分任务。入队后调用方离开不撤回工作。

### 5.3 一个消费者只选择可执行的首项

[短期运行时](../../src/hivememory/patchouli/short_term/runtime.py)只为有待办的话题保存冻结序列、首项的失败次数和下次尝试时刻。序列清空就移除该题。装配时通过 `runtime.serve(familiar.write_progress_entry)` 交给消费者单项写作方法。这个回调只执行已经接纳的一项，不参与划批，也不注册为路由。

[短期使魔](../../src/hivememory/patchouli/services/short_term.py)的 `write_progress_entry(task)` 按第 4.2 节取材、生成和提交，确认已写成后才返回。使魔用 `ProgressAttemptError` 说明失败环节和能否重试，运行时据此安排下次尝试。

每个 Patchouli 实例最多有一个短期生成消费者。跨 Workspace 和话题，只在可执行的首项中选择最早接纳的一项，重试时保留原接纳顺序。**提交确认后才移除首项并清零该题的尝试记录。** 前项失败、等待重试或需要人工处理时，后项都不能越过它。话题命名不占用这个消费者。

延迟用单调时钟计算，与划批使用的接收时间无关。没有可执行项时等最近一次重试到期。新任务、明确重试和关闭都能提前唤醒消费者。既无可执行项也无到期时间时退出，保留等待明确重试的序列。检查与退出之间不等待，新任务或明确重试到来时若没有消费者就启动一个。无需轮询、每题定时协程或中期 WorkQueue。

### 5.4 失败后重试哪一项

每次尝试按原范围重新核对和取材，不重新划批。可重试的失败按以下间隔再试。首次失败后等 **30 秒**，第二次失败后等 **5 分钟**，第三次失败后停止自动尝试。延迟从本次失败时算起，到期后首项重新参与选择。不新增配置。

| 失败发生在哪里 | 怎样处理 |
|---|---|
| 提交前，话题线程暂时满载、模型提供商失败、生成超时、正文为空或格式不合格 | 按上述次数延迟重试同一首项 |
| 明确超窗、输出截断、原文缺失、接续冲突或无法读库 | 直接停止该题的自动尝试，记录原因，保留范围 |
| 提交结果不明 | 沿用 [Store 按原编号回读](../../src/hivememory/memory_library/short_term/store.py)。确认本条已写成就放行后项。确认未写成、同号冲突或仍无法核实时都保留首项，不能自动重放生成 |

排队的进展写作每次尝试最多调用一次 `BaseLLMService.complete`，不再叠加[调用级立即重试](../../src/hivememory/infrastructure/llm/base.py)。从首次执行到耗尽，每项最多发起三次模型调用。话题命名、Lab 和其他调用方保留原行为。不细分供应商错误，现有 `ModelContextWindowExceededError` 优先于一般 `ModelProviderError` 判断。代价是某些配置错误也会用完有限次数。

首项已失败且没有下次尝试时间，就等待明确重试。新交互、普通检查和强制截止都不能清零次数。`ShortTermFamiliar.retry_failed_progress` 通过运行时的 `retry_failed` 恢复原首项。核对、重置次数与唤醒同一消费者之间不等待。没有停止的首项时返回空序列，正在执行或等待到期的任务不受影响。恢复不经过感知，不追加任务，也不直接调用模型。

每次尝试开始时，短期使魔复用第 4.2 节读到的进展核对是否已经写成。若末条的范围和原文依据与本项一致，直接确认成功。这样即使上次提交结果不明，明确重试也不会重复生成。确认未提交且仍能接续才重做原任务。冲突或仍查不清时继续保留首项，不调用模型。

消费者记录失败的归属、话题、范围、阶段、原因、尝试次数及下次尝试时间，不记录正文或提示词。取消沿关闭路径传播，程序错误交给运行时报告，不能当作提供商失败反复执行。

### 5.5 装配、关闭与重启

感知入口始终挂载。开库结果确定后，按短期停用、开库故障、缺写作者的顺序选择首个成立的拒绝原因，分别为 `short_term_disabled`、`short_term_storage_unavailable`、`short_term_writer_unavailable`。不可用时，三条短期路由都按同一原因报告 `ResourceUnavailableError`（`resource=short_term`），参数契约与可用时一致。此时不构造短期写作使魔、不启动消费者，话题仍能独立接收交互。

[PatchouliSystem](../../src/hivememory/patchouli/system.py) 协调关闭。感知管理在途检查，短期运行时管理已经接纳的任务，两边分别收尾。

1. 先拒绝新检查、接纳和明确重试，沿用 `shutting_down`。停止取下一项，唤醒等待中的消费者，不等重试到期。
2. 感知取消并等候所有检查退出，包括正在等待同题串行门或分页读原文的请求。短期运行时停止消费者。当前项在提交前可以取消，提交已经开始时，短期使魔等写入与核对完成再传播取消。
3. 检查与消费者均已退出后关闭短期库，最后关闭话题运行时。启动中途失败或被取消沿用 Patchouli 的统一关闭路径。

**冻结范围保留到写成或短期运行时关闭。** 待办、尝试次数和等待时间均不落盘。重启后显式检查从短期库真实末条接续，以同样的条件重算自然边界。未写成的人工截止需重新提供。中断前未提交的模型调用可能重做，已写成的范围不得重复追加。

### 5.6 第三阶段的交付与验收

**在 `ffee75c9` 上独立提交本阶段的职责重构。** 迁出 `_plan`、感知配置、观察时钟和同题检查保护，重写接纳与路由绑定，将 `write_task` 收束为 `write_progress_entry`。保留现有 `ProgressTask`、单项写作与提交核对、消费者、有限重试和模型调用级重试控制。契约、实现、装配、关闭与测试同次交付。第一阶段的算法和第二阶段的模型参数保持不变。

- **感知与交接。** 在[写作集成测试](../../tests/integration/patchouli/test_short_term_writing.py)走真实局部路由。让普通检查与明确截止同时到达，同题后一次只检查尚未安排的余段，另一话题可先完成检查。用超过一页的原文验证分页期间待办清空仍从库中末条接续，首项耗尽则整批拒绝。读页失败、入队前取消无残留，接纳后修改阈值、追加交互或调用方离开都不改变已冻结范围。
- **短期写作。** 核对 A2 读到 A1 的新正文。让 A1 连续失败，核对最多三次模型调用。明确重试后仍按原三段写成，A3 的截止仍是 22。超窗和接续错误不自动重试，提交不明时先核对、无重复写入。重开后从库中实际末条继续。
- **运行时。** 在[短期运行时测试](../../tests/unit/patchouli/short_term/test_runtime.py)以确定范围驱动队列，用可控时钟和等待点演练 A1、A2、A3、B1。验证同一时刻最多一项执行，B1 在 A1 等待时仍可开始，A1 到期后自动尝试原范围。无新交互也能恢复，重复唤醒不并发执行，未到期不空转。
- **装配与关闭。** 在[绑定测试](../../tests/unit/patchouli/runtime/test_route_bindings.py)和[系统测试](../../tests/unit/patchouli/test_patchouli_system.py)核对各启动结果下的参数、错误和话题独立接收。覆盖等门、分页、等重试、生成与提交期间关闭，确认没有关库后继续取材或提交的任务。

运行 `pytest tests/unit/engines/perception tests/unit/patchouli tests/unit/memory_library/short_term tests/integration/patchouli tests/unit/system/test_lifecycle.py -q`，用 `uv run --no-sync mypy --warn-unused-ignores src scripts/typecheck_bus_routes.py` 核对路由和绑定。

先相对 `ffee75c9` 审查职责重构，再相对第二阶段验收点 `30fa2f39` 审查第三阶段完整交付。只撤销重构提交可回到第三阶段初版。整阶段回退则一并撤销初版，恢复第二阶段按指定范围单次执行的入口。两种回退都保留已提交条目和话题原文。

## 6. 兼容、风险与最终验收

本次调整内部加工入口、短期写作调度和 Lab 的划分行为。短期记忆默认关闭。话题原文、短期库表结构、已有进展及其编号均不迁移，旧条目不按新规则重算。话题的六条局部路由、公共路由、事件和前台行为不变。沿用 [ADR-0002](../architecture/decisions/0002-unique-identities-and-minimal-concurrency.md) 的并发约束，队列只调度短期生成，交互提交仍然直接交给话题系统。

正在调用模型的慢任务会延迟其他话题，等待重试不占用生成名额。长工具输出可能让单轮独立成批，超窗或重试耗尽会阻塞该题，直到明确重试或运行时关闭。用第 1 节的积压和长日志样本观察任务数、调用量、等待与失败。周期扫描、脏数据追踪、首次启动自动回溯、并行调度、任务历史与持久化恢复、供应商错误细分、轮内切分、进展滑窗、前台读取与中期交接均不在本次范围内。

按[分阶段实施与验收](./README.md#分阶段实施与验收)逐阶段提交，验收通过后再推进。最后用隔离实例、可控时钟和模型替身走一次完整链路。以第 1 节的逐轮与积压两种输入对照 Lab、局部路由和最终入库的四段原文位置。再将尾段改为明确截止，验证接纳后新增的交互不会混入。重开两份库核对已有条目不重写，停用短期记忆时话题仍能接收原文。重跑三个阶段的检查，核对旧契约的测试已随行为调整。

## 7. 文档收尾

按[晋升门禁](../DOCUMENTATION.md#27-开发分支设计稿晋升门禁)在实施收尾时更新下列文档。

- [短期记忆](../architecture/short-term-memory.md)说明一次整理怎样形成多条进展、排队和写成的区别、同题接续和重试边界。
- [Patchouli](../patchouli/README.md)更新使魔与运行时的职责、局部路由、接纳与关闭、错误和测试入口。[感知](../patchouli/perception.md)说明单话题检查如何触发和派发任务，以及原文计量与写作渲染的区别。
- [系统配置](../system/configuration.md)更新两个阈值的用途与生效时机，核对配置示例、开发线帮助和代码说明。保持与旧基线的扫描行为分开。
- 更新 [ROADMAP](../ROADMAP.md) 与计划索引，按实际结果核对后续草稿的依赖，移除已完成计划并登记归档索引。

## 8. 实施与收尾记录

起始提交为本分支上的 `ff8687ea`（基于 `dev/memory-redesign` 的 `1b321af0`）。

第一阶段 owner 已验收。第 3.5 节的测试命令通过 141 项；快速集的失败与起点相同（9 项基线失败），mypy 仍只有起点的 2 项错误，架构测试通过。实现中确定的做法：
- 计量 `progress_tokens` 与扫描 `ProgressRangeScan` 放在 `engines/perception/progress_ranges.py`。扫描逐页交入话题交互，只记每轮的积量与接收时间；结束时只在交入的末轮就是观察时确认的末轮时才给观察时刻。缺轮、越过截止位置或没有交到截止位置就结束时以 `ValueError` 拒绝。
- 余段只给首末位置，不另设类型；Lab 的输出写在 `pending`。
- Lab 的 `plan` 与 `write` 不再模拟旧的话题状态，输出去掉 `at` 与 `after_last_turn`。续跑沿用运行记录对代码版本的核对，新代码不会接上旧输出。

离线核对用开发实例导出的 239 个话题（1,566 轮）。`plan` 与 `write` 的路径划出的范围逐题相同。按原文计量共 22,288,220 token，按旧的生成视图估算为 11,023,723；范围（即模型调用）从 247 增至 353，其中单轮因积量独立成段的从 46 增至 100。最长的一轮原文约 166 万 token，生成视图约 4.3 万。强制截止时增加 185 段明确截止，余段清零。

变异检查：停顿让位于积量、停顿用大于等于、参数转义非 ASCII 字符、计入结构化调用的指令原文、负时间差取绝对值、忽略明确截止、写失败后继续下一段、样本结束当作停顿，对应测试都失败。偏差：第 3.5 节“单独改变阈值，核对已冻结范围保持不变”在纯计算中由调用方给出起点保证，没有单独写测试，留到第三阶段的运行时测试。

第二阶段 owner 已验收。第 4.4 节的测试命令通过 479 项；快速集的失败与起点相同（9 项基线失败），mypy 仍只有起点的 2 项错误。实现中确定的做法：
- `TopicWriter` 的构造签名不变，从装配交来的基础参数派生两份：都要求 JSON 输出，输出上限写进展为 16,384、命名为 4,096，其余参数（含温度）沿用基础参数。取值依据是 `deepseek-flash` 开启思考时的实际用量：日常实例 18 次命名的输出最多 551 token（中位 249），Lab 中 120 次写进展最多 4,350 token（中位约 1,400）。温度没有调整的依据，保持基础值。随附配置中 `patchouli.llm.max_tokens` 的注释补了一句，说明两项任务各自设定输出上限。
- 输出截断以 `ModelOutputTruncatedError` 报告，它是 `ModelProviderError` 的子类，与超窗错误同样的写法。截断在调用返回之后判断，所以不会触发调用级重试。

偏差：第 4.4 节原写“按不合格输出报告失败”。第 5.4 节要求截断不自动重试，而正文为空或格式不合格会重试，二者必须能区分，所以截断改用单独的错误类型，不归入 `JSONParseError` 或 `ValueError`。变异检查：命名改用写进展的参数、不检查截断、截断报成 `ValueError`、命名的参数不再沿用基础温度，对应测试都失败。

第三阶段初版 `ffee75c9` 已实现并完成初次验证。第 5 节的职责重构另行提交，见下一段。 以下仅记录初版结果。定向测试通过 532 项，快速集的失败与起点相同（9 项基线失败），mypy 仍只有起点的 2 项错误。
- 局部路由 `short_term.write_progress_entry` 换为 `short_term.request_progress`。拒绝函数与写作使魔共用参数检查 `check_progress_request`，不成立的参数在两边都先报 `ValueError`。阈值经 `PatchouliRuntime.perception_config` 取得，它与运行配置是同一个对象，积量阈值改动从下一次检查起生效。
- 短期运行时按话题保存带接纳序号的冻结任务、首项失败次数与下次尝试的单调时刻。写作使魔在绑定局部路由时经 `serve` 交来写成一项的方法；接纳与明确重试都在运行时持有的任务中进行，关闭时一并取消。重试间隔是常量 `(30, 300)`，时钟与等待可以注入。
- 写作使魔按环节把失败报成 `ProgressAttemptError`：取材时话题线程暂时不可用可以再试，原文缺失、接续冲突与读库失败不再试；生成时超窗与输出截断不再试，超时、提供商失败与输出不合格可以再试；提交开始后的失败都不再试。未预期的程序错误由运行时记下堆栈，首项停止自动尝试，其他话题照常。
- “这一项已经写成”在每次尝试开始时核对：短期库末条的范围与首项相同，并且时间线上末轮的依据相符，就按已写成移除。提交失败都会停止自动尝试，所以这只在提交结果查不清之后的明确重试中出现。
- 检查每页向话题系统读 20 轮。排队的写作以 `provider_retry=False` 调用写作者，每次尝试只调用一次模型；命名与 Lab 不变。

变异检查：增加第四次自动尝试、去掉划分之后的再次检查、不经短期库确认末项写成、未到期就再试、同题检查不经串行门、失败的首项被跳过、排队写作保留调用级重试、超窗也再试、已写成的首项重新生成，对应测试都失败。“入队之后调用方离开不撤回”由入队与返回之间没有等待保证，没有单独写测试；“检查期间末项写成”在运行时测试中以替身写作验证，没有经过真实分页。

第三阶段职责重构已实现、已验证，待 owner 验收。第 5.6 节的测试命令通过 548 项，连同架构测试 608 项；快速集的失败与起点相同（9 项基线失败），mypy 仍只有起点的 2 项错误。实现中确定的做法：
- 新增 `services/perception.py` 的 `PerceptionFamiliar`，由 `PatchouliRuntime` 装配，持有局部总线、感知配置（与运行配置是同一个对象）、观察时钟、同题串行门与在途检查。检查流程原样迁自初版的 `_plan`，截止参数由 `check_force_through` 校验；关闭后拒绝新检查时 `resource` 为 `perception`。
- `ShortTermFamiliar` 只持有短期运行时、写作者与局部总线，经 `runtime.store` 读库。`submit_progress_tasks` 先以 `check_progress_ranges` 核对范围，再按查询起点的同一规则确认已安排位置：运行时没有待办时读短期库，读库之后再向运行时核对一次，之后不再等待就整批入队。接不上时的冲突带回 `scheduled_until`。
- 短期运行时的 `scheduled_until`、`accept` 与 `retry_failed` 都不等待，运行时不再持有串行门与接纳任务，关闭只取消消费者；`serve` 接收 `write_progress_entry`。
- Patchouli 停止时先关闭感知，再关闭短期运行时与话题运行时。删去初版的 `PatchouliRuntime.perception_config` 与 `check_progress_request`。

变异检查：观察时刻在查询概况之后取、同题检查不经串行门、没有新范围也交付、关闭不取消检查、接纳时不从短期库重新确认起点、接受段间缺口、首项停止时仍交出起点，对应测试都失败。“尾段也按截止位置检查”是等价变异：只读到截止位置时余段已经止于截止位置，没有尾段可判断。读页失败、交付前取消与关闭时在等串行门或正在读原文的检查在感知的单元测试中验证；关闭的先后由 `PatchouliSystem` 的收尾步骤保证，没有单独写测试。
