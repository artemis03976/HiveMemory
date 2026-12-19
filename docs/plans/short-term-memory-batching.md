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

评测 A 已整理到第 8 轮。重新启用短期记忆时，第 9～28 轮都已写进话题时间线，合计约 14 万 token。用户可能希望后台接续整理，也可能明确要求“把刚才的讨论整理一下”。即使写作者还在忙，短期记忆也应该能确定哪些轮次属于同一条进展。

**先根据原始交互与触发信号划出连续整轮，按范围冻结任务。轮到执行时才读取已有进展和本段原文，确认写成一条后移除任务。** 同一话题可以提前排入多项任务。新交互只参与后续划分，换模型、排队耗时和上一条正文的长短都不能改变已划范围。

例如每轮材料估算为 7,006 token，间隔都很短，空间阈值为 32,768。四轮合计 28,024，第五轮达到 35,030。即使第一条尚未生成，也可以依次确定第 9～13、14～18、19～23、24～28 轮四项任务。若只收到第 26 轮且末尾刚有活动，自然触发只划到 23。此时用户明确要求整理到第 26 轮，就再形成第 24～26 轮这一项。

## 2. 现有链路缺少什么

按 2026-12-18 开发分支提交 `1b321af0` 核对。

- [话题系统](../patchouli/README.md#35-读取话题概况增量与按位置回读)已有概况和按位置回读。[短期写作入口](../../src/hivememory/patchouli/services/short_term.py)能核对上一条依据、写指定范围并确认提交，但首末位置仍由调用方提供。[短期运行时](../../src/hivememory/patchouli/short_term/runtime.py)同题忙时立即拒绝，跨题可以并行。
- 旧[触发判断](../../src/hivememory/engines/perception/models.py)只回答整段积压是否值得处理。[旧计量](../../src/hivememory/engines/perception/memory_perception_engine.py)根据生成视图估算，工具截断和展示格式会影响结果。[回放工具](../../src/hivememory_lab/replay/short_term.py)还把样本结束视为无限长停顿。运行中的话题随时可能继续。
- [局部绑定](../../src/hivememory/patchouli/runtime/route_bindings.py)已在启动时区分停用、开库失败、没有写作者和能够写作。开发线尚无生产调用方持续发起进展写作。短期记忆可以先在一个明确指定的话题上验证整个过程，无须启动感知扫描、中期记忆或前台读取。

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

### 5.1 一个加工入口

`ShortTermFamiliar` 经 Patchouli 局部总线提供 `short_term.request_progress(topic_id, *, belong_to, force_through=None, retry_failed=False)`。使魔负责取材、调用划批算法和执行单项写作，短期运行时负责接纳、调度、重试与关闭。调用方无须计算起点、读短期库或查询队列。

| 请求 | 本次做什么 |
|---|---|
| 普通检查 | 只按自然条件划分。实时交互和积压共用这一条路径 |
| `force_through="latest"` 或正整数 N | 将本次确认的末轮或第 N 轮作为明确截止，保留此前的自然边界。N 超出 1 到末轮的范围时以 `ValueError` 拒绝 |
| `retry_failed=True` | 只唤醒已停止自动尝试的首项，沿用原范围，不接纳新材料。同时指定 `force_through` 时以 `ValueError` 拒绝 |

返回本次安排执行的整轮闭区间序列 `((首位置, 末位置), ...)`，只确认接纳。明确重试只返回被唤醒的那一项。若没有需要明确重试的首项（包括正在执行或等待到期），返回空元组，不重置次数或提前执行。写成以短期库为准。

[现有局部路由](../../src/hivememory/patchouli/contracts/local_routes.py) `short_term.write_progress_entry` 返回已提交的条目。与[绑定](../../src/hivememory/patchouli/runtime/route_bindings.py)和调用测试一起换为新契约，按范围写作只留作内部执行过程。停用、开库故障、缺写作者仍在启动时绑定拒绝函数，关闭中沿用原有拒绝原因。同题有任务时不再一律以 `short_term_busy` 拒绝。不增加管理路由、HTTP、MCP 或用户命令。

### 5.2 一次接纳，按话题保存已安排的范围

[短期运行时](../../src/hivememory/patchouli/short_term/runtime.py)只为有待办的 `(belong_to, topic_id)` 保留任务序列、首项已失败的次数和下次可尝试的时刻。任务保留接纳先后，同一次接纳按位置排序。**首项是下一条要写的进展，末项给出已安排位置，短期库末条给出已写成位置。** 只有首项会被尝试，后续各项无需单独记录状态，序列清空就移除该题。

普通检查和明确截止按以下步骤接纳。

1. 用现有[按键串行门](../../src/hivememory/components/serial_gate.py)串行处理同题请求，消费者执行写作不占用这道门。关闭中拒绝接纳。首项需要明确重试时，拒绝为该题追加任务，以 `ResourceUnavailableError`（`resource=short_term`，`reason=progress_retry_required`）说明原因。话题系统仍接收新交互，恢复后另行检查新增材料。
2. 经 `topic.list_overviews("by_id", topic_id=topic_id, belong_to=belong_to)` 按第 3.2 节确认一次观察范围。话题不存在时报 `ResourceNotFoundError`。若有待办，从末项之后继续，否则从短期库末条之后继续。已安排或已写成的位置超过实际末轮时报告 `progress_timeline_mismatch`。
3. 经 `topic.read_interactions` 分页计量未安排的部分，读完一页就释放原文。没有触发、话题为空或截止位置已覆盖或已安排时返回空元组。未触发的余段留给下次重新计量。等待自动重试时可以接纳后续范围，但不能改变首项的次数或到期时间。
4. 若分页期间原来的末项已写成，重读短期库核对起点，接不上时报告 `progress_not_contiguous`。再次检查关闭和首项是否需要明确重试，随即整批入队，中间不等待。分页失败、核对失败或入队前取消，本次一项都不接纳。调用方入队后离开不撤回任务。

### 5.3 一个消费者只选择可执行的首项

每个 Patchouli 实例最多有一个短期生成消费者。跨 Workspace 和话题，只在可执行的首项中选择最早接纳的一项。按第 4 节执行，重试时保留原接纳顺序。**提交确认后才移除首项并清零该题的尝试记录。** 前项失败、等待重试或需要人工处理时，后项都不能越过它。话题命名不占用这个消费者。

延迟用单调时钟计算，与划批使用的接收时间无关。没有可执行项时等最近一次重试到期。新任务、明确重试和关闭都能提前唤醒消费者。既无可执行项也无到期时间时退出，保留等待明确重试的序列。检查与退出之间不等待，新任务或明确重试到来时若没有消费者就启动一个。无需轮询、每题定时协程或中期 WorkQueue。

### 5.4 失败后重试哪一项

每次尝试按原范围重新核对和取材，不重新划批。可重试的失败按以下间隔再试。首次失败后等 **30 秒**，第二次失败后等 **5 分钟**，第三次失败后停止自动尝试。延迟从本次失败时算起，到期后首项重新参与选择。不新增配置。

| 失败发生在哪里 | 怎样处理 |
|---|---|
| 提交前，话题线程暂时满载、模型提供商失败、生成超时、正文为空或格式不合格 | 按上述次数延迟重试同一首项 |
| 明确超窗、输出截断、原文缺失、接续冲突或无法读库 | 直接停止该题的自动尝试，记录原因，保留范围 |
| 提交结果不明 | 沿用 [Store 按原编号回读](../../src/hivememory/memory_library/short_term/store.py)。确认本条已写成就放行后项。确认未写成、同号冲突或仍无法核实时都保留首项，不能自动重放生成 |

排队的进展写作每次尝试最多调用一次 `BaseLLMService.complete`，不再叠加[调用级立即重试](../../src/hivememory/infrastructure/llm/base.py)。从首次执行到耗尽，每项最多发起三次模型调用。话题命名、Lab 和其他调用方保留原行为。不细分供应商错误，现有 `ModelContextWindowExceededError` 优先于一般 `ModelProviderError` 判断。代价是某些配置错误也会用完有限次数。

首项已失败且没有下次尝试时间，就等待明确重试，无需另设暂停状态。新交互、普通检查和强制截止都不能清零次数。`retry_failed=True` 在同题串行门内只重置这一项的次数和等待时间，唤醒同一消费者。唤醒不会直接调用模型。

明确重试时，消费者在执行第 4.2 节之前先核对上次是否已经写成，复用这次读取的短期库结果。若相应编号已有条目且范围、原文依据一致，按库中事实接续，不再生成。确认未提交且仍能接续才重做原任务。冲突或仍查不清时继续保留首项，不调用模型。

消费者记录失败的归属、话题、范围、阶段、原因、尝试次数及下次尝试时间，不记录正文或提示词。取消沿关闭路径传播，程序错误交给运行时报告，不能当作提供商失败反复执行。

### 5.5 关闭与重启

[关闭](../../src/hivememory/patchouli/system.py)时先停止接纳和取下一项，立即唤醒等待中的消费者，不等重试到期。当前项在提交前可以取消，已开始提交时等提交与核对结束。检查中的请求与消费者全部退出后再关闭短期库，最后关闭话题运行时。停用或开库失败时不启动消费者。启动中途失败或被取消沿用 Patchouli 的统一关闭路径。

**冻结范围保留到写成或短期运行时关闭。** 待办、尝试次数和等待时间均不落盘。重启后显式检查从短期库真实末条接续，以同样的条件重算自然边界。未写成的人工截止需重新提供。中断前未提交的模型调用可能重做，已写成的范围不得重复追加。

### 5.6 第三阶段的交付与验收

- 在[短期运行时测试](../../tests/unit/patchouli/short_term/test_runtime.py)用可控时钟和模型等待点演练 A1、A2、A3、B1。验证同一时刻最多一项执行，B1 在 A1 等待时仍可开始，A1 到期后自动尝试原范围。无新交互也能恢复，未到期不空转。用信号推进测试，不用固定休眠。
- 在[写作集成测试](../../tests/integration/patchouli/test_short_term_writing.py)核对 A2 读到 A1 的新正文。让 A1 连续失败，核对最多三次模型调用。新增交互不重置次数。明确重试后仍按原三段写成，A3 的截止仍是 22。超窗和接续错误不自动重试，提交不明时先核对、无重复写入。
- 核对同题并发检查不重叠，跨页期间末项写成仍能接续，首项耗尽则整批拒绝。验证重复唤醒不并发执行，入队后调用方取消不撤回工作。覆盖读页失败、入队前取消、等待重试中关闭、生成与提交中关闭、重开后接续，以及短期不可用时话题照常接收。
- 运行 `pytest tests/unit/engines/perception tests/unit/patchouli tests/unit/memory_library/short_term tests/integration/patchouli tests/unit/system/test_lifecycle.py -q`，用 `uv run --no-sync mypy --warn-unused-ignores src scripts/typecheck_bus_routes.py` 核对路由和绑定。回退本阶段时一并回退绑定和进展写作的重试方式，恢复第二阶段按指定范围单次执行的入口，保留已提交条目和话题原文。

## 6. 兼容、风险与最终验收

本次调整内部加工入口、短期写作调度和 Lab 的划分行为。短期记忆默认关闭。话题原文、短期库表结构、已有进展及其编号均不迁移，旧条目不按新规则重算。话题的六条局部路由、公共路由、事件和前台行为不变。沿用 [ADR-0002](../architecture/decisions/0002-unique-identities-and-minimal-concurrency.md) 的并发约束，队列只调度短期生成，交互提交仍然直接交给话题系统。

正在调用模型的慢任务会延迟其他话题，等待重试不占用生成名额。长工具输出可能让单轮独立成批，超窗或重试耗尽会阻塞该题，直到明确重试或运行时关闭。用第 1 节的积压和长日志样本观察任务数、调用量、等待与失败。周期扫描、脏数据追踪、首次启动自动回溯、并行调度、任务历史与持久化恢复、供应商错误细分、轮内切分、进展滑窗、前台读取与中期交接均不在本次范围内。

按[分阶段实施与验收](./README.md#分阶段实施与验收)逐阶段提交，验收通过后再推进。最后用隔离实例、可控时钟和模型替身走一次完整链路。以第 1 节的逐轮与积压两种输入对照 Lab、局部路由和最终入库的四段原文位置。再将尾段改为明确截止，验证接纳后新增的交互不会混入。重开两份库核对已有条目不重写，停用短期记忆时话题仍能接收原文。重跑三个阶段的检查，核对旧契约的测试已随行为调整。

## 7. 文档收尾

按[晋升门禁](../DOCUMENTATION.md#27-开发分支设计稿晋升门禁)在实施收尾时更新下列文档。

- [短期记忆](../architecture/short-term-memory.md)说明一次整理怎样形成多条进展、排队和写成的区别、同题接续和重试边界。
- [Patchouli](../patchouli/README.md)更新局部路由、接纳与关闭职责、错误和测试入口。[感知](../patchouli/perception.md)说明原文计量与写作渲染的区别。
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

第二阶段已实现、已验证，待 owner 验收。第 4.4 节的测试命令通过 479 项；快速集的失败与起点相同（9 项基线失败），mypy 仍只有起点的 2 项错误。实现中确定的做法：
- `TopicWriter` 的构造签名不变，从装配交来的基础参数派生两份：都要求 JSON 输出，输出上限写进展为 16,384、命名为 4,096，其余参数（含温度）沿用基础参数。取值依据是 `deepseek-flash` 开启思考时的实际用量：日常实例 18 次命名的输出最多 551 token（中位 249），Lab 中 120 次写进展最多 4,350 token（中位约 1,400）。温度没有调整的依据，保持基础值。随附配置中 `patchouli.llm.max_tokens` 的注释补了一句，说明两项任务各自设定输出上限。
- 输出截断以 `ModelOutputTruncatedError` 报告，它是 `ModelProviderError` 的子类，与超窗错误同样的写法。截断在调用返回之后判断，所以不会触发调用级重试。

偏差：第 4.4 节原写“按不合格输出报告失败”。第 5.4 节要求截断不自动重试，而正文为空或格式不合格会重试，二者必须能区分，所以截断改用单独的错误类型，不归入 `JSONParseError` 或 `ValueError`。变异检查：命名改用写进展的参数、不检查截断、截断报成 `ValueError`、命名的参数不再沿用基础温度，对应测试都失败。
