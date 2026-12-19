---
title: 进展记录的触发、划批与串行生成队列
status: planned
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

**先根据原始交互与触发信号划出连续整轮，按范围冻结任务。每项任务出队后才读取已有进展和本段原文，成功写成一条。** 同一话题可以提前排入多项任务。新交互只参与后续划分，换模型、排队耗时和上一条正文的长短都不能改变已划范围。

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

1. 从连续已安排范围之后的第一轮开始。没有等待或执行中的任务时，从短期库末条的 `last_position + 1` 开始，空库从 1 开始。新段积量归零，不比较前一段末轮与本段首轮的时间差。
2. **先检查间隔。** 若下一轮与本段上一轮相隔超过时间阈值，先结束上一段，再把这轮作为新段首轮。
3. **再加入整轮。** 积量首次超过空间阈值，就在该轮结束本段。若到达明确要求的截止位置，尚有余段就封到该轮。相同位置只形成一项任务。
4. **检查尾段。** 只有读到与观察时刻配对的真实末轮，才检查尾段停顿。未触发的余段保留，不能把读完一页、样本结束或达到可读上限当成已经停顿。

时间与积量都用严格大于，恰好相等时该条件未满足。负时间差按零计，不按时钟重排。同一轮越过积量阈值又命中外部截止时，以积量说明边界，外部要求已由该范围满足。已形成的边界不因随后发生的停顿或重复请求改写原因。遇到缺轮或读取失败不能越过缺口。

### 3.5 回放与第一阶段验收

[Lab 回放](../../src/hivememory_lab/replay/short_term.py)的 `plan` 和 `write` 共用上述算法，沿用导出轮次的写入时间模拟接收时间。默认以末轮的接收时间作为观察时刻，样本结束不产生停顿。两个命令都可以用 `--force-tail` 明确要求整理到末轮。保留输入格式和输出的位置、积量、原因字段，原因沿用 `idle_timeout`、`volume_threshold`，明确截止用 `explicit`，不借用中期的手动沉淀。回放写作失败时记录失败范围并结束该题，不能把它并入下一批。旧输出与新运行分开保存，不混作同一次续跑。

迁走 Lab 这个最后的调用方后，删除只判断整段的 `advance_reason` 及其导出。保留中期沉淀的原因枚举、材料结构和旧日志解码。只调整两项进展阈值的配置说明，不改折叠与沉淀的计量。

在[感知引擎测试](../../tests/unit/engines/perception/)中分别逐轮、分多页和一次交付下表的原文。固定信号和观察时刻，核对相同的首末位置、原因和余段。调换模型、改变窗口与生成模板、修改工具展示上限、延迟执行，结果均不变。再单独改变阈值或增加用户请求，核对已冻结范围保持不变，后续材料按新条件划分。

| 输入 | 应得结果 |
|---|---|
| 第 9～11 轮于 10:00、10:04、10:08 收到，共 27,000。第 12 轮 10:44 到达，积量 6,000 | 两轮之间停了 36 分钟，先划出 9～11。不能先计第 12 轮再按 33,000 划批 |
| 第 13～15 轮各 9,000，间隔很短 | 从第 12 轮重新累计，到 15 共 33,000，划出 12～15 |
| 第 16 轮 10:58 收到，积量 500 | 11:00 和 11:28 观察均等待，11:28:01 可单独成段。若 11:00 已明确要求整理到 16，当时就成段 |

另验收首轮超量、时钟回拨、旧概况延迟使用、重复信号、无增量与跨页间隔。用同一份离线样本核对两种回放方式的尾段和长工具结果的积量。运行 `pytest tests/unit/engines/perception tests/unit/hivememory_lab tests/integration/hivememory_lab/replay tests/unit/system/test_patchouli_config.py -q`。本阶段不改变线上写作入口和存储，撤销本阶段提交即可回退。

## 4. 冻结一项任务，执行时装配材料（第二阶段）

划批后立即确定一项任务的范围。生成时只需按引用取回材料，等待期间不持有整份原文、进展目录、渲染结果或模型请求。一次任务只写一条，不能在出队后重新划批。

### 4.1 任务带什么

用不可变的短期生成任务表达 `belong_to`、`topic_id`、`first_position`、`last_position` 和 `reason`。首末位置为同一话题内的整轮闭区间。原因区分停顿、积量和外部要求，生成侧不按来源分支。无需复制旧 `TopicData`、建立独立任务编号或让话题系统记录加工状态。

例如 A 已提交到第 8 轮，可同时形成 A 的 9～13 和 14～18 两项任务。第二项排队时尚无第一项的正文。它需要在执行时读到刚刚写成的第 3 条进展，不能使用入队时的旧目录。第 19 轮即使已经收到，也不在这两项的依据里。

### 4.2 一项任务怎样写成

1. 从[短期库](../../src/hivememory/memory_library/short_term/store.py)读取该归属和话题的已有进展，核对实际末轮恰为任务起点减一。接不上就报告真实覆盖位置，不能自行改起点或跳过缺口。
2. 沿用[接续核对](../../src/hivememory/patchouli/services/short_term.py)，经 `topic.read_interactions` 一次取回任务范围。已有进展时同次多取上一条的末轮，只核对交互标识与末事件序号。缺失、越界或依据不符均在调用模型前失败。
3. 将已有进展和本段原文交给 [`TopicWriter`](../../src/hivememory/engines/perception/topic_writer.py)。沿用[生成材料的呈现规则](../../src/hivememory/engines/perception/material.py)，按真实轮号和事件次序组织一次消息。划批时读原文为计量，出队后回读为生成，两个时点允许各读一次。一次执行中不重复取材，提交复用本次取到的原始整轮。
4. 用读取时的末条、任务范围内的原文和正文追加一条进展。编号、原文依据和覆盖位置由 Store 核对。只有追加成功或按原编号确认本次提交已写成，才推进覆盖位置。`written_at` 记录实际写成时间。

### 4.3 模型只影响写作

沿用 [Patchouli 的装配](../../src/hivememory/patchouli/runtime/core.py)，实例内共用一份 [`BaseLLMService`](../../src/hivememory/infrastructure/llm/base.py)。话题命名与进展写作各自从基础请求参数派生本次调用的参数，保留现有 JSON 输出、采样、输出上限与时限。单次调整只影响本次请求，不修改基础值，不新增模型配置，不调整 Gateway 和 Alice 的装配。只在执行时使用这些参数。暂时保留现有渲染归属，[跨层表达](../ideas/memory-compiler-cross-layer-views.md)另行考虑。

模型窗口和历史进展长度不参与触发、划批或入队。即使单轮极长或目录持续增长，也照原范围执行。提供商报告超窗、生成超时、明确报告输出截断（如 `finish_reason=length`）或正文校验失败时按写作失败处理，不得缩短范围、拆成多条、跳过首轮或清空旧进展。即使换模型重试，原任务的起止位置也不随之变化。沿用[现有调用重试规则](../../src/hivememory/infrastructure/llm/base.py)，超窗不重试，其他允许的调用重试不产生第二项任务。

### 4.4 第二阶段的交付与验收

现有按范围入口把显式给出的首末位置交给单项执行过程，保留现有返回值、同题互斥、取消与关闭行为。这一阶段不引入队列。以[短期写作集成测试](../../tests/integration/patchouli/test_short_term_writing.py)核对池外写作、接续冲突、原文不符和提交结果核对。预先固定两项任务，执行之间追加原文，确认第二项读到第一项进展且没有带入新原文。用[模型替身](../../tests/unit/engines/perception/test_topic_writer.py)验证命名与进展参数互不污染，长目录和实际超窗均不会改动任务边界。

运行 `pytest tests/unit/engines/perception tests/unit/memory_library/short_term tests/unit/patchouli tests/integration/patchouli/test_short_term_writing.py -q`。此时单次执行可独立验收，尚未改变排队行为。撤销本阶段提交保留第一阶段算法和已写成的进展。

## 5. 一个加工入口，一条串行队列（第三阶段）

### 5.1 一次请求可以形成多项任务

`ShortTermFamiliar` 对其他使魔只提供一个经 Patchouli 局部总线调用的加工入口。普通检查、积压接续和外部明确要求只在触发输入上有区别。感知或手动调用方无需自行推算起点、读取进展或查询队列。触发解释归纯计算，取材与业务编排归使魔，排队、执行与关闭归短期运行时。话题系统只接收交互并提供概况和原文。

[局部契约](../../src/hivememory/patchouli/contracts/local_routes.py)定为 `short_term.request_progress(topic_id, *, belong_to, force_through=None)`。短期使魔读取该 Workspace 的 `topic.list_overviews("by_id", topic_id=topic_id, belong_to=belong_to)`，按第 3.2 节配对观察时刻和末轮。一次请求只确定一次观察范围。

| `force_through` | 处理范围 |
|---|---|
| 省略或 `None` | 检查到当时的末轮，只按自然条件划分 |
| `"latest"` | 整理到本次确认的末轮，等待期间不追到更新的位置 |
| 正整数 N | 只检查到第 N 轮，并把 N 作为明确截止。不在 1 到末轮之间时以 `ValueError` 拒绝 |

返回本次新接纳的整轮闭区间，按顺序给出 `(first_position, last_position)` 的元组序列。话题不存在时报告 `ResourceNotFoundError`。在空话题上检查或整理到当前末轮时返回空元组。没有触发、截止位置已覆盖或已安排时也返回空元组。明确要求也不能拆开已冻结任务。接纳后要核实是否写成，以短期库为准。

[当前局部路由](../../src/hivememory/patchouli/contracts/local_routes.py) `short_term.write_progress_entry` 成功时交付已提交的条目。随[绑定](../../src/hivememory/patchouli/runtime/route_bindings.py)和调用测试一起更替，原有的按范围写作留作内部执行过程，不给同一个路由名赋予两种成功含义，不保留绕过队列的第二个写入口。停用、开库故障、缺写作者继续在启动时绑定拒绝函数，关闭中也以现有原因拒绝。删除同题忙时的 `short_term_busy` 拒绝。不在本次增加 HTTP、MCP 或用户命令。

### 5.2 区分已经安排和已经写成

[`ShortTermRuntime`](../../src/hivememory/patchouli/short_term/runtime.py) 为一个 Patchouli 实例维护一条进程内 FIFO 和一个异步消费者。不同 Workspace、不同话题和同题多项都按接纳顺序执行。短期使魔提供执行单项任务的方法，运行时在有待办时启动消费者，队空就退出。检查队空和释放消费者名额之间不等待。话题命名不排这条队。无需专用线程、每题一个写作任务、任务历史表或中期 WorkQueue。

- **已写成**看短期库末条。**已安排**还要算上该话题正在执行和排队的连续范围。已写到 8、9～13 在写、14～18 在等，下一次划分从 19 开始。没有已安排任务才直接从库中末条接续。队列中的范围不计作已交付进展。
- 用现有[按键串行门](../../src/hivememory/components/serial_gate.py)串行处理同一 `(belong_to, topic_id)` 的检查和登记。消费者不持有这道门。先看已安排的末项，没有时读短期库。若已写成或已安排的末轮超过核实的话题末轮，报告 `progress_timeline_mismatch`，不能把缺失的原文当作已追平。再经 `topic.read_interactions` 分页读取未安排的原文，每页计量后释放，只保留划出的范围和跨页计算所需的数值。本次未触发的余段下次从头计量。
- 若检查期间原先的末项已执行完毕或被撤销，先重读短期库核对起点。接不上时报告 `progress_not_contiguous`，不能按失败任务的末轮接续。最后检查关闭标记，把本次全部范围一次放入队尾，中间没有异步等待。不同话题按实际入队顺序执行。分页读取失败、核对失败或入队前取消，本次一项都不接纳。关停期间的请求在读下一页或入队前退出。
- 每项取出后执行第 4 节，等到提交结果核对完毕或失败收尾后再取下一项。新交互不扩写已接纳任务。顺序为 A 的 9～13、B 的 4～8、A 的 14～18 时，B 在两次 A 之间执行，第二项 A 取得第一项 A 新写的进展。

### 5.3 失败、关闭与重启

若 A 的 9～13 写作失败，覆盖仍止于 8。撤销尚未执行的同题后续任务，释放对应的已安排范围。原文保持可读，B 等其他话题按原相对顺序继续。提交结果不明时先核对短期库，不能按调用方是否收到回复决定重写。没有查清就停止该题，不继续调用模型。后续显式请求先读库，能确认真实末条后才重新划分，不自动循环重试。

局部请求返回后，后台写作失败由消费者记录。记录归属、话题、范围、失败阶段和原因，不写入原文或提示词。预期的取材、生成和提交失败按题收尾。取消沿关闭路径传播，未预期的程序错误要暴露给运行时，不能当作空结果悄悄跳过。

[关闭](../../src/hivememory/patchouli/system.py)时先停止接纳和取下一项，放弃尚未开始的内存任务。当前项在提交前可以取消，已开始提交时等提交与核对结束。检查中的请求与消费者全部退出后再关闭短期库，最后关闭话题运行时。停用或开库失败时不启动消费者。调用方在入队后取消等待，已接纳任务仍按原范围执行。启动中途失败或被取消沿用 Patchouli 的统一关闭路径。

队列及已安排位置不落盘。重启后显式检查可以凭已写成进展、话题原文与相同条件重算尚未完成的自然边界。**原文不能证明曾有手动要求。** 尚未写成的外部截止在失败撤销或重启后需要重新提供，本阶段不承诺可靠重投或跨重启保留人工请求。已提交的范围不得重复追加，未提交的模型调用可能重做。

### 5.4 第三阶段的交付与验收

- 用[可控的模型等待点](../../tests/unit/patchouli/short_term/test_runtime.py)暂停首项，提前排入同题后续与其他话题的任务。核对最多一项生成、严格按入队顺序执行、同一观察重复提交不重叠、新增材料仍可接收。在跨页期间让前项提交或失败，另验证读下一页失败、关闭或取消时的整次接纳结果。不得用固定休眠推断执行完毕。
- 在隔离话题库与短期库中按第 1 节的完整批次与不足阈值的尾段验证自然触发和外部要求。换出话题、改变模型、延迟执行，核对任务边界与最终条目的原文位置。第一项失败后同题后续不得调用模型，其他话题继续。检查调用方入队后离开仍然写成。分别在等待执行、生成中和提交中关闭，重开后从真实进度接续。
- 运行 `pytest tests/unit/patchouli tests/integration/patchouli tests/unit/system/test_lifecycle.py -q`，用 `uv run --no-sync mypy --warn-unused-ignores src scripts/typecheck_bus_routes.py` 核对局部路由和绑定。回退本阶段时一并回退绑定和调用契约，恢复显式指定范围的单次执行，保留已提交条目和话题原文。

## 6. 兼容、风险与最终验收

本次只改变内部加工入口和 Lab 的划分行为。短期记忆默认关闭。话题原文、短期库表结构、已有进展及其编号均不迁移，旧条目不按新规则重算。话题的六条局部路由、公共路由、事件和前台行为不变。沿用 [ADR-0002](../architecture/decisions/0002-unique-identities-and-minimal-concurrency.md) 的并发约束，队列只调度短期生成，交互提交仍然直接交给话题系统。

严格串行时慢任务会延迟后续话题，长工具输出可能让单轮独立成批，超窗则可能持续阻塞该题。用第 1 节的积压和长日志样本观察任务数、调用量、等待与失败。周期扫描、脏数据追踪、首次启动自动回溯、并行调度、持久化任务恢复、轮内切分、进展滑窗、前台读取与中期交接均不在本次范围内。

按[分阶段实施与验收](./README.md#分阶段实施与验收)逐阶段提交，验收通过后再推进。最后用隔离实例、可控时钟和模型替身走一次完整链路。以第 1 节的逐轮与积压两种输入对照 Lab、局部路由和最终入库的四段原文位置。再将尾段改为明确截止，验证接纳后新增的交互不会混入。重开两份库核对已有条目不重写，停用短期记忆时话题仍能接收原文。重跑三个阶段的检查，核对旧契约的测试已随行为调整。

## 7. 文档收尾

按[晋升门禁](../DOCUMENTATION.md#27-开发分支设计稿晋升门禁)在实施收尾时更新下列文档。

- [短期记忆](../architecture/short-term-memory.md)说明一次整理怎样形成多条进展、排队和写成的区别、失败与恢复。
- [Patchouli](../patchouli/README.md)更新局部路由、接纳与关闭职责、错误和测试入口。[感知](../patchouli/perception.md)说明原文计量与写作渲染的区别。
- [系统配置](../system/configuration.md)更新两个阈值的用途与生效时机，核对配置示例、开发线帮助和代码说明。保持与旧基线的扫描行为分开。
- 更新 [ROADMAP](../ROADMAP.md) 与计划索引，按实际结果核对后续草稿的依赖，移除已完成计划并登记归档索引。
