---
title: 短期记忆库与独立运行时
status: active
owner: patchouli
scope: short-term-memory-store-and-runtime
depends_on: []
updates:
  - README.md
  - docs/PROJECT.md
  - docs/patchouli/README.md
  - docs/patchouli/memory-library.md
  - docs/patchouli/perception.md
  - docs/architecture/short-term-memory.md
  - docs/system/configuration.md
  - docs/system/attachments.md
  - docs/workspace/identity-and-authorization.md
  - docs/help/setup.md
  - docs/frontend/desktop-client.md
code_paths:
  - src/hivememory/memory_library/short_term/
  - src/hivememory/memory_library/__init__.py
  - src/hivememory/core/models/identity.py
  - src/hivememory/core/models/interaction.py
  - src/hivememory/core/models/topic.py
  - src/hivememory/core/errors/resources.py
  - src/hivememory/patchouli/services/
  - src/hivememory/patchouli/contracts/local_routes.py
  - src/hivememory/patchouli/runtime/core.py
  - src/hivememory/patchouli/runtime/bridge.py
  - src/hivememory/patchouli/runtime/route_bindings.py
  - src/hivememory/patchouli/short_term/runtime.py
  - src/hivememory/patchouli/system.py
  - src/hivememory/components/bus/arguments.py
  - src/hivememory/components/cancellation.py
  - src/hivememory/engines/perception/topic_writer.py
  - src/hivememory/engines/perception/material.py
  - src/hivememory/engines/perception/fold_summary.py
  - src/hivememory/system/assembler.py
  - src/hivememory_lab/replay/short_term.py
  - src/hivememory/config/patchouli.py
  - src/hivememory/config/runtime.py
  - src/hivememory/system/running_config.py
  - src/hivememory/server/__main__.py
  - configs/config.yaml
related_contracts:
  - docs/patchouli/README.md
  - docs/patchouli/memory-library.md
  - docs/architecture/short-term-memory.md
  - docs/system/configuration.md
last_reviewed: 2026-12-18
---

# 短期记忆库与独立运行时

## 1. 给定第 9～13 轮，写下一条可核对的进展

评测 A 已整理到第 8 轮。用户换去处理别的工作，A 离开了话题池。现在已经知道要整理 A 的第 9～13 轮。即使中期记忆和自动扫描都关闭，Patchouli 也应能取回这五轮，结合已有进展写成一条新记录。重启后，单凭话题和条目编号就能核对它当时的依据。

**短期记忆可以按配置独立启停。给定一个确定的整轮范围，一次写作只追加一条完整进展。** 即使启用的短期库损坏，话题系统也能独立启动，继续接收、命名与回读。短期库恢复后能从已有进度显式接续，无须依赖话题池的驻留记录。

## 2. 现有进展为什么不能独立写成

按 2026-12-18 的开发分支提交 `0d304b3f` 核对。Patchouli 已能[按 Workspace、话题及首末位置回读整轮交互](../patchouli/README.md#35-读取话题概况增量与按位置回读)，包括池外话题。[开发线](../patchouli/README.md#43-开发线上装配的能力)没有装配旧感知与短期存储。旧进展维护 `topic_maintenance.py` 从完整的 `TopicData` 取得上次末端之后的全部材料，写成时还要找得到驻留话题。[旧日志](../../src/hivememory_lab/legacy/topic_log.py)把进展和原文保存在一起。恢复这条路径会重新让话题池决定哪里能写进展。

原文由话题系统保管，短期记忆只保存它对这段工作的判断和指向原文的依据。何时开始写、一次取几轮均由调用方决定。旧短期存储与旧加工链路已经被话题系统和本计划取代，先把它们删除，再在空出的位置建新的短期库，新实现不为旧实现保留兼容。

同一 PR 按第 3～6 节依次实施。各阶段独立验证、提交，按[阶段验收规则](./README.md#分阶段实施与验收)等 owner 验收后再继续。

## 3. 清出短期存储的位置（第一阶段）

开发线自话题系统独立接入起，组合根就不再构造旧感知与旧短期存储，生产代码里只剩包的导出和 Lab 短期回放还在引用。**这一阶段删除这条旧链路，把 `memory_library/short_term/` 整个让给新的短期库。** 只删除不再有使用方的代码，不改变保留代码的行为。

### 3.1 删除、移动与保留

| 处理 | 内容 | 理由 |
|---|---|---|
| 删除 | 旧存储端口、旧 `ShortTermMemoryStore`、`JsonlShortTermStorage`（见删除前的 `3ef82096`），以及 `memory_library` 包对它们的导出 | 交互原文已由话题时间线保存，进展改由本计划的短期库保存 |
| 删除 | `patchouli/services/` 中的感知、话题生命周期、话题维护与驻留工作集（`perception.py`、`topic_lifecycle.py`、`topic_maintenance.py`、`topic_working_set.py`），以及包对它们的导出 | 只在旧存储上运行。接收、命名与话题池已由话题系统承担，扫描、加工与沉淀由后续工作重新设计 |
| 移到 Lab | 旧话题日志的读取 `topic_log.py` | 只剩离线迁移旧日志与 Lab 短期回放使用，生产代码不再读旧格式（第 3.2 节） |
| 保留 | `TopicData`、`LogicalBlock`、`TopicFold`、`TopicProgressEntry`、`TopicSettleMaterial` 等核心话题类型，以及 `engines/perception` 中的感知引擎、折叠摘要写作者与触发判断 | 保留不装配的中期生成、记忆编译器、Artifact、服务端模型与 Lab 仍在使用。它们的去留随中期生成与短期加工的重新设计决定 |

未挂载的局部路由声明（如 `topic.get`、`topic.fold`）与中期生成的装配代码保持原样。

### 3.2 旧日志读取移到 Lab

生产代码中已经没有读取旧日志的地方：话题系统发现话题根目录下留有旧日志时，只按文件后缀拒绝启动，不解码。`topic_log.py` 移到 `src/hivememory_lab/legacy/topic_log.py`，只保留解码和回放成 `TopicData` 的部分，去掉只有旧存储使用的编码。它继续使用核心话题类型；Lab 导入 HiveMemory，HiveMemory 不导入 Lab。模块说明只写它供离线读取旧版话题日志使用。

[Lab 短期回放](../../src/hivememory_lab/replay/short_term.py)与测试辅助改从新位置导入。日常实例完成旧日志迁移后删除这份读取，由 Todo 跟踪（第 7 节）。

### 3.3 测试的去留

- **只验证旧链路的测试随之删除**，包括旧存储、JSONL 实现、感知、话题生命周期、话题维护与驻留工作集的测试，[测试辅助](../../tests/helpers/topics.py)中搭旧链路的 `build_topic_harness` 与 `make_topic_services`，旧集成测试夹具（`3ef82096` 中的 `tests/integration/patchouli/conftest.py`）中使用它们的部分，以及[系统验收夹具](../../tests/e2e/system/conftest.py)对它们的引用。
- **借旧存储为保留代码提供 `TopicData` 的测试改用测试替身**：例如写入意图与读取缓存、记忆任务接口以及[生成链路的测试辅助](../../tests/helpers/generation_bus.py)。替身只按归属和话题交出 `TopicData`，这些测试继续守护保留的代码。
- **依赖旧加工流程才能成立的用例随旧链路删除**：例如中期生成流水线中先经旧维护写进展、再沉淀的场景。交付时逐项列出，重新接入中期生成时再补。
- 旧日志读取的测试随模块移到 `tests/unit/hivememory_lab/`。

### 3.4 第一阶段的交付与验收

- 运行 `pytest tests/unit/hivememory_lab tests/integration/hivememory_lab -q`：旧日志仍能解码并回放成原有的 `TopicData`，Lab 短期回放的 `topics` 与 `plan` 子命令照常工作。
- 运行[话题系统读取](../patchouli/README.md#35-读取话题概况增量与按位置回读)的定向测试与 CI 等价的快速集，和起点逐项对照：话题接收、命名与回读照常工作，失败项只允许是起点已有的基线失败。全量 mypy 不新增错误，架构测试通过。交付说明列出删除与改用替身的测试。
- 回退本阶段时撤销删除提交即可，不涉及任何数据。

## 4. 独立保存进展及其依据（第二阶段）

**短期库以一条进展为存储单位。** 评测 A 的第 2 条写到第 8 轮，记着“两组实验初步显示提升”。第 3 条覆盖第 9～13 轮，写下“发现两组实验读了旧缓存，需要重跑”。第 2 条仍然保留，读者可以核对当时为什么得出了那个判断。第 14 轮即使已经到达，也只在话题时间线上，短期库不为它预写一条待办。

### 4.1 一条进展保存什么

沿用[进展条目](../../src/hivememory/core/models/topic.py)记录工作变化、[指回原文](../ideas/short-term-memory-and-context-compaction.md#2-进展如何接上原文)的语义。**短期库唯一需要持久化的业务实体是 `ProgressEntry`。** 条目平铺保存，以 Workspace、话题和条目编号共同定位，无须另分配 UUID。同一话题标识在不同 Workspace 下可以各有一份进展目录，每次存取都显式限定 [Workspace 归属](../../src/hivememory/core/models/identity.py)。

| 内容 | 字段 | 约束 |
|---|---|---|
| 所属话题与编号 | `topic_id`、`entry_number` | 在同一 Workspace 的同一话题内从 1 连续追加。编号稳定，读目录的一部分时也不重排 |
| 正文与写成时间 | `text`、`written_at` | 正文去除首尾空白后非空。写成时间用 Unix 秒，区别于交互发生时间和话题首次接收时间。条目按编号排序 |
| 覆盖的整轮范围 | `first_position`、`last_position` | 话题内从 1 起的非空闭区间。单独读第 3 条就能取第 9～13 轮，无须先读第 2 条 |
| 原文依据 | `from_interaction_id`、`to_interaction_id`、`to_event_seq` | 取实际首末交互的标识和末轮最后一个事件的原始序号，保留来源序号的起点和间隔 |

位置用于直接回读，交互标识与事件序号用于核对回读的两端。[交互](../../src/hivememory/core/models/interaction.py)可以没有用户消息，首个事件的序号也允许非零。整轮覆盖从首轮实际的第一个事件开始，无须另存起始序号。覆盖表示整理过这段材料，允许省略不影响进展的细节。

`ProgressEntry` 与 `TopicOverview` 一样定义在核心话题模型中，与旧的 `TopicProgressEntry` 暂时并存。后者按交互前缀长度和轮次标识定位，只剩保留的中期生成材料、提示词和服务端模型在用，已经没有写入方。两者的合并随中期生成的重新接入决定，由 Todo 跟踪（第 7 节）。

**已写成的条目是当时认识的历史记录。** 在另有明确的记忆维护策略之前，只追加、不改写、不自动删除。换出、后来推翻结论或移出某个读者的窗口，都不改变旧条目、编号和原文范围。目录和活跃窗口可以从条目重新组织，从原文重新调用模型却不能还原当时的判断。本次不实现滑动窗口。

### 4.2 怎样从末条进展接续

**每次成功整理都产生一条非空进展，每条进展都紧接上一条。** 即使结论没变，“又复测三次，结果与上次一致”也能交代这段工作。空白输出算失败，不写空条目，也不允许只推进位置。这样就能沿用 [`recorded_until` 的计算方式](../../src/hivememory/core/models/topic.py)，从末条直接取得连续整理到的位置。

| 需要知道什么 | 从哪里取得 |
|---|---|
| 下一条编号、已整理位置、最近写成时间 | 末条编号加 1、末条的 `last_position` 与 `written_at`。没有条目时从编号 1、位置 1 开始，已整理位置为 0，尚无写成时间 |
| 哪些交互还没有整理 | 从已整理位置的下一轮到话题概况给出的末轮。两边进度相等就没有缺口。短期覆盖超过话题末轮时报告不一致，不能截掉已有进展或继续追加 |
| 当前工作到了哪里 | 依次读已有进展，再补读末条之后的交互。单条只写变化，不能用末条正文代替整份工作状态 |

例如 A 已收到第 28 轮，正在整理第 9～13 轮。若提交前退出，重开后仍从第 9 轮接续。若提交成功、尚未更新内存就退出，重开后从第 14 轮接续。两次都能找出余下的范围。模型可能再次被调用，已提交的范围不能重复写成。

短期库不保存整份 `TopicData`、当前摘要、原文副本、话题元信息、折叠与中期沉淀状态，也不为每条进展另写 Artifact。发现位置、脏话题集合、积量估算、排队、在途和失败位置只服务于运行期间的调度。重启时可以重新核对缺口，无须恢复这些状态。

这一推导只适用于连续整理。用户明确排除某段材料、首次启用时选择跳过历史，或对中期承诺必须交付到某一轮，都无法从末条推出。相应决定由处置或交接机制负责，本阶段不引入这些能力，也不用虚构的进展表示它们。

### 4.3 存储语义独立于存储介质

短期库分为存储端口、介质实现与 Store 三层。新的端口直接约定进展的存取行为，不再要求按话题追加编码后的字节行、启动时读回全部日志。**更换介质时，编号、范围、冲突和失败语义保持一致。** 端口 `ShortTermStoragePort` 与 Store `ShortTermMemoryStore` 沿用 `memory_library/short_term/store.py` 的位置和类名，取代第一阶段删除的旧实现；首个介质实现 `SQLiteShortTermStorage` 放在同目录的 `sqlite_storage.py`。

Store 在指定的 Workspace 下接收正文和按该归属取回的 `TopicInteraction`，核对材料恰好覆盖指定话题的连续整轮范围。它从实际材料取得位置、交互标识和末事件序号，以取材时已有的目录确定下一条编号，写入时记录时间。介质实现负责原子地核对已存末条并提交。

| 端口操作 | 各种介质都须保证的结果 |
|---|---|
| `list_entries(workspace, topic_id)` | 只读指定话题，按条目编号递增返回，尚无条目时返回空序列。读取失败不能当作没有进展 |
| `get_entry(workspace, topic_id, entry_number)` | 可直接取回指定条目及其完整来源范围。未命中与存储故障可区分 |
| `append_entry(workspace, entry)` | 首条编号和起始位置均为 1。此后编号比末条大 1，且已存末条的结束位置必须等于 `entry.first_position - 1`。任一条件不满足就拒绝追加 |

端口操作都是异步的。起始位置已经表达了预期的旧末端，无须调用方再传一次。两个写作者从第 8 轮之后开始时，至多一个能写下第 3 条。冲突时保留已存结果，不能把过期正文换个编号接到后面。明确失败时不留下半条。提交结果不明时按原编号回读，核对范围、原文依据和正文，不能仅凭覆盖位置已前进就确认本次写成。

**接续冲突以结构化错误报告。** 写作请求的范围不紧接已存末条，或提交时末条已经变化，都以 [`TopicConflictError`](../../src/hivememory/core/errors/resources.py) 拒绝，`reason` 为 `progress_not_contiguous`，`details.recorded_until` 带回当前覆盖位置。接续处的原文依据与话题时间线不符时，`reason` 为 `progress_timeline_mismatch`。两种情况都不改变已存条目。

`SQLiteShortTermStorage` 每个实例使用一份独立的数据库，默认路径为 `.hivememory/short_term.db`，与话题原文目录和中期记录库分开。`progress_entries` 是唯一的业务表，以 `(owner_user_id, workspace_id, topic_id, entry_number)` 为主键，其余列来自条目；`WorkspaceIdentity` 要求 `workspace_key` 与 `workspace_id` 相同，与中期记录库一样不另存前者。在同一写事务中核对末条并插入新条目。没有条目的话题无需建行，不设话题表、进度表或持久化的候选集合。读写沿用[中期记录系统](../../src/hivememory/memory_library/mid_term/sqlite_record_store.py)的做法：经 `asyncio.to_thread` 在一把线程锁内、同一个连接上执行，关库同样持锁，因此会等已交给线程的读写结束再释放连接。

短期库保存正式记录，应独立备份。重建话题索引不触碰它，短期库出错也不能自动清空后重写历史。分别恢复两库后，即使话题标识和轮数相同，交互顺序也可能不同。继续写作前按第 5.1 节核对上一条进展的末轮。

### 4.4 第二阶段的交付与验收

只交付进展模型、存储契约及其 SQLite 实现。用已确定的正文和整轮材料直接验证存取，无须模型、感知扫描或运行时装配。

- 在以新模块命名的[短期存储测试](../../tests/unit/memory_library/short_term/test_store.py)中从空库开始，追加到第 3 条，关闭并重新打开。按编号核对第 2 条原样保留、第 3 条独立指向第 9～13 轮。用不同归属下相同的话题标识和编号验证隔离。
- 拒绝空白正文、夹杂其他话题或位置不连续的材料、跳号的条目和断档或重叠的范围，冲突带回当前覆盖位置。两个写作者竞争同一末端只写成一条。提交失败后重开仍能读到原末条，已提交但丢失确认时能按编号核对。读库故障不能当作空目录。关库等待已交给线程的读写结束。
- 运行 `pytest tests/unit/memory_library/short_term -q`。单独回退本阶段时撤销实现提交，保留独立短期库文件，不改动话题时间线。

## 5. 按指定范围写成一条进展（第三阶段）

评测 A 在池外，第 2 条进展止于第 8 轮。调用方指定第 9～13 轮，等到短期库确认追加后直接拿到第 3 条。**一次写作只向话题系统取一次原文。** 交互提交和话题命名照常进行，话题系统无须知道这段材料何时整理、写成了什么。

### 5.1 从局部请求到提交

在 `patchouli/services/short_term.py` 中由 `ShortTermFamiliar` 提供写作入口。[Patchouli 局部总线](../../src/hivememory/patchouli/contracts/local_routes.py)增加一条 `short_term.write_progress_entry(topic_id, first_position, last_position, *, belong_to)`，返回已提交的 `ProgressEntry`。`belong_to` 为 `WorkspaceIdentity`。调用方只指定归属和整轮闭区间，无须传递进展、原文、模型参数或任务标识。话题系统的六条局部路由和对外契约保持不变。

1. **读已有进展。** 在指定 Workspace 下按编号读取 A 的全部进展。先检查范围非空且从上一条末轮之后开始。已有进展止于 8 时，请求从 8 或 10 开始都应在取材和调用模型之前以 `progress_not_contiguous` 拒绝，并带回 `recorded_until=8`。
2. **一次取材，核对接续位置。** 经局部总线调用 [`topic.read_interactions`](../../src/hivememory/patchouli/services/topics.py)，在同一归属下请求 `((A, 8, 8), (A, 9, 13))`。用第 8 轮的交互标识和最后一个事件的原始序号核对第 2 条的 `to_interaction_id` 与 `to_event_seq`，不符时以 `progress_timeline_mismatch` 拒绝。首条进展只请求从第 1 轮开始的本段原文。无需查概况、查池或等待命名，也不刷新话题访问时间。
3. **写正文。** 核对通过后，只把已有进展和第 9～13 轮的五个 `TopicInteraction` 交给写作者。第 8 轮原文只用于核对。模型调用期间不占用话题线程或短期库事务。此时追加第 14 轮、更新标题或换出 A 都不改变已经取到的材料。
4. **提交并交回条目。** 用第 9～13 轮、取材时的进展末条和生成的正文，按第 4.3 节追加。写回只核对短期库的末端，无须向话题系统再次取材或确认驻留。第 3 条止于 13，第 14 轮留待下一次整理。

话题不存在、任一段无法完整取回或上一条末轮的依据不符时，明确报告失败，不调用模型、不改动已有进展。末轮核对只能发现接续处的错位，不能证明更早的全部历史一致。

模型超窗、超时或输出不合格时保留缺口，不截短、拆批或跳过。写作者沿用[现有的提供商失败重试](../../src/hivememory/infrastructure/llm/base.py)，业务入口不重跑整次写作。取消按第 6.3 节处理。

**提交结果核对只限于本次写作。** 本次提交有冲突或结果不明时按原编号核对。若第 3 条已提交而调用方没收到结果，之后重发第 9～13 轮属于新的追加请求。按第 1 步拒绝已失效的范围，带回当前覆盖位置（若仍止于第 3 条则为 13），不重调模型，也不把旧条目作为这次写作的成功结果。原任务仍在途时按第 6.3 节先拒绝并发请求。

普通换出不表达放弃整理的意愿。开发线[未装配退役与丢弃的处理逻辑](../../src/hivememory/patchouli/runtime/route_bindings.py)，本阶段不以驻留状态代替处置判断。恢复用户处置能力时再按实际处置核对写作请求。

### 5.2 写作者只根据进展和本段原文生成正文

保留 [`TopicWriter`](../../src/hivememory/engines/perception/topic_writer.py) 的无状态写作能力和[增量写作提示词](../../src/hivememory/i18n/prompts.py)。`write_progress_entry` 改为接收按编号排列的 `ProgressEntry` 序列和按位置排列的 `TopicInteraction` 序列，轮号直接取 `position`，调用方不再提供 `first_turn_number`，不拼回 `TopicData` 或 `LogicalBlock`。旧签名只有第一阶段删除的话题维护和 Lab 短期回放在用，直接替换，不保留两套契约。

- **旧进展记录**按顺序提供全部已有正文，首条沿用空目录提示。旧进展只作上下文，不重复整理它们覆盖的原文。
- **新交互记录原文**只呈现指定范围。标题与摘要用于辨认话题，可能仍描述早期工作，不加入写作材料。写作者只输出本段变化，编号、范围、原文依据与写成时间由短期库确定。

[现有渲染](../../src/hivememory/engines/perception/material.py)先提取一条用户消息放在轮首。没有用户消息时会报错，用户在助手之后发言时会打乱先后。**就地修正共享的单轮渲染**：按 `turn_events` 的原顺序逐项呈现，用户消息在实际出现处渲染，缺席时不补空行或虚构请求；保留工具结果截断、能力调用过滤、思考与子 Agent 消息的呈现规则。带轮号与结局的一层改为接收轮号、结局与事件，[折叠摘要](../../src/hivememory/engines/perception/fold_summary.py)与进展写作共用。记忆编译器和折叠摘要因此也按原顺序呈现，不再因缺少用户消息报错，它们都在未装配的代码中。用户消息在前的普通交互呈现不变；命名使用自己的节选，不受影响。模型看到的节选不改变整轮覆盖范围。

[Lab 短期回放](../../src/hivememory_lab/replay/short_term.py)的 `write` 子命令改用新契约：由导出的轮次构造按位置排列的 `TopicInteraction`，交互标识取轮次标识，接收时间取块的写入时间；导出资料没有来源会话，记为回放的固定标记。`topics` 与 `plan` 子命令不变。

### 5.3 Patchouli 共用一份生成模型配置

**话题系统和三层记忆的生成任务统一使用 `patchouli.llm`。** [组合根](../../src/hivememory/system/assembler.py)解析一次模型选择，向 Patchouli 注入共享的模型服务与基础请求参数。各项能力自行决定提示词、材料组织、输出格式与业务校验，无须为每层单设模型选择或模型管理组件。

话题命名和进展写作共用一个无状态的 `TopicWriter`，各自管理在途工作。模型可用时话题可以命名。短期启用、库打开成功且模型可用时可以写进展。中期折叠策略只决定折叠摘要的写法。正式装配见第 6.1 节，本阶段不接回中期生成。

### 5.4 第三阶段的交付与验收

在隔离实例中组合[真实话题服务](../../tests/helpers/topics.py)、短期库和写作入口，使用可控的模型输出。无需启动感知扫描、队列或中期存储。

- 写作路由的声明与绑定一起交付，隔离实例挂载这份绑定并经局部总线完成写作。[路由覆盖检查](../../tests/unit/patchouli/runtime/test_route_bindings.py)计入短期绑定，[正式实例的挂载检查](../../tests/unit/patchouli/runtime/test_core.py)仍验证本阶段原有的能力集合。第四阶段再把同一份绑定接入正式启停，同步更新挂载检查。
- 在[材料渲染](../../tests/unit/engines/perception/test_material.py)和[写作者](../../tests/unit/engines/perception/test_topic_writer.py)核对已有进展与指定原文的边界。覆盖无用户消息、助手先发言、来源序号有间隔和中断的交互。核对用户消息在前的普通交互呈现与话题命名不变。
- 在以短期写作命名的集成测试 `tests/integration/patchouli/test_short_term_writing.py` 中让 A 在池外开始写作，另在写作中换出 A 并交回第 14 轮。两种情况都能只写成第 9～13 轮。重启并重建话题索引后，第 2 条原样保留，第 3 条能独立核对五轮原文。取材失败、模型失败或正文为空时，覆盖仍止于 8。
- 用同一话题标识、相同轮数且第 9～13 轮相同的两份时间线核对恢复行为。第 8 轮标识或末事件序号不符时拒绝接续。匹配时第 8 轮原文不进入提示词或新条目的覆盖范围。成功后重交原范围，核对返回的实际覆盖位置，目录仍只有三条。
- 运行 `pytest tests/unit/engines/perception tests/unit/patchouli/runtime/test_route_bindings.py tests/unit/patchouli/runtime/test_core.py tests/integration/patchouli/test_topic_access_chain.py tests/integration/patchouli/test_short_term_writing.py tests/unit/hivememory_lab tests/integration/hivememory_lab -q`。回退本阶段撤销写作入口、绑定与引擎改动，保留第二阶段的读写能力、已提交的进展和话题原文。

## 6. 短期运行时与开关（第四阶段）

评测 A 整理到第 8 轮后重启，短期库打不开。**话题系统仍应收下第 9～13 轮，短期写作明确报告存储故障。** 恢复原库并重启后，仍能读到第 2 条进展，从第 9 轮接着写。故障期间收到的原文无需重交，已有进展也无需重新生成。

### 6.1 装配时选择组件

在 [Patchouli 配置](../../src/hivememory/config/patchouli.py)和[随附配置](../../configs/config.yaml)中增加以下两项。沿用[运行配置](../../src/hivememory/system/running_config.py)的重启生效规则，路径相对于实例数据根解析。更改路径只选择下次打开的库，不搬迁数据。

```yaml
patchouli:
  short_term:
    enabled: false
    db_path: ".hivememory/short_term.db"
```

**装配决定哪些组件存在，局部路由决定请求由谁响应，运行时只管理实际资源和进行中的工作。** 沿用 [Patchouli 的内部系统分工](../patchouli/README.md#2-为什么不再保留一个-librariancore)，开关只在装配时读取。

- [`PatchouliRuntime`](../../src/hivememory/patchouli/runtime/core.py) 在启用时为整个实例装配一个 [`ShortTermRuntime`](../../src/hivememory/patchouli/short_term/runtime.py)。停用时不构造短期存储、运行时或写作使魔。[`PatchouliSystem`](../../src/hivememory/patchouli/system.py) 只启停实际装配的运行时，话题先启动、后关闭。保留直接的启停编排，不为缺席的组件设置空运行时或引入通用生命周期框架。
- `ShortTermRuntime` 管理短期库的生命周期、按 `(WorkspaceIdentity, topic_id)` 登记的在途写作和关闭标记，不持有写作者。无需按 Workspace 建运行时或另设 `ShortTermState`。写作在现有事件循环上执行，阻塞读写由存储实现移出事件循环（第 4.3 节），不另设短期专用线程。
- 只有能写作时才构造 [`ShortTermFamiliar`](../../src/hivememory/patchouli/services/short_term.py)。它直接取得管理该库的运行时、同一份已打开的 Store、共享的 `TopicWriter` 和局部总线，必需依赖均非空。使魔负责第 5 节的业务流程，运行时负责同题互斥和收尾，无须在每次写作时通过回调重新传入 Store 与写作者。

其他 Familiar 只经局部总线请求写作，不持有短期运行时、任务或 Store。[定时扫描开关](../../src/hivememory/config/runtime.py)不影响显式写作，本次也不注册扫描。启用短期不启动中期生成、Qdrant、预检索或 Artifact 仓库，不改变中期存储的可用性返回值。

按第 5.3 节构造一次 `TopicWriter`，分别交给话题命名和短期写作。解除 `summary_writer.type` 对写作者创建的限制，移除 `PatchouliConfig` 中馆长模式必须选择模型折叠的校验。保留已有的显式调用时限，未指定时沿用 60 秒。选择 `simple` 且配置了生成模型的实例也会开始调用模型命名话题，停用短期不会阻止命名。中期仍断开，不增加馆长对短期开关的校验。

### 6.2 启动时绑定写作能力

可选算法在停用时可以用 NoOp 透传结果。进展写作一旦成功返回 `ProgressEntry`，就承诺该条目已经写成，不能用空结果或虚构条目履行这个契约。因此在[局部路由绑定处](../../src/hivememory/patchouli/runtime/route_bindings.py)为同一条 `short_term.write_progress_entry` 选择真实方法或明确拒绝的处理函数，无须另外实现一套不可用的 Familiar。

`PatchouliSystem.start()` 先启动话题运行时，再尝试打开已装配的短期库。开库结果确定后，按下表选择一次写作绑定，再挂载局部路由和公共入口。启动成功的实例始终有这条路由，调用方无须探测路由、查询开关或捕获未注册路由的 `KeyError`。

| 启动结果 | 本次运行保留的能力 | 写作路由绑定 |
|---|---|---|
| 关闭或未配置短期记忆 | 不创建、打开或清理短期库文件。话题接收、命名与回读独立运行 | 拒绝，`short_term_disabled` |
| 已启用，短期库打开失败 | 释放部分打开的资源，保留故障文件，记录带原因和异常类型的启动错误。话题系统照常运行 | 拒绝，`short_term_storage_unavailable` |
| 库已打开，未配置写作者（如 `patchouli.llm` 为 `null`） | 短期库保持打开，已有条目仍可由 Store 核对，关机时正常释放。无模型时新话题保留初始元信息 | 拒绝，`short_term_writer_unavailable` |
| 库与写作者均可用 | 真实写作使魔可接续已有进展。正常空库从第 1 轮开始 | `ShortTermFamiliar.write_progress_entry` |

前三种情况共用一个按原因构造的拒绝函数。函数保留[路由声明](../../src/hivememory/patchouli/contracts/local_routes.py)的完整签名和可解析的类型标注，经 [`RouteBinding.of`](../../src/hivememory/components/bus/binding.py) 绑定，沿用[总线参数检查](../../src/hivememory/components/bus/arguments.py)。两种绑定都保留倒序范围先报 `ValueError` 的行为。对合法请求，拒绝函数只抛出 [`ResourceUnavailableError`](../../src/hivememory/core/errors/resources.py)，`details.resource` 为 `short_term`，`details.reason` 取表中原因，不取材、不调用模型、不写库。

短期运行时只隔离开库时的 [`StorageOfflineError`](../../src/hivememory/core/errors/storage.py)。存储实现释放初始化中未交出的连接，Patchouli 继续启动并绑定存储不可用的拒绝函数。不开空库替代、不改名重建、不改开关，也不循环重试或触发补写。修复后重启再核对。运行期间的单次读写和模型调用失败按第 4、5 节处理，不改变绑定或话题接收结果。

### 6.3 启动失败与正常停止共用关闭流程

**每层只启停自己的直属组件。** `PatchouliSystem.start()` 按第 6.2 节顺序启动，只保留一个失败出口。启动被取消，或启动运行时、挂载路由时有异常传出，统一等待自身的 `stop()` 完成，再向上传播原异常或取消。`start()` 里不逐项关库、关线程或卸载路由。短期运行时已隔离的开库故障不触发整次停止。

**启动退出前，初始化工作必须已经结束。** [SQLite 初始化](../../src/hivememory/memory_library/short_term/sqlite_storage.py)在线程里打开连接。若取消等待后立即关库，线程可能稍后才打开连接。`ShortTermRuntime.start()` 将初始化作为独立任务交给 [`join_shielded`](../../src/hivememory/components/cancellation.py) 等待，等线程完成后才返回或抛出。取消与开库故障同时发生时仍传出 `CancelledError`，不能转成降级启动。

**关闭按实际取得的资源收尾，允许组件只启动了一部分。** `PatchouliSystem.stop()` 依次关闭已装配的短期运行时、话题运行时，最后卸载公共桥接与局部路由。尚未取得资源或已经关闭时可安全返回。重复取消不能打断这次收尾。某一步清理失败仍尝试其余步骤，报告清理错误并保留最初的启动失败或取消。

- `ShortTermRuntime.close()` 拒绝新写作，取消并等待在途写作退出，再调用存储的 `close()`。即使启动未能记下开库成功，也要交给存储检查实际连接。未打开时直接返回，已打开时等待底层操作结束并释放连接。
- [话题运行时](../../src/hivememory/patchouli/topics/runtime.py)自行收好已接纳的工作、话题库和线程。[公共桥接](../../src/hivememory/patchouli/runtime/bridge.py)与[局部路由](../../src/hivememory/patchouli/runtime/core.py)各自撤销本次已完成的挂载，挂载到一半也能卸下，保留其他组件的注册。

本阶段只覆盖 Patchouli 自身的启停。若 Patchouli 已成功启动，随后 Alice 启动失败，停止 Patchouli 属于 [HiveMemorySystem 启动失败时的收尾](../todo/system-startup-failure-cleanup.md)，不作为本阶段验收前提。

**写作开始前，运行时只检查是否正在关闭、同题是否已有写作。** Store 能防止重复追加，但两个并发请求仍可能为同一段材料各调用一次模型。使魔交给运行时一个按需创建写作协程的无参函数。运行时在第一次异步等待前完成检查，通过后才创建并登记任务。

正在关闭时以 `shutting_down` 拒绝。同题已有写作时，无论范围是否相同，都立即以 `short_term_busy` 和话题标识拒绝。两者均沿用 `ResourceUnavailableError`，不排队、不合并。任务完成时解除登记，覆盖成功、失败以及还未执行就被取消的情况。不同话题、不同归属下的同名话题可以并行，话题命名不占用写作名额。

**以开始提交为界处理调用方取消和系统关闭。**

- 取材或等待模型期间可以取消。话题读取由话题运行时收尾。短期库的读写已交给线程时，取消只结束异步等待；关库持同一把线程锁，会等这次读写结束再释放连接（第 4.3 节）。尚未提交的正文可以放弃，不推进进度。
- 开始提交后用 `join_shielded` 等提交及必要的结果核对结束，再解除同题登记并传播取消。调用方离开不撤回提交，后续重发按第 5.1 节处理。

无需保存写作任务或提供任务查询。

### 6.4 第四阶段的交付与验收

- **装配与绑定。** 在[配置](../../tests/unit/system/test_patchouli_config.py)与[装配](../../tests/unit/patchouli/runtime/test_core.py)中核对默认关闭、重启生效、共享模型与折叠选项解耦。[局部绑定测试](../../tests/unit/patchouli/runtime/test_route_bindings.py)核对真实方法和拒绝函数都通过总线参数检查，倒序范围都报 `ValueError`。[隔离实例](../../tests/helpers/topics.py)沿用同一绑定入口。
- **四种启动结果。** 在[系统启停测试](../../tests/unit/patchouli/test_patchouli_system.py)中经局部总线核对第 6.2 节的返回值和拒绝原因。停用时不碰库文件，话题仍能命名。缺模型时正常开关库。损坏的库即使缺模型也先报告存储故障，保留原文件，话题仍可接收、回读、重启后核对重交。恢复原库后能显式补齐缺口，中期仍不可用。存储与写作者不可用的断言从运行时测试移到这里。
- **启动取消。** 在 Patchouli 启停测试中用事件把开库线程停在建立连接之前，取消 `PatchouliSystem.start()`，核对启动尚未退出，再放行并确认线程确实打开了连接。启动传出 `CancelledError` 时，原存储的 `list_entries` 应因连接已关闭而失败，话题运行时已关闭，路由未挂载。核对前调用方不额外执行 `stop()`。仅验证新实例能打开同一文件无法发现旧连接泄漏。重复取消或放行后开库失败仍传出取消。
- **部分启动与重复停止。** 分别在话题启动失败、短期库打开后挂载中断时核对原异常传出，已取得的连接和线程均已释放，已挂载的路由与订阅已撤销，其他组件原有注册不受影响。再次调用 `stop()` 可以安全返回。清理中的一步失败时仍要尝试剩余步骤，调用方能辨认最初的启动错误。
- **在途写作。** 在[运行时测试](../../tests/unit/patchouli/short_term/test_runtime.py)中验证关闭时拒绝新工作、同题立即拒绝、跨题可并行，任务尚未执行就被取消也会解除登记。取消正在等待读库的请求后立即关闭，核对底层操作结束前连接仍可用。分别在等待模型和已开始提交时关闭，重开后前者保留缺口，后者按实际提交结果接续。

运行 `pytest tests/unit/system/test_patchouli_config.py tests/unit/system/test_running_config.py tests/unit/patchouli tests/unit/memory_library/short_term tests/integration/patchouli/test_short_term_writing.py tests/unit/server/test_main.py -q`。停用并重启即可停止使用短期库。回退到第三阶段时撤销第四阶段的全部提交、新增配置及实例覆盖，保留库文件和前三个阶段的成果，话题原文无需回退。

## 7. 整体验收与收尾

在隔离实例中按配置启用短期，保持中期与扫描关闭。先写到第 8 轮，停用短期并重启，收下第 9～13 轮并换出 A。重新启用后，即使没有新交互，也能显式请求写第 3 条。等待模型期间交回第 14 轮，重启后核对前两条原样保留、第 3 条只覆盖 9～13、第 14 轮仍待整理。再以第 6 节的开库故障替代主动停用，核对同样的原文接收和恢复结果，以及两种不同的拒绝原因。

**兼容与风险。** 旧话题日志不迁入短期库，旧日志的读取只留在 Lab。新库不能从原文等价重建，停用、开库失败和版本回退都须保留。独立存放后要防止用户明确清空所有记忆时只删掉原文却留下进展。第四阶段按既有[桌面端删除范围](../frontend/desktop-client.md#6-删除记忆数据)，仅在[已确认的离线清理入口](../../src/hivememory/server/__main__.py)纳入配置指定的短期数据库文件及其伴生文件，即使短期已停用也一样。用[临时目录测试](../../tests/unit/server/test_main.py)核对保留其他文件，不能递归删除数据库所在目录。第一阶段删除的测试中，依赖旧加工流程的中期生成场景在重新接入中期生成之前没有集成测试守护。

**范围。** 启用短期后，只有 Patchouli 内部显式请求才会写进展。普通对话和 Import Bus 交回交互时不会自动生成进展。交互提交结果、公共路由、MTP 和 MCP 保持不变。本次不做历史积压划批、输入预算、候选追踪、自动触发、等待队列或自动补写，也不提供按话题批量查询覆盖位置的操作。前台句柄、Gateway 展示、进展滑窗、轮内切分、中期沉淀、热切换、跨层开关和单独暂停加工也在范围外。

**文档收尾。** 按[晋升门禁](../DOCUMENTATION.md#27-开发分支设计稿晋升门禁)核对 `updates` 中的文档。短期记忆说明进展与写作，记忆存储层说明条目与恢复，Patchouli 说明运行时与局部能力，感知文档删去已移除的旧链路。同步配置与启停说明，注明命名行为变化及故障时仍可用的能力。核对开发线入口和桌面清理说明，修正 Idea、Todo 与其他计划中指向已删除模块和旧日志读取的链接。登记两条 Todo：日常实例完成旧日志迁移后删除 Lab 中的旧日志读取；中期生成重新接入时合并或去掉 `TopicProgressEntry`。按实际交付调整路线图、索引与依赖，删除计划。

## 8. 实施与收尾记录

起始提交为本分支上的 `8cb2e48c`（基于 `dev/memory-redesign` 的 `0d304b3f`）。

第一阶段 owner 已验收。旧日志读取在 Lab 中照常解码，Lab 回放的 `topics` 与 `plan` 在开发实例的数据上跑通；快速集的失败与起点相同（9 项基线失败），mypy 仍只有起点的 2 项错误，架构测试通过。偏差：系统验收夹具没有改。它在起点已因导入已删除的交互提交队列等原因无法收集，验收用例也直接读旧存储，只删引用无法让它恢复，这里只重排了导入，让 lint 通过。

第二阶段 owner 已验收。`pytest tests/unit/memory_library/short_term -q` 通过 16 项；快速集的失败仍与起点相同，mypy 仍只有起点的 2 项错误，架构测试通过。存储测试按两个新模块分为 `test_store.py`（Store 的接续、隔离、冲突与结果核对）和 `test_sqlite_storage.py`（追加时核对末条、读库故障与关库时机）。SQLite 的读写错误转为 `StorageReadError` 与 `StorageWriteError`，Store 在后者时按编号回读核对。关库时机的测试对正确实现结果确定；关库不持锁时多数运行会失败，但不保证每次都失败。系统验收夹具再次只重排了导入。

第三阶段 owner 已验收。第 5.4 节的测试命令通过 130 项，其中短期写作集成测试 8 项；快速集的失败仍与起点相同，mypy 仍只有起点的 2 项错误。共享渲染中，按原顺序呈现的是完整材料 `render_turn_text`；记忆生成视图另行呈现用户消息，它用的 `render_turn_material` 仍只渲染用户消息以外的步骤，避免用户消息出现两次。写作路由的绑定 `build_short_term_route_bindings` 只由隔离实例挂载，正式实例的挂载集合不变。Lab 回放的 `write` 没有现成测试，用固定输出的模型替身在开发实例导出的 5 个话题上走完写作路径，54 条的轮号与覆盖位置一致。

第四阶段首版已提交至 `cc27bade`，**尚未验收，需按第 6 节修订并重新验证**。原定向测试通过 437 项，快速集的失败仍与起点相同，mypy 仍只有起点的 2 项错误。这些结果只对应首版。

首版已实现写作任务登记与完成时解除、提交期间的取消保护、开库故障隔离和共享模型装配。离线清理已覆盖停用时的短期库及伴生文件。测试夹具已将 `short_term_path` 指向临时目录，生命周期测试补齐了未装配短期记忆的替身。

首版仍由 `ShortTermFamiliar` 在每次请求时判断运行时是否存在，运行时逐次检查短期库和写作者。另已复现启动取消时的连接泄漏。取消等待开库的启动任务后，工作线程才打开连接，运行时没有记下打开成功，调用 `stop()` 后原存储仍能读取。两处均按第 6.4 节重新验收。

第四阶段修订版已实现、已验证，待 owner 验收。第 6.4 节的测试命令通过 463 项；快速集的失败仍与起点相同，mypy 仍只有起点的 2 项错误。实现中确定的做法：
- 写作绑定在挂载局部路由时选择。按顺序判断没有装配、库没有打开、没有写作者，可以写作时才构造写作使魔。
- 拒绝函数与路由声明同形，`ProgressEntry` 与 `WorkspaceIdentity` 在运行时导入，保证总线参数检查能解析标注。
- `PatchouliSystem.stop()` 的收尾在独立任务中以 `join_shielded` 等待，各步失败都记日志并继续，最后抛出第一个错误；启动失败时吞下这些清理错误，传出最初的错误。
- Bridge 逐条记下注册过的公共路由，事件转发先记下再订阅。
- 生命周期测试把 `PatchouliSystem` 上定义的方法统一绑到替身上，不逐个点名私有步骤。

变异检查确认三项测试有效：关闭时只在记下开库成功才关库，启动取消的测试失败；Bridge 等全部注册成功才记下，挂载中断的两条测试失败；把解除登记改成写作任务里的 `try/finally`，未执行就取消的测试失败。在 SQLite 上，即使启动不等初始化结束，关库也会因同一把线程锁等到连接建立后再释放，所以“启动不提前退出”的测试不能单独证明 `join_shielded` 的作用。
