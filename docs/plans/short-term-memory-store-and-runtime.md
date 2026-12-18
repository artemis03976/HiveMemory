---
title: 短期记忆库与独立运行时
status: draft
owner: patchouli
scope: short-term-memory-store-and-runtime
depends_on:
  - docs/plans/topic-timeline-incremental-read.md
code_paths:
  - src/hivememory/memory_library/short_term/
  - src/hivememory/core/models/identity.py
  - src/hivememory/core/models/topic.py
  - src/hivememory/patchouli/services/topic_maintenance.py
  - src/hivememory/patchouli/contracts/local_routes.py
  - src/hivememory/patchouli/runtime/core.py
  - src/hivememory/patchouli/runtime/route_bindings.py
  - src/hivememory/patchouli/system.py
  - src/hivememory/engines/perception/topic_writer.py
  - src/hivememory/engines/perception/material.py
  - src/hivememory/config/patchouli.py
  - src/hivememory/config/runtime.py
related_contracts:
  - docs/patchouli/README.md
  - docs/patchouli/memory-library.md
  - docs/architecture/short-term-memory.md
last_reviewed: 2026-12-17
---

# 短期记忆库与独立运行时

## 1. 给定第 9～13 轮，写下一条可核对的进展

评测 A 已整理到第 8 轮。用户换去处理别的工作，A 离开了话题池。现在已经知道要整理 A 的第 9～13 轮。即使中期记忆和自动扫描都关闭，Patchouli 也应能取回这五轮，结合已有进展写成一条新记录。重启后，单凭话题和条目编号就能核对它当时的依据。

**短期记忆可以按配置独立启停。给定一个确定的整轮范围，一次写作只追加一条完整进展。** 停用期间话题照常接收、命名与回读。重新启用后能按已有进度明确指定下一段，无须依赖话题池的驻留记录。

## 2. 现有进展为什么不能独立写成

按 2026-12-17 的开发分支提交 `666f83fb` 核对。[话题系统](../patchouli/README.md#43-开发线上装配的能力)已独立接收交互，旧感知与短期存储没有装配。[旧进展维护](../../src/hivememory/patchouli/services/topic_maintenance.py)从完整的 `TopicData` 取得上次末端之后的全部材料，写成时还要找得到驻留话题。[旧日志](../../src/hivememory/memory_library/short_term/topic_log.py)把进展和原文保存在一起。恢复这条路径会重新让话题池决定哪里能写进展。

本计划以 Patchouli 能按 Workspace、话题及首末位置取得完整交互为前提。原文由话题系统保管，短期记忆只保存它对这段工作的判断和依据。何时开始写、一次取几轮均由调用方决定。

## 3. 保存进展及其依据

**短期库以一条进展为存储单位。** 评测 A 的第 2 条写到第 8 轮，记着“两组实验初步显示提升”。第 3 条覆盖第 9～13 轮，写下“发现两组实验读了旧缓存，需要重跑”。第 2 条仍然保留，读者可以核对当时为什么得出了那个判断。第 14 轮即使已经到达，也只在话题时间线上，短期库不为它预写一条待办。

### 3.1 一条进展保存什么

沿用[进展条目](../../src/hivememory/core/models/topic.py)记录工作变化、[指回原文](../ideas/short-term-memory-and-context-compaction.md#2-进展如何接上原文)的语义。独立的 `ProgressEntry` 在给定 Workspace 下平铺保存，每一条都能单独定位和核对。

| 内容 | 字段 | 约束 |
|---|---|---|
| 所属话题与编号 | `topic_id`、`entry_number` | 在同一 Workspace 的同一话题内从 1 连续追加。编号稳定，读目录的一部分时也不重排 |
| 正文与写成时间 | `text`、`written_at` | 记录这一段发生的变化，非空。写成时间用 Unix 秒，区别于交互的首次接收时间 |
| 覆盖的整轮范围 | `first_position`、`last_position` | 话题内从 1 起的非空闭区间。单独读第 3 条就能取第 9～13 轮，无须先读第 2 条 |
| 原文依据 | `from_interaction_id`、`to_interaction_id`、`to_event_seq` | 从实际取回的首末交互及末轮最后一个事件取得，用于核对位置所指的材料。起点为首轮实际的第一个事件，保留来源序号的起点和间隔 |

最后一条的 `last_position` 就是已写成的覆盖位置。没有条目时覆盖位置为 0，新话题从第 1 轮开始。当前工作状态可由已有进展与此后尚未整理的原文组合得到。短期库不再组装完整的 `TopicData`，不复制原文、话题元信息或中期加工状态，也不为每条进展另写 Artifact。

**已写成的条目是当时认识的历史记录。** 在另有明确的记忆维护策略之前，只追加、不改写、不自动删除。换出、后来推翻结论或移出某个读者的窗口，都不改变旧条目、编号和原文范围。目录和活跃窗口可以从条目重新组织，从原文重新调用模型却不能还原当时的判断。本次不实现滑动窗口。

### 3.2 存储语义独立于存储介质

保留 [ShortTermMemoryStore 与 ShortTermStoragePort](../../src/hivememory/memory_library/short_term/store.py) 的分工。现有端口要求按话题追加编码后的字节行、启动时读回全部日志，换一种介质也要模拟文件。新的端口直接约定进展的存取行为。Store 负责核对归属、从实际材料构造条目和检查范围，介质实现负责原子地检查已有末端并提交。更换介质时，写作者和感知仍使用相同的编号、范围、冲突和失败语义。

| 端口操作 | 各种介质都须保证的结果 |
|---|---|
| `list_coverage(workspace)` | 按话题批量返回已有进展的末条覆盖位置，供启动核对。无需加载全部正文。读取失败不能当作没有进展 |
| `list_entries(workspace, topic_id)` | 只读指定话题，按条目编号递增返回，尚无条目时返回空序列 |
| `get_entry(workspace, topic_id, entry_number)` | 可直接取回指定条目及其完整来源范围。未命中与存储故障可区分 |
| `append_entry(workspace, entry, expected_covered_until)` | 仅当原覆盖位置仍与预期一致、编号与范围都紧接上一条时追加。冲突或写入失败不得覆盖旧条目、留下半条或单独推进进度 |

首个实现 `SQLiteShortTermStorage` 每个实例使用一份独立的 `.hivememory/short_term.db`，与话题原文目录和中期记录库分开。沿用[现有 Workspace 归属约束](../../src/hivememory/core/models/identity.py)，每次访问都限定归属。`progress_entries` 是唯一的业务表，以 `(owner_user_id, workspace_id, topic_id, entry_number)` 为主键，其余列来自条目。在同一写事务中核对末条并插入新条目。没有条目的话题无需建行，不设话题表、进度表或持久化的候选集合。

短期库保存正式记录，应独立备份。重建话题索引不触碰它，短期库出错也不能自动清空后重写历史。旧话题日志保持原样，本次不导入其中的进展。

## 4. 从启用到提交

### 4.1 短期运行时与开关（候选）

沿用 [Patchouli 的内部系统分工](../patchouli/README.md#2-为什么不再保留一个-librariancore)。在 `patchouli/short_term/` 下由 `ShortTermRuntime` 统一管理短期库的打开与关闭、同一话题的在途写作和收尾。所有写作共用这份状态，同一话题同时只写一条，关库时能等到全部写作结束。

`PatchouliRuntime` 负责装配，`PatchouliSystem` 只编排启停。短期进展的业务入口放在 `services/` 的 Familiar 中，其他 Familiar 只经局部总线请求核对进度或加工，不持有短期运行时、任务或 Store。材料渲染、估算和模型调用留在 `engines/perception/`。短期写作在现有事件循环上异步执行，无须复制话题专用线程，也不与话题命名共用同一话题的写作名额。

开关在实例启动时生效。候选默认值为开发分支关闭，按实例显式启用。配置决定是否装配、打开和关闭短期库。仅关闭[定时扫描](../../src/hivememory/config/runtime.py)仍允许显式写作。短期运行时不负责启动中期生成，不依赖 Qdrant、预检索或 Artifact 仓库。

| 场景 | 应能观察到的结果 |
|---|---|
| 启用短期，中期关闭 | 能给定范围写成进展，不把中期存储标为可用 |
| 停用短期后重新启动 | 不打开短期库、不安排短期加工，保留已有条目与进度。话题继续接收交互 |
| 重新启用 | 能读回原末端，从下一轮继续显式写作。停用期间新增的交互仍待整理 |
| 启用后暂时无法读写 | 能区分停用、故障和正常但尚无条目。故障不推进覆盖位置，不改变原文接收结果 |

关闭时拒绝新工作，取消还在等待模型的写作并等待退出。已开始的存储提交等到有结果再关库，最后才关闭话题运行时。

### 4.2 给定范围写一条进展

1. Patchouli 经局部总线显式提交 Workspace、话题、首末位置。短期运行时登记在途写作，读已有进展，确认起点紧接上次末端，再经话题局部路由取指定原文，核对归属、位置和连续性。
2. 沿用[增量写作](../architecture/short-term-memory.md#43-写进展记录)的提示词和 [TopicWriter](../../src/hivememory/engines/perception/topic_writer.py)。把已有进展和本段 `TopicInteraction` 交给写作者。[材料渲染](../../src/hivememory/engines/perception/material.py)保留话题内原轮号、事件顺序与结局，允许首个事件并非用户请求。无须还原 `LogicalBlock`。模型只生成正文，调用期间不占用话题线程或数据库事务。
3. 写回前复核用户处置，普通换出不阻止写回。用取材时固定的范围和原文标识构造新条目，以读取时的末端为预期值追加。即使写作期间追加了第 14 轮，第 3 条仍止于第 13 轮。只有提交成功才算写成。
4. 指定范围无法完整处理、模型失败或正文不合格时，明确返回失败并保留原缺口。不自行缩短、拆成多条、跳过或重试。并发冲突或提交结果不明时先重读已写成的末条，不能把过期结果接到新的末端，也不盲目重调模型。失败和在途状态都不写入进展表。

## 5. 独立验收与边界

在隔离实例中显式给定范围，使用可控的写作结果验证从局部取材到真实落库的链路。

- 在[短期存储](../../tests/unit/memory_library/short_term/test_store.py)按端口契约核对空目录、同名话题跨 Workspace 隔离、按编号回查与批量覆盖位置。两个写入竞争同一末端时只允许一条成功。拒绝跳号、重叠和断档，失败后旧条目与进度一致。
- 在[进展写作](../../tests/unit/engines/perception/test_topic_writer.py)和[加工链路](../../tests/integration/patchouli/test_topic_maintenance.py)核对 A 的第 3 条。写作期间换出 A 并交回第 14 轮，完成后重启并重建话题索引，第 2 条仍可读，第 3 条能独立查回第 9～13 轮，第 14 轮仍待整理。另让写作失败，确认覆盖位置仍为 8。
- 分别在等待模型和已经开始落库时关闭运行时，核对重新打开后的末条与原文。单独回退时停用写作并保留短期库文件。话题的发现与取材仍可使用，原文无需回滚。
- 依次启用、停用、重新启用。停用前整理到第 8 轮，停用期间收下第 9～13 轮。重启后直接核对覆盖位置仍为 8，显式指定第 9～13 轮，只新增一条进展。

本次不决定历史积压的划批方式和自动触发时机，不实现候选追踪、等待队列或自动补写。前台句柄、Gateway 展示、进展滑窗、轮内切分、中期沉淀、运行中热切换、跨层开关和只暂停加工而保留阅读均在范围外。

## 阻塞问题

没有。
