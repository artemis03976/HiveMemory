---
title: 话题时间线的增量发现与范围读取
status: planned
owner: patchouli
scope: topic-timeline-incremental-read
depends_on: []
updates:
  - docs/patchouli/README.md
  - docs/patchouli/memory-library.md
code_paths:
  - src/hivememory/core/models/topic.py
  - src/hivememory/memory_library/topics/
  - src/hivememory/patchouli/topics/runtime.py
  - src/hivememory/patchouli/topics/state.py
  - src/hivememory/patchouli/services/topics.py
  - src/hivememory/patchouli/contracts/local_routes.py
  - src/hivememory/patchouli/runtime/route_bindings.py
related_contracts:
  - docs/patchouli/README.md
  - docs/patchouli/memory-library.md
  - docs/components/runtime-and-bus.md
last_reviewed: 2026-12-17
---

# 话题时间线的增量发现与范围读取

## 1. 池外话题又收到一轮，怎样找到它

评测 A 的第 13 轮已经确定归属。用户转去处理 B～F，A 被换出话题池，这时第 13 轮才交回。重启后用户没有再访问这个 Workspace。后台需要知道 A 收到了哪些新交互，还要能核对第 9～13 轮的工具输出。等到真正取材时，A 可能已有第 14 轮。

**按 Workspace 内的追加顺序发现变化，按话题内的固定位置回读原文。** 第一次检查可以找到从未访问过的库和池外话题。随后只看新增交互的索引，确定要读哪一段后再取原文。两种读取都不改变话题池。

### 1.1 当前状态与缺口

按 2026-12-17 的开发分支提交 `666f83fb` 核对。

- [话题运行时](../../src/hivememory/patchouli/topics/runtime.py)按完整 Workspace 归属定位目录，首次访问才打开。仅列出内存中的状态会漏掉重启后无人访问的库，还可能把只查询过、从未建库的 Workspace 算进去。
- [话题库](../../src/hivememory/memory_library/topics/store.py)已有 `list_topics()` 和按位置读取的 `read()`。[索引](../../src/hivememory/memory_library/topics/index.py)能查已知交互和话题内的连续位置，保存了每条交互在原始文件中的偏移。还缺从某一条交互之后按全库追加顺序取下一页的查询。
- [已装配的局部路由](../../src/hivememory/patchouli/runtime/route_bindings.py)可以查归属、列出池内候选、读最近若干轮。A 不在候选中。即使知道它的标识，追加第 14 轮后再取最近五轮也只能拿到第 10～14 轮。

### 1.2 交付边界

交付 Patchouli 内部的四项查询。以真实话题库和局部总线完成验收，短期、中期及长期记忆均可关闭。沿用[交互归属与话题池](../patchouli/README.md#34-话题时间线上的交互归属与话题池)和[话题时间线](../patchouli/memory-library.md#16-话题时间线独立保存的交互原文)的写入契约。

不改变交互提交的成功条件、路由、命名、换入换出或 Gateway 的最近若干轮读取。不新增公共路由、事件、前台历史查询或句柄权限。不实现感知扫描、加工进度、短期库、写作、历史导入、分卷或坏轮次隔离。

## 2. 一次完整的回查

第一次检查时，后台枚举话题库，逐库取得各话题的末轮和本库最后追加的交互标识。如果重启前已经收下 A 的第 13 轮，第一次核对概况就能发现它，无须再等一轮交互。

再看重启和追加交错的情形。假设取得概况时 A 只到第 10 轮，后台手里的工作做到第 8 轮。第 9、10 轮已经包含在概况里，不能只等下一页新增。

核对期间依次追加 A11、A12、B4、A13。以取得概况时的末端为起点，每页读两条。

| 读取 | 返回 | 下一次从哪里继续 |
|---|---|---|
| 第一页 | A11、A12 | A12 的交互标识 |
| 第二页 | B4、A13 | A13 的交互标识 |
| 第三页 | 空 | 仍从 A13 之后检查 |

这里用 A11 表示 A 的第 11 轮。真实起点用交互标识，话题内的位置不能跨话题比较。后台由此知道 A 到了第 13 轮、B 到了第 4 轮。现在明确指定 A 的第 9～13 轮，即使回读之前又追加了 A14，也只返回原定的五轮。A14 留在下一次增量中。

## 3. 局部读取契约

在 [PatchouliLocalRoutes](../../src/hivememory/patchouli/contracts/local_routes.py) 声明下列类型化路由并加入 `ALL`，由 `build_patchouli_route_bindings` 绑定到 [TopicFamiliar](../../src/hivememory/patchouli/services/topics.py)。局部调用方经 `PatchouliBus` 请求。除枚举外，每次都显式传入 `belong_to: WorkspaceIdentity`，所有标识只在该库内解析。查询不接收工作 actor、授权快照或观测标签。

| 局部路由 | 其余输入 | 一次成功的返回值 |
|---|---|---|
| `TOPIC_LIST_WORKSPACES` · `topic.list_workspaces` | 无 | 已建话题库的完整 `WorkspaceIdentity` 元组，每库一次，不承诺顺序 |
| `TOPIC_GET_WORKSPACE_OVERVIEW` · `topic.get_workspace_overview` | 无 | 一对值，依次为最后追加的交互标识（可为空）、按建题顺序排列的全部话题概况元组 |
| `TOPIC_LIST_INTERACTION_CHANGES` · `topic.list_interaction_changes` | `after_interaction_id: str \| None`、`limit: int` | 起点之后至多 `limit` 条新增交互的元组，按本库追加顺序排列 |
| `TOPIC_READ_INTERACTIONS` · `topic.read_interactions` | `topic_id: str`、`first: int`、`last: int` | 从 `first` 到 `last` 的完整 `TopicInteraction` 元组，按话题内位置递增，含两端 |

概况只交付 `topic_id`、`interaction_count` 和 `last_received_at`。增量每条只交付 `interaction_id`、`topic_id`、`position` 和 `received_at`。在[话题模型](../../src/hivememory/core/models/topic.py)中用两个不可变的值 `TopicHead` 和 `TopicInteractionChange` 表达这两种结果。完整原文直接沿用 `TopicInteraction`，保留来源会话、参与者、事件原序号、结局和附件引用。存储行、文件偏移、可变话题状态和完整 `TopicData` 均不穿过总线。

### 3.1 找到实际建过库的 Workspace

[TopicRuntime](../../src/hivememory/patchouli/topics/runtime.py) 在本次启动后第一次收到枚举请求时，在话题线程上检查话题根目录。根目录尚不存在时返回空。检查目录名为 32 位小写十六进制摘要或含有 `records.jsonl` 的直接子目录，避免把缺失原文或被错误改名的库漏掉。沿用启动时对旧版根目录日志的拒绝规则。

1. 已打开的目录使用持有其锁的现有状态。对于未打开的目录，由 `TopicStore` 复用目录锁和首条记录解码，读取 `records.jsonl` 第一条完整的建题记录，取得完整归属后释放临时句柄和锁。此时无需打开每份 SQLite 索引。
2. 运行时用 `owner_user_id`、`workspace_key`、`workspace_id` 重新计算目录名并核对。真正访问该库时仍经 `TopicStore.open` 重新校验归属和索引。目录摘要只用于定位，不能据此构造身份。
3. 首次完整枚举成功后，运行时只在本进程记住已核实的归属。再次枚举合并这些归属和已有 Store 的话题状态，去重后返回。新库由本实例的首次建题产生。空话题已建库，应当计入。只有空状态、没有 Store 时不计入。首次建库异常留下目录时使枚举结果失效，下次重新核对。运行中不支持从外部搬入或替换库。

目录残缺、首条记录无效或读取失败时报告 `StorageReadError`，归属不符时报告 `WorkspaceMismatchError`，锁被占用时沿用 `ResourceUnavailableError`。本次枚举失败，不缓存残缺的清单，不以空库覆盖。已经知道归属的其他库仍能单独查询。诊断只含目录标识、阶段和原因，不记录原文。

### 3.2 在同一个时刻取得末端和概况

每个 Workspace 只交给话题线程一次操作。先按 `record_offset` 倒序取最后一条交互的标识，再用 `TopicStore.list_topics()` 读全部概况。两步之间没有其他确认或追加。调用方拿到结果再做核对，期间发生的追加可从这个末端继续发现。不同 Workspace 各有自己的末端。

末端只计已写成的交互。尚未建库时返回空末端和空概况，不建库。只有空话题时末端仍为空，每个空话题的轮数为 0、末轮时间为空。有交互时取位置最大的那轮的首次接收时间，时钟回拨也不改用最大时间。`indexed_offset` 包含建题和元信息更新，只服务于索引恢复。

### 3.3 按追加顺序翻页

在 `TopicStore` 的现有读取与恢复路径里，先用 `TopicIndex.interaction` 查起点行，按 `record_offset > 起点偏移`、偏移量升序和 `LIMIT` 取下一页。`None` 从本库第一条交互开始。`limit` 必须为正，非正值按 `ValueError` 拒绝。指定的标识在本库不存在时返回 `ResourceNotFoundError`，包括尚未建库、只有归属确认或标识只在别处存在的情形。不得静默从头开始或返回空页。

- 追加顺序取自文件，同一时刻的交互也能严格排序。建空话题、确认归属、重交、改名、换入换出和回查都不会产生增量。
- 健康库打开后，概况和翻页只读索引，不经会加载正文的 `TopicStore.lookup`。空页或不足一页只表示这次查询已经到达当时的末尾。
- 调用方处理完整页后才用末条交互标识接续。空页保持原位，失败可以从同一起点重读。找不到起点时重新核对该库的概况与自身进度。话题系统不保存读者进度，也不对多次调用承诺同一快照。

### 3.4 按位置回读

经 [TopicState.read](../../src/hivememory/patchouli/topics/state.py) 调用 `TopicStore.read`。两端必填且满足 `1 ≤ first ≤ last ≤ 话题轮数`。未知话题返回 `ResourceNotFoundError`，空话题没有合法非空范围，倒序、零起点或越界按 `ValueError` 拒绝。沿用逐轮连续性与原文核对，校验交互标识、话题、位置和首次接收时间。索引不符时按现有机制重建后重读一次，仍失败则报告存储错误。整段成功才交付，不截短、不跳轮、不自动追到最新。

## 4. 运行和存储边界

**线程与关闭。** 三项单库查询都走 `TopicRuntime.run`。枚举没有目标 Workspace，复用同一线程的有界交接与完成登记，直接提交根目录操作，不制造占位身份。四项都遵守外部查询的准入规则。满额或关闭时按 `ResourceUnavailableError` 拒绝，分别沿用 `capacity_rejected` 和 `shutting_down`。调用方超时或取消只结束等待，取消照常向上传播。操作结束才释放名额，关库前等待已交出的操作。纯读不调用确认、访问刷新、命名或建题通知。

**索引兼容。** 在 `topics.db` 的 `interactions(record_offset)` 上增加普通索引，服务末端定位与顺序翻页。新建和重建时一并创建。已有可信的第 2 版索引打开时以 `CREATE INDEX IF NOT EXISTS` 原地补齐，不升格式版本，不因缺少辅助索引触发重建。补建出错走已有存储错误路径，不吞掉 I/O 错误。`records.jsonl` 的记录、顺序和格式不变，偏移量只在存储内部使用。真正丢失或重建索引时，仍按原规则从原文恢复，近期话题表可能为空。原标识和范围仍然有效。

**成本与限制。** 首次枚举需逐库读首条记录，首次概况要遍历本库话题，旧库补索引也有一次性成本。这些操作和大段回读会占用话题线程。逐库分别请求，增量按页取，日常轮询不反复扫盘或重列全库。验收时区分冷启动和健康库的日常读取，检查查询路径与实际读取的原文字节，避免用耗时阈值替代正确性验证。

## 5. 分阶段实施与验收

两阶段在同一 PR 内独立提交。每阶段验证后交 owner 验收，通过再继续。测试扩展各自归属层的现有文件。

### 阶段一，话题库可从交互标识接续读取

改动限于话题库、读取结果模型与对应测试。交付首条归属读取、末端与增量查询、索引创建和兼容。复用已有概况与闭区间回读。此时生产路由和接收链路保持原状。

- 在[索引与存储单测](../../tests/unit/memory_library/topics/)验证交错追加、同秒和时钟回拨、缺失起点、空库与页边界。核对稳定读取只查索引，范围读取只取指定的记录。
- 在[真实库集成测试](../../tests/integration/memory_library/topics/test_store.py)用已有近期顺序的旧索引打开并补建，核对顺序和原文不变。另行重建索引，再从同一标识继续，得到相同后缀与范围。核对错误目录不被初始化或覆盖。
- 运行 `pytest -q tests/unit/memory_library/topics tests/integration/memory_library/topics`。撤销本阶段提交即可退回旧读取。新增辅助索引可原样保留，旧代码仍能打开，无须还原数据。

### 阶段二，Patchouli 可经局部总线完成回查

接入运行时枚举、单库操作、话题使魔和四条局部路由，同步声明、绑定、装配检查与测试。中期、短期、命名模型和外部服务都不作为验收前提。

- 在[运行时](../../tests/unit/patchouli/topics/test_runtime.py)核对未访问库、空状态、首轮建库、枚举失败后重查、并发追加、满额拒绝、调用方离开和关库。用可控的线程交接验证先后，不靠固定等待。
- 在[话题使魔](../../tests/unit/patchouli/services/test_topics.py)与[路由装配](../../tests/unit/patchouli/runtime/)核对读前读后池成员、访问顺序与新交互归属均不变。让两个 Workspace 使用同一交互标识，验证各自只读到自己的材料。
- 在[话题访问链路](../../tests/integration/patchouli/test_topic_access_chain.py)中用 [`open_topic_services`](../../tests/helpers/topics.py) 和真实局部总线走完第 2 节。包括重启后无前台请求、概况返回后追加、翻页中重交与改名、原定范围之外又有新交互。核对末端、具体标识、事件顺序及附件引用。用[交互重发场景](../../tests/integration/patchouli/test_workspace_interaction_retry.py)复查首次归属和接收结果。

```bash
pytest -q tests/unit/patchouli/topics tests/unit/patchouli/services/test_topics.py tests/unit/patchouli/runtime
pytest -q tests/integration/patchouli/test_topic_access_chain.py tests/integration/patchouli/test_bus_route_arguments.py tests/integration/patchouli/test_workspace_interaction_retry.py
uv run --no-sync mypy --warn-unused-ignores src scripts/typecheck_bus_routes.py
```

提交 `666f83fb` 的全量类型检查已有两处报错。[Workspace 前台读取](../../src/hivememory/workspace/capability/backing.py)调用[公开话题路由](../../src/hivememory/patchouli/contracts/public_routes.py)时缺少 `recent_limit`，返回类型仍按 `TopicData` 声明。实施前后都运行上面的检查，单列既有报错，新增的局部路由、绑定与调用必须通过类型检查。不为消除前台报错扩大本次读取范围或放宽类型。

撤销本阶段提交可回到仅有存储能力的验收点。已写成的交互、话题归属和原存储接口保留。无需删除索引或重写原文。

## 6. 整体验收与收尾

组合后重跑两阶段检查。只给定话题根目录，能从冷启动发现池外的 A，按交互标识读完四条增量，在 A14 到来后仍精确读出 A9～A13。再重启，重发 A13 仍只得到首次归属，既有读取与本次查询都不改变池顺序。

通过[晋升门禁](../DOCUMENTATION.md#27-开发分支设计稿晋升门禁)后，在 [Patchouli](../patchouli/README.md) 补齐局部读取、线程交接和实际装配的能力，在[记忆存储层](../patchouli/memory-library.md)说明增量顺序、范围核对及旧索引兼容。复查公开契约与调用方保持不变。按 [Plans 规则](./README.md#离开本目录)更新依赖、索引和路线图，登记收尾并移除本计划。
