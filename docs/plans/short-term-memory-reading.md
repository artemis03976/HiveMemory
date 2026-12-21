---
title: 短期记忆的读取
status: active
owner: patchouli
scope: short-term-memory-reading
depends_on: []
updates:
  - docs/patchouli/README.md
  - docs/patchouli/memory-library.md
  - docs/architecture/short-term-memory.md
  - docs/ROADMAP.md
code_paths:
  - src/hivememory/core/models/topic.py
  - src/hivememory/memory_library/short_term/store.py
  - src/hivememory/memory_library/short_term/sqlite_storage.py
  - src/hivememory/patchouli/services/short_term.py
  - src/hivememory/patchouli/short_term/runtime.py
  - src/hivememory/patchouli/contracts/local_routes.py
  - src/hivememory/patchouli/runtime/core.py
  - src/hivememory/patchouli/runtime/route_bindings.py
  - src/hivememory/patchouli/system.py
  - tests/unit/memory_library/short_term/test_store.py
  - tests/unit/memory_library/short_term/test_sqlite_storage.py
  - tests/unit/patchouli/services/test_short_term.py
  - tests/unit/patchouli/services/test_perception.py
  - tests/unit/patchouli/short_term/test_runtime.py
  - tests/unit/patchouli/runtime/test_route_bindings.py
  - tests/unit/patchouli/test_patchouli_system.py
  - tests/helpers/topics.py
  - tests/integration/patchouli/test_short_term_writing.py
related_contracts:
  - docs/architecture/short-term-memory.md
  - docs/patchouli/memory-library.md
  - docs/contracts/routes-and-events.md
related_ideas:
  - docs/ideas/short-term-memory-and-context-compaction.md
last_reviewed: 2026-12-21
---

# 短期记忆的读取

## 1. 同一份进展，怎样只取需要的几条

评测话题 A 已收到 14 轮交互，短期库里有 3 条进展。第 2 条记下两组实验怎样分组，第 3 条记下发现旧缓存的经过，覆盖第 9～13 轮。第 14 轮的写作任务还在排队。

核对缓存问题时，可以只取第 3 条，也可以连同第 2 条一起读。若要跟进最新变化，每次只取末条即可。第 4 条写成之前只有 3 条可读，写成后再按编号读第 3 条，拿到的仍是当时的记录。

**一个 Workspace 内，每个话题的进展组成一条只追加的有序序列。调用方指定编号或连续范围，短期记忆按顺序返回完整条目。** 即使重启时没有配置写作者，也能读回此前的进展。

本次交付止于 Patchouli 局部总线。沿用现有的进展格式与写作流程，不改话题快照、公开路由、管理页或 Agent 的阅读方式。

## 2. 短期库已有条目，哪些地方还读不到

[短期库](../../src/hivememory/memory_library/short_term/store.py)能按编号取一条，也能列出一个话题的全部进展。[短期使魔](../../src/hivememory/patchouli/services/short_term.py)写下一条时会读前文。短期记忆目前只通过[局部总线](../../src/hivememory/patchouli/contracts/local_routes.py)提供查询已安排位置和提交生成任务两项能力，其他调用方还无法按范围读进展。

[Patchouli 运行时](../../src/hivememory/patchouli/runtime/core.py)在没有写作者时仍能打开短期库，却没有装配短期使魔。[路由绑定](../../src/hivememory/patchouli/runtime/route_bindings.py)在启动时为两条加工路由选择使魔方法或拒绝函数。[系统启动](../../src/hivememory/patchouli/system.py)还通过使魔是否存在间接判断有没有写作者，决定是否启动消费者和注册感知扫描。增加读取后，同一个实例需要同时允许读取、拒绝加工。

## 3. 一条局部路由读单条与片段

在 `PatchouliLocalRoutes` 声明 `SHORT_TERM_READ_ENTRIES`，由 `ShortTermFamiliar.read_entries` 执行。每次限定一个 Workspace 和一个话题，统一返回按原编号递增的不可变条目序列。

```python
@route("short_term.read_entries")
async def SHORT_TERM_READ_ENTRIES(
    topic_id: str,
    *,
    belong_to: WorkspaceIdentity,
    first_entry: int | None = None,
    last_entry: int | None = None,
) -> tuple[ProgressEntry, ...]: ...
```

沿用从 1 开始的条目编号，首末都包含。省略 `first_entry` 从第一条开始，省略 `last_entry` 读到本次可见的末条。负数从末条向前数，`-1` 指最后一条。以 A 的第 4 条写成前后为例。

| 想读什么 | 范围参数 | 写成前的编号 | 写成后的编号 |
|---|---|---|---|
| 第 3 条 | `first_entry=3, last_entry=3` | 3 | 3 |
| 第 2～3 条 | `first_entry=2, last_entry=3` | 2、3 | 2、3 |
| 第 2 条到倒数第 2 条 | `first_entry=2, last_entry=-2` | 2 | 2、3 |
| 前两条 | `last_entry=2` | 1、2 | 1、2 |
| 最近一条 | `first_entry=-1` | 3 | 4 |
| 最近三条 | `first_entry=-3` | 1、2、3 | 2、3、4 |
| 全部进展 | 省略两端 | 1、2、3 | 1、2、3、4 |

- **读取用条目编号，核对依据用交互位置。** 第 3 条的 `entry_number` 是 3，`first_position` 和 `last_position` 是 9 和 13。读片段也保留[原条目](../../src/hivememory/core/models/topic.py)的编号、正文、写成时间和原文坐标。无需先读第 2 条来推算第 3 条从哪一轮开始。范围参数因此带 `_entry` 后缀，与条目自身的轮次坐标和话题读取中表示轮次的首末区分开。
- **一次读取只认一个末端。** 以本次可见的末条编号 `N` 为准，无条目时 `N = 0`。两端可混用正负数，负数 `k` 对应 `N + 1 + k`。确定范围和取回正文使用同一份可见结果。要重复读取同一段，用上次返回的绝对编号。
- **先换算，再取交集。** 任一端显式传 0 时抛出 `ValueError`。其余范围与 `[1, N]` 取交集。首末倒置、指定单条不存在或没有进展时返回 `()`。只有两条时，`first_entry=-3` 读到两条，`first_entry=-3, last_entry=-3` 读到空。无需查询话题是否存在。

[存储端口与 Store](../../src/hivememory/memory_library/short_term/store.py)的 `list_entries` 增加同义的可选关键字参数 `first_entry`、`last_entry`。范围语义由端口约定，介质实现负责在一次一致的读取中选取条目。使魔无需预查条数。

[SQLite 实现](../../src/hivememory/memory_library/short_term/sqlite_storage.py)的读写都在同一把锁内经同一个连接依次执行。换算末端和选取条目放在同一次存储调用中完成，读取期间的追加只会整体落在这次读取之前或之后。这一点由结构保证，并在代码旁写明理由。并发测试无法强制让追加插进两次调用之间，拆成两次调用的实现也可能通过，因此不作为验收依据。查询利用现有归属、话题和编号组成的主键，只加载选中条目的正文。无需改表、迁移数据或保存新的计数。

写作取前文时省略两端，继续读取全部已写成的进展。写入结果不明时仍用 `get_entry` 按原编号核对，保留单条不存在时返回 `None` 的语义。

`last_positions` 给出已写成进展覆盖的末轮，`get_scheduled_until` 还计入待办。例子中这两个值分别是 13 和 14，都不能用作进展条数。

## 4. 短期使魔常驻，依赖按需装配

### 4.1 使魔和局部路由始终存在

每个 `PatchouliRuntime` 都构造一个 `ShortTermFamiliar`，注入局部总线和两项按需装配的依赖。

- **短期运行时按开关装配。** 仅在 `patchouli.short_term.enabled` 启用时构造 [`ShortTermRuntime`](../../src/hivememory/patchouli/short_term/runtime.py)。它持有短期库、队列与消费者，负责启停。使魔通过 `runtime.store` 访问同一份 Store，去掉单独的 `store` 构造参数。停用时不创建、打开或清理库文件。
- **写作者按模型配置装配。** 话题命名和进展写作继续共用 Patchouli 的 `TopicWriter`。未配置模型时写作者为空，短期库仍按开关启动。停用短期记忆不影响话题命名。

实例启动时，局部总线固定将 `read_entries`、`get_scheduled_until` 和 `submit_progress_tasks` 绑定到短期使魔的同名方法。移除按可写性选择处理函数的分支和 `_rejected_short_term`。使魔集中判断操作需要的依赖，运行时管理关闭、消费者状态和话题暂停。写成一项的 `write_progress_entry` 仍由消费者调用。

### 4.2 读进展与加工进展各自要求什么

**读取只要求库可读。** 已安排位置包括队列中的待办，`get_scheduled_until` 与 `submit_progress_tasks` 都属于加工能力。下表中的拒绝沿用 `ResourceUnavailableError`，`resource` 为 `short_term`，表中列出 `reason`。

| 启动结果 | 读进展 | 查询已安排位置、提交任务 | 消费者与感知周期检查 |
|---|---|---|---|
| 短期停用 | `short_term_disabled` | `short_term_disabled` | 均不启动 |
| 启用但开库失败 | `short_term_storage_unavailable` | `short_term_storage_unavailable` | 均不启动 |
| 库已打开，无写作者 | 可读 | `short_term_writer_unavailable` | 均不启动 |
| 库已打开，有写作者 | 可读 | 可加工 | 启动唯一消费者，按现有调度条件注册检查 |

按表中顺序判断，开库失败优先于缺少写作者。运行时开始关闭后，关闭的拒绝先于表中各项（4.3）。开库失败仍由短期运行时隔离，话题系统照常工作。已开库后的读取故障传播 `StorageReadError`，不能作为空结果返回。

短期使魔统一根据库是否已打开、写作者是否已配置判断能否加工。[`PatchouliSystem`](../../src/hivememory/patchouli/system.py) 在开库后复用这一判断，决定是否启动消费者、注册感知扫描。注册扫描还要求有调度器且开启扫描。装配层和路由层不另存可用状态。

### 4.3 运行中与关闭时

读取直接访问短期库，不查队列、不等模型、不取原文、不触发加工。话题普通换出后仍可读取，不刷新访问或换入。关闭感知扫描、任务正在重试、某话题暂停或消费者意外结束都不影响查阅已写成的进展。原有的暂停拒绝 `progress_paused` 只影响该话题的新提交，`consumer_stopped` 影响加工查询与提交。运行时现有的不可用检查同时判断关闭和消费者结束，读取只判断关闭，不沿用这项检查。

短期运行时开始关闭后，先于 4.2 表中各项以 `shutting_down` 拒绝新读取和加工请求。关闭结束时库已记为未打开，若后判断关闭，关闭后的读取会被误报为开库失败。已交给存储执行的读写沿用现有关闭保护，完成后再释放连接。保留已开始的进展提交及其结果核对，取消按原链路传播。读取不占用写作队列，也不延长尚未提交的生成任务。

## 5. 分阶段实施与验收

按[阶段验收规则](./README.md#分阶段实施与验收)逐阶段验证、提交并等待验收。两阶段都不改变持久化格式，按逆序撤销对应提交即可回退，保留已写成的进展。

### 第一阶段　按范围读取短期库

一起调整存储端口、Store、SQLite 实现和相应测试替身。完成后可直接通过 Store 读单条与片段，原来的写作流程和两条局部路由照常工作。

- [Store 测试](../../tests/unit/memory_library/short_term/test_store.py)以真实的 SQLite 库验证第 3 节的范围、空结果及非法边界。同一条进展单读、随片段读和重启后读到的正文与依据一致。另一 Workspace 下同名话题的条目更多时，负数端仍按本 Workspace 的末条换算。保留全量读取和写入结果不明时按原编号确认的验证。
- 一次读取的一致与只加载选中条目由第 3 节所述的 SQLite 实现结构保证，不另设并发或加载量测试。

### 第二阶段　通过常驻的短期使魔读取进展

一起调整使魔依赖、运行时、启动与关闭、局部路由声明与绑定，迁移[装配夹具](../../tests/helpers/topics.py)和直接构造使魔的调用处。完成后从局部总线即可验收整份计划。

- **能否读取、能否加工由使魔判断。** [使魔测试](../../tests/unit/patchouli/services/test_short_term.py)验证完整的能力矩阵与拒绝原因，包括关闭先于表中各项、消费者意外结束或话题暂停时仍可读，以及端点为 0 的参数检查。
- **[系统启动测试](../../tests/unit/patchouli/test_patchouli_system.py)沿用按配置装配实例的现有用例。** 核对停用时不建库、开库失败不损坏原文件、各配置下的拒绝原因，以及消费者与感知检查的启动条件。读取的能力矩阵不在这一层重复。
- **[路由绑定](../../tests/unit/patchouli/runtime/test_route_bindings.py)不再选择处理函数。** 删除按可写性选择绑定的测试。覆盖全部声明路由的测试会纳入新路由。
- **关闭时等待在途存储操作、保留已开始的提交，仍由现有测试守住。** [SQLite 测试](../../tests/unit/memory_library/short_term/test_sqlite_storage.py)与[短期运行时测试](../../tests/unit/patchouli/short_term/test_runtime.py)中的对应用例不随本计划改变，不另写读取的版本。
- **整体验收使用同一份库跨重启核对。** 在[集成测试](../../tests/integration/patchouli/test_short_term_writing.py)中写成 A 的前三条进展。第 4 条等待生成时经总线读末条得到第 3 条，写成后读到第 4 条，指定第 3 条仍返回原记录。将 A 换出，不配置写作者重启，再读回相同条目。确认读取前后池成员与次序不变、没有回读原文或启动加工，提交任务仍按缺少写作者拒绝。

收尾时按实际实现更新 `updates` 所列文档，核对后续话题快照工作的读取前提。局部读取可用不改变对外的记忆存储可用性声明。

## 6. 实施与收尾记录

从 `767f1313` 开始实施，代码与开发线 `44a66d4f` 相同。PR 快速集在起点有 9 项已知失败，都依赖任务进程的预检索，开发线不装配预检索。

### 阶段一：按范围读取短期库

已实现并验证，owner 已验收。

- **交付。** 存储端口、Store 与 SQLite 实现的 `list_entries` 增加 `first_entry`、`last_entry`，范围语义写在端口的说明中。SQLite 在同一次加锁的存储调用中先读末条编号，再取回所选条目，只加载选中的正文。端点为 0 时在访问存储之前以 `ValueError` 拒绝。写作取前文、写入结果核对与两条局部路由不变。
- **验证。** ruff、black、全量 mypy 通过。PR 快速集（unit 与 integration，排除 live_llm、e2e、slow、real_infra）3941 项通过，9 项失败与起点相同。Store 测试以真实 SQLite 核对：第 3 节表中各种读法在第 4 条写成前后的结果；只有两条时的截取与落空；首末倒置；任一端为 0；重开后单读、片段读与全量读到同一条；另一 Workspace 的同名话题条目更多时，负数端仍按本 Workspace 换算。末条编号查询不分 Workspace、向前数少算一条、只检查首端为 0，这三种改法各会让相应测试失败。e2e 未运行。
- **实施中确定的做法。** 与 `[1, N]` 取交集不单独计算：换算后的首末直接作为编号区间查询，不存在的编号自然取不到。

### 阶段二：通过常驻的短期使魔读取进展

从 `56c17ba2` 开始，已实现并验证，等待 owner 验收。

- **交付。** 局部总线声明 `SHORT_TERM_READ_ENTRIES`，三条短期路由在实例启动时直接绑定到短期使魔，按可写性选择处理函数的分支与拒绝函数一并删除。每个 Patchouli 运行时都装配短期使魔，短期运行时与写作者按配置注入、可以缺少，使魔经 `runtime.store` 访问 Store，不再单独接收。读取只要求库已打开；查已安排位置与提交任务还要求写作者，按停用、开库失败、缺少写作者的顺序拒绝。短期运行时开始关闭后，先于这些原因以 `shutting_down` 拒绝，判断由运行时新增的 `reject_if_closing` 给出；读取不沿用同时判断消费者状态的检查。`PatchouliSystem` 改用使魔的 `processing_unavailable_reason` 决定是否启动消费者、注册感知扫描，运行时上的两个可用性属性随之删除。
- **验证。** ruff、black、全量 mypy 通过。PR 快速集 3947 项通过，9 项失败与起点相同。使魔测试核对四种装配下读取、查已安排位置、提交任务与系统据以启动消费者的原因；关闭之后读取与加工都报 `shutting_down`；消费者意外结束、话题暂停时已写成的进展照常可读。读取改为要求写作者、关闭放到原因之后判断、读取沿用消费者状态检查、提交跳过加工检查，这四种改法各会让相应测试失败。整体验收的集成测试按第 5 节进行：第 4 条等待生成时经总线读末条得到第 3 条，写成后得到第 4 条，按编号读第 3 条仍是原记录；A 换出后不配置写作者重启，读回相同的四条，读取期间只请求了读取路由，前后话题池相同，提交任务以 `short_term_writer_unavailable` 拒绝。系统启动的现有用例不改即通过。e2e 未运行。
- **实施中确定的做法。** 端点为 0 的检查在阶段一放在存储实现，已由 Store 测试覆盖，使魔不重复验证。不能加工时，提交任务在核对批的形状之前就拒绝，正在关闭时形状不对的批也报 `shutting_down`。短期路由的绑定并入 `build_patchouli_route_bindings`，不再单设函数。写成一项以断言确认库与写作者都在，消费者只在能加工时启动。感知的一项单元测试原先以没有写作者的使魔接纳任务，现补上写作者替身。
