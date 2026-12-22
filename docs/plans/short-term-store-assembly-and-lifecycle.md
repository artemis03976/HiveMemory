---
title: 短期库的统一装配与生命周期交接
status: active
owner: patchouli
updates:
  - docs/patchouli/memory-library.md
  - docs/patchouli/README.md
  - docs/architecture/short-term-memory.md
  - docs/system/composition.md
  - docs/system/configuration.md
  - docs/PROJECT.md
  - docs/ROADMAP.md
last_reviewed: 2026-12-22
---

# 短期库的统一装配与生命周期交接

## 1. 没有写作者，谁还在用短期库

话题 A 的进展已写到第 8 轮。实例重启后没有配置模型，管理页仍能读到已有进展。这时有人打开话题详情，短期库已经把读取交给工作线程，查询还没开始，系统就收到关停请求。此时没有写作消费者可以等，但还有一次读取必须在释放连接前完成。

[当前装配](../../src/hivememory/patchouli/runtime/core.py)把 Profile 与话题库交给[书库](../patchouli/memory-library.md#3-书库怎样装配与开闭)，却直接创建短期库的 SQLite 实现。[短期运行时](../../src/hivememory/patchouli/short_term/runtime.py)拿到存储后构造 Store、开库、记下是否打开，还负责写作队列和关库。[短期使魔](../../src/hivememory/patchouli/services/short_term.py)连单独读一条进展也要经 `runtime.store` 取库。

[存储端口](../../src/hivememory/memory_library/short_term/store.py)约定，已交给存储执行的读写结束后才能释放连接。[SQLite 实现](../../src/hivememory/memory_library/short_term/sqlite_storage.py)还有两个可以独立复现的缺口。

1. 读写和关闭各自交给线程，到了线程里才争同一把锁。把读取停在取得锁之前，后交出的关闭可以先拿到锁。读取恢复后会遇到“短期库尚未打开或已经关闭”。
2. 关闭先执行 `PRAGMA wal_checkpoint(PASSIVE)`，再释放连接。让检查点抛出异常，后面的 `close()` 就被跳过，原连接仍能执行查询。

**交付目标**是让书库按短期开关装配和开闭唯一一份短期库，使魔直接使用它，运行时只管理写作的执行状态。关停时，短期运行时等待消费者完成已经开始的进展提交及核对，存储还要等待来自其他调用方的读写完成。

保留现有开关与路径、数据库格式、进展编号与接续、感知划批、队列策略和读取结果。无需迁移数据。中期保持隔离，沿用现有健康报告，不接入 Qdrant，不增加跨层开关、任务持久化或面向 Agent 的读取入口。

## 2. 从开关到写作消费者

沿用 [Patchouli 最小架构](../ideas/patchouli-minimal-architecture.md#23-谁选择存储介质谁管理存储资源)的分工。业务与存储共用 `patchouli.short_term.enabled` 这一个选择，能否加工还取决于开库结果和写作者。

### 2.1 一份短期库直接交给使魔

- [PatchouliRuntime](../../src/hivememory/patchouli/runtime/core.py) 只在启用时把按现有规则解析的 `short_term_path` 传给书库构建函数。停用时传 `None`，不接触库文件和伴生文件。移除直接构造 SQLite 的 `_build_short_term_runtime`。
- [build_memory_library](../../src/hivememory/memory_library/library.py) 增加可省略的 `short_term_path`。给出路径时，构造 `ShortTermMemoryStore(SQLiteShortTermStorage(path))`，经 `MemoryLibrary.__init__` 注入可选的 `short_term`。构造不访问磁盘，书库持有 Store，只有 Store 经 `ShortTermStoragePort` 使用存储。
- `ShortTermMemoryStore.open()` 通过端口初始化，成功后 `opened` 才为真。`close()` 始终让端口释放实际取得的资源，失败时也清除打开标记。等待开库时可能被取消，不能凭标记为假就跳过关闭。书库与运行时不另存一份短期开库结果。
- `PatchouliRuntime` 根据 `memory_library.short_term` 是否存在决定是否创建 `ShortTermRuntime()`。启用短期但没有模型时，仍由运行时在关停时拒绝新请求。`ShortTermFamiliar` 常驻，分别注入 `memory_library.short_term`、短期运行时、共用的 `TopicWriter` 与局部总线。停用时前两项都为空。

运行时不持有 Store 或 Storage，移除开库用的 `start()` 和 `opened`。`serve(write_progress_entry)` 启动唯一消费者，拒绝重复启动或在关闭中启动。运行时继续负责整批登记、队尾、跨话题轮转、有限再试和暂停。`close()` 只收尾这些工作，不关库。

### 2.2 已写成和已安排分别从哪里取

沿用[短期记忆的局部契约](../architecture/short-term-memory.md#43-写进展记录)。例如 A 已写到第 8 轮，另有第 9～13 轮正在等待写作，此时查询已安排位置得到 13，读进展仍只能看到覆盖至第 8 轮的记录。

| 入口 | 使魔如何执行 |
| --- | --- |
| `short_term.read_entries` | 直接调用 Store 按编号或范围读回。读库无需写作者，也不查询消费者或话题队列 |
| `short_term.get_scheduled_until` | 有待办时取运行时队尾，其余话题从 Store 批量取末条覆盖的位置 |
| `short_term.submit_progress_tasks` | 核对整批归属、连续性与已安排位置，交运行时一次接纳。等待查库期间若开始关停，登记时仍须拒绝整批 |
| `write_progress_entry` | 只供消费者回调。使魔读已有进展，经局部总线从话题取原文，调用写作者，再按取材时的末条追加。写入结果不明时由 Store 按原编号回读核对 |

前三条局部路由始终挂载。短期运行时一旦开始关闭，新请求优先以 `shutting_down` 拒绝。正常运行时沿用以下区别。

| 状态 | 读进展 | 查已安排位置与提交任务 |
| --- | --- | --- |
| 停用 | `short_term_disabled` | 同左 |
| 启用但库打不开 | `short_term_storage_unavailable` | 同左 |
| 已开库，缺写作者 | 可读 | `short_term_writer_unavailable` |
| 消费者意外退出 | 可读 | `consumer_stopped` |
| 单个话题暂停 | 可读 | 可查位置，仅该话题提交时拒绝，原因为 `progress_paused` |

[话题管理服务](../../src/hivememory/patchouli/application/topic_management_service.py)仍只将停用和库打不开解释为拿不到进展。库可读但没有条目时，列表显示零条，详情给出空序列。实际读取错误与关停拒绝照常传播。

## 3. 何时可以释放连接

### 3.1 关库不能越过已交出的读写

短期库沿用单连接和现有线程池。SQLite 实现在把操作交给工作线程之前就确定读写与关闭的先后。可以在异步入口串行提交，等线程中的实际工作结束再让下一项进入。关库开始后不再接纳新的读写，先前已交出的操作即使还没拿到线程锁，也必须先结束。

调用方取消等待时，已经交出的操作仍受保护。可沿用 [join_shielded](../../src/hivememory/components/cancellation.py) 等实际工作结束再传播取消。保护范围只到本次存储操作结束，取话题原文和等待模型期间不占用连接。不增设短期专用线程、另一条任务队列或运行时读写登记表。

关闭时即便检查点抛错也要尝试关闭连接并清掉持有的引用。保留最先的错误，后续释放错误也要可诊断。未打开、初始化失败或已经关闭时可安全重复关闭。保留现有检查点策略与写事务，不重建或删除原库。

### 3.2 系统先结束业务，再闭馆

[PatchouliSystem](../../src/hivememory/patchouli/system.py) 决定先后，[MemoryLibrary](../../src/hivememory/memory_library/library.py) 分别处理已装配的库。书库的开闭都不能因没有话题库就提前返回。空书库、只有 Profile 或只有短期库时均无需话题线程。

**启动**

1. Patchouli 启动话题线程并开馆。书库先在话题线程打开话题库，成功后再按需异步打开短期库。话题库打开失败时不创建短期库文件。
2. 只有短期开库的 `StorageOfflineError` 在书库内隔离，记录 `short_term_storage_unavailable` 及错误类型，保留原文件。话题仍能工作。其他错误或取消照常传出，等待已经交出的初始化结束后走系统统一收尾，保留最初的失败或取消。
3. 开馆返回后话题运行时接受操作。仅在使魔的 `processing_unavailable_reason` 为空时启动消费者。随后挂载路由和公共入口，仍按调度配置和加工条件注册[感知扫描](../patchouli/perception.md#4-发现新增交互与划出进展范围)。

**关停**

1. 停止感知检查，短期运行时拒绝新请求，取消并等待消费者退出，丢弃内存待办。等待模型时可中止。已经开始的提交由使魔保护到追加及必要的回读核对结束。下次启动由感知按实际写成的末条重新发现缺口。
2. 话题运行时收尾已接纳的工作，再卸下公共入口和局部路由。书库先关闭短期库，等仍在执行的读写结束并释放连接，再在话题线程关闭话题库。最后由系统退出话题线程。
3. 短期库关闭出错也要继续关闭话题库并退出线程。正常关停报告首个错误，其余错误留诊断。部分启动、重复停止和停止方再次取消都沿用系统的收尾保证。

## 4. 分阶段实施与验收

按[阶段验收规则](./README.md#分阶段实施与验收)分别验证、自审、提交和报告。每阶段提交后等待 owner 明确验收。

### 第一阶段　短期库独立保证开闭安全

在 Store 和 SQLite 实现落实开闭与第 3.1 节的保证。暂时仍由短期运行时构造 Store、调用它的开闭并隔离开库失败，打开状态只从 Store 取得。书库与系统的启动顺序不动，现有读写和感知照常可用。

- [Store 测试](../../tests/unit/memory_library/short_term/test_store.py)核对成功、失败与取消后的开闭。即使尚未记下打开成功，已经取得的资源也能释放。保留接续冲突和结果不明时的回读验证。
- [SQLite 测试](../../tests/unit/memory_library/short_term/test_sqlite_storage.py)用临时实库和事件控制次序。除已有的锁内读取外，把已交出的操作停在取得锁之前，此时发起关闭，放行后验证读写先完成、连接后关闭。覆盖调用方取消等待的情况，重开后核对已提交内容。
- 单独使检查点抛错，验证关闭报告故障，原连接已无法执行查询，重复关闭安全，重开仍读到原记录。
- 在 [Patchouli 启停测试](../../tests/unit/patchouli/test_patchouli_system.py)中验证初始化途中取消仍会释放资源，在[运行时测试](../../tests/unit/patchouli/short_term/test_runtime.py)中核对消费者退出与关库的先后。

回退本阶段提交即可恢复原开闭实现与两个已知缺口。库文件和已写成的进展无需还原。

### 第二阶段　书库接管开闭，使魔直接使用短期库

一次调整书库构建、Patchouli 装配与启停、使魔、运行时及其调用方和测试夹具。移除运行时对存储的依赖，不保留两套开闭入口。

- [书库测试](../../tests/unit/memory_library/test_memory_library.py)覆盖空书库、仅 Profile、仅话题、仅短期与组合装配。构造不落盘，话题开闭仍在原线程，短期单独启用无需该线程。短期关闭抛错时仍能关闭话题库。
- [运行时测试](../../tests/unit/patchouli/short_term/test_runtime.py)直接用写作回调验证队列、再试、暂停与关闭，无需建立数据库。由 [Patchouli 启停测试](../../tests/unit/patchouli/test_patchouli_system.py)验证开库失败、初始化中取消、缺写作者与消费者启动条件。核对路由和扫描的挂载条件、启动失败收尾及关库失败后线程退出。
- [使魔测试](../../tests/unit/patchouli/services/test_short_term.py)验证第 2.2 节的接续、整批接纳与错误语义。[话题管理测试](../../tests/unit/patchouli/application/test_topic_management_service.py)核对列表只取末条、详情取全部、空库与不可用能区分。

交接后短期仍可独立停用，话题与 Profile 照常使用。回退第二阶段提交即可恢复由短期运行时开闭的装配，保留第一阶段的两项修复。

### 整份 PR 验收

在[短期写作](../../tests/integration/patchouli/test_short_term_writing.py)与[话题访问链路](../../tests/integration/patchouli/test_topic_access_chain.py)中核对三种关停时机。每个场景从覆盖到第 8 轮的进展开始，重启前后使用同一份临时实库。写作场景控制原文和停顿，使第 9～13 轮恰好划为一批。使用可控写作者，无需外部模型和中期服务。

1. **没有写作者，正在读详情。** 重现开头的场景。短期运行时开始关闭后，使魔拒绝新请求，已交给存储的读取先于连接释放完成。停用短期再启动不碰原库，重新启用后仍能读到第 8 轮的进展。
2. **第 9～13 轮已达到触发条件，仍在等模型。** 关停不强制写完待办。重启后感知从第 9 轮补起，原进展保留。
3. **同一范围已开始提交。** 关停等待提交完成，结果不明时等按编号核对完再闭馆。重启后该范围只有一条进展，感知不重复安排。

通过[文档晋升门禁](../DOCUMENTATION.md#27-开发分支设计稿晋升门禁)后，按最终实现更新 `updates` 中的事实文档与路线图，复核最小架构 Idea 中短期库的现状与假设，按 Plans 规则处理本计划、索引和入链。

## 5. 实施与收尾记录

实施起点为 `fcef789b`。第 1 节描述的是起点的实现。

### 第一阶段　已验收（`4dc831d9`）

`SQLiteShortTermStorage` 的开库、读写与关库在异步入口按请求的先后排队，轮到一项才交给工作线程，等它在线程中真正结束再让下一项进入。原来的线程锁随之移除。关库先取下连接再执行检查点，检查点出错也释放连接，传出检查点的错误，释放时的错误记入日志。`ShortTermMemoryStore` 增加 `open`、`close` 与 `opened`。短期运行时仍构造 Store 并隔离开库失败，自己的 `opened` 已移除，使魔改从 Store 读取。

实施中定下的细节：

- 还在排队时被取消的读写不再执行。已经交给线程的由存储等到结束，再传出取消。这一条写进了 `ShortTermStoragePort` 的约定，运行时开库时不再另外屏蔽取消。
- 关库之后才到的读写排在关库后面，仍以“短期库尚未打开或已经关闭”拒绝，没有另设关闭标记。
- 关库的错误保持原来的类型传出，没有转换。

验证结果：

- 新测试在起点的代码上重现了两个缺口，在本阶段的代码上通过。测试在操作交给线程、开始执行之前扣住它，等所有越过它的操作做完才放行，先后由事件决定。
- 在副本中逐一改坏 10 处，包括去掉排队、去掉取消屏蔽、检查点失败后不释放、只在记为打开时才关闭，以及先关库再等消费者，每一处都有测试失败。
- 离线快速集排除 real_infra、live_llm、e2e、slow，单元 3371 项通过、7 项失败、1 项跳过，集成 620 项通过、2 项失败。失败的 9 项 Workspace 测试仍期待预检索，与起点逐项相同。mypy、Ruff 与 Black 检查通过。
- 初始化途中取消由原有的 Patchouli 启停测试覆盖，取消一次、两次和放行后开库失败都通过。

无设计偏差，库文件格式没有变化。撤销本阶段提交即可回到起点的开闭实现，已写成的进展无需处理。

### 第二阶段　已实现并验证，等待验收

书库按 `short_term_path` 装配唯一一份 `ShortTermMemoryStore`，开馆时在话题库之后打开它，闭馆时在话题库之前关闭它，并隔离短期库打不开的 `StorageOfflineError`。Patchouli 只在短期启用时给出路径，停用时短期库与短期运行时都不装配。短期使魔由构造参数取得这份 Store。`ShortTermRuntime` 移除了存储参数、`store` 与 `start`，只剩待办、消费者与关闭标记，`_build_short_term_runtime` 随之删除。原来夹在开馆与启动消费者之间的开库步骤并入开馆，系统的关停步骤与次序不变。

实施中定下的细节：

- 短期库关闭出错时书库仍关闭话题库，再传出短期库的错误。话题库也出错时，它的错误以 `reason=topic_store_close_failed` 记入日志。
- 书库闭馆时不看短期库是否记为打开，始终交给它关闭。初始化途中取消时取得的连接因此也能释放。
- `serve` 只拒绝重复启动和关闭之后启动。库是否打开由启动的一方经 `processing_unavailable_reason` 判断，运行时不再重复核对。
- 开库失败的日志随隔离一起移到书库，`reason=short_term_storage_unavailable` 不变，文字改为“本次运行没有短期记忆”。
- 测试夹具 `open_topic_services` 改为接收短期 Store，按生产的次序开闭，各测试不再自行启停短期运行时。

三种关停时机的场景已随测试迁移写好。没有写作者时读到一半关停的场景在话题访问链路，等待模型、提交已开始和提交后正在核对的场景在短期写作。

验证结果：

- 在副本中逐一改坏 16 处，包括颠倒两个库的开闭次序、短期库关闭失败后跳过话题库、只在记为打开时才关闭、隔离所有错误、停用时仍装配、不看能否加工就启动消费者，以及先闭馆再等消费者，每一处都有测试失败。
- 离线快速集排除 real_infra、live_llm、e2e、slow，单元 3377 项通过、7 项失败、1 项跳过，集成 624 项通过、2 项失败。失败的 9 项与第一阶段逐项相同，仍期待预检索。mypy、Ruff、Black 与总线路由类型检查通过。

无设计偏差，库文件格式没有变化。撤销本阶段提交即可恢复由短期运行时开闭的装配，第一阶段的两项修复保留。

### 留到最终收尾的事实文档

- [记忆书库](../patchouli/memory-library.md)仍说短期库由短期运行时开闭，装配函数只收 Profile 与话题的目录。
- [Patchouli](../patchouli/README.md) 的装配、启停次序与代码入口表仍以短期运行时管理短期库，并列出已移除的 `start`、`opened` 与 `store`。
- [短期记忆](../architecture/short-term-memory.md)的关闭说明、[系统配置](../system/configuration.md)的 `patchouli.short_term` 说明和[系统装配](../system/composition.md)需按新的归属核对。
- [最小架构 Idea](../ideas/patchouli-minimal-architecture.md) 仍把短期库列为尚未由书库装配。
