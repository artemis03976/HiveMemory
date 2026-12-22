---
title: 话题库的统一装配与生命周期交接
status: active
owner: patchouli
updates:
  - docs/patchouli/memory-library.md
  - docs/patchouli/README.md
  - docs/architecture/data-model.md
  - docs/system/composition.md
  - docs/workspace/identity-and-authorization.md
  - docs/governance/reliability/idempotency-and-retry.md
  - docs/help/topic-timeline-replay.md
  - docs/PROJECT.md
  - docs/ROADMAP.md
last_reviewed: 2026-12-22
---

# 话题库的统一装配与生命周期交接

## 1. 一轮交互写到一半，谁来关库

交互 I 已经确认归入 A。等 I 交回时，A 已经换出话题池。接收操作刚交给话题线程，调用方就停止等待，随后系统关停。下一次启动，导入方原样重交 I。它应当得到 A 中第一次写成的那一轮，位置与接收时间不变，A 也不因此重新入池。

[当前话题系统](../patchouli/README.md#34-话题时间线上的交互归属与话题池)已经能做到这件事。困难在于，存储如何组织、谁还在读写、谁可以关库分散在同一条调用链上。

- [话题使魔](../../src/hivememory/patchouli/services/topics.py)确认新话题时先按 Workspace 要库，没库就连同第一个话题建库，有库才在其中建题。查归属、读概况与命名同样要先取得单库。
- [话题运行时](../../src/hivememory/patchouli/topics/runtime.py)定义 `TopicStoreManager`，在专用线程上创建分库管理对象 `TopicStores`，把它交给使魔使用，停机时关库并退出线程。单库实现同时决定重交是否冲突、分配位置、追加 JSONL 和恢复 SQLite 索引。
- [书库](../patchouli/memory-library.md#3-书库怎样装配与开闭)目前只装配 Profile。[PatchouliSystem](../../src/hivememory/patchouli/system.py)开馆时话题线程还没建立，闭馆时线程已经退出。直接把库移进书库会丢失 SQLite 连接所需的同线程保证。

**交付目标**是让书库统一装配和开闭一份逻辑话题库，使魔与运行时共享它。改变物理分库方式时，归属确认、话题池和读取用例都无需改写。以开头的重交场景和 [Lab 回放](../help/topic-timeline-replay.md#3-运行时回放)验证交接，同时收束按 ID 查概况的局部契约。

本次保留现有物理分库、文件格式、配置、六条话题局部路由及全部公开行为。短期库仍由短期运行时开闭，中期保持隔离。无需迁移数据，不改话题池策略、感知划批、记忆生成或原文交付。旧日志导入和[首次建库中断后残缺目录的处理](../todo/topic-store-atomic-first-build.md)各自独立。

## 2. 一份逻辑库，两个使用方

沿用 [Patchouli 最小架构](../ideas/patchouli-minimal-architecture.md#4-话题系统中业务在哪里定义在哪里执行)的分工。所有业务操作按完整的 `WorkspaceIdentity` 限定归属，物理路径、连接和目录锁只在存储实现内出现。

| 组件 | 持有的资源或状态 | 自己决定的事 |
|:---|:---|:---|
| `PatchouliRuntime` | 一份书库、话题运行时与使魔 | 按配置选择装配项，向使用方注入同一份 `TopicStore` |
| `PatchouliSystem` | 子系统启停顺序与路由挂载 | 何时能接单，何时工作已结束、可以闭馆与释放线程 |
| `MemoryLibrary` | 装配好的逻辑 Store | 统一开馆、闭馆，未装配的库不访问 |
| `TopicFamiliar` | 逻辑 Store、运行时、可选写作者与事件发布能力 | 怎样确认与接收，何时访问池、发布事件、发起命名，怎样组合查询 |
| `TopicRuntime` | 专用线程、操作名额、待写回登记、各 Workspace 的话题池和在途任务 | 有序执行、按 LRU 换出、命名去重、收尾。只为恢复和保存近期顺序使用同一份 Store |
| `TopicStore` | 存储端口与时钟 | 话题建立与元信息更新、交互唯一性、位置和接收时间、时间线查询的含义 |
| `FileTopicStorage` | 已打开的目录、锁、`RecordFile` 与 `TopicIndex` | 定位与核验归属、首次建库、复用连接、落盘、索引及故障恢复 |

### 2.1 一次确认或接收只交给线程一次

使魔定义同步操作，运行时把整个操作交给同一条话题线程。以下示意接收路径，提前确认也复用同一段归属判断。

```python
def _receive(self, workspace, interaction, target):
    topic_id, created = self._determine(
        workspace, interaction.interaction_id, target, _first_user_message(interaction)
    )
    placed, appended = self._store.append(workspace, topic_id, interaction)
    self._runtime.remove_pending(workspace, interaction.interaction_id)
    return InteractionSubmitResult(
        interaction_id=interaction.interaction_id,
        topic_id=placed.topic_id,
        appended=appended,
        new_topic=created,
    )
```

1. `_determine` 先查运行时的待写回登记，再查 Store 中已经写成的归属。已有归属就沿用，忽略新的目标，不刷新池。只有第一次确认才要求目标。指定已有话题时核实其存在，池外也可选。`NEW_TOPIC` 沿用由交互 ID 推出的话题 ID，以初始请求建立或沿用同一话题。
2. 确认成功才登记和访问。使魔决定这一次算访问，运行时移动成员、按容量换出并保存近期顺序。查询、命名、已确认后的写回和重交均不算访问。待写回登记不落盘，换出不清除，重启后只从时间线认出已写成的交互。空话题可独立保留。
3. 追加失败或结果不明时保留登记。存储确认写成或核实原样重交后才清除。查归属至追加之间没有异步让出点，也不把建题和追加合成一个可撤销的事务。
4. 使魔在事件循环上按实际结果发布 `topic.created`，只对实际新增考虑命名。运行时持有结果处理任务，即使调用方离开也继续。命名仍在话题线程取材和核对写回，模型调用在线程外完成，换出不取消命名。写作者缺席不影响接收或回读。

### 2.2 Store 保证事实，Storage 兑现写入

从现有单库实现中提取逻辑 `TopicStore`，通过 `TopicStoragePort` 注入存储。端口按领域数据表达操作，例如按归属查已存交互、写入已确定位置的 `TopicInteraction`、读取范围与计量。端口不交出 Workspace 的库对象、文件偏移或索引连接。将原 `TopicStores` 的目录管理和原单库的介质操作合入文件实现，单目录资源可在其内部保管。移除运行时的 `TopicStoreManager`、`stores` 入口和使魔的 `_store_of`，不保留两套平行的 Store 接口。

| 操作 | Store 的约束 | 文件实现的责任 |
|:---|:---|:---|
| 建题 | `create_topic_if_missing` 返回本次是否新建，已有话题直接沿用。Lab 显式重复建题仍核对建立时的初始元信息，冲突时拒绝。两条路径均保留后续命名 | 接收已构造的 `Topic`，首次写入时连同首条建立记录建库，只读不存在的 Workspace 不建目录 |
| 追加 | 先按交互 ID 核对完整内容。相同返回首次归属、位置、接收时间和 `appended=False`，不同报 `TopicConflictError`。首次追加要求话题存在，由 Store 取下一位置与首次接收时间 | 保持唯一性与位置连续校验。原文同步落盘后，在同一 SQLite 事务更新索引与进度，完成后才确认 |
| 命名 | 标题与摘要成组更新。当前值已等于目标时不重复写，前值变化时拒绝过期更新 | 持久化元信息变化，不改变交互位置或增量游标 |
| 近期顺序 | 读写按访问顺序排列的 ID，保留故障来源 | 近期表可随索引重建清空，独立于原文写入与恢复 |

运行时首次使用话题池时过滤失效成员、去重并保留容量内最近的成员。仅近期表读取失败时告警并从空池开始，保存失败时保留内存顺序。把原先的 `stores.open(workspace)` 移进存储实现后，仍须让原始库打开失败和归属核验失败传出，避免把它们一并当作近期表故障。

保留[原文与索引的恢复规则](../patchouli/memory-library.md#16-话题时间线独立保存的交互原文)。原文已写成但索引未提交时，报告失败阶段及记录是否可能写成，下一次读写先恢复索引再核对。目录名仅用于定位，已有目录以首条记录核验归属。残缺目录不覆盖，不把故障解释为空库。枚举 Workspace 无法核验其中一份时整次失败。

## 3. 四种概况选择，三种存储查询

保留 [`topic.list_overviews`](../../src/hivememory/patchouli/contracts/local_routes.py)。调用方知道 ID 时没有必要先找话题池，列出池成员的调用方也无需另调路由取得 ID。两者由使魔确定有序 ID 序列，在一次线程操作中调用同一个 `get_topics`。

| `selection` | ID 或起点由谁给出 | Store 操作与结果 |
|:---|:---|:---|
| `pool` | 运行时的近期顺序，由使魔反转为最近访问在前 | `get_topics(workspace, ids)`，含空话题，游标为空 |
| `by_ids` | 调用方传 `topic_ids`，可含池外话题 | `get_topics(workspace, ids)`，按输入顺序返回，游标为空 |
| `all` | 整个 Workspace | `list_topics(workspace)`，含空话题，按建立顺序返回概况与末端 |
| `changed` | 可选 `after_interaction_id` | `list_topics_changed_after(workspace, after)`，按各话题最后一次追加的先后返回概况与末端 |

局部返回形状仍为 `tuple[tuple[TopicOverview, ...], str | None]`。`all` 与 `changed` 的末端取自同一次读取时最后追加的交互 ID，即使本次没有新增也返回当时的末端，从未追加时才为空。增量起点省略时从第一轮算，未知起点报 `ResourceNotFoundError`。建题、改名和重交不构成新增。

- `TopicOverviewSelection` 中 `by_id` 改为 `by_ids`，单值参数改为 `topic_ids: tuple[str, ...] | None = None`。`by_ids` 必须传入元组，其余范围不得指定 ID。只有 `changed` 可提供增量起点。参数与选择不符时仍在交接前报 `ValueError`。不保留旧写法或另增路由。
- `get_topics` 跳过本 Workspace 未找到的 ID，保留重复项和输入顺序。例如 `(B, X, A, B)` 中 X 不存在时返回 `(B, A, B)`。空元组得到空结果，不扩大为全量读取。存储错误原样传出。所有选择都不刷新池或读取交互正文。
- [话题应用服务](../../src/hivememory/patchouli/application/topic_management_service.py)的 `get_topic_detail`、`get_topic_data` 和 `read_history` 改传 `topic_ids=(topic_id,)`，保留归属复核。缺失或越域时详情仍报未找到，选中话题和历史读取仍返回空值。列表继续用 `pool`，是否展示空话题由应用服务决定。感知继续用 `all` 与 `changed`。
- `topic.read_interactions` 维持原有多段闭区间、整次成败及两种视图。`measure` 只取计量，`full` 才读交互原文。局部契约与调用方一起切换，公开 API、句柄、授权和事件均不变。

## 4. 让话题线程覆盖存储的整个使用期

[装配函数](../../src/hivememory/memory_library/library.py)在 `agent_profiles_dir` 之外接收可选的 `topic_dir`，用显式构造和注入完成装配。以下示意线上实例的依赖关系。

```python
def build_memory_library(
    *, agent_profiles_dir: Path | None = None, topic_dir: Path | None = None
) -> MemoryLibrary:
    profiles = AgentProfileStore(agent_profiles_dir) if agent_profiles_dir is not None else None
    topics = TopicStore(FileTopicStorage(topic_dir)) if topic_dir is not None else None
    return MemoryLibrary(agent_profiles=profiles, topics=topics)
```

[`PatchouliRuntime`](../../src/hivememory/patchouli/runtime/core.py) 向装配函数提供两个目录，沿用现有 Profile 校验。话题依赖在同一处交给两个使用方。

```python
store = self.memory_library.topics
if store is None:
    raise RuntimeError("Patchouli 已启用话题系统，书库缺少 TopicStore")
self.topic_runtime = TopicRuntime(store=store, pool_capacity=capacity)
self.topics = TopicFamiliar(
    store=store, runtime=self.topic_runtime, topic_writer=self.topic_writer,
    runtime_events=self._runtime_events,
)
```

保留 `MemoryLibrary.__init__` 直接接收 Store 的入口。构造不访问磁盘。开发线仍需要 Profile 和话题库，缺少必需依赖在装配时失败。空书库和只装 Profile 的书库仍可独立开闭，不需要话题线程。健康检查不为探测而遍历或打开分库，公开的记忆可用性保持原义。

`TopicRuntime` 提供在现有话题线程上执行一个同步操作并等待完成的能力。组合根在书库开闭时只传入这一执行能力，书库借它执行 `TopicStore.open/close`，Store 管理自己的 Storage。书库不导入上层 Runtime，不自行创建线程。开闭不占业务名额，不受停止接单影响。常规业务仍经运行时的有界交接，所有 Workspace 共用一条线程。

| 时机 | `PatchouliSystem` 协调的顺序 |
|:---|:---|
| 启动 | 建立话题线程，暂不接单 → 开馆，在话题线程检查根目录，分库按需打开 → 允许话题工作，按现有条件启动短期库与消费者 → 挂载局部及公开路由，登记感知检查 |
| 停止 | 在上层进程与导入收尾后撤销周期工作 → 结束短期消费者对原文的使用 → 话题运行时拒绝新交接并收尾 → 卸载路由 → 闭馆，在话题线程关闭已打开的库 → 释放线程 |

把运行时的业务收尾（`drain`）与最终释放线程（`close`）分开。收尾先等待已接纳的确认与接收处理完结果，再取消并等待命名，最后等全部已交出的线程操作结束。已经交出的写回必须完成。调用方停止等待不归还名额，名额用尽继续以 `capacity_rejected` 拒绝。开馆完成前与停止接单后，外部交接以 `shutting_down` 拒绝。

根目录留有旧版话题日志时开馆失败，保留原文件，短期库不启动。启动失败或取消沿用统一停止路径，在线程上的打开即使晚于取消完成也能释放资源。只启动了一部分和重复停止都能安全收尾。单库关闭失败仍记录并继续关其余库，闭馆步骤抛错也要释放线程。正常停止报告传出的首个收尾错误，启动失败保留原异常或取消。

[Lab 运行时回放](../../src/hivememory_lab/replay/topics.py)装配只含话题库的书库，共用同一套使魔、运行时与交接顺序。由文件实现限定为 `--dir` 给出的已建单库，在线程内打开并核对归属，不另拼目录、不建库，位置回查使用同一份库。普通离线命令保留显式 `create --init`、回读和强制重建索引的能力，不为这些操作增加生产路由。

## 5. 分阶段实施与验收

按[阶段验收规则](./README.md#分阶段实施与验收)逐阶段提交并等待验收。各阶段保持线上话题接收、查询、命名和按配置启用的短期加工可用。沿用当前文件格式，每阶段均可停机后仅撤销该阶段提交，保留期间写成的资料，无需回滚数据。

### 阶段一　使魔与运行时共用一份逻辑库

在 [`memory_library/topics`](../../src/hivememory/memory_library/topics/) 完成 Store 与 Storage 分工，同步切换使魔、运行时、装配入口、Lab 与[共用测试夹具](../../tests/helpers/topics.py)。暂由话题运行时在原线程开闭注入的逻辑库。局部路由仍接受 `by_id`，使魔在内部用单元素序列调用 `get_topics`。不留供业务取得物理库的过渡接口。

- [存储单元测试](../../tests/unit/memory_library/topics/)守护建题两种语义、追加核对、位置、元信息冲突、范围与近期顺序。[真实文件测试](../../tests/integration/memory_library/topics/test_store.py)验证首次建库、目录锁、归属隔离、原文已落盘而索引未更新时的恢复和重建。
- [使魔](../../tests/unit/patchouli/services/test_topics.py)与[运行时](../../tests/unit/patchouli/topics/test_runtime.py)分别验证何时访问、换出与待写回相互独立。用 [Lab](../../tests/integration/hivememory_lab/replay/test_topics.py)对照提前确认和写回时才确认，原文一致，池顺序随确认时机变化。

### 阶段二　按 ID 统一取概况

同一提交切换局部声明、使魔、所有消费者和测试替身。保持阶段一的开闭方式。使魔测试覆盖参数边界、输入顺序、缺失与重复、空池、池外及空话题、增量末端与无访问副作用。[应用服务](../../tests/unit/patchouli/application/test_topic_management_service.py)和[真实访问链](../../tests/integration/patchouli/test_topic_access_chain.py)核对单项调用、越域结果与已有展示行为。回归命名和感知，确认不增加取池成员的第二次 RPC。

### 阶段三　书库接管开闭

将介质选择和开闭移交书库，调整线上与 Lab 的线程交接。运行时保留业务收尾和线程释放。开闭相关测试随责任转移。

- [书库](../../tests/unit/memory_library/test_memory_library.py)验证空装配、仅 Profile、仅话题及组合装配。未选中的存储不访问，未建题的 Workspace 只读后不留目录。
- [Patchouli 启停](../../tests/unit/patchouli/test_patchouli_system.py)和[系统关闭](../../tests/unit/system/test_lifecycle.py)用可控事件阻住开库或追加，验证开馆取消、挂载失败、调用方离开、满额关停和清理出错。停止后目录可立即重开，不残留线程或路由。Lab 正常结束和坏行中止后同样验证释放。

### 整份 PR 的验收出口

在实际装配上跑通第 1 节的交互，重启后先核对已写成的归属，再原样重交和回读。确认只有一份原文、首次位置与接收时间未变、未再次命名或访问池。另核对只确认未交回的一轮，重启后空话题在，待写回登记不在。回归[并发重交](../../tests/integration/patchouli/test_workspace_interaction_retry.py)、短期自动加工与包分层，确认无需中期库、Qdrant 或真实模型。

最终收尾按[文档晋升门禁](../DOCUMENTATION.md#27-开发分支设计稿晋升门禁)更新 `updates` 所列文档，复核最小架构 Idea 和相关 Todo 的代码入口，处理索引与入链。

## 6. 实施与收尾记录

实施起点为 `21d99b33`，代码与 `dev/memory-redesign` 的 `cc57f60f` 相同。第 1 节描述的是起点的实现。

### 阶段一　已验收（`903bab37`）

使魔与运行时使用装配时注入的同一份 `TopicStore`。它判断重交、位置、范围与元信息冲突，经 `TopicStoragePort` 读写。`FileTopicStorage` 按 Workspace 定位和复用目录，单个目录的原文、索引、锁与恢复由内部的 `TopicDirectory` 负责。`TopicStores`、`TopicStoreManager`、运行时的 `stores` 与使魔的 `_store_of` 已移除。话题库仍由话题运行时在话题线程上开闭，`by_id` 与六条局部路由不变。

实施中定下的细节：

- 近期话题表的故障以错误的 `stage` 取 `recent_topics` 标明。原先恢复不了索引时，池也会从空开始，随后的保存会覆盖原来的顺序。现在只有这张表读不出时才从空池开始，其余故障传出，恢复后仍读回原来的池。
- 读回话题池因此可能失败，首次确认改为先访问话题、再登记待写回，失败时两样都不变。
- Lab 的 `--dir` 只有一个目录，由 `FileTopicStorage` 的子类 `SingleTopicStorage` 限定。它也承担 `create --init` 与强制重建索引，替代 Lab 原来的 `_GivenLibrary`。
- 目录定位、首次建库、目录锁与枚举的测试使用真实文件，从单元测试移到集成测试的 `test_file_storage.py`。

验证结果：

- 离线快速集 3970 项通过，覆盖率 95%。失败的 9 项 Workspace 测试仍期待预检索，与起点相同。Windows 跳过 1 项 POSIX 权限测试。包分层、路由类型、Ruff 和 Black 检查通过。系统 E2E 仍因缺少 `short_term.jsonl_storage` 无法收集。
- 在副本中逐一改坏 12 处判断，包括重交核对、过期改名、未知起点、故障来源与登记顺序，每一处都有测试失败。
- 用起点与本阶段的代码分别运行 Lab 文档中的命令，输出除时间外逐行一致。提前确认与写回时才确认的两组原文相同，池顺序随确认时机变化。
- 两版代码互相打开对方写成的目录并原样重交，位置与接收时间不变，原始记录的字节不变。撤销本阶段提交即可回退，数据无需转换。

### 阶段二　已验收（`2d831a09`）

`topic.list_overviews` 的 `by_id` 改为 `by_ids`，`topic_id` 改为 `topic_ids`。使魔把一组标识原样交给 `TopicStore.get_topics`，与话题池共用同一个查询。应用服务的话题详情、选中话题与历史读取各传一个标识，归属复核与缺失时的结果不变。感知继续用 `all` 与 `changed`，列表仍只请求一次 `pool`。没有保留旧写法，开闭方式与阶段一相同，无设计偏差。

- 使魔测试覆盖输入顺序、缺失、重复、池外、空话题、空元组与空池，以及参数不符时的拒绝。空元组算给出了标识，用在其他范围同样拒绝。顺序与重复的规则由 Store 的测试守护。
- 离线快速集 3971 项通过，覆盖率 95%，失败与跳过的项和阶段一相同。路由类型、Ruff 和 Black 检查通过。在副本中逐一改坏 7 处查询判断，每一处都有测试失败。
- 只改局部契约与查询，不涉及已写成的资料。撤销本阶段提交即可回到阶段一。

### 阶段三　已实现并验证，等待验收

`build_memory_library` 接收 `topic_dir`，装配 `TopicStore` 并随书库开闭。`TopicRuntime` 的启动拆成 `start`（建立线程）与 `accept_operations`（开始接单），关闭拆成 `drain`（收尾）与 `close`（退出线程）。书库的 `open` 与 `close` 经参数 `on_topic_thread` 借用 `TopicRuntime.execute_on_thread`，在话题线程上开闭话题库。`PatchouliSystem` 与 Lab 的 `runtime` 按第 4 节的次序协调。使魔、运行时与 Lab 的位置回查仍共用同一份库，其余 Lab 命令不变。

实施中定下的细节：

- 书库记着话题库是否开始打开过，打开失败或等待被取消时也不撤回。没有开过馆或已经闭馆时直接返回，不需要话题线程，只启动了一部分与重复停止因此都能安全收尾。
- 闭馆与退出线程是停止流程中两个独立的步骤，闭馆抛错后仍会退出线程。
- 旧版话题日志的拒绝与开馆途中取消，从运行时测试移到书库测试与 Patchouli 启停测试。运行时测试保留接单时机、满额、收尾次序与重复关闭。

验证结果：

- 离线快速集 3980 项通过，覆盖率 95%，失败与跳过的项和前两个阶段相同。包分层、路由类型、Ruff 和 Black 检查通过。
- 启停测试覆盖开馆途中取消、满额时关停且调用方已经离开、挂载失败和闭馆出错。停止后没有残留的话题线程与路由，目录可以立即重开，重交核对为已收下。
- 在副本中逐一改坏 20 处，包括开馆前接单、离开话题线程开闭、收尾前闭馆、不退出线程与漏记开馆，每一处都有测试失败。
- 用起点与本阶段的代码各运行 36 条 Lab 命令，包括正常结束、坏行中止和目录不存在，输出除时间与随时间位数变化的索引字节数外逐行一致。
- 不涉及文件格式。撤销本阶段提交即可回到阶段二。

### 留到最终收尾

更新事实文档、最小架构 Idea 与残缺目录 Todo 中对旧类名和 `stores.py` 的引用，以及 [Patchouli](../patchouli/README.md) 中的 `by_id`。
