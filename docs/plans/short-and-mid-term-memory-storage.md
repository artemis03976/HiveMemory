---
title: 短期记忆库与中期记忆库的存储恢复
status: active
owner: patchouli
scope: short-and-mid-term-memory-storage
code_paths:
  - src/hivememory/memory_library/library.py
  - src/hivememory/memory_library/topics/store.py
  - src/hivememory/memory_library/topics/models.py
  - src/hivememory/memory_library/topics/index.py
  - src/hivememory/memory_library/short_term/store.py
  - src/hivememory/memory_library/mid_term/store.py
  - src/hivememory/memory_library/mid_term/records.py
  - src/hivememory/memory_library/mid_term/index.py
  - src/hivememory/infrastructure/sqlite_database.py
  - src/hivememory/infrastructure/qdrant.py
  - src/hivememory/config/patchouli.py
  - src/hivememory/config/shared.py
  - src/hivememory/core/models/memory.py
  - src/hivememory/core/memory_access.py
  - src/hivememory/utils/time.py
  - src/hivememory/engines/memory_compiler/handlers/embedding.py
  - configs/config.yaml
  - src/hivememory/system/assembler.py
  - src/hivememory/infrastructure/model_service.py
  - src/hivememory/infrastructure/inference_worker.py
  - src/hivememory/patchouli/system.py
  - src/hivememory/patchouli/runtime.py
  - tests/unit/patchouli/test_system.py
  - tests/unit/system/test_assembler.py
  - tests/integration/patchouli/test_agent_profiles.py
  - tests/integration/patchouli/test_topics.py
  - tests/unit/core/models/test_memory.py
  - tests/unit/memory_library/test_library.py
  - tests/unit/memory_library/short_term/test_store.py
  - tests/unit/memory_library/mid_term/test_store.py
  - tests/unit/memory_library/mid_term/test_index.py
  - tests/integration/memory_library/mid_term/test_index.py
related_docs:
  - docs/ideas/memory-three-tier-architecture.md
  - docs/ideas/short-term-memory-and-context-compaction.md
  - docs/ideas/memory-write-side.md
  - docs/ideas/memory-read-side.md
  - docs/architecture/decisions/0004-memory-library-custody-criteria-and-independence-contract.md
  - docs/architecture/decisions/0005-resource-identity-and-lifecycle.md
  - docs/architecture/decisions/0006-resource-ownership-and-workspace.md
  - docs/architecture/decisions/0008-resource-access-and-authorization.md
  - docs/architecture/decisions/0012-memory-assets-and-consumption-views.md
  - docs/architecture/decisions/0013-sessions-interactions-and-topics.md
  - docs/governance/design/component-design.md
  - docs/governance/data-model/mutability.md
  - docs/governance/reliability/idempotency-and-retry.md
updates:
  - docs/patchouli/memory-library.md
  - docs/patchouli/README.md
  - docs/architecture/data-model.md
  - docs/system/configuration.md
  - docs/system/composition.md
  - docs/PROJECT.md
  - docs/plans/README.md
  - docs/ROADMAP.md
  - docs/archive/plans/README.md
last_reviewed: 2026-12-27
---

# 短期记忆库与中期记忆库的存储恢复

## 1. 三份资料可以分开使用

评测 A 已经收下 13 轮交互。第 2 条进展写到第 8 轮。中期上次处理到第 6 轮，留下了一条“可以复用缓存”的记忆。第 13 轮发现两组实验用的输入版本不同。

- 话题库能交出第 13 轮实际收到的工具结果。第 14 轮即使提前登记，也还没有位置。
- 短期库能回答“第 2 条写了什么，接下来从哪里读”。写成第 3 条后，覆盖位置才到 13。
- 中期库能读回旧结论，提交“仅输入版本相同时可以复用”的修订。核对这条正式记忆无须再打开 A。沉淀任务还要复核第 7～13 轮，不能从进展末轮或记忆版本推算其处理进度。

**短期库与中期库分别按配置启用，既能单独运行，也能和图纸、话题任意组合。中期索引可选。** 用给定的进展正文和记忆内容验证存储。怎样发现待办、生成正文、追踪沉淀进度、保存历次版本的证据，分别见[写入链路](../ideas/memory-write-side.md#33-加工范围与生成材料范围)与[读取链路](../ideas/memory-read-side.md)。独立实例与完整宿主走同一条生产装配路径。本次不增加记忆使魔、生成任务、检索编排、公开路由或读取缓存，也不迁移旧实例数据。暂停加工、任务接续和跨系统能力查询留给相关业务。

**第五阶段已实现，等待验收。** 根据 `96bbceb8` 的复核结果，[第五阶段](#阶段五-中期记忆的单条更新)将中期更新收敛到内容修订和元数据更新，处理标签规范化与客户端说明两处问题。第 3～6 节给出目标路径，第 7 节列出验收方法，第 8 节保留各阶段的实际交付记录。

### 1.1 从哪里恢复

按重建分支 `dbe47b41` 与原型 `prototype/memory-redesign-1`（`18154947`）核对。原型路径均相对于该提交的 `src/hivememory/`。旧版[书库文档](../patchouli/memory-library.md#12-中期记录系统与派生索引)可查历史语义，实际接入程度见[原型对照](../ideas/memory-three-tier-architecture.md#34-短期库与中期库分别保存什么)。

| 路径 | 可以复用的依据 | 重建时改变什么 |
|---|---|---|
| [现有话题库](../../src/hivememory/memory_library/topics/store.py) | 调用方只拿到具体 Store。登记复用归属查询，追加复用单轮读取，库内共用定位结果 | 话题的 JSONL 是原文，SQLite 索引可以重建。下面两库的 SQLite 是正式记录，损坏时不能删掉重建 |
| `memory_library/short_term/` | 已接入原型书库与写作。按话题连续编号和覆盖，支持从末尾读、批量查位置 | `ShortTermMemoryStore` 和唯一的 SQLite 实现合为一个具体库。端口上同名的四项操作不用再实现一次 |
| `memory_library/mid_term/` | 原型把记录事务与派生索引分开，运行时没有装配。阶段二、三用具体库接通了两者 | 保留独立的记录存储与可撤下的索引，只向书库交付一个 Store。去掉镜像端口、别名预查和提交后重读。[休眠与复活](../ideas/memory-three-tier-architecture.md#休眠与复活候选)、[合并](../ideas/memory-three-tier-architecture.md#中期记忆合并候选)留在 Idea |

[组件设计与能力组合](../governance/design/component-design.md)在这里有两个直接的检验。拿掉某个上层调用方，剩下的操作仍然能按资料的含义说清楚。已经拿到一份足以完成操作的记录，就沿调用链交下去。下文代码演示数据和调用顺序，省略 SQL 绑定、行解码和结构化报错的细节。名字和私有函数的拆分可以调整。

## 2. 从配置到开馆

### 2.1 分开选择四个库

沿用[图纸与话题的装配方式](../patchouli/README.md#配置决定装配哪些业务)。[PatchouliConfig](../../src/hivememory/config/patchouli.py) 决定选用哪些能力，`MemoryLibraryConfig` 只给出存储位置。代码默认值与[随附配置](../../configs/config.yaml)一致。以下是本计划涉及的配置节选，保留已有的 `patchouli.storage` 与 `shared.embedding.default`。

```yaml
patchouli:
  agent_profiles:
    enabled: false
  topics:
    enabled: false
  short_term:
    enabled: false
  mid_term:
    enabled: false
    index_enabled: false
  memory_library:
    agent_profiles:
      root_dir: ".hivememory/agent_profiles"
    topics:
      root_dir: ".hivememory/memory_library/topics"
    short_term:
      db_path: ".hivememory/memory_library/short_term/progress.db"
    mid_term:
      db_path: ".hivememory/memory_library/mid_term/memories.db"
```

`short_term.enabled` 选择进展库。`mid_term.enabled` 选择正式记录库，只有选中它才看 `mid_term.index_enabled`。因此关闭中期可以保留原来的索引选择，重新启用时仍按原配置装配。路径、Qdrant 地址和嵌入参数本身都不启用能力。改动开关后按新配置构造实例，运行中不切换。这里只涉及已设计存储的两层，长期记忆不预放开关。

短期与中期的数据库及伴随文件各用独立位置，不得相互覆盖或占用话题专用目录。尤其不能把正式记录库配置为话题的 `index.db`，[话题库](../../src/hivememory/memory_library/topics/store.py)会移除无法使用的索引并从原文重建。在位置配置中按路径检查冲突，无须打开未选中的库。

### 2.2 独立实例与完整宿主共用入口

[SystemAssembler](../../src/hivememory/system/assembler.py) 已把 `patchouli` 段和借用的全局总线交给 [PatchouliSystem](../../src/hivememory/patchouli/system.py)。嵌入参数来自 [`shared.embedding.default`](../../src/hivememory/config/shared.py)。组合根只补传这个配置值，不判断各层开关、不创建向量客户端或解析 Patchouli 的 LLM。

```python
# SystemAssembler._build_subsystems
patchouli = PatchouliSystem(
    config=self._config.patchouli,
    global_bus=runtime.global_bus,
    embedding=self._config.shared.embedding.default,
)

# 独立运行，已有的两个参数仍然足够装配不含向量索引的任意组合
cfg = PatchouliConfig.model_validate({"short_term": {"enabled": True}})
patchouli = PatchouliSystem(config=cfg, global_bus=bus)
```

门面只把可选的 `embedding` 随配置交给 [PatchouliRuntime](../../src/hivememory/patchouli/runtime.py)。独立实例选用索引时也显式提供这个配置段。配置段不完整是装配错误，服务暂时离线按第 5 节处理。

```python
# PatchouliSystem.__init__(config, global_bus, *, embedding=None)
self._runtime = PatchouliRuntime(config, embedding=embedding)

# PatchouliRuntime.__init__(config, *, embedding=None)
self.local_bus = AsyncSystemBus()
self.memory_library = MemoryLibrary(config.memory_library)
self.public_routes = ()

if config.agent_profiles.enabled:
    self.public_routes += self._assemble_agent_profiles()
if config.topics.enabled:
    self.public_routes += self._assemble_topics()
if config.short_term.enabled:
    self.memory_library.add_short_term()
if config.mid_term.enabled:
    if config.mid_term.index_enabled:
        self.memory_library.add_mid_term(qdrant=config.storage, embedding=embedding)
    else:
        self.memory_library.add_mid_term()
```

四项选择分别判断一次。现有 `_assemble_agent_profiles` 和 `_assemble_topics` 各自取库、交给对应使魔、注册局部处理者并返回公开绑定。本次短期和中期只需要书库持有开闭的对象，无须再写两层纯转发的 `_assemble_*`，也不为展示装配结果注册空路由。关闭话题仍能打开已有进展，启用话题也不会顺带启动进展写作。

### 2.3 库的创建、开闭与健康状态

[MemoryLibrary](../../src/hivememory/memory_library/library.py) 不读取 `enabled`。下文直接使用书库的例子和 Runtime 调的是同一组 `add_*` 方法。Runtime 在开馆前添加选中的库，每个库只能添加一次。各库在添加时取得配置中的路径，构造时不取得连接、不创建目录。索引构造时取一份连接与嵌入配置，之后复用配置对象不会改变索引的读写目标。

```python
# MemoryLibrary。省略与 add_topics 相同的开馆前、只能添加一次的检查。
def add_short_term(self):
    self._short = ShortTermMemoryStore(self._config.short_term.db_path)
    return self._short

def add_mid_term(self, *, qdrant=None, embedding=None):
    if (qdrant is None) != (embedding is None):
        raise ValueError("incomplete index configuration")
    index = None
    if qdrant is not None:
        # 只在选中时导入索引实现。构造只接收配置，开馆再取得资源。
        index = QdrantIndex(qdrant, embedding)
    self._mid = MidTermMemoryStore(self._config.mid_term.db_path, index=index)
    return self._mid
```

```text
MemoryLibrary
├── AgentProfileStore         现有图纸，按请求访问文件
├── TopicStore                现有话题原文和归属
├── ShortTermMemoryStore      进展正文、编号、原文范围
└── MidTermMemoryStore        对读者交付、写后同步、搜索与盘点
    ├── SQLiteMemoryRecords   正式记录、事务、删除记录与本地绑定
    └── QdrantIndex           可选，集合、点的投影与召回
```

```python
# MemoryLibrary，沿用已有的开闭馆顺序。图纸按次读写，没有长期开着的连接。
async def open(self):
    self._opened = True
    if self._topics is not None:
        self._topics.open()
    if self._short is not None:
        self._short.open()
    if self._mid is not None:
        await self._mid.open()    # 先开记录库，选了索引才初始化和盘点

@property
def empty(self):
    return all(store is None for store in (
        self._agent_profiles, self._topics, self._short, self._mid,
    ))

# PatchouliSystem.health
async def health(self):
    if self._runtime.memory_library.empty:
        return {"status": "empty"}
    return {"status": "ok" if self._started else "stopped"}
```

- `PatchouliSystem.start` 仍先开馆再挂公开路由。失败或取消沿现有 `stop` 撤回已挂载的路由，逆序关闭中期、短期、话题。每层释放自己已取得的资源，部分打开也能关闭。某一层关闭失败仍要收完其余资源。停止后同一实例可以用原装配重新开馆。
- 只开进展库时公开路由也是空的，`health` 以实际持有的 Store 判空。全空一直是 `empty`。装了库，启动前和停止后是 `stopped`，运行中是 `ok`。健康状态只说明装配与运行，不能据此承诺语义搜索可用。不另存一份启用清单。
- 未选中的库不访问文件。选中的正式库打不开时启动失败，不替换为空库。两库各有独立的连接和事务，沿用单实例管理一份存储的边界。短事务不等待模型、网络或其他库，不能用话题索引的删除重建策略处理正式库。
- 按 [ADR-0004](../architecture/decisions/0004-memory-library-custody-criteria-and-independence-contract.md)，连接与索引同步进度留在库内。关馆重开从正式记录恢复，不缓存正文、执行者工作状态或授权结论。

### 2.4 用同一入口切换组合

下面的调用片段用同一批临时路径 `locations`，`storage` 指向专用测试集合。每一行表示一次完整的构造、启动与停止。用总线已有的路由集合做差，避免把邻居的路由算给 Patchouli。缩写只在示例内使用。

```python
profiles = {"agent_profiles": {"enabled": True}}
topics = {"topics": {"enabled": True}}
short = {"short_term": {"enabled": True}}
mid = {"mid_term": {"enabled": True}}
indexed = {"mid_term": {"enabled": True, "index_enabled": True}}

async def observe(selection, *, embedding=None):
    config = PatchouliConfig.model_validate({
        **selection, "memory_library": locations, "storage": storage,
    })
    before = set(bus.list_routes())
    system = PatchouliSystem(config, bus, embedding=embedding)
    try:
        await system.start()
        status = (await system.health())["status"]
        added = set(bus.list_routes()) - before
    finally:
        await system.stop()
    assert set(bus.list_routes()) == before
    return status, added

assert await observe({}) == ("empty", set())
_, p = await observe(profiles)                         # 五条图纸路由
_, t = await observe(topics)                           # 一条交互接收路由
assert len(p) == 5 and len(t) == 1
assert await observe(short) == ("ok", set())
assert await observe(mid) == ("ok", set())
assert await observe(short | mid) == ("ok", set())
assert await observe(topics | short) == ("ok", t)
assert await observe(profiles | mid) == ("ok", p)
assert await observe(profiles | topics | short | mid) == ("ok", p | t)
assert await observe(indexed, embedding=emb) == ("ok", set())
assert await observe(profiles | topics | short | indexed, embedding=emb) == ("ok", p | t)
assert await observe({"mid_term": {"enabled": False, "index_enabled": True}}) == ("empty", set())
```

仅比较路由和状态，不能证明配置选中了正确的库。用同一组实例再观察下列结果。

| 选择 | 开馆与关闭之间可以查证什么 |
|---|---|
| 全关、只开图纸、只开话题 | 保持[图纸管理与解析](../../tests/integration/patchouli/test_agent_profiles.py)和[整轮接收](../../tests/integration/patchouli/test_topics.py)原有结果。未开启的两个数据库都不创建 |
| 只开短期、只开中期 | 新目录中只出现选中库的数据库。把另一库路径指向不可打开的位置仍能启动。改坏已选中的路径则启动失败，修正后可以重新打开 |
| 短期与中期同时开 | 不用话题目录。关馆后只启用中期，短期原文件保留。再次启用短期仍能按原位置读到进展 |
| 话题与短期、图纸与中期、四库一起 | 真实请求仍用原路由，接收一轮不产生进展或正式记忆。两座数据库按各自路径打开，关馆后借用的总线与其他处理者仍可用 |
| 中期带索引、撤下索引、再次启用 | 开启时从同一份正式记录盘点。撤下时不连接 Qdrant、不加载嵌入模型，期间写入的记录在下次启用后可被搜到 |

```python
# 在上例四库组合的 start 与 stop 之间，仍从原有入口使用图纸和话题
profile = await bus.request(PatchouliRoutes.GET_AGENT_PROFILE, None)
receipt = await bus.request(
    PatchouliRoutes.TOPIC_RECEIVE,
    identity_scope=authorized_system_scope,
    requested_topic_id=NEW_TOPIC,
    interaction=sealed,
)
```

`PatchouliSystem` 在本次范围内只能证明按配置装配、开闭和已有业务可用。验证记录内容时先退出该实例，再用同一路径通过 `MemoryLibrary` 打开所需的库，避免双开。第 3～6 节的读写属于库的直接使用，不通过门面拿私有 Runtime、Store 或数据库连接。

## 3. 短期库只保存进展

一条 `ProgressEntry` 是按话题编号、写成后不改写的值。SQLite 的 `progress_entries` 以 `(topic_id, entry_number)` 唯一定位，保存归属坐标、正文、写成时间、首末位置、首末交互标识和末轮最后一个事件的原序号。编号与位置分别从 1 起，例如前两条共覆盖 8 轮，下一条的编号是 3，起点是 9。没有进展就没有行。

[旧 TopicProgressEntry](../../src/hivememory/core/models/topic.py) 属于旧话题快照，缺少条目编号与显式起点。本次把进展值放在短期库，沿用[时间线上的一轮](../../src/hivememory/memory_library/topics/models.py)的交互标识与位置。首轮从实际首事件算起，末事件取 `sequence`，不按事件个数推算。短期库不另存交互、标题、话题末轮、折叠或任务游标。

### 3.1 从已经取得的整轮追加

这里和第 4 节单独使用生产书库，演示已获准的库内调用。`config` 只包含与第 2 节相同的存储位置（`MemoryLibraryConfig`）。直接使用书库时由使用者选择要打开的库。运行 `PatchouliSystem` 时统一由 Runtime 选择，不再手工添加一遍。

```python
library = MemoryLibrary(config)
topics = library.add_topics()          # 只读进展或中期记忆时可以省去
short = library.add_short_term()
mid = library.add_mid_term()           # 另一种装配见第 5 节
try:
    await library.open()
    # 直接使用 add_* 返回的库，后续各节在这里展开
finally:
    await library.close()
```

用八轮已封口的 `Interaction` 和两段给定的进展正文，演示同一调用方怎样使用两个互不持有的 Store。

```python
topic_id = topics.create_topic(ws).topic_id
rows = []
for interaction in batch:                       # A 的第 1～8 轮
    row, _ = topics.append_interaction(ws, interaction, topic_id)
    rows.append(row)
first = short.append_entry(ws, topic_id, rows[:4], text=text_1)
second = short.append_entry(ws, topic_id, rows[4:], text=text_2)
assert (second.entry_number, second.first_position, second.last_position) == (2, 5, 8)
```

这里按原文顺序给出八个不同的交互标识。`append_interaction` 返回的布尔值说明这轮原文是否新增。上次只写成原文就停下时，重交仍能用返回的首次记录写进展。过滤掉所有 `added=False` 的轮次反而会漏掉材料。

调用方把取得材料时的 `ws` 和要整理的 `topic_id` 连同整轮值交给短期库。`TopicInteraction` 已给出实际话题和位置，`TopicStore` 已在这次访问中核过 Workspace。即使本轮沿用的是先前登记的归属，也按实际话题取材。短期库检查材料是否属于要整理的那一个话题，不为取得刚确认过的归属再调 `get_topic`。写作期间无须交出连接、事务或写入凭证。

```python
# ShortTermMemoryStore
def append_entry(self, ws, topic_id, rows, *, text):
    if not rows:
        raise ValueError("empty range")
    first, last = rows[0], rows[-1]
    for position, row in enumerate(rows, start=first.position):
        if row.topic_id != topic_id or row.position != position:
            raise ValueError("mixed or discontinuous material")

    with self._transaction():                    # 取得写入权后再看末条
        tail = self._tails(ws, [topic_id]).get(topic_id)
        number, covered = (0, 0) if tail is None else tail
        if first.position != covered + 1:
            raise TopicConflictError(details={"reason": "progress_not_contiguous",
                                              "recorded_until": covered})
        entry = ProgressEntry(
            topic_id=topic_id, entry_number=number + 1,
            text=text, written_at=self._clock(),
            first_position=first.position, last_position=last.position,
            from_interaction_id=first.interaction.interaction_id,
            to_interaction_id=last.interaction.interaction_id,
            to_event_seq=last.interaction.turn_events[-1].sequence,
        )
        self._insert(ws, entry)
    return entry
```

`ProgressEntry` 自己拒绝空白正文。`_insert` 只写这一行。内部 `_tails` 按话题取最大编号对应的行，核对归属后只交付编号和末轮。位置取自[成功追加的顺序](../architecture/decisions/0013-sessions-interactions-and-topics.md)，登记、重交和来源时间都不产生新位置。

这里有两项不同的检查。材料中第 10 轮跳到第 12 轮，只有检查本批才能发现。写作开始时第 2 条覆盖到 8，写完时别人已经写到 10，只有提交时核对当前末条才能发现。此时直接用 `covered` 报告冲突，不读目录，不自动把已经写好的正文截去两轮再提交。普通追加无须先查 `last_positions`、预分配编号或在成功后重新查条目。

**第一次写入的信任边界。** `TopicInteraction` 不带 Workspace，独立运行的短期库无法从它反查话题归属。`ws` 取自本次已核对的资源归属或已接纳任务的归属，不接受外部任填的坐标。首次写入据此落下归属，此后 `_tails` 取末条时一并核对已有归属，所属 Workspace 不符即拒绝，不得把它当空话题。

原型写作者曾在重新取材时顺带读取上一条的末轮，核对交互标识和末事件。若确实需要核对，沿已经取得的末轮比对即可，进展落盘时无须再次读话题。

### 3.2 单条、范围与覆盖位置

```python
# 三种独立的读者需求
entry = short.get_entry(ws, topic_id, 2)
recent = short.list_entries(ws, topic_id, first_entry=-2)   # 从倒数第二条到末条
positions = short.last_positions(ws, [topic_id, other_id])
```

```python
# ShortTermMemoryStore，单条和范围共用同一条有序查询
def get_entry(self, ws, topic_id, entry_number):
    entries = self._entries(ws, topic_id, entry_number, entry_number)
    return entries[0] if entries else None

def list_entries(self, ws, topic_id, *, first_entry=None, last_entry=None):
    return self._entries(ws, topic_id, first_entry, last_entry)

def last_positions(self, ws, topic_ids):
    if not topic_ids:
        return {}
    tails = self._tails(ws, topic_ids)
    return {key: tails[key][1] if key in tails else 0 for key in topic_ids}
```

- 编号正数时直接查指定闭区间，省略的一端不设限。负数从末尾倒数，按同一次读取中的末条编号 `N` 换算为 `N + 1 + n`，再与有效区间取交集。两个负端点共用一次末条定位。0 非法，倒置或无交集为空。单条未命中返回 `None`。读取失败不返回空结果。
- 批量查覆盖只读末条坐标，空输入不访问数据库。没有进展的话题返回 0，不能据此断言话题不存在或没有原文。已经读到完整目录的调用方直接取末条的 `last_position`。
- 原型在写入结果不明时曾按编号读回，冲突分支又加载全部进展来报告位置。本次不为假设的重试增加接口。以事务提交为完成点，失败照实报告。确有已知编号要核对时，可按编号读并比较范围和正文，不能把同编号当作同一次成功。

#### 第四阶段　按话题直接定位末条

[阶段一的 `_tails`](../../src/hivememory/memory_library/short_term/store.py) 用 `GROUP BY` 求最大编号。一次查询仍会经过该话题的全部进展。核对时，单话题从 100 条增至 10,000 条，SQLite 执行步数从约 1,500 增至 15 万。每次追加都要查末条，沿已有主键 `(topic_id, entry_number)` 从尾部取一条即可。

```sql
-- 单个话题。追加、负端点换算、只查一个话题的覆盖位置共用。
SELECT topic_id, owner_user_id, workspace_key, workspace_id, entry_number, last_position
FROM progress_entries WHERE topic_id = ?
ORDER BY entry_number DESC LIMIT 1
```

```sql
-- 多个话题。所求标识去重后绑定，一次查询，每个标识定位一次末端。
WITH wanted(topic_id) AS (VALUES (?), (?))
SELECT p.topic_id, p.owner_user_id, p.workspace_key, p.workspace_id,
       p.entry_number, p.last_position
FROM wanted AS w JOIN progress_entries AS p
  ON p.topic_id = w.topic_id AND p.entry_number = (
      SELECT e.entry_number FROM progress_entries AS e
      WHERE e.topic_id = w.topic_id ORDER BY e.entry_number DESC LIMIT 1
  )
```

```python
def _entries(self, ws, topic_id, first, last):
    if first == 0 or last == 0:
        raise ValueError("entry numbers start at 1")
    if has_negative_end(first, last):
        tail = self._tails(ws, [topic_id]).get(topic_id)
        if tail is None:
            return ()
        first, last = _absolute(first, tail[0]), _absolute(last, tail[0])
    return self._range(ws, topic_id, first, last)      # 有序元组，空区间返回 ()
```

`_tails` 在交付坐标前核对归属。负端点换算与读取正文需要不同的数据，范围查询只取要交付的行。已核过归属的同一话题无需再查一次归属，正数范围直接从命中行核对。`last_positions` 对缺行补 0，空输入不执行 SQL。追加仍在写事务内使用这一次定位，不能拿写作前的覆盖位置代替。

### 3.3 读回依据与接续

```python
# 接手工作，已经要读前两条的正文
directory = short.list_entries(ws, topic_id)
start = directory[-1].last_position + 1 if directory else 1
assert start == 9
# 已取到第 9～13 轮，接续工作时不再查进展覆盖位置
third = short.append_entry(ws, topic_id, rows_9_13, text=text_3)

# 另一位读者只核对这条进展引用的最后一轮
entry = short.get_entry(ws, topic_id, 3)
if entry is not None:
    last = topics.get_interaction(ws, entry.to_interaction_id)
    matches = (last is not None and last.topic_id == entry.topic_id
               and last.position == entry.last_position
               and last.interaction.turn_events[-1].sequence == entry.to_event_seq)
```

查证时缺失或不符就不能声称依据已核实。`get_interaction` 一次给出归属、位置和原文，无须先问 `topic_of`。核对末轮只能证明这一端相符。[现有话题库](../../src/hivememory/memory_library/topics/store.py)还没有按话题位置读整段的 `get_interactions`。这里复用追加时得到的材料，重启后按已知交互标识核对。以后真正按区间取材时应由话题库提供范围读取，短期库不扫描 JSONL、不保存一份交互标识清单。

## 4. 中期库以 SQLite 当前记录为准

**第四阶段恢复记录存储的封装。** 在 `1845fbc9` 中，[Store](../../src/hivememory/memory_library/mid_term/store.py) 为搜索拼 `IN` 条件，为更新取点签名，还得和[索引](../../src/hivememory/memory_library/mid_term/index.py)一起维护哪些字段进入投影。话题库的 SQLite 可以从原文重建，中期的 SQLite 本身就能独立完成正式记忆的读写。原型最值得保留的是这条记录边界。

书库构造 `MidTermMemoryStore(db_path, index=...)`，由它创建具体的 [SQLiteMemoryRecords](../../src/hivememory/memory_library/mid_term/records.py)。记录存储持有连接、事务、行编解码与约束，索引持有集合、投影、签名和编码。两者互不持有，均不向调用方开放。Store 用已提交的结果决定是否同步索引。

**每次更新只涉及一条正式记忆。** 改 `IndexLayer`（标题、摘要、标签、类型、别名）或 `payload.content` 要知道修订基于哪一版，用 `revise`。改读取策略或生命周期状态，用 `MetadataChanges` 声明本次要替换的字段，交给 `update_metadata`。两者都以事务内的当前记录为准，一次至多影响一个索引点。

| 交给 Store 的请求 | 实际复用的记录能力 | Store 还要完成什么 |
|---|---|---|
| `get` | 按标识或正式别名取一行 | 按这次读者决定是否交付 |
| `list_memories`、`count` | 同一组筛选条件，分别取候选行、策略列 | 只对可见项分页或计数 |
| `search` | 与列表共用筛选，限定一组命中标识 | 核对索引有效期，按得分顺序交付当前值 |
| `create` | 插入一条规范化后的初版 | 直接用插入值建点 |
| `revise` | 取当前行，核对版本，按内容差异决定是否替换 | 内容改变才交给索引比对 |
| `update_metadata` | 取当前行，应用 `MetadataChanges`，交还被替换的元数据与当前值 | 有实质变化且装配了索引时，由索引判断是否影响投影 |
| `delete` | 按归属删除，命中才记手动删除 | 成功后按标识删点 |
| `reconcile` | 读取本地绑定，分批遍历全部当前记录 | 与写后同步串行，只在盘点成功后开放搜索 |

若 `mid.get(...) → records.get(...)` 两边都接收读者并返回最终结果，外层就只剩转发。即使内层改名为 `load`，职责也没有变化。这里记录存储只交付本次定位到的数据或已提交的结果。它不接收上层传入的 SQL 片段、`actor` 或“跳过授权”的开关。已有的[数据库基础设施](../../src/hivememory/infrastructure/sqlite_database.py)继续负责通用开库与事务机制。

### 4.1 身份、归属与写入边界

原型 `memory_library/mid_term/sqlite_record_store.py` 把用户、Workspace 和 `memory_id` 合成主键。实测两个 Workspace 写入相同标识后可以分别重开读回。按 [ADR-0005](../architecture/decisions/0005-resource-identity-and-lifecycle.md) 和 [ADR-0006](../architecture/decisions/0006-resource-ownership-and-workspace.md)，正式标识在实例内唯一，别名在所属 Workspace 内唯一。

`memories.memory_id` 直接作主键。`memory_alias` 是 `(owner_user_id, workspace_id, alias)` 上的唯一索引，没有正式别名时写 `NULL`。

一行保存完整的 [MemoryAtom](../../src/hivememory/core/models/memory.py)。归属、正式别名、版本和筛选列由同一原子在同一事务中写出。不接受另一套可独立修改的投影字段。同步修正 `MemoryAtom.id` 的旧说明。`WorkspaceMemoryKey` 仍可携带归属以限定访问，不能让相同标识代表两条记忆。`get_alias()` 生成的展示用名称不占用正式别名。

原型 `upsert` 同时接纳首次写入与整条替换。恢复时分开两个意图。新增只插入，修订只能改动已经存在、归属相符的那一条。这样两个 Workspace 误用了相同标识时，第二次创建失败，修订也不能把记录转走。正式别名保留 `topic:` 前缀限制。占用由事务中的唯一约束一次裁定，冲突映射到 `MemoryAliasConflictError`。即便调用方看不见占用者也不能使用该别名，错误不返回占用者的资料。

原型中的几项方法有明确的替代路径。

| 原型入口 | 本次怎样处理 |
|---|---|
| `get`、`get_by_key`、`get_by_alias` | 已知标识或正式别名用一次精确查询，持有复合键直接取其归属和标识。不给上层附带一个省略可见性判断的读法 |
| `ensure_alias_available`、`list_alias_holders` | 写入时由唯一约束裁定。单独的候选别名生成等到确有使用方时再设计 |
| `archive`、`revive`、`is_archived` | 等生命周期维护重新接入、有了发起休眠的一方再设计，候选做法见[三层架构 Idea](../ideas/memory-three-tier-architecture.md#休眠与复活候选) |
| `patch_payload` | 改为[更新元数据](#44-更新元数据)，不再接收沿模型层次拼出的字符串路径 |
| `commit_merge` | 原型先独立写入再去重的前提尚未确立。[合并两个已存在的身份](../ideas/memory-three-tier-architecture.md#中期记忆合并候选)退回 Idea，单条修订不接收第二个对象 |
| `list_all_for_maintenance`、`prepare_index` | 由库在盘点时分批读取和准备选中的索引，不向普通读者开放跨 Workspace 全量读取 |
| 记录与索引的健康汇总、`MemoryChangePublisher` | 真实错误照常报告。现阶段没有接通健康汇总或缓存失效的消费路径，不引入空发布器。恢复读取缓存前要重新核对所有变更路径 |

### 4.2 读标识、别名、列表与计数

用 [Workspace 授权后得到的身份坐标](../architecture/decisions/0008-resource-access-and-authorization.md)演示。`ws` 是 `WorkspaceIdentity`，`actor` 是 `ActorIdentity`。读者是本次调用的必填参数。下例只推演 Agent 读取，内部事务与索引盘点不冒充 Agent。本次不开放管理入口或传入“跳过授权”的选项。

```python
m = mid.get(ws, memory_id, actor=actor)             # 手中已有 UUID
# 另一个入口只知道正式别名时，直接用下面这一句
# m = mid.get(ws, "eval_cache", actor=actor)
page, next_id = mid.list_memories(ws, filters, actor=actor, after=None, limit=20)
total = mid.count(ws, filters, actor=actor)          # 只有需要总数时才调用
```

```python
# MidTermMemoryStore。候选行只在本次调用内消费，row.atom() 只解码手中的值。
def _visible(row, actor):
    if row is not None and access_policy_permits(row.policy, actor):
        return row.atom()
    return None

def get(self, ws, key, *, actor):
    return _visible(self._records.find(ws, key), actor)

def list_memories(self, ws, filters, *, actor, after, limit):
    require_listing_filters(filters)
    if limit < 1:
        raise ValueError("page size must be positive")
    rows = self._records.matching(ws, filters, after=after)
    visible = (m for row in rows if (m := _visible(row, actor)) is not None)
    found = list(islice(visible, limit + 1))
    page = found[:limit]
    return page, page[-1].id if len(found) > limit else None

def count(self, ws, filters, *, actor):
    require_listing_filters(filters)
    return sum(access_policy_permits(p, actor) for p in self._records.policies(ws, filters))
```

```python
# SQLiteMemoryRecords。以下条件及列选择都在记录存储内，参数用绑定值。
def find(self, ws, key):
    field = "memory_id" if isinstance(key, UUID) else "alias"
    rows = self._rows(ws, [f"{field} = ?"], [str(key)], columns=POLICY_AND_PAYLOAD)
    return next(rows, None)

def matching(self, ws, filters, *, after=None, ids=None):
    clauses, params = _conditions(filters)             # 类型、排除类型、最低置信度
    if after is not None:
        clauses.append("memory_id > ?")
        params.append(str(after))
    if ids is not None:
        clauses.append(f"memory_id IN ({', '.join('?' for _ in ids)})")
        params.extend(str(key) for key in ids)
    return self._rows(ws, clauses, params, columns=POLICY_AND_PAYLOAD)

def policies(self, ws, filters):
    for row in self._rows(ws, *_conditions(filters), columns=POLICY_ONLY):
        yield row.policy

def _current(conn, ws, memory_id):                    # 只在写事务内使用
    row = conn.execute(
        f"SELECT payload_json FROM memories WHERE {_OWNER_WHERE} AND memory_id = ?",
        (*_owner(ws), str(memory_id)),
    ).fetchone()
    if row is None:
        raise ResourceNotFoundError(details={"resource": "memory", "memory_id": str(memory_id)})
    return MemoryAtom.model_validate_json(row[0])
```

- `_rows` 与 `_current` 共用 Workspace 三列条件。`_rows` 按标识排序并逐行交付值。`row.policy` 和 `row.atom()` 代表从这些值中还原策略和原子，不持有游标，也不再查库。`find` 按键取至多一行，读者路径按[统一谓词](../../src/hivememory/core/memory_access.py)判断一次。写事务用已有连接直接取当前原子，无须取读者策略列或先做一次 `get`。别名命中不再按标识查一次。
- 列表和计数只接受类型、排除类型和最低置信度。先跳过不可见行再截页，多看一条可见记录决定下一页，游标取最后交付的标识。计数只读策略列，不取正文、不逐页调用列表。可见记录少时要经过更多候选，两次调用不承诺同一快照。
- 取到正文便可直接给[编译器](../../src/hivememory/engines/memory_compiler/handlers/embedding.py)或同一次调用中的其他使用者。新一次操作重新授权、重新读取。库不在调用之间持有原子。

### 4.3 新增与内容修订

**先确定准备提交的值。** [IndexLayer](../../src/hivememory/core/models/memory.py) 会去掉空标签、去首尾空白、转小写并保序去重。直接修改 `tags` 列表会绕过字段赋值。第四阶段深拷贝保留了原样，从 SQLite 读回并还原模型时却会重新规范化。拿刚交付的值原样修订，版本就可能从 1 变成 2，重开盘点时还可能重新编码。

```python
# 初始标签为空。新增、等价修订、真正的标签变化依次发生在同一条记忆上。
atom.index.tags.extend(["  Eval  ", "eval", " "])
created = await mid.create(ws, atom)
assert created.index.tags == ["eval"]
assert created.meta.version == 1

candidate = created.index.model_copy(deep=True)
candidate.tags.append(" EVAL ")
same = await mid.revise(ws, created, index=candidate, content=created.payload.content)
assert same == created                                # 不写回，不查点

candidate.tags.extend([" Cache ", "cache"])
tagged = await mid.revise(ws, same, index=candidate, content=same.payload.content)
assert tagged.index.tags == ["eval", "cache"]
assert tagged.meta.version == 2

# 新材料只修正同一条结论。沿用已交付的标题、类型、别名与标签。
revised = await mid.revise(ws, tagged, index=tagged.index, content="仅输入版本相同时可以复用")
assert revised.id == created.id
assert revised.meta.version == 3

# 同时改索引内容和正文仍是一次修订。别名被占用时，两处都不写。
renamed = revised.index.model_copy(deep=True)
renamed.alias = occupied_alias
with pytest.raises(MemoryAliasConflictError):
    await mid.revise(ws, revised, index=renamed, content=expanded_text)
renamed.alias = available_alias
expanded = await mid.revise(ws, revised, index=renamed, content=expanded_text)
assert expanded.meta.version == 4
```

```python
# MidTermMemoryStore
async def create(self, ws, atom):
    saved = self._records.insert(ws, atom)
    if self._index is not None:
        await self._sync(self._index.add, saved)
    return saved

async def revise(self, ws, base, *, index, content):
    saved, changed = self._records.replace_content(ws, base, index, content)
    if changed and self._index is not None:
        await self._sync(self._index.update, saved)
    return saved

# SQLiteMemoryRecords。事务提交成功后 Store 才取得结果。
def insert(self, ws, atom):
    saved = MemoryAtom.model_validate(atom.model_dump())
    require_workspace(ws, saved.workspace_identity)
    require_initial_version(saved)
    _require_usable_alias(saved.index.alias)
    with writing(self._connection(), _RESOURCE) as conn:
        _insert(conn, saved)
    return saved

def replace_content(self, ws, base, index, content):
    with writing(self._connection(), _RESOURCE) as conn:
        current = _current(conn, ws, base.id)
        require_version(current, base.meta.version)
        candidate = IndexLayer.model_validate(index.model_dump())
        if (current.index, current.payload.content) == (candidate, content):
            return current, False
        if candidate.alias != current.index.alias:
            _require_usable_alias(candidate.alias)
        current.index = candidate
        current.payload.content = content
        current.meta.version += 1
        now = self._clock()
        current.meta.updated_at = current.meta.lifecycle.decay_anchor_at = now
        _replace(conn, current)
    return current, True
```

- 新增接收整份外部原子，修订只接收外部的 `IndexLayer` 和正文。各自按输入范围从字段值重新构造一次，复用模型的规范化规则，同时隔离可变对象。仅传已有模型实例给 `model_validate` 可能原样返回。比较、落库、索引编译和返回都用同一份规范值，不再另做一次深拷贝或提交后重读。
- `_current` 同时限定归属和标识，未命中按 `ResourceNotFoundError` 停止。`base` 只给出标识与预期版本。先核对版本，过期即报 `MemoryUpdateBaseChangedError`，即使提交的内容恰好等于最新版也一样。同版且等价时返回事务里的当前值，保留期间发生的元数据变化。
- `_insert` 和 `_replace` 从一个原子写出正文与各列，共用唯一冲突映射。只在新增或别名改变时检查保留前缀，不预查占用者。别名冲突整笔回滚，不触碰索引。`_replace` 只更新事务中已定位的行，不再检查存在性。
- 实际修订同时改多个内容字段也只推进一次内容版本，`updated_at` 与 `decay_anchor_at` 取同一时刻。身份、创建时间、来源、读取策略、其他生命周期值以及已有引用和事件沿用当前行。版本快照与来源追加留给写入链路。

### 4.4 更新元数据

已知一条记忆的标识，只想把置信度调到 0.8。调用方不必读出完整状态，也不应把默认的访问次数、生命力或读取策略写回。第五阶段在 `memory_library/mid_term/models.py` 定义正式的 `MetadataChanges` 模型。它只表达一次替换，字段范围由中期库决定。Core 继续持有完整状态与字段取值规则，不依赖中期库。

#### 共享字段约束，分别定义完整状态和变更

将[现有生命周期字段](../../src/hivememory/core/models/memory.py)的数值范围与[时间校验](../../src/hivememory/utils/time.py)提取为 `core/models/memory.py` 内的类型别名。只让共享类型描述单个值是否合法。默认值与必填性由各模型声明。

```python
# core/models/memory.py。省略字段说明，保留原默认值和赋值校验。
from typing import Annotated
from pydantic.functional_validators import AfterValidator

AccessCount = Annotated[int, Field(ge=0)]
EventVitalityBoost = Annotated[float, Field(ge=-100, le=100)]
VitalityScore = Annotated[float, Field(ge=0, le=100)]
ConfidenceScore = Annotated[float, Field(ge=0, le=1)]
LifecycleTime = Annotated[datetime, AfterValidator(require_utc)]

class MemoryLifecycleState(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    access_count: AccessCount = 0
    last_accessed_at: LifecycleTime | None = None
    event_vitality_boost: EventVitalityBoost = 0.0
    vitality_score: VitalityScore = 100.0
    confidence_score: ConfidenceScore = 0.6
    verification_status: VerificationStatus = VerificationStatus.UNVERIFIED
    decay_anchor_at: LifecycleTime
```

`LifecycleTime` 只处理非空时间，拒绝无时区值并将带偏移的时间转成 UTC。它替代 `MemoryLifecycleState` 原来两个字段上的时间校验器，避免一次赋值内部重复规范化。`MetaData` 的创建和修订时间不在本次更新范围内。验证状态与读取策略直接复用已有枚举和模型。

```python
# memory_library/mid_term/models.py。下列字段类型从 core.models.memory 导入。
class MetadataChanges(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    access_policy: MemoryAccessPolicy | None = None
    access_count: AccessCount | None = None
    last_accessed_at: LifecycleTime | None = None
    event_vitality_boost: EventVitalityBoost | None = None
    vitality_score: VitalityScore | None = None
    confidence_score: ConfidenceScore | None = None
    verification_status: VerificationStatus | None = None
    decay_anchor_at: LifecycleTime | None = None

    @model_validator(mode="after")
    def _check_replacements(self) -> Self:
        supplied = self.model_fields_set
        if not supplied:
            raise ValueError("empty metadata update")
        for name in supplied - {"last_accessed_at"}:
            if getattr(self, name) is None:
                raise ValueError(f"{name} cannot be cleared")
        return self

    def apply_to(self, meta: MetaData) -> None:
        for name in self.model_fields_set:
            value = getattr(self, name)
            if name == "access_policy":
                meta.access_policy = deepcopy(value)
            else:
                setattr(meta.lifecycle, name, value)
```

`model_fields_set` 只含调用方明确给出的字段。衰减锚点在完整状态中必填，普通评分可以省略它，显式清空则失败。允许清空的只有 `last_accessed_at`。`apply_to` 直接用模型中的值，不靠真假判断或过滤空值挑字段。新增一个生命周期字段也不会自动开放写入。

#### 构造失败不进入存储

```python
# 各自独立失败，连合法的 access_count 也不会部分写入。
for fields in (
    {}, {"version": 2}, {"meta.lifecycle.access_count": 1},
    {"access_count": 4, "confidence_score": 1.5},
    {"access_policy": None}, {"decay_anchor_at": None},
    {"last_accessed_at": datetime(2026, 12, 1)},
    {"access_policy": {"visibility": "PRIVATE"}},       # 缺少目标 Agent
):
    with pytest.raises(ValidationError):
        MetadataChanges.model_validate(fields)
```

[第四阶段的记录存储](../../src/hivememory/memory_library/mid_term/records.py)会先读出当前行，再在赋值时拒绝越界分数。第五阶段把这类错误提前到构造时。整份生命周期对象、标识、归属、来源、内容版本和内容时间均未声明，按未知字段拒绝。Store 只接收构造好的 `MetadataChanges`，不再接收字典或解析点分路径。

#### 调用方只交付本次要改的字段

```python
# 已知标识和本次引用确定的替换值，无须先取正文。以下两次操作都不改变检索投影。
state = await mid.update_metadata(ws, memory_id, MetadataChanges(
    access_count=3, last_accessed_at=cited_at, decay_anchor_at=cited_at,
))
cleared = await mid.update_metadata(ws, memory_id, MetadataChanges(
    last_accessed_at=None, event_vitality_boost=0, vitality_score=85,
    verification_status=VerificationStatus.VERIFIED,
))
assert cleared.meta.lifecycle.access_count == 3
assert cleared.meta.lifecycle.last_accessed_at is None
assert cleared.meta.lifecycle.event_vitality_boost == 0

# 原记录公开，置信度 0.6。两项投影一起改，至多同步一个点。
changes = MetadataChanges(access_policy=private_policy, confidence_score=0.8)
restricted = await mid.update_metadata(ws, memory_id, changes)
assert restricted.meta.access_policy == private_policy
assert restricted.meta.lifecycle.confidence_score == 0.8
assert restricted.meta.lifecycle.decay_anchor_at == cited_at
assert restricted.meta.version == state.meta.version
assert restricted.meta.updated_at == state.meta.updated_at

# 相同替换值再提交，仍要看当前行。期间没有其他提交时，不写行也不查点。
same = await mid.update_metadata(ws, memory_id, changes)
assert same == restricted

# 请求里出现了置信度，但这次只有生命力变化。写行，不查点。
rescored = await mid.update_metadata(ws, memory_id, MetadataChanges(
    confidence_score=0.8, vitality_score=90,
))
assert rescored.meta.lifecycle.vitality_score == 90

# 值合法仍可能找不到目标。归属不符与记录缺失都在同一次定位停止。
with pytest.raises(ResourceNotFoundError):
    await mid.update_metadata(other_ws, memory_id, changes)
```

#### 从当次变更到正式记录与索引

```python
# MidTermMemoryStore
async def update_metadata(self, ws, memory_id, changes: MetadataChanges):
    before, saved = self._records.replace_metadata_fields(ws, memory_id, changes)
    index = self._index
    if before is None or index is None:
        return saved
    if index.affects_projection(before, saved.meta):
        await self._sync(index.update, saved)
    return saved

# SQLiteMemoryRecords
def replace_metadata_fields(
    self, ws, memory_id, changes: MetadataChanges,
) -> tuple[MetaData | None, MemoryAtom]:
    with writing(self._connection(), _RESOURCE) as conn:
        current = _current(conn, ws, memory_id)
        before = current.meta.model_copy(deep=True)
        changes.apply_to(current.meta)
        if current.meta == before:
            return None, current                       # 没有被替换的元数据
        _replace(conn, current)
    return before, current
```

#### 同一个分数在哪里校验

| 时点 | 检查什么 | 哪些工作可以省掉 |
|---|---|---|
| 构造 `MetadataChanges` | 已提供至少一项，名称与清空语义合法。按 `ConfidenceScore` 校验新分数 0.8 | 不查库。Store 和记录存储沿用同一实例，不再维护白名单或重建请求 |
| `_current` | 在事务中按归属与标识取一次，解码当前记录时校验的是旧分数 0.6 | 不预读，不另查存在性、内容版本或别名 |
| `apply_to` | 写入 `current.meta.lifecycle` 时，`validate_assignment` 会再次用 `ConfidenceScore` 检查新分数 | 保留[状态模型的赋值保护](../../tests/unit/core/models/test_memory.py)，只赋值本次提供的字段。不另跑整份原子校验，不用 `model_copy(update=...)` 绕过赋值 |
| 写回与同步 | 比较元数据决定是否写行。实际写回且装配索引时，再由[索引](#51-提交后同步)比较检索投影 | 未变化直接返回。投影未变不等索引锁。投影改变只交付一次提交值，索引点缺失时可据此补齐，无须重读 SQLite |

**分数范围只定义一次，新分数会校验两次。** 构造校验让非法请求在读库前失败。赋值校验保护所有修改完整状态的路径，包括内容修订直接写入衰减锚点。这里接受少量重复的内存计算。赋值中途失败时丢弃本次解码的原子，`_replace` 尚未执行，不会留下部分更新。

**隔离发生在应用时。** `frozen=True` 限制外层字段重新赋值，嵌套的 `MemoryAccessPolicy` 仍可变。`apply_to` 在提交前复制整份新策略，传入的策略之后变化不会影响已写入的原子、返回值或等待同步的点。比较所需的旧元数据来自同一行，只复制 `meta`，不复制正文与附属资料。见[边界交付](../governance/data-model/mutability.md#2-边界交付)。

**示例核对。** 用第四阶段的表结构、`_current` 和 `_replace` 在内存 SQLite 中运行上面的六次调用，索引写入用替身记录。每次只查询一次，共四次写回。同值替换与跨 Workspace 请求都没有写回，只有同时改变策略与置信度的那次调用触发了索引更新。构造失败的示例没有执行 SQL。第五阶段实施后还要在实际 Store 上复验。

#### 两种更新交错时以哪份数据为准

```python
# 另一条初始公开的记忆。读出底稿后，读取策略先变为仅 reader 可读。
base = mid.get(ws, key, actor=reader)
await mid.update_metadata(ws, base.id, MetadataChanges(access_policy=private_policy))
latest = await mid.revise(ws, base, index=base.index, content=corrected_text)
assert latest.meta.access_policy == private_policy
assert latest.meta.version == base.meta.version + 1

# 反过来，元数据更新落在刚修订的版本上，不覆盖正文和修订时间。
scored = await mid.update_metadata(ws, base.id, MetadataChanges(confidence_score=0.9))
assert scored.payload.content == corrected_text
assert scored.meta.version == latest.meta.version
assert scored.meta.updated_at == latest.meta.updated_at

# 旧底稿即使提交相同结果也已过期。拒绝这一次，不写记录或点。
with pytest.raises(MemoryUpdateBaseChangedError):
    await mid.revise(ws, base, index=latest.index, content=corrected_text)
```

底稿读取与修订之间允许发生其他提交。只核对版本再写回整份底稿会把 PRIVATE 改回 PUBLIC，因此事务内还要取当前行。两种更新共用 `_current` 和 `_replace`，都不再额外查归属、版本或最新结果。一次修订明确写入的衰减锚点随内容时间推进，后续只改分数会保留它。

**替换值的边界。** `access_count=3` 表示写入 3。两个调用方各自从 2 算出 3，不能据此累计为 4。按现有模型只有引用（CITATION）与内容修订推进衰减锚点，普通命中和评分刷新都不带 `decay_anchor_at`。迟到的旧引用若直接写入旧时间仍可能使锚点倒退。等接入生命周期维护时再定事件次序与累加方式，本阶段不抢先实现事件处理。

### 4.5 手动删除

```python
deleted = await mid.delete(ws, unwanted_id)

# MidTermMemoryStore
async def delete(self, ws, memory_id):
    if not self._records.remove_manually(ws, memory_id):
        return False
    if self._index is not None:
        await self._sync(self._index.delete, memory_id)
    return True

# SQLiteMemoryRecords
def remove_manually(self, ws, memory_id):
    with writing(self._connection(), _RESOURCE) as conn:
        fields = conn.execute(
            f"""DELETE FROM memories WHERE {_OWNER_WHERE} AND memory_id = ?
                RETURNING alias, json_extract(payload_json, '$.index.title'),
                          json_extract(payload_json, '$.index.summary'), memory_type""",
            (*_owner(ws), str(memory_id)),
        ).fetchone()
        if fields is None:
            return False
        _record_manual_deletion(conn, ws, memory_id, fields, self._clock())
    return True
```

同一事务内直接用删除返回的四列写 `deleted_memories`，不预读正文，不再选择不同的 `RETURNING` 列。未命中不记账、不删点。删除后再提交旧底稿或元数据都会因找不到原记录而失败，不重建记忆。

## 5. 按需装配中期检索索引

同一座中期库增加一种找候选的方式。书库接受两个现有配置段来选择装配，不能把打开的网络连接或模型交给调用方维护。

```python
library = MemoryLibrary(config)
mid = library.add_mid_term(qdrant=qdrant_config, embedding=embedding_config)
try:
    await library.open()
    results = await mid.search(ws, "缓存的适用条件", filters,
                               actor=actor, mode="hybrid", limit=5)
finally:
    await library.close()
```

独立实例里对应的选择是 `mid_term.enabled` 与 `mid_term.index_enabled` 同时开启，并在构造 `PatchouliSystem` 时传入 `embedding=embedding_config`。`QdrantIndex` 取得并关闭[客户端](../../src/hivememory/infrastructure/qdrant.py)，按需取得[嵌入服务](../../src/hivememory/infrastructure/embedding.py)。`MidTermMemoryStore` 确定何时同步、怎样回取，不接触签名、向量或投影字段。重排、查询规划和多轮阅读不进入库。

**客户端版本检查。** 本地安装的 `qdrant-client 1.19.1` 在构建远程异步客户端时会启动后台线程查询服务版本。离线复核时暂停版本查询，客户端构造仍先返回。开馆期间的盘点需要实际访问集合，构造返回不能证明服务可用。第五阶段只校正说明，保留 SDK 默认行为。

**嵌入服务。** 只有确实要编码时，索引才通过基础设施取得 BGE 模型服务。沿用[进程内同名模型复用](../../src/hivememory/infrastructure/model_service.py)，同一进程中首次取得服务时的配置生效。基础设施记录哪些索引仍在使用该服务。索引闭馆时归还自己取得的使用权，最后一个使用者退出后，服务才调用 `close` 释放[推理线程](../../src/hivememory/infrastructure/inference_worker.py)。关闭一个实例不能取消另一个实例的请求。独立实例与宿主均走这条路径。现有 `close` 会保留已加载的模型。本次不恢复后台空闲检查，`idle_unload` 和 `idle_timeout_seconds` 不会仅靠选择存储层就自动开始计时卸载。

### 5.1 提交后同步

点以正式 `memory_id` 定位。最小投影包含归属、读取策略、类型、置信度和贡献者等筛选字段，点上不保存可供交付的记忆正文。用[现有编译目标](../../src/hivememory/engines/memory_compiler/handlers/embedding.py)分别得到稠密、稀疏输入。两份输入与所用模型确定向量签名，过滤字段确定投影签名。

```python
# MidTermMemoryStore。第 4 节各入口已经选定操作和唯一的目标。
async def _sync(self, write, value):
    try:
        async with self._index_lock:
            if self._ready is None:
                return                                # 前一笔可能刚失败，交给盘点补齐
            await write(value)
    except StorageOfflineError as error:
        self._ready = None
        _report_index_lag(error)
    except BaseException:
        self._ready = None
        raise
```

`write` 是已经绑定到该索引的 `add`、`update` 或 `delete`。传入方法与提交值，取得锁且索引就绪后才发起调用。新增和更新传原子，删除只传标识。同步过程无需接收一组可能同时发生的增删改，也无需识别更新来自哪个入口。

```python
# QdrantIndex。投影构造也从这里取可变的值，Store 不维护第二张字段表。
def _mutable_projection(meta):
    return meta.access_policy, meta.lifecycle.confidence_score

def affects_projection(self, before, after):
    return _mutable_projection(before) != _mutable_projection(after)

async def add(self, atom):
    await self._align(atom, known=None)

async def update(self, atom):
    await self._align(atom, known=await self._signature(atom.id))

async def _align(self, atom, known):
    dense, sparse = _compiled_inputs(atom)
    projection = _projection(atom)                    # 内部复用 _mutable_projection(atom.meta)
    wanted = signatures(self.model_id, BM25_MODEL, dense, sparse, projection)
    if known is None or known.vector != wanted.vector:
        vectors = await self._point_vectors(dense, sparse)
        await self._put(atom.id, vectors, projection, wanted)
    elif known.projection != wanted.projection:
        await self._replace_payload(atom.id, projection, wanted)
```

- 新增已由正式记录的唯一约束裁定，直接写完整点。更新已有记录只取一次点签名。盘点已经取过签名，直接复用 `_align`。三条路径都只编译一次，用同一份文本比较与编码。删点按键直接删除，不先确认存在。
- 访问次数等非投影字段不改变编译输入，也不改变过滤条件，在 Store 就能借助 `affects_projection` 跳过等待和查点。策略或置信度改变且向量仍相符时只写投影。若点缺失，仍用提交值完整补写。只改正文时现有编译输入与投影均未变，核对签名后不写点。改标题或有效标签会改变编译输入，需重新编码。
- 原型在取得索引锁后再读 SQLite 当前行，以防较早发起的同步晚到。这里沿用单事件循环，提交到按序申请索引写入权之间不让出执行、不另起任务。等待者按提交顺序同步，前一笔不能覆盖后一笔。只串行化修改索引的过程，SQLite 事务在等待前已经结束。调用方等本次同步完成或明确失败后才返回，选择索引会增加写入延迟。若改为脱离请求的异步派发，这个复用前提就失效。
- 沿用阶段三的 [StorageOfflineError](../../src/hivememory/core/errors/storage.py)。索引已知故障记告警并停止语义搜索，精确读写照常。取消与程序错误使索引失效后继续传播。三者都不撤回 SQLite 提交。下一次盘点按当前行补齐，不新建补偿队列。

### 5.2 搜索的命中只用来定位

```python
# MidTermMemoryStore
async def search(self, ws, query, filters, *, actor, mode, limit):
    require_search_filters_and_limit(filters, limit)
    index, ready = self._index, self._ready
    if index is None or ready is None:
        raise StorageOfflineError(details={"resource": "mid_term_index", "reason": "not_ready"})
    filters = filters.model_copy(deep=True)           # 召回与回取用同一份条件
    hits = await index.search_keys(ws, query, filters, actor=actor, mode=mode, limit=limit)
    if self._ready is not ready:
        raise StorageOfflineError(details={"resource": "mid_term_index", "reason": "not_ready"})
    if not hits:
        return []
    ids = [key for key, _ in hits]
    rows = self._records.matching(ws, filters, ids=ids)
    found = {}
    for row in rows:
        atom = _visible(row, actor)
        if atom is not None:
            found[atom.id] = atom
    return [(found[key], score) for key, score in hits if key in found]
```

**两次看就绪状态之间发生了一次异步召回。** 核对时，搜索进入编码后，一笔新增同步失败。新搜索被拒绝，在途搜索却仍给出了结果。用 `None` 和一次盘点成功后新建的标记取代阶段三的布尔值。首次检查阻止不可用请求，返回时比较同一标记，连等待期间失效后又恢复的旧结果也不交付。空命中同样先检查。之后的批量读取和交付不再让出执行，无须持锁搜索或再请求索引。

**预过滤与正式交付依据不同。** 稠密、稀疏、混合召回均按 Workspace、读者、类型、排除类型、最低置信度与来源缩小范围。拒绝标签、时间范围与非正上限。一次批量回取沿用列表条件与 `_visible`。来源不随这些写入改变，只在索引过滤。记忆已删、已撤权或置信度已降低时，以当前行裁定。例如索引仍标 PUBLIC，而当前行已经改为 PRIVATE，未获允许的读者得不到正文。回取不会补出未命中的键，也不逐个调用 `get`。

### 5.3 开馆、对账和重建

**先确认集合可以使用。** [现行配置](../../configs/config.yaml)与原型默认指向 `hivememory_main`。原型点标识由复合键派生，新库按正式 `memory_id` 定位。空记录库直接对旧集合求差会把所有旧点当成孤点。即使只打算做第一次同步，也不能根据集合名推定归属。

**先识别正式库。** 阶段二 `fe7c4fae` 与阶段三都使用相同的 `application_id` 和格式版本 1。前者没有 `index_bindings`，无索引时仍能写入，启用索引才报缺表。第四阶段保留阶段三已经写成的库。通用开库仍校验文件头，记录存储在开馆时一次确认版本 1 的绑定表存在，缺表按 `StorageOfflineError(reason="unknown_format")` 拒绝，关掉刚取得的连接。无论索引开关如何都按同一标准识别。检查表结构与按目标读取一条绑定是两件事。不自动补表、删库或迁移，不改变短期库格式。

```python
# MidTermMemoryStore。构造期只有路径和可选索引，不打开文件。
def __init__(self, db_path, *, index=None, clock=utc_now):
    self._records = SQLiteMemoryRecords(db_path, clock=clock)
    self._index = index
    self._index_lock = asyncio.Lock()
    self._ready = None

async def open(self):
    self._records.open()
    if self._index is None:
        return
    self._index.open()
    try:
        await self.reconcile()
    except StorageOfflineError as error:
        if error.details.get("resource") not in {"qdrant", "embedding"}:
            raise
        _report_index_lag(error)

async def close(self):
    self._ready = None
    try:
        if self._index is not None:
            await self._index.close()
    finally:
        self._records.close()
```

只有索引的已知故障在开馆时隔离。正式库读写失败、配置错误、程序错误和取消交给书库与门面收尾。关闭后用原装配重开，重新判断索引是否可用。未装配索引时不查绑定内容，不取得客户端和模型。

```python
# MidTermMemoryStore。显式盘点仍要求没有在途写入。
async def reconcile(self):
    index = self._index
    if index is None:
        raise StorageOfflineError(details={"resource": "mid_term_index", "reason": "not_assembled"})
    async with self._index_lock:
        self._ready = None
        binding = self._records.binding_for(index.target)
        first = binding is None
        if first:
            await index.require_new()                 # 先确认同名集合不存在
            binding = uuid.uuid4().hex
            self._records.save_binding(index.target, binding)
        await index.align_all(binding, self._records.scan(), first=first)
        self._ready = object()                        # 每次成功盘点才产生新的有效期

# SQLiteMemoryRecords。惰性遍历，取完一批就结束该次数据库读取。
def scan(self):
    after = None
    while batch := self._batch(after):
        yield from batch
        after = batch[-1].id

# QdrantIndex。新增集合和已有集合各判断一次存在性。
async def align_all(self, binding, atoms, *, first):
    if first or not await self._exists():
        await self._create_collection()                # 已存在则失败，不接管
        stored = {}
    else:
        stored = await self._verified_signatures(binding)
    self._index_id = binding
    for atom in atoms:
        await self._align(atom, stored.pop(atom.id, None))
    for orphan in stored:
        await self.delete(orphan)
```

- 无绑定时 `require_new` 是唯一一次存在性查询。若已存在，既不认领也不改点。确认不存在后先在 SQLite 记下认领，再直接创建。若期间出现同名集合，本次创建失败即停。若创建失败且集合仍缺失，下次按已有绑定新建。网络不可达不能当作集合不存在。
- 有绑定时只查一次存在性。集合丢失则按同一标识重建。集合存在就分页取点标识和签名，所有页核对完毕后才允许改点。任何点的归属标识缺失或不符都整批停止。旧集合不会因新记录库为空而被清空。关闭索引保留本地绑定。
- `scan` 只交付原子，不把连接、事务或数据库游标交给索引。按标识跨 Workspace 分批取当前行，复用行解码。`_align` 直接用已取的签名，输入未变不推理，模型变化则重新编码。只有完整遍历结束才删除剩余孤点。中断时不恢复就绪，不持久化盘点快照。一次盘点仍需读完正式库，在内存中暂存所有点的签名。

## 6. 各条路径的读取与复用

按第五阶段目标核对以下路径。一次查询可能经过多行，短期末条还要检查实际扫描量。表内索引一栏假定已就绪，未装配或失效时仍以正式记录为准。

| 调用 | 正式库读写 | 派生索引与结果复用 |
|---|---|---|
| 进展追加 | 事务内定位一次末条，插入一行 | 复用已交付的整轮，冲突直接给出覆盖位置 |
| 进展单条、范围、批量覆盖 | 正数直接取行，负端点共用一次末条定位，批量一次按键取末条 | 不重读话题或扫描全部进展，空输入不查 |
| 中期标识、别名 | 按键一次定位，命中再判断可见性 | 无 |
| 列表、计数 | 各一次查询，分别按可见项截页、只取策略计数 | 无，不为一页自动求总数 |
| 新增 | 规范化外部原子，一次插入，由唯一约束裁定 | 不查签名，直接用提交值建点 |
| 内容修订 | 取一次当前行，核对版本，规范化后比较，变化才写回 | 等价或冲突不查点，实际改变取一次签名，按差异处理 |
| 元数据变更构造失败 | 未进入 Store，不开事务 | 无 |
| 元数据更新 | 按归属取一次当前行，应用全部替换。值相同不写，变化只写一次 | 复用被替换的元数据与提交值。投影未变不查点，改变取一次签名 |
| 手动删除 | 一次条件删除，命中才写一条删除记录 | 命中直接删点，不读点 |
| 搜索 | 非空命中一次批量回取，按当前策略交付 | 一次召回，失效或空命中都不回库 |
| 盘点 | 每个目标取一次绑定，首次认领写一次，记录分批遍历 | 一次存在性查询。新集合不扫点，已有集合一次遍历，不逐点重取签名 |

还要直接检验移除依赖以后的结果。以下是同一份配置、同一批数据在不同开馆组合下的使用，前一次已闭馆。

```python
# 只开短期库。话题目录、写作者和中期向量服务均不可用。
library = MemoryLibrary(config)
short = library.add_short_term()
try:
    await library.open()
    entry = short.get_entry(ws, topic_id, 3)
    assert (entry.first_position, entry.last_position) == (9, 13)
finally:
    await library.close()

# 只开中期记录库。按别名读一次，用同一结果修订，再用返回的标识更新分数。
library = MemoryLibrary(config)
mid = library.add_mid_term()
try:
    await library.open()
    old = mid.get(ws, "eval_cache", actor=actor)
    saved = await mid.revise(ws, old, index=old.index, content=corrected_text)
    scored = await mid.update_metadata(ws, saved.id, MetadataChanges(confidence_score=0.8))
    assert scored.id == old.id and scored.meta.version == saved.meta.version
finally:
    await library.close()
```

再装回索引，盘点后搜索应交付当前修订。只改正文且编译输入未变时，已有向量可以继续使用。只开话题库时仍能用 `get_interaction` 读回原文，不需要读进展或正式记忆。三种组合都走书库的生产装配，测试不另造入口。

## 7. 分阶段实施与验收

每阶段按[阶段验收规则](./README.md#分阶段实施与验收)独立验证、自审、提交并等待验收。根据[测试设计规范](../governance/testing/test-design-standards.md)在状态所有者验证行为，组合只补跨库证据。以原型 `tests/unit/memory_library/{short_term,mid_term}/` 的案例为参照，不照搬端口替身、通知测试或失效的装配假设。

### 阶段一　短期进展库

交付短期值、位置配置、具体库与 `short_term.enabled`。在 [PatchouliSystem](../../tests/unit/patchouli/test_system.py) 验证全空、只开短期、图纸与话题组合，确保无路由的短期实例也能正确报告运行状态。用真实话题库追加两批材料，验证单条、正负区间、批量覆盖、末事件序号和重开后接续。核对空话题、跨话题、一批缺轮、旧批晚交、两个 Workspace 隔离。一次冲突不能改变已写成的范围。只装短期库，使用已交付的材料追加并独立读回。中期未装配。

### 阶段二　中期记录库

交付正式记录、筛选与读取、各项写入事务和 `mid_term.enabled`。按第 2 节验证只开中期、短期与中期并存、四库组合。让中期数据库打开失败，验证已取得的话题目录可再次打开，原总线不留下本次路由。先重现原型跨 Workspace 同标识的案例，验证第二次创建失败、原记录未变、不同标识仍可各自同名。用 PUBLIC、PRIVATE、TEAM 核对直读、分页和计数。交错修改策略和正文，核对内容版本与当前策略。验证别名冲突时的回滚与手动删除的记账。完全不配置向量服务也应通过。

### 阶段三　中期派生索引与组合复验

交付 `mid_term.index_enabled`、嵌入配置注入、Qdrant 索引、编译与编码、提交后同步、批量回取和盘点。以[宿主装配](../../tests/unit/system/test_assembler.py)和独立实例核对同一份配置。未选中索引时地址不可达也能启动。选中索引却缺少嵌入配置时在装配期报错。四库全开时让索引离线，验证图纸解析、话题接收与数据库开闭不受影响。直接装配带索引的中期库，待盘点成功后让新增记忆的编码失败。确认可按标识读回刚提交的内容，语义检索明确报告不可用，修复并重新盘点后能搜到它。新空库遇到旧集合不得修改任何点，同库重开可以恢复盘点。两个索引共享模型时关闭一个，另一个仍可编码。

验证只有投影改变、输入变化、连续两次修订、撤权后命中旧点、离线提交、重新装配补齐、孤点清除及模型变化。搜索不可用与查无结果分开验证。用独立的临时集合检验真实点读写与重建，不动日常实例。外部服务与模型的检查按环境和授权单列，离线结果不替代真实联调。

### 阶段四 中期库内部重构与核对问题修复

已实现，记录见第 8 节。以 `1845fbc9` 为核对基线，保持配置、书库装配、Store 的调用方式和正式记忆的语义。先恢复记录事务与查询的封装，再把点同步与盘点的细节收回索引，最后用并发交错、实际查询和独立装配复核组合。不接入使魔、路由、休眠或数据迁移。阶段二、四已经交付的合并行为留在第 8 节作历史记录，第五阶段起不再要求保留。

| 复验场景 | 应观察到的结果 |
|---|---|
| [记录读写](../../tests/unit/memory_library/mid_term/test_store.py) | 撤下索引完成非搜索读写。改策略后用旧底稿修订保留新策略。修订冲突不改当前行和删除历史 |
| 更新等待同步 | 让前一笔编码暂停，提交仅 `reader` 可读的策略，确认已能直读后修改外部策略对象，再放行。返回值、直读与搜索均仍允许 `reader`，拒绝 `outsider`，无需盘点 |
| 搜索跨过失效 | 暂停召回，让另一笔同步失败，再恢复召回。有命中、无命中以及期间重新盘点成功三种情况，旧请求都报告不可用。新搜索只在成功盘点后恢复 |
| [集合认领与盘点](../../tests/unit/memory_library/mid_term/test_index.py) | 分别验证首次、新库遇同名集合、原库重开、集合丢失及后续页有异主点。核对全部页之前无点变更。关闭再装回索引能补齐期间增删改 |
| 版本 1 的两种文件 | 用阶段二缺绑定表的结构复现。索引开关两种情况都在打开时报告格式不识别，文件不变。阶段三的库可带数据重开、撤下和重装索引 |
| [短期末条](../../tests/unit/memory_library/short_term/test_store.py) | 复验连续追加、正负区间、缺行与跨 Workspace 拒绝。单个长话题与多话题混合时，用查询计划或 SQLite 执行步数确认定位末端的工作量不再随已有条目数线性增长 |

沿第 6 节复查实际复用。Store 内没有 SQL、点签名或投影字段清单，记录存储不认识检索服务。把列表改成按命中标识批取时只需换查询条件。修改原有索引测试中直接安排取签名、传签名的用法，通过点的变化和编码结果验证。不为测试保留旧接口。

第四阶段沿用阶段三的正式文件布局与绑定，回退实现时保留原文件。若暴露新的索引故障，可单独撤下索引后继续读写。阶段二缺表文件留在原处，不能当作可重建的派生索引处理。

### 阶段五 中期记忆的单条更新

**已实现，记录见第 8 节。** 基线 `96bbceb8`。原型的去重流程需要同时处理两条已经入库的记忆，重建分支上只有测试调用 `commit_merge`。尚未入库的材料可以直接用于修订原记忆，无需先创造第二个身份。将[合并](../ideas/memory-three-tier-architecture.md#中期记忆合并候选)和休眠、复活一样留在 Idea。

1. 按[第 4.3 节](#43-新增与内容修订)保留 `revise(ws, base, *, index, content)`，让新增和修订在进入存储时得到规范值。去掉 `commit_merge`、记录事务的 `absorb` 参数和 `_absorb`。不向修订补参数，不用先删再改代替合并。
2. 按[第 4.4 节](#44-更新元数据)在 Core 复用生命周期字段约束，在中期库定义 `MetadataChanges` 和 `apply_to`。`update_metadata` 只接受该模型。移除 `patch_payload`、记录存储的 `patch`、点分路径白名单与模型中的旧说明，不保留兼容转发。
3. [手动删除](#45-手动删除)只取记账所需的列，取消可选返回列。[索引同步](#51-提交后同步)只接收本次的一项写入。删除合并专用测试，组合用例保留手动删除及实际删点验证。移除中期库对 `MemoryMergeAbortedError` 的依赖，核对共享错误导出与[错误契约](../contracts/error-model.md)，不借此改动其他子系统的公开承诺。
4. 按[第 5 节](#5-按需装配中期检索索引)更正 [Qdrant 客户端](../../src/hivememory/infrastructure/qdrant.py)关于同步等待版本检查的说明，核对 `QdrantIndex.open` 的表述。无需关闭检查、调整超时或增加启动流程。

| 复验场景 | 应观察到的结果 |
|---|---|
| 可变标签 | 新增前、修订前分别原地追加大小写、空白与重复标签。返回值、按键读回及重开后的值一致，等价修订不升版、不改时间、不触碰索引。真实标签变化只升一版，重开盘点不重复编码 |
| 内容修订 | 分别只改正文、只改标题、同时改多项。核对版本、内容时间、衰减锚点和第 5.1 节的编码差异。过期底稿即使内容相同也拒绝，保留前缀或别名占用不改变原记录 |
| [字段约束复用](../../tests/unit/core/models/test_memory.py) | 核对完整状态的默认值、必填锚点和赋值保护。用同一组数值边界、越界值、无时区与带偏移时间对照两种模型。非空时间统一转为 UTC，原有持久化字段与格式不变 |
| 变更构造 | 空请求、未知字段、非法清空、无效策略、合法值和越界值混合均在进入 Store 前失败。逐项覆盖七个动态字段与整份策略，区分省略、清空和零值 |
| 元数据写回 | 同值替换不写行。提交的投影字段未变而其他字段变化时只写行。交错执行两类更新，核对当前策略、正文、版本及时间。等待同步时修改外部策略不改变已提交结果 |
| 投影与删除 | 单改非投影字段不等索引。单改策略、置信度或一并提交都至多对齐一个点，索引点缺失时补齐。删除命中才记账和删点，缺失或跨 Workspace 更新不能改动任何记录或点 |
| 组合与回退 | 撤下索引重复两种更新，重新装配按当前行补齐。复验索引离线、恢复与提交顺序。沿用第四阶段的库格式、绑定和配置，回退无需改写文件，不追溯既往合并 |
| 客户端说明 | 在本地暂停版本查询，分别观察查询线程与构造返回时机。只核对本次安装版本的行为，不把 SDK 线程安排固化为项目测试 |

沿第 6 节用一次性跟踪复核构造失败、目标缺失、同值替换、仅写行、写行并同步的实际读写。检查共享约束只定义一处，不把校验器调用次数写成测试契约。以[中期库测试](../../tests/unit/memory_library/mid_term/test_store.py)覆盖调用结果，移除合并后再检查生产调用方、测试与模型说明。短期库、装配开关、生成与生命周期维护均不扩展。

### 各阶段共同检查

**共同复核。** 每阶段在临时数据目录检查空书库、单库、组合、关闭重开与未选中库不访问。回归 [书库](../../tests/unit/memory_library/test_library.py)、[话题库](../../tests/unit/memory_library/topics/test_store.py)和[已有接收路径](../../tests/integration/patchouli/test_topics.py)。用一次性 SQL 跟踪和索引访问记录核对第 6 节的重复工作，不把私有方法调用次数写成测试契约。收尾时运行包分层与文档检查，按最终实现更新 `updates` 所列文档。

**回退边界。** 索引可单独撤下，记录保留。关闭任一层后按新配置重启，保留数据库及其必要伴随文件。话题文件没有格式变化。使用独立的新库位置，遇到不认识的正式库格式停止打开并说明原因，不对旧数据自动转换或覆盖。

## 8. 实施与收尾记录

从 `84818921` 开始，在 `feat/short-and-mid-term-memory-storage` 分支上实施。

### 阶段一（已验收）

交付 `ProgressEntry` 与具体的 `ShortTermMemoryStore`，提供 `append_entry`、`get_entry`、`list_entries` 与 `last_positions`。进展保存在一个 SQLite 文件里，以 `(topic_id, entry_number)` 定位，同一行记下所属 Workspace。新增 `patchouli.short_term.enabled`（默认关闭）与 `patchouli.memory_library.short_term.db_path`，随附配置同步，`MemoryLibraryConfig` 按路径拒绝把进展库放进话题目录。书库新增 `add_short_term` 与 `empty`，开馆时在话题之后打开进展库，闭馆逆序关闭，一个库关闭出错仍关闭其余的。Runtime 按开关添加进展库，不挂载路由。`PatchouliSystem.health` 改按书库是否为空判断。`TopicConflictError` 的说明补上 `progress_not_contiguous`。

实施时确定的细节：

- 进展库与话题库一样同步读写，每个操作在一次调用内完成。连接 `timeout=0`，数据库被占用时立即报告。没有设置 WAL 与 `synchronous`，沿用 SQLite 默认的回滚日志与完整同步。
- 格式版本记在 `user_version`（1）。新文件建表，表不是它建的或版本不同都拒绝打开（`StorageOfflineError`，`reason=unknown_format`），不改写原文件。打开失败报告为 `StorageOfflineError`，读取失败为 `StorageReadError`，写入失败为 `StorageWriteError`，没有打开时为 `StorageOfflineError`（`reason=not_open`）。
- 归属以 `owner_user_id`、`workspace_key` 与 `workspace_id` 三列保存。另一个 Workspace 读写同一话题的进展以 `WorkspaceMismatchError`（`resource=progress`）拒绝。
- 路径冲突只比较按工作目录解析出的绝对路径，不访问文件系统。

验证：

- 离线快速集 `pytest tests/unit tests/integration -m "not live_llm and not e2e and not slow and not real_infra" -n auto --cov=hivememory` 通过 2577 项，跳过 1 项，覆盖率 95%。ruff、black 与 mypy（`src` 与 `scripts/typecheck_bus_routes.py`）通过。
- 在源码副本中逐个植入 10 处缺陷，均被测试发现：去掉末端衔接检查、去掉归属核对、负端点换算错位、不检查材料连续性、接受任意格式版本、空输入仍访问数据库、末事件取错、闭馆遇错即停、健康状态仍按路由判断、路径冲突按字符串前缀比较。
- 用一次性 SQL 跟踪核对第 6 节：追加在事务内查一次末条、插入一行；单条与正数区间各一次查询；两个负端点共用一次末条查询；批量覆盖一次查询；空输入不访问数据库。跟踪脚本未提交。
- 未运行 `real_infra`、`live_llm` 与 `e2e`。

### 阶段二（已验收）

交付具体的 `MidTermMemoryStore`：按标识或正式别名读取、`list_memories` 与 `count`，`create`、`revise`、`patch_payload`、`delete` 与 `commit_merge`。记录保存在一个 SQLite 文件里，每行是完整的 `MemoryAtom` 与由它写出的筛选列，手动删除另记在 `deleted_memories`。新增 `patchouli.mid_term.enabled`（默认关闭）与 `patchouli.memory_library.mid_term.db_path`，随附配置同步，位置配置按路径拒绝把记录库放进话题目录或与进展库共用一个文件。书库新增 `add_mid_term`，开馆时最后打开记录库，闭馆逆序关闭，`empty` 计入记录库。Runtime 按开关添加记录库，不挂载路由。`MemoryAtom.id` 的说明改为在整个实例内唯一。没有索引，也没有提交后同步的调用。

实施时确定的细节与偏差：

- 验收时 owner 决定休眠与复活先不恢复，等生命周期维护重新接入时再考虑。记录库不保存活跃或休眠状态与归档时间，不提供 `archive` 与 `revive`，正式别名在所属 Workspace 内唯一，读取、修订、合并与删除都不再区分状态。第 4 节相应删去这部分，候选做法并回[三层架构 Idea](../ideas/memory-three-tier-architecture.md#休眠与复活候选)。以后恢复休眠要给记录库加状态列，按格式版本处理已有的记录库。
- 进展库与记录库共用 `infrastructure/sqlite_database.py` 中的打开、格式检查与读写事务，进展库的这部分代码移到这里，行为不变。格式检查、事务与错误转换的测试随之迁入 `tests/unit/infrastructure/test_sqlite_database.py`；记录库保留一条打开进展库文件被拒绝的测试，守护两个库的标记不同。
- 两个库的格式版本都是 1，只看 `user_version` 时记录库会把进展库的文件当作自己的，到读写时才报错。为此每个库在文件头记下自己的 `application_id`，打开时与 `user_version` 一起核对。阶段一建出的进展库文件因此不再被接受，这样的文件只在测试中出现过。
- 标识的唯一约束直接用 `memory_id` 作主键，与第 4.1 节的唯一索引等价。正式别名的唯一索引按计划建在 `(owner_user_id, workspace_id, alias)` 上。
- 读取是同步方法；`open` 与各项写入按计划的签名写成 `async`，阶段三在其中接上同步，调用方不变。`close` 与其他库一样是同步的。
- `_current` 与 `_revise` 只返回原子。第 4.3 节示例中的状态与是否改动只供阶段三的同步判断，现在没有使用方。
- 合并删除被吸收的一条，再在同一事务里比较删掉那行的内容版本：不存在报告 `MemoryMergeAbortedError`（`memory_missing`），版本不同报告 `version_changed`，抛出时删除随事务回滚。`_delete` 因此不带期望版本参数。保留的一条按修订的条件核对，不存在是 `ResourceNotFoundError`，版本不同是 `MemoryUpdateBaseChangedError`，第三条占用目标别名是 `MemoryAliasConflictError`，两条都不变。
- 创建时原子不属于给出的 Workspace 报告 `WorkspaceMismatchError`（`resource=memory`），内容版本不是 1 或标识已被使用报告 `ValueError`。修订与局部更新定位不到这一条时报告 `ResourceNotFoundError`（`resource=memory`）。别名冲突的 `details` 只有本次的别名与原因，不带占用者。
- 书库闭馆用 `ExitStack` 按开馆顺序登记、逆序关闭，一个库出错时其余照常关闭。

验证：

- 离线快速集 `pytest tests/unit tests/integration -m "not live_llm and not e2e and not slow and not real_infra" -n auto --cov=hivememory` 通过 2630 项，跳过 1 项，覆盖率 95%；记录库 99%（未覆盖的是其他完整性错误的原样抛出），书库与共用的 SQLite 模块 100%。ruff、black 与 mypy（`src` 与 `scripts/typecheck_bus_routes.py`）通过。
- 在源码中逐个植入 23 处缺陷，均被测试发现：别名在各 Workspace 之间也唯一、游标包含上一页末条、先截页再判断可读、修订不核对版本、用旧底稿整条写回、同内容仍推进版本、修订不推进衰减基准、手动删除不留记录、合并不核对被吸收项的版本、定位与删除不限 Workspace、创建不核对 Workspace、读取与计数不按策略、排除类型失效、接受保留前缀、局部更新后筛选列过期、格式检查不看 `application_id`、闭馆漏掉记录库、开馆不打开记录库、Runtime 不添加记录库、两个库共用文件、记录库放进话题目录。共用的 SQLite 模块另植入 7 处，只用它自己的测试也都能发现：格式检查不看 `application_id` 或版本、沿用已有别人的表、失败时提交而不回滚、读写与位置不可用时不转换为存储错误。
- 用一次性 SQL 跟踪核对第 6 节：标识、别名、列表与计数各一次查询；新增一次插入；修订与局部更新在事务内取一行、写回一行，同内容的修订不写；手动删除是一次条件删除加一条删除记录，未命中只有条件删除；合并是条件删除、取一次保留项与一次写回，同一事务。跟踪脚本未提交。
- 未运行 `real_infra`、`live_llm` 与 `e2e`。

### 阶段三（已实现并验证，等待 owner 验收）

交付中期检索索引：`patchouli.mid_term.index_enabled`（默认关闭，随附配置同步）；`PatchouliSystem` 与 `PatchouliRuntime` 接受可选的 `embedding`，宿主从 `shared.embedding.default` 补上；`MemoryLibrary.add_mid_term(qdrant=..., embedding=...)` 只给一项时报装配错误，只在选中时导入索引实现。`QdrantIndex` 在 `memory_library/mid_term/index.py`，负责点的投影与签名、对齐、删除、召回与集合的认领核对。`MidTermMemoryStore` 在每次写入提交之后同步受影响的点，提供 `search` 与 `reconcile`，开馆时盘点一次。Qdrant 客户端的构建与故障归类在 `infrastructure/qdrant.py`，BGE-M3 稠密编码在 `infrastructure/embedding.py`，模型服务新增 `acquire` 与 `release`。

实施时确定的细节与偏差：

- 按阶段二的验收意见，通用的技术部分放在基础设施层：Qdrant 客户端与调用边界的故障归类、BGE-M3 服务。嵌入服务只编码稠密向量；原型中把稀疏原文原样传回的分支删去，索引直接把 BM25 文档交给 Qdrant。客户端连接独立服务时把 `Document(model="qdrant/bm25")` 原样发给服务端计算（Qdrant 1.15.3 起）。
- 索引的已知故障不另设错误类：Qdrant 的连接、传输与响应失败，以及模型加载与编码失败，都报告为 `StorageOfflineError`，`details.resource` 分别为 `qdrant`、`embedding`；搜索在未装配或未盘点时为 `mid_term_index`。记录库只在索引操作外围捕获它，SQLite 的失败是读写错误，照常传播。
- 认领时先确认集合不存在，再记下认领，然后由核对步骤新建集合。建集合失败时下次按同一认领新建，不会留下认领不了的集合；新建与集合丢失后重建走同一条路径。认领记在记录库的 `index_bindings` 表中，格式版本仍为 1（记录库尚未发布过）。
- 同步遇到中断或意外失败时同样标记索引未就绪再传出原因，计划示例只写了取消；理由相同，点的状态不明，等盘点补齐。
- 搜索拒绝标签与时间范围条件，页大小须为正。回取时按记录核对类型、排除类型与置信度，再按本次读者判断；来源不随修订与局部更新改变，不再核对。混合召回的稠密与稀疏预取各取 `limit` 条，按 RRF 融合；原型的分数阈值没有调用方，没有恢复。
- 新增时同步库自己的一份深拷贝。向量签名包含稠密模型标识、BM25 模型名与两份编译文本，投影签名覆盖投影本身。
- 书库闭馆改用 `AsyncExitStack`，记录库的 `close` 随索引改为异步。
- 离线测试用 Qdrant 客户端的内存模式代替独立服务，用确定性编码代替 BGE-M3 与 BM25。内存模式要在本地下载 BM25 模型，所以索引把 BM25 文档的构造放在模块函数 `_sparse` 中，测试替换它与 `BGEM3EmbeddingService.encode`；其余的签名、投影、认领、过滤与融合都是真实代码。

验证：

- 离线快速集 `pytest tests/unit tests/integration -m "not live_llm and not e2e and not slow and not real_infra" -n auto --cov=hivememory` 通过 2671 项，跳过 1 项，覆盖率 95%；`memory_library/mid_term/index.py` 98%，`store.py` 99%。未覆盖的是真实模型的加载与编码、真实客户端的构建、BM25 文档的构造与两处使用顺序守卫。ruff、black 与 mypy（`src` 与 `scripts/typecheck_bus_routes.py`）通过。
- 在源码中逐个植入 28 处缺陷，27 处被测试发现，剩下一处是等价变体：预过滤只去掉 `workspace_id` 条件时，`workspace_key` 与它相同，仍然按 Workspace 隔离；三个归属条件都去掉时被发现。其余包括：总是重新编码、不改投影、签名不含模型、接受别的库的点、接管未认领的集合、预过滤不按策略或排除类型、混合召回只用稠密预取、模型故障外泄、搜索不复核读者或记录条件、同步不看就绪、同步失败或中断后仍就绪、盘点不删孤点或全部重写、局部更新与修订不同步、删除与合并留下点、不保存认领、开馆不盘点、开馆时索引故障外泄、一个使用者归还就关闭模型服务、接受不完整的索引配置、Runtime 不装配索引、宿主不传嵌入配置。
- 用一次性跟踪核对第 6 节：新增一次插入、一次写点；修订改标题时取一次签名并重新编码写点，只改正文时只取签名；改策略取签名后只改投影；只改访问次数不访问索引；搜索一次召回、一次批量回取；删除一次删点；合并删点并取一次保留项的签名；新集合不扫描；无变化重开只扫描一次签名，不写不编码。跟踪脚本未提交。
- 新增 `tests/integration/memory_library/mid_term/test_index.py`（`real_infra`）：在临时集合上验证服务端 BM25 召回、集合删除后按记录重建；真实 BGE-M3 编码另需 `HIVEMEMORY_TEST_MODEL_CACHE`。开发实例的 Qdrant（6343）与日常实例（6333）都没有运行，未执行。未运行 `live_llm` 与 `e2e`。

### 阶段四（已验收）

从 `c38b38a3`（计划补充第四阶段）开始实施，核对基线是 `1845fbc9`。配置、书库装配、Store 的调用方式与正式记忆的语义不变。

- 中期记录存储新增 `memory_library/mid_term/records.py` 中的 `SQLiteMemoryRecords`，由 `MidTermMemoryStore` 在构造时创建，不交给书库或调用方。它持有连接、事务、全部 SQL、行编解码、唯一冲突映射、局部更新的路径白名单、删除记录与本地认领，按归属交付 `MemoryRow`（读取策略与原子都从这一行的值还原），不接收读者，也不认识检索索引。
- `MidTermMemoryStore` 只保留按读者交付、写后同步、搜索与盘点，文件里没有 SQL、点签名或投影字段清单。就绪状态由布尔值改为 `None` 或每次盘点成功新建的标记；搜索在召回前后比较同一个标记，召回期间失效过的结果不交付，空命中同样先比较。
- `QdrantIndex` 收回签名与投影：对外是 `add`、`update`、`delete`、`align_all`、`require_new`、`affects_projection` 与 `search_keys`，取签名、核对签名与对齐都是私有的。局部更新以修改前后的元数据问 `affects_projection`，只改不进投影的字段时不等索引锁、不访问服务。盘点交给 `align_all`，记录由 `scan` 分批交付原子。
- 修复两处等待同步时的问题：局部更新把调用方的读取策略对象直接写进记录，等待索引锁期间改动那个对象会让返回值与索引偏离已提交的记录，现在赋值前深拷贝；新增与修订原来已经隔离，这次补上了测试。
- 同一格式版本早先建出、没有 `index_bindings` 的记录库在打开时按 `StorageOfflineError`（`unknown_format`）拒绝，与是否装配索引无关，关掉刚取得的连接，不补表、不改文件。
- 正式别名的保留前缀只在设置别名时（新增、修订与合并）检查，局部更新不再重验。手动删除用 `DELETE … RETURNING` 直接取别名、标题、摘要与类型；合并删除被吸收项时只取回版本。
- 短期库的末条按主键 `(topic_id, entry_number)` 从尾部定位：单个话题一条 `ORDER BY entry_number DESC LIMIT 1`，多个话题去重后用一个 CTE 每个话题定位一次。负端点读空话题直接返回空，已经在末条处核对过归属的范围读取不再逐行核对。
- 当时把客户端构造时的版本查询记为同步等待，并据此改写了客户端说明。后续核对本地 `qdrant-client 1.19.1` 的线程和返回顺序，确认这一判断有误。见[客户端版本检查](#5-按需装配中期检索索引)，更正源码说明列入第五阶段。

验证：

- 离线快速集 `pytest tests/unit tests/integration -m "not live_llm and not e2e and not slow and not real_infra" -n auto --cov=hivememory` 通过 2687 项，跳过 1 项，覆盖率 95%；`records.py` 98%、`store.py` 99%、`index.py` 98%、短期 `store.py` 100%。ruff、black 与 mypy（`src` 与 `scripts/typecheck_bus_routes.py`）通过。
- 索引测试改为通过点的变化与编码次数验证，不再安排或传递签名。新增：等待同步期间改动策略、原子与索引对象；召回期间另一笔同步失败（有命中、无命中、期间又盘点成功）；缺认领表的版本 1 文件（带与不带索引）；只改访问次数时索引不可达也不停用搜索；修订不能取保留前缀的别名；合并失败时删除历史不变；撤下索引期间的增删改在盘点时对齐，并让盘点跨过多批记录；后续页有别的库的点时整批不改；首次认领、新库遇同名集合、原库重开与集合丢失。
- 在源码中逐个植入 34 处缺陷，32 处被测试发现。余下两处：回取时不按命中标识限定，最终仍只交付命中的键，只是多读了行，由下面的跟踪确认回取是一次按标识的批量读取；开馆时把记录库自身的离线错误也当作索引故障吞掉，记录库打开之后盘点里只会出现索引的离线错误与 SQLite 的读写错误，这个分支实际走不到。
- 短期末条的执行步数：一个话题有 100 条与 10,000 条进展时，原来的 `GROUP BY` 分别是 1,535 与 150,035 步；单话题定位都是 20 步，两个话题的 CTE 都是 77 步，查询计划为 `SEARCH progress_entries USING PRIMARY KEY (topic_id=?)`。
- 用一次性跟踪核对第 6 节：空库开馆只查一次集合是否存在再新建；新增一次插入、一次写点；修订改标题取一次签名并重新编码，只改正文只取签名；改策略取签名后只改投影；只改访问次数不访问索引；搜索一次召回、一次批量回取；手动删除一次条件删除加一条删除记录、删一个点；合并删除时只取回版本，取一次保留项，删被吸收点并取一次保留项的签名；无变化重开只查一次存在性并扫描一次签名，不写不编码。跟踪与计步脚本未提交。
- `real_infra` 用例未执行：开发实例（6343）与日常实例（6333）的 Qdrant 都没有运行。未运行 `live_llm` 与 `e2e`。

### 阶段五（已实现并验证，等待 owner 验收）

从 `257c12cb`（计划补充第五阶段）开始实施，核对基线是 `96bbceb8`。配置项、库格式与认领方式不变，没有迁移。

- 中期更新收敛为两种，每次只涉及一条记忆：`revise` 改索引内容与正文，`update_metadata(ws, memory_id, changes)` 改读取策略与生命周期状态。移除 `commit_merge`、记录存储的 `absorb` 与 `_absorb`，以及 `patch_payload`、记录存储的 `patch` 与点分路径白名单，不保留转发。
- 新增与修订在进入存储时按字段值重新构造一次（新增整份原子，修订只是 `IndexLayer`），沿用模型的规范化，也与调用方的对象分开。直接改动标签列表绕过的去空白、转小写与去重因此在入库前生效，等价修订不再推进版本，重开盘点也不再重新编码。修订只在别名改变时检查保留前缀。
- Core 的 `core/models/memory.py` 新增 `AccessCount`、`EventVitalityBoost`、`VitalityScore`、`ConfidenceScore` 与 `LifecycleTime` 五个字段类型，`MemoryLifecycleState` 改用它们，原来两个时间字段上的校验器由 `LifecycleTime` 取代；默认值、字段说明、赋值校验与持久化格式不变。生命周期状态与 `MetaData` 的说明去掉了旧的 patch 表述。
- `memory_library/mid_term/models.py` 新增 `MetadataChanges`：冻结、拒绝未知字段，只替换调用方给出的字段，至少给出一项，只有 `last_accessed_at` 可以清空；`apply_to` 只赋值给出的字段，读取策略先深拷贝。记录存储的 `replace_metadata_fields` 在替换之后与原值相同时不写库，被替换前的元数据交还为 `None`；Store 只在有实质变化且投影改变时同步一个点。
- 索引同步改为 `_sync(write, value)`，每次只做 `add`、`update` 或 `delete` 中的一项。手动删除直接用固定的 `RETURNING` 列写删除记录。中期库不再依赖 `MemoryMergeAbortedError`；它仍在 `core.errors` 中导出，错误契约里属于生成侧合并路径的说明没有改动。
- 更正 `infrastructure/qdrant.py` 与 `QdrantIndex.open` 的说明：本地安装的 qdrant-client 1.19.1 在后台线程查询服务版本，构造先返回。在本地暂停版本查询后，构造在约 0.7 秒内返回，此时查询线程仍在等待。SDK 默认行为不变，没有写成项目测试。

验证：

- 离线快速集 `pytest tests/unit tests/integration -m "not live_llm and not e2e and not slow and not real_infra" -n auto --cov=hivememory` 通过 2712 项，跳过 1 项，覆盖率 95%；`mid_term/models.py` 100%，`records.py` 98%，`store.py` 99%，`core/models/memory.py` 99%。ruff、black 与 mypy（`src` 与 `scripts/typecheck_bus_routes.py`）通过。
- 测试：删除合并专用用例；新增 `tests/unit/memory_library/mid_term/test_models.py`（构造失败、逐项不可清空、两种模型共用的数值边界与时间规则、只替换给出的字段、策略隔离）；Core 补上两个生命周期时间在构造与赋值时的时区规则。Store 测试覆盖可变标签的规范化与重开不重新编码、修订只改正文/只改标题/多项同改的版本与编码差异、别名不可用时整笔不写、同值替换不写库（看文件头修改计数）、只改非投影字段时不等索引锁也不访问索引、投影改变时补齐缺失的点、两类更新交错、等待同步时改动外部策略、撤下索引期间的元数据更新在盘点时对齐、删除未命中不动点。
- 在源码中逐个植入 17 处缺陷，全部被测试发现：新增或修订不规范化、修订不查保留前缀、同值仍写库、投影未变仍同步或投影改变不同步、新增/修订/删除不同步、可以清空任意字段、允许空请求或未知字段、应用时共用请求里的策略、应用全部字段、生命周期时间不查时区、置信度范围放宽、访问次数可为负。第一轮未知字段一项未被发现：测试只给了未知字段，被空请求的拒绝掩盖，改为与合法字段一起提交后发现。
- 用一次性跟踪核对第 6 节：构造失败不执行 SQL；跨 Workspace 一次查询后停止；只写行时一次查询、一次写回、不访问索引；同值替换与等价修订都只有一次查询；策略与置信度一起改时一次查询、一次写回，再取一次签名、改一次投影。跟踪脚本未提交。
- `real_infra` 用例未执行：开发实例（6343）与日常实例（6333）的 Qdrant 都没有运行。未运行 `live_llm` 与 `e2e`。

**验收前复核。** 位置配置拒绝两库占用同一个 SQLite 主文件或伴随文件。更正了随附配置里的中期能力说明。Qdrant 建集合成功、点写入返回 `COMPLETED` 才确认完成，未完成的回执与无效 JSON 响应沿用已有的索引故障处理。编码接线错误原样传出。没有增加回读、重试或补偿。

`4d677279` 的离线单元与集成测试 2728 项通过，Windows 跳过 1 项，覆盖率 95.46%。用内存 Qdrant 和模拟回执核对仅获接收确认的删除，盘点前停止交付搜索，盘点后与正式记录一致。未连接外部 Qdrant，未加载真实 BGE-M3 模型。

恢复 `d1637a64` 的 `MemoryLibrary` 和对应单元测试后，定向回归 460 项通过。书库沿用传入的配置，图纸库只检查重复添加。
