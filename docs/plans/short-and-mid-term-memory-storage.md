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
  - src/hivememory/config/patchouli.py
  - src/hivememory/config/shared.py
  - src/hivememory/core/models/memory.py
  - src/hivememory/core/memory_access.py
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
  - tests/unit/memory_library/test_library.py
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

### 1.1 从哪里恢复

按重建分支 `dbe47b41` 与原型 `prototype/memory-redesign-1`（`18154947`）核对。原型路径均相对于该提交的 `src/hivememory/`。旧版[书库文档](../patchouli/memory-library.md#12-中期记录系统与派生索引)可查历史语义，实际接入程度见[原型对照](../ideas/memory-three-tier-architecture.md#34-短期库与中期库分别保存什么)。

| 路径 | 可以复用的依据 | 重建时改变什么 |
|---|---|---|
| [现有话题库](../../src/hivememory/memory_library/topics/store.py) | 调用方只拿到具体 Store。登记复用归属查询，追加复用单轮读取，库内共用定位结果 | 话题的 JSONL 是原文，SQLite 索引可以重建。下面两库的 SQLite 是正式记录，损坏时不能删掉重建 |
| `memory_library/short_term/` | 已接入原型书库与写作。按话题连续编号和覆盖，支持从末尾读、批量查位置 | `ShortTermMemoryStore` 和唯一的 SQLite 实现合为一个具体库。端口上同名的四项操作不用再实现一次 |
| `memory_library/mid_term/` | 记录事务、活跃别名、休眠、合并、派生索引与对账都有实现和测试，原型运行时没有装配 | 去掉记录端口与外层转发。休眠与复活等生命周期维护重新接入时再考虑，候选做法见[三层架构 Idea](../ideas/memory-three-tier-architecture.md#休眠与复活候选)。保留独立的向量索引实现，因为它确实可以被移除、离线、按记录重建 |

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

[MemoryLibrary](../../src/hivememory/memory_library/library.py) 不读取 `enabled`。下文直接使用书库的例子和 Runtime 调的是同一组 `add_*` 方法。每个库在开馆前只能添加一次，构造时不取得连接、不创建目录。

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
└── MidTermMemoryStore        正式记忆、别名、事务
    └── QdrantIndex           可选，点的投影、召回和同步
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
- 当前 `health` 用 `public_routes` 判空。只开进展库时公开路由也是空的，改用实际持有的 Store 判断。全空一直是 `empty`。装了库，启动前和停止后是 `stopped`，运行中是 `ok`。健康状态只说明装配与运行，不能据此承诺语义搜索可用。不另存一份启用清单。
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
# ShortTermMemoryStore，_entries 是同一条有序范围查询
def get_entry(self, ws, topic_id, number):
    return next(self._entries(ws, topic_id, number, number), None)

def list_entries(self, ws, topic_id, *, first_entry=None, last_entry=None):
    return tuple(self._entries(ws, topic_id, first_entry, last_entry))

def last_positions(self, ws, topic_ids):
    tails = self._tails(ws, topic_ids)
    return {key: tails[key][1] if key in tails else 0 for key in topic_ids}
```

- 编号正数时直接查指定闭区间，省略的一端不设限。负数从末尾倒数，按同一次读取中的末条编号 `N` 换算为 `N + 1 + n`，再与有效区间取交集。两个负端点共用一次末条定位。0 非法，倒置或无交集为空。单条未命中返回 `None`。读取失败不返回空结果。
- 批量查覆盖只读末条坐标，空输入不访问数据库。没有进展的话题返回 0，不能据此断言话题不存在或没有原文。已经读到完整目录的调用方直接取末条的 `last_position`。
- 原型在写入结果不明时曾按编号读回，冲突分支又加载全部进展来报告位置。本次不为假设的重试增加接口。以事务提交为完成点，失败照实报告。确有已知编号要核对时，可按编号读并比较范围和正文，不能把同编号当作同一次成功。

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

### 4.1 身份、归属与写入边界

原型 `memory_library/mid_term/sqlite_record_store.py` 把用户、Workspace 和 `memory_id` 合成主键。实测两个 Workspace 写入相同标识后可以分别重开读回。按 [ADR-0005](../architecture/decisions/0005-resource-identity-and-lifecycle.md) 和 [ADR-0006](../architecture/decisions/0006-resource-ownership-and-workspace.md)，正式标识在实例内唯一，别名在所属 Workspace 内唯一。

```sql
-- memories 的两种约束。没有正式别名时写 NULL。
CREATE UNIQUE INDEX memory_identity ON memories(memory_id);
CREATE UNIQUE INDEX memory_alias
    ON memories(owner_user_id, workspace_id, alias);
```

一行保存完整的 [MemoryAtom](../../src/hivememory/core/models/memory.py)。归属、正式别名、版本和筛选列由同一原子在同一事务中写出。不接受另一套可独立修改的投影字段。同步修正 `MemoryAtom.id` 的旧说明。`WorkspaceMemoryKey` 仍可携带归属以限定访问，不能让相同标识代表两条记忆。`get_alias()` 生成的展示用名称不占用正式别名。

原型 `upsert` 同时接纳首次写入与整条替换。恢复时分开两个意图。新增只插入，修订只能改动已经存在、归属相符的那一条。这样两个 Workspace 误用了相同标识时，第二次创建失败，修订也不能把记录转走。正式别名保留 `topic:` 前缀限制。占用由事务中的唯一约束一次裁定，冲突映射到 `MemoryAliasConflictError`。即便调用方看不见占用者也不能使用该别名，错误不返回占用者的资料。

原型中的几项方法有明确的替代路径。

| 原型入口 | 本次怎样处理 |
|---|---|
| `get`、`get_by_key`、`get_by_alias` | 已知标识或正式别名用一次精确查询，持有复合键直接取其归属和标识。不给上层附带一个省略可见性判断的读法 |
| `ensure_alias_available`、`list_alias_holders` | 写入时由唯一约束裁定。单独的候选别名生成等到确有使用方时再设计 |
| `archive`、`revive`、`is_archived` | 等生命周期维护重新接入、有了发起休眠的一方再设计，候选做法见[三层架构 Idea](../ideas/memory-three-tier-architecture.md#休眠与复活候选) |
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
# MidTermMemoryStore。下列查询都在本次调用内消费完毕。
def get(self, ws, key, *, actor):
    where = by_id(key) if isinstance(key, UUID) else by_alias(key)
    return next(self._readable(ws, where, actor), None)

def _readable(self, ws, where, actor):
    for row in self._rows(ws, where):
        if access_policy_permits(row.policy, actor):
            yield row.atom()

def list_memories(self, ws, filters, *, actor, after, limit):
    where = listing(filters, after=after)          # memory_id > after，按同一列排序
    rows = self._readable(ws, where, actor)
    found = list(islice(rows, limit + 1))
    more = len(found) > limit
    return found[:limit], found[limit - 1].id if more else None

def count(self, ws, filters, *, actor):
    policies = self._rows(ws, listing(filters), columns="policy")
    return sum(access_policy_permits(row.policy, actor) for row in policies)
```

- `by_id`、`by_alias`、`listing`、下文的 `by_ids` 代表参数化查询条件。`_rows` 在**一条查询**中限定归属和相应条件。别名直接取得记录，批量条件按一组标识取当前行。`row.atom()` 只解码这一行，不再查库。没有命中或不可见都不给读者交付正文。
- 归属由同一事务保存的 Workspace 列限定。可见性沿用 [`access_policy_permits`](../../src/hivememory/core/memory_access.py)，本次读取只判断一次。示例中 `row.policy` 取自当前行，计数只投影策略。完整原子和策略不能分别维护。列表先判断可读再截页，只为下一页多看一条，不逐条调用 `get`。页大小为正，下一页从本页最后一个已交付标识之后继续。
- 列表和计数共用类型、排除类型和最低置信度条件，不支持的过滤显式拒绝。代价是可见记录稀少时要经过更多候选，计数要检查所有符合条件的策略。没有总数需求就不数。两次独立调用之间有写入时不承诺同一快照。
- 取到正文便可直接给[编译器](../../src/hivememory/engines/memory_compiler/handlers/embedding.py)或同一次调用中的其他使用者。新一次操作重新授权、重新读取。库不在调用之间持有原子。

### 4.3 新增与内容修订

```python
created = await mid.create(ws, atom)              # 已形成的 MemoryAtom，初版为 1
updated = await mid.revise(ws, created, index=new_index, content=new_text)
assert updated.id == created.id
assert updated.meta.version == created.meta.version + 1
```

```python
async def create(self, ws, atom):
    require_workspace(ws, atom.workspace_identity)
    require_initial_version(atom)
    with self._transaction():
        saved = self._insert(atom)                # 校验、编码并 INSERT，冲突即失败
    await self._sync(add=saved)
    return saved

async def revise(self, ws, base, *, index, content):
    with self._transaction():
        saved, changed = self._revise(ws, base, index, content)
    if changed:
        await self._sync(update=saved)
    return saved

def _revise(self, ws, base, index, content):
    current = self._current(ws, base.id)
    require_version(current, base.meta.version)
    if (current.index, current.payload.content) == (index, content):
        return current, False
    changed = revise_content(current, index, content, now=self._clock())
    return self._replace(changed), True
```

`_insert` 和 `_replace` 共用原子到存储行的转换。前者直接插入，后者只更新已经在本事务中定位的记录，不能在目标消失时重新插入。两者交付写下的值，调用方无需再查。`_sync` 在阶段三接入。阶段二到事务提交即完成，不留空实现。

`base` 只提供此前读到的标识和版本。输入为本次确定的索引内容与正文，`revise_content` 在当前记录上替换它们，保留身份、创建时间、读取策略、来源事实、已有引用与事件。实际修订只推进一次内容版本与内容时间，并按[生命周期模型](../../src/hivememory/core/models/memory.py)更新衰减锚点。同内容不产生新版本。本文只处理当前行，编写者如何追加来源、生成版本快照另行处理。

**为什么修订时还要取一次当前行？** 读出第 3 版准备修改后，另一项操作可能只将 PUBLIC 改为 PRIVATE，内容仍是第 3 版。仅比较版本再整条写回旧副本会撤销这次改权。若内容已变则拒绝旧底稿，若只改了策略则保留新策略。两次读取之间允许工作发生变化。取得事务内的当前行以后，校验、修订与写回共用它。

### 4.4 局部更新

```python
changed = await mid.patch_payload(ws, memory_id, {
    "meta.access_policy": private_policy,
    "meta.lifecycle.confidence_score": 0.8,
})
```

```python
async def patch_payload(self, ws, key, changes):
    fields = validate_patch(changes)
    with self._transaction():
        current = self._current(ws, key)
        saved = self._replace(apply_patch(current, fields))
    if fields.keys() & {"meta.access_policy", "meta.lifecycle.confidence_score"}:
        await self._sync(update=saved)
    return saved
```

`_current` 与读者的按标识读取共用按归属和键定位的 SQL，返回原子。需要变更的记录未命中就停止，不先单独查一次是否存在。每次只解码一条，`_replace` 无须再检查存在性。

局部更新沿用 `MemoryLifecycleState` 的七个具体字段和 `meta.access_policy` 整体替换。空更新、未知路径或不合规的值拒绝，不能经此改正文、别名或身份。操作仅替换指定字段，不用旧统计值覆盖其他字段。只改访问次数等不参与投影的字段时，连向量索引也不访问。

### 4.5 手动删除与合并

```python
deleted = await mid.delete(ws, unwanted_id)
kept = await mid.commit_merge(ws, retained, absorbed,
                              index=merged_index, content=merged_text)
```

```python
async def delete(self, ws, key):
    with self._transaction():
        removed = self._delete(ws, key)             # DELETE … RETURNING 删除记录所需字段
        if removed is None:
            return False
        self._record_manual_deletion(removed)
    await self._sync(remove=key)
    return True

async def commit_merge(self, ws, keep, drop, *, index, content):
    if keep.id == drop.id:
        raise ValueError("cannot merge a memory into itself")
    with self._transaction():
        removed = self._delete(ws, drop.id, version=drop.meta.version)
        if removed is None:
            raise merge_conflict()
        saved, changed = self._revise(ws, keep, index, content)
    await self._sync(update=saved if changed else None, remove=drop.id)
    return saved
```

- `_delete` 按 Workspace 和标识删除，可附带期望版本。直接使用删除语句返回的结果。手动删除在同一事务写入 `deleted_memories`，保留归属、标识、别名、标题、摘要、类型、删除时间与来源。未命中不造删除记录。合并只需要知道是否删到目标，不留手动删除记录。
- 先移除被吸收项，保留项就能接过它的别名。保留项也必须属于同一 Workspace 且版本相符。保留项不存在、已变更或目标别名被第三条占用，整个事务回滚。原型合并末尾的无条件 `upsert` 可能重新创建已经消失的保留项，这里用同一个 `_revise` 约束修订和合并。
- 直接调用两个公开方法 `delete`、`revise` 会提交两次并留下错误的删除记录。合并应复用事务内的删除与修订，提交以后才处理两个索引点。是否值得合并由上层决定，库不比较语义相似度。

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

独立实例里对应的选择是 `mid_term.enabled` 与 `mid_term.index_enabled` 同时开启，并在构造 `PatchouliSystem` 时传入 `embedding=embedding_config`。只有这一种装配需要恢复原型 `infrastructure/storage/` 中的 Qdrant 访问、`infrastructure/embedding/` 的编码能力和业务过滤转换。`QdrantIndex` 管理具体点读写、过滤与向量计算，`MidTermMemoryStore` 确定哪些记录应入索引、何时同步、怎样回取。重排、查询规划和多轮阅读不进入库。Qdrant 客户端由索引取得和关闭。

**嵌入服务。** 只有确实要编码时，索引才通过基础设施取得 BGE 模型服务。沿用[进程内同名模型复用](../../src/hivememory/infrastructure/model_service.py)，同一进程中首次取得服务时的配置生效。基础设施记录哪些索引仍在使用该服务。索引闭馆时归还自己取得的使用权，最后一个使用者退出后，服务才调用 `close` 释放[推理线程](../../src/hivememory/infrastructure/inference_worker.py)。关闭一个实例不能取消另一个实例的请求。独立实例与宿主均走这条路径。现有 `close` 会保留已加载的模型。本次不恢复后台空闲检查，`idle_unload` 和 `idle_timeout_seconds` 不会仅靠选择存储层就自动开始计时卸载。

### 5.1 提交后同步

点以正式 `memory_id` 定位。最小投影包含归属、读取策略、类型、置信度和贡献者等筛选字段，点上不保存可供交付的记忆正文。用[现有编译目标](../../src/hivememory/engines/memory_compiler/handlers/embedding.py)分别得到稠密、稀疏输入。两份输入与所用模型确定向量签名，过滤字段确定投影签名。

```python
# MidTermMemoryStore，每次从事务出来直接调用。没有持久化的第二份待写列表。
async def _sync(self, *, add=None, update=None, remove=None):
    index = self._index
    if index is None:
        return
    try:
        async with self._index_lock:
            if not self._index_ready:
                return                       # 未确认归属或上次同步失败，等盘点恢复
            if remove is not None:
                await index.delete(remove)
            if add is not None:                      # 新增直接写完整点
                await index.align(add, None)
            if update is not None:
                known = await index.signature(update.id)
                await index.align(update, known)
    except asyncio.CancelledError:
        self._index_ready = False
        raise
    except IndexUnavailable as error:
        self._index_ready = False
        self._report_index_lag(error)

# QdrantIndex。known 是已取得的两个签名，None 要求完整写点。
async def align(self, atom, known):
    dense, sparse = compile_inputs(atom)
    payload = project(atom, self.index_id)       # 第 5.3 节已确认的绑定
    wanted = signatures(self.model_id, dense, sparse, payload)
    if known is None or known.vector != wanted.vector:
        vectors = await self.encode(dense, sparse)
        await self.put_point(atom.id, vectors, payload, wanted)
    elif known.projection != wanted.projection:
        await self.replace_payload(atom.id, payload, wanted)
```

- 本次提交需要的值在 SQLite 写入时已经确定。`add` 和 `update` 使用库在此次调用内取得的独立值，不能把调用者还可能修改的模型引用留到异步同步时再读。向量输入各编译一次，比较与编码使用同一份文本。新增时完整写点，无须先问点是否存在。只在更新已有点时读取签名，判断之前的同步是否到达。删除直接按键进行，点缺失时已符合目标。
- 只改访问次数无需比较。改策略或置信度时，已有向量仍相符就只写投影。若已有点缺失，不能只写投影。改正文也未必改向量，取决于编译结果。合并一次传入两个点的变化，索引侧没有跨点事务承诺。
- 原型在取得索引锁后再读 SQLite 当前行，以防较早发起的同步晚到。这里沿用单事件循环，提交到按序申请索引写入权之间不让出执行、不另起任务。等待者按提交顺序同步，前一笔不能覆盖后一笔。只串行化修改索引的过程，SQLite 事务在等待前已经结束。调用方等本次同步完成或明确失败后才返回，选择索引会增加写入延迟。若改为脱离请求的异步派发，这个复用前提就失效。
- 索引适配器将可预期的连接、远端读写、模型加载和编码依赖故障归为仅限索引的 `IndexUnavailable`（沿用[存储不可用错误](../../src/hivememory/core/errors/storage.py)）。原型曾在编码出错时返回空向量，此处保留故障，不写空向量。SQLite 已提交就报告同步失败，不能将其报告成记录提交失败。索引不能确认完整时停止交付语义搜索，精确读写照常工作。取消照常传播，取消等待不能撤销已经完成的提交。下一次盘点以当前行补齐，不为此建立补偿队列。

### 5.2 搜索的命中只用来定位

```python
async def search(self, ws, query, filters, *, actor, mode, limit):
    index = self._index
    if index is None or not self._index_ready:
        raise StorageOfflineError("中期检索索引不可用")
    hits = await index.search_keys(ws, query, filters, actor=actor,
                                   mode=mode, limit=limit)
    if not hits:
        return []
    keys = [key for key, score in hits]
    found = {m.id: m for m in self._readable(ws, by_ids(keys, filters), actor)}
    return [(found[key], score) for key, score in hits if key in found]
```

稠密、稀疏和混合召回都返回按分数排列的键。搜索支持类型、排除类型、最低置信度与来源 Agent 过滤，未支持的条件显式拒绝。索引先按 Workspace、读取策略、业务条件缩小候选。`by_ids` 批量按当前行核对筛选字段，复用第 4 节的读取路径，沿原分数顺序交付。不可见或已删除的命中自然落空。不对每个键再调用 `get`。

例如索引中 `M` 仍为 PUBLIC，发出搜索后 `M` 在记录库中改成 PRIVATE。只相信召回结果会泄露正文。**投影预过滤和交付时检查依赖两份时效不同的数据。** 回取时只按本次读者和当前策略判断一次。索引可能漏召刚刚新增的记忆，不能依靠回取补出一个没命中的键。未装配、离线或重建中明确报告不可检索，不能返回空列表表示没有相关记忆。

### 5.3 开馆、对账和重建

**先确认集合可以使用。** [现行配置](../../configs/config.yaml)与原型默认指向 `hivememory_main`。原型点标识由复合键派生，新库按正式 `memory_id` 定位。空记录库直接对旧集合求差会把所有旧点当成孤点。即使只打算做第一次同步，也不能根据集合名推定归属。

索引第一次为本记录库新建专属集合时，在 SQLite 保存绑定信息（目标集合和本库的索引标识），点的投影带同一标识。重开时先核对绑定，分页取签名时一并核对点所属的索引。不存在的集合可以新建。已经存在却没有本库绑定、任一点缺少标识或不符时，报告索引不可用，整批不写不删。核对所有页后才允许下方的修改。关闭索引保留绑定，重新启用沿用同一集合。不把旧集合的转换当成开馆恢复。

```python
# MidTermMemoryStore
async def open(self):
    self._open_records()                     # 失败交给书库与门面收尾
    self._index_ready = False
    if self._index is not None:
        try:
            await self.reconcile()
        except IndexUnavailable as error:
            self._report_index_lag(error)    # 仍可按标识读写记录
```

只有索引的可预期故障在此隔离。配置错误、正式库打开或扫描失败、程序错误和取消照常向外传播。索引尚未就绪时不发点更新，语义搜索明确报不可用。修复后重新开馆，或在没有在途写入时显式盘点。索引即使只打开了一部分，闭馆时也要释放已取得的资源。恢复不依赖宿主调度器。

```python
async def reconcile(self):
    index = self._index
    if index is None:
        raise StorageOfflineError("未装配中期检索索引")
    async with self._index_lock:
        self._index_ready = False
        binding = self._binding_for(index.target)    # 由记录库读取本地元数据
        if binding is None:
            binding = await index.create_exclusive()  # 已有同名集合则不接管
            self._save_binding(index.target, binding)
            stored = {}                              # 刚建的空集合不必再扫描
        else:
            stored = await index.verified_signatures(binding)
        after = None
        while batch := self._batch(after):
            for atom in batch:
                await index.align(atom, stored.pop(atom.id, None))
            after = batch[-1].id
        for orphan in stored:
            await index.delete(orphan)
        self._index_ready = True
```

`create_exclusive` 与 `verified_signatures` 在索引内部设置本次使用的 `index_id`，不取得 SQLite 连接。已有绑定对应的集合确实丢失时，按同一绑定重建空集合。网络不可达不能推断集合不存在。

`_batch` 只在库内盘点，按正式标识分批扫描所有 Workspace 的记录，一批取完即结束本次数据库读取。它与读者列表共用行解码，无须伪造全知读者。盘点已拿到记录和签名，故不再逐条查询两边。开馆时在接收写入前完成盘点。手动盘点与正常写入分开进行，避免一边扫描一边漏掉刚刚提交却未完成同步的记录。无变化的点不写、不推理。盘点会读完所有记录，示例还要为每个点保留一对签名，不能把它放进单条写入或日常搜索。

索引丢失时按空集合同步。模型变化时按新模型重算不符的向量，全部成功前不交付混合模型的结果。索引不可用、对账失败或中断都保留正式库。开馆和恢复时的故障在存储边界说明，不按空索引继续交付。

## 6. 各条路径的读取与复用

下表记录正常路径需要的资料访问。一次范围或批量查询可以经过多行。事务控制、约束维护和底层磁盘页访问不计为重新取得领域记录。

| 调用 | 取得或改变什么 | 省去什么 |
|---|---|---|
| 短期追加 | 已交付的整轮，事务内一次末条坐标，一次插入 | 重读交互、加载全部进展、成功回读 |
| 进展单条、范围、批量覆盖 | 单条和范围共用查询，负端点共享一个末条编号，批量覆盖只取末条坐标 | 逐条读取目录，逐话题加载正文 |
| 中期标识或别名直读 | 一次查询，本次策略判断 | 查别名占用者再按标识读，查询向量库 |
| 新增 | 直接插入，身份与别名约束随写入裁定 | 先查标识，再查占用者，最后才插入 |
| 修订或局部更新 | 事务内取一行，按实际变化写回该行 | 重复查存在、提交后重取正文 |
| 手动删除 | 条件删除返回所需字段，同事务记录删除事实 | 先取整条正文再删除 |
| 合并 | 条件删除被吸收项，取一次保留项并修订，同一事务 | 两次独立提交，给被吸收项写手动删除记录 |
| 搜索 | 一次召回、一批当前记录，按本次访问交付 | 每个命中分别读取，命中后再按别名取正文 |
| 盘点 | 索引签名和记录各扫描一次，只改有差异的点 | 按每个差异键重新读两边，全部重新嵌入 |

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

# 只开中期记录库。按别名读一次，用同一结果修订。
library = MemoryLibrary(config)
mid = library.add_mid_term()
try:
    await library.open()
    old = mid.get(ws, "eval_cache", actor=actor)
    saved = await mid.revise(ws, old, index=old.index, content=corrected_text)
    assert saved.id == old.id
finally:
    await library.close()
```

再装回索引，盘点后搜索应交付当前修订。只改正文且编译输入未变时，已有向量可以继续使用。只开话题库时仍能用 `get_interaction` 读回原文，不需要读进展或正式记忆。三种组合都走书库的生产装配，测试不另造入口。

## 7. 分阶段实施与验收

每阶段按[阶段验收规则](./README.md#分阶段实施与验收)独立验证、自审、提交并等待验收。根据[测试设计规范](../governance/testing/test-design-standards.md)在状态所有者验证行为，组合只补跨库证据。以原型 `tests/unit/memory_library/{short_term,mid_term}/` 的案例为参照，不照搬端口替身、通知测试或失效的装配假设。

### 阶段一　短期进展库

交付短期值、位置配置、具体库与 `short_term.enabled`。在 [PatchouliSystem](../../tests/unit/patchouli/test_system.py) 验证全空、只开短期、图纸与话题组合，确保无路由的短期实例也能正确报告运行状态。用真实话题库追加两批材料，验证单条、正负区间、批量覆盖、末事件序号和重开后接续。核对空话题、跨话题、一批缺轮、旧批晚交、两个 Workspace 隔离。一次冲突不能改变已写成的范围。只装短期库，使用已交付的材料追加并独立读回。中期未装配。

### 阶段二　中期记录库

交付正式记录、筛选与读取、各项写入事务和 `mid_term.enabled`。按第 2 节验证只开中期、短期与中期并存、四库组合。让中期数据库打开失败，验证已取得的话题目录可再次打开，原总线不留下本次路由。先重现原型跨 Workspace 同标识的案例，验证第二次创建失败、原记录未变、不同标识仍可各自同名。用 PUBLIC、PRIVATE、TEAM 核对直读、分页和计数。交错修改策略和正文，核对内容版本与当前策略。验证合并接管别名、被吸收项或保留项缺失、版本变化和第三方占名时的回滚。区分手动删除和合并。完全不配置向量服务也应通过。

### 阶段三　中期派生索引与组合复验

交付 `mid_term.index_enabled`、嵌入配置注入、Qdrant 索引、编译与编码、提交后同步、批量回取和盘点。以[宿主装配](../../tests/unit/system/test_assembler.py)和独立实例核对同一份配置。未选中索引时地址不可达也能启动。选中索引却缺少嵌入配置时在装配期报错。四库全开时让索引离线，验证图纸解析、话题接收与数据库开闭不受影响。直接装配带索引的中期库，待盘点成功后让新增记忆的编码失败。确认可按标识读回刚提交的内容，语义检索明确报告不可用，修复并重新盘点后能搜到它。新空库遇到旧集合不得修改任何点，同库重开可以恢复盘点。两个索引共享模型时关闭一个，另一个仍可编码。

验证只有投影改变、输入变化、连续两次修订、撤权后命中旧点、离线提交、重新装配补齐、孤点清除及模型变化。搜索不可用与查无结果分开验证。用独立的临时集合检验真实点读写与重建，不动日常实例。外部服务与模型的检查按环境和授权单列，离线结果不替代真实联调。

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
