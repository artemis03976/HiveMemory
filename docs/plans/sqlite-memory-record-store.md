---
title: 记忆核心：SQLite 记录系统底座与派生热索引
status: active
owner: patchouli
depends_on: []
updates:
  - docs/patchouli/memory-library.md
  - docs/patchouli/retrieval.md
  - docs/patchouli/lifecycle.md
  - docs/patchouli/generation.md
  - docs/architecture/data-model.md
  - docs/system/configuration.md
  - docs/frontend/desktop-client.md
  - docs/governance/reliability/durability-and-recovery.md
last_reviewed: 2026-12-11
---

# 记忆核心：SQLite 记录系统底座与派生热索引

## 1. 目标与非目标

### 1.1 目标

把中期记忆的**存储（真相）**与**索引（检索加速）**彻底拆开：

1. **SQLite 成为中期记忆的唯一记录系统（System of Record）**：单文件嵌入式数据库（默认 `.hivememory/memory.db`，WAL 模式）保存记忆原子完整真相、活跃/休眠状态（`active` / `dormant`）与删除记录。所有精确读写（按 ID、按 alias、分页列表、计数、维护扫描、归档查询）直接走 SQLite，不经过向量库。
2. **Qdrant 退化为可随时丢弃重建的派生热检索索引**：只存 dense/sparse 向量与预过滤必需的少量标量投影字段，只服务相似度与混合检索；检索只返回 `(WorkspaceMemoryKey, score)`，完整内容与最终可见性由记录系统批量精确取回。索引的内容由对账从记录系统的当前状态推出。
3. **嵌入模型不假设固定**：记录系统登记建索引所用的嵌入模型，模型变了，从记录系统重建索引；存储不受影响。
4. **冷热归档状态化**：低活跃记忆退出热检索改为 SQLite 单事务内状态切至 `dormant` 并从 Qdrant 移除，复活（`revive`）改为状态切回 `active` 并重新入索引；退场跨存储搬运文件的 `LongTermMemoryStore` / `FileBasedStorageAdapter`。
5. **单事务不变量落地**：同 Workspace 内活跃记忆的 alias 唯一性由 SQLite 部分唯一索引强制约束；合并任务（更新保留记忆 M + 删除被吸收记忆 N）在单事务内原子提交；显式删除在同事务写入最小 `deleted_memories` 表，为后续馆长消费删除历史积累真实数据。
6. **无损自动升级与清理历史包袱**：存量 Qdrant 数据与旧 `data/archived/` 归档文件在启动时自动一次性迁移至 SQLite（校验数量、fail closed、保留旧归档目录作备份）；同步移除无生产使用方的 `RelationLayer` 与 `MidTermMemoryStore._secondary`。

### 1.2 原则

- **存储与查询解耦**：索引从记录系统派生且可随时重建；读取侧按索引指引定位，记录系统只承担精确存取与事务提交，记忆的底层保存形态不再绑住上层检索形态。
- **真相唯一、派生物可丢弃**：SQLite 提交即真相成立，Qdrant 写入在 SQLite 事务外执行；Qdrant 故障不回滚已成立的真相，由对账补齐；删掉 Qdrant 集合后重启可从 SQLite 完整恢复。
- **电平触发**：索引只按记录系统的当前状态对账，不记录写入事件，也不维护持久化的待同步队列；一条记忆在索引中应有的样子完全由它在记录系统中的当前行决定。
- **降级显式，不伪装成功**：守住 [ADR-0006](../architecture/decisions/0006-memory-library-custody-criteria-and-independence-contract.md)。运行期 Qdrant 离线时精确读、列表与归档查询照常服务，写入落入 SQLite，语义检索显式抛出离线错误，不以空列表伪装“无相关记忆”。
- **只建有生产使用方的表与抽象**：不提前为尚未落地的经历节点、断定边（`supersedes` / `contradicts`）或主题图建表；通过 `schema_meta.schema_version` 留出后续切片按需增量迁移的机制即可。

### 1.3 非目标

- 不迁移短期话题 JSONL 日志（留待后续经历节点切片）、`ArtifactStore` 与 `AgentProfileStore` 仍保持现有文件系统存储。
- 不在本计划中实现馆长单次结算多条记忆的整批原子提交（留待馆长写入主线切片，避免扩大单 PR 审查面）。
- 不新增独立图数据库、分布式协调或新的第三方数据库驱动（直接使用 Python 3.12 标准库 `sqlite3`）。
- 不实现第二个嵌入模型，只让索引不依赖固定模型；去重与召回的相似度阈值按 BGE-M3 标定，换模型后手工调整。
- 不做新旧索引切换：换模型或索引被清空时在原位置重建，重建完成前语义检索显式不可用。
- 不优化现有的启动耗时（单独登记）；除一次性存量迁移外，本计划不给启动增加与记忆条数成正比的工作。
- 不引入自动唤醒（auto-revive）、前端休眠记忆管理页面或新的检索算法。
- 不改变公开 HTTP/MCP 契约、Workspace 授权边界与 `MemoryAccessPolicy` 可见性规则。

---

## 2. 当前状态和缺口

以下事实于 **2026-12-11** 核对代码确认：

| 位置 | 当前现状 | 缺口 |
| :--- | :--- | :--- |
| [memory_library/stores.py](../../src/hivememory/memory_library/stores.py)、[adapters/mid_term.py](../../src/hivememory/memory_library/adapters/mid_term.py) | `MidTermMemoryStore` 以 `QdrantStorageAdapter` 为唯一 primary，同时预留无生产使用方的 `_secondary` 列表 | Qdrant 兼任真相与检索索引；`_secondary` 既无调用方也无一致性协议 |
| [infrastructure/storage/vector_store.py](../../src/hivememory/infrastructure/storage/vector_store.py) | Qdrant 每个 point 存完整 `MemoryAtom` JSON payload（含正文、artifacts、lifecycle、relations）与 dense/sparse 向量；集合维度写死为常量 `BGE_M3_DIMENSION` | 精确读、alias 查重、管理分页 `scroll` 与计数全部压在向量库上；`scroll` 按无序 point ID 翻页；alias 查询缺少索引（见 [alias 后续事项 Todo](../todo/memory-alias-follow-ups.md)）；换嵌入模型没有重建路径 |
| [patchouli/services/memory_generation.py](../../src/hivememory/patchouli/services/memory_generation.py) | 调用方用 `embedding_inputs_changed` 决定 `upsert(recompute_vectors=...)` | 是否重算向量由写入方判断，索引自身无法发现向量与内容不一致 |
| [memory_library/library.py](../../src/hivememory/memory_library/library.py)、[adapters/long_term.py](../../src/hivememory/memory_library/adapters/long_term.py) | `archive` 与 `revive` 在 Qdrant 与本地文件目录 `data/archived` 之间顺序搬运 | 非事务跨介质搬运，失败时可能留下重复副本；`LongTermMemoryStore` 全仓仅有 3 处生产调用（`MemoryLibrary`、`PeriodicGarbageCollector`、`RetrievalFamiliar.is_archived`） |
| [patchouli/services/memory_generation.py](../../src/hivememory/patchouli/services/memory_generation.py) | `_commit_merge` 依次调用 `upsert(retained)` 与 `delete_by_key(absorbed)` | 两次独立提交，中间窗口可能同时读到 M 新版与 N，或删除失败留下重复 |
| [core/models/memory.py](../../src/hivememory/core/models/memory.py)、[core/models/artifact.py](../../src/hivememory/core/models/artifact.py) | `MemoryAtom.relations`（`RelationLayer`）序列化进每条 Qdrant payload 与历史版本快照；版本快照校验 `validate_memory_atom_snapshot` 把 `relations` 列为必需顶层键，并拒绝 `MemoryAtom` 之外的未知字段 | 生产代码零写入、零读取；只删模型字段会让新快照缺必需键、旧快照多出未知字段，两者都通不过校验 |
| [memory_library/stores.py](../../src/hivememory/memory_library/stores.py) | `delete` / `delete_by_key` 直接物理删除 | 用户主动删除不留记录，后续馆长无法知道哪些类型被明确删掉 |
| [server/routers/memories.py](../../src/hivememory/server/routers/memories.py) | `GET /api/v1/memories` 的 `cursor` 参数类型为 `UUID`；前端与试验工具跟随 `next_cursor` 取完整库 | 新的分页游标必须仍是 UUID |
| [tests/conftest.py](../../tests/conftest.py) | 自动生效的 fixture 把话题目录等默认路径改到临时目录；`lifecycle.archiver.archive_dir` 未隔离 | 新的数据库路径与旧归档目录不隔离时，测试会写进 checkout 下开发实例的 `memory.db`，并迁移 checkout 下的真实归档 |
| [server/__main__.py](../../src/hivememory/server/__main__.py) | `_delete_memory_data` 按清单删除 `artifacts`、`archiver.archive_dir`、`topic_dir` 等目录 | 需要纳入新的 SQLite 数据库文件及其 WAL 伴生文件 |

---

## 3. 设计

### 3.1 总体架构与数据流

```text
MemoryLibrary
  ├─ ShortTermMemoryStore -> JsonlShortTermStorage（不变）
  ├─ MidTermMemoryStore（协调记录系统真相 + 按当前状态对账派生热索引 + 进程内失效事件）
  │    ├─ record_store: MemoryRecordStoragePort -> SQLiteMemoryRecordStore（.hivememory/memory.db）
  │    └─ vector_index: VectorIndexPort         -> QdrantVectorIndex -> QdrantMemoryStore
  ├─ ArtifactStore -> FilesystemArtifactStorageAdapter（不变）
  └─ AgentProfileStore（不变）
```

**读写分流**：

- **精确写路径**（`upsert`、`patch_payload`、`delete`、`commit_merge`、`archive`、`revive`）：
  1. 在 SQLite 单个写事务内完成真相变更、校验约束（如部分唯一 alias 索引），并写入必要的 `deleted_memories` 记录。
  2. 事务提交后，对受影响的记忆执行单条同步（第 3.3 节）。同步失败不回滚 SQLite、不向调用方报错，只记告警日志并标记索引可能落后，由之后的对账补齐。
  3. 保持既有 `finally` 语义发布 `MemoryChangeEvent` 通知 workspace 派生读取视图失效；只改 `meta.lifecycle` 的 patch 照旧不发失效事件，其中改到 `confidence_score` 的仍要同步索引（它在投影中），其余只改 `meta.lifecycle` 的 patch 不触碰 Qdrant。
  - `upsert` 不再接收 `recompute_vectors`：是否重算向量由同步按哈希判断（第 3.3 节）。
- **精确读路径**（`get`、`get_by_key`、`get_by_alias`、`list_alias_holders`、`scroll`、`count`、`list_all_for_maintenance`、`is_archived`）：直接读 SQLite，不接触 Qdrant。
- **检索路径**（`search`）：
  1. `QdrantVectorIndex.search_keys(...)` 按 Workspace、访问策略预过滤、业务过滤执行 dense/sparse/hybrid 检索，返回按分数排序的 `(WorkspaceMemoryKey, score)` 列表；
  2. `MidTermMemoryStore` 调用 `SQLiteMemoryRecordStore.get_many_by_keys(...)` 批量精确取回 `state = 'active'` 的完整 `MemoryAtom`；
  3. 对每条结果再次执行 `memory_belongs_to_workspace` 与 `memory_is_readable` 权威校验，按原检索得分顺序组装返回（若 Qdrant 滞后残留了已删除或已休眠的 key，在精确取回阶段自然丢弃）。

### 3.2 SQLite 记录系统 Schema 与并发模型

#### 数据库位置与运行参数

- 默认路径：`.hivememory/memory.db`（相对路径按工作目录/数据根解析，与 `perception.topic_dir`、`artifacts.root_dir` 一致），配置项见第 4 节。
- 启动时初始化连接参数：`PRAGMA journal_mode=WAL`、`PRAGMA synchronous=NORMAL`、`PRAGMA foreign_keys=ON`、`PRAGMA busy_timeout=5000`。
- **并发与异步封装**：使用 Python 3.12 标准库 `sqlite3`，不新增第三方依赖。`SQLiteMemoryRecordStore` 持有单连接（`check_same_thread=False`）与一把 `threading.Lock`，全部读写经 `asyncio.to_thread` 在锁内执行。单进程模型下，所有写事务严格串行且不阻塞事件循环；`PatchouliSystem.stop()` 关闭时显式执行 `PRAGMA wal_checkpoint(PASSIVE)` 并关闭连接。

#### 表结构（Schema Version `"1"`）

1. **`schema_meta`**（库级元数据）：

```sql
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
```

记录以下键：
- `schema_version`：当前为 `"1"`，供未来切片增量 DDL 迁移检查；
- `legacy_migration_done`：一次性存量迁移完成标记（JSON，记录迁移时间与源/目标计数）；
- `vector_index_model`：建当前 Qdrant 集合时所用嵌入模型的标识（现为 `Xenova/bge-m3`），启动时与当前模型比较（第 3.3 节）。

2. **`memories`**（中期活跃记忆与休眠记忆的唯一真相）：

```sql
CREATE TABLE IF NOT EXISTS memories (
    owner_user_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    memory_id TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('active', 'dormant')),
    alias TEXT,
    memory_type TEXT NOT NULL,
    visibility TEXT NOT NULL,
    target_agent_id TEXT,
    target_team_id TEXT,
    source_agent_id TEXT,
    confidence_score REAL NOT NULL,
    vitality_score REAL NOT NULL,
    version INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    archived_at TEXT,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (owner_user_id, workspace_id, memory_id)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_memories_active_alias
    ON memories (owner_user_id, workspace_id, alias)
    WHERE state = 'active' AND alias IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_memories_state_vitality
    ON memories (state, vitality_score);
```

不变量：
- 记录按 `(owner_user_id, workspace_id, memory_id)` 定位，与 Qdrant 点 ID 和旧冷归档的键相同。表中不存 `workspace_key`：`WorkspaceIdentity` 要求它与 `workspace_id` 相同，完整归属仍在 `payload_json` 中；将来放开这一要求时，与 Qdrant 点 ID 一起经 `schema_version` 增量迁移。
- `payload_json` 保存规范化的 `MemoryAtom` JSON（`schema_version == "2.1"`，不含 `relations`），提取列由写入口从同一个 `MemoryAtom` 同步派生，不允许单独手改提取列导致与 `payload_json` 漂移。
- `idx_memories_active_alias` 在数据库层强制“同一 Workspace 内活跃记忆 alias 唯一”，消除“先查后写”并发竞态与 alias 查询全表扫描；`state` 切至 `dormant` 自动释放 alias；写入或 `revive` 触发 `sqlite3.IntegrityError` 时转换为领域错误 `MemoryAliasConflictError(reason="alias_occupied")`。
- `scroll` 在 Workspace 内按 `memory_id` 升序做 keyset 翻页（主键已覆盖），`next_cursor` 是下一页第一条的 `memory_id`，对外仍是 UUID：`GET /api/v1/memories` 的 `cursor` 参数类型不变，跟随 `next_cursor` 能取完全部记忆。

3. **`deleted_memories`**（显式删除最小记录）：

```sql
CREATE TABLE IF NOT EXISTS deleted_memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    owner_user_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    memory_id TEXT NOT NULL,
    alias TEXT,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    memory_type TEXT NOT NULL,
    deleted_at TEXT NOT NULL,
    source TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_deleted_memories_ws_time
    ON deleted_memories (owner_user_id, workspace_id, deleted_at DESC);
```

语义边界：
- 只在显式删除（`delete`，即管理删除）命中实际记录时，在同一 SQLite 事务内记录一条 `source = 'manual'` 的删除记录；
- `commit_merge` 删除被吸收记忆 N 不是用户否定该记忆（其内容已并入保留记忆 M），**不写入** `deleted_memories`；`archive` 切至 `dormant` 也不是删除，不写入 `deleted_memories`。

### 3.3 派生热索引（QdrantVectorIndex）与对账

#### 最小索引投影

Qdrant point 继续使用确定性 ID `_point_id(WorkspaceMemoryKey)`、`dense_text`（Cosine）+ `sparse_text`（Qdrant BM25）与单 segment 优化，但 payload 收缩为预过滤与键定位所需的最小投影，再加两个哈希，不再保存 `payload.content`、`payload.artifacts`、`relations` 或 `meta.lifecycle` 动态计数字段：

- `id`（`memory_id`）
- `index.memory_type`
- `meta.owner_user_id`、`meta.workspace_key`、`meta.workspace_id`
- `meta.access_policy`（`visibility`、`target_agent_id`、`target_team_id`）
- `meta.provenance`（`source_agent_id`、`contributing_agent_ids`）
- `meta.lifecycle.confidence_score`
- `vector_input_hash`：dense 与 sparse 两份编译文本的哈希，只在写入向量时一并写入，代表点上现有向量对应的内容；
- `projection_hash`：上列投影字段的哈希。

投影沿用现有嵌套路径键名，`QdrantFilterConverter` 无需变更过滤语法。

#### 一条记忆在索引中应有的样子

对一条记忆，按它在 SQLite 中的当前行与 Qdrant 中对应点的两个哈希判定：

1. 行不存在或 `state = 'dormant'`：点存在则删除；
2. 行 `active`，点不存在或 `vector_input_hash` 不同：编译文本、计算向量，整点 upsert（payload 整份替换为最小投影与两个哈希）；
3. 行 `active`，只有 `projection_hash` 不同：只覆盖投影字段与 `projection_hash`，保留向量与 `vector_input_hash`；
4. 两个哈希都相同：不动。

#### 单条同步与对账

- **单条同步 `sync(key)`**：每次写事务提交后对受影响的记忆调用。在 `MidTermMemoryStore` 持有的一把 `asyncio.Lock` 内，先读 SQLite 当前行，再读 Qdrant 中该点的两个哈希，按上面的规则判定并执行。所有写 Qdrant 的操作都经过这把锁、都按锁内读到的当前行构造，因此最后一次写进 Qdrant 的总是记录系统的最新状态，不会被较早发起、较晚完成的同步覆盖。同步失败（Qdrant 离线或超时、嵌入服务失败）时记 `WARNING`（带 `error_class`），置进程内标记“索引可能落后”，不向调用方抛出。
- **对账 `reconcile()`**：先批量比较，再只修不一致的键：
  1. 分页 scroll Qdrant，取回全部点的键与两个哈希（不取向量）；
  2. 一次查询读出 SQLite 全部 `active` 行，算出各自应有的两个哈希；
  3. 在锁外比较，得出要处理的键：缺点的、任一哈希不同的、Qdrant 中多出的；
  4. 只对这些键执行单条同步。

  比较用的是不加锁的快照，只用来挑出可能不一致的键；修正仍由单条同步在锁内重读当前行完成，快照过时不会写错，快照之后才变化的记忆由它自己提交后的单条同步处理。平时没有不一致时，对账只有几页 scroll 与一次 SQLite 查询，不加锁。全部成功后清除“可能落后”标记。
- **对账时机**（都在后台执行，不阻塞启动与请求）：
  - 启动完成、对外服务之后（见下一小节）；
  - `LifecycleFamiliar.run_gardening_once`（现有 `memory_gardening` 维护任务）开始前；
  - 单条同步成功且“可能落后”标记已置位时。
  - 对账失败与单条同步失败一样只记告警、保留标记，不影响启动、gardening 与写入。
- 不维护持久化的待同步记录：进程在提交与同步之间退出留下的不一致，由下次启动后的对账补齐；`synchronous=NORMAL` 下断电丢失最后几次 SQLite 提交而 Qdrant 已写入的点，同样由它删除。

#### 嵌入模型与重建

- 嵌入服务提供模型标识（现为 `Xenova/bge-m3`）与向量维度；建集合使用服务给出的维度，替代常量 `BGE_M3_DIMENSION`。
- 启动顺序（`PatchouliRuntime.ensure_storage_ready()`）只做与记忆条数无关的检查，一次性存量迁移除外：
  1. 等待 Qdrant 就绪（现有行为：超时不可达则启动失败，因此后续步骤不会把“连不上”误判为“集合不存在”）；
  2. 初始化 SQLite schema；
  3. 执行一次性存量迁移（若未标记完成，见第 5 节）；
  4. `schema_meta['vector_index_model']` 与当前模型标识不同时，删除并按当前维度重建集合，进入“索引重建中”；集合为空而 SQLite 有 `active` 记忆时同样进入“索引重建中”。
- 对外服务之后以后台任务执行一次对账，`PatchouliSystem.stop()` 时取消。处于“索引重建中”时，对账全部成功后写入 `vector_index_model` 并退出该状态。
- “索引重建中”是进程内状态：期间语义检索显式抛出存储离线错误（原因写明索引重建中），精确读与写入照常。中途重启时模型标识仍然不同，集合再删一次重来。
- 不处于“索引重建中”时，索引与当前模型一致，后台对账只补漏，检索照常进行。
- 集合名不参与比较：配置换了集合名只会得到一个空集合，按上面的规则重建，不触碰其他集合。

### 3.4 状态化冷热归档与单事务合并

#### 归档与复活

- `MemoryLibrary.archive(key)`：直接委托 `MidTermMemoryStore.archive(key)`。在 SQLite 单事务内检查目标存在且 `state = 'active'`（不存在或已休眠抛出明确 `ValueError`），追加 `ARCHIVED` 生命周期事件，将 `state` 置为 `'dormant'`、`archived_at = now`；提交后单条同步（删除点）；发布 `MemoryChangeEvent(operation="delete")`。
- `MemoryLibrary.revive(belong_to, memory_id)`：直接委托 `MidTermMemoryStore.revive(key)`。在 SQLite 单事务内检查目标存在且 `state = 'dormant'`，预检 alias 可用性（含保留前缀 `topic:` 与部分唯一索引兜底，冲突抛 `MemoryAliasConflictError`），追加 `REVIVED` 生命周期事件，将 `state` 置为 `'active'`、`archived_at = None`；提交后单条同步（点不存在，计算向量写入）；发布 `MemoryChangeEvent(operation="upsert")`。
- 退场 `LongTermMemoryStore`、`LongTermStoragePort` 与 `FileBasedStorageAdapter`；`MemoryLibrary.is_archived` 查询记录系统的休眠状态，`PeriodicGarbageCollector` 用它跳过已休眠的记忆。没有调用方的 `RetrievalFamiliar.is_archived` 随之删除，不另设查询休眠记忆列表的方法。

#### 单事务原子合并（`commit_merge`）

- `MidTermMemoryStore.commit_merge(retained: MemoryAtom, absorbed_key: WorkspaceMemoryKey)`：
  - 调用方 `MemoryGenerationFamiliar._commit_merge` 仍先写 `retained` 的版本 Artifact（维持“版本记录写入成功是内容提交前置条件”的不变量）；
  - 在单个 SQLite 事务内：校验 `retained` 与 `absorbed_key` 属于同一 Workspace → 校验 `absorbed_key` 仍存在 → 删除 `absorbed_key` 行（不写 `deleted_memories`）→ 更新 `retained` 行；
  - 事务提交后依次单条同步 `retained` 与 `absorbed_key`；
  - `finally` 中分别发布 `retained`（`upsert`）与 `absorbed_key`（`delete`）的 `MemoryChangeEvent`。
- `delete_by_key` 不再有生产调用方（归档与合并各走上面的路径），随之删除。

### 3.5 移除 `RelationLayer` 与历史快照兼容

- 从 `src/hivememory/core/models/memory.py` 删除 `RelationLayer` 与 `MemoryAtom.relations`，同步清理 `to_qdrant_payload()` 等序列化输出中的 `relations` 键。
- 版本快照校验（`src/hivememory/core/models/artifact.py`）从必需顶层键中去掉 `relations`，并把 `relations` 加入 `_REMOVED_SNAPSHOT_FIELDS`（与 `payload.agent_config` 退场时的做法相同）：既有快照带着它照常通过校验，新快照不再带它。`MemoryAtom` 保持 `schema_version == "2.1"`，不重写任何版本快照。
- 存量 Qdrant payload、旧归档文件与关闭时保存的生成工作经 `MemoryAtom.model_validate` 解码，`MemoryAtom` 不禁止额外字段，历史 `relations` 键被忽略，`decode_memory_payload` 无需改动。

### 3.6 健康检查与数据清理

- `MemoryLibrary.check_storage_health()` 聚合四个组件：
  - `short_term`（required）：话题日志存储；
  - `record_store`（required）：SQLite 记录系统可执行探活查询（`SELECT 1`）；
  - `vector_index`（required）：Qdrant 集合与连接健康检查；
  - `artifact_store`（optional）：Artifact 文件存储。
  - 移除原 `long_term` 组件。任一 required 组件不可用时整体 `healthy = False`，任务进程 PREPARE 阶段继续按现有降级语义通知 Alice。
- `server/__main__.py` 的 `_delete_memory_data`：删除 `patchouli.record_store.db_path` 及其 SQLite WAL 伴生文件（`-wal`、`-shm`），同时继续删除旧 `lifecycle.archiver.archive_dir`（若存在）与其余记忆目录。

---

## 4. 受影响的系统、契约和数据

| 边界 | 变更内容 | 是否破坏外部契约 |
| :--- | :--- | :--- |
| **Core 模型**（`core/models/memory.py`、`core/models/artifact.py`） | 移除 `RelationLayer` 与 `MemoryAtom.relations`；版本快照校验把 `relations` 从必需键移入 `_REMOVED_SNAPSHOT_FIELDS` | 内部模型清理；HTTP/MCP API 从未暴露 `relations`，历史 `schema_version="2.1"` 快照保持兼容 |
| **配置**（`config/patchouli.py`、`configs/config.yaml`） | `PatchouliConfig` 新增 `record_store: RecordStoreConfig`（默认 `db_path: ".hivememory/memory.db"`）；保留 `patchouli.storage`（`QdrantConfig`）承载派生向量索引配置；保留 `lifecycle.archiver` 仅作一次性存量迁移定位旧归档目录的只读输入 | **零破坏**：既有 `config.local.yaml` 与 `hivememory_lab` 的 `patchouli.storage.port` / `lifecycle.archiver` 覆盖均继续合法 |
| **嵌入服务**（`infrastructure/embedding/`） | 服务提供模型标识与向量维度 | 内部接口 |
| **MemoryLibrary**（L2 `memory_library/`） | 引入 `MemoryRecordStoragePort` / `SQLiteMemoryRecordStore` 与 `VectorIndexPort` / `QdrantVectorIndex`；重构 `MidTermMemoryStore`（单条同步与对账、去掉 `recompute_vectors` 与 `delete_by_key`）并移除 `_secondary`；退场 `MidTermStoragePort` / `QdrantStorageAdapter`、`LongTermMemoryStore` / `LongTermStoragePort` / `FileBasedStorageAdapter` | `MemoryLibrary` 对外仅由 Patchouli 与 engines 使用（受 `test_package_layers.py` 守护） |
| **Engines**（L2 `engines/lifecycle/`、`engines/memory_compiler/`） | `PeriodicGarbageCollector` 不再调用 `long_term.is_archived`，通过 `MemoryLibrary` 归档；`embedding_inputs_changed` 无生产使用方，删除 | 无外部契约变更 |
| **Patchouli Runtime & Services**（L3） | `PatchouliRuntime` 装配 SQLite 记录库与 Qdrant 索引，启动时执行迁移与模型检查，对外服务后在后台对账，关闭时取消对账、checkpoint 并关闭 SQLite；`MemoryGenerationFamiliar._commit_merge` 改走 `commit_merge`，内容提交不再判断是否重算向量；删除没有调用方的 `RetrievalFamiliar.is_archived`；gardening 前对账 | 公开路由签名、错误类型与事件格式不变 |
| **Server / 试验工具**（L5、`hivememory_lab`） | `server/__main__.py` 的 `_delete_memory_data` 纳入 `memory.db`、`-wal`、`-shm`；`GET /api/v1/memories` 的游标仍为 UUID；`hivememory_lab/instance.py` 以试验运行目录为工作目录，默认 `.hivememory/memory.db` 自动隔离 | 无破坏 |
| **测试基础设施**（`tests/conftest.py`） | 自动隔离 fixture 纳入 `record_store.db_path` 与 `lifecycle.archiver.archive_dir` | 无 |
| **持久化数据** | 新增 `.hivememory/memory.db`（WAL）；Qdrant 点收窄为最小投影并带两个哈希，首次升级复用存量向量；旧 `data/archived/` 原样保留为迁移备份 | 见第 5 节自动迁移策略 |

---

## 5. 兼容与迁移策略

### 5.1 启动自动一次性迁移（fail closed）

迁移逻辑封装为独立模块（如 `hivememory.memory_library.migration`），在 `PatchouliRuntime.ensure_storage_ready()` 完成 Qdrant 就绪等待与 SQLite schema 初始化后、模型检查之前执行：

1. **幂等检查**：读取 `schema_meta['legacy_migration_done']`；若已存在，跳过迁移。
2. **新库快速路径**：若旧 Qdrant 集合不存在或点数量为 0，且旧 `archive_dir`（来自 `patchouli.lifecycle.archiver.archive_dir`）不存在或不含归档文件 → 写入 `legacy_migration_done`（`source="fresh"`）与当前模型标识 `vector_index_model`，继续启动。
3. **存量导入**：
   - 从 Qdrant 分页 `scroll` 读出全部历史点，经 `decode_memory_payload` 解码为活跃 `MemoryAtom`（`state='active'`）；
   - 若 `archive_dir` 存在，按其 `archive_index.json` 逐条读取并解码历史归档文件为休眠 `MemoryAtom`（`state='dormant'`）；
   - **历史重复副本消解**：若同一 `(owner_user_id, workspace_id, memory_id)` 同时存在于 Qdrant 与旧归档文件（旧非事务 archive 留下的中间态），按较高 `version` / 较新 `updated_at` 取胜，仍相同时保留 `active`，并输出 `WARNING` 审计日志；
   - **冲突与损坏 fail closed**：若存在无法解码的损坏记录，或两条历史 `active` 记录在同一 Workspace 内占用同一非空 alias，**立即中止并回滚事务、拒绝启动**，日志打印精确的 `workspace`、`memory_id` 与原因，绝不静默丢弃或拿空库覆盖；
   - **单事务提交与校验**：在单个 SQLite 事务内插入全部 `active` 与 `dormant` 行，核对表内行数与期望导入数完全一致后，写入 `legacy_migration_done` 与生成存量向量的模型标识 `vector_index_model = "Xenova/bge-m3"` 并提交。
4. **旧数据保留**：旧 `data/archived/` 目录**原样保留**作为只读备份，不自动删除，日志提示用户确认稳定后可自行清理。
5. **复用存量向量**：迁移事务提交后，按 SQLite 行为每个存量 `active` 点算出两个哈希，把它的 payload 改写为最小投影加两个哈希，只改 payload，不重算向量；已转为 `dormant` 的残留点由随后的后台对账删除。这一步视现有向量与当前编译文本一致，与今天的状态相同。日常库 1000 多条只是一次性的 payload 改写，不涉及嵌入计算。改写中途失败不影响已提交的迁移：没有哈希的点由后台对账按规则重算向量。

### 5.2 回滚与灾难恢复

- **迁移前失败**：SQLite 事务回滚，未修改 Qdrant 与旧归档文件，降回旧版本二进制即可直接启动。
- **迁移完成后**：存量点的 payload 已改写为最小投影，旧版本无法再读取；升级前备份 Qdrant 数据目录与旧归档目录。
- **Qdrant 损坏或切换嵌入模型**：删除 Qdrant 集合数据或更换嵌入模型后重启，后台对账从 `.hivememory/memory.db` 全量重建索引，完成前语义检索显式不可用。
- **配置兼容**：既有 `config.local.yaml` 中的 `patchouli.storage.*` 与 `patchouli.lifecycle.archiver.*` 均保持有效，升级无需用户手动改配置。

---

## 6. 实施阶段

所有阶段在同一个 PR 中依次提交，每个阶段保持测试可运行、可单独审查：

### 阶段 1：核心模型清理与配置扩展
- **做什么**：从 `MemoryAtom` 移除 `RelationLayer` 与 `relations` 字段，版本快照校验把 `relations` 移入 `_REMOVED_SNAPSHOT_FIELDS`；在 `PatchouliConfig` 新增 `record_store: RecordStoreConfig`（并在 `configs/config.yaml` 补上默认配置项）；`tests/conftest.py` 的自动隔离 fixture 纳入 `record_store.db_path` 与 `lifecycle.archiver.archive_dir`。
- **涉及模块**：`src/hivememory/core/models/memory.py`、`src/hivememory/core/models/artifact.py`、`src/hivememory/config/patchouli.py`、`configs/config.yaml`、`tests/conftest.py`。
- **单独审查点**：带 `relations` 的历史版本快照与不带它的新快照都能通过校验；确认无任何生产路径引用 `relations`。

### 阶段 2：实现 SQLite 记录系统与新存储端口
- **做什么**：定义 `MemoryRecordStoragePort` 与 `VectorIndexPort`；实现 `SQLiteMemoryRecordStore`（WAL 初始化、`schema_meta`/`memories`/`deleted_memories` 表、部分唯一 alias 索引、按 `memory_id` 的 keyset 分页、精确读写、`archive`/`revive`、`commit_merge` 与关闭 checkpoint）；实现 `QdrantVectorIndex`（最小投影与两个哈希、按哈希判定的单点写入、只取键与哈希的分页 scroll）；嵌入服务提供模型标识与维度，建集合改用服务给出的维度。
- **涉及模块**：`src/hivememory/memory_library/mid_term/ports.py`、`src/hivememory/memory_library/mid_term/sqlite_record_store.py`（新）、`src/hivememory/memory_library/mid_term/qdrant_vector_index.py`（新）、`src/hivememory/infrastructure/storage/vector_store.py`、`src/hivememory/infrastructure/embedding/`。
- **单独审查点**：记录系统所有不变量（Workspace 隔离、部分唯一 alias、单事务 archive/revive/merge、显式删除记录、UUID 游标翻页）均有独立单元测试覆盖，且不依赖 Qdrant 进程即可运行。

### 阶段 3：重构 `MidTermMemoryStore` 与 `MemoryLibrary`，退场 `LongTermMemoryStore`
- **做什么**：重构 `MidTermMemoryStore` 编排“SQLite 真相 + 锁内单条同步与对账 + `MemoryChangeEvent` 失效”，移除 `_secondary`、`recompute_vectors` 与 `delete_by_key`；`MemoryLibrary` 改用记录库状态化 `archive`/`revive`/`is_archived`，更新健康检查报告，删除 `MidTermStoragePort`、`QdrantStorageAdapter`、`LongTermMemoryStore`、`LongTermStoragePort` 与 `FileBasedStorageAdapter`；更新 `MemoryGenerationFamiliar`（`_commit_merge` 改走 `commit_merge`，删除按 `embedding_inputs_changed` 决定重算的逻辑及该函数）、`RetrievalFamiliar`（删除 `is_archived`）与 `PeriodicGarbageCollector` 调用点。
- **涉及模块**：`src/hivememory/memory_library/mid_term/store.py`、`src/hivememory/memory_library/library.py`、`src/hivememory/memory_library/adapters/mid_term.py`（删）、`src/hivememory/memory_library/adapters/long_term.py`（删）、`src/hivememory/patchouli/services/memory_generation.py`、`src/hivememory/patchouli/services/retrieval.py`、`src/hivememory/engines/lifecycle/garbage_collector.py`、`src/hivememory/engines/memory_compiler/compiler.py`。
- **单独审查点**：确认全仓无残留 `long_term`、`_secondary` 或 `recompute_vectors` 生产引用；Qdrant 离线时精确读/列表/写真相均按设计行为工作，语义检索显式报错。

### 阶段 4：自动一次性迁移、Runtime 生命周期接入与清理入口
- **做什么**：实现启动自动一次性迁移模块（含存量点的 payload 改写）；在 `PatchouliRuntime` 装配 `SQLiteMemoryRecordStore` 与 `QdrantVectorIndex`，在 `ensure_storage_ready()` 串联 Qdrant 就绪 → schema 初始化 → 一次性迁移 → 模型检查（必要时重建集合并进入“索引重建中”）；`PatchouliSystem.start()` 对外服务后启动后台对账，`stop()` 取消它并正常关闭 SQLite；在 `memory_gardening` 前对账；更新 `server/__main__.py` 的 `_delete_memory_data` 纳入 `memory.db` / `-wal` / `-shm`。合并前在日常与开发数据的副本上干跑迁移，确认不会 fail closed，并记录首次升级启动多出的耗时。
- **涉及模块**：`src/hivememory/memory_library/mid_term/migration.py`（新）、`src/hivememory/patchouli/runtime/core.py`、`src/hivememory/patchouli/system.py`、`src/hivememory/patchouli/services/lifecycle.py`、`src/hivememory/server/__main__.py`。
- **单独审查点**：覆盖迁移幂等、首次升级不重算向量、重复副本消解、损坏/冲突 fail closed、启动不等待对账、空集合与模型标识变化时后台全量重建且期间检索显式报错、`--delete-memory-data` 清理测试。

### 阶段 5：文档晋升与收尾
- **做什么**：更新第 9 节列出的全部当前事实文档，清理本计划文件及已完全解决的 [alias 后续事项 Todo](../todo/memory-alias-follow-ups.md)，运行完整测试与静态门禁。

---

## 7. 测试和验收标准

按照[测试设计规范](../governance/testing/test-design-standards.md)，每条不变量在做出判断的最低可测层验证，写入对应层的现有测试文件（必要时在 `tests/unit/memory_library/` 与 `tests/integration/patchouli/` 扩展）：

### 必须守住的核心不变量

1. **存储与索引彻底分离**（`tests/unit/memory_library/`）：
   - 精确读（ID / alias / `scroll` / `count` / 归档查询）完全不访问向量索引；向量索引离线时上述操作照常成功；
   - 语义检索由向量索引返回候选键后，从 SQLite 精确取回并复核归属与 `MemoryAccessPolicy`；索引残留已删或已休眠的键不会泄露到检索结果；向量索引离线时检索显式抛出 `StorageOfflineError`。
2. **SQLite 事务与约束不变量**（`tests/unit/memory_library/`）：
   - 同 Workspace 内活跃记忆 alias 唯一性在并发/重复写入与 `revive` 时均由数据库约束兜底并转为 `MemoryAliasConflictError`，`archive` 后该 alias 立即释放可复用；
   - `archive` 与 `revive` 在单事务内切换 `active` / `dormant` 状态与生命周期事件，不存在跨存储重复副本；
   - `commit_merge` 在单事务内同时提交保留记忆 M 更新与被吸收记忆 N 删除，不写入 `deleted_memories`，失败时两者同时回滚；
   - 显式删除在同事务写入 `deleted_memories`，未命中时不写入；
   - 跟随 `next_cursor` 翻页能不重不漏地取完 Workspace 内全部活跃记忆，游标是 UUID。
3. **派生索引对账**（`tests/unit/memory_library/`、`tests/integration/patchouli/`）：
   - 写入时 Qdrant 失败不回滚 SQLite 真相，也不向调用方报错；之后的对账（或下一次成功的单条同步）使检索恢复；
   - 同一记忆的并发提交后，Qdrant 中的点与 SQLite 的最新行一致，较早发起的同步不会覆盖较晚的状态；
   - 对账补齐缺失的点，只在向量输入变化时重算向量，只改投影时保留向量，删除记录系统中不存在或已休眠的点；
   - 启动不等待对账；清空 Qdrant 集合或嵌入模型标识变化后重启，后台对账从 SQLite 全量重建索引，完成前语义检索显式报错，完成后恢复完整检索。
4. **存量迁移与向后兼容**（`tests/unit/memory_library/`、`tests/integration/patchouli/`）：
   - 含存量 Qdrant 活跃记录与 `data/archived/` 归档记录的首次启动自动迁移至 SQLite、计数一致、旧归档目录原样保留、二次启动幂等跳过；首次升级不重算向量，存量点改写为最小投影并带两个哈希；
   - 同 ID 同时存在于两处时按版本/时间保留较新者；存在损坏记录或同 Workspace 活跃 alias 冲突时 fail closed 拒绝启动且不破坏源数据；
   - 含历史 `"relations"` 字段的 `schema_version="2.1"` 版本快照与不含它的新快照都能通过校验。
5. **跨边界与运维闭环**（`tests/integration/patchouli/`、`tests/unit/architecture/`、`tests/unit/server/`）：
   - Workspace 隔离、管理编辑、变更失效事件、合并路由、健康检查聚合与包分层约束全部保持成立；
   - `--delete-memory-data` 清理 `memory.db`、`-wal`、`-shm` 及旧归档目录。

### 验证命令

```bash
# 定向单测与集成测试
pytest tests/unit/memory_library tests/unit/core tests/unit/engines tests/unit/architecture -q
pytest tests/integration/patchouli tests/integration/workspace -q

# CI 等价后端门槛
pytest tests/unit tests/integration -v --tb=short \
  -m "not live_llm and not e2e and not slow" -n auto \
  --cov=hivememory --cov-report=term-missing --cov-fail-under=85

# 静态检查与脚本门禁
ruff check .
black --check .
uv run --no-sync mypy --warn-unused-ignores src scripts/typecheck_bus_routes.py
python scripts/status_map.py check
```

---

## 8. 风险

| 风险 | 影响 | 缓解措施 |
| :--- | :--- | :--- |
| 存量 Qdrant 数据中可能隐藏并发历史留下的同 Workspace 重复 alias 或畸形 payload | 启动自动迁移 fail closed 导致升级中断 | 错误信息精确打印冲突/损坏的 `workspace`、`memory_id` 与字段；事务回滚不碰原数据，用户可定位修复或先降级回旧版；合并前在日常与开发数据的副本上干跑迁移（日常实例 11 月 12 日以来每天全量读库的 gardening 没有留下解码失败告警，重复 alias 尚无证据排除） |
| 更换嵌入模型或清空索引后，后台对全部 `active` 记忆（日常库 1000 多条）重算向量 | 重建完成前语义检索不可用，期间 CPU 占用高 | 不阻塞启动；换模型少见，重建耗时不在本计划优化 |
| 首次迁移视存量向量与当前编译文本一致 | 若编译规则在向量生成后改过，部分向量与文本不符 | 与现状相同；换模型或清空索引重建时自然纠正 |
| 测试以默认路径写进 checkout 下开发实例的 `memory.db`，或迁移 checkout 下的真实归档 | 污染开发实例数据，测试在本机与 CI 上行为不同 | 阶段 1 把数据库路径与旧归档目录纳入 `tests/conftest.py` 的自动隔离 |
| Windows 文件句柄锁定导致 `--delete-memory-data` 或测试清理时无法删除 `.hivememory/memory.db` / `-wal` | 删除记忆数据报错或测试目录残留 | `PatchouliSystem.stop()` 与测试 fixture 显式执行 WAL checkpoint 并 `close()` 连接；桌面端执行 `--delete-memory-data` 时后端已先停止 |
| 移除 `LongTermMemoryStore`、`RelationLayer` 与 `recompute_vectors` 影响大量现有单元测试 fixture | 改动面扩大 | 阶段 1 与阶段 3 分开提交，只改真实依赖这些接口的测试，按测试设计规范删除过时契约测试，不写墓碑测试 |

---

## 9. 完成时必须更新的当前文档

- `docs/patchouli/memory-library.md`：重写中期存储与冷热状态化设计，记录 SQLite 记录系统、派生 Qdrant 索引、按当前状态的对账与按模型重建、单事务合并，移除 `LongTermMemoryStore` 与 `_secondary` 描述；
- `docs/patchouli/retrieval.md`：更新检索“向量找键 + 记录库批量精确取回”与 `is_archived` 行为；
- `docs/patchouli/lifecycle.md`：更新垃圾回收与 `archive` / `revive` 状态转移机制；
- `docs/patchouli/generation.md`：更新合并任务的单事务原子提交语义，内容提交不再判断是否重算向量；
- `docs/architecture/data-model.md`：移除 `MemoryAtom.relations` 说明，补充 SQLite 记录与派生索引分层；
- `docs/system/configuration.md`：记录 `patchouli.record_store` 与 `patchouli.lifecycle.archiver` 遗留迁移说明；
- `docs/frontend/desktop-client.md`：更新删除记忆数据涵盖的 SQLite 数据库文件说明；
- `docs/governance/reliability/durability-and-recovery.md`：更新第 1 节 `MemoryAtom`、Qdrant 索引与 `archive/revive` 的当前真相源与已解决缺口；
- 收尾同步关闭并删除已由 SQLite 唯一索引解决的 `docs/todo/memory-alias-follow-ups.md`，删除本计划并更新 `docs/plans/README.md`。

---

## 阻塞问题

没有。

---

## 实施与收尾记录

### 进度

- 阶段 1–4 已实施，按阶段分四个提交；之后另有一个提交把 `memory_library` 按记忆层改为子目录（只搬路径，不改逻辑）。
- 阶段 5（事实文档晋升、删除本计划与 alias 后续事项 Todo）在 owner 审阅之后的收尾中进行。

### 实施中对设计的细化

- `MemoryLibrary.archive` 保持按复合键的签名；`RetrievalFamiliar.is_archived` 没有调用方，直接删除；不新增查询休眠记忆列表的方法（没有消费者）。
- 已休眠的记忆被整条写回时保持休眠：记录系统的写回不改状态，状态只由归档与复活改变。
- 记忆列表与计数对来源 Agent、标签与时间范围过滤显式拒绝：管理列表从未传入这几个维度，来源 Agent 过滤只出现在检索路径，由索引预过滤承担。
- 随旧适配器删除的还有 `MemoryAtom.to_qdrant_payload` 与 `use_sparse` 参数：索引总是写入稠密向量与 BM25 文档。
- 测试：alias 唯一性的存储层用例从集成测试移入中期存储的单元测试；依赖“存量重名”（记录系统的唯一约束下不会再出现）的用例删除；“只改正文保留向量”的判断随 `embedding_inputs_changed` 迁为索引签名的单元测试。

### 验证

- `ruff check .`、`black --check .`、`mypy --warn-unused-ignores src scripts/typecheck_bus_routes.py` 通过。
- CI 等价门槛（本地另排除 `real_infra`）：3706 passed，1 skipped，覆盖率 95%。
- `real_infra`：在临时 Qdrant 1.19.2 与真实 BGE-M3 上，索引写入、检索与查重召回 8 个用例通过。
- 日常库副本上干跑迁移（复制 Qdrant 存储与旧冷归档，临时 Qdrant 加载副本）：1147 条活跃与 14 条休眠全部迁入，没有解码失败与 alias 冲突；迁移 2.84 s（含 1147 个存量点的投影改写），模型检查 0 s，随后对账 0.3 s，没有需要重算向量的点；`memory.db` 约 10 MB。
- 确定性 e2e：`tests/e2e/system/test_import_turns.py::test_http_import_turn_forms_interaction_in_patchouli` 与 `tests/e2e/system/test_chat_mtp_operations.py::test_http_chat_search_read_write_and_call_dispatches_intent_and_records_shared_citations` 失败，在改动之前的代码上同样失败，与本计划无关；其余 8 个通过。

### 搁置项

- `lifecycle.archiver.compression` 已没有读取方，为让既有覆盖配置继续合法而保留。
