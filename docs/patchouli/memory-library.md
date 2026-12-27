---
title: Patchouli MemoryLibrary
status: current
owner: patchouli
scope: storage-ownership-and-tier-transitions
code_paths:
  - src/hivememory/memory_library/
related_contracts:
  - docs/architecture/boundaries.md
  - docs/contracts/subsystem-contracts.md
related_docs:
  - docs/workspace/README.md
last_reviewed: 2026-12-27
---

# MemoryLibrary 与存储层

MemoryLibrary（书库）统一管理 Patchouli 装配的存储资源。上层选择启用哪些库，书库自己开闭馆。哪些资料归库内管护、为什么允许空馆和各层记忆独立运行，见 [ADR-0004](../architecture/decisions/0004-memory-library-custody-criteria-and-independence-contract.md)。

早期实现让感知层直接创建短期 store，让 archiver 同时知道向量库与文件系统，让 generation 又直接决定落库。这样的组件各自都能完成局部任务，却没有任何一个位置能够回答“这条记忆此刻究竟在哪一层”。MemoryLibrary 的首要价值不是减少代码，而是建立存储事实的单一所有者。

代码位于 L2 的 `hivememory.memory_library`，与 engines 同层（2026-11-09 从 Patchouli 包内下移）：存储层只依赖 core、engines 的模型与编解码和 infrastructure，engines 的查重检索、生命周期与 Artifact 构建又直接使用存储类型，放在 Patchouli 包内时这些用法都成了向上导入。所有权不随代码位置改变：只有 Patchouli runtime 构造并持有它，分层测试只允许 Patchouli 与 engines 导入它，其他子系统经 Patchouli 的公开 route 访问记忆与 Artifact。

**当前实现只有图纸库与话题库。** Patchouli 正在从零重建，[`MemoryLibrary`](../../src/hivememory/memory_library/library.py) 目前只能装配这两个库，见第 1.5 节与第 1.6 节；两项业务都没有启用时，它是一座空书库。书库由 Patchouli 的内部装配构造并持有，按启用的业务逐个添加库，同一种库只能添加一次。它启动时开馆，停止时闭馆，启动中断时同样闭馆。图纸按次读写文件，没有需要保持打开的资源。话题库在开馆时独占自己的目录、完成恢复，闭馆时释放；没有添加它时，开馆与闭馆都不接触目录、文件或外部服务（[Patchouli](./README.md#当前实现)）。**除第 1.5 节与第 1.6 节外，下文描述拆除之前的存储实现**，供重建时核对，不能当作当前实现。

## 1. 存储角色

```text
MemoryLibrary
  ├─ 短期：ShortTermMemoryStore -> JsonlShortTermStorage（每个话题一个只追加的 JSON Lines 文件）
  ├─ 中期：MidTermMemoryStore
  │    ├─ 记录系统：SQLiteMemoryRecordStore（一个 SQLite 文件，记忆的唯一真相）
  │    └─ 向量索引：QdrantVectorIndex -> QdrantMemoryStore（从记录系统派生，可随时重建）
  ├─ ArtifactStore -> FilesystemArtifactStorageAdapter（可选）
  └─ AgentProfileStore（每个 Agent Profile 一个 Markdown 文件）
```

短期与中期是两层记忆存储，记忆从短期沉淀到中期。低活跃的中期记忆不搬到别的存储，而是在记录系统中转为休眠（第 1.3 节）。ArtifactStore 与 AgentProfileStore 属于 MemoryLibrary，但不在记忆的层次之中，不参与状态转移。

### 1.1 短期：话题工作台

短期存储保存话题：每个话题是一条只追加的日志，话题上发生的事各记一条，发生时即落盘；`TopicData` 是由日志依次套用每条记录组装出来的读取值，不是存储的单位。它保存记忆生成的接入材料，可混合多个会话的交互；对话连续性由 workspace 的 ConversationSession 提供，Topic 不是 Alice 的历史源。Store 只维护存储事实与 Workspace 归属检查，话题的编排、驻留容量与池满时的退役由感知（`PerceptionFamiliar`、`TopicLifecycle` 与 `TopicMaintenance`）与 `TopicWorkingSet` 负责。日志的记录、`ShortTermMemoryStore` 的写入方法、`ShortTermStoragePort` 契约、关闭与启动时读回见[短期记忆](../architecture/short-term-memory.md#7-保存与重启)第 7 节。

### 1.2 中期：记录系统与派生索引

中期存储保存正式记忆（`MemoryAtom`），是 Retrieval、Generation 与 Lifecycle 共同依赖的当前记忆事实库。它由两部分组成：**记录系统**保存每条记忆的完整真相，**向量索引**只为语义检索服务，内容从记录系统推出。

**为什么拆开**。向量库若同时充当真相与检索索引，每个点就要存完整的原子，按 ID 与 alias 的精确读取、alias 查重、管理列表的翻页与计数都压在向量库上；向量库按无序的点 ID 翻页，alias 查询没有索引；向量与嵌入模型绑在一起，换模型就没有重建的来源；归档还要把记忆从向量库搬到另一个文件目录，搬运跨两个存储，不是事务。拆开之后，精确存取与事务由一个单文件数据库承担，向量索引成为可以随时丢弃重建的派生物：删掉索引或者换嵌入模型，重启后从记录系统重建，记忆本身不受影响。

**一个例子**。管理页面改了一条记忆的标题：

1. 记录系统在一个事务内写入新的完整原子，提交即生效，此后按 ID、alias 读取与列表都看到新标题；
2. 提交之后对这条记忆做一次单条同步：标题进入向量的编译文本，点上记下的向量输入哈希与新内容不同，于是重新计算向量、写入索引；
3. 如果这时 Qdrant 离线，同步失败只记一条告警、标记索引可能落后，编辑照常成功；Qdrant 恢复之前语义检索显式报离线，恢复之后的下一次对账把这条记忆的点补齐。

只改访问计数这类生命周期字段时，记录系统照常提交，索引不动：这些字段不在索引里。

#### 记录系统

记录系统是一个 SQLite 文件，以 WAL 模式运行。每条记忆一行，保存完整原子的 JSON、状态（活跃或休眠），以及从同一个原子提取出来的几列：alias、类型、读取策略、来源 Agent、置信度、生命力、版本与时间。提取列只服务查询与约束，写入时每次从原子重新派生，不单独修改，所以不会与原子漂移。记录按（用户、Workspace、记忆 ID）定位，与向量索引的点使用同一组键。另有两张表：库级元数据（结构版本、一次性迁移的完成标记、建当前索引所用的嵌入模型），以及显式删除记录（第 2.4 节）。

全部读写在同一个连接上、经一把锁串行执行，并放到线程中运行，不阻塞事件循环；写入以事务提交，两个事务不会交错。同步级别为 NORMAL：断电可能丢失最后几次提交，数据库本身不会损坏。

精确读取（按 ID、按 alias、列表与计数、维护遍历、是否休眠）只读记录系统，不接触向量库，Qdrant 离线时照常工作。它们只看活跃记忆。

列表按记忆 ID 的顺序翻页：每页多取一条，它的 ID 就是下一页的游标，取完时游标为空。游标就是记忆 ID，管理接口的游标参数因此仍是 UUID，跟随游标能不重不漏地取完。计数与列表使用同一组归属、可见性与业务过滤条件，都在数据库中完成，每页条数与计数不受过滤影响。列表只支持按类型、排除类型与最低置信度过滤；来源 Agent、标签与时间范围显式拒绝：管理列表从不传入它们，来源 Agent 过滤只出现在检索中，由索引承担。

Actor 读取（UUID、alias、列表与检索）独立接收归属和必填的发起者，先检查资源归属，再应用读取策略（`MemoryAccessPolicy`）。数据库的条件与索引的条件都只是预过滤，返回之前对每条原子再次校验归属与 actor 可见性；管理读取可以显式关闭 actor policy，但不能关闭归属校验。已获管理授权的内容编辑、删除、生命周期 patch 与按复合键读取只按资源归属定位，不把来源 Agent 当作授权条件，也不在 Store 内重组 `IdentityScope`。

管理编辑与归属隔离的旧版集成测试见提交 `1350ccb5` 的 `tests/integration/patchouli/test_memory_management_edit_route.py` 和 `test_memory_workspace_isolation.py`。当前模型的归属与读取策略见[记忆访问测试](../../tests/unit/core/test_memory_access.py)。

记录系统保存与读回的都是 schema `"2.1"` 的原子，其他版本读取失败。旧版本 Qdrant 点上的 payload 只在一次性迁移时经规范化解码读入（第 3.1 节）。

写入有两类。**完整提交**写入整条原子，是生成、手工编辑与合并的汇聚点；是否重算向量不由写入方判断，由提交后的同步按哈希决定（下文“派生索引”）。完整提交不改变状态：已休眠的记忆被整条写回时仍然休眠，状态只由归档与复活改变。**受限局部更新**（patch）是动态状态与资源策略的唯一持久化路径：只接受 `meta.lifecycle.*` 七个白名单字段与 `meta.access_policy` 整体替换，在一个事务内读出原子、改动、经领域校验后写回，不写版本 Artifact、不改内容时间与版本；未知路径、空 patch 或未通过领域校验的值直接拒绝。改到置信度或读取策略时同步索引（两者都在索引的投影中），其余字段不触碰索引。

记忆的读取策略在创建时确定：管理入口的手动创建可以给出 PUBLIC 或指向一个 Agent 的 PRIVATE，没有给出时为 PUBLIC；被动提取与 Agent 的写入都是 PUBLIC。创建之后策略只有一个修改入口：管理编辑经 `MemoryGenerationFamiliar` 以 `patch_payload` 替换 `meta.access_policy`（[管理页面](../frontend/management-views.md#111-可见范围)）。同一次编辑也改了内容时，先提交内容、再替换策略：内容提交写回的是编辑开始时读到的整条原子，先写的策略会被它改回旧值；两步之间没有原子保证，策略写入失败时内容已经提交。策略变更同样经下文的变更事件让读取视图失效，Mode C 修订写回前沿用当前策略（[Patchouli 生成](./generation.md#33-mode-c主动-update)）。

alias 在同一 Workspace 的活跃记忆中唯一。完整提交在写入前检查 alias 是否已被同一 Workspace 的其他活跃记忆占用，冲突时抛 `MemoryAliasConflictError`（`reason=alias_occupied`）且不产生任何写入；没有 alias 的原子不参与该约束，原子自身已持有该 alias 视为可用。以 `topic:` 开头的 alias 同样被拒绝（`reason=alias_reserved`）：这个前缀留给话题句柄，读取见到它就按话题解析（[短期记忆](../architecture/short-term-memory.md#61-拉取按句柄读话题)第 6.1 节）。这项检查在 `ensure_alias_available` 中，完整提交与 `MemoryGenerationFamiliar` 在写版本记录之前的预检调用的都是它，手动创建与编辑因此都经过它；生成的 alias 不含冒号，不受影响。检查之后、写入之前的并发竞态由数据库兜底：活跃记忆的 alias 上有部分唯一索引，两个写入者同时写同一个 alias 时，后提交的事务失败，同样以 `alias_occupied` 报告。休眠记忆不在这条约束中，归档即释放 alias，复活时撞名显式失败（第 2.3 节）；patch 的白名单不含 `index.alias`，不需要校验。按 alias 的精确读取因此至多命中一条。

#### 派生索引与对账

向量索引是 Qdrant 的一个集合，每条活跃记忆一个点，点 ID 由（用户、Workspace、记忆 ID）确定性推出。点上有稠密向量与 BM25 稀疏向量；payload 只有预过滤与定位所需的最小投影：记忆 ID、类型、归属、读取策略、来源与贡献者、置信度。正文、artifacts 与其余生命周期字段不在索引中。投影沿用原子的嵌套路径，检索的过滤条件不需要另做转换。投影之外，点上还有两个哈希：

- **向量输入哈希**：稠密与稀疏两份编译文本的哈希，只在写向量时一起写入，代表点上现有向量对应的内容；
- **投影哈希**：投影字段的哈希。

一条记忆在索引中应有的样子，完全由它在记录系统中的当前行决定。索引只按当前状态对账，不记录写入事件，也没有待同步队列：

1. 记录不存在或已休眠：点存在就删除；
2. 活跃，点不存在或向量输入哈希不同：编译文本、计算向量，整点写入；
3. 活跃，只有投影哈希不同：只覆盖投影与投影哈希，保留向量；
4. 两个哈希都相同：不动。

编译文本由标题、类型、标签与摘要组成。只改正文的修订不改变它，向量保留；改了标题、类型、标签或摘要时重算。

**单条同步**在每次写事务提交之后，对受影响的记忆做一次。所有写索引的操作都经过同一把锁，并在锁内重读记录系统的当前行，所以最后一次写进索引的总是最新状态：两个并发提交的同步无论谁先完成，较早的状态都不会覆盖较晚的。同步失败（Qdrant 离线或超时、嵌入服务失败）不回滚已提交的真相、不向调用方报错，只记一条告警并标记“索引可能落后”；取消照常传播。

**对账**先批量比较，再只修不一致的键：分页读出索引中全部点的键与两个哈希（不取向量），一次查询读出记录系统的全部活跃记忆并算出应有的哈希，在锁外比较，得出缺点的、哈希不同的与索引中多出的键，只对这些键做单条同步。比较用的是不加锁的快照，只用来挑出可能不一致的键；修正仍在锁内按当前行完成，快照过时不会写错，快照之后才变化的记忆由它自己提交后的同步处理。平时没有不一致时，对账只有几页读取与一次查询。全部成功后清除“可能落后”标记。

对账在三个时机发生，都在后台，不阻塞启动与请求：对外服务之后一次（第 3 节）；每次记忆园艺（gardening 维护任务）开始前；“可能落后”标记已置位时，下一次单条同步成功之后。对账失败与同步失败一样只记告警、保留标记，不影响启动、园艺与写入。

没有持久化的待同步记录：进程在提交与同步之间退出留下的不一致，由下次启动后的对账补齐；断电丢失了最后几次提交而索引已经写入的点，同样由它删除。

**检索**由索引按归属、读取策略与业务过滤预过滤，执行稠密、稀疏或混合检索，只返回记忆 ID 与分数；中期存储再从记录系统一次取回这些记忆的活跃版本，按原来的分数顺序，对每条重新校验归属与读取策略后返回。索引滞后残留的已删除或已休眠的键在取回时自然丢弃。索引离线时检索以存储离线错误显式失败，不以空列表伪装“没有相关记忆”。

集合按一个 segment 优化：Qdrant 缺省按 CPU 核数分 segment，每个 segment 为稠密向量、稀疏向量与 payload 各预分配 32 MB，475 条记忆在 24 核的机器上分成 8 个、占 865 MB 磁盘，一个 segment 约 160 MB；个人规模的记忆量用不上多个 segment 的并行检索。新集合按此建立，按缺省配置建立的已有集合在启动时改为一个 segment，由 Qdrant 的优化器在后台合并。

#### 嵌入模型与重建

嵌入模型不假设固定。嵌入服务给出模型标识与向量维度，集合按这个维度建立；记录系统的元数据记着建当前索引所用的模型。开馆时（第 3 节）比较两者：

- 不同：删除集合、按当前维度重建，进入“索引重建中”；
- 相同，但集合为空而记录系统中有活跃记忆（例如 Qdrant 的数据被删掉了）：同样进入“索引重建中”。

重建由后台对账完成：集合为空时，全部活跃记忆都是缺点的键，逐条计算向量写入；全部成功后登记当前模型，退出这一状态。“索引重建中”是进程内的状态：期间语义检索显式报存储离线（原因写明索引重建中），精确读取与写入照常。中途重启时登记的模型仍然不同，集合再删一次重来。集合名不参与比较：配置换了集合名只会得到一个空集合，按上面的规则重建，不触碰其他集合。查重与召回的相似度阈值按 BGE-M3 标定，换模型之后需要手工调整。

#### 变更事件

中期变更是 workspace 派生读取视图的失效入口。Runtime 向 Store 注入 `MemoryChangePublisher`；完整提交、patch、删除、归档、复活与合并每次提交尝试都在 `finally` 中内联等待发布 `patchouli.events.memory.changed`，经 PatchouliBridge 转为同名全局事件。归档发布 `delete`，复活发布 `upsert`；合并分别为保留记忆发布 `upsert`、为被吸收记忆发布 `delete`。只改 `meta.lifecycle` 动态状态的 patch 不发布：动态统计字段（访问计数、活力、置信度等）独立成 `MemoryLifecycleState` 聚合，它们的更新不使读取视图失效，缓存中的原子可能带有较旧的统计值；涉及 `meta.access_policy` 的 patch 照常发布。`MemoryChangeEvent` 只携带 `belong_to`、`memory_id` 与 `operation=upsert|patch|delete`，不携带原子正文、访问 scope 或成功标志。存储失败和删除未命中同样失效，因为异常不能证明后端未发生变更；原始存储异常继续向调用方传播。

拆除前的失效路径在 Workspace 清除原子与旧别名索引后推进失效代次。它只在进程内生效，没有补发或重放。提交 `1350ccb5` 中 `tests/unit/memory_library/mid_term/` 和 `tests/integration/patchouli/` 下的 `test_memory_change_events.py` 记录了当时的协作方式。图纸是全局文件，读取不依赖记忆缓存的失效，见[读取视图](../workspace/read-view-and-write-intents.md#11-派生缓存的键控)。

### 1.3 休眠记忆

低活跃的记忆不删除，而是在记录系统中转为休眠：完整原子留在原处，只是状态变了，同时退出向量索引。普通检索找不到它，按 ID 与 alias 的读取、列表与计数也只看活跃记忆；它不占用 alias，复活时重新进入索引。

休眠的意义不是另一份备份，而是让低活跃记忆退出检索热集合，同时保留被重新唤醒的可能。Lifecycle 决定何时休眠，MemoryLibrary 执行状态切换，两者不能互相越权。归档与复活都是记录系统内一个事务的状态切换，不跨存储搬运，因此不会留下重复副本或中间态。

### 1.4 Artifact：不可变证据旁路

ArtifactStore 不参与记忆的状态转移。它保存原始交互、外源文档、记忆创建记录和版本快照，以 `ArtifactRef` 挂到 `MemoryAtom` 上。其中 memory 版本记录是内容提交成功的**前置条件**：版本存储未启用或写入失败时，内容 create/update 明确失败，不会发布无历史的新 canonical（既有读取与 lifecycle patch 不受影响）；interaction/document 仍是可选旁路。

详细模型与一致性边界见[Artifacts 与来源追踪](./artifacts.md)。

Artifact 的 get、exists、list 与 verify 只接收 `belong_to`；ref 中的归属、索引与文件内归属必须一致。归属不能从 turn actor 或 provenance 推导，历史 actor 中的 session 字段也不影响资源寻址。

### 1.5 Agent Profile：人偶图纸

> 本节描述当前实现。

AgentProfileStore 保存 Alice 的“人偶图纸”：一个 Agent Profile 是一个 Markdown 文件，用户可以在 Agent 页编辑它，也可以直接改文件。它不是记忆：没有标签、访问策略、版本与生命力，不保留编辑历史，也不参与检索（`AGENT_PROFILE` 只作历史取值留在 `MemoryType` 中）。

**一份文件写什么。** 文件位于 `<root_dir>/<agent_id>.md`，根目录由 `patchouli.memory_library.agent_profiles.root_dir` 给出。

```markdown
---
title: 审查员
summary: 指出问题，给出修改建议
model: deepseek-chat
temperature: 0.2
enabled: true
---

严格审查，先看边界条件。
```

- 文件名就是 `agent_id`，创建后不可改。只用小写字母、数字、`_` 与 `-`，至多 60 个字符：Windows 的文件名不区分大小写，允许大写会让两个标识指向同一个文件。
- `default`、`omni_doll` 与 `system` 是保留名。前两个指向随代码提供的内置图纸，`system` 是系统自己的身份，都不能用来新建、修改或删除。
- frontmatter 只能写 `title`（用户起的名字，用于展示）、`summary`（它负责的功能）、`model`（模型注册表中的模型 id）、`temperature`、`top_p`（不写即沿用模型定义）与 `enabled`（能否用于执行）。正文是人设提示词，换行一律保存为 LF。
- 保存时间取文件的修改时间，直接改文件同样会推进它。

**每次都读文件，不设缓存。** 直接改文件与经 Agent 页保存等同，下一次读取就生效，后端不需要重启。

**写入与读取共用一套校验。** 取值不做类型转换，`temperature: "0.3"` 这类写成字符串的数字也不合格。保存之前先把要写的内容按读取的规则解析一遍，通过了才写临时文件、替换原文件，所以写成的文件一定能读回，替换失败时原文件不变。

**内容写坏了，记录仍然占用着标识。** 例如手改 `reviewer.md` 时写坏了 frontmatter：

| 操作 | 结果 |
|:---|:---|
| 列出 | 其余图纸照常列出，这一份跳过，记一条带标识与原因码的警告 |
| 读取、修改 | 报告资料不合格（`InvalidAgentProfileError`）。修改不会用默认值补上读不出的字段，那会悄悄丢掉用户写的内容 |
| 新建同名图纸 | 以已存在拒绝（`AgentProfileExistsError`），原文件逐字保留 |
| 删除 | 照常删除，不需要先能解析 |

**“没有这份图纸”与“读不出来”是两种结果。** 文件不存在、目录还没有建立，以及标识根本不合命名规则，都是没有。目录的位置是一个普通文件、权限不足或磁盘出错，则是存储故障（`StorageReadError`、`StorageWriteError`），列出时也不会把它当作空目录或跳过。目录在第一次新建时才建立。

文件名不合命名规则的 Markdown 文件不对应任何图纸，列出时直接略过。Windows 上手工放入的 `Reviewer.md` 是例外：按 `reviewer` 能打开它，所以列出时也算作 `reviewer`，否则执行端正在使用的图纸不会出现在 Agent 页。

**写入前先核对目标在不在。** 新建只写还不存在的文件，修改只替换已有的文件。核对与写入在一次同步调用内完成，同一进程里的另一次操作插不进来。其他进程或编辑器恰好在两者之间写入同名文件时，可能被覆盖：图纸是低频的手工编辑，不为此引入文件锁。

库本身不决定介质：AgentProfileStore 规定什么算占用、缺失与损坏，经端口 `AgentProfileStoragePort` 读写；`FileAgentProfileStorage` 负责文件格式与路径，由书库选定并注入。

图纸是全局的，不属于任何 Workspace，也没有可见性：agent 作为工作者进入 Workspace，能否在某个 Workspace 执行或被调用，由该 Workspace 访问登记的准入与 CALL 授权决定（[执行线程](../workspace/execution-threads.md)）。同一实例的全部用户共用这一组图纸。删除记忆数据不删除图纸文件（[桌面客户端](../frontend/desktop-client.md#6-删除记忆数据)）。

代码与测试：[`memory_library/agent_profiles/`](../../src/hivememory/memory_library/agent_profiles/)、[`tests/unit/memory_library/agent_profiles/`](../../tests/unit/memory_library/agent_profiles/)。能否用于执行的判断见[检索](./retrieval.md#24-agent-profile-解析)第 2.4 节。

### 1.6 话题库：每个话题一份完整的原文

> 本节描述当前实现。

话题库保存话题，以及每个话题收到的交互。一轮**交互**是来源方（对话或外部 harness）已经结束、内容不会再改的一轮，包括用户消息、助手的思考与回复，以及每次工具调用。**话题**把谈同一件事的交互按收下的先后排成一条时间线。

来源方交来一轮之后，可能收不到回执，于是把同一轮再交一次，中间服务也许已经重启。所以话题库首先要保证：**一轮交互一旦收下，就只属于一个话题的一个位置，重启、重交或索引损坏都不改变它。**

**保存三组事实。** 它们确定的时间不同，所以分开记录。

| 事实 | 模型 | 内容 |
|:---|:---|:---|
| 话题 | `Topic` | 标识、所属 Workspace、建立时间、标题与摘要。可以先于第一轮存在 |
| 来源方交来的一轮 | `Interaction` | 交互标识、来源会话、参与者、结局、起止时间、全部事件与附件引用（[数据模型](../architecture/data-model.md#410-话题时间线interaction-与-topicinteraction)第 4.10 节） |
| 时间线上的一轮 | `TopicInteraction` | 所在的话题、从 1 开始的位置、首次接收时间，以及完整的 `Interaction` |

位置按写成的先后分配。来源时间更早的一轮晚到时，仍然排在末尾，接收时钟回拨也不影响先后。

**怎样认出重交。** 假设交互 I 已经写成话题 A 的第 3 轮，来源方没有收到回执，又交来一次：

| 这次交来的 | 结果 |
|:---|:---|
| 内容相同，不论指定 A、指定别的话题还是要求新开话题 | 返回首次的记录：A、第 3 轮、原来的接收时间 |
| 标识相同、内容不同，哪怕只是补上原先未知的结束时间 | 拒绝（`TopicConflictError`），原记录不变 |
| 来自另一个 Workspace | 拒绝（`WorkspaceMismatchError`），错误里不带话题标识与位置 |
| 标识不同、正文相同 | 新的一轮，照常追加 |

核对先于其他一切动作，已经收下的一轮因此不会再带来一个话题。追加到指定的话题时，话题必须已经存在并且归属相符，不会顺带建立。

**话题独立建立。** 话题标识由话题库生成（UUIDv4），不从交互标识推出，建立话题不需要任何交互。新开话题写下首行就是一个零轮的空话题；建立时间、摘要与标识都不能证明谁写进过这个话题，要认定一轮属于哪里，只看时间线上实际写成的记录（[ADR-0005](../architecture/decisions/0005-resource-identity-and-lifecycle.md)）。

**原文到达之前可以先登记归属。** 例如甲在执行前就要知道往哪个话题写，乙在另一个会话先交回了整轮：

| 发生的事 | 甲的归属 | 话题 A 的时间线 |
|:---|:---|:---|
| 为甲登记，要求新开 | A（新建的空话题） | 空 |
| 乙直接交来整轮，指定 A | A | 乙第 1 轮 |
| 甲交回整轮，仍要求新开 | A | 乙第 1 轮、甲第 2 轮 |

一轮的归属按先后认定：已经写成的记录优先，其次是登记，最后才用这一次的选择。所以甲交回时不再新开，指定一个不存在的话题也不会报错，因为这次的选择根本用不到。登记不占时间线上的位置，第几轮只由写成的先后决定。整轮直接交来的一轮不需要先登记。

登记只保存在内存里，只在本次开馆期间有效，闭馆即清空，同一实例重新开馆也从空表开始。另一个 Workspace 查询、登记或交付同一交互标识时被拒绝（`WorkspaceMismatchError`），不能借这一轮改投、读回或清除登记。追加这一轮时存储出错，话题库同样记下已经确定的话题：同一次开馆内重交，即使这次要求新开，也写进它，不会再建一个空话题。

**重启之后只认写成的原文。** 新开话题之后、写成这一轮之前中断：

| 中断之后再要求新开 | 结果 |
|:---|:---|
| 同一次开馆内 | 写进先前建立的 A |
| 闭馆再开馆之后，这一轮没有写成 | 另开一个话题 B，A 作为空话题保留；明确指定 A 仍可写进 A |
| 闭馆再开馆之后，这一轮已经写成 | 认出首次的记录，不建话题 |

只登记、却一直没有交回的一轮，登记留到闭馆。话题库不补造一轮，也不删除空话题。

**每个话题一份文件，全库共用一份索引。**

```text
<root_dir>/
├── <topic_id>.jsonl    首行是建立信息，之后每轮交互一行
├── index.db            SQLite 索引
└── store.lock          目录锁
```

单独打开一份话题文件就能读到完整的话题，不需要索引。索引只用来定位：话题写到第几轮、它的文件核对到了哪个字节、某个交互标识在哪份文件的哪一行。没有索引，查重就要读遍所有话题；而索引里的每一项都能由原文推出，丢了可以重建，原文丢了则找不回来。

**先写原文，再写索引。** 一行写完并同步落盘之后，才在一个事务里提交索引，两步都完成才返回成功。索引因此只会落后于原文，不会超前。写入中断后留下的状态各有处理：

| 中断在哪里 | 文件里留下什么 | 怎样恢复 |
|:---|:---|:---|
| 一行没有写完 | 末尾有一段没有换行的半行 | 截掉。这一轮从未收下，可以重新交来 |
| 一行写完，索引没有提交 | 比索引多出完整的一行 | 补进索引，重交时返回首次的结果 |
| 话题文件已经新建，索引没有提交 | 索引里没有这份文件 | 首行完整就补进索引，成为一个空话题；不完整的文件不对应任何话题，原样留在目录。再次建立话题另起新的标识，不重写这份文件 |

写入失败以 `StorageWriteError` 报告，含义是结果不明，已经写完的原文不撤回。之后的第一次调用，或者重启后的开馆，都先把这些状态核对清楚再回答，所以不会把已经写成的一轮说成从未收下。

**开馆只比较长度。** 话题库先独占目录，第二个进程或实例打开同一目录时失败（`StorageOfflineError`）。然后列举一次目录，把每份文件的长度与索引比较，一致的不打开，有差别的只补读新增的行。所以正常重开不读取任何话题的内容。索引缺失、版本或表结构不符，或确认损坏时，从全部话题文件重建，重建完成才替换旧索引。权限不足、磁盘故障或索引被占用时照常报错，不重建：这时索引未必有问题。

**原文出了问题，只停用这一个话题。** 文件缺失、变短、有读不出的行，或者内容与索引对不上时，话题库不再交出或追加这个话题，也不改动它的文件，其他话题照常读写。查到这个话题名下的一轮时报告存储故障（`StorageReadError`，`details.reason` 给出原因），不回答“没有收下”，否则来源方会把它当作新的一轮再写一遍。

停用只记在内存里。把文件恢复原样、重新开馆，话题就恢复可用。如果决定只认现存的文件，可以在闭馆后移除 `index.db`，但丢失的那些轮次从此无法认出重交。

两份文件都声称收下同一轮时，索引里已有归属就保留原归属，停用另一份；索引也无法判断时两份都停用，不按先读到哪一份来选。

**归属写在话题上。** 所有 Workspace 共用一座话题库，话题标识与交互标识在全库唯一，交互经所在的话题继承归属。交付内容、比较重交或追加之前都先核对归属（[身份与授权](../workspace/identity-and-authorization.md#51-workspace-owned-资源)）。

**修改时要守住的规则：**

- 模型的字段、枚举与校验规则共同决定保存格式。只收紧一条校验，也可能让已经保存的行读不回来，话题因此停用。破坏性变更要提升行里的 `format_version`；目前没有多版本兼容，遇到未知版本就停用该话题。
- 一次操作从查重到写成都在同一次同步调用里完成，中间不能加入等待点。两次并发交来同一轮只写一次，靠的就是这一点，没有另外加锁。追加时不再查第二遍重，用的就是同一次调用里刚取得的查重结果、末位与偏移。
- 新增的读写路径要先完成恢复再回答。先查已经写成的记录，再看登记：上次的原文可能已经写成、只是索引没有提交，先看登记会遮住这个事实。
- 建立话题只新建文件，遇到同名文件时报告写入失败，不覆盖也不接管。

**已知限制：**

- 读写、补读与重建索引都是同步的，期间占着事件循环。重建要读完全部话题文件，历史很长时会延长启动。
- 开馆期间由别的程序改写话题文件不受支持。追加时发现文件变长，会拒绝这一次写入并把多出的行核对进索引，之后可以重交。长度不变的替换要到读取那一行，或本次开馆后第一次追加时才会发现；没有读到的中间行，以及标识、位置与接收时间都没变的正文改动，发现不了。
- 没有验证过真实断电。开馆比较的是目录列出的文件长度，断电后 Windows 的目录项若落后于文件，漏掉的行要到再次向这个话题追加时才会发现。
- 附件引用只证明当时交付过哪些附件，附件 Store 重启之后不能凭它取得内容。
- 文本里如果有拆成两半、各占一个字符的代理对，写进 JSON 会合成一个字符，这样的一轮以 `ValueError` 拒绝，不记登记。它若要求新开话题，每重试一次都会留下一个空话题。目前没有发现会产生这种文本的来源。
- 首行没有写完的话题文件一直留在目录里，每次开馆都会把它列为有变化、再读一遍。
- 没有删除、改名或按范围读取的操作。

**一个具体的话题库。** `TopicStore` 同时负责归属、重交与追加顺序，以及文件、恢复与停用，没有存储端口；更换存储介质时要改写这个类。`TopicIndex` 封装 SQLite，一行的编解码单独放在 `records.py`。对外的操作是建题 `create_topic`、取题 `get_topic`、查归属 `topic_of`、读一轮 `get_interaction`、登记 `register_interaction` 与追加 `append_interaction`。接收整轮的使魔只用追加；提前登记由使魔的 `determine_topic` 提供，目前只在 Patchouli 内部使用，没有挂载路由（[Patchouli](./README.md#接收一轮交互)）。

代码与测试：[`memory_library/topics/`](../../src/hivememory/memory_library/topics/)、[`tests/unit/memory_library/topics/`](../../tests/unit/memory_library/topics/)。

## 2. 状态转移

### 2.1 短期到中期

短期 blocks 不由 MemoryLibrary 直接“升级”。Perception 冻结话题的全部交互记录与折叠记录，形成沉淀材料 `TopicSettleMaterial`，Generation 从中提取记忆并查重，MemoryGenerationFamiliar 在提交边界（一次取时）分配版本与内容时间、挂载版本 artifacts 后再写入中期存储；内容相同的重复更新不创建新版本，只经 patch 推进访问统计。

```text
TopicData 读取值
  -> TopicSettleMaterial
  -> GenerationRequest
  -> GenerationOutcome（CREATE；与已有记忆内容一致时为 TOUCH）
  -> artifact side effects, including promoted external sources when present
  -> MidTermMemoryStore.upsert(MemoryAtom) / patch_payload（TOUCH）
```

这种设计保留了一个重要区分：话题的沉淀只是提供候选材料，不等于每组 blocks 必然产生正式记忆。

查重判为相似时，草稿先作为独立记忆写入中期存储，之后由合并任务把它并入命中的记忆（[记忆生成](./generation.md#41-合并任务)）。对中期存储而言，合并是记录系统中的一个事务：删除被吸收记忆 N、写回保留记忆 M 的新版本，两者同时生效或同时不变；N 已经不存在时事务失败，M 也不写回。合并删除 N 不留删除记录：N 的内容已经并入 M，不是用户否定了它。提交之后依次同步两者的索引，并分别发布变更事件，读取视图分别失效 M 与 N。

### 2.2 活跃到休眠：archive

Lifecycle 的 garbage collector 只筛选候选并调用 `MemoryLibrary.archive()`，不直接操作存储。归档在记录系统的一个事务内确认目标存在且活跃（不存在或已休眠时抛出 `ValueError`），在原子上追加 `ARCHIVED` 生命周期事件，把状态切为休眠并记下归档时间；提交之后同步索引删除它的点，并发布 `delete` 变更事件。garbage collector 以 `MemoryLibrary.is_archived()` 跳过已经休眠的记忆。

### 2.3 休眠到活跃：revive

复活在一个事务内确认目标存在且休眠，追加 `REVIVED` 事件，把状态切回活跃、清除归档时间。它的 alias 若已被另一条活跃记忆占用，唯一约束让事务失败并以 `MemoryAliasConflictError`（`alias_occupied`）报告，记忆保持休眠。提交之后同步写入它的点（计算向量），并发布 `upsert` 变更事件。

Revive 当前由 Patchouli local route 暴露给内部用例。它是显式状态转移，不是普通 Retrieval 的自动 cache miss 行为；搜索不到某条记忆时，系统不会自动扫描休眠记忆并复活。

### 2.4 显式删除

管理删除命中一条活跃记忆时，在同一个事务内删除它并写一条删除记录：所属 Workspace、记忆 ID、alias、标题、摘要、类型、删除时间与来源（`manual`）。未命中时什么都不写。合并吸收与归档都不是删除，不写删除记录。删除记录目前只写入、没有读取方；保留它是因为删除之后，“用户明确删掉过什么”无法再从别处还原。

## 3. 开馆、闭馆与盘点

书库自己装配各层存储：Runtime 只给出几个路径（话题目录、记录系统的数据库、旧版本的冷归档目录、Agent Profile 目录）、可选的 Artifact 仓库与共享的 Qdrant 存储，Runtime 同时用后者管理嵌入模型的加载与卸载。各层存储按层注入给使用它的引擎与服务，书库不逐个转发它们的读写；书库承担的是整体才有的职责：装配、开馆与闭馆、盘点索引、跨层的状态转移与健康汇总。

**开馆**在 Patchouli 启动时、对外服务之前进行，只做与记忆条数无关的工作（一次性存量迁移除外）：

1. 等 Qdrant 就绪：超时不可达时启动失败，后面的步骤因此不会把“连不上”误判为“没有存量数据”或“集合为空”；
2. 打开记录系统，建立缺少的表；
3. 一次性迁移旧存储中的记忆（第 3.1 节），已经迁移过时跳过；
4. 检查索引与嵌入模型是否一致（第 1.2 节）。

迁移必须在模型检查之前：第一次开馆时记录系统还没有登记模型，先检查会把存量向量所在的集合当成别的模型建的而删掉重建。

**盘点**就是索引对账（第 1.2 节）。Patchouli 对外服务之后以后台任务对账一次，停止时取消它；记忆园艺开始前也对账一次。

**闭馆**在生成队列停止之后进行，此后不再有写入：合并 WAL、关闭数据库连接，数据库文件随之可以删除或复制。

### 3.1 一次性存量迁移

旧版本以 Qdrant 点上的完整 payload 为活跃记忆的真相，以冷归档目录保存休眠记忆。新版本第一次开馆时，记录系统中没有迁移完成的标记，于是：

- Qdrant 中没有点、冷归档也没有记忆时（新装），直接写下完成标记并登记当前嵌入模型；
- 否则分页读出 Qdrant 的全部点，解码为活跃记忆；按冷归档的索引文件读出全部归档记忆，解码为休眠记忆。同一条记忆同时在两处（旧的非事务归档留下的中间态）时，保留版本更高、内容更新的一份，仍然相同时保留活跃的一份，并记一条告警；
- 任何一条记录无法解码，或同一 Workspace 内两条活跃记忆占用同一个 alias 时，迁移失败、拒绝启动：事务回滚，Qdrant 与冷归档都不动，错误写明来源、Workspace、记忆 ID 与原因。不静默丢弃，也不拿空库覆盖；
- 全部记录在一个事务内写入，核对行数与期望一致后写下完成标记，并登记存量向量来自 BGE-M3；
- 提交之后，把每个存量点的 payload 改写为最小投影与两个哈希，向量原样保留。存量向量就是当前编译文本的向量，与迁移前的状态相同，所以首次升级不计算任何向量，迁移的耗时只与读写 payload 有关。改写中途失败只记告警，不影响已提交的迁移：没有哈希的点在对账中被当作不一致，按规则重算向量；转为休眠的残留点同样由对账删除。

冷归档目录原样保留，不自动删除。迁移之后存量点的 payload 已经改写，旧版本不能再读取它们；升级前应备份 Qdrant 的数据目录。

## 4. 健康语义

`MemoryLibrary.check_storage_health()` 聚合四类组件（AgentProfileStore 是本地目录，不参与健康检查）：

- 短期话题日志、记录系统（能执行一次探活查询）与向量索引（Qdrant 集合与连接）是必需组件；
- artifact store 可选，关闭时报告 `healthy=true, required=false, detail=disabled`；
- 聚合 `healthy` 只要求所有必需组件健康。

Patchouli 的 `RUNTIME_STORAGE_HEALTH` 使用该聚合结果。任务进程在 PREPARE 经 root API 读取这一结果（公开路由 `patchouli.public.storage.available`）；Qdrant 不可用时，任务进程在交给 Alice 的提示词中加入离线提示，使 Alice 避免继续发出依赖记忆存储的操作。健康检查是降级信号，不是索引与记录系统一致的证明。

Qdrant 的 SDK 与连接错误在实际 I/O 处转换为中立的离线、读取失败或写入失败，并保留 cause 与操作上下文；程序缺陷不转换成离线。写入失败不承诺尚未产生副作用；readiness 只对明确离线按既有策略等待，不吞掉程序错误。错误出口与类型归属见[错误模型](../contracts/error-model.md#45-memory-输入校验与存储错误)。

## 5. 配置所有权

当前配置位于 `PatchouliConfig`：

- `storage`：Qdrant 地址、集合名、部署与启动参数；向量维度由嵌入模型决定；
- `record_store.db_path`：记录系统的数据库文件，默认 `.hivememory/memory.db`，相对路径按工作目录（数据根）解析；
- `perception.topic_dir`：短期话题日志所在的目录，默认 `.hivememory/topics`，相对路径按工作目录（数据根）解析；`perception.max_resident_topics`：每个 Workspace 同时驻留的话题数上限；
- `lifecycle.archiver.archive_dir`：旧版本冷归档的目录，只在一次性迁移时读取；`compression` 已没有读取方，为让既有配置继续合法而保留；
- `artifacts`：artifact 根目录、摘要内联长度和各 builder 开关；**memory 版本记录组件关闭时内容 create/update 会失败**（Runtime 装配处输出启动诊断，既有读取与 lifecycle 更新不受影响）；
- `memory_library.agent_profiles.root_dir`：Agent Profile 文件的根目录，默认 `.hivememory/agent_profiles`，相对路径按工作目录（数据根）解析（第 1.5 节）；
- `memory_library.topics.root_dir`：话题库的目录，默认 `.hivememory/memory_library/topics`，同样相对数据根（第 1.6 节）。它避开了旧话题日志的目录 `.hivememory/topics`，两者的格式不同。

最后两项是当前配置，其余属于拆除之前的实现。

Runtime 经书库的装配函数构造唯一的书库。Engine、Familiar 和应用服务不能自行重新读取配置并创建另一套 store，否则会破坏“同一进程只有一个 MemoryLibrary 状态图”的前提；记录系统只有一个连接，第二套 store 还会让两把锁各管各的写入。

## 6. 必须守住的规则

- 记录系统是中期记忆的唯一真相。写入只经中期存储，不直接写记录系统，也不直接写向量索引：绕过它就绕过了提交后的同步与变更事件。
- 索引的内容只由记录系统的当前行推出。写索引只经同步，同步在锁内重读当前行；新增写入路径时照此调用，不要按调用方手里的原子写索引。并发提交后索引与最新行一致，由中期存储的单元测试守护。
- 索引失败不得让已提交的写入报错，也不得回滚它；检索在索引离线或重建中时显式失败，不返回空结果。
- 开馆顺序是就绪、打开记录系统、迁移、检查模型；对账在对外服务之后的后台执行，开馆不做与记忆条数成正比的工作（一次性迁移除外）。迁移先于模型检查由书库的单元测试守护。
- 归档、复活、合并与显式删除各是记录系统内的一个事务；新的跨记忆状态转移也应在一个事务内完成，而不是几次顺序提交。

## 7. 当前限制与一致性边界

- 短期话题的日志不 fsync，断电可能丢失最后几行；日志只增长，话题退役后整个删除，不压缩、不重写；写日志是同步写，占着事件循环；
- 记录系统的提交与索引的同步之间没有原子保证：两者之间检索可能看到旧的向量，或者找不到刚写入的记忆，直到同步或对账完成；
- 换嵌入模型或索引被清空之后，重建期间语义检索不可用，重建要为全部活跃记忆计算向量；
- 记录系统的同步级别为 NORMAL，断电可能丢失最后几次提交；
- canonical 变更事件只支持进程内内联失效，没有 durable outbox、未送达重试或跨重启 replay；
- 休眠记忆不会被普通 Retrieval 自动召回，revive 需要显式触发；
- 健康检查验证可访问性，不扫描索引与记录系统的差异，也不扫描悬空 ArtifactRef；差异由对账补齐；
- 版本记录与内容提交不在一个事务中：版本记录写成而内容提交失败时，版本记录作为孤立 Artifact 留下。

## 8. 参考

当前实现见[开闭馆与装配](../../tests/unit/memory_library/test_library.py)、[图纸库](../../tests/integration/patchouli/test_agent_profiles.py)和[话题库](../../tests/integration/patchouli/test_topics.py)测试。下表与后面的测试路径按重建前的提交 `1350ccb5` 查阅。

| 概念 | 代码 |
| :--- | :--- |
| 书库、装配函数、开馆 / 闭馆 / 盘点 | `MemoryLibrary`、`build_memory_library`、`open` / `close` / `reconcile_index`（`memory_library/library.py`） |
| 中期存储（同步、对账、索引重建中） | `MidTermMemoryStore`（`memory_library/mid_term/store.py`） |
| 记录系统 | `MemoryRecordStoragePort`、`SQLiteMemoryRecordStore`（`mid_term/ports.py`、`mid_term/sqlite_record_store.py`） |
| 向量索引、两个哈希 | `VectorIndexPort`、`QdrantVectorIndex`、`IndexSignature`（`mid_term/qdrant_vector_index.py`） |
| Qdrant 原语（集合、编码、点的读写） | `QdrantMemoryStore`（`infrastructure/storage/vector_store.py`） |
| 一次性存量迁移 | `migrate_legacy_memories`（`mid_term/migration.py`） |
| 记录系统的表 | `memories`（含活跃 alias 的部分唯一索引）、`schema_meta`（`schema_version`、`legacy_migration_done`、`vector_index_model`）、`deleted_memories` |
| 索引重建中的检索错误 | `StorageOfflineError`，`details.reason=vector_index_rebuilding` |
| 同步与对账失败的日志原因码 | `vector_index_sync_failed`、`vector_index_reconcile_failed`、`legacy_point_rewrite_failed` |

旧版测试位于 `tests/unit/memory_library/` 下的 `test_memory_library.py` 和 `mid_term/` 目录，覆盖开馆顺序、健康汇总、记录系统、向量索引和存量迁移。真实 Qdrant 的验证见当时的 `tests/integration/patchouli/test_qdrant_real_infra_local_mutation.py`。
