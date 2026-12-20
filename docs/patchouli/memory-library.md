---
title: Patchouli MemoryLibrary
status: current
owner: patchouli
scope: storage-ownership-and-tier-transitions
code_paths:
  - src/hivememory/memory_library/
  - src/hivememory/infrastructure/storage/
  - src/hivememory/memory_library/agent_profiles.py
related_contracts:
  - docs/architecture/boundaries.md
  - docs/contracts/subsystem-contracts.md
related_docs:
  - docs/workspace/README.md
last_reviewed: 2026-12-19
---

# MemoryLibrary 与存储层

MemoryLibrary（书库）是 Patchouli 对记忆存储所有权的工程表达。它不是一个对所有后端都透明的万能 Repository，也不负责决定何时生成记忆；它把中期记忆（活跃的与休眠的）、artifact 旁路与 Agent Profile 文件放在同一个组合边界内，确保跨层状态转移只有一个编排者，并负责自己的装配、开馆与闭馆。

早期实现让感知层直接创建短期 store，让 archiver 同时知道向量库与文件系统，让 generation 又直接决定落库。这样的组件各自都能完成局部任务，却没有任何一个位置能够回答“这条记忆此刻究竟在哪一层”。MemoryLibrary 的首要价值不是减少代码，而是建立存储事实的单一所有者。

代码位于 L2 的 `hivememory.memory_library`，与 engines 同层（2026-11-09 从 Patchouli 包内下移）：存储层只依赖 core、engines 的模型与编解码和 infrastructure，engines 的查重检索、生命周期与 Artifact 构建又直接使用存储类型，放在 Patchouli 包内时这些用法都成了向上导入。所有权不随代码位置改变：只有 Patchouli runtime 构造并持有它，分层测试只允许 Patchouli 与 engines 导入它，其他子系统经 Patchouli 的公开 route 访问记忆与 Artifact。

## 1. 存储角色

```text
MemoryLibrary
  ├─ 中期：MidTermMemoryStore
  │    ├─ 记录系统：SQLiteMemoryRecordStore（一个 SQLite 文件，记忆的唯一真相）
  │    └─ 向量索引：QdrantVectorIndex -> QdrantMemoryStore（从记录系统派生，可随时重建）
  ├─ ArtifactStore -> FilesystemArtifactStorageAdapter（可选）
  └─ AgentProfileStore（每个 Agent Profile 一个 Markdown 文件）
```

短期与中期是两层记忆存储，记忆从短期沉淀到中期（第 2.1 节）。低活跃的中期记忆不搬到别的存储，而是在记录系统中转为休眠（第 1.3 节）。ArtifactStore 与 AgentProfileStore 属于 MemoryLibrary，但不在记忆的层次之中，不参与状态转移。存储层的包中另有短期库（第 1.1 节）与话题时间线存储（第 1.6 节），两者都不在书库之中：话题时间线由 Patchouli 运行时的话题线程按 Workspace 打开，短期库在启用短期记忆时由 Patchouli 的短期运行时打开与关闭。

开发线上的版本不调用书库的装配：不开馆、不闭馆、不对账，中期记忆的读写与检索都不可用（[Patchouli](./README.md)）。运行时为 Profile 的解析与管理直接持有一份 AgentProfileStore，读写的是同一个目录（第 1.5 节）。

### 1.1 短期：进展条目

短期库保存话题的进展：每条进展写一段连续整轮上话题的变化，并指回这段原文。交互原文不在这里，由话题时间线保存（第 1.6 节）；短期库只保存对这段工作的判断与指向原文的依据，原文随时可以按位置回读核对。

**以一条进展为存储单位**。评测 A 的第 2 条写到第 8 轮，记着“两组实验初步显示提升”；第 3 条覆盖第 9～13 轮，写下“发现两组实验读了旧缓存，需要重跑”。第 3 条追加之后第 2 条原样保留，读者仍能核对当时为什么那样判断。第 14 轮即使已经到达，也只在话题时间线上，短期库不为它预写待办。

每条进展以 Workspace、话题与编号共同定位，不另分配标识；同一话题标识在不同 Workspace 下各有一份进展，每次存取都显式给出 Workspace 归属。一条记着编号、正文、写成时间、覆盖的首末位置、首末两轮的交互标识与末轮最后一个事件的原始序号：位置用于直接回读，交互标识与事件序号用于核对回读的两端。

**接续**。同一话题的条目从 1 起连续编号，覆盖的范围首尾相接：首条的编号与起始位置都是 1，此后每条的编号比末条大 1，起始位置紧接末条的末轮。追加在同一个写事务中核对已存的末条，任一条件不满足就以冲突拒绝并带回末条的末轮位置，已存条目不变；两个写作者从同一个末端开始时至多一个写成。所以末条的末轮就是这个话题整理到的位置，不需要另存进度、候选或待办。正文去除首尾空白后为空、材料混有别的话题或位置不连续时同样拒绝。

**按话题取末轮**。感知一次要知道几个话题各整理到了哪一轮（[感知](./perception.md#4-发现新增交互与划出进展范围)第 4 节）：Store 一次取出这些话题末条的末轮，只读这一列、不加载正文，没有条目的话题为 0。条目首尾相接、编号与末轮一同递增，所以最大的末轮就是末条的末轮，不另建进度表。

**失败语义与介质**。短期库分为存储端口、介质实现与 Store 三层，换介质时编号、范围、冲突与失败语义不变：打不开时报告为存储离线错误，不改动已有的数据；读取失败报告为存储读取错误，不当作没有进展；写入结果不明时报告为存储写入错误，这时条目可能已经写下，Store 按原编号回读核对，读到的正是这一条就算写成，没有这一条就报告写入失败，已是另一条就报告冲突。关闭在没有打开时直接返回，可以重复调用。

首个介质是 SQLite：一个文件（缺省 `.hivememory/short_term.db`，与中期记录库分开），唯一的业务表以（所有者、Workspace、话题、编号）为主键，没有条目的话题不建行。读写经 `asyncio.to_thread` 在一把线程锁内、同一个连接上执行，关库同样持锁，等已经交给线程的读写结束再释放连接。

**恢复**。进展记录的是写成时的判断，不能从原文重新生成，所以短期库应单独备份；重建话题索引不触碰它，它出错时也不清空重写。分别恢复短期库与话题时间线之后，接续时按上一条的末轮核对原文（[短期记忆](../architecture/short-term-memory.md#43-写进展记录)第 4.3 节）。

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

管理编辑 PRIVATE 记忆的真实公开/本地路由与存储协作见[编辑路由集成测试](../../tests/integration/patchouli/test_memory_management_edit_route.py)；归属和 actor 可见性回归见[Workspace 隔离集成测试](../../tests/integration/patchouli/test_memory_workspace_isolation.py)。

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

workspace 订阅者先清除原子与旧 alias 索引，再清除来源于该 UUID 的 Profile 派生项，最后推进 Workspace 失效代次；不做回填或外部调用。发布与订阅错误不把存储结果改写为失败，但也没有未送达重试或 replay。它是当前进程内的保守失效协作，不是持久化成功通知、任务完成确认或跨介质事务。失败、内联等待与 bridge 生命周期由[Store 单元测试](../../tests/unit/memory_library/mid_term/test_memory_change_events.py)和[事件集成测试](../../tests/integration/patchouli/test_memory_change_events.py)验证；读取代次与授权边界见[Workspace](../workspace/README.md)。

### 1.3 休眠记忆

低活跃的记忆不删除，而是在记录系统中转为休眠：完整原子留在原处，只是状态变了，同时退出向量索引。普通检索找不到它，按 ID 与 alias 的读取、列表与计数也只看活跃记忆；它不占用 alias，复活时重新进入索引。

休眠的意义不是另一份备份，而是让低活跃记忆退出检索热集合，同时保留被重新唤醒的可能。Lifecycle 决定何时休眠，MemoryLibrary 执行状态切换，两者不能互相越权。归档与复活都是记录系统内一个事务的状态切换，不跨存储搬运，因此不会留下重复副本或中间态。

### 1.4 Artifact：不可变证据旁路

ArtifactStore 不参与记忆的状态转移。它保存原始交互、外源文档、记忆创建记录和版本快照，以 `ArtifactRef` 挂到 `MemoryAtom` 上。其中 memory 版本记录是内容提交成功的**前置条件**：版本存储未启用或写入失败时，内容 create/update 明确失败，不会发布无历史的新 canonical（既有读取与 lifecycle patch 不受影响）；interaction/document 仍是可选旁路。

详细模型与一致性边界见[Artifacts 与来源追踪](./artifacts.md)。

Artifact 的 get、exists、list 与 verify 只接收 `belong_to`；ref 中的归属、索引与文件内归属必须一致。归属不能从 turn actor 或 provenance 推导，历史 actor 中的 session 字段也不影响资源寻址。

### 1.5 Agent Profile：人偶图纸

AgentProfileStore 保存 Alice 的“人偶图纸”：一个 Agent Profile 一个 Markdown 文件，位于 `<agent_profiles.root_dir>/<agent_id>.md`。文件名就是 `agent_id`，只用小写字母、数字、`_` 与 `-`（至多 60 个字符；Windows 文件名不分大小写，大小写不同的两个 id 会指向同一个文件），不能是内置的 `default`、`omni_doll` 与保留的 `system`；创建后不可改。frontmatter 只有 `title`（用户给它起的名字，用于展示）、`summary`（它负责的功能）、`model`（模型注册表中的模型 id）、`temperature`、`top_p`（为空时沿用模型定义）与 `enabled`；正文是人设提示词。没有标签、访问策略、版本与生命力，也不保留编辑历史：Profile 不是记忆原子，不经过 `MemoryGenerationFamiliar`，Profile 曾是中期记忆时写下的版本 Artifact 原样保留（`AGENT_PROFILE` 因此只作历史取值留在 `MemoryType` 中）。

读取与列出每次都直接读目录，不设缓存：直接改动文件与经 Agent 页保存等同，下一次读取就生效，后端不需要重启。写入与读取共用同一套校验：保存先按读取的规则校验，再写临时文件、替换原文件，替换失败时原文件不变；读取时不合格的文件（文件名、frontmatter 字段或取值不合法）在列出时跳过并记一条带原因码的日志，按 `agent_id` 读取时以 `InvalidAgentProfileError` 失败，解析为可执行的 Profile 时转为 `invalid_config`（[检索](./retrieval.md#24-agent-profile-解析)第 2.4 节）。取值按严格模式校验，`temperature: "0.3"` 这类字符串数字也被拒绝。保存时间取文件的修改时间。

Profile 是全局的，不属于任何 Workspace，也没有可见性：agent 作为工作者进入 Workspace，能否在某个 Workspace 执行或被调用，由该 Workspace 访问登记的准入与 CALL 授权决定（[执行线程](../workspace/execution-threads.md)）。同一实例的全部用户共用这一组 Profile。删除记忆数据不删除 Profile 文件（[桌面客户端](../frontend/desktop-client.md#6-删除记忆数据)）。管理（新建、编辑、删除、列出）由 Patchouli 的 `AgentProfileManagementService` 直接读写本 Store；新建遇到同名文件时以 `AgentProfileExistsError` 拒绝，不覆盖。

### 1.6 话题时间线：独立保存的交互原文

话题时间线存储不由书库装配：Patchouli 的话题运行时在它的话题线程上按 Workspace 打开它（其他使魔与控制面只经局部总线请求话题能力，不直接打开话题库），任务进程与 Import Bus 交回的每一轮都写进这里，交互归属的确认、话题池与命名见[话题系统](./README.md#34-话题时间线上的交互归属与话题池)。开发者用的回放工具也在隔离目录中打开它（[回查话题时间线](../help/topic-timeline-replay.md)）。它回答两件事：一轮交互归入了哪个话题、排在第几轮，以及当时收下的原话是什么。即使从未写过进展、从未生成过记忆，也能按话题和位置读回，并在重启、写入中断或索引损坏之后得到相同的结果。

**为什么单独保存**。旧版本的短期存储把交互与进展、折叠、沉淀位置记在同一条话题日志里，追加一轮也要组装包含这些状态的完整读取值。要单独核对某一轮的归属与原话，需要一份只记话题、交互与它们的顺序，可以独立打开、独立重建的存储。

**基本概念**。

- **话题**：有稳定的标识、所属的 Workspace、建立时间，以及可以更新的标题与摘要。话题可以在第一轮交互之前建立，没有交互的空话题同样合法：一轮还在执行时，写入就可能需要指向一个已经存在的话题。建立时标题是“新建话题”，摘要是发起讨论的用户请求压成一行后的节选；正式的标题与摘要之后作为一组更新，不改变话题的身份、建立时间与交互。
- **交互**：一轮已经封口的完整交互，包括稳定的交互标识（重交时沿用）、来源会话、参与者、使用的模型、来源记录的开始与结束时间（各自可以未知，不拿接收时间填补）、结局、按序号排列的事件，以及实际交付的附件引用。事件是唯一的正文。一轮可以由后台唤醒引发，不要求以用户消息开头，事件序号保留来源的起点与间隔。封口之后整轮不可变；附件只保存当时交付的引用，引用的有效期不因写进时间线而延长。
- **时间线位置**：话题第一次收下一轮时为它确定的三项，即所在的话题、话题内从 1 起的位置与首次接收时间。它们不属于交互本身，各话题分别计数；之后的重交不改变它们，来源时间也不影响位置。

**一个例子**。同一 Workspace 中有 X、Y 两个话题。会话甲交付 I₁ 到 X、I₂ 到 Y，会话乙交付 I₃ 到 X，甲再交付 I₄ 到 X：I₁、I₃、I₄ 依次是 X 的第 1～3 轮，I₂ 是 Y 的第 1 轮。乙没有收到回执，再次交付 I₃，这次指定了 Y：存储按交互标识找到已经收下的 I₃，内容相同，于是返回 X 的第 2 轮与第一次的接收时间，不再追加。之后有人只补上 I₃ 原先未知的结束时间再交一次：同一标识下内容不同，报告冲突，读回的仍是第一次的记录。读取 X 的第 2～3 轮，得到 I₃ 与 I₄，来源会话分别是乙和甲。

**两份文件**。每个 Workspace 一份话题库，各占一个目录（怎样分库见后文“按 Workspace 分库”）。目录中有两份文件：

- **原始记录**：一份只追加的 JSON Lines 文件，是唯一的事实来源。建立话题、追加交互与更新元信息各写一行：一个 UTF-8 JSON 对象，以一个换行结束，带原文的格式版本与记录种类，正文中的换行转义在行内。不同话题的记录交错出现，交互的那一行同时写着它的时间线位置；话题内的位置不是文件行号，重建时也不按来源时间重排。读取方式改变时调整索引与解析，不改写已有的行。
- **索引**：一个 SQLite 数据库，由原始记录派生，删掉也能从原始记录完整重建。话题行记着建立记录在文件中的位置、建立时间、当前的标题和摘要，以及是否写过元信息更新（命名据此判断话题是否已经命名过）；交互行记着交互标识、话题、位置、首次接收时间、这一轮原文的估算 token 数，以及这一行在文件中的起始字节与长度，交互标识与（话题，位置）各自唯一。估算在加入这一行时算一次，正常追加、补读尾部与重建都经过这里，三者得到同样的值：消息与思考取正文，工具调用取动词或工具名、目标与紧凑的 JSON 参数，再加完整的工具结果，不经过生成材料的渲染，因此不随工具结果的展示上限、提示词或模型变化。估算规则或估算器的结果改变时，要提升索引的格式版本，让旧索引从原文重建，而不是用零值填补。交互行另按起始字节建有一个辅助索引，用来找出最后追加的一轮和某一轮之后追加的交互；它只加快查找，缺少时结果不变，因此不参与判断索引能否接着使用，较早建立的索引没有它，从原始记录重建时自然带上。索引进度记着已经连续索引到文件的哪个字节，以及判断它还能否接着使用的几项核对值。正文只在原始记录中：读取 X 的第 2～3 轮时，按这两行各自的位置去文件里读，不读中间其他话题的内容。索引中另有一张近期话题表，按访问先后保存话题池中的话题标识，供重启后接着使用；它不来自原始记录，索引从原始记录重建时随之清空，它的读写也不参与判断索引能否接着使用，写不进时不影响原文。

**写入与确认**。建立、追加与更新元信息都依次完成三步，每步成功才进行下一步：向原始文件追加完整的一行并同步落盘；在同一个数据库事务中写入索引项与新的进度；事务提交之后才向调用方确认。原始记录同步落盘之后，即使索引没有更新，这条记录仍然有效。任何一步失败，都报告失败的是哪一步、记录是否可能已经写成，存储在下一次读写之前先恢复索引；调用方以原来的标识重试即可核对。例如同步落盘失败的一轮，恢复后重交得到第一次的位置与接收时间，文件中只有这一行。

追加时先按交互标识核对：已经收下且内容一致时返回原来的结果，并说明这次没有新增，首次写成时则说明新增了一轮，调用方据此区分首次写成与原样重交；内容有任何不同（包括只补上原先未知的时间或模型）时报告冲突，保留首次的记录；标识不同的两轮即使原话相同也分别保存。只有首次交付才要求目标话题存在，追加从不隐式建立话题。重复建立一个话题时，核对建立记录中的初始标题与摘要，一致就返回当前的话题，不重置后来的命名。更新元信息时带上调用方上次读到的标题与摘要，只在它们仍是当前值时成组写入；过期的更新报告冲突，以免旧请求的重试覆盖后来的命名。当前值已经等于新值时直接成功。

同一目录同一时间只能由一个存储实例打开，已被占用时报忙。实例只在打开它的线程中使用，读写因此依次进行。

**打开与恢复**。首次建库要求目录尚不存在，随第一个话题写下首条建立记录；首条记录写完之前中断时保留现场。一个 Workspace 只用一个固定的目录名，没有新目录可换，之后怎样接着用见下文“按 Workspace 分库”。打开已有目录时依次：

1. 从首条建立记录核对完整的 Workspace 归属。不符时拒绝打开，不修复、不返回内容；原始文件缺失或没有完整的首条记录时报告无法打开，不凭索引或目录名建立空库。
2. 判断索引能否接着使用。索引的格式版本与表结构要与当前版本一致，例如索引格式从版本 2 升到 3（交互行加上估算 token 数）之后，第一次打开就从原始记录重建，近期话题表随之清空；此外以下几项都要相符：首条记录的哈希（首条记录含 Workspace，哈希相同即说明索引出自同一份原文）；进度落在文件内、紧跟一个换行，且它之前至多 4 KiB 原始字节的哈希相同；话题行数与交互行数等于进度记下的数目。只比较文件长度不够，另一份长度恰好相同的原始记录也能对上。行数要核对，是因为写入凭索引判断话题或交互是否已经写过、下一轮排在哪里：进度与数据行不是同一次提交的结果时（例如提交中断之后，数据库的日志文件没有随它一起保留），缺行的索引会把重交写成新的一轮、把已有话题再建立一次，或让新一轮占用已有的位置，原文从此无法重建。两种行都只插入、不修改，被撕开的提交必然让行数对不上。
3. 索引可信时，补上进度之后尚未索引的完整记录；否则（或维护者要求重建时）在临时数据库中从头重建，全部核对通过才替换原来的索引，中断时原来的索引保持不变。

补读与重建共用同一套核对：每个话题只建立一次，交互与元信息只指向已经建立的话题，建立记录都属于本 Workspace，交互标识不重复，各话题的位置从 1 连续递增。文件中的重复行是错误，不当作调用方的重交忽略。补入的记录先同步落盘才启用。只有文件末尾没有换行的残行可以清除，而且要在它之前的记录全部通过核对之后；已有完整换行的坏记录报告它在文件中的位置，保留原文，停止恢复。

读取时核对索引指向的原文：记录种类、交互标识、话题、位置与首次接收时间都要与索引一致，范围内的位置不能缺。不符时停止使用这份索引，从原始记录重建之后再读一次。

**只取归属与完整回读**。按交互标识反查一轮有两种读法。完整回读按索引读出原文中的那一行，核对之后交回话题、位置、首次接收时间与原话。只问这一轮归入了哪个话题时，只读索引中的交互行，不读原文：无论命中与否，从原始文件读取的字节都是零，一轮再长也一样。它与写入时判断“是否已经写过”信任同一份通过打开核对的索引，能区分“没有收下”与读取失败（索引需要恢复而恢复失败时报告读取失败）；但它不核对原文，不能证明重交的内容与收下的一轮相同，那由追加时的完整比较负责。例如上面的 I₃，只取归属得到 X；要知道它排在第 2 轮、原话是什么，用完整回读。

**按范围取计量**。按位置回读之外，还可以按同样的范围只取各轮的**计量**：位置、首次接收时间与估算 token 数。范围规则与错误都与完整回读相同，但只读索引、不读原文，从原始文件读取的字节是零。感知划分进展范围只需要这些（[感知](./perception.md#4-发现新增交互与划出进展范围)第 4 节）。

**概况与增量**。读者常常只想知道话题现在什么样，或者某一轮之后哪些话题又收到了交互，不需要原话。话题的**概况**是当前的话题（标识、归属、建立时间、标题与摘要），加上轮数、末轮的首次接收时间与是否已经命名，只查索引：空话题的轮数为零、末轮时间为空。可以按标识查一个话题的概况，也可以按建立顺序列出全部话题。

**增量**回答“某一轮之后有哪些话题收到了交互”。给出一个已经收下的交互标识作起点，存储在索引中找出原始文件里排在它之后的交互，按话题合并，每个话题交回一条当前概况，按各话题最后一次追加在文件中的先后排列；不给起点时从第一轮算起。同一次读取还交回本库最后追加的一轮的交互标识，作为下一次查询的起点，没有新增时它就是这次的起点。一次查询覆盖起点之后的全部追加，不分页：合并之后结果至多与话题数相同。查询先按起始字节的辅助索引取出起点之后的交互，再按话题合并，所以扫描量只随两次查询之间的追加增长，不随历史的总长增长，也不读原文；直接在全部交互上按话题合并时，数据库会为了省去排序改按（话题，位置）扫完整张表。还用上面的例子：以 I₂ 为起点，得到 X（3 轮）与末端 I₄；从头查，得到 Y（1 轮）、X（3 轮），Y 在前，因为它最后一次追加更早。先后按交互写进文件的顺序，不按接收时间，时钟回拨不改变它。

起点不是本库收下的交互时报告不存在，例如只在别的 Workspace 出现过的标识，读者应重新核对全部概况。建立话题、更新元信息与原样重交都不算新交互。存储不保存读者读到了哪里，读者登记完结果再用交回的末端接着查，失败时从原起点重查，可能再次见到同一个话题，按位置核对即可。索引进度覆盖的字节还包括建立话题与元信息更新，只服务于恢复，不能代替增量的起点。

**按 Workspace 分库**。一个话题根目录（`patchouli.perception.topic_dir`）下，每个 Workspace 一份话题库，由话题库管理统一负责，调用方只按完整的 Workspace 归属要库，不知道目录在哪里：

- 每个库一个目录，目录名取完整 Workspace 归属的摘要。目录名只用来定位，打开时仍以首条建立记录核对归属。
- 还没有建立过话题的 Workspace 没有自己的目录：要它的库时回答没有，不建目录、锁文件或索引。第一次新开话题时，以这个话题为首条建立记录建库。
- 首次建库中途失败而留下目录时，之后要库都按已有目录打开，不再尝试建库：首条建立记录已经写成就照常接着用；没有写完的目录无法打开，每次都报告存储读取失败，不覆盖目录，要由维护者处理（话题系统怎样对外报告见[话题系统](./README.md#34-话题时间线上的交互归属与话题池)的限制）。
- 根目录下直接留有旧版本按话题保存的日志时拒绝使用这个根目录，Patchouli 因此启动失败；不把它当作空库，也不读取、移动或改写这些文件。
- 列出建过话题库的 Workspace 时，每次都重新检查根目录，不缓存结果。名字形如归属摘要的子目录，以及其中有原始记录的子目录（被改过名的库也不漏掉）都算话题库。已经打开的库用打开时核实的归属；其余目录不打开索引，只在独占目录期间读出首条建立记录取得归属，读完即释放，再核对目录名正是这个归属的摘要。任何一个目录核对不了（原始记录残缺、目录名对不上、目录正被占用）时整次失败，不交出缺了它的清单；已经打开的库照常可用，目录修好之后下一次列出即可成功。只要过库、从没建过库的 Workspace 不计入。
- 关闭时逐库关闭索引与原始文件、释放目录锁；某个库关闭失败时记下，继续关闭其余的库。

话题库管理与它打开的每份库一样，只在一个线程上使用；Patchouli 中这个线程就是话题系统的话题线程。

**必须守住的规则**。

- 原始记录只经存储追加，不改写、不截掉完整的行；索引只经存储写入，数据行与进度在同一个事务中提交。
- 凭索引做出的写入判断（是否已经写过、下一个位置、当前的标题与摘要）只在索引通过打开时的核对之后进行；索引未命中不等于从未写入，写入失败之后先恢复再读写。
- 向调用方确认之前，原始记录已经同步落盘。

**限制**。

- 每个 Workspace 只有一份追加文件，不分卷，也没有段级或事件级的索引；特别长的一轮要整轮解析。
- 增量不分页，一次查询的扫描量随两次查询之间的追加增长；列出话题库时要为尚未打开的库各读一条首条记录，一个残缺目录会让列出一直失败，直到维护者处理。
- 每次写入都同步落盘，批量回放较慢；重建要顺序读完原始文件，并为临时索引留出空间。
- 增量查询用到 SQLite 3.35 起才支持的写法，运行环境的 SQLite 要在 3.35 及以上。
- 正常打开只做局部核对，前提是两份文件只经存储写入：它发现不了文件中部被手工改写的行，也发现不了行数不变而取值被外部改写的索引行，例如被改写的当前标题会让一次元信息更新报告成功却没有写入。移动或替换资料之后应从原始记录重建。
- 建库时同步新文件，不同步目录：在需要同步目录才能保住新建文件的文件系统上，建库后立即断电，新文件可能不在目录中。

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

书库自己装配各层存储：Runtime 只给出几个路径（记录系统的数据库、旧版本的冷归档目录、Agent Profile 目录）、可选的 Artifact 仓库与共享的 Qdrant 存储，Runtime 同时用后者管理嵌入模型的加载与卸载。各层存储按层注入给使用它的引擎与服务，书库不逐个转发它们的读写；书库承担的是整体才有的职责：装配、开馆与闭馆、盘点索引、跨层的状态转移与健康汇总。开发线上的运行时不调用这项装配，下面的开馆、盘点与闭馆都不发生（[Patchouli](./README.md)）。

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

`MemoryLibrary.check_storage_health()` 聚合三类组件（AgentProfileStore 是本地目录，不参与健康检查；话题时间线不在书库之中，也不参与）：

- 记录系统（能执行一次探活查询）与向量索引（Qdrant 集合与连接）是必需组件；
- artifact store 可选，关闭时报告 `healthy=true, required=false, detail=disabled`；
- 聚合 `healthy` 只要求所有必需组件健康。

Patchouli 的 `RUNTIME_STORAGE_HEALTH` 使用该聚合结果。任务进程在 PREPARE 经 root API 读取这一结果（公开路由 `patchouli.public.storage.available`）；Qdrant 不可用时，任务进程在交给 Alice 的提示词中加入离线提示，使 Alice 避免继续发出依赖记忆存储的操作。健康检查是降级信号，不是索引与记录系统一致的证明。开发线上的版本不装配书库，`RUNTIME_STORAGE_HEALTH` 不做检查，固定回答不可用，提示词因此总带着离线提示（[Patchouli](./README.md)）。

Qdrant 的 SDK 与连接错误在实际 I/O 处转换为中立的离线、读取失败或写入失败，并保留 cause 与操作上下文；程序缺陷不转换成离线。写入失败不承诺尚未产生副作用；readiness 只对明确离线按既有策略等待，不吞掉程序错误。错误出口与类型归属见[错误模型](../contracts/error-model.md#45-memory-输入校验与存储错误)。

## 5. 配置所有权

当前配置位于 `PatchouliConfig`：

- `storage`：Qdrant 地址、集合名、部署与启动参数；向量维度由嵌入模型决定；
- `record_store.db_path`：记录系统的数据库文件，默认 `.hivememory/memory.db`，相对路径按工作目录（数据根）解析；
- `short_term.enabled` 与 `short_term.db_path`：是否装配短期记忆（默认否）与短期库的数据库文件（默认 `.hivememory/short_term.db`，相对路径按工作目录解析）；不由书库使用，由 Patchouli 的短期运行时打开；
- `perception.topic_dir`：话题时间线的根目录，每个 Workspace 一个子目录，默认 `.hivememory/topics`，相对路径按工作目录（数据根）解析；不由书库使用，由 Patchouli 话题运行时的话题线程打开；`perception.max_resident_topics`：每个 Workspace 话题池的容量，默认 5；
- `lifecycle.archiver.archive_dir`：旧版本冷归档的目录，只在一次性迁移时读取；`compression` 已没有读取方，为让既有配置继续合法而保留；
- `artifacts`：artifact 根目录、摘要内联长度和各 builder 开关；**memory 版本记录组件关闭时内容 create/update 会失败**（Runtime 装配处输出启动诊断，既有读取与 lifecycle 更新不受影响）；
- `agent_profiles.root_dir`：Agent Profile 文件的根目录，默认 `.hivememory/agent_profiles`，相对路径按工作目录（数据根）解析。

Runtime 经书库的装配函数构造唯一的书库。Engine、Familiar 和应用服务不能自行重新读取配置并创建另一套 store，否则会破坏“同一进程只有一个 MemoryLibrary 状态图”的前提；记录系统只有一个连接，第二套 store 还会让两把锁各管各的写入。

## 6. 必须守住的规则

- 记录系统是中期记忆的唯一真相。写入只经中期存储，不直接写记录系统，也不直接写向量索引：绕过它就绕过了提交后的同步与变更事件。
- 索引的内容只由记录系统的当前行推出。写索引只经同步，同步在锁内重读当前行；新增写入路径时照此调用，不要按调用方手里的原子写索引。并发提交后索引与最新行一致，由中期存储的单元测试守护。
- 索引失败不得让已提交的写入报错，也不得回滚它；检索在索引离线或重建中时显式失败，不返回空结果。
- 开馆顺序是就绪、打开记录系统、迁移、检查模型；对账在对外服务之后的后台执行，开馆不做与记忆条数成正比的工作（一次性迁移除外）。迁移先于模型检查由书库的单元测试守护。
- 归档、复活、合并与显式删除各是记录系统内的一个事务；新的跨记忆状态转移也应在一个事务内完成，而不是几次顺序提交。

## 7. 当前限制与一致性边界

- 短期库的同步级别为 NORMAL，断电可能丢失最后几次提交；进展只增长，不压缩、不删除；
- 记录系统的提交与索引的同步之间没有原子保证：两者之间检索可能看到旧的向量，或者找不到刚写入的记忆，直到同步或对账完成；
- 换嵌入模型或索引被清空之后，重建期间语义检索不可用，重建要为全部活跃记忆计算向量；
- 记录系统的同步级别为 NORMAL，断电可能丢失最后几次提交；
- canonical 变更事件只支持进程内内联失效，没有 durable outbox、未送达重试或跨重启 replay；
- 休眠记忆不会被普通 Retrieval 自动召回，revive 需要显式触发；
- 健康检查验证可访问性，不扫描索引与记录系统的差异，也不扫描悬空 ArtifactRef；差异由对账补齐；
- 版本记录与内容提交不在一个事务中：版本记录写成而内容提交失败时，版本记录作为孤立 Artifact 留下。

## 8. 参考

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
| 话题时间线的话题、交互、时间线位置、概况与计量 | `Topic`、`TopicInteraction`、`TopicOverview`（含 `named`）、`InteractionMeasure`（`position`、`received_at`、`estimated_tokens`）（`core/models/topic.py`）；`Interaction`，事件的共同规则 `validate_event_order`，计量的估算 `estimate_turn_tokens`（`core/models/interaction.py`） |
| 话题时间线存储 | `TopicStore`（`memory_library/topics/store.py`）；目录中的 `records.jsonl`、`topics.db` 与独占访问用的 `store.lock` |
| 按 Workspace 分库 | `TopicStores`（`open`、`create`、`list_workspaces`、`close`）、`workspace_directory_name`（`memory_library/topics/stores.py`）：目录名取 `owner_user_id`、`workspace_key`、`workspace_id` 以零字节连接后 SHA-256 的前 32 个十六进制字符；不打开索引读归属为 `TopicStore.read_workspace` |
| 概况、增量与计量 | `TopicStore.get_topic`、`list_topics`、`list_topics_changed_after`、`last_interaction_id`、`read_measures` |
| 追加的结果与近期话题表 | `TopicStore.append` 返回（时间线位置，是否新增）；`TopicStore.recent_topic_ids`、`save_recent_topic_ids` |
| 只取归属与完整回读 | `TopicStore.topic_of_interaction`（只读索引）、`TopicStore.lookup`（核对原文） |
| 原始记录 | `encode_record`、`decode_record`、`RecordFile`、`TopicMetadataUpdate`（`topics/records.py`）；`format_version` 为 1，`kind` 为 `created`、`interaction`、`metadata` |
| 索引 | `TopicIndex`（`topics/index.py`）；表 `topics`（含 `named`）、`interactions`（含 `estimated_tokens`，辅助索引 `interactions_by_offset`）、`progress`（`first_record_sha256`、`indexed_offset`、`tail_sha256`、`topic_count`、`interaction_count`）与 `recent_topics`（`rank`、`topic_id`），格式版本 `INDEX_VERSION` 为 3，写在 `user_version` |
| 话题时间线的错误 | `TopicConflictError`（`initial_metadata_differs`、`metadata_changed`、`interaction_differs`）、`ResourceUnavailableError`（`reason=busy`）、`ResourceNotFoundError`（增量的起点不在本库，`resource=interaction`）、`WorkspaceMismatchError`（列出时目录名对不上为 `reason=directory_name_mismatch`）、`StorageWriteError`（`stage` 为 `append`、`sync` 或 `index`，`record_may_be_written`；近期话题表写不进时 `stage=recent_topics`）、`StorageReadError`（`stage=recover`、`reason=invalid_record`、`offset`；打开或读归属时 `stage=open`、`reason` 为 `records_missing` 或 `first_record_incomplete`；旧日志拒绝时 `reason=legacy_topic_logs`） |
| 话题时间线的日志原因码 | `topic_index_untrusted`、`topic_index_mismatch`、`topic_records_partial_line`；分库的 `legacy_topic_logs`、`topic_directory_unverified`（列出时目录核对不了）、`topic_store_close_failed` |
| 一条进展 | `ProgressEntry`（`core/models/topic.py`） |
| 短期库 | 端口 `ShortTermStoragePort`（`initialize`、`close`、`list_entries`、`get_entry`、`last_positions`、`append_entry`）与 `ShortTermMemoryStore`（`memory_library/short_term/store.py`，`last_positions` 为没有条目的话题补 0）；SQLite 实现 `SQLiteShortTermStorage`（`short_term/sqlite_storage.py`），表 `progress_entries` |
| 短期库的错误 | `TopicConflictError`（`progress_not_contiguous`，带 `recorded_until`）、`StorageOfflineError`（打不开）、`StorageReadError`、`StorageWriteError`（`details.error_class` 为 SQLite 的异常类名） |

测试入口：

- [书库](../../tests/unit/memory_library/test_memory_library.py)（开馆顺序、健康汇总）
- [中期存储](../../tests/unit/memory_library/mid_term/test_store.py)（同步、对账、重建、alias、并发顺序）
- [记录系统](../../tests/unit/memory_library/mid_term/test_sqlite_record_store.py)（事务、约束、翻页、删除记录）
- [向量索引](../../tests/unit/memory_library/mid_term/test_qdrant_vector_index.py)（投影与哈希）
- [存量迁移](../../tests/unit/memory_library/mid_term/test_migration.py)
- [真实 Qdrant 下的索引写入与检索](../../tests/integration/patchouli/test_qdrant_real_infra_local_mutation.py)（`real_infra`）
- [话题时间线存储](../../tests/unit/memory_library/topics/test_store.py)（重交与冲突、位置、只取归属、元信息更新、读取范围与计量、增量与末端、独占访问与读归属）与[索引](../../tests/unit/memory_library/topics/test_index.py)（打开判定、加入记录的核对、增量的合并与先后、增量查询不扫整张交互表）
- [按 Workspace 分库](../../tests/unit/memory_library/topics/test_stores.py)（目录、首次建库与重开、旧版日志、列出与关闭）
- [话题时间线的恢复与重建](../../tests/integration/memory_library/topics/test_store.py)（同步失败、补读尾部、重建后增量与计量不变、残行与坏行、被撕开的索引、读取的字节量）
- [短期库的 Store](../../tests/unit/memory_library/short_term/test_store.py)（接续、归属隔离、冲突、写入结果不明时的回读、按话题取末轮）与 [SQLite 实现](../../tests/unit/memory_library/short_term/test_sqlite_storage.py)（追加时核对末条、读库故障、关库时机）
