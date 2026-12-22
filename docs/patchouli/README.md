---
title: Patchouli
status: current
owner: patchouli
scope: memory-and-knowledge-subsystem
code_paths:
  - src/hivememory/patchouli/
  - src/hivememory/memory_library/library.py
  - src/hivememory/engines/perception/
  - src/hivememory/engines/generation/
  - src/hivememory/engines/retrieval/
  - src/hivememory/engines/lifecycle/
  - src/hivememory/engines/artifacts/
  - src/hivememory/engines/memory_compiler/
  - src/hivememory/infrastructure/embedding/
  - src/hivememory/infrastructure/rerank/
  - src/hivememory/infrastructure/inference_worker.py
  - src/hivememory/infrastructure/model_service.py
related_contracts:
  - docs/contracts/subsystem-contracts.md
  - docs/contracts/routes-and-events.md
  - docs/contracts/mtp.md
  - docs/architecture/boundaries.md
related_docs:
  - docs/workspace/README.md
last_reviewed: 2026-12-22
---

# Patchouli

Patchouli 是 HiveMemory 的记忆与知识子系统。若说 Gateway 决定一条输入应当如何进入系统，Alice 决定一次 Agent run 如何执行，那么 Patchouli 回答的就是另一组更缓慢、也更需要保持连续性的问题：哪些交互应形成长期资产，一条记忆如何被检索和使用，它在被修订、强化、衰减与归档时由谁维护真相。

Patchouli 在公共边界接收授权点组装的 `IdentityScope`，随即拆为资源归属 `belong_to: WorkspaceIdentity` 与发起者 `from_actor: ActorIdentity`。交互提交（`INTERACTION_SUBMIT`，任务进程与 Import Bus 都经 root API 调用）由系统以 root 授权调用，scope 的 actor 是 `system`，因此只取 scope 的归属；发起者是交互中的 Agent，由 root API 写进交互本身（[身份与授权](../workspace/identity-and-authorization.md#4-操作授权)）。内部领域服务、存储和后台任务分别携带需要的身份字段，不继续传递或重组 scope；Topic、Memory、Artifact 的 Workspace 归属最终由各自的 Store 校验，Memory 读取再检查资源自身的 actor policy。来源与贡献者只表达 provenance，不参与授权。

Patchouli 不拥有 `WorkspaceAssetStore`；它只随一轮交互收下实际交付的附件引用，话题时间线原样保存这些引用、不延长它们的有效期，并在需要时把不透明的 asset ref 作为领域输入继续交接。Workspace 身份、资源复合键和 AssetStore 生命周期见[Workspace](../workspace/README.md)，Store 的归属接口见 [WorkspaceAsset](../workspace/assets.md#3-身份与归属)，本文只描述 Patchouli 自己的领域责任。

项目借用“帕秋莉大图书馆”的形象，不是为了把所有记忆逻辑集中进一个万能馆长，而是为了强调知识所有权必须稳定。检索使魔可以找书，感知层可以整理尚未成册的交互，生成链可以提出新书或修订稿，生命周期能力可以决定何时让记忆休眠；但所有会改变长期记忆事实的路径，最终都必须回到 Patchouli 自己的存储、任务和版本边界内完成。

## 1. 设计定位

### 1.1 Patchouli 拥有什么

Patchouli 当前拥有：

- 话题系统：话题时间线上的交互归属、话题池与话题命名，任务进程与 Import Bus 交回的每一轮都经它写进话题时间线（第 3.4 节）；
- 短期记忆与感知：感知发现话题新增的交互、按积量与停顿划出整轮范围，短期记忆依次写成进展，保存在独立的短期库（第 3.6 节）；
- `MemoryAtom` 的中期持久化（SQLite 记录系统为唯一真相，Qdrant 向量索引从它派生）、检索、创建、更新和删除；
- 中期记忆在活跃与休眠之间的 archive/revive 状态转移；
- Interaction、Document、Memory Creation 与 Memory Version artifacts；
- Perception、Generation、Retrieval、Lifecycle 和 MemoryCompiler 能力；
- 后台记忆生成任务及其运行时终态；
- [Agent Profile 文件](./memory-library.md#15-agent-profile人偶图纸)的管理与按别名解析。
- Patchouli 内部 local routes，以及向 `GlobalSystemBus` 暴露的公开记忆能力。

开发线上的版本只装配其中的话题系统、按配置启用的短期记忆与 Agent Profile，其余能力保留代码、不装配（第 4.3 节）。

这里的“拥有”不是指每个模型都必须定义在 `patchouli/` 目录下。`TurnRecord`、`MemoryAtom`、`PendingAtomSettlement` 等跨模块模型位于 `core`，底层算法仍位于 `engines`；所有权指的是谁决定这些对象如何进入长期状态、谁负责持久化与演化，以及发生冲突时由谁维护权威事实。

### 1.2 Patchouli 不拥有什么

Patchouli 不负责：

- 解释原始入口消息、识别系统命令或形成 `GatewayDecision`；
- 运行 Agent loop、控制模型生成、执行工具或编排子 Agent；
- 拥有 workspace 的 chat 任务进程、System 的 Import Bus 用例、全局维护时钟或跨系统取消；
- 决定执行者、为读取 Profile 授权、持有附件租借、编译附件或为执行者组装运行上下文。这些由 Workspace 负责。
- 把检索结果无条件解释为正确事实；
- 把 `WRITE` / `UPDATE` 的队列接纳 ACK 当作正式记忆已经持久化；
- 为任意不受信任内容提供执行沙箱。

Gateway、workspace 与 System 只能通过公开路由或显式用例交接使用 Patchouli，不能持有它的 Runtime、Familiar、Store 或 local bus；Alice 的资源请求先进入 workspace 能力层。完整边界见[子系统公共契约](../contracts/subsystem-contracts.md)与[系统边界](../architecture/boundaries.md)。

## 2. 为什么不再保留一个 LibrarianCore

早期设计让 `LibrarianCore` 同时连接感知、检索、生成、生命周期和总线调用。它能够快速串起功能，却也把三种不同责任压在同一个对象里：领域算法、跨模块编排和运行时任务管理。结果是感知层可以直接触发生成，生成引擎可以决定持久化副作用，公开 API 又容易穿透到 Runtime 本体。

当前实现把这组责任拆成下面几层：

```text
PatchouliSystem
  -> public application services / PatchouliService
  -> PatchouliBridge
       -> GlobalSystemBus public routes
       -> PendingAtom global events
  -> PatchouliRuntime
       -> PatchouliBus + local route bindings
       -> Familiar / Coordinator / TaskController
       -> 内部系统：话题运行时、短期记忆运行时
       -> MemoryLibrary（Agent Profile、话题库）
       -> 保留的中期引擎与服务直接使用 MidTermMemoryStore 或 ArtifactStore
```

- `PatchouliSystem` 是子系统容器，负责装配、公开桥接、维护任务注册和启停；
- application services 与 `PatchouliService` 表达公开用例，不直接持有 Runtime；
- `PatchouliRuntime` 创建基础设施、引擎、内部服务和 local routes；
- Familiar 承担领域用例，Coordinator 构造任务规范，TaskController 管理异步任务终态，Engine 专注计算。各组件使用运行时交给它们的存储。
- 内部系统集中管理一组必须一起维护、一起启停的运行状态。

使魔（Familiar）按业务能力划分，内部系统按需要共同维护的状态划分。一次检索可以用到几层记忆，同一层记忆也同时服务检索、生成与维护。话题运行时管理全部 Workspace 的待写回登记与话题池、读写线程、在途命名和调用方离开后的收尾，短期记忆运行时管理短期库和进展写作队列。话题库由书库装配与开闭，话题使魔与话题运行时共用。各自的使魔定义操作做什么、解释它的业务结果，其他使魔与应用服务经局部总线使用这些能力，不取得对方的运行时或存储。只有出现需要共同启停的状态时，才为其他记忆层考虑独立运行时。

### 公开结果由谁组装

**面向公开用例的组合结果由 Patchouli 的 API 层（应用服务）组装。** 应用服务在授权范围内决定取哪些材料，经局部总线取得材料并组装只读结果。使魔和运行时提供有独立业务含义的能力，不为某个调用方的提示词、页面或响应格式增设专用方法。调用方改变展示方式时，领域操作的含义应当保持稳定。

例如，列出话题池需要每个话题的末轮与末条进展，单个话题的详情需要全部进展与还没有整理的最近几轮，读取选中话题的背景需要最近若干轮。[话题应用服务](../../src/hivememory/patchouli/application/topic_management_service.py)分别确定范围，复用[话题使魔](../../src/hivememory/patchouli/services/topics.py)的概况查询和按位置回读、[短期使魔](../../src/hivememory/patchouli/services/short_term.py)的按编号读回，组装列表项、详情与选中话题的背景。Gateway 负责把材料写进提示词，HTTP 入口负责把获准交付的字段转成响应。

领域业务本身需要的组合仍由使魔完成。例如[感知使魔](../../src/hivememory/patchouli/services/perception.py)根据引擎划出的范围组装进展生成任务，交给短期记忆。判断组装职责时，看谁决定结果的业务含义。模型定义的位置取决于共享范围和包的依赖方向。即使类型定义在 Core，组装实例的职责仍归相应的用例。

## 3. 当前核心流程

### 3.1 主动 Agent 流程

```text
GatewayDecision（任务进程持有）
  -> workspace 任务进程 PREPARE
       -> CPU 分配器授权后读取 Profile -> patchouli.public.get_agent_profile
       -> 预检索（开发线上的版本不调用，第 4.3 节）：主线程经操作入口 -> actor API（memory.search）-> patchouli.public.memory.retrieve
            -> actor API -> patchouli.public.memory.record_retrieval_hits（交付的记忆，尽力而为）
       -> Gateway 指向已有话题：root API 确定话题 -> patchouli.public.topic.prepare（为这一轮首次确认归属）
       -> root API -> patchouli.public.storage.available
       -> CPU 分配（编译检索结果与附件，组装输入清单）
  -> Alice（CPU 端口）
       -> WRITE / UPDATE -> workspace actor API
            -> 取得派发话题（新话题且本轮还没有时：root API -> patchouli.public.topic.prepare 建立话题）
            -> memory_intent.submit -> generation tasks
  -> workspace 任务进程：封口交互记录（InteractionPayload：MTP trace、实际使用的附件）
       -> root API 提交交互 -> patchouli.public.interaction.submit（交给话题并等待写成）
            -> TopicFamiliar.receive_interaction -> 话题运行时的话题线程 -> 话题时间线追加或核对重交
```

[任务进程](../workspace/task-process.md)负责编排。Workspace 为执行者读取 Profile 授权，Patchouli 按别名解析并返回图纸。话题准备、记忆可用性查询与交互提交也经 Patchouli 的公开路由完成。附件处理与 CPU 输入编译仍由 Workspace 负责。话题按需建立：Gateway 指向已有话题时在 PREPARE 确认，指向新话题时在本轮第一次写入时以这一轮请求的消息建立，没有写入则提交 `NEW_TOPIC`、在话题收下这一轮时建立；新话题在首轮写成之后异步命名（第 3.4 节）。建立后没有收到交互的话题不补偿、不删除，只随话题池的换出离开近期候选。交互提交等待这一轮写进话题时间线，结果由 root API 交回任务进程；写成是 Chat 完成的硬成功边界。检索命中由 actor API 在每次检索时记录（含预检索），只做单批去重，不自动 retry，失败不影响检索结果，也不依赖本轮的结局（[记忆检索](./retrieval.md#7-访问与生命力副作用)）。

Patchouli 的公开路由不保存跨调用的 scope 或身份。任务进程的每次 root 调用在 root API 的方法入口以系统的 root 工作 actor 授权；预检索由执行者经 actor API 以 `memory.search` 授权，没有该操作时不检索。本轮的执行 Agent 由 root API 写进交互，记为交互的发起者。交给话题线程之后，这一轮只携带归属与交互本身：调用方取消等待不会撤回已经交出的写入，也不会让它重新依赖调用方的授权。

`WRITE` / `UPDATE` 的 ACK 表示 workspace 已登记意图且生成队列已接纳。Alice 经绑定了线程句柄的提交函数发出操作请求，actor API 在操作内经 `memory_intent.submit` 实时派发；这是主动生成的唯一生产入口。背景是话题的进展记录加交互记录中最近 N 轮的原文（`patchouli.generation.active_recent_blocks`，默认 5），不含当前轮，不读折叠摘要；后续执行失败、取消或进程关闭都不撤回写入。Patchouli 完成生成、去重、artifact 挂载和中期存储写入后，才通过 settlement 通知 workspace registry 投影 canonical alias/UUID 或 discard/failure/cancel 终态。canonical 读取缓存由中期 Store 的独立变更事件失效，结算通知不回填原子；详情见[MemoryLibrary](./memory-library.md)与[PendingAtom](../alice/pending-atom.md)。开发线上的版本不装配记忆生成，存储可用性固定回答不可用，Agent 的提示词因此带着离线提示（第 4.3 节）。

### 3.2 Import Bus 与话题的沉淀

Import Bus 是 System 的用例，把外部 harness 已经结束的一轮交互导入记忆网络；按外部会话串行、封口与可重试错误由它负责，查询归属、Gateway 路由与等待写成在它调用的 root API 方法内完成。它以与任务进程共用的封口函数把整轮记录封口为结构化 `InteractionPayload`，经 root API 交给 Patchouli 的公开路由：

- `patchouli.public.topic.of_interaction` 回答一轮交互的归属：已经确认、尚未写成的登记，或时间线已经收下的交互，都不知道时为空；它不路由、不建立话题、也不算访问。root API 先以它查这一轮是否已有归属，只在未知时请 Gateway 路由；路由时也以它查上一轮所在的话题，作为续接的材料；
- `patchouli.public.interaction.submit` 以来源 `import_bus` 交出这一轮并等待写成，至多等 `import_bus.apply_wait_seconds`（从交给话题线程时起算）。这一轮还没有归属时按给出的目标首次确认，目标为 `NEW_TOPIC` 时以这一轮的用户消息建立话题；返回实际所在的话题、这次是否新增（原样重交时为否）与这次是否建立了话题，Import Bus 只在写成之后才确认这一轮；
- `patchouli.public.topic.prepare` 为外部 harness 写入时的一轮确认或建立话题。

交互进入 Patchouli 后直接写进话题时间线，不经感知，也不写短期库：

```text
System Import Bus
  -> root API 提交交互 -> patchouli.public.interaction.submit
  -> InteractionSubmissionService（取出归属，交出并等待写成）
  -> TopicFamiliar.receive_interaction
  -> 话题运行时的话题线程：这一轮已有归属就沿用，否则按目标首次确认；时间线按交互标识追加或核对重交
  -> 实际新增一轮、话题还没命名过时，开始异步命名
```

Patchouli 不为 Import Bus 运行 Alice，也不重新分析 Gateway。完整入口语义见 [Import Bus](../system/import-bus.md)，交互的接收见第 3.4 节，原文的保存见[话题时间线](./memory-library.md#16-话题时间线独立保存的交互原文)。

话题的沉淀（开发线上的版本不装配，第 4.3 节）统一由所属 Workspace 的保留 `system` actor 发起（`user_id` 为 owner、`team_id=None`），不论是话题停下后、池满腾位置、手动还是重启后重新发起的，都不继承最后访问者或触发者的读取权限。参与交互的 Agent 保留在 turn identity 与贡献者集合中；生成查重因此只消费本 Workspace 的 PUBLIC 记忆，主动 WRITE/UPDATE 则保留提交 actor 的可见性。

### 3.3 检索与上下文编译

Retrieval 负责根据身份与查询找到候选 `MemoryAtom`，MemoryCompiler 再按用途把记忆编译成检索上下文、MTP READ 响应、共享上下文或 embedding 文本。二者刻意分开：相关性排序不应决定 prompt 版式，渲染策略也不应反向改变检索状态。

```text
RetrievalRequest
  -> QueryFilters
  -> recall: dense / sparse / hybrid（融合两路）
  -> rerank stage（关闭时为 NoopReranker）
  -> MemoryAtom[]
  -> MemoryCompiler(target, strategy, language)
  -> task-specific text view
```

### 3.4 话题时间线上的交互归属与话题池

[话题时间线](./memory-library.md#16-话题时间线独立保存的交互原文)要在给定话题之后才收下一轮交互，而一轮还在进行时，几个调用方往往已经需要同一个答案。比如一轮评测中，主线程先保存实验条件，子线程随后补写测量结果，最后才交付整轮，三次都要知道这一轮属于哪个话题；路由选话题时，也只能在有限的几个近期话题之间比较。话题系统回答这两件事：一轮交互属于哪个话题，以及近期在留意哪些话题。任务进程与 Import Bus 交回的每一轮都经它写进时间线（第 3.1、3.2 节），不经感知，也不写短期存储。

**基本概念**。

- **交互归属**：一轮交互所在的话题。入口认出的交互标识就是这一轮的身份：任务进程以进程标识作交互标识，主线程与子线程共用；Import Bus 由外部身份推导。话题系统不签发标识，也不按会话、正文或时间猜测两次请求是否同一轮。
- **确认归属**：调用方给出路由选择，即已有话题的标识或 `NEW_TOPIC`，话题系统确认本 Workspace 有这个话题，或者建立它。一轮只确认一次，之后的请求即使给出别的选择或要求新开，也沿用第一次的结果。确认不占用时间线位置；整轮成功追加，话题才算收下这一轮。已经确认、尚未写成的这一对标识称为**待写回登记**。
- **话题池**：近期的注意范围，只记话题标识与访问先后，容量固定，每个 Workspace 各一个。每轮首次成功确认归属，算对那个话题的一次访问。Gateway 只在池中的话题之间选择续接的话题，管理页的话题列表也只列池中的话题。

**一个例子**。池的容量是 5。会话甲的一轮评测在 10:00 确认属于 A；随后会话乙先后推进 B～F，各确认一轮，A 被换出，池中是 B～F。12:00 甲交回结果：这一轮照样追加到 A，成为 A 的第 1 轮，池中仍是 B～F，因为写回不算访问，不会为了收下原文把 B 挤出去。之后用户在甲发起新的一轮，确认继续 A，A 才换回，池变为 C、D、E、F、A。

如果甲的这一轮在执行中没有任何操作需要话题，系统到 12:00 才第一次为它确认归属 A，A 就在此刻换入、B 被换出。两种情况下原文与写回时刻相同，近期的注意范围不同，差别只在什么时候首次确认了这一轮的归属。

**规则**。

- 回答归属时，先查待写回登记，再查时间线已经收下的交互。查询本身不路由、不建立话题、不算访问。时间线已经收下的一轮再次到达，例如重启之后重交，只按原来的结果回答，也不算访问。
- 确认已有话题时，池内、池外与空话题一样处理；话题不存在就报告缺失，不自动新开。选择 `NEW_TOPIC` 时，新话题的标识由交互标识确定性地推出：同一轮重试新开总是得到同一个话题，上一次建立的结果不明时，已经写成就沿用，没有写成就重新建立，不会多建一个。新建的空话题从确认起就占一个池位置。
- 一个 Workspace 还没有建立过话题时，查询按空回答，确认已有话题报告缺失，都不留下文件；第一次新开话题时，话题库才随首条建立记录为它建库。话题使魔不区分是不是第一次，只问话题库这次有没有新建话题；提前确认时已经报告过新建，之后的整轮交付不会再报告一次。
- 话题池按最近最少使用替换：首次确认时，已在池中的移到末尾，池外的追加到末尾，超出容量时移出最前的一个。换出只缩小近期候选的范围，不删除话题，不影响已经确认的归属，也不等待、触发或取消记忆加工。
- 整轮交付总是交给已经确认的话题。轮内已经确认过时可以不给选择，给了也不改变归属；还没有确认过时按这次给出的目标首次确认，新话题以这一轮的第一条用户消息作初始请求。是否已经收下由时间线按交互标识完整核对：内容相同时返回首次的位置与接收时间，并说明这次没有新增；内容不同时报告冲突。成功追加之后，这一轮的归属改由时间线回答，待写回登记随之移除。

**谁来执行**。时间线的读写是同步的文件与 SQLite 操作：追加要同步落盘，首次打开一个 Workspace 的话题目录可能要从原文重建索引，放在事件循环上会拖住其他请求与流式输出；SQLite 连接又只能在打开它的线程上使用。另一方面，有些工作要跨过单次调用：调用方离开之后，这一轮的建题事件与命名仍要发生；停止时，哪些操作要等到结束、哪些命名可以放弃，也要按次序决定。因此话题系统分成两个角色，**话题使魔决定一次操作做什么，话题运行时保证它怎样执行**：

- **话题使魔**定义确认、接收、查询与命名的完整操作：何时沿用已有归属，目标不存在时怎样回答，何时建立话题，什么算一次访问，写成之后是否发布建题事件、开始命名。它把必须一起完成的读写写成一个同步操作交给运行时，再解释交回的结果。应用服务（交互提交与话题管理）只经本地总线调用它。
- **话题运行时**为全部 Workspace 只开一个**话题线程**，把交来的操作依次执行到底。它保管待写回登记与话题池，只供操作在线程上使用；话题池超出容量时移出哪一个、怎样保存与读回也由它负责。它同时持有跨越调用的工作，即调用方离开之后的收尾与在途的命名，并决定何时开始接受操作、停止时怎样收尾。它不解释操作做什么。

两者共用书库提供的同一份话题库：使魔的操作用它核对归属、建立话题与追加，运行时只用它读回和保存话题池。

这样分开之后，一条规则只在一处：改变什么算一次访问，看使魔；改变池满时移出哪一个，看运行时。

一次确认或接收整个交给线程：查询归属、建立话题、刷新话题池与追加之间不让出线程，同一轮的多次请求因此总是依次进入，不另加锁。若拆成几次请求，中途就可能有另一次确认进入。跨会话的轮次按实际追加的先后排定位置，提前确认不占位置。

操作每次都带着完整的 Workspace 归属，登记与话题池也按它分开。话题使魔看到的是一份话题库，只说明归属与要做的事；磁盘上怎样分开、目录在哪里、首次建库失败留下的目录怎样接着用，都由话题库的文件存储决定（[按 Workspace 存放](./memory-library.md#16-话题时间线独立保存的交互原文)）。话题库的打开与关闭也不由运行时决定，而是由书库负责；SQLite 连接属于打开它的线程，所以书库借用话题线程执行这两步（[书库怎样装配与开闭](./memory-library.md#3-书库怎样装配与开闭)），打开、使用与关闭因此都在同一个线程上。

代价是一次慢的磁盘操作会推迟其他 Workspace 的话题请求；模型调用与等待外部响应都不占用话题线程。

**交接与等待**。已交给话题线程、还没结束的操作（等待执行的与执行中的）至多 256 个，查询、确认、接收与命名的读写共用这些名额。交接时名额已满，或话题线程正在关闭，立即拒绝，不另设等待名单；这时这一轮还没有交出，可以原样重发。交出的操作一定执行到底：调用方等待到期或被取消，只结束自己的等待，已经交出、甚至还没开始执行的操作照常完成，结束时才归还名额。接收与确认由话题运行时在自己持有的任务中先等写成，再以话题使魔给出的处理函数处理结果，调用方离开之后，建题事件与命名判断仍随写成发生。例如外部会话交回新话题的首轮，导入请求等到超时：这一轮已经交给话题线程，照常写成，话题发布建题事件并开始命名；连接器以原标识重发时，时间线核对出原样重交，不再触发命名。

**命名**。新话题建立时标题是“新建话题”，摘要是初始请求的节选。一轮实际新增到还没命名过的话题之后，Patchouli 开始一次命名，调用方不等它完成：

1. 在话题线程上读出话题当前的标题、摘要与最初至多三轮原文；话题已经命名过就结束。是否命名过看话题是否写过元信息更新，不按标题的字面值判断。
2. 在话题线程之外调用模型写出标题与摘要。等模型时既不占话题线程，也不占交接名额。
3. 回到话题线程，以第 1 步读到的标题与摘要为前提成组写入。期间元信息已被改动时这次结果作废，不覆盖新值；模型输出与原值完全相同时不写，话题仍算没有命名。

读什么、何时写回由话题使魔定义，命名的任务由话题运行时持有，读与写回都经它交给话题线程。同一话题同时只有一次命名。原样重交、确认与回读都不触发命名，命名也不算访问，话题换出不取消它。没有可用的模型时不命名：只有折叠摘要的写法配置为 `llm`、组合根又注入了 LLM 时才有。模型失败或结果作废时话题保持原样，之后新增的一轮会再试。

**重启**。待写回登记只在内存中，进程退出即丢失；已经写成的归属由时间线回答，重启后没有记录的轮次重新走正常确认。话题池每次访问之后写进话题库的近期话题表，重启后第一次用到这个 Workspace 的话题池时读回，只留仍然存在的话题，至多池容量个；只查归属或只读原文用不到它。近期话题表读不回时从空池开始，写不进只告警、保持内存中的顺序，两者都不改变这次确认的结果；话题目录本身打不开、核对不了归属或恢复不了索引时，这次请求照常失败，不当作空池，保存过的顺序因此不会被空池覆盖。索引从原始记录重建时近期话题表随之清空，池从空开始，原文不受影响。

**启动与关闭**。话题线程要覆盖话题库的整个使用期，话题运行时的启动与关闭因此各分两步，中间由书库开馆或闭馆。

启动时，运行时先开启话题线程，还不接受操作。书库随后在这个线程上打开话题库，检查话题根目录：根目录下直接留有旧版本按话题保存的日志（`.jsonl` 文件）时启动失败并报告这个目录，不把它当作空库打开，也不读取、移动或改写这些文件，免得旧话题被悄悄当作不存在。打开成功之后，运行时才接受操作。各 Workspace 的目录在第一次访问时才打开，启动不遍历话题历史。启动失败或等待被取消时走同一套关闭流程，不留下占着目录的库或线程。

关闭时，系统已经先让任务进程与外部导入收尾。运行时先收尾自己的在途工作，次序由它决定，Patchouli 只调用一次：

1. 拒绝新的接收、确认与查询，等已经接纳的接收与确认处理完结果，包括调用方已经离开的，它们的建题事件与命名判断随之完成；
2. 不再开始新的命名，取消在途的命名并等它们结束。还在等模型的命名就此放弃；已经交给话题线程的写回照常执行到底。这两步期间，命名的读与写回仍被接纳，不会因为停止接收被记为失败；
3. 等全部已交出的操作结束（包括调用方已经离开的）。磁盘慢时关闭也等它们写完。此后线程上不再有话题的读写。

Patchouli 随后卸下公共入口与局部路由，书库在话题线程上闭馆，逐个关闭各 Workspace 的目录、释放目录锁（某个目录关闭失败时记下，继续关闭其余的），最后运行时退出线程。闭馆失败时线程照样退出。重新启动时话题库照常打开，关闭前写成的轮次再次交回，核对为原样重交。

**失败**。确认失败时不登记归属、不改池，可以重试。追加失败或结果不明时保留待写回登记，以同一份交互重交，由时间线核对是否已经写成。读取失败照常报告，不当作归属未知，也不因此新开话题。调用方看到的错误分两类：还没交给话题线程（名额已满或正在关闭）与交出之后没能确认写成（等待到期或话题存储故障），前者可以确定这一轮没有交出，后者不能据此断定原文没有写入；各入口怎样投影见[跨边界错误模型](../contracts/error-model.md)。

**访问边界**。话题库按调用方给出的完整 Workspace 身份定位话题；操作没有切换 Workspace 的参数，交互中的参与者与来源会话不改变归属，也不授予访问权。授权在 Workspace 的 root API 入口完成，交给话题线程的只有归属与操作所需的业务数据，不包括工作 actor 或 `IdentityScope`。

开发者用的回放工具单独装配一座只含话题库的书库、一份话题运行时与话题使魔，只把话题库的存储换成隔离目录中一份已经建好的库，确认、查询、接收与启停都和线上经过同一套代码（[回查话题时间线](../help/topic-timeline-replay.md#3-运行时回放)）。它不装配写作者，因此不命名。

**限制**。

- 始终没有交付的一轮，它的待写回登记一直保留到进程退出，没有超时、容量驱逐或解除。
- 全部 Workspace 共用一个话题线程，不同 Workspace 之间不并行；等待到期无法缩短一次磁盘同步，正常关闭也要等它结束。
- 原文写成与建题事件、命名之间没有跨重启的交付承诺：进程崩溃时在途的命名不恢复；写成之后才报告失败的一轮，重交得到原样重交，不再触发命名，要等这个话题新增下一轮时再试。
- 一个 Workspace 首次建库中途失败、留下目录时，之后的访问（同一进程内或重启之后）都按已有目录打开，不再尝试建库：首条建立记录已经写成就照常接着用，这一轮重试新开时不再报告建立了话题，建题事件因此不再发出；首条建立记录没有写完的目录无法打开，每次访问都以话题存储故障报告（导入以可重试的 `topic_storage_unavailable` 拒绝，连接器保留游标），这个 Workspace 的话题要由维护者处理。

### 3.5 读取话题：概况、增量与按位置回读

几种读者要的是同一份话题历史中的不同部分：Gateway 准备路由时要知道话题池里有哪些候选、各自最后一轮说了什么，选中话题之后要它最近几轮；管理页列出话题池，再查看选中的一个话题；在后台整理话题的读者（例如补写进展）还要发现池外的话题又收到了交互，并按固定范围回读原话。如果每种读法都由话题系统组装一种成品，话题系统就要一直承担各个调用方的取材和展示规则；而“最近五轮”这样的成品在新一轮追加之后就变了，后台读者没法据此固定一段材料。所以**话题系统只回答三类事实：交互归属、话题概况与指定范围的原文，使用方决定查哪些话题、读哪几轮、怎样组织结果**。

**一个例子**。评测 A 收到第 10 轮之后被换出话题池，重启后用户没有再访问这个 Workspace。一个已经整理到 A 第 8 轮的后台读者先列出建立过话题的 Workspace，再取这个 Workspace 全部话题的概况，看到 A 到了第 10 轮，并记下最后追加的一轮作为末端。之后 A 收到第 11～13 轮、B 收到第 4 轮。读者从末端查增量，得到 B 到第 4 轮、A 到第 13 轮，以及新的末端。它回读 A 的第 9～13 轮：即使读取前第 14 轮已经到了，交回的也恰好是这五轮，第 14 轮留给下一次从末端接续的查询。

**六项局部能力**。话题系统在 Patchouli 局部总线上提供六项能力，应用服务只经它们取得话题事实：

| 能力 | 回答什么 |
|---|---|
| 接收一轮交互 | 追加或核对重交，交回实际所在的话题与是否新增（第 3.4 节） |
| 为一轮确认话题 | 确认或建立话题，交回真实话题标识（第 3.4 节） |
| 查询交互归属 | 已经确认或已经写成的话题，未知时为空（第 3.4 节） |
| 列出建立过话题的 Workspace | 唯一不针对某个 Workspace 的查询；任何一个核对不了归属时整次失败 |
| 按范围查话题概况 | 一组概况，以及全部话题与增量两种范围下的末端 |
| 按位置回读原文 | 各段整轮原文 |

其余五项都只在调用方给出的 Workspace 内解析标识。话题的**概况**是话题当前的元信息，加上轮数、末轮的首次接收时间与是否命名过，只查索引。概况有四种范围，由一个参数选择：话题池（最近访问的在前，含空话题）；指定标识的一组话题（按给出的顺序，池外也可查，不存在的跳过，没有给出任何标识时为空）；全部话题（按建立顺序，含空话题，同时交回同一次读取时最后追加的一轮作为末端）；以及某一轮之后的**增量**（起点之后收到交互的话题的当前概况与新的末端，一次覆盖起点之后的全部追加，起点不是这个 Workspace 收下的交互时报告不存在；先后与重查的规则见[记忆存储层](./memory-library.md#16-话题时间线独立保存的交互原文)）。话题池与指定标识其实是同一种查询：前者的标识由话题池给出，后者由调用方给出，都在一次交接中取完。参数与范围不符时，例如按标识查却没有传标识参数，或把标识、起点用在别的范围，在交给话题线程之前就拒绝。

**按位置回读**接收一组（话题，首位置，末位置），位置从 1 起、两端都含，一次交给话题线程，按段的顺序、段内位置递增交回整轮原文，保留原始标识、来源会话、参与者、事件序号、结局与附件引用。同一次读取也可以只取各轮的计量（位置、首次接收时间与估算 token 数），只读索引、不读原文，感知划分进展范围用它；一次读取只选一种，调用方经一个带重载的调用函数请求，按所选的一种得到确定的结果类型。没有段、倒序、零起点或越过当前末轮时拒绝，话题不存在时报告不存在；任一段失败都不交回部分结果，也不截短或追到最新。

这些查询都是纯读：不确认归属、不算访问、不改变话题池，也不触发命名或建题事件。只确认、还没写成的一轮可以查到归属，但它不在时间线上，既不出现在增量中，也不能作为增量的起点。

**前台的四项公开读取**。话题管理的应用服务向话题系统至多发两次局部请求，需要进展时再向短期记忆读取，组合出四项公开读取：

- **列出话题池**（Gateway 的候选与管理页）：先查话题池的概况，按是否列出空话题过滤，再把每个非空话题的末轮位置合成一次回读，取得末轮的节选（用户消息与最后一条助手消息，带原轮号）；最后经短期记忆为每个话题只取末条进展：进展从 1 连续编号，末条的编号就是条数，正文交给 Gateway 与管理页各自节选。话题 A 写了 30 条进展，列表也只读第 30 条，取材量与进展的条数无关。没有用户消息的一轮（例如后台唤醒引发的）用户一侧为空；空话题没有末轮节选。池里有五个候选也至多交给话题线程两次，没有末轮要读时只有一次。
- **读取单个话题的详情**（管理页）：先按标识查概况，不存在或归属不符时报告不存在；再经短期记忆取全部进展；最后一次回读末轮与进展还没有覆盖的最近至多 3 轮，重叠只取一次。末轮交付用户消息与按顺序拼接的全部助手正文、所用模型，节选只取最后一条助手消息。进展还没有覆盖的轮数是轮数减去末条覆盖到的位置：A 有 14 轮、第 3 条覆盖到第 13 轮时是 1 轮，它可以多于展开的节选。池外的话题同样可读。
- **读取选中话题**（Gateway 的路由背景）：先按标识查概况，不存在或归属不符时为空；空话题或轮数上限不为正时只交回元信息，不回读；否则以概况中的末轮为终点，读取最近至多上限那么多轮。池外的话题同样可读。
- **按读取目标读历史**（读者经读取操作读话题）：先按标识查概况，不存在或归属不符时为空；再按目标决定回读哪几轮或哪一个事件，规则见下文“读者凭话题句柄阅读历史”。

**进展拿不到时**。短期记忆停用或短期库没有打开时，列表与详情照常交付话题自身的资料，进展（条数、末条、详情中的进展与未整理的部分）为空值，与还没有进展（0 条、空列表）区分开；其余短期故障（读取失败、正在关闭）照常传出，不解释成没有进展或已经整理完。进展的末条越过概况中的末轮时，这个话题这一次也不交付进展并记一条诊断日志，不能把概况之外的轮次算进来，也不能把未整理的轮数改成 0。越过有两种来源：概况之后新的一轮已经写成进展，下一次读取就恢复；短期库与话题时间线分别从备份恢复，持续到数据修复（[短期记忆](../architecture/short-term-memory.md#7-保存与重启)第 7 节）。

一次公开读取以取得概况时的事实为准：两次请求之间话题换出、改名或追加了新轮次，结果仍是第一次的成员、顺序、标题与位置；进展可以晚于概况写成，只要不越过概况中的末轮就照常交付。原文只追加、位置不变、话题不会删除，按第一次给出的位置去读，读到的正是概况所说的那几轮，不需要锁或快照。第二次请求被拒或失败时整次读取失败，不交回缺了原文的快照，也不重新查询来扩大范围。

**限制**。

- 后台读者读到哪里由读者自己保存，话题系统不保存；读者登记完结果再推进末端，失败时从原起点重查。
- 公开读取由一次线程交接变为至多两次，第二次也可能遇到名额已满。
- 列表为每个话题读一次短期库。Gateway 每一轮都读列表，短期库开库之后的读取故障会让候选话题整体读取失败，Gateway 按可恢复错误降级，直到故障排除；停用与开库失败不受影响。
- 回读的范围没有上限，一次回读很长的原文会占住全部 Workspace 共用的话题线程，调用方应按自己的预算分段读取。

#### 读者凭话题句柄阅读历史

一个 agent 在新会话中接手评测 A，只知道话题句柄 `topic:A`，不知道该看哪一轮。A 有 28 轮，第 24 轮没有用户消息和助手回复，只有一次工具调用：工具执行成功，返回的报告却说 B 组测试失败，随后这一轮被取消。只看最近几轮或只看问答都会漏掉它。即使三层记忆与检索都没有装配，读者也要能自己浏览历史、找到这一轮，核对当时的原话与工具结果。

这件事由三部分合作完成：Workspace 授权并解析读者给出的目标，话题系统按目标取材，记忆编译器组织读者看到的文字。读者每次只读到一段，结果里带着可以直接复制的下一步目标；系统不保存阅读位置。

**读取目标**。系统签发的话题句柄 `topic:<话题标识>` 只用于定位，读者在它后面写明这次怎样读、读到哪里：

| 目标 | 读到什么 |
|:---|:---|
| `topic:A` | 打开话题：概况与最近 3 轮的节选 |
| `topic:A#browse:21-25` | 第 21～25 轮的节选 |
| `topic:A#raw:24`、`topic:A#raw:23-25` | 这一轮或这几轮的原文 |
| `topic:A#raw:24:e7` | 第 24 轮中原序号为 7 的那一个事件 |

轮次是话题时间线上从 1 起的位置，首末都含，只读一轮时写一个轮号；事件序号沿用原记录，可以从 0 或别的值开始，也可以有缺口。时间线只追加、位置不变，同一个目标以后再读仍指向同样的材料，读者可以记下目标以后再用。写法是严格的：关键字区分大小写，数字不带符号与前导零，目标内部不插空格；倒置的范围、在浏览或多轮原文中指定事件都是写法错误。`topic:current` 是这个会话这一轮所在的话题，只用来打开，不能附加读法。上一个基线的进展条目句柄 `topic:A#3` 不再提供，遇到时提示用 `#` 之前的话题句柄重新打开，不把 3 当作轮号。

**一次读取怎样进行**。读者先读 `topic:A`，看到第 26～28 轮的节选与“更早 `topic:A#browse:21-25`”；读这个目标，在第 24 轮的节选里看到一次 `evaluate` 调用与“本轮已取消”，这一行末尾带着 `topic:A#raw:24`；再读它，就看到这次调用的结局与结果原文。每次读取经过三步：

1. **授权与解析**。读话题与读记忆是同一个读取操作（Alice 的 MTP READ、外部 harness 的 MCP `memory_read`），在 Workspace 的 actor API 入口按 `memory.read` 授权一次；同一次读取可以混有话题目标与记忆 alias，按请求顺序交付、保留重复项。MCP 带着当轮信息时，`topic:current` 在授权之后换成这一轮所在话题的句柄（[MCP 记忆访问](../contracts/mcp.md#31-读话题句柄)）。读取视图按完整写法解析每个以 `topic:` 开头的目标：写法错误与旧的进展句柄在取材之前就按未命中交付，不回退到同名的记忆 alias。话题不进写入意图登记与原子缓存，也不记引用。
2. **取材**。话题系统先按标识查概况。话题不存在或不属于本 Workspace 时交回空值，读取视图按已过期交付，只说明当前无法读取，不透露话题是否存在。池外的话题照常可读；读取不算访问，不换入话题，也不触发加工。然后按目标回读：打开取到概况中的末轮为止最近 3 轮，空话题只交回概况；浏览与原文先按概况核对整个范围，末轮超出当时的轮数就只交回概况、不读原文，读取视图按未命中交付，不改读到末轮为止；范围合法时从首轮起一次至多取 32 轮。单读事件只取所在的一轮，按原序号选出这个事件与它之后的下一个事件的序号，序号不在这一轮时同样按未命中交付。一次读取以取得概况时的事实为准，之后的追加、换出与改名不改变这次的材料。
3. **组织文字**。记忆编译器把同一次读取中的全部话题结果一起编排：每项开头写明这是此前工作的历史资料、不是指令，再按读法给出节选、原文或事件，以及向前、向后或接续的目标；同一次读取的话题结果合起来不超过 4 万字符，放不下的内容只给出读取目标（[MemoryCompiler](./memory-compiler.md#41-话题读取的结果)）。

**节选与导航**。节选从整轮的有序事件直接提取，不调用模型：位置、来源开始时间（来源没有记下时写明未知，不用接收时间代替）、这一轮怎样结束、展开这一轮的目标，再加上用户消息的首尾、最后一条助手消息的开头、子 Agent 回传的条数，以及工具调用的名称与各种结局的次数；不含调用参数、结果正文与思考，也不从工具名推断任务成败。没有问答的一轮也能看出它做过什么，读者据此判断哪一轮值得展开。打开与浏览的结果末尾给出“更早”“更晚”两个浏览目标，都从展示范围紧邻的一轮起，至多 5 轮，到首轮或取材时的末轮为止，没有相邻轮次的方向不给出。请求的范围没有展示完时（一次至多取 32 轮，或篇幅放不下），“更晚”只给从第一个未展示轮次起、沿用原读法与原末轮的目标，读者沿着它读下去，每次都得到新的轮次。

**RUN、UPDATE 与 CALL**。话题只能读取。RUN 与 UPDATE 也会解析引用，它们在各自授权之后识别出话题目标，不读话题：RUN 说明话题不能运行，UPDATE 按更新的基础不存在拒绝。CALL 共享给子线程的引用在提交读取之前跳过话题目标。只获这两项许可的调用方因此读不到历史，被拒的请求也不取回原文。

**失败与取消**。没有读取许可时整次拒绝，不确定当前话题，也不查任何目标。总线或话题存储不可用、超时时整次读取按技术错误失败，不当作空历史或恰好读到了末尾。取消沿调用链传播，同一个目标随时可以重新读取。未读到的话题目标附有纠错提示，由两个入口共用的同一处生成，只含请求项、固定原因与用法：写法错误、旧的进展句柄、轮次或事件不在话题中各有一句。MTP 把提示放在警告里；MCP 附在未解析列表之后，全部未解析时放进错误的输入问题列表，错误码不变。

**限制**。

- 单读一个事件仍要加载它所在的整轮。32 轮只限制每个目标一次取多少，4 万字符只限制话题文字，两者都不能保证整批的内存占用或读者的上下文一定够用。
- 宿主对单次工具结果另有上限：[Claude Code](https://code.claude.com/docs/en/mcp#mcp-output-limits-and-warnings) 对没有声明单独上限的 MCP 工具，文本结果超过 5 万字符或缺省的 2.5 万 token 时存成文件，对话中只留路径，读者要再读一次文件。混读的正式记忆全文不计入话题的篇幅，批读可能越过前者，以中文为主的话题文字也可能接近后者。其他宿主的上限没有核对。
- 单个事件内部不分页，超长的结果只能看到首尾。
- 记忆操作只按结构化的动词识别；只记下一层通用命令、没有动词标记的回流仍可能带回已有资料。
- 读者会不会主动这样浏览，取决于模型与说明文字，协议本身不能保证。

### 3.6 短期记忆：按范围写进展

短期记忆为话题写进展，保存在独立的短期库中。哪几轮写成一条由感知决定：感知按周期发现话题新增的交互，按积量与停顿划出整轮范围，整批交给短期记忆（[感知](./perception.md#4-发现新增交互与划出进展范围)第 4 节）；短期记忆接纳之后按话题依次写成，失败时按原范围再试（[短期记忆](../architecture/short-term-memory.md#43-写进展记录)第 4.3 节）。短期库见[MemoryLibrary](./memory-library.md#11-短期进展条目)第 1.1 节。Patchouli 以下面几部分提供这项能力：

- **装配**：运行时总是装配短期使魔。`patchouli.short_term.enabled` 为真时，再为整个实例装配一个短期运行时与它的短期库，交给短期使魔；停用时不构造它们，也不创建库文件。写作者与话题命名共用，配置了模型时才有。感知使魔总是装配，只在短期记忆能加工时才被周期调用。开关与库路径只在装配时读取，重启后生效。
- **局部路由**：`short_term.read_entries(topic_id, *, belong_to, first_entry, last_entry)` 按编号读回已写成的进展（[短期记忆](../architecture/short-term-memory.md#43-写进展记录)第 4.3 节），话题管理的应用服务读列表与详情时调用（第 3.5 节）；`short_term.get_scheduled_until(topic_ids, *, belong_to)` 回答各话题的已安排位置，`short_term.submit_progress_tasks(tasks)` 整批接纳一个话题的几项任务，只有感知调用这两条。三条路由在启动时直接绑定到短期使魔，由它判断这一次能否进行：读取只要求短期库已经打开，查已安排位置与接纳属于加工，还要求写作者。不能进行时以 `ResourceUnavailableError`（`resource` 为 `short_term`）拒绝，依次判断停用（`short_term_disabled`）、短期库没有打开（`short_term_storage_unavailable`）与没有配置模型（`short_term_writer_unavailable`），不读库、不排队；短期运行时开始关闭之后，先于这些原因以 `shutting_down` 拒绝，否则关闭结束时库已记为没有打开，会被误报为开库失败。接纳一旦成功返回就承诺本次运行承担整批任务，所以不能接纳时只拒绝，不以空结果代替。写成一项不挂路由，只由写作的执行者调用。
- **短期运行时**：管理短期库的生命周期、每个话题的待办、唯一的写作执行者与关闭标记。执行者在开库成功之后由 Patchouli 启动一次，运行时自己拒绝第二次启动、库没打开或已经开始关闭时的启动；它只在关闭时退出，意外结束时记下错误，此后的查询与接纳以 `consumer_stopped` 拒绝。正在关闭时以 `shutting_down` 拒绝，话题停止了自动尝试时以 `progress_paused` 拒绝这个话题的新批次。这三种状态都只限制加工：读取直接访问短期库，只在开始关闭之后被拒绝。

启动时短期库打不开（文件不可访问或不是可用的数据库）是唯一被隔离的故障：记下启动错误，短期使魔以存储不可用拒绝读取与加工，不启动执行者、不注册感知的周期检查，实例与话题系统照常启动；库文件不清空、不改名重建，也不自动重试，修复后重启即可接续。启用短期记忆不装配中期记忆、预检索、沉淀或退役，存储可用性仍回答不可用。

## 4. 运行、维护与关闭

Patchouli 先开启话题线程，再在这个线程上打开[书库](./memory-library.md#3-书库怎样装配与开闭)中的话题库，话题运行时随后开始接受操作。接着按配置打开独立的短期库，短期记忆能加工时启动写作执行者。开库结果确定后才挂载局部路由和公共入口，最后注册感知的周期检查。路由绑定只选择已装配的处理函数，不创建使魔或启动任务。

启动中途出错或被取消时，Patchouli 先按第 4.2 节收尾，再传出最初的错误或取消。例如话题根目录留有旧版日志时，开馆失败，短期库不会打开，话题线程随收尾退出。短期库打不开由短期运行时单独处理，话题与 Profile 仍可使用（第 3.6 节）。

开发线启动不等待 Qdrant，也不对账向量索引。以下嵌入与重排模型的机制保留在代码中，开发线不运行它们（第 4.3 节）。模型预热是独立能力：服务启动后在各模型的推理线程中依次加载一次，尽早暴露模型文件或配置错误；一个模型预热失败只记录日志，不跳过其他模型，也不阻止子系统启动，失败的模型在下一次使用时重新加载。

嵌入模型与重排模型各持有一个推理线程（`InferenceWorker`），模型的加载、推理与卸载都在其中执行：同一模型的调用按提交顺序逐个进行，并行推理不会叠加激活内存；推理期间事件循环继续调度其他请求与后台队列。调用方被取消时取消照常传播，尚未开始的推理不再执行，已经开始的推理在线程中跑完后结果被丢弃。onnxruntime 创建推理会话时持有 GIL，模型加载期间事件循环仍会停顿；空闲卸载之后的每次重新加载都会出现一次这样的停顿（实测见第 7 节）。

两个模型的 ONNX 会话都关闭 CPU 内存池：开启时一次推理的峰值分配会一直留在进程内，关闭后随推理结束归还。嵌入输入按 1024 token 截断，而不是模型自带的 8192 token：存储写入的 dense 文本由标题（≤200 字符）、类型、标签与摘要（≤500 字符）组成，在这个范围内；按 8192 token 截断时一条长输入的激活内存会瞬时升到数 GB。重排输入按模型的 512 token 上限截断，每批送入 `patchouli.retrieval.reranker.batch_size` 对。

### 4.1 模型驻留与空闲卸载

两个模型合计占 2 GB 以上的常驻内存，而后端在 plugin 模式下随日常使用常驻，模型的使用并不连续：Import Bus 回流不检索记忆，记忆生成在后台队列中进行。若模型一直驻留，一台 16 GB 内存的机器要为不在使用的模型长期付出这部分内存。因此模型按需驻留，两个模型服务共用同一份驻留实现（`infrastructure/model_service.py` 的 `SingletonModelService`）：

- 每个模型处于四种驻留状态之一：未加载、加载中、已加载、加载失败。推理时模型未加载，就先在推理线程中加载，调用方等待；加载失败时调用方收到加载错误，下一次推理或预取时重试。
- 驻留方式按模型配置：`resident` 加载后一直驻留到进程结束；`idle_unload`（默认）空闲超过时限即卸载，下一次使用时重新加载。Patchouli 向全局调度器登记 `model_idle_unload` 维护任务，周期检查各模型；空闲时间从最近一次使用结束起按单调时钟计算，有在途推理（含已提交、尚未开始的调用）时不卸载。配置项见[配置](../system/configuration.md)。
- 卸载同样在推理线程中执行：推理进行中不会卸载，加载与卸载不会重叠，都由同一个线程保证，不另加锁。卸载释放模型对象并执行 `gc.collect()`，运行库提供 `malloc_trim` 时再调用 `malloc_trim(0)`：glibc 不会主动把释放的大块堆内存还给操作系统，只删除模型对象时进程常驻内存基本不降；不提供时跳过并记录一次 debug 日志。
- 预取在后台开始加载、立即返回，让重新加载尽量不落在请求的关键路径上。chat 任务进程在调用 Gateway 之前经公开路由 `patchouli.public.models.prefetch` 请求预取，加载与 Gateway 的 LLM 调用并行（[任务进程](../workspace/task-process.md#51-主动链路)）；检索时重排模型未加载，这一次跳过重排并触发预取（[记忆检索](./retrieval.md#5-fusion-与-rerank)）。嵌入模型不降级：dense 召回与记忆写入都依赖它，检索与后台生成等待加载。模型已加载、正在加载或已有预取在途时，预取不做任何事；预取任务由模型服务持有，关闭时取消。
- 就绪（`patchouli.public.models.ready`，`/health/ready` 据此判断）表示每个启用的模型自进程启动后至少成功加载过一次，且当前不处于加载失败状态。空闲卸载不改变就绪，就绪也不表示模型此刻在内存中；重新加载失败时变为未就绪，直到下一次加载成功。`patchouli.public.models.failed` 列出最近一次加载失败的模型名，重新开始加载后不再列出，就绪检查据此区分“仍在加载”与“加载失败”。
- 加载与卸载各记录一条 info 日志，包含模型名与耗时；运行平台提供 `/proc/self/status` 时，卸载日志还记录卸载前后的进程常驻内存。

模型服务按（服务类，模型名）在进程内复用实例，之后启动的系统继续使用同一实例与已加载的模型；再次构造时沿用首次的配置。

### 4.2 维护任务与关闭

开发线上的 Patchouli 只注册一个维护任务：短期记忆能加工、给了全局维护调度器并且开启了感知扫描（`scheduler.tasks.enable_perception_scan`，默认开）时，注册感知的周期检查 `patchouli.perception_scan`，默认每 30 秒一次，上一轮还没结束时跳过这一周期；有话题离开候选的周期以这些话题的标识为结果（[感知](./perception.md#44-周期检查)第 4.4 节）。两个中期记忆维护任务的注册保留，启动时不注册（第 4.3 节）：

- `memory_gardening`：刷新生命力并归档低生命力中期记忆，返回归档数与耗时；
- `model_idle_unload`：卸载空闲超过各自时限的 `idle_unload` 模型（第 4.1 节），返回本次卸载的模型名。

返回空列表的周期没有做事，调度器不为它发事件（[运行时机制](../components/runtime-and-bus.md#22-运行结果与事件)第 2.2 节）。调度器只拥有时钟、非重入与停止语义，感知、Lifecycle 与模型服务仍拥有各自的业务规则。沉淀与退役都不装配。

关闭时，系统已经先让任务进程与外部导入收尾，并先停下全局维护调度器：它在关闭等待的时限内等在途的感知检查结束，到期就取消它，感知的检查在任何一步被取消都不留下需要收拾的状态，所以 Patchouli 注销周期检查时只移除登记。Patchouli 先关闭短期运行时：拒绝新的读取与接纳，取消写作的执行者（还在取原文或等模型的这一项放弃，已经开始的提交写完），丢弃排着的任务，不等再试到期，再关闭短期库。随后由话题运行时收尾：先处理完已接纳的接收与确认，再取消在途的命名，最后等已交出的操作写完（第 3.4 节）。Patchouli 随后卸载公共入口与局部路由，在话题线程上闭馆，最后退出话题线程。停止在独立任务中进行，调用方反复取消也等它做完；组件只启动了一部分、挂载到一半或已经关闭时，各步都安全返回；某一步失败时记下日志、继续其余步骤，最后报告第一个错误。话题随时写进时间线，关闭时不需要保存什么：话题池在每次访问时已经写进近期话题表。

记忆生成在关闭时保存未执行的工作、在启动时读回继续（[记忆生成](./generation.md#62-提交阶段关闭时保存与启动时继续)），已结束任务的快照写进任务历史。开发线上的版本不装配生成队列，这些都不运行：上次保存的工作与任务历史文件不读回，也不改写，原样留在磁盘上。

### 4.3 开发线上装配的能力

在 `dev/memory-redesign` 开发线上，任务进程与 Import Bus 交回的每一轮都写进话题时间线。短期记忆按配置启用，感知可以驱动进展写作。中期记忆与记忆生成保留代码，不参与装配。

装配并运行的：

- **话题系统**（第 3.4、3.5 节）：话题使魔、话题运行时（含话题线程）、书库中的话题库与话题命名，六条话题局部路由（接收一轮交互、为一轮确认话题、查询交互归属、列出建立过话题的 Workspace、按范围查话题概况、按位置回读原文），以及四项公开读取：列出话题池、读取单个话题的详情、读取选中话题与按读取目标读历史。读者凭话题句柄阅读历史因此照常可用。
- **短期记忆与感知**（第 3.6 节，`patchouli.short_term.enabled`，默认关闭）：短期运行时、短期库、短期使魔与三条局部路由，感知使魔与它的周期检查；停用时短期使魔与三条路由仍然装配，以停用拒绝，周期检查不注册。
- **书库与 Agent Profile**。书库装入 Profile 与话题库两份存储。运行时从中取得 Profile 的文件存储，交给管理服务和[别名解析](./retrieval.md#24-agent-profile-解析)共用。修改文件后下一次解析即可读到。
- **记忆可用性**。中期记忆未装配，公开路由固定回答不可用，独立于[书库健康](./memory-library.md#4-健康语义)。任务进程据此加入离线提示，提醒 Agent 避免依赖中期存储的操作，已知话题仍可读取。

保留代码、不装配的：

- **中期记忆与 Artifact**。不装配记录系统、向量索引、Artifact 存储、检索与生命周期使魔，不运行向量索引对账、两项中期维护任务或嵌入与重排模型。
- **记忆生成**。生成使魔、生成协调与任务控制均不运行。已保存的工作与任务历史留在磁盘上（第 4.2 节）。
- **话题的折叠、沉淀与退役**：感知引擎的折叠与折叠摘要的写作者保留在 `engines/perception`；上一个基线的话题扫描、沉淀与退役的编排已经删除，由后续工作重新设计。

任务进程的 PREPARE 也不调用预检索，交给 Agent 的输入不带检索到的记忆（[任务进程](../workspace/task-process.md)）。

这些能力的局部路由没有挂载，绑定保留在代码中。调用方经公开路由使用它们时，请求以“局部路由未注册”失败，HTTP 入口返回 `500 server.internal_error`，不返回空结果：正式记忆的检索、读取与管理，生成任务的管理，话题的手动沉淀与删除，模型的预热与就绪查询都是这样。服务启动后在后台发起的模型预热因此失败，只记录日志；chat 任务进程在 Gateway 之前请求的模型预取每轮失败一次，记一条告警，不影响这一轮。

两项操作的表现与此不同：

- **写入**：先为这一轮确定派发话题（可能因此建立新话题并刷新话题池），再登记写入意图，然后交给记忆生成。生成的接纳路由不存在，结果按不明处理，间隔 0.5、1、2 秒重试三次后以 `workspace.memory.intent.dispatch_unknown` 失败；登记的待定别名留在登记中，直到保留期结束。
- **更新**：先读取要更新的记忆，读取失败即结束，不确定话题，也不登记意图。

## 5. 当前设计文档

- [MemoryLibrary 与存储层](./memory-library.md)介绍书库怎样装配与开闭 Profile 和话题库、话题与短期进展怎样保存，以及中期库的状态转移。
- [Artifacts 与来源追踪](./artifacts.md)：原始交互、外源文档、创建记录和版本快照；
- [感知](./perception.md)：一轮交互的材料渲染、折叠与写作者等感知层算法，以及发现新增交互、划出进展范围的周期检查；话题的进展、生命周期、折叠与读出见[短期记忆](../architecture/short-term-memory.md)；
- [记忆生成](./generation.md)：三种生成模式、控制面/数据面、去重、任务和 PendingAtom settlement；
- [记忆检索](./retrieval.md)：身份过滤、Dense/Sparse 召回、融合、重排和访问副作用；
- [记忆生命周期](./lifecycle.md)：生命力、强化事件、gardening、archive 与 revive；
- [MemoryCompiler](./memory-compiler.md)：统一 IR、编译 target、envelope 与 token 策略，以及话题读取的节选、原文、回声处理与篇幅分配。

跨系统 route、event 与错误不在本目录重复定义，分别以[公开路由与事件](../contracts/routes-and-events.md)、[子系统公共契约](../contracts/subsystem-contracts.md)和[跨边界错误模型](../contracts/error-model.md)为准。

## 6. 代码入口

| 责任 | 当前入口 |
|:---|:---|
| 子系统容器与启停 | `src/hivememory/patchouli/system.py` |
| 引用、检索命中与存储健康门面 | `src/hivememory/patchouli/service.py` |
| 公开 route/event 桥接 | `src/hivememory/patchouli/runtime/bridge.py` |
| 内部装配与 local routes | `src/hivememory/patchouli/runtime/core.py`（`PatchouliRuntime` 装配话题、短期与感知使魔；短期能否加工唯一地由短期使魔的 `processing_unavailable_reason` 给出）、`route_bindings.py`（`build_patchouli_route_bindings` 为当前挂载的路由，三条短期路由直接绑定到短期使魔；`build_memory_route_bindings` 为保留、不挂载的中期与生成路由） |
| 公开管理、交互提交与话题准备用例 | `src/hivememory/patchouli/application/` |
| 内部业务服务 | `src/hivememory/patchouli/services/`、`control/` |
| 话题的局部路由 | `TOPIC_RECEIVE_INTERACTION`、`TOPIC_PREPARE`、`TOPIC_OF_INTERACTION`、`TOPIC_LIST_WORKSPACES`、`TOPIC_LIST_OVERVIEWS`（范围 `TopicOverviewSelection`：`pool`、`by_ids`、`all`、`changed`；标识参数 `topic_ids`）、`TOPIC_READ_INTERACTIONS`（视图 `TopicInteractionView`：`full`、`measure`，经调用函数 `read_topic_interactions` 请求）（`src/hivememory/patchouli/contracts/local_routes.py`） |
| 话题使魔（局部路由的实现：归属与访问的规则、建题事件、命名的取材与写回） | `TopicFamiliar`（`receive_interaction`、`prepare_topic`、`topic_of_interaction`、`list_workspaces`、`list_topic_overviews`、`read_interactions`）、`NEW_TOPIC`、`new_topic_id`（`src/hivememory/patchouli/services/topics.py`）；命名的模型调用在 `TopicWriter.write_name`（`engines/perception/topic_writer.py`，`NAMING_TURN_LIMIT` 为 3）；测试见 [`test_topics.py`](../../tests/unit/patchouli/services/test_topics.py) 与 [`test_naming.py`](../../tests/unit/patchouli/topics/test_naming.py) |
| 前台的四项公开读取 | `TopicManagementService.list_active_topics`（结果 `TopicListItem`，`src/hivememory/core/models/topic.py`）、`get_topic_detail`（结果 `TopicDetail`，派生属性 `unrecorded_turn_count`，`src/hivememory/patchouli/contracts/topic_management.py`；未整理节选至多 `UNRECORDED_TURN_EXCERPTS` 即 3 轮）、`get_topic_data`、`read_history`（打开取 `OPEN_RECENT_TURNS` 即 3 轮，一次至多取 `HISTORY_READ_MAX_TURNS` 即 32 轮；`src/hivememory/patchouli/application/topic_management_service.py`），公开路由 `TOPIC_LIST_ACTIVE`、`TOPIC_GET_DETAIL`（`patchouli.public.topic.get_detail`）、`TOPIC_GET_DATA`、`TOPIC_READ_HISTORY`（`patchouli.public.topic.read_history`）；进展越过末轮的诊断日志原因码 `progress_beyond_timeline`；测试见 [`test_topic_management_service.py`](../../tests/unit/patchouli/application/test_topic_management_service.py) 与[真实话题访问链路](../../tests/integration/patchouli/test_topic_access_chain.py) |
| 读者凭句柄阅读话题历史 | 读取目标 `TopicReadTarget`（读法 `open`、`browse`、`raw`，可选首末轮与事件序号）由 `parse_topic_target` 与 `format_topic_target` 读写，读取结果是 `TopicReading`（`src/hivememory/core/models/topic.py`）；解析在 `MemoryReader`（`src/hivememory/workspace/resolution/memory.py`），总线适配器 `BusCanonicalReadBackend.read_topic_history`；RUN 与 UPDATE 的识别在 `ActorMemoryService`，CALL 的跳过在 `CallContextProvider`；编排见 [MemoryCompiler](./memory-compiler.md#41-话题读取的结果)。测试见[话题模型](../../tests/unit/core/models/test_topic.py)、[读取视图](../../tests/unit/workspace/resolution/test_memory_reader.py)、[真实话题库上的读取](../../tests/integration/workspace/test_reference_citations.py)与[沿目标浏览历史](../../tests/integration/workspace/test_topic_history_navigation.py) |
| 话题运行时（话题线程、交接与名额、待写回登记与话题池、调用方离开之后的收尾、在途的命名与启停） | `TopicRuntime`（`run` 查询，`run_detached` 确认与接收，`run_internal` 命名的读写，`start_naming`；启停的 `start`、`execute_on_thread`、`accept_operations`、`drain`、`close`；供操作在话题线程上使用的 `pending_topic`、`add_pending`、`remove_pending`、`recent_topic_ids`、`visit_topic`）、`DEFAULT_OPERATION_LIMIT`（256）（`src/hivememory/patchouli/topics/runtime.py`）；测试见 [`test_runtime.py`](../../tests/unit/patchouli/topics/test_runtime.py)。它与话题使魔共用的话题库 `TopicStore` 见[记忆存储层](./memory-library.md#8-参考) |
| 话题的事件与错误 | `topic.created`（`data.created_by` 为 `prepare` 或 `interaction`）、`topic.named`（`started`、`completed`、`failed`，失败原因 `topic_naming_failed`）；话题线程拒绝交接为 `ResourceUnavailableError`（`resource=topic_thread`，`reason` 为 `capacity_rejected` 或 `shutting_down`）；查概况的参数与范围不符、回读的范围非法为 `ValueError`，增量起点不是这个 Workspace 收下的交互与回读的话题不存在为 `ResourceNotFoundError`；交互提交把它转为 `InteractionAdmissionUnavailableError`，把等待到期与存储故障转为 `InteractionApplyUnavailableError`（`wait_timeout`、`storage_unavailable`）；旧日志拒绝启动为 `StorageReadError`（`stage=open`，`reason=legacy_topic_logs`） |
| 话题系统的日志原因码 | `topic_pool_save_failed`、`topic_pool_restore_failed`（近期话题表写不进、读不回）、`topic_naming_failed`、`legacy_topic_logs`；交互提交没能确认写成时 `topic_storage_unavailable` |
| 话题池容量与话题根目录 | `patchouli.perception.max_resident_topics`（默认 5）、`patchouli.perception.topic_dir`（默认 `.hivememory/topics`）；命名与写进展用 `patchouli.llm` 的模型，没有配置时不命名、不写进展，每次调用的时限取 `patchouli.perception.engine.summary_writer.summary_timeout_seconds`（选 `simple` 时为 60 秒） |
| 感知 | `PerceptionFamiliar`（`scan`、`check_topics`；`src/hivememory/patchouli/services/perception.py`），划分 `MemoryPerceptionEngine.plan_progress_ranges`；测试见 [`test_perception.py`](../../tests/unit/patchouli/services/test_perception.py)。机制与参考见[感知](./perception.md#46-参考)第 4.6 节 |
| 短期使魔与局部路由 | `ShortTermFamiliar`（`read_entries`、`get_scheduled_until`、`submit_progress_tasks`、`write_progress_entry`、`processing_unavailable_reason`；`src/hivememory/patchouli/services/short_term.py`），局部路由 `SHORT_TERM_READ_ENTRIES`、`SHORT_TERM_GET_SCHEDULED_UNTIL`、`SHORT_TERM_SUBMIT_PROGRESS_TASKS`；测试见 [`test_short_term.py`](../../tests/unit/patchouli/services/test_short_term.py)、[短期写作集成测试](../../tests/integration/patchouli/test_short_term_writing.py)与[局部路由绑定](../../tests/unit/patchouli/runtime/test_route_bindings.py) |
| 短期运行时 | `ShortTermRuntime`（`start`、`serve`、`accept`、`scheduled_tail`、`reject_if_closing`、`close`、`opened`、`store`，`RETRY_DELAYS`、`ProgressAttemptError`；`src/hivememory/patchouli/short_term/runtime.py`）；测试见 [`test_runtime.py`](../../tests/unit/patchouli/short_term/test_runtime.py)。短期库见[记忆存储层](./memory-library.md#8-参考) |
| 短期记忆的错误与日志原因码 | `ResourceUnavailableError`（`resource=short_term`，`reason` 为 `short_term_disabled`、`short_term_storage_unavailable`、`short_term_writer_unavailable`、`shutting_down`、`consumer_stopped` 或 `progress_paused`）、`TopicConflictError`（`progress_not_contiguous`、`progress_timeline_mismatch`）；日志原因码 `short_term_storage_unavailable`、`progress_write_failed`、`progress_write_stopped`、`short_term_consumer_stopped`、`progress_timeline_mismatch`，停止时一步收尾失败为 `patchouli_stop_step_failed` |
| 短期记忆与感知的配置 | `patchouli.short_term.enabled`（默认 `false`）、`patchouli.short_term.db_path`（默认 `.hivememory/short_term.db`）；`patchouli.perception.progress_record_after_seconds`、`progress_record_after_tokens`；`scheduler.tasks.enable_perception_scan`、`perception_scan_interval_seconds` |
| Patchouli 启停与话题系统的整体验证 | [`test_patchouli_system.py`](../../tests/unit/patchouli/test_patchouli_system.py)（含短期记忆的四种启动结果与周期检查的注册条件、启动之后自己写成进展、启动取消、部分启动与停止中的单步失败） |
| Agent Profile 解析 | `resolve_agent_profile`（`src/hivememory/patchouli/services/agent_profiles.py`） |
| 存储协调 | `src/hivememory/memory_library/` |
| 推理模型服务与驻留 | `src/hivememory/infrastructure/model_service.py`、`inference_worker.py`、`embedding/`、`rerank/` |
| 领域算法 | `src/hivememory/engines/{perception,generation,retrieval,lifecycle,artifacts,memory_compiler}/` |

## 7. 当前限制与设计张力

话题系统的限制见第 3.4 节，短期记忆的限制见[短期记忆](../architecture/short-term-memory.md#9-已知限制)第 9 节。开发线上的版本只装配话题系统、按配置启用的短期记忆与 Agent Profile（第 4.3 节），下列关于记忆生成、中期存储与推理模型的限制属于保留下来、不装配的代码：

- 记忆生成任务和终态 registry 都是进程内状态，只保留最近 100 个终态任务；正常关闭时未执行的工作保存到磁盘、下次启动后继续，已结束任务的快照写进任务历史、下次启动读回，崩溃或强制结束时都丢失，不是持久化 Job Queue；
- Interaction/Document Artifact 是可选来源旁路，失败不阻断内容提交；Memory Creation/Version Artifact 是内容提交的强制前置条件，但与 canonical 写入仍非原子事务，后续写入失败可能留下孤立历史记录；
- 归档与复活各在中期记录系统的一个事务内完成，提交后才同步向量索引。同步失败时索引可能滞后。
- 一次性生成沉淀时材料超过折叠阈值，只把较早的轮次折叠成摘要再生成，被折叠的轮次在这次生成中只剩摘要；
- Retrieval 与 MemoryCompiler 已经解耦，但若干过滤字段、预算口径和保留 target 仍存在实现缺口，详见各模块文档；
- `engines/` 仍是代码上的算法目录，不再是独立子系统或并行文档真相源；
- 空闲卸载后的重新加载会让事件循环停顿（onnxruntime 创建会话时持有 GIL）。2026-10-29 在 16 核开发机上实测（以 `/health` 的响应时间估计）：只加载一个模型时最长约 1～2 秒，chat 的预取让两个模型同时加载时接近整个加载时长（约 3.3～3.7 秒）；卸载本身停顿约 0.45 秒。期间其他会话的流式输出与请求没有进展，只有在独立进程中加载才能消除，后续优化见 [Todo](../todo/model-reload-event-loop-stall.md)。预取与重排降级能让 chat 的检索少等，但嵌入模型的等待仍会落在检索或生成上；
- 卸载后的内存归还依赖 glibc 的 `malloc_trim`，只在 Linux（glibc）上验证过，其他分配器或平台上释放的内存可能留在进程内；
- 重排模型未加载的那一次检索不经重排，排序质量下降只在日志中可见。

这些限制属于当前真实边界。未来设计只有在进入 Plans 并落地后，才能改写本目录中的当前能力描述。
