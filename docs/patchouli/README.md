---
title: Patchouli
status: current
owner: patchouli
scope: memory-and-knowledge-subsystem
code_paths:
  - src/hivememory/patchouli/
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
last_reviewed: 2026-12-15
---

# Patchouli

Patchouli 是 HiveMemory 的记忆与知识子系统。若说 Gateway 决定一条输入应当如何进入系统，Alice 决定一次 Agent run 如何执行，那么 Patchouli 回答的就是另一组更缓慢、也更需要保持连续性的问题：哪些交互应形成长期资产，一条记忆如何被检索和使用，它在被修订、强化、衰减与归档时由谁维护真相。

Patchouli 在公共边界接收授权点组装的 `IdentityScope`，随即拆为资源归属 `belong_to: WorkspaceIdentity` 与发起者 `from_actor: ActorIdentity`。交互提交（`INTERACTION_SUBMIT`，任务进程与 Import Bus 都经 root API 调用）由系统以 root 授权调用，scope 的 actor 是 `system`，因此只取 scope 的归属；发起者取自显式的参与者参数，是交互中的 Agent（[身份与授权](../workspace/identity-and-authorization.md#4-操作授权)）。内部领域服务、存储和后台任务分别携带需要的身份字段，不继续传递或重组 scope；Topic、Memory、Artifact 的 Workspace 归属最终由各自的 Store 校验，Memory 读取再检查资源自身的 actor policy。来源与贡献者只表达 provenance，不参与授权。

Patchouli 不拥有 `WorkspaceAssetStore`；它只在成功 Interaction 后接收 `TopicAssetBinding` 这类真实使用事实，并在需要时把不透明的 asset ref 作为领域输入继续交接。Workspace 身份、资源复合键和 AssetStore 生命周期见[Workspace](../workspace/README.md)，Store 的归属接口见 [WorkspaceAsset](../workspace/assets.md#3-身份与归属)，本文只描述 Patchouli 自己的领域责任。

项目借用“帕秋莉大图书馆”的形象，不是为了把所有记忆逻辑集中进一个万能馆长，而是为了强调知识所有权必须稳定。检索使魔可以找书，感知层可以整理尚未成册的交互，生成链可以提出新书或修订稿，生命周期能力可以决定何时让记忆休眠；但所有会改变长期记忆事实的路径，最终都必须回到 Patchouli 自己的存储、任务和版本边界内完成。

## 1. 设计定位

### 1.1 Patchouli 拥有什么

Patchouli 当前拥有：

- 活跃话题的驻留工作集（WorkingSet）与短期内容存储；
- 话题时间线上的交互归属与话题池（话题运行时，目前只由回放工具使用，见第 3.4 节）；
- `MemoryAtom` 的中期持久化（SQLite 记录系统为唯一真相，Qdrant 向量索引从它派生）、检索、创建、更新和删除；
- 中期记忆在活跃与休眠之间的 archive/revive 状态转移；
- Interaction、Document、Memory Creation 与 Memory Version artifacts；
- Perception、Generation、Retrieval、Lifecycle 和 MemoryCompiler 能力；
- 后台记忆生成任务及其运行时终态；
- Agent Profile 文件（AgentProfileStore 属于 MemoryLibrary，但 Profile 不是记忆，见[MemoryLibrary](./memory-library.md#15-agent-profile人偶图纸)第 1.5 节）；
- Patchouli 内部 local routes，以及向 `GlobalSystemBus` 暴露的公开记忆能力。

这里的“拥有”不是指每个模型都必须定义在 `patchouli/` 目录下。`TurnRecord`、`MemoryAtom`、`PendingAtomSettlement` 等跨模块模型位于 `core`，底层算法仍位于 `engines`；所有权指的是谁决定这些对象如何进入长期状态、谁负责持久化与演化，以及发生冲突时由谁维护权威事实。

### 1.2 Patchouli 不拥有什么

Patchouli 不负责：

- 解释原始入口消息、识别系统命令或形成 `GatewayDecision`；
- 运行 Agent loop、控制模型生成、执行工具或编排子 Agent；
- 拥有 workspace 的 chat 任务进程、System 的 Import Bus 用例、全局维护时钟或跨系统取消；
- 解析执行所用的 Agent Profile、持有附件租借、编译附件或为执行者组装运行上下文（这些属于 workspace 任务进程的 CPU 分配）；
- 把检索结果无条件解释为正确事实；
- 把 `WRITE` / `UPDATE` 的队列接纳 ACK 当作正式记忆已经持久化；
- 为任意不受信任内容提供执行沙箱。

Gateway、workspace 与 System 只能通过公开路由或显式用例交接使用 Patchouli，不能持有它的 Runtime、Familiar、Store 或 local bus；Alice 的资源请求先进入 workspace 能力层。完整边界见[子系统公共契约](../contracts/subsystem-contracts.md)与[系统边界](../architecture/boundaries.md)。

## 2. 为什么不再保留一个 LibrarianCore

早期设计让 `LibrarianCore` 同时连接感知、检索、生成、生命周期和总线调用。它能够快速串起功能，却也把三种不同责任压在同一个对象里：领域算法、跨模块编排和运行时任务管理。结果是感知层可以直接触发生成，生成引擎可以决定持久化副作用，公开 API 又容易穿透到 Runtime 本体。

当前实现把这组责任拆成四层：

```text
PatchouliSystem
  -> public application services / PatchouliService
  -> PatchouliBridge
       -> GlobalSystemBus public routes
       -> PendingAtom global events
  -> PatchouliRuntime
       -> PatchouliBus + local route bindings
       -> Familiar / Coordinator / TaskController
       -> Engine / MemoryLibrary / ArtifactStore
```

- `PatchouliSystem` 是子系统容器，负责装配、公开桥接、维护任务注册和启停；
- application services 与 `PatchouliService` 表达公开用例，不直接持有 Runtime；
- `PatchouliRuntime` 创建基础设施、引擎、内部服务和 local routes；
- Familiar 承担领域用例，Coordinator 构造任务规范，TaskController 管理异步任务终态，Engine 专注计算，MemoryLibrary 管理存储。

这不是为了增加名词，而是为了让每一层只保留一种变化原因。算法可以独立测试，任务控制不必知道如何提取记忆，跨子系统接口也不再等同于内部方法集合。

## 3. 当前核心流程

### 3.1 主动 Agent 流程

```text
GatewayDecision（任务进程持有）
  -> workspace 任务进程 PREPARE
       -> 预检索：主线程经操作入口 -> actor API（memory.search）-> patchouli.public.memory.retrieve
            -> actor API -> patchouli.public.memory.record_retrieval_hits（交付的记忆，尽力而为）
       -> Gateway 指向已有话题：root API 确定话题 -> patchouli.public.topic.prepare（确认存在、刷新驻留）
       -> root API -> patchouli.public.storage.available
       -> CPU 分配（编译检索结果与附件，组装输入清单）
  -> Alice（CPU 端口）
       -> WRITE / UPDATE -> workspace actor API
            -> 取得派发话题（新话题且本轮还没有时：root API -> patchouli.public.topic.prepare 建立话题）
            -> memory_intent.submit -> generation tasks
  -> workspace 任务进程：封口交互记录（InteractionPayload：MTP trace、实际使用的附件）
       -> root API 提交交互 -> patchouli.public.interaction.submit（提交并等待应用）
            -> InteractionSubmissionQueue -> PerceptionFamiliar.receive_interaction
```

Patchouli 不参与任务进程的编排：它分别提供检索、话题准备、存储健康、检索命中与交互提交几项公开能力，由任务进程经操作入口或 root API 按顺序调用（[任务进程](../workspace/task-process.md)）；不解析 Profile、不编译记忆、不接触附件，也不运行 Alice。话题按需建立：Gateway 指向已有话题时在 PREPARE 确认，指向新话题时在本轮第一次写入时以这一轮请求的消息建立，没有写入则提交 `NEW_TOPIC`、在交互应用时建立，新话题在收到交互之后由感知命名；建立后没有接收交互的话题不补偿，话题停下超过沉淀阈值或池满时按没有材料的话题退役（[短期记忆](../architecture/short-term-memory.md#41-建立)）。交互提交等待本轮结构化事实成功摄入话题，结局由 root API 交回任务进程，applied 是 Chat 完成的硬成功边界。检索命中由 actor API 在每次检索时记录（含预检索），只做单批去重，不自动 retry，失败不影响检索结果，也不依赖本轮的结局（[记忆检索](./retrieval.md#7-访问与生命力副作用)）。

Patchouli 的公开路由不保存跨调用的 scope 或身份。任务进程的每次 root 调用在 root API 的方法入口以系统的 root 工作 actor 授权；预检索由执行者经 actor API 以 `memory.search` 授权，没有该操作时不检索。交互提交另收参与者（本轮的执行 Agent），记为交互的发起者。进入提交队列后的交互记录独立携带归属与本轮发起者，调用方取消等待不会撤回已接纳的交互，也不会让它重新依赖调用方的授权。

`WRITE` / `UPDATE` 的 ACK 表示 workspace 已登记意图且生成队列已接纳。Alice 经绑定了线程句柄的提交函数发出操作请求，actor API 在操作内经 `memory_intent.submit` 实时派发；这是主动生成的唯一生产入口。背景是话题的进展记录加交互记录中最近 N 轮的原文（`patchouli.generation.active_recent_blocks`，默认 5），不含当前轮，不读折叠摘要；后续执行失败、取消或进程关闭都不撤回写入。Patchouli 完成生成、去重、artifact 挂载和中期存储写入后，才通过 settlement 通知 workspace registry 投影 canonical alias/UUID 或 discard/failure/cancel 终态。canonical 读取缓存由中期 Store 的独立变更事件失效，结算通知不回填原子；详情见[MemoryLibrary](./memory-library.md)与[PendingAtom](../alice/pending-atom.md)。

### 3.2 Import Bus 与话题的沉淀

Import Bus 是 System 的用例，把外部 harness 已经结束的一轮交互导入记忆网络；按外部会话串行、封口与可重试错误由它负责，查重、Gateway 路由与等待应用在它调用的 root API 方法内完成。它以与任务进程共用的封口函数把整轮记录封口为结构化 `InteractionPayload`，经 root API 交给 Patchouli 的公开路由，不持有提交队列：

- `patchouli.public.interaction.status` 回答该交互在提交队列中的进度（`pending`、`succeeded` 附实际所在的话题、`failed`、`unknown`，未接纳时为空），root API 据此查重；
- `patchouli.public.topic.of_interaction` 回答一轮交互被哪个话题收下（只认日志还在的话题，找不到时为空），root API 据此取上一轮所在的话题，供外部会话的下一轮续接；
- `patchouli.public.interaction.submit` 以来源 `import_bus` 提交并等待应用到终态或 `import_bus.apply_wait_seconds`，Gateway 判定新建话题时以这一轮的用户消息建立话题，Import Bus 只在应用成功后才确认这一轮；
- `patchouli.public.interaction.wait` 等待已接纳、仍在应用的交互，重发时 root API 以它继续等待上一次提交；
- `patchouli.public.topic.prepare` 为外部 harness 写入时的一轮确认或建立话题。

交互进入 Patchouli 后，Perception 才负责将它变为 `TurnRecord` / `LogicalBlock`，加入目标话题，并按触发写进展记录、命名、沉淀或退役；折叠只在一次性生成沉淀时、在生成任务里进行（[短期记忆](../architecture/short-term-memory.md#44-折叠)第 4.4 节）。

```text
System Import Bus
  -> root API 提交交互 -> patchouli.public.interaction.submit
  -> InteractionSubmissionQueue
  -> PerceptionFamiliar.receive_interaction
       -> MemoryPerceptionEngine.build_block（纯算法）
       -> TopicWorkingSet lease + ShortTermMemoryStore
  -> 话题扫描中的沉淀（停下或积够，话题留在池中） | 池满腾位置 | 手动沉淀并退役（退役前沉淀）——共用 _settle_topic
  -> TopicSettleMaterial
  -> background Generation task
```

Patchouli 不为 Import Bus 运行 Alice，也不重新分析 Gateway。完整入口语义见 [Import Bus](../system/import-bus.md)，提交队列与交互的接收见[感知](./perception.md)，话题的维护见[短期记忆](../architecture/short-term-memory.md)。

话题的沉淀统一由所属 Workspace 的保留 `system` actor 发起（`user_id` 为 owner、`team_id=None`），不论是话题停下后、池满腾位置、手动还是重启后重新发起的，都不继承最后访问者或触发者的读取权限。参与交互的 Agent 保留在 turn identity 与贡献者集合中；生成查重因此只消费本 Workspace 的 PUBLIC 记忆，主动 WRITE/UPDATE 则保留提交 actor 的可见性。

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

[话题时间线](./memory-library.md#16-话题时间线独立保存的交互原文)要在给定话题之后才收下一轮交互，而一轮还在进行时，几个调用方往往已经需要同一个答案。比如一轮评测中，主线程先保存实验条件，子线程随后补写测量结果，最后才交付整轮，三次都要知道这一轮属于哪个话题；路由选话题时，也只能在有限的几个近期话题之间比较。话题运行时在一个 Workspace 的话题时间线上回答这两件事：一轮交互属于哪个话题，以及近期在留意哪些话题。

它目前只由开发者用的回放工具在隔离目录中使用（[回查话题时间线](../help/topic-timeline-replay.md#3-运行时回放)）。线上的写入派发、交互提交与 Import Bus 仍由短期存储与驻留工作集确定话题，两边互不可见。

**基本概念**。

- **交互归属**：一轮交互所在的话题。入口认出的交互标识就是这一轮的身份：任务进程以进程标识作交互标识，主线程与子线程共用；Import Bus 由外部身份推导。运行时不签发标识，也不按会话、正文或时间猜测两次请求是否同一轮。
- **确认归属**：调用方给出路由选择，即已有话题的标识或 `NEW_TOPIC`，运行时确认这个话题在本库中，或者建立它。一轮只确认一次，之后的请求即使给出别的选择或要求新开，也沿用第一次的结果。确认不占用时间线位置；整轮成功追加，话题才算收下这一轮。
- **话题池**：近期的注意范围，只记话题标识与访问先后，容量固定。每轮首次成功确认归属，算对那个话题的一次访问。

**一个例子**。池的容量是 5。会话甲的一轮评测在 10:00 确认属于 A；随后会话乙先后推进 B～F，各确认一轮，A 被换出，池中是 B～F。12:00 甲交回结果：这一轮照样追加到 A，成为 A 的第 1 轮，池中仍是 B～F，因为写回不算访问，不会为了收下原文把 B 挤出去。之后用户在甲发起新的一轮，确认继续 A，A 才换回，池变为 C、D、E、F、A。

如果甲的这一轮在执行中没有任何操作需要话题，系统到 12:00 才第一次为它确认归属 A，A 就在此刻换入、B 被换出。两种情况下原文与写回时刻相同，近期的注意范围不同，差别只在什么时候首次确认了这一轮的归属。

**规则**。

- 回答归属时，先查已经确认、尚未写成的轮次，再查时间线已经收下的交互。查询本身不路由、不建立话题、不算访问。时间线已经收下的一轮再次到达，例如重启之后重交，只按原来的结果回答，也不算访问。
- 确认已有话题时，池内、池外与空话题一样处理；话题不存在就报告缺失，不自动新开。选择 `NEW_TOPIC` 时，新话题的标识由交互标识确定性地推出：同一轮重试新开总是得到同一个话题，上一次建立的结果不明时，已经写成就沿用，没有写成就重新建立，不会多建一个。新建的空话题从确认起就占一个池位置。
- 话题池按最近最少使用替换：首次确认时，已在池中的移到末尾，池外的追加到末尾，超出容量时移出最前的一个。换出只缩小近期候选的范围，不删除话题，不影响已经确认的归属，也不等待、触发或取消记忆加工。
- 整轮交付总是交给已经确认的话题。轮内已经确认过时可以不给选择，给了也不改变归属。是否已经收下由时间线按交互标识完整核对：内容相同时返回首次的位置与接收时间，内容不同时报告冲突。成功追加之后，这一轮的归属改由时间线回答。

**失败**。确认失败时不登记归属、不改池，可以重试。追加失败或结果不明时保留已经确认的归属，以同一份交互重交，由时间线核对是否已经写成。读取失败照常报告，不当作归属未知，也不因此新开话题。

**访问边界**。一个运行时绑定一个已经按完整 Workspace 打开的话题时间线，并和它一样只在打开它的线程上同步使用，同一轮的多次请求因此总是依次进入。同一轮的几个请求同时路由、因而多调一次模型，发生在调用运行时之前，由调用方处理。操作没有切换 Workspace 的参数，交互中的参与者与来源会话不选择话题库，也不授予访问权。

**限制**。

- 已确认、尚未写成的归属与话题池都只在内存中，进程退出即丢失；运行时启动时两者为空，不按历史或最后接收时间推测池的顺序。
- 始终没有交付的一轮，它的登记一直保留到运行结束，没有超时、容量驱逐或解除。
- 话题时间线的读写是同步的文件操作，会阻塞调用线程。

## 4. 运行、维护与关闭

`PatchouliSystem.start()` 先确保 Qdrant 可用，再挂载 local routes、公开 bridge 和维护任务。模型预热是独立能力：服务启动后在各模型的推理线程中依次加载一次，尽早暴露模型文件或配置错误；一个模型预热失败只记录日志，不跳过其他模型，也不阻止子系统启动，失败的模型在下一次使用时重新加载。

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

Patchouli 向全局调度器注册三个维护任务：

- `perception_scan`：话题扫描，逐个检查没有被占用的驻留话题，先看写进展记录、再看沉淀，两者用同一条规则：自己的位置之后有交互，并且话题停下够久或这些交互积够了。写进展记录看 `patchouli.perception.progress_record_after_seconds` 与 `progress_record_after_tokens`，开始写一条（作为话题的维护，扫描不等它写完）；沉淀看 `settle_after_seconds` 与 `settle_after_tokens`（比写进展记录的大，两者看同一个访问时间），交给生成队列；从没接收过交互的空话题只在停下够久时退役。返回这一轮开始写进展记录、被沉淀或退役的话题 ID（[短期记忆](../architecture/short-term-memory.md#3-基本概念)第 3 节）；
- `memory_gardening`：刷新生命力并归档低生命力中期记忆，返回归档数与耗时；
- `model_idle_unload`：卸载空闲超过各自时限的 `idle_unload` 模型（第 4.1 节），返回本次卸载的模型名。

返回空列表的周期没有做事，调度器不为它发事件（[运行时机制](../components/runtime-and-bus.md#22-运行结果与事件)第 2.2 节）。

调度器只拥有时钟、非重入与停止语义，Perception、Lifecycle 与模型服务仍拥有各自的业务规则。关闭时 Patchouli 先停止生成队列取新工作，再把队列中未执行的写入、更新与合并保存到磁盘，不等待模型调用：还没开始写入的在跑任务被取消、一并保存，已开始写入的写完再结束；未执行的沉淀不保存，以关闭为原因取消。话题随时写进各自的日志，关闭时不沉淀、不退役，也不保存话题池。下次启动时先重放话题日志读回话题池，再在生成队列启动之后重新发起退役话题没有完成的最后一次沉淀，并读回、重新接纳保存的工作（[记忆生成](./generation.md#62-提交阶段关闭时保存与启动时继续)、[短期记忆](../architecture/short-term-memory.md#7-保存与重启)）。生成 lane 停止后取消尚未结束的模型预取，并释放两个模型的推理线程（等待在途推理与已经开始的加载结束，后续使用会重新创建；模型保持当时的驻留状态），随后才卸载 bridge 与 local routes。

## 5. 当前设计文档

- [MemoryLibrary 与存储层](./memory-library.md)：短期、中期、长期和 artifact store 的所有权与状态转移，以及不由书库装配、独立保存交互原文的话题时间线；
- [Artifacts 与来源追踪](./artifacts.md)：原始交互、外源文档、创建记录和版本快照；
- [感知](./perception.md)：交互的结构化摄入、提交队列的幂等与切段；话题的进展、生命周期、折叠与读出见[短期记忆](../architecture/short-term-memory.md)；
- [记忆生成](./generation.md)：三种生成模式、控制面/数据面、去重、任务和 PendingAtom settlement；
- [记忆检索](./retrieval.md)：身份过滤、Dense/Sparse 召回、融合、重排和访问副作用；
- [记忆生命周期](./lifecycle.md)：生命力、强化事件、gardening、archive 与 revive；
- [MemoryCompiler](./memory-compiler.md)：统一 IR、编译 target、envelope 与 token 策略。

跨系统 route、event 与错误不在本目录重复定义，分别以[公开路由与事件](../contracts/routes-and-events.md)、[子系统公共契约](../contracts/subsystem-contracts.md)和[跨边界错误模型](../contracts/error-model.md)为准。

## 6. 代码入口

| 责任 | 当前入口 |
|:---|:---|
| 子系统容器与启停 | `src/hivememory/patchouli/system.py` |
| 引用、检索命中与存储健康门面 | `src/hivememory/patchouli/service.py` |
| 公开 route/event 桥接 | `src/hivememory/patchouli/runtime/bridge.py` |
| 内部装配与 local routes | `src/hivememory/patchouli/runtime/core.py`、`route_bindings.py` |
| 公开管理、交互提交与话题准备用例 | `src/hivememory/patchouli/application/` |
| 内部业务服务 | `src/hivememory/patchouli/services/`、`control/` |
| 话题时间线上的交互归属与话题池 | `TopicRuntime`（`src/hivememory/patchouli/services/topic_runtime.py`）；测试见 [`test_topic_runtime.py`](../../tests/unit/patchouli/services/test_topic_runtime.py) |
| 存储协调 | `src/hivememory/memory_library/` |
| 推理模型服务与驻留 | `src/hivememory/infrastructure/model_service.py`、`inference_worker.py`、`embedding/`、`rerank/` |
| 领域算法 | `src/hivememory/engines/{perception,generation,retrieval,lifecycle,artifacts,memory_compiler}/` |

## 7. 当前限制与设计张力

- 记忆生成任务和终态 registry 都是进程内状态，只保留最近 100 个终态任务；正常关闭时未执行的工作保存到磁盘、下次启动后继续，已结束任务的快照写进任务历史、下次启动读回，崩溃或强制结束时都丢失，不是持久化 Job Queue；
- 短期话题是每个话题一条只追加的日志，随时落盘、启动时重放，扛住进程崩溃；日志不 fsync，断电可能丢失最后几行；沉淀进度在生成完成时才记下，崩溃或关闭时没有完成的沉淀在重启后重新沉淀，复述已写下记忆的草稿交给查重；
- Interaction/Document Artifact 是可选来源旁路，失败不阻断内容提交；Memory Creation/Version Artifact 是内容提交的强制前置条件，但与 canonical 写入仍非原子事务，后续写入失败可能留下孤立历史记录；
- 中期与长期存储的 archive/revive 是顺序 I/O，不具备跨存储事务；
- 一次性生成沉淀时材料超过折叠阈值，只把较早的轮次折叠成摘要再生成，被折叠的轮次在这次生成中只剩摘要；
- Retrieval 与 MemoryCompiler 已经解耦，但若干过滤字段、预算口径和保留 target 仍存在实现缺口，详见各模块文档；
- `engines/` 仍是代码上的算法目录，不再是独立子系统或并行文档真相源；
- 空闲卸载后的重新加载会让事件循环停顿（onnxruntime 创建会话时持有 GIL）。2026-10-29 在 16 核开发机上实测（以 `/health` 的响应时间估计）：只加载一个模型时最长约 1～2 秒，chat 的预取让两个模型同时加载时接近整个加载时长（约 3.3～3.7 秒）；卸载本身停顿约 0.45 秒。期间其他会话的流式输出与请求没有进展，只有在独立进程中加载才能消除，后续优化见 [Todo](../todo/model-reload-event-loop-stall.md)。预取与重排降级能让 chat 的检索少等，但嵌入模型的等待仍会落在检索或生成上；
- 卸载后的内存归还依赖 glibc 的 `malloc_trim`，只在 Linux（glibc）上验证过，其他分配器或平台上释放的内存可能留在进程内；
- 重排模型未加载的那一次检索不经重排，排序质量下降只在日志中可见。

这些限制属于当前真实边界。未来设计只有在进入 Plans 并落地后，才能改写本目录中的当前能力描述。
