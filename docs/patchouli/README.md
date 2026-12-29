---
title: Patchouli
status: current
owner: patchouli
scope: memory-and-knowledge-subsystem
code_paths:
  - src/hivememory/patchouli/
  - src/hivememory/memory_library/
  - src/hivememory/engines/perception/
  - src/hivememory/engines/memory_compiler/
  - src/hivememory/engines/generation/
  - src/hivememory/infrastructure/inference_worker.py
  - src/hivememory/infrastructure/model_service.py
  - src/hivememory/infrastructure/embedding.py
  - src/hivememory/infrastructure/qdrant.py
related_contracts:
  - docs/contracts/subsystem-contracts.md
  - docs/contracts/routes-and-events.md
  - docs/contracts/mtp.md
  - docs/architecture/boundaries.md
related_docs:
  - docs/workspace/README.md
last_reviewed: 2026-12-29
---

# Patchouli

Patchouli 是 HiveMemory 的记忆与知识子系统。若说 Gateway 决定一条输入应当如何进入系统，Alice 决定一次 Agent run 如何执行，那么 Patchouli 回答的就是另一组更缓慢、也更需要保持连续性的问题：哪些交互应形成长期资产，一条记忆如何被检索和使用，它在被修订、强化、衰减与归档时由谁维护真相。

Patchouli 在公开入口核对本次调用的 `IdentityScope`。例如，[接收交互](../../src/hivememory/patchouli/application/topics.py)要求操作者是目标 Workspace 所有者名下的 `system`，核对后只把归属和业务参数传给使魔。交互中的参与者记录当时谁在场，不参与本次授权。见[身份与授权](../workspace/identity-and-authorization.md#4-操作授权)。

附件工作集由 [Workspace](../workspace/assets.md#3-身份与归属) 管护。交互保留实际使用的附件资料，书库无需接管执行者的工作集。

项目借用“帕秋莉大图书馆”的形象，不是为了把所有记忆逻辑集中进一个万能馆长，而是为了强调知识所有权必须稳定。检索使魔可以找书，感知层可以整理尚未成册的交互，生成链可以提出新书或修订稿，生命周期能力可以决定何时让记忆休眠；但所有会改变长期记忆事实的路径，最终都必须回到 Patchouli 自己的存储、任务和版本边界内完成。

## 当前实现

**Patchouli 正在从零重建，目前有两项业务。**

- **Agent Profile 的管理与解析。** Agent Profile（下文称“图纸”）写明一个 Agent 的名字、人设与模型设置，管理者在 Agent 页编辑它，执行端在运行 Agent 之前按标识取得它。
- **接收交互。** 调用方交来已经结束的一轮交互，并指明放进哪个话题或新开一个，Patchouli 把原文写进这个话题的时间线，再交回它实际所在的位置。

两项业务各自独立，默认都关闭。此外书库还能按配置装配短期进展库与中期记录库，中期还可以带一个检索索引。这两个库没有公开路由；进展的写作已经接到进展库，记忆的生成与检索还没有接到中期记录库（[MemoryLibrary](./memory-library.md#11-短期进展库)）。什么都不选时 Patchouli 只是一个外壳：可以启动、查看健康状态、停止，书库里没有任何库。

同时启用话题与短期进展时，还可以开启**进展规划**与**进展写作**。规划由感知完成：从话题时间线找出新增的原文，对照已写的进展，交回现在可以写成一条进展的各段（[感知](./perception.md#当前实现规划进展生成任务)）。写作按给定范围取已有进展与这段原文，经模型写成一条（[记忆生成](./generation.md#当前实现写成短期进展)）。两者都开、并且开启了周期检查时，Patchouli 按周期**自动加工**：检查交出的任务按话题整批接纳、逐项写成，停机与重启之后从实际写成的位置接着写。这些能力只在 Patchouli 内部的局部总线上提供，不开放公开路由。

**宿主尚未将对话和外部导入接到交互接收入口。** chat 有输出且进入收尾时，进程保存会话原文和执行结局，`topic_id` 为空，随后报告交互交付失败。Import Bus 尚未提供整轮交付。单独启用话题业务不会恢复上述链路，也不会自动判断话题、检索或写入正式记忆。参见[会话与话题的分工](../architecture/decisions/0013-sessions-interactions-and-topics.md)和[外部接入](../architecture/decisions/0011-native-and-external-integration.md)。

本节之后的内容，以及本目录的其他文档，描述的是拆除之前的实现。它们保留下来供重建时核对行为与取舍，其中的代码入口与配置项大多已经不存在，不能当作当前实现。例外是下面七节，它们描述当前实现：[进展怎样规划](./perception.md#当前实现规划进展生成任务)、[进展怎样写成](./generation.md#当前实现写成短期进展)、[进展怎样保存](./memory-library.md#11-短期进展库)、[正式记忆怎样保存与检索](./memory-library.md#12-中期记录系统与派生索引)、[图纸怎样保存](./memory-library.md#15-agent-profile人偶图纸)、[图纸怎样解析](./retrieval.md#24-agent-profile-解析)与[话题怎样保存](./memory-library.md#16-话题库每个话题一份完整的原文)。

### 独立运行与接入宿主是同一个入口

Patchouli 应当离开 HiveMemory 的其余部分也能运行：实验和测试只想观察它的某一项能力时，不必先启动 Gateway、Alice 和 Workspace。所以两种用法都构造同一个 `PatchouliSystem`，它只要两样东西：自己的配置段，以及一条借用的全局总线。选中的能力需要更多依赖时另外给出，缺了在构造时报错：中期检索索引要嵌入模型的配置；进展写作要模型服务，以及把模型选择解析为请求参数的入口；周期检查要周期维护的配置段与一个调度器。下面的例子只启用图纸业务，新建一份图纸，再按标识取回它。

```python
from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.config.patchouli import PatchouliConfig
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.patchouli.system import PatchouliSystem


async def try_agent_profiles(root_dir: str) -> None:
    config = PatchouliConfig.model_validate(
        {
            "agent_profiles": {"enabled": True},
            "memory_library": {"agent_profiles": {"root_dir": root_dir}},
        }
    )
    bus = GlobalSystemBus()
    patchouli = PatchouliSystem(config=config, global_bus=bus)
    await patchouli.start()
    try:
        await bus.request(
            PatchouliRoutes.AGENT_PROFILE_CREATE, agent_id="reviewer", fields={"title": "审查员"}
        )
        profile = await bus.request(PatchouliRoutes.GET_AGENT_PROFILE, "reviewer")
        print(profile.title)  # 审查员
    finally:
        await patchouli.stop()
```

这段代码只写下一个文件，不下载模型，也不需要 Qdrant。换成缺省的 `PatchouliConfig()`，得到的是空的 Patchouli，启停都不创建目录或文件。在完整的宿主里，组合根传入同样的两项，再从 `shared.embedding.default` 补上嵌入配置，交出共享的模型服务、注册表的解析入口、全局调度器与 `scheduler.tasks`，启停交给 `HiveMemorySystem`（[System 组合根](../system/composition.md)）。宿主不知道哪些能力要用模型，没有选用写作时，模型名不在清单里也不影响装配。

其他子系统只导入公开契约 `patchouli/contracts`。导入契约不会连带加载 Patchouli 的实现，包的 `__init__` 因此不导入门面。

### 配置决定装配哪些业务

每项业务在 `patchouli` 配置段里有自己的一节，用 `enabled` 决定是否装配，重启后生效。存储的位置写在另一处，即书库的配置 `patchouli.memory_library`。

| 业务 | 开关 | 数据的位置 |
|:---|:---|:---|
| 图纸 | `patchouli.agent_profiles.enabled` | `patchouli.memory_library.agent_profiles.root_dir` |
| 接收交互 | `patchouli.topics.enabled` | `patchouli.memory_library.topics.root_dir` |
| 短期进展库 | `patchouli.short_term.enabled` | `patchouli.memory_library.short_term.db_path` |
| 中期记录库 | `patchouli.mid_term.enabled` | `patchouli.memory_library.mid_term.db_path` |
| 中期检索索引 | `patchouli.mid_term.index_enabled`，只在记录库选中时生效 | Qdrant 地址在 `patchouli.storage`，嵌入配置由组合根传入 |
| 进展规划 | `patchouli.perception.enabled`，要求同时启用话题与短期进展，缺一项时装配报错 | 没有自己的数据；停顿与积量的阈值写在同一节 |
| 进展写作 | `patchouli.short_term.generation_enabled`，要求同时启用话题与短期进展；一次模型调用的时限在同一节 | 没有自己的数据；模型选择在 `patchouli.llm`，只在开启时解析 |
| 周期检查 | `scheduler.tasks.enable_perception_scan`（默认开启）与检查间隔，只在规划与写作都开启时生效 | 没有自己的数据 |

开关与位置分开，是因为关掉一项业务时，它的数据仍在原来的地方：位置照常保留，再次启用就能接着用，只填位置也不会启用业务。撤下检索索引时记录照常读写，重新启用时按全部记录盘点一次，期间写入的记忆也能搜到。两个正式库的数据库与伴随文件不能互相占用，也不能放进话题目录，这一点在加载配置时按路径检查。

开关只在内部装配中判断一次，决定交给使魔哪些依赖、选出哪些路由。图纸、话题、短期与感知的使魔总是各有一个，随这个实例跨启停复用。进展的控制器例外：它的唯一发起方是周期检查，只在规划、写作与周期检查同时开启时装配。以图纸为例：启用时，内部装配向书库要来图纸库，交给图纸使魔，并选出它的五对局部与公开路由；关闭时不添加图纸库，使魔没有库，这些路由也不选入，图纸目录不会被访问，已有的文件留在原处。因此使魔、书库和请求的处理路径里都没有“业务是否启用”的判断。

路由跟着提供这项能力的库或引擎，而不是使用它的一方：有话题库时，接收、列出归属、时间线扫描与按位置读取可用；有进展库时，已写位置的批量查询可用；开启进展规划才有规划入口，开启写作才有写作入口，装配了控制器才有接纳入口。所以只开话题与短期而不规划时，两座库照常各自读取，别的调用方回读原文也不必开启感知；只开写作时，按给定范围写一条也不需要感知、控制器或调度器。

选出的局部与公开路由在构造时确定，这时两条总线上都还没有这个实例的处理者；什么时候可以请求，由启停决定（见下文“启动、停止与中断”）。

业务开关与单份图纸里的 `enabled` 是两回事：前者决定系统有没有图纸这项业务，后者决定这一份图纸能不能用于执行。

| 部分 | 职责 |
|:---|:---|
| 门面 `PatchouliSystem` | 决定启停的先后，挂载与撤下公开路由，处理启动中断，报告健康状态 |
| 内部装配 `PatchouliRuntime` | 构造并持有局部总线、书库与四个使魔，以及按需装配的进展控制器与周期检查的规格，按配置选用依赖并选出两级路由；只建立依赖，不访问磁盘，选用写作时解析一次模型，构造完成时两条总线上都没有它的处理者。按选出的局部路由挂载与撤下 |
| 路由绑定 `route_bindings` | 把路由契约与提供它的使魔或公开 API 配成一对，不操作总线、不读配置，也不构造组件 |
| 书库 `MemoryLibrary` | 按装配方的要求添加库并持有它们，统一开馆与闭馆；同一种库只能添加一次（[MemoryLibrary](./memory-library.md)） |
| 使魔 `AgentProfileFamiliar` | 图纸业务的规则：合并修改、内置图纸、能否用于执行 |
| 使魔 `TopicFamiliar` | 核对调用方指定的话题、取新话题的摘要，交给话题库登记或写入，一轮已有的归属由话题库判断；也交付时间线的增长与按位置读取的整轮 |
| 使魔 `ShortTermFamiliar` | 交付进展库中各话题已经写到的位置；开启写作时按给定范围取材，经馆长写成一条进展追加进库（[记忆生成](./generation.md#当前实现写成短期进展)） |
| 使魔 `PerceptionFamiliar` | 规划进展生成任务，周期检查时把各 Workspace 的任务交给接纳；经局部总线向另外两个使魔取材，不持有两座库（[感知](./perception.md#当前实现规划进展生成任务)） |
| 控制器 `ProgressGenerationController` | 周期检查的接纳方：每次开馆一份队列与一个消费者，逐项交给短期使魔写作，决定失败之后重试还是暂停这个话题 |
| 馆长 `Librarian` | 单步生成：在时限内调用一次模型，把回复解析成指定的输出结构，不认识话题、队列或任何库 |
| 公开 API `AgentProfilePublicApi`、`TopicPublicApi` | 接收公开路由的请求，经局部总线交给使魔；后者还核对操作身份，只把归属往下传 |

### 一次请求经过哪里

```text
调用方 -> 全局总线 -> AgentProfilePublicApi -> 局部总线 -> AgentProfileFamiliar -> AgentProfileStore -> 图纸文件
调用方 -> 全局总线 -> TopicPublicApi        -> 局部总线 -> TopicFamiliar        -> TopicStore        -> 话题文件与索引
内部调用方          -> 局部总线 -> PerceptionFamiliar -> 局部总线 -> TopicFamiliar、ShortTermFamiliar -> 话题库、进展库
调度器 -> PerceptionFamiliar.scan -> 局部总线 -> ProgressGenerationController -> 工作队列
       消费者 -> 局部总线 -> ShortTermFamiliar -> 话题库、馆长与模型服务、进展库
```

两项业务的分层相同。图纸的管理与解析走同一条路，读写同一份文件，所以管理者保存之后，执行端下一次取得的就是新内容。公开 API 不持有使魔，也不接触存储：以后别的业务要用图纸时，同样经局部总线请求，不需要拿到图纸库。

图纸是全局的，路由不接收身份或 Workspace。管理请求由 Workspace 的 root API 授权，执行端的读取由任务进程或 CALL 的授权负责，都在请求到达 Patchouli 之前完成（[能力层](../workspace/capability.md#3-root-api)）。

### 接收一轮交互

假设用户与 Agent 刚谈完一轮看展的安排。调用方把这一轮封口，也就是把用户消息、Agent 的回复和每次工具调用定稿，此后不再改动，再交给 `patchouli.public.topic.receive`。请求带三样东西：操作身份、目标话题与这一轮的 `Interaction`。

| 目标 | Patchouli 怎么做 |
|:---|:---|
| 一个话题标识 | 追加到这个话题的末尾。话题不存在时拒绝，不改为新开 |
| `NEW_TOPIC` | 为这一轮新开话题并写成第一轮。标题留空，摘要取第一条用户消息的前 500 个字符，没有用户消息就留空 |
| 其他文本，包括空白和写法不规范的标识 | 以“话题不存在”（`ResourceNotFoundError`）拒绝，哪怕这一轮以前已经收下 |

该续接哪个话题由调用方决定，Patchouli 只执行。空白不当作要求新开，因为那更可能是调用方漏填了目标，新开会悄悄多出一个话题。

目标只对还没有归属的一轮起作用。这一轮已经写成，或者本次运行中已经为它确定过话题，就写进原来的话题，不看这次的目标：不存在的话题不报错，要求新开也不建题。确定过话题的情形有两种：一次交付因为存储出错没有确认写成；或者在原文到达之前由使魔的 `determine_topic` 提前确定。后者目前只在 Patchouli 内部提供，没有挂载路由。

**写成之后才返回回执。** `InteractionReceipt` 写明这一轮实际在哪个话题、第几轮、何时首次收下，以及时间线是否因为这次调用多了一轮（`appended`）。调用方要以回执里的话题为准，它不一定是请求的那个。例如这一轮上次已经写进 A，只是回执没有送到，这次改为要求新开或者放进 B，得到的仍是 A 与原来的位置，`appended` 为 `False`，不会多出话题或轮次。

| 遇到什么 | 调用方得到什么 | 可以怎么做 |
|:---|:---|:---|
| 同一交互标识，内容却不同 | `TopicConflictError` | 原记录不变。封口后的内容不能再改，要检查为什么变了 |
| 话题或这一轮属于另一个 Workspace | `WorkspaceMismatchError` | 错误里不带它所在的话题与位置 |
| 写入失败，或暂时无法核对 | `StorageWriteError`、`StorageReadError` 等存储错误 | 结果不明，以相同的标识和内容重交，不会重复写入。话题的原文受损时，要先恢复文件并重新启动 |

没有收到回执，只说明结果不明，重交一次才能确定。同一次运行内，新开话题之后写入出错再重交，仍写进先前建好的话题。停止或重启之后只认已经写成的原文：这一轮已经写成就返回首次的结果；没有写成又要求新开，会另开一个话题，先建的那个作为空话题保留。这些判断都由话题库负责（[话题库](./memory-library.md#16-话题库每个话题一份完整的原文)）。

**只接受系统操作。** 接收交互决定一个 Workspace 的历史里有什么，所以公开 API 要求执行者是这个 Workspace 所有者名下保留的 `system`，否则以 `OperationDeniedError` 拒绝。参与这一轮的 Agent 写在交互里，它是资料，不用来判断权限。

### 启动、停止与中断

同一实例的启停由调用方顺序执行。要中断启动，先取消启动任务并等待它退出。如果在开馆期间并发调用停止方法，原来的启动任务可能在闭馆后恢复执行，重新挂上路由。

启动时先开馆，再挂载局部路由、启动进展的消费者，然后挂载公开路由，最后在调度器上登记周期检查；停止时先撤销周期检查、撤下公开路由，再停下消费者，等它退出之后撤下局部路由、清空感知的观察，最后闭馆。这样，能请求到的时候书库一定可用；公开路由能请求时，它要用的局部路由已经挂好；检查开始时接纳方已经在运行；停止之后，两条总线与调度器上都找不到这个实例的处理者。启用话题业务时，开馆会独占话题库的目录并完成恢复，目录已被另一个实例占用时启动失败；闭馆时释放目录。选中的正式库打不开或格式认不出时启动失败，不换成空库；检索索引离线只让语义搜索报告不可用，不影响启动和其他业务。运行中重复启动没有效果，没有启动过或已经停止时再停止一次也是安全的，停止后的实例可以重新启动。

全局总线是借来的，同名路由再次注册会覆盖原来的处理者。所以挂载之前先核对这一批名称，有一个已被占用就启动失败，一条也不挂，原来的处理者不受影响。停止时只撤下自己挂载的路由。局部总线归这个实例独占，按选出的局部路由逐条挂上、撤下，只挂了一部分时撤下也没有副作用。调度器同样是借来的，也允许同名任务覆盖：登记之前先核对任务键，已有同名任务时启动失败，停止时只撤销自己登记的检查。Patchouli 不启停借来的调度器；宿主先启动 Patchouli 再启动调度器，停止时先停调度器。

启动途中失败或被取消，门面经同一个停止流程撤销自己的登记、撤下已经挂上的两级路由、停下消费者并闭馆，再传出原来的错误或取消，之后同一实例可以再次启动。收尾自己也出错时只写日志（`reason=release_failed`），不替换原来的原因。

图纸、话题与进展的读写、进展规划与周期检查都是同步的，一次请求从进入路由到最后一次读写，中途不让出事件循环，撤下路由时不会有这些请求还在使用书库。同样的理由保证两次同时提交的图纸修改不会互相覆盖，同一轮交互并发交来两次也只写一次。进展写作是唯一要等待的局部路径，它等模型。自动加工时写作都由消费者发起，所以停止时先停下消费者、等已经领取的一项写完，再撤下局部路由与闭馆；停止的调用方在等待中被取消，也要等消费者退出才传出取消。单独组合写作能力、经局部总线直接请求写作的调用方，要等请求退出再停止。

### 没有装配的业务，请求会怎样

只有启用的业务才挂载公开路由。启用图纸时开放五条：新建、修改、列出、删除与按别名解析；启用话题时开放一条，即接收交互（[公开路由](../contracts/routes-and-events.md#24-patchouli-tasks--profiles--topics--readiness)）。请求其余的 `patchouli.public.*` 路由，都以路由未注册失败，包括模型的预热、预取与就绪查询；关闭图纸时，连内置图纸也没有人回答。局部路由同样只随装配了的依赖挂载，停止之后两级路由都不可寻址。不为缺少的能力返回空列表、默认值或“已就绪”，是因为调用方分不清那是查过之后没有结果，还是根本没有人查。

健康状态只报告装配与运行：书库里没有任何库时为 `empty`，装了库时运行中为 `ok`、未运行为 `stopped`，只开进展库这类没有公开路由的组合也一样。它不访问图纸、话题或数据库，不反映个别话题的停用，不报告模型状态，也不承诺语义搜索可用。配置里的 `patchouli.llm` 照常校验字段，只在开启进展写作时解析；`patchouli.storage` 只在选中检索索引时读取。

### 修改时要守住的规则

- 业务开关只在内部装配中判断，书库、使魔与请求的处理路径不检查它。
- 使魔总是构造。路由跟着提供能力的库或引擎，不跟着使用它的一方的开关。
- 进展的控制器只随周期检查装配，自动加工时是写作唯一的调用方；不增加绕过它的公开提交入口。
- 停止时先撤销周期检查、停下消费者，等它退出之后再撤下局部路由并闭馆；只撤销自己登记的周期任务。
- 路由绑定只配对。构造时不注册任何路由，两级路由只在启停中挂载与撤下：先挂局部、后挂公开，撤下的顺序相反。
- 添加库只发生在构造期间；构造途中失败时可以直接放弃这个实例，没有需要收尾的资源。
- 没有真实的处理者就不挂载路由，不为调用方准备占位的回答。
- 图纸的修改从读取到替换之间、接收交互从查重到写成之间，都不能加入等待点；要把文件读写移到别的线程，就要另外防止修改互相覆盖或同一轮写入两次。集成测试会同时提交几次请求来检查这一点。
- 使魔只解释业务选择。需要在重启或重交之后仍然成立的保证放在书库里，不靠使魔按特定顺序调用来兑现。

代码入口：[`system.py`](../../src/hivememory/patchouli/system.py)、[`runtime.py`](../../src/hivememory/patchouli/runtime.py)、[`route_bindings.py`](../../src/hivememory/patchouli/route_bindings.py)、[`application/`](../../src/hivememory/patchouli/application/)、[`services/`](../../src/hivememory/patchouli/services/)、[`control/`](../../src/hivememory/patchouli/control/)、[`engines/generation/`](../../src/hivememory/engines/generation/)、[`local_routes.py`](../../src/hivememory/patchouli/contracts/local_routes.py)、[`library.py`](../../src/hivememory/memory_library/library.py)。测试：启停、装配、两级路由与周期登记见 [`test_system.py`](../../tests/unit/patchouli/test_system.py)，控制器见 [`tests/unit/patchouli/control/`](../../tests/unit/patchouli/control/)，独立运行、进展的规划、写作与周期加工见 [`tests/integration/patchouli/`](../../tests/integration/patchouli/)，完整宿主中的管理与执行见 [`test_agent_profile_management.py`](../../tests/integration/system/test_agent_profile_management.py)，宿主中的进展写作见 [`test_patchouli_generation.py`](../../tests/integration/system/test_patchouli_generation.py)；导入契约不加载实现由[包分层测试](../../tests/unit/architecture/test_package_layers.py)守护。

## 1. 设计定位

### 1.1 Patchouli 拥有什么

Patchouli 当前拥有：

- 活跃话题的驻留工作集（WorkingSet）与短期内容存储；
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

- [MemoryLibrary 与存储层](./memory-library.md)：短期、中期、长期和 artifact store 的所有权与状态转移；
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
