---
title: Data Model and Mutability Boundaries
status: current
owner: project
scope: domain-models-snapshots-runtime-state-and-boundary-projection
code_paths:
  - src/hivememory/core/models/
  - src/hivememory/core/protocol/
  - src/hivememory/workspace/assets/
  - src/hivememory/gateway/workflow/
  - src/hivememory/memory_library/
  - src/hivememory/workspace/intents/
  - src/hivememory/system/services/import_bus/models.py
related_contracts:
  - docs/contracts/subsystem-contracts.md
  - docs/contracts/routes-and-events.md
related_decisions:
  - docs/architecture/decisions/0001-data-model-mutability-and-boundary-projection.md
related_docs:
  - docs/workspace/README.md
  - docs/architecture/boundaries.md
related_inventories:
  - docs/governance/baselines/data-model-phase-i-inventory.md
last_reviewed: 2026-12-22
---

# 数据模型与可变性边界

HiveMemory 的数据模型首先服务于一个长期目标：把记忆从对话日志中的片段变成可以检索、阅读、演化和追溯的知识资产。这个目标既要求模型表达语义，也要求系统知道谁有权修改一份状态、何时形成稳定快照，以及跨子系统传递的对象是否仍会被原所有者改写。

因此，本项目不采用“所有模型一律冻结”的形式主义规则。MemoryAtom、话题 buffer、Gateway 请求状态和 Agent 执行进度处于不同生命周期；把它们都改成不可变对象，不会自动建立正确的所有权。当前设计按模型角色选择可变性：值对象、事件和读取快照倾向于递归不可变；实体、聚合与请求级运行状态可以受控可变；跨边界时则投影为与内部实体脱钩的 DTO 或快照。Workspace 的身份坐标遵循同一原则：`ActorIdentity`、`WorkspaceIdentity` 与 `IdentityScope` 是不可变值对象；操作 scope 只到资源 owner 的公共边界，记录与任务独立保存归属和需要的发起者。资源实体仍由各自领域 Store 所有，具体归属与寻址规则见 [身份与授权](../workspace/identity-and-authorization.md#5-资源归属与寻址)。

本文描述当前已经成立的边界，并记录仍然存在的引用泄漏与冻结深度问题。后续规范化工作见[数据模型可变性治理](../governance/data-model/mutability.md)。

## 1. MemoryAtom：语义事务与冰山结构

HiveMemory 不把固定 token 切片或整段 session 直接当作长期记忆。MemoryAtom 试图表达一个相对自包含、能够被独立判断和复用的“语义事务”：它可以是一条事实、一个代码资产、一项用户偏好，也可以是一段需要保留来源的经验结论。

这个粒度不是“只保存最终答案”的机械清洗规则。原始过程里可能包含决定结论可信度的证据、失败尝试和约束；系统应把适合工作上下文的精炼内容与可追溯的原始材料分开，而不是为了降低 token 成本删除证据。由此形成了延续至当前模型的冰山结构：

- `index` 是水面上的检索视图，保存 title、summary、tags、type 等用于发现记忆的信息；向量不在原子中，由派生的向量索引从这些字段编译的文本计算；
- `payload` 是 Agent 真正消费的主体内容，保存结构化正文与 append-only 的 artifacts 聚合（引用、生命周期事件、冷存储定位）；Agent Profile 不是记忆，不在 MemoryAtom 中（[MemoryLibrary](../patchouli/memory-library.md#15-agent-profile人偶图纸)第 1.5 节）；
- `artifacts`（payload 内）通过 `ArtifactRef` 引用原始输入与版本历史，使精炼结论仍能回到证据；
- `meta` 保存归属与读取策略（`workspace_identity`/`access_policy`）、结构化来源（`provenance`）、内容修订序号（`version`）与生命周期动态状态（`lifecycle`）四类互不替代的治理信息；

Index 与 Payload 分离，解决的是“适合检索的摘要”和“适合阅读的内容”并不相同。Artifacts 再与 Payload 分离，则是为了避免上下文默认携带所有原始材料，同时保留检查、审计与未来重新解释的可能。这个结构只说明数据职责，不保证当前检索只嵌入 index，也不意味着所有 artifact、版本回档或来源反查能力都已完整实现；这些事实以 Patchouli 当前文档为准。

Memory type 是系统对“这份资产应如何被使用”的结构化提示，tags 则是开放的语义描述。两者正交：type 不能退化为任意标签，tags 也不能替代代码对类型的行为约束。旧设计中的固定类型表已经演进，当前枚举和实际消费者以 `core/models/memory.py` 与 Patchouli/Alice 文档为准。

## 2. 模型角色与目标策略

| 角色 | 当前/目标策略 | 传播边界 |
|:---|:---|:---|
| Value Object | 字段和受支持的嵌套数据递归不可变 | 可以跨边界共享 |
| Domain Event | 创建后不修改；变化产生新事件 | 可以跨边界共享 |
| Snapshot / Read Model | 与源实体脱钩、递归只读 | 推荐作为读取结果 |
| Public Request / Result DTO | 默认只读；流式累积必须明确例外 | 只传契约字段 |
| Entity / Aggregate Root | 由唯一所有者受控修改或版本化更新 | 不传播内部引用 |
| Runtime State / Builder | 请求内可变、生命周期有限 | 不跨请求长期持有 |
| Persistence Model | 服从存储映射需要 | 经 mapper/投影进入领域边界 |

“冻结”不是单一保证。本文使用以下四种明确口径：

- `mutable`：对象可在其生命周期内修改；
- `controlled mutable`：只有声明的所有者可以修改；
- `shallow frozen`：只能阻止替换外层字段，内部对象仍可能可变；
- `deep immutable`：受支持的整个对象图都不能原地修改。

字段使用 Pydantic `frozen=True` 或 frozen dataclass，只能证明字段引用不能重新赋值。若内部仍是 list、dict、`Any` 或可变 Pydantic model，就不能称为递归不可变。

## 3. 当前不可变基础设施

`core/models/immutable.py` 提供 `FrozenDict`、`freeze_value()` 与 `freeze_mapping()`。当前递归范围是 JSON 风格 mapping 和 sequence：嵌套 mapping 转为 `FrozenDict`，list/tuple/set/frozenset 转为 tuple，标量直接保留。

这个工具不会自动冻结自定义对象或任意 Pydantic model。把可变对象放进 `Any` 字段后再调用 `freeze_value()`，仍然可能保留同一引用；`FrozenDict` 也只承诺拒绝常见写操作，不承诺可哈希。公共模型必须根据实际嵌套类型判断保证，不能只看构造函数是否调用了 freeze helper。

当前形成较完整不可变链路的模型包括：

- `ActorIdentity` 与仅含两个字符串的 `ExecutionLabels`；
- `TurnEvent`、`TurnRecord` 与 `LogicalBlock`（字段见第 4.9 节）；
- 话题时间线的 `Interaction`、`Topic`、`TopicInteraction` 与 `TopicRecentInteractions`（第 4.3 节）；
- `TopicData`、话题池列表项 `TopicListItem` 与相关展示值对象；
- Gateway 的公共 decision / command outcome 及多项私有分析结果；
- PendingAtom 领域中的 `WriteFocus`、`UpdateFocus`、`RuntimeScope`、`PendingAtomSnapshot` 和 `PendingAtomMaterializeTask`。

它们通常以重新构造、tuple 聚合或 `model_copy()` 生成新值。Pydantic 的 `model_copy(update=...)` 不会完整重复构造时的字段验证，因此带有业务语义的变化仍应逐步收敛到命名方法或明确的转换器；`TopicData` 已经收敛为只经两个写函数以完整构造产生新快照（第 4.3 节）。

## 4. 受控可变与快照投影

### 4.1 Workspace 坐标与资源键

Topic 以全局唯一的 `topic_id` 标识；公共 route 通过 `IdentityScope + topic_id` 访问，Patchouli 内部（话题使魔、话题运行时与话题库）使用 `belong_to: WorkspaceIdentity + topic_id`。一份话题库服务全部 Workspace，每次操作都给出归属，只访问这个 Workspace 的话题；每个 Workspace 的时间线保存在自己的目录中，打开目录时以首条建立记录核对完整的归属。

`IdentityScope` 只表达一次操作中的 actor 和 Workspace 事实，不把请求、任务或 trace 状态塞入公共身份模型。Topic、Memory、Artifact 和 WorkspaceAsset 的资源访问在相应领域边界组合 WorkspaceIdentity 与资源 ID；其中 `topic_id` 仍按全局唯一身份生成和校验，Workspace 归属由底层存储边界校验。物理复合键本身不复制实体，也不改变由 Patchouli 或 System Store 负责的生命周期。

`WorkspaceAssetStore` 是 workspace 的进程内唯一 working set，由 System 装配；资产的 opaque ref、representation 与 lease 只在该 Store 的生命周期内有效。它不属于通用缓存、队列或事件对象图；关闭时由 System 在 Patchouli drain 完成后清空。其旧 scope 端口是当前迁移例外（见 [WorkspaceAsset](../workspace/assets.md#3-身份与归属)）。共享 runtime 的记录与后台工作 payload 携带独立身份字段，公开 route 参数仍可携带操作 scope；两者都不因模型中有 Workspace 字段而自动形成一套按 Workspace 分区的可变状态。

### 4.2 Gateway 请求状态

`GatewayExecutionState` 是有意可变的请求级状态，仅由 `GatewayWorkflow` 创建和持有。Step 通过 `GatewayStepResult` 提交更新，由 workflow 校验字段、提交顺序和 finalize 边界；最终只投影为公共 `GatewayProcessResult`，不把内部 state、fallback 细节或 snapshot 暴露给下游。

`GatewayStepResult.updates` 当前只以 `MappingProxyType` 冻结顶层 mapping，嵌套值是否只读依赖各 Step 自己的输出约束。它是私有提交信封，不是通用深度不可变容器。

### 4.3 Topic 实体与读取模型

话题时间线（[MemoryLibrary](../patchouli/memory-library.md#16-话题时间线独立保存的交互原文)第 1.6 节）上的值都是冻结模型。`Interaction` 是一轮封口之后不可变的交互，时间线保存的单位（第 4.9 节）；`Topic` 只有话题的身份、Workspace 归属、建立时间与可以更新的标题、摘要，不持有交互集合、驻留状态或记忆加工进度；`TopicInteraction` 是时间线上的一轮，在交互之外带上时间线首次收下它时确定的话题、话题内位置与首次接收时间，重交不改变这三项。Gateway 查询分析读到的选中话题背景 `TopicRecentInteractions` 是话题当前的元信息与时间线上最近至多若干轮交互，只是话题的一段原文，不是完整的话题数据。话题池列表的一项是 `TopicListItem`：读取时取得的概况、末轮节选、进展条数与末条正文；单个话题的详情是 Patchouli 契约中的 `TopicDetail`：概况、末轮与所用模型、全部进展与未整理的最近几轮。两者都在读取时由应用服务组装，彼此没有继承或包含关系，不回写话题，也不跨请求缓存；进展的几项为空表示这一次拿不到，不表示零条或已经整理完（[Patchouli](../patchouli/README.md#35-读取话题概况增量与按位置回读)第 3.5 节）。追加、查重与元信息更新都由时间线 Store 执行，调用方只拿到新构造的值。

开发线上的进展以进展条目 `ProgressEntry` 保存在独立的短期库（[MemoryLibrary](../patchouli/memory-library.md#11-短期进展条目)第 1.1 节）：一条是话题在一段连续整轮上的进展，以 Workspace、话题与编号定位，记着正文、写成时间、覆盖的首末位置、首末两轮的交互标识与末轮最后一个事件的原始序号；同一话题的条目从 1 起连续编号、覆盖的范围首尾相接，正文非空，写成后不改写。Workspace 归属不在条目中，每次存取另行给出。

下面描述的 `TopicData` 是上一个基线中短期记忆的读取值，保留不装配的中期生成、记忆编译器与服务端模型仍在使用它；开发线上交互不再写进话题日志（见 [Patchouli](../patchouli/README.md)）。

上一个基线中，每个话题是一条只追加的日志（一个 JSON Lines 文件），话题上发生的事各记一条；`TopicData` 是由日志依次套用每条记录组装出来的读取值，读取方只拿到不可变的 `TopicData` 或 `TopicSnapshot`。日志的存储与编排已经从生产代码中删除，记录与套用函数只留在 Lab 的 `hivememory_lab/legacy/topic_log.py`，供离线读取旧日志。

`TopicData` 只存两份原始数据：按接收顺序、只追加的交互记录 `interactions`（`LogicalBlock` tuple），与每次折叠追加一条的折叠记录 `folds`（`TopicFold`：被折叠的块标识、这一次折叠的摘要与折叠时间）。话题只由折叠记录推出折叠到第几轮（`folded_until`），不提供折叠之后的视图：读折叠摘要的只有一次性生成，它在沉淀任务里由冻结的交互与折叠记录自己推出材料。`total_tokens` 是全部交互的 token 估算之和，`TopicSnapshot` 的 `block_count` 是收到的交互轮数、`total_tokens` 同样统计全部交互，折叠不让它们变小。构造时校验全部折叠记录依次拼接等于交互记录开头同样数量的块标识；模型拒绝未声明字段。话题的四个“处理到第几轮”的位置并排在读取值上：`interaction_count`、`folded_until`（由折叠记录推出）、`recorded_until`（由进展记录推出）与字段 `settled_until`（日志中 `settled` 记录的 `interaction_count` 套用而来），彼此独立推进。进展记录 `progress_record`（`TopicProgressEntry` tuple）是对交互记录的整理，只往后追加，构造时校验各条依次覆盖交互记录中相邻的区间；`TopicSnapshot` 带出进展记录、还没有整理的轮数与其中最近至多 3 轮的节选（`TopicTurnExcerpt`），以及最后一轮的节选（`last_turn_excerpt`，同样的截法；进展记录覆盖到最后一轮时也带，供话题路由的候选菜单）。语义与理由见[短期记忆](short-term-memory.md#3-基本概念)。

“不可变快照 + 单写者编排”是当前最清晰的聚合边界：调用方可以观察话题，但不能通过读取结果改写 Store 内部状态（frozen 模型 + adapter 原样返回存储实例）。新增追加、沉淀、退役、删除或摘要更新行为时，应继续由 Patchouli 所有者执行，不能把可变实体直接返回给 public route。新值只以完整构造产生，不用 `model_copy`，构造校验因此不会被绕过。

### 4.4 PendingAtom 状态机

`PendingAtom` 是 workspace 登记持有的可变记录，分开保存 `belong_to: WorkspaceIdentity`、`from_actor: ActorIdentity` 与只作观测关联的 `process_id`、`thread_id`（发起写入的任务进程与执行线程，回读与授权不读取它们；外部 harness 经 MCP 的请求级提交没有进程与线程，二者为空）；不再保存 `identity` 或 Alice 的 `runtime_scope`。登记即进入 MATERIALIZING，随后推进为 SETTLED、FAILED 或 CANCELLED，三者都是终态；FAILED 可带生成侧失败事件的原因码 `failure_reason`。登记在正常关闭时写盘、启动时读回，句柄自登记起保留 7 天（默认）后删除，过期不是状态，只是读取时的解析结果（[读取视图与写入意图](../workspace/read-view-and-write-intents.md#31-写盘读回与保留期)）。UPDATE 的 `UpdateFocus` 带登记时基础原子的内容版本 `base_version`，只作记录，不参与写回判断。

登记与解析器均交付深复制结果，调用方修改返回对象不会改写权威登记或缓存。`ReferenceResolution` 是 core 中立 dataclass，携带逐项状态、独立的 pending/atom 与结算视图；redirect 目标不可读时清空引用并省略 pending，避免 UPDATE focus 泄露基础 UUID。actor API 提交携带登记标识与内容的 `MemoryIntent`，物化任务由 Patchouli 意图服务内部构造，独立携带归属与发起者。

### 4.5 可变累积后冻结

Alice 在请求内用 `ExecutionProgress` 等对象累积事件，一轮结束、封口之后，root API 以封口载荷构造冻结的 `Interaction` 交给话题时间线。Builder/Accumulator 在有限生命周期内可变，完成后产出稳定快照，是合理边界；累积器不应跨 run 传播，也不需要为了形式统一而冻结。

### 4.6 身份收敛与读侧兼容投影收口

领域模型中的 actor / owner 语义遵循统一约定：actor 语义使用 `ActorIdentity`，owner 语义使用 `WorkspaceIdentity.owner_user_id`。公开操作以 `IdentityScope` 进入资源 owner，Patchouli 在公共边界将其拆为 `belong_to` 与 `from_actor`，内部服务、五个引擎和存储不再接收或重建 scope；交互提交由系统执行，交互的参与者写在交互本身（`Interaction.identity`），不取 scope 的 actor，scope 只给出交互的归属；`system` 是非 Agent 来源的保留 actor，不得成为 `MemoryAccessPolicy.target_agent_id`/`target_team_id`。

| 载体 | 保存的身份事实 | 寿命与用途 |
|:---|:---|:---|
| `ActorIdentity` | `user_id`、`agent_id`（必填）、可选 `team_id` | 不含 session 或运行关联 ID；模型没有默认身份，`TurnRecord`、`GenerationTurn` 等携带它的模型也由构造方显式给出 |
| 工作 actor（`WorkingActor`） | 认证通过的 principal、actor 与驻留 Workspace | 冻结的普通值；由认证一侧构造，只在进程记录、线程记录、入口与 Import Bus 的调用链中持有，交给操作授权者；不写入记录、事件或 DTO（[认证与访问登记](../workspace/authentication.md#3-工作-actor)） |
| `IdentityScope` | 操作执行者 + 目标 Workspace | 一次操作调用链；不写入记录或后台任务 |
| `ExecutionLabels` | 只有 `agent_id` 与 `workspace_id` 两个观测字符串；拒绝额外字段 | 进程级标签在注册认证通过后创建一次，CPU 清单与运行事件共享；线程描述携带线程自己的标签（主线程与注册标签相同，CALL 子线程为被调用方与注册时的 workspace），frame 取所属线程的标签；不用于授权 |
| 线程描述（`ThreadDescriptor`） | `thread_id`、观测标签、图纸 `AgentProfile` 与操作快照；不含工作 actor | 线程表在派生时生成并冻结，随执行线程交给 CPU；快照只供提示词与执行策略 |
| 线程句柄（`ThreadHandle`） | 只有 `process_id` 与 `thread_id`（`main` 或 `child-N`），用于定位，不含身份 | 线程表登记线程时创建，按对象身份核对，标识相同的另一个句柄被拒；与线程描述一起作为执行线程交给 CPU 驱动。线程的工作 actor 留在线程表的线程记录中：主线程为进程的执行者，CALL 子线程为同一用户、经准入的被调用方 |
| `Interaction` | `identity`（这一轮的参与者）；不含归属 | 交给话题时间线的封口交互；归属由提交时授权的 scope 给出，时间线按 Workspace 分别保存 |
| `MemoryGenerationTaskSpec` / `MemoryGenerationTask` | 必需的 `belong_to`、`from_actor` | 生成输入与对外任务快照；归属用于观察与取消检查 |
| `PendingAtomMaterializeTask` | 必需的 `belong_to`、`from_actor` | Patchouli 意图服务根据 `MemoryIntent` 与当次授权身份构造的内部只读生成请求 |
| `TopicSettleMaterial` / Topic lease | `belong_to` | 沉淀材料与占用；不保存最近访问者 |

手动与后台 SETTLE 的发起者统一由 `system_actor_for_workspace()` 构造：Workspace owner 用户、`agent_id="system"`、`team_id=None`。参与内容的 Agent 只记入贡献者；WRITE/UPDATE 保留提交 Agent 的身份。资源授权只使用目标归属与当次发起者的 policy，不使用资源来源或贡献者字段。

当前已经落地的事实：

- `InteractionTurnSnapshot` 的执行者身份由单一 `actor_identity: ActorIdentity` 承载，不再平铺 `user_id/agent_id/team_id` 三元组；旧平铺 JSON 的读取升级分支已随 V1 存量数据迁移完成而删除，缺 `actor_identity` 的记录反序列化 fail closed，历史记录只能通过迁移工具的 canonical replacement 访问。
- `ActorIdentity.session_id` 已删除；历史 Artifact 中 actor 的额外 `session_id` 字段按 Pydantic 的额外字段忽略行为读取，重新输出时不保留。Chat 请求体使用 `session_id` 绑定会话资源；它仍不构造身份，交互提交使用进程关联。
- generation codec 的 `schema_version` 为字符串 `"1.1"`，归属与发起者分别 round-trip；进程内队列只注册当前版本，不提供旧任务 scope payload 的兼容重放。
- V1 存储数据迁移与 legacy 兼容分支删除已完成：Memory payload 只接受 schema v2（`decode_memory_payload` 不再解释缺 `schema_version` 的记录），检索过滤只按 canonical owner/workspace 投影与 v2 actor read policy（`meta.user_id` OR 分支与 legacy visibility 分支已删除），ArtifactStore 不再把仅含 owner 字段的历史文件解释为 `main_workspace` 归属。迁移报告与旧新 ID 映射见归档 Plan（[v0.6.2 V1 Memory Legacy 迁移](../archive/plans/v0.6.2-v1-memory-legacy-migration.md)）。
- 读侧兼容属性已收口：`TopicData.user_id`、沉淀材料的 `user_id`、`StreamMessage` 的 `user_id/agent_id/session_id` 兼容 property 与 `ActorIdentity.buffer_key` 已删除；`ExecutionFrame` 与 `MTPExecutionContext` 不再派生 `.identity` 或 `identity_scope`。`RuntimeScope` 与 `CPUInputManifest` 只保存 `labels: ExecutionLabels`，资源身份由线程记录的工作 actor 与逐次授权决定，CPU 只持有不透明的线程句柄。
- Import Bus 的 `ImportConversationKey` 由认证通过的参与者平铺的 `user_id`、`agent_id` 与外部 `source`、外部会话标识组成，只作进程内串行门的稳定命名域，不解释 scope 对象、不参与授权；`MemoryAccessPolicy` 对 `PUBLIC/PRIVATE/TEAM` 的 target 组合校验在模型层完整执行，管理读取（owner-management 语义）跳过 actor 可见性过滤但保留 ownership hard boundary。

### 4.7 Memory schema 2.1 与受控写入（v0.7.0 A2-P）

Memory 持久化契约已收敛到 schema `"2.1"`（codec 只解码 `"2.1"`，fail closed；旧整数 `2` 存量已于 2026-09-23 全量迁移，兼容入口已移除）：

- `meta.provenance`（`MemoryProvenance`）与 `meta.lifecycle`（`MemoryLifecycleState`：access_count、last_accessed_at、event_vitality_boost、vitality_score、confidence_score、verification_status、decay_anchor_at）取代旧平铺字段；`session_id` 与 `payload.history_summary` 已从 schema 删除；可版本化的 Agent Profile 内容位于 `payload.agent_config`。
- 四个时间字段职责互不替代：`created_at` 仅创建时设置；`updated_at` 仅由实际内容修订推进；`lifecycle.last_accessed_at` 记录最近访问/引用；`lifecycle.decay_anchor_at` 是遗忘衰减唯一基准（创建时等于 created_at，CITATION 与内容修订推进）。全部持久化时间为 UTC-aware，naive 值在模型校验与 codec 边界 fail closed；领域模型开启 `validate_assignment`，就地赋值同样执行约束。
- 写入口只有两类：完整内容提交（`MemoryGenerationFamiliar` 构造完整原子，经中期存储 `upsert` 提交，合并经 `commit_merge` 在一个事务内写回保留记忆并删除被吸收记忆；版本记录是成功前置条件，是否重算向量由提交后的索引同步判断）与受限局部更新（`MidTermMemoryStore.patch_payload()`，仅允许 `meta.lifecycle.*` 白名单字段与 `meta.access_policy` 整体替换，不写版本）。访问、反馈、评分、策略修改不得走整原子回写。
- 中期记忆的真相保存在记录系统（一个 SQLite 文件）中：每条一行，保存完整原子的 canonical JSON 与活跃/休眠状态，提取列由同一个原子派生；向量索引只存预过滤投影与向量，从记录系统派生、可以随时重建。`MemoryAtom` 不再有 `relations`：它从未被写入或读取，与记录系统一起删除（[MemoryLibrary](../patchouli/memory-library.md#12-中期记录系统与派生索引)第 1.2 节）。
- 版本历史由 schema `"2"` 的 `MemoryVersionArtifact` 承载，`snapshot_before/after` 直接嵌入捕获时完整原子的 canonical JSON；旧裁剪快照模型已删除。生成的内容版本另带 `cited_segments`：模型引用的交互段，每段是轮次标识加首尾都包含的事件序号区间（`CitedSegment`），只留在版本记录中，不进入原子与 `ArtifactRef`（[Artifacts 与来源追踪](../patchouli/artifacts.md)）。

事实细节与失败语义见 [MemoryLibrary](../patchouli/memory-library.md)、[Memory 生命周期](../patchouli/lifecycle.md)、[Artifacts 与来源追踪](../patchouli/artifacts.md)与[记忆生成](../patchouli/generation.md)。


### 4.8 ConversationSession 与轮次结局

会话摘要包含 `session_id`、`belong_to`、标题、创建/更新时间、轮数和当前认领的 `active_process_id`；完整读取增加 `turns` 和可空的 `compaction_checkpoint`。`ConversationTurn` 位于 `core.protocol.models`，包含 `interaction_id`、`agent_id`（标签）、`payload`、`topic_id`（交互实际所在的话题，交互没有写成时为空）、`created_at`。服务仅在同步操作中更新内部记录，对外交付嵌套深复制的快照，防止 frozen 外壳中的可变 payload 泄漏。

`InteractionPayload.outcome` 与 `TurnRecord.outcome` 均为 completed/cancelled/failed，默认 completed；`GenerationTurn` 继续传递结局以注明中断材料。会话保存完整交互，CPU 清单的 `session_history` 是本会话全量快照，Gateway 的 `GatewaySessionTurn` 只投影用户与助手文本以及该轮实际所在话题的 `topic_id`（只供话题路由失败时续接上一轮）；二者都不含工作 actor。资源生命周期见 [会话资源](../workspace/sessions.md)。

`SessionCompactionCheckpoint` 同置 `core.protocol.models`，冻结产生方、版本、两个覆盖游标、摘要、引用 tuple 与时间；字段规范见[子系统契约](../contracts/subsystem-contracts.md#421-会话压缩检查点)。它是会话旁挂的执行视图，不进入 `InteractionPayload` 或交给话题时间线的 `Interaction`；旧会话没有检查点时按原文重放。

### 4.9 交互记录：TurnEvent 与 InteractionPayload

一轮 Agent 交互只有一份记录：有序的 `TurnEvent` 集合（`core/models/interaction.py`）。Alice 的 MTP 指令与外部 harness 的工具调用汇入同一套下游；事件、动作与轨迹若各存一份，读取方会从不同的表达解析出不一致的结果。因此事件集是唯一的内容事实，载荷与逻辑块不保存由它派生或与它重复的表达，对事件的解析只在感知层进行一次（[感知](../patchouli/perception.md)）。两种来源写出同形的事件：字段含义相同，来源之间真实存在的差异只体现为取值，读取方不判断来源。

| kind | content | 可以携带的字段 |
|:---|:---|:---|
| `user_message` | 用户消息 | — |
| `assistant_message` | 助手正文的一段 | `response_index` |
| `thought` | 思考正文 | `response_index` |
| `subagent_message` | 被委托的子 Agent 结束时交回执行者的消息原文 | — |
| `tool_call` | 调用原文：MTP 为指令片段，结构化调用为空串 | `response_index`；`action_id`（必填）、`verb` 或 `tool_name`、`targets`、`tool_args`；结局 `status`、`result`、`produced_aliases` |

一次工具调用与它的结局是同一个 `tool_call` 事件，读取方不需要配对。`subagent_message` 由外部 harness 的导入写出（当前是 dsh 插件，取子 Agent 的结算通知，[Import Bus](../system/import-bus.md#93-轮次的切分与映射)第 9.3 节）：子 Agent 的过程不进入交互记录，它交回的最终输出作为这一轮的一步保留。它不是用户消息，也不计入回复正文。字段语义：

- **`content`**：执行者写出的原文，重放据此还原。MTP 调用事件只存指令片段，指令前的正文只在它前面那条 `assistant_message` 中。对调用的解读只看结构化字段；MTP 指令无法解析时只有原文，`verb` 与 `tool_name` 都为空。
- **`action_id`**：一次调用的标识，轮内唯一。MTP 为 `action_{iteration}_{sequence}`，Claude Code 为 `tool_use.id`；CALL 回填按它找到挂起的调用。
- **`verb` 与 `tool_name`**：二者互斥，回答“调用了什么”。`verb` 是 HiveMemory 能力（SEARCH、READ、RUN、WRITE、UPDATE、CALL），外部 harness 经 HiveMemory 的 MCP 工具检索、读取、写入与更新时同样写动词；`tool_name` 是外部工具的名字。动词是封闭词表、工具名是开放词表，两者会重名（Claude Code 有 `Read`、`Write` 工具），所以不合并为一个字段。
- **`targets` 与 `tool_args`**：`targets` 是动词的作用对象（READ 的 alias，RUN 的工具或代码记忆，UPDATE 的记忆，CALL 的 Agent；SEARCH 与 WRITE 为空），只能与 `verb` 同时出现；`tool_args` 只放作用对象以外的参数，SEARCH 的查询在 `tool_args["query"]`，构造时递归冻结。
- **`status` 与 `result`**：调用的结局与执行者收到的返回原文，同时出现或同时为空。`status` 取 `success`、`ack`、`error`、`cancelled`：MTP 取回填的响应状态（`warning` 从不作为状态出现，CALL 挂起不写入状态），外部工具为 `success` 或 `error`。
- **没有结局**表示结局没有记录：执行者拿到结果之前被取消或失败，或来源没有记下结果——Claude Code 的会话记录有时只记下同一条消息并行发出的多个调用中最后一个的结果，模型其实收到了全部结果。因此没有结局不等于调用没有完成，读取方不作这样的断言。
- **`produced_aliases`**：本次调用产出的 alias。WRITE、UPDATE 的 ACK 为 pending alias，CALL 为子帧回填的产物；只在有结局时出现。
- **`response_index`**：事件来自本轮第几次模型响应，从 1 起，只在模型产生的事件（助手正文、思考与调用）上；用户消息与子 Agent 交回的消息不带。一次响应是模型的一次生成，可能带正文与思考，以及它发出的若干调用。它让记忆能指回一轮中的具体位置：一轮常有几十上百次调用，只引用到轮次时同一轮产出的多条记忆全都指向同一处；思考撑不起这个边界，Claude Code 的大多数响应只有思考签名、没有思考正文，而响应边界总是存在。写出方的取值见 [Agent Runtime](../alice/agent-runtime.md)与 [Import Bus](../system/import-bus.md#93-轮次的切分与映射)；来源没有记下响应边界时（Codex，以及加入这个字段之前的记录）整轮都不带。

单个事件的字段规则在构造时校验：字段只出现在允许它的种类上，调用必带 `action_id`，`verb` 与 `tool_name` 不同时出现，`targets` 只随 `verb` 出现，结局字段成对出现。结局晚于调用到达时（Alice 的 CALL 挂起后回填），由 `TurnEvent.with_outcome` 返回带结局的新事件替换原事件，序号不变；它只对没有结局的调用进行，已有结局时显式失败，避免把两次返回记到同一个调用上。事件集因此不是严格只追加的：没有结局的调用至多在执行者自己的累积列表中被替换一次，封口之后事件集不再改变。

一轮事件集的不变量由 `validate_turn_events` 校验：首个事件是序号 0 的用户消息，且一轮只有这一条用户消息；序号轮内唯一、严格递增；调用的 `action_id` 轮内唯一；响应序号全有或全无（只要有一个事件带它，全部助手正文、思考与调用都带），并随序号单调不减。`InteractionPayload` 构造时执行这项校验，Import Bus 在请求校验阶段提前执行同一校验；违反时显式失败，不修补。封口在执行方只交出回复正文时补写的助手正文取本轮最后一个响应序号，本轮没有响应序号时不带。

话题时间线保存的封口交互（`Interaction`，`core/models/interaction.py`）沿用同样的事件，只校验其中共同的规则（`validate_event_order`）：事件非空，序号非负且严格递增，保留来源的起点与间隔；它不要求以用户消息开头，因为一轮可以由后台唤醒引发。它的保存与读回见 [MemoryLibrary](../patchouli/memory-library.md#16-话题时间线独立保存的交互原文)第 1.6 节。

`InteractionPayload`（`core/protocol/models.py`）只以 `turn_events` 表达交互内容，其余字段是本轮结局 `outcome`、执行者实际使用的模型 `model_used` 与实际进入上下文的附件 `used_attachments`，它们不是对事件的解析。用户消息与回复正文是从事件读取的只读属性，不保存、不序列化：`user_message` 取序号 0 的用户消息，`reply_text` 把全部助手正文按序号以空行拼接（没有助手正文时为空串）；执行者交给交付方的最终回复由执行者自己组装，不受它影响。Gateway 的改写查询不进入载荷；载荷拒绝额外字段。

`TurnRecord` 是感知层写入话题的单轮记录，只有结局、`turn_id`、产出本轮的 actor（由构造方显式给出）与事件集 tuple。`LogicalBlock` 包装一条 `TurnRecord`，另有块标识、写入时间与对本轮渲染材料估算的 `total_tokens`；它的 `user_message` 与 `reply_text` 同样从事件读取，不另存。

## 5. 当前仍然可变或仅浅层冻结的区域

以下对象尚不能宣称具有统一的递归不可变保证：

| 区域 | 代表对象 | 当前风险/理由 |
|:---|:---|:---|
| 记忆领域 | `MemoryAtom` 及 meta/index/payload/artifacts | 多层 list/dict 与模型仍可直接修改；写入口已收敛（完整提交经 Familiar、动态状态经 patch 白名单），但读取方拿到的仍是可变对象，依赖调用方不改写 |
| 通用协议 | `RetrievalRequest`、`CPUInputManifest`、`CPUExecutionResult`、`InteractionPayload` | 公共 DTO 与运行结果仍含可变 list/model；冻结的 `ExecutionLabels` 不使整个清单递归不可变 |
| 操作请求 | frozen `OperationRequest[R]` 及六种具体请求 | 请求外壳不可重新赋值，tuple 参数只读；`RetrieveRequest.filters` 等嵌套模型仍按自身可变性处理 |
| Alice Runtime | frame、progress、generation result | 请求级累积状态有意可变，但所有权标记不统一 |
| 应用服务结果 | `MemoryListPage` 等 | frozen 外壳包裹可变模型、list 或 dict |
| Gateway Step | `GatewayStepResult.updates` | 只冻结顶层 mapping |

浅层冻结外壳可以减少误替换，却不能作为跨异步边界的数据隔离。随着缓存、并发任务或事件分发增加，共享引用可能让历史结果被后来写回。治理时应根据语义选择：把内容投影成真正只读 DTO，或把它明确限制为请求内临时句柄。

## 6. 当前约束

在完整治理项目启动前，新增代码至少遵守以下约束：

1. public route 不直接返回 Store、Repository 或 Runtime 持有的可变实体；
2. 新增值对象、事件和快照时，序列默认用 tuple，JSON mapping 用 `FrozenDict`；
3. frozen 模型只要包含 list、dict、`Any` 或可变 model，就按 shallow frozen 描述；
4. 新增可变状态必须说明唯一所有者和生命周期，不能被另一子系统长期持有；
5. 有业务含义的状态变化优先使用命名方法或所有者命令，避免扩散裸字段写入；
6. Builder、Accumulator、执行帧和持久化实体不因“统一风格”被强行冻结；
7. snapshot 构造后不得随源实体继续变化；
8. 边界投影不得依靠“用 frozen dataclass 包住实体引用”伪装隔离。

## 7. 尚未成立的旧设计断言

历史项目文档曾提出来源置信度阶梯、用户输入自动 `confidence=1.0/immutable`、Git-like 完整版本栈、自动历史 GC、严格/创意检索阈值、用户标签永久保留、relations 驱动知识图谱等方案。这些构想解释了项目为何重视 provenance、验证状态和记忆演化，但当前代码没有把它们完整实现为全局策略。

它们不能作为当前事实，也不能从字段存在反推行为已经落地。若未来重新采用其中任何一项，需要先明确威胁模型、所有权、冲突处理、可逆性和测试，再进入 Plan/ADR；尤其不能把“用户说过”自动等同于全局客观真相，也不能让模型自行维护的置信度替代来源证据。

## 8. 设计矛盾检查

修改数据模型时，应检查：

1. 这个对象是值、事件、快照、实体还是请求级运行状态？其可变性是否与角色一致？
2. 若对象可变，谁是唯一写入者，合法变化通过什么入口发生？
3. public route、缓存、事件或异步任务是否传播了内部实体引用？
4. `frozen=True` 是否只冻结外壳，嵌套 list/dict/自定义模型还能否被修改？
5. snapshot 是否与源对象真正脱钩，源对象后续变化会不会回写历史读结果？
6. copy-on-write 是否绕过字段验证或领域状态机？
7. 新字段只是为未来设计预留，还是已经有消费者、持久化与生命周期行为？

## 9. 验证入口与相关文档

主要验证入口：

- `tests/unit/gateway/test_contracts.py`；
- `tests/unit/memory_library/test_memory_library.py`；
- `tests/unit/workspace/intents/test_registry.py`、`tests/unit/workspace/resolution/test_memory_reader.py`；
- `src/hivememory/core/models/immutable.py`、`interaction.py`、`topic.py`、`memory.py`、`pending.py`；
- `src/hivememory/core/protocol/models.py`；
- `src/hivememory/gateway/workflow/state.py`、`steps.py`。

相关设计：[系统边界与所有权](./boundaries.md)、[MemoryLibrary](../patchouli/memory-library.md)、[PendingAtom](../alice/pending-atom.md)、[数据模型边界 ADR](./decisions/0001-data-model-mutability-and-boundary-projection.md)、[Phase I 数据模型与边界清单](../governance/baselines/data-model-phase-i-inventory.md)与[后续治理主题](../governance/data-model/mutability.md)。
