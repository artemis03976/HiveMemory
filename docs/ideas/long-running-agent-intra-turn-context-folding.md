---
title: Long-Running Agent Intra-Turn Context Folding
status: idea
horizon: candidate
owner: patchouli-alice-system
scope: long-running-agent-intra-turn-context-management
related_current:
  - docs/patchouli/perception.md
  - docs/patchouli/generation.md
  - docs/alice/agent-runtime.md
  - docs/system/import-bus.md
related_ideas:
  - docs/ideas/topic-system.md
  - docs/ideas/short-term-memory-and-context-compaction.md
  - docs/ideas/PatchouliPageFoldingRawEvidenceDesign.md
  - docs/archive/ideas/pending-intent-migration.md
  - docs/ideas/memory-write-side.md
  - docs/ideas/tool-results-in-memory-processing.md
related_todos:
  - docs/todo/conversation-compact-command.md
last_reviewed: 2026-12-27
related_docs:
  - docs/archive/legacy-architecture/patchouli/artifacts.md
---

# 长时间运行 Agent 的 Turn 内上下文折叠

本文讨论一轮任务还没有结束时，怎样继续执行并提前交付已完成的部分。下面的流式接收与恢复机制是候选设计。当前交接边界见[任务进程](../workspace/task-process.md)和 [Import Bus](../system/import-bus.md)。[旧生成链路](../archive/legacy-architecture/patchouli/generation.md)仅供对照。

[持续增长的话题](./topic-system.md#31-长会话长话题和长轮次)可以由许多已封口的短轮次组成。本文关心另一种情形，一轮本身很长，早期事件在整轮结束前就有使用价值。这里讨论事件接收、分段、独立覆盖进度、超大事件和封口恢复。[短期记忆 V2](./short-term-memory-and-context-compaction.md#32-一条进展可以写到轮内哪里候选)讨论拿到这些事件后，怎样写出可以核对的阶段进展。首次归属与来源的保存见[原始资料保存](./PatchouliPageFoldingRawEvidenceDesign.md)。

前台 CPU 维护执行视图和检查点，后台按实际交付维护未结束交互的资料。两边各自推进，CPU 压缩不确认后台已经接收。话题的成立、短期进展写作与生成取材也各有边界。[一次性生成的折叠（重建前）](../archive/legacy-architecture/patchouli/short-term-memory.md#44-折叠)只在生成任务中压缩材料。手动压缩的入口另见[命令 Todo](../todo/conversation-compact-command.md)。

**什么时候需要提前接收**。长 turn 迟迟没有结束，前台压缩或写入却需要更早看到事实，这时可以考虑[按需取得本轮材料](./memory-write-side.md#3-主动写入的背景)。保持一轮 Interaction 的边界，把已经完成的事件交给 Patchouli 供取材。仅仅收到事件不触发提前沉淀（第 10.1 节）。

[一轮交互可以在执行前进入话题](./topic-system.md#23-一轮交互何时算收下)，此时还读不到本轮的原文。流式接收要解决的是封口前哪些事件已经交到后台、在哪里保管、怎样供轮内取材。即使外部入口到整轮回流才看见本轮，也沿用[相同的归属规则](./topic-system.md#41-同一轮只确定一次归属)，无须补送轮内事件流。

## 0. 核心判断与升级门槛

长时间运行 Agent 会让一次 user 请求对应的 turn 持续数十分钟甚至更久，并在同一个 turn 内经历多次模型 context overflow 与 compact。此时，“一个 turn”仍是可靠的业务和因果边界，却不再是合适的容量管理边界。

本 Idea 的核心判断是：

> Turn 是因果单位，Segment 是候选容量单位；执行检查点由 CPU 管理，Topic 摄入与折叠进度由 Patchouli 管理；原始资料另有独立的保存链。

不应简单扩大现有 LogicalBlock，或把每次运行中 compact 都伪装成一个完整 turn。两边共享交互事实来源，而不是消费对方已经压缩后的状态：

```text
accepted interaction events
  ├─ CPU execution view -> execution checkpoint + recent execution context
  └─ Patchouli received materials -> open-turn material view + one-shot settlement folding

raw records / source references -> Session / Topic complete materials -> Artifact
```

CPU 可能已处理但 Patchouli 尚未收到某条事件。CPU compact 的回调和覆盖范围不能充当 Patchouli 的摄入确认；Patchouli 已接收资料也不意味着相应 Memory 已生成。上图不要求先对话封口再同步材料，增量接收正是本专项要探索的方向。

本方向只有在以下条件同时满足后才应升级为 Plan：

1. 收集真实长时间运行样本，证明单 turn 膨胀已经影响 Agent 连续运行、Patchouli 短期工作集或 Generation，而不是只存在理论风险；
2. 明确 Alice、Patchouli、System connector 与外部 harness 对 compact 决策、checkpoint 生成和上下文返回的所有权；
3. 定义可迁移的数据模型、幂等与恢复协议，不破坏现有完整 turn、settlement 和 artifact 语义；
4. 给出 token、延迟、记忆质量、原始证据容量和失败恢复基线；
5. 形成独立 Plan，并列出需要同步更新的当前设计、契约、配置、可观测性和兼容策略。

## 1. 背景与当前约束

当前主路径以完整 turn 为基本摄入单位：任务进程在 CPU 执行结束后封口 `InteractionPayload`，Import Bus 在外部 harness 的一轮结束后导入；Perception 把其中的事件集封装为一个 `TurnRecord` 与一个 `LogicalBlock`。折叠只在一次性生成沉淀时、在生成任务里对沉淀冻结的交互进行，详见[短期记忆（重建前）](../archive/legacy-architecture/patchouli/short-term-memory.md#44-折叠)第 4.4 节。

这套模型适用于“一个 turn 在一次模型上下文内自然结束”的常规对话，但面对长时间运行 Agent 会出现四类张力：

- 外部 harness 可能已在一个 turn 内 compact 多次，HiveMemory 却只在最终完成时看到一个巨大 turn；
- shell、网页、文件、数据库结果和子 Agent transcript 可能让单个事件本身超过短期工作集预算；
- 若把每个中间片段直接当作 LogicalBlock，Generation 与 settlement 会误把 partial turn 当作完整记忆生成单位；
- 外部 harness 的 continuation summary 面向任务继续执行，不一定适合用户记忆、事实提取和来源审计。

还存在一个不可绕过的能力边界：如果外部连接器只在 turn 完成后提交最终结果，HiveMemory 不可能反向管理该 Agent 运行期间已经发生的 context overflow。它最多只能在收到数据后保护自身的短期存储与 Generation 输入。

## 2. 概念分层

### 2.1 Turn：因果与产品边界

Turn 仍表示一次 user 请求到最终 assistant outcome 的完整因果过程。它负责承载：

- 原始 user query；
- 最终 assistant 结果与终态；
- 完整操作链的归属；
- 记忆生成的边界；
- settlement、InteractionArtifact 和用户可见历史的默认分组。

Turn 不因运行中的一次上下文压缩而提前结束。[话题时间线](./topic-system.md#24-每条时间线各自向前)以整轮为归属单位。两个会话同时处理一个话题时，先开始的轮次可能最后才交付，不能由话题内的先后推断两次执行互相看到了哪些结果。

### 2.2 Context Epoch：模型容量周期

Context Epoch 表示两次运行时 compact 之间的上下文阶段。一次 turn 可以包含零个、一个或多个 epoch。Epoch 是描述 Agent 实际看到什么、为何需要 compact 的运行视图，不是新的用户交互。

### 2.3 TurnSegment：不可随意拆分的容量单元

这里的 `TurnSegment` 是候选的轮内容量单元。原型 `18154947` 中同名的原文引用区间（`src/hivememory/engines/perception/segments.py`）由已经取得的事件推导，只记录首末序号。要用它为[轮内进展](./short-term-memory-and-context-compaction.md#32-一条进展可以写到轮内哪里候选)选切点，还要验证未封口时的边界是否稳定、调用与结果是否齐全。以下字段只用于探索。

```text
TurnSegment
├── segment_id
├── turn_id
├── ordinal
├── events[]
├── semantic_kind
├── inline_token_count
├── created_at
└── raw_evidence_refs[]
```

代码中已有同名的 `TurnSegment`：一轮的事件按模型响应推出的段，供记忆引用原文（[记忆生成（重建前）](../archive/legacy-architecture/patchouli/generation.md#22-段标签与记忆引用)）。它最多含 8 次响应，工具结果挂在调用事件上，一段不拆开调用与结果。这里的容量单元若沿用它，候选做法是几段合成一个单元；两者的名字需要分开。

Segment 应按语义边界形成，而不是机械地每 N tokens 切分。以下内容原则上不能被拆开：

- tool call 与对应 tool result；
- 一个 MTP action 与它的多个 results；
- Alice child frame 的创建、关键产出和终态；
- 一组必须共同解释的 thought/action/observation；
- 外部 Agent 声明为原子的结构化操作。

### 2.4 执行检查点与资料覆盖进度

ContextCheckpoint 只表示 CPU 一次 compact 覆盖的稳定前缀及其继续执行视图。候选字段如下；`turn_id` 是概念名称，落地应关联既有 `interaction_id`，不另造一套来源身份：

```text
ContextCheckpoint
├── turn_id
├── checkpoint_id
├── previous_checkpoint_id
├── covers_through_sequence
├── continuation_summary
├── retained_segment_ids[]
├── compact_reason
├── model_context_limit
├── producer
└── evidence_refs[]
```

`covers_through_sequence` 只解释执行摘要覆盖到哪个来源事件；它与 retained segments 不重复覆盖同一前缀。Patchouli 则单独记录实际已接收事件的进度，以及其记忆工作视图已折叠的范围。三者可以关联同一来源序号，但不是同一个游标，也不由同一检查点对象拥有。

接入协议还需区分已接收、已纳入资料视图、已生成摘要、已完成记忆生成等事实。它们不因一次 CPU compact 成功而一同成立；checkpoint 也不携带一个由 CPU 负责推进的 `memory_working_summary`。

### 2.5 LogicalBlock：sealed turn 的默认记忆生成单位

LogicalBlock 继续优先表示已经结束的完整 turn。未来它与原子流式材料如何共同组织，仍需设计；不应因为执行上下文切页或记忆材料切段就自动复制成多个完整 turns。封口后的资料必须能关联完整来源，不能只保留 CPU 的 bounded view。

### 2.6 Artifact：高保真证据单位

原文和首次话题归属一起保存。生成时用 Artifact 固定本次的来源范围，见[原始资料保存](./PatchouliPageFoldingRawEvidenceDesign.md#5-交接冻结与来源引用)。轮内材料若在交互归属确定前就要使用，需另行明确未封口部分的保存与恢复责任。探索增量接收不要求会话先持久化。

## 3. 独立的执行视图与流式资料视图

### 3.1 OpenTurnWorkspace

OpenTurnWorkspace 是 Patchouli 接收未结束交互资料的一种候选容器，可独立存在，也可整合进 Topic 的资料组织。它不是 Alice 执行工作区，不能持有 CPU 的运行状态或依赖 CPU compact 才推进：

```text
OpenTurnWorkspace
├── turn_id
├── accumulated_summary
├── recent_segments[]
├── received_through_sequence
├── folded_through_sequence
├── pending_event_ranges[]
├── inline_token_count
├── lifecycle_state
└── raw_evidence_refs[]
```

以上字段只是讨论不同进度所需的语义，不是已确定模型。职责边界建议为：

- CPU 自行管理执行上下文与 compact 检查点；
- Patchouli 的候选工作区管理实际收到的资料、来源、分段与记忆工作视图；
- 当前轮已接收的资料可以进入生成材料选择，不必等待整个 turn 封口，也不因此提前触发 settlement；
- turn 封口后与最终 Interaction 对齐，合并为稳定资料，不因重放封口 payload 重复摄入；
- 工作视图可以有界，完整资料集合的保留及向 Artifact 的交接由原始证据设计负责。

### 3.2 候选数据流

V1 在一轮封口、话题确定后，把完整交互一次追加到话题。V2 可以提前交付已经完成的事件或连续事件区间。同一轮的片段沿用交互身份和轮内序号，最终只归入一个话题。收到一个片段不等于成功追加了一个新轮次。

例如甲的检查尚未结束，乙已交付修改结果，随后甲才送来最后一段。提前收到甲的第一段是否要为整轮预留话题位置，仍需和中断、缺口恢复一起判断。V1 不依赖这项选择。

```text
actual interaction events from Alice / external connector
  -> validate source + interaction_id + sequence / event identity
  -> accept into Patchouli material container and retain source records / refs
  -> advance Patchouli received progress
  -> assemble material segments and maintain bounded memory view
  -> expose received current-turn materials to Generation selection

final outcome
  -> reconcile final Interaction with received events
  -> seal material container without duplicate facts
  -> continue Topic lifecycle / settlement under their own rules

CPU compact callback -> update CPU execution checkpoint independently
```

事件接纳与资料保留的具体原子边界仍需定义。来源记录或稳定引用确认之前，不能因派生视图更新而丢弃唯一原文；这里的“确认”不预设数据库持久化。若需要可靠流式交接，必须使用可返回确定结果的提交协议，不能用 best-effort RuntimeEvent 代替。

## 4. Turn 内的容量管理专项约束

会话压缩的预算和检查点见[Alice 的会话上下文视图](../alice/agent-runtime.md#31-会话上下文视图)，不同视图的覆盖约束见[短期记忆与会话压缩](./short-term-memory-and-context-compaction.md#82-两边的关系与不变量)。长 turn 还需要处理以下问题。

- 只有已经闭合的稳定事件前缀适合折叠；未返回的工具调用和未结束的子 frame 不能因 token 水位任意拆散；
- CPU 与 Patchouli 分别计算各自消费者的完整请求预算，不能共用一个“当前上下文 token 数”；
- 对尚未闭合、单独就超过预算的操作，需要有界表示、分块读取或显式失败策略；
- 摘要与保留片段必须绑定相同来源范围，原子更新该视图自己的 coverage，不能顺带推进另一边；
- 压缩失败是否允许继续 turn 按该视图的预算与失败策略决定，不能丢掉已收到的流式资料；显式用户停止仍沿原生取消传播，不被当作普通压缩失败吞掉。

Segment count 只能作为次级容量限制。任何严格的 context 上限都需要把单个大事件、摘要以及请求中其他部分一起计入。

## 5. 单个超大事件与有界表示

超长 turn 最常见的膨胀来源是 tool result、文件、网页、数据库结果和子 Agent transcript。若单个 segment 已超过预算，仅靠总结多个 blocks 无法解决问题。

许多单独放得下的工具结果也会累积成超长的一轮。调用和结局保留在同一个事件中，返回资料可以按需分段取用。工作视图只计算实际放入的内容，记忆加工的触发另有计量规则。两种粒度怎样相互影响，见[整轮与轮内的对照](./tool-results-in-memory-processing.md#2-整轮与轮内的对照)。

候选路径：

```text
large event payload retained in the raw-material chain
  -> source reference + size / MIME / provenance
  -> inline semantic digest + bounded excerpt + source ref
  -> count only inline representation in hot working set
```

Generation 或审计可以按需沿来源引用分块读取；记忆生成时再按原始证据设计固定 Artifact 关联。是否要对大对象采用独立 blob 载体属于保存设计的选择，不能因本节直接增加第二套必需存储服务。主 Agent context 和记忆工作视图不因保留完整资料而重新内联全部正文。

需要特别定义：

- 完整资料或来源引用接纳失败时如何返回错误或施加背压；若选择截断，如何显式表达缺口；
- 二进制、敏感数据和凭证的过滤；
- retention、容量、租户隔离和用户删除语义；
- 来源引用的完整性和生命周期验证；
- chunking、去重与重放顺序。

资料保存、引用交接与删除规则由[全链路原始证据 Idea](./PatchouliPageFoldingRawEvidenceDesign.md)维护；本专项只验证大事件经过流式协议后仍可形成有界工作表示，并能定位完整来源。

## 6. Agent summary 与 Memory summary

运行时 continuation summary 和 Patchouli memory summary 面向不同目标：

| 视图 | 优先保留 | 主要消费者 |
|:---|:---|:---|
| continuation summary | 当前计划、未完成步骤、工具状态、下一步动作 | Agent runtime |
| memory working summary | 用户偏好、确认事实、关键决策、来源和可复用经验 | Patchouli / Generation |

两份视图由各自消费者决定何时生成、何时接受和何时失效。各自的用途见[生成取材](./short-term-memory-and-context-compaction.md#6-材料折叠与按目录读取)与[前台压缩](./short-term-memory-and-context-compaction.md#8-会话压缩前台一侧)。

[短期进展](./short-term-memory-and-context-compaction.md#3-话题的进展)回答工作进行到了哪里。读者把它和未整理的原文接起来恢复工作，与执行器的接力摘要分别生成和保存。能否在本轮结束前取得原文，取决于入口实际交付的范围。

Alice 的 continuation summary 不进入 Topic、InteractionPayload 或 Patchouli 的记忆生成材料。外部 harness 另行交付的 summary 若在未来被评估为有价值的辅助输入，需要显式声明来源、覆盖范围和有损性质；它不能替代未收到的事件或原始证据，也不能作为 Patchouli 摘要失败时自动接受的事实来源。

每份 summary 至少应记录 producer、model、prompt/policy version、coverage 和来源 refs，使未来可以判断它是 Agent 自述、HiveMemory 派生视图还是高保真 refinement。

## 7. Checkpoint 契约与不变量

流式交接与各自检查点至少需要以下不变量：

- `turn_id + checkpoint_id` 幂等；
- event/segment sequence 在单 turn 内单调，重复提交不会重复计入；
- Patchouli 的已接收进度只由实际接收的交互推进；有缺口时不得把“最大已见序号”当成完整接收前缀；
- 每份视图的折叠 coverage 只能覆盖其自己已接纳、且保留规则已得到满足的来源；CPU 覆盖进度不证明 Patchouli 已收到同一范围；
- summary coverage 与 retained segment IDs 不重叠；
- tool/action 原子边界不被 folding 拆开；
- sealed、cancelled 或 failed turn 对迟到事件有明确拒绝或补偿语义；
- checkpoint 是派生视图，不能静默删除唯一原始证据；
- summary 生成失败不能让已接收事件从 open-turn 状态消失；
- shutdown 能区分完整 sealed turn、可恢复 open turn 和不可恢复残片；
- 多 worker 或进程重启后的所有权、lease 和恢复顺序明确。

若 OpenTurnWorkspace 与原始资料仍仅在进程内保留，可以验证流式接纳和容量行为；它不能承诺跨进程重启恢复。是否增加会话或 open-turn 持久化可以另行规划，不能把未承诺的耐久性写成本专项的既有能力。

## 8. Active 与 Passive 的能力差异

### 8.1 Active Alice

Alice 未来实现 turn 内 compact 后，可以准确报告执行视图的检查点；流式材料接入仍走独立路径：

```text
Alice runtime compact callback
  -> accept CPU ContextCheckpoint
  -> continue same Agent turn

actual Alice interaction events
  -> Patchouli acceptance
  -> advance Patchouli received-material progress
```

不要求 Patchouli 订阅 compact 回调。若需要观测 compact，可记录旁路运行事实；它不能驱动材料接纳、确认或裁剪。谁决定何时 compact、谁维护记忆工作视图、谁触发 Generation 必须继续分层。

### 8.2 Passive、具备 compact 能力的外部 Agent

connector 可以另行转发外部 checkpoint 的执行元数据，包括覆盖范围、retained IDs 和 context metadata；外部 summary 的辅助用途须按第 6 节显式约定，不能默认进入 Topic。摄入真实交互与报告外部执行检查点必须是可区分的契约。

需要验证不同 Agent framework 是否能提供稳定的 message/event IDs 和 coverage；即使能提供准确的 CPU coverage，也不能据此确认 Patchouli 收到了原文。如果只有一段无范围的摘要，它最多是有来源的辅助线索，不能驱动安全裁剪。

### 8.3 Passive、没有 compact 能力的轻量 bot

Patchouli 可以根据实际收到的事件流组织 segment 与记忆工作视图，保护内部 memory generation。若还要帮助 bot 管理自己的 prompt，则需要单独的 opt-in managed-context 契约，由显式受委托的上下文管理方负责执行视图，例如：

```text
ManagedContextSnapshot
├── checkpoint_id
├── summary
├── recent_messages[]
├── covered_through_event_id
└── replace_before_event_id
```

调用方只有在确认应用成功后才能推进自身 cursor；响应必须支持幂等重试和旧版本检测。不能根据 `source=discord` 等名称自动推断上下文所有权。

### 8.4 Turn 完成后才提交的外部系统

HiveMemory 只能 post-hoc 分块、外置和 compact，保护自身的存储与 Generation。它不能解决外部 Agent 运行中已经发生的 context overflow。若产品需要这项能力，connector 必须升级为事件流或 checkpoint 协议。

## 9. Turn Seal 与下游 Generation

turn 结束时，Patchouli 的候选工作区通过显式 seal，与最终 Interaction 核对来源范围、结局和已接收事实。封口不能只用 CPU 摘要替换此前收到的原始资料。候选记忆工作表示包括：

```text
sealed turn metadata
user query
final assistant outcome
bounded turn summary
important recent segments
memory-view coverage
raw evidence refs
identity / provenance
```

在封口前，生成材料可以选择当前轮已流式接收的资料，与过去的 Interaction 记录共同使用；这不等于提前执行 Topic settlement。封口后的生成材料与完整资料继续分离，Generation 按需求读取来源，并由 Artifact 固定相应关联。材料选择、生成和实际持久化是各自独立的进度。

Generation 需要保留 parent interaction 的分组与来源范围，避免把一个 turn 的多个执行 epochs 或重放事件误当成独立经历；具体去重规则仍需与 WRITE/UPDATE 和 settlement 的现有职责协调。

当前有输出的 completed/cancelled/failed 均会封口交互并进入后续提交，已接纳的 WRITE/UPDATE 不因 CPU 或进程失败撤销，见[记忆生成（重建前）](../archive/legacy-architecture/patchouli/generation.md)第 7 节；流式接入应保留这一边界。新增的专项问题是尚未完整封口的事件流如何结束和恢复：

- 进程崩溃等导致 final outcome 缺失时如何标记，与正常取消封口如何区分；
- 不完整事件流中的已完成工具事实是否、何时可以进入记忆；
- 用户主动取消与系统崩溃是否采用不同 provenance；
- 恢复后继续原 turn 还是 seal 旧 turn 并创建 successor。

## 10. 不推荐的简化方案

### 10.1 直接把每个 segment 当作 LogicalBlock

会让 partial turn 提前进入 settlement，导致重复记忆、缺少最终 assistant outcome 和 InteractionArtifact 碎片化。

### 10.2 只在 turn 完成后切大 block

可以保护 Patchouli 的后处理，却不能提供当前轮已接收材料的持续使用，也无法帮助 Agent runtime 在 turn 内继续运行。前者需要流式接入，后者需要执行方自己的 compact；两项能力分别验证。

### 10.3 只保存 Agent compact summary

summary 面向任务继续执行且有损，不能替代 raw evidence、来源审计或 memory-oriented refinement。

### 10.4 根据 active/passive 或 connector 名称切换 folding

入口模式不能表达外部 context ownership，同一 topic 还可能混合多种来源。应使用显式 capability、provenance 和 coverage 契约。

### 10.5 无限拼接 previous summary

摘要也会增长，需要独立预算、版本和再压缩策略。即使两边采用相似的算法，仍要[分别维护覆盖范围与接受条件](./short-term-memory-and-context-compaction.md#83-可共享的技术)。

## 11. 候选验证工作

以下工作尚未排期，分组表达验证范围，不代表统一实施顺序。CPU turn 内 compact、Patchouli 流式资料接入和原始证据保存可以按各自边界形成独立切片；具体版本仍需另行决定。

### 11.1 大事件与容量观测

- 统计真实 turn/event/segment 大小和 compact 次数；
- 为大 tool result 验证 bounded inline view + 完整来源引用；
- 补齐 inline/raw token、artifact size、截断和失败指标；
- 分别测量执行请求和记忆生成请求的容量，避免一个预算替代全部消费者。

### 11.2 TurnSegment 与流式接纳协议

- 基于既有 `interaction_id` 定义来源 sequence、事件标识和 segment boundary；
- 保持完整 turn 的因果与封口语义，允许此前逐步接纳原子事件；
- 验证 tool/action 原子分段和幂等重放；
- 明确 ingress provenance、乱序缺口、接纳确认与背压。

### 11.3 Patchouli 未结束交互资料容器

- 选择直接由 Topic 接收，还是使用 OpenTurnWorkspace 等独立容器；
- 独立记录已接收进度与记忆视图折叠进度；
- 支持生成选取当前轮已接收的材料，验证其与封口、settlement 的关系；
- 验证最终 Interaction 对账不会重复摄入，并与完整资料保存链交接。

### 11.4 Alice turn 内执行检查点

- 在根 frame 跨历史轮次 compact 之外，单独评估当前 turn 迭代增长的处理；v0.7.0 的 Alice 压缩只对单轮增长设预算守卫，超出即以结构化错误结束（[Agent Runtime](../alice/agent-runtime.md#31-会话上下文视图)），轮内压缩仍属本专项；
- 验证一个 turn 多次 compact、失败、取消、恢复与 child frame；
- 明确执行检查点只影响 CPU 自己的视图；
- 建立 continuation summary 与记忆视图摘要的质量对照，不强制同步生成。

### 11.5 Passive capability 与 managed context

- 验证 connector 的真实事件流与外部执行 checkpoint 各自能提供什么；
- 为轻量 bot 评估 opt-in managed-context API；
- 定义 cursor、覆盖、替换、确认和版本冲突协议。

### 11.6 另行评估的耐久恢复

- 若产品要求跨重启恢复，再评估 durable open-turn journal 与各方自己的检查点；
- 引用完整原始资料链验证分块 replay；
- 多进程 lease、shutdown drain 和灾难恢复；
- 评估耐久能力增加的质量、成本和延迟，不把原始会话持久化混入近期 compact 的默认范围。

## 12. 生产级指标与验收方向

### 容量与性能

- open-turn inline tokens、segment count 和 summary tokens 始终有界；
- compact 延迟、Agent pause 时间和 checkpoint 写入延迟可观测；
- 单个超大事件不会直接进入模型 hot context；
- summary 再压缩不会形成无界递归或持续抖动。

### 正确性与恢复

- 各方自己的 coverage 无重叠、无缺口、单调推进，CPU compact 不推进 Patchouli 摄入进度；
- 重复、乱序和迟到事件不会重复生成 segment 或记忆；
- compact 与流式接纳失败不破坏最后有效状态；若承诺持久化恢复，再覆盖崩溃与恢复边界；
- shutdown 能报告 sealed、recoverable open 和 orphaned 状态。

### 记忆质量

- bounded view 相比完整 raw transcript 的事实召回、决策保留和误提取基线；
- continuation summary 与 memory summary 的用途差异有实验支持；
- 多 epoch turn 不会产生明显重复 MemoryAtom；
- high-fidelity replay 的质量收益足以覆盖额外成本。

### 安全与治理

- raw evidence 与 summary 都符合租户隔离、敏感数据和删除语义；
- 外部 checkpoint 不被无条件信任；
- artifact/ref 完整性可验证；
- 日志和 RuntimeEvent 不泄露大 payload 正文。

## 13. 开放问题

1. 已知本轮归属后，已交付但尚未封口的事件由 Topic 直接保存，还是独立放在 OpenTurnWorkspace 中？最终封口时怎样核对已交付部分，避免重复收入？
2. Segment boundary 应由 Agent runtime 声明、由 HiveMemory 归并，还是采用混合策略？
3. 流式原子事件接纳、完整 Interaction 封口与写入意图读取材料之间，如何冻结一致的已接收快照？
4. 完整原始资料链中的引用期限和删除规则，如何覆盖未结束 turn、延迟事件和后来生成的 Artifact？
5. 尚未完整封口的事件流如何表达 partial facts，并与已有 cancelled/failed 封口记录区分？
6. 外部事件标识或 sequence 不稳定时，如何检出重放与缺口；外部 checkpoint 可以提供哪些辅助诊断而不替代接收事实？
7. CPU 各 frame 的执行检查点如何独立定位多 Agent/child frame 的材料来源？材料与 parent interaction 的关联已定：子 Agent 是父 Agent 临时委托的执行线程，与 Alice 的 CALL 子帧一样，它的过程不进入记忆生成，要保留的内容由它自己写入记忆；父会话的一轮保留它交回的最终输出（[Import Bus](../system/import-bus.md#93-轮次的切分与映射)第 9.3 节）。
8. managed-context API 是否属于 Import Bus 的扩展，还是应成为独立的 conversation-context service？
9. 具体消费者的 token budget 在模型切换时如何重新验证；超大且尚未闭合的 segment 采用什么有界表示？
10. 哪些真实使用指标足以证明该复杂度优于“外部 Agent 自行 compact，HiveMemory 只做 post-hoc 记忆生成”？

这些问题在获得生产样本与明确所有权之前应保持开放，不应仅凭模型类名或配置草案提前固化。

## 14. 跨入口上下文的已知缺口与专项范围

本节讨论跨入口 managed-context、未结束 turn 和原子事件流。[话题的长期接续](./topic-system.md#31-长会话长话题和长轮次)、[前台压缩与进展的关系](./short-term-memory-and-context-compaction.md#82-两边的关系与不变量)和[原始资料的保存](./PatchouliPageFoldingRawEvidenceDesign.md)各有独立的适用场景。

### 14.1 已知缺口

- **没有托管上下文能力**：外部 harness 自己管理 prompt history；Import Bus 只向记忆网络输入，响应不返回任何记忆上下文（[Import Bus](../system/import-bus.md)）。系统没有 `external | hivememory` 这类显式的上下文所有权能力，也没有带版本或覆盖游标的压缩后上下文输出。因此 Discord 等轻量 bot 不能把 HiveMemory 内部的折叠当作外部 prompt 压缩服务使用（对应第 8.3 节）。
- 前台上下文的压缩归 CPU（见文首）。若要支持由 HiveMemory 托管的 bot 上下文，需要形成独立 Plan，定义上下文所有权、版本/覆盖游标、返回模型，以及调用方替换历史的幂等契约（候选；与第 13 节问题 8 相关）。

### 14.2 待设计范围

| 工作域 | 需要覆盖的问题 |
|:---|:---|
| 长 turn 与运行中折叠 | segment/checkpoint 候选模型、事件顺序、覆盖关系、工具调用的原子边界、seal/cancel/failure 及恢复范围 |
| Alice 与外部 harness | 自主管理上下文、外部摘要/checkpoint 的来源、混合来源 Topic，以及显式委托上下文管理的适用范围 |
| 执行与记忆的边界 | 接收、摘要覆盖与生成各自推进（第 2.4、6、7 节）。CPU compact 不改写话题状态，不构成流式接收确认。见[会话压缩与进展](./short-term-memory-and-context-compaction.md#82-两边的关系与不变量) |

`InteractionPayload` 表示一次完成或明确封口的交互；本文的长 turn 分片与 checkpoint 是运行中的预算与覆盖机制，两者生命周期不同。证据与折叠覆盖关系应引用 `interaction_id`（任务进程中取 `process_id` 的值）与 `TurnEvent` 范围建立，不另建一套来源 ID。
