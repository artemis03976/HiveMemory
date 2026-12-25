---
title: 外部会话消息的接收与 Topic 投影
status: idea
horizon: long-term
owner: project
scope: conversation-session-interaction-event-topic-projection
related_docs:
  - docs/ideas/topic-system.md
  - docs/ideas/short-term-memory-and-context-compaction.md
  - docs/ideas/task-process-table-and-registration-entry.md
  - docs/ideas/fifth-generation-architecture.md
  - docs/archive/ideas/pending-intent-migration.md
  - docs/ideas/external-actor-registration-and-runtime-access.md
  - docs/architecture/decisions/0006-memory-library-custody-criteria-and-independence-contract.md
  - docs/ideas/PatchouliPageFoldingRawEvidenceDesign.md
  - docs/ideas/long-running-agent-intra-turn-context-folding.md
  - docs/todo/conversation-compact-command.md
  - docs/archive/ideas/unified-interaction-memory.md
  - docs/archive/plans/import-bus-authorization-in-capability-layer.md
last_reviewed: 2026-12-25
---

# 外部会话消息的接收与 Topic 投影

## 0. 文档性质

本文是会话、交互输入与 Topic 之间关联与交接的设计，要解决的问题是：Topic 体系要能接收外部 Actor 的会话消息。正文写要实现的设计，不代表已经决定做；候选设计标“候选”；已经实现的部分以当前事实文档为准。

- **入口已有的约定**。ConversationSession 承接 Alice 的[会话资源](../workspace/sessions.md)。[任务进程](../workspace/task-process.md)与 [Import Bus](../system/import-bus.md)共用封口函数，经 root API 提交同一种 `InteractionPayload`。第 10 节区分宿主保留的流程与[话题系统的设计](./topic-system.md#41-同一轮只确定一次归属)。[Patchouli 实际装配的能力](../patchouli/README.md#当前实现)单独核对。
- **仍是候选**：外部输入的事件表达、顺序与封口语义，面向外部的结果查询，以及 controller 模式下的会话交接。
- **两种接入模式**：plugin 模式的会话归外部 harness 所有；Alice 与 controller 模式的会话由 HiveMemory 发起（[外部 Actor Idea](./external-actor-registration-and-runtime-access.md#11-两种接入模式owner2026-09-27) 1.1）。controller 模式是候选方向。
- **交接与送达**。外部输入决定[话题系统](./topic-system.md#23-一轮交互何时算收下)能接到哪些原始资料。接入短期记忆后，[进展怎样送达](./short-term-memory-and-context-compaction.md#14-两种接入模式的分工)再按前台能力选择。
- **共用的提交模型**：`InteractionPayload` 是 owner 提出的共用提交模型，不是待选方案；外部输入要补的字段细节待定（第 8 节）。
- 文中“A1”指访问边界：两阶段认证与两阶段授权（[身份与授权](../workspace/identity-and-authorization.md#2-访问边界两阶段认证与两阶段授权)第 2 节）。

外部 harness 按会话组织前台对话。一次交接需要保留原会话的来源和顺序，让同一轮也能沿话题回读。完整资料见[原始资料保存](./PatchouliPageFoldingRawEvidenceDesign.md)，轮内输入与封口见[长 Turn Idea](./long-running-agent-intra-turn-context-folding.md)。

在 HiveMemory 管理的会话中，ConversationSession 提供历史，CPU 管理执行视图的预算和压缩。Patchouli 依据实际收到的交互组织材料，生成时不反向读取 Session 或 CPU 上下文。

### 0.1 会话模型与 Topic 池

用户可以在一个会话里切换讨论，也可以在新会话里接着做同一件事。若后台每次换话题都替用户切换前台窗口，既会打断对话，也可能让执行器重建上下文、丢失前缀缓存。候选做法是让用户控制会话，后台独立维护[话题的接续关系](./topic-system.md#21-从分段到接续)。
| 事项 | 设计 |
|:---|:---|
| 会话操作 | 新建和恢复决定前台接着哪段对话。会话内压缩与跨会话接续的区别见[前台压缩](./short-term-memory-and-context-compaction.md#81-已完成的范围) |
| Topic 与 Session | 同一 Workspace 中的会话可以接续同一话题。[话题池](./topic-system.md#5-有限的注意范围与长期存在的话题)提供近期候选，回看旧记录不改变本轮归属 |
| 跨会话连续性 | 恢复会话可以继续原对话。新会话也可以查阅原话题，按需结合已有进展、跨工作知识和长期认识 |
| Gateway 的会话提示 | 候选做法是识别跨会话的接续，提示用户可以恢复原会话或新开会话。话题路由本身只判断交互归属 |
| 前端 | 会话列表提供新建、恢复、重命名与加载历史。`topic_info` 标明一轮实际归入的话题。话题面板可以独立展示近期讨论和原文，进展与沉淀操作按已接入的记忆能力提供 |

这项分工对会话恢复有两点影响。

- 一个话题可以交错收到来自多个会话的交互，沿话题展开时要保留来源，恢复原会话时仍按该会话的历史展示。
- controller 模式下，恢复外部会话取决于 harness 是否支持恢复原会话（例如 ACP 的 `session/load` 是可选能力）。不支持时只能新建。

### 0.2 会话上下文的后续方向

会话资源、Alice 与 Gateway 的会话上下文、有输出的取消与失败提交、前端会话模型已经实现，当前模型与失败语义以[会话资源](../workspace/sessions.md)为准。仍是候选的方向：

- **会话压缩**。前台执行器控制压缩，恢复执行与恢复工作进展的关系见[两边的关系与不变量](./short-term-memory-and-context-compaction.md#82-两边的关系与不变量)。
- **执行环境与外部 harness**：外部会话的恢复和压缩依赖 harness 的能力；会话绑定执行环境的选择见[执行环境 Idea](./execution-environment.md) T-8a，同一 harness 会话切换 Agent 是尽力应用另一份 Profile（第五代架构 P-10a）。面向外部输入的模型演进留给 controller 模式。
- **会话持久化**：会话只在进程内保存，跨后端重启恢复要另行立项。
- **Gateway 会话提示**。最近几轮与各轮已知的归属可以为提示提供输入。来源会话标识随交互保留，外部会话无须维护上一轮的话题标识。提出恢复会话的建议本身不改变用户的上下文。
  - **路由上下文的矛盾**（开放）：会话中指代不清的输入（如“把它修好”）只有结合会话上下文才能路由到正确的话题；会话提示却要求路由不受会话惯性影响，才能识别“本轮属于另一个会话的话题”。话题路由不带会话、只看消息与话题菜单时，指代衔接不上；先做依赖上一轮会话内容的意图理解，或在路由中带入会话，会话提示就无法生效。这一矛盾自话题路由与查询理解拆成两步时就存在。路由一侧已经定下：两项分析都接收最近几轮，话题路由的模型先判断这一轮是继续上一轮的事（`continue`，包括离开前文读不懂的短指令）、开启一件新事还是回到另一个已有话题，`continue` 必须选本会话上一轮所在的话题（[Gateway 分析](../gateway/analysis.md)第 3 节）。仍开放的是会话提示一侧：在这样的路由下怎样识别本轮属于另一个会话的话题。
  - **实测约束**：会话轮次以用户/助手对话消息交给分析模型时，真实模型会接着对话回答用户，JSON 模式下返回空白，两项分析随之降级；所以会话轮次渲染为 `<session_recent_turns>` 块中按先后编号的轮次元素，写进提示词，不作为对话消息发送：话题路由写在 user 消息中，查询分析写在 system 提示词中（[Gateway 分析](../gateway/analysis.md)第 3、4.1 节）。以后提供会话上下文时同样不能使用对话消息的形式。
  - **候选方向**（需以真实模型实验验证）：把指代展开与路由分开。先用会话上下文只展开指代，能独立理解的输入原样保留；再以展开后的消息做不带会话的路由，会话惯性不进入路由判断；查询理解仍在路由之后进行。

## 1. 目标与非目标

目标是在 `InteractionPayload`、`TurnEvent` 和提交结果上补齐会话、顺序与来源语义，让增量接收的外部 adapter 也能提交封口交互。接入方保留来源顺序，[话题系统](./topic-system.md#4-怎样认出一直在变化的话题)负责归属和追加。这里不要求外部 Actor 构造内部模型，也不处理摘要算法、全历史导入或外部 harness 的上下文压缩。

[现有封口模型](../../src/hivememory/core/protocol/models.py)只携带 `outcome`、`turn_events`、`model_used` 与 `used_attachments`，首个事件须为序号 0 的用户消息。[外部入口](../system/import-bus.md#43-交互标识与串行)按来源会话串行交付并推导 `interaction_id`。如何把来源会话、身份与封口内容一起交付，仍需核对公开契约。

## 2. 数据模型（候选）

复用方向如下；具体字段、类型、必需性、长度与容量、缺省和兼容样例待定（第 8 节）。下列内容不是已发布 schema。

| 原拟模型 | 候选设计 | 保留的职责 |
|:---|:---|:---|
| ConversationSession | 扩展已实现的会话资源以承接外部输入 | 会话身份、历史顺序、生命周期与保留范围 |
| ConversationSegment | 不新建；演进现有 InteractionPayload | 一次封口交互的共同内容输入 |
| ConversationPart | 不新建；扩展现有 TurnEvent | 有序消息、工具事件及其来源 |
| SessionRef | 不作为必需包装；可信访问范围内使用 session_id | 跨范围寻址确有需要时可定义小型复合值类型 |
| InteractionContext | 不新增通用容器 | 会话/来源关联归交互输入，授权归 A1 access |
| TopicAssignment | 按[交互归属](./topic-system.md#42-查询交互归属)核对，无须另存一份会话映射 | 区分本轮已确认的目标和已经写成的历史 |

减少的是重复内容、重复身份和重复状态所有者，不是限制 Python 类的数量。路由指令或只读查询结果可按实际契约定义小型值类型；不能因此再复制整份交互正文或创建同义生命周期。

### 2.1 ConversationSession

```text
ConversationSession
  session_id
  source
  external_conversation_id
  workspace_ref
  state: open | paused | closed
  ordered_interaction_refs
  optional route_cursor_projection
  created_at / updated_at
```

Session 是由用户或调用软件控制的会话总容器，维护稳定来源、顺序、生命周期和历史引用。它是 Workspace 归属的会话资源，由 workspace 共享设施中的会话服务持有本地记录，adapter 负责输入与生命周期触发；Patchouli 不持有第二份完整历史。外部 harness 仍拥有自己原生的历史，本地只记录它交付的部分，不能宣称获得了未提供的完整会话。Session 的管理与读取同样经过 A1 与资源 policy。

`ordered_interaction_refs` 指向本地保留的封口 `InteractionPayload`，表达逻辑顺序，不要求把全部历史装进一个无限增长对象。Session 记录与封口内容共同构成本地接收历史；内容的存放位置、分页、保留范围和容量待定（第 8 节），不能用内部 queue 代替历史存储。进程内首版只承诺实际保存窗口，容量不足必须显式拒绝或报告，不能静默丢事件。会话资源不能当派生 cache 随便淘汰；删除或关闭 Session 不默认级联删除已形成的 Topic 或 Memory，provenance 引用过期时明确不可回查。route cursor 只是可重建的路由投影，不决定既有交互的来源或内容。

交互成功应用后，Patchouli 持有原文或可独立读取的稳定引用。原会话的压缩、删除与关闭都不应中断这条证据链。交接与来源的边界见[原始资料保存](./PatchouliPageFoldingRawEvidenceDesign.md#5-交接冻结与来源引用)。

Session 不在事务上拥有 Topic，`session_id` 也不进入 `ActorIdentity` 作为身份事实：actor 身份不含 `session_id`，旧交互 Artifact 只读兼容额外键并保留原始 hash 校验。候选交互输入直接携带本地 `session_id`，结合 A1 的可信访问范围定位并校验 Session，不增加 SessionRef/InteractionContext 两层包装。不同来源相同 external_conversation_id 不合并；受信 source namespace 与 Workspace、用户的映射构成 Session 定位坐标，消息声称的 speaker 不授予 Session 访问权。

**Session 与 Topic 的归属**。按 [ADR-0006](../architecture/decisions/0006-memory-library-custody-criteria-and-independence-contract.md) 的管护判据，Workspace 拥有 Session，库管护已经封口并提交的材料。[话题系统](./topic-system.md#2-交互会话与话题)负责组织已接收的交互，是否据此写短期进展由记忆侧判断。

1. 提交可靠性是过线契约：主动链路与 Import Bus 共用的 root API“提交交互”提交并等待应用（第 10 节）。
2. 关闭 Session 不级联关闭 Topic 或删除 Memory。会话的停顿、话题的活动变化与后续整理分别判断，见[切换、停下和离池](./topic-system.md#51-切换停下和离池)。
3. Session 保留会话历史，Topic 独立保留已接收的原文。外部会话无须复制到本地才能交付一轮。

对外能力上，会话相关操作可归为三类：session 管理与读取、交互提交、topic 资料读取；领域行为只在 Patchouli 领域实现维护，能力层不复制。现状：会话管理在 root API；交互提交是 root API 的“提交交互”，由系统执行、参与的 Agent 显式传递，任务进程与 Import Bus 都经它提交（[身份与授权](../workspace/identity-and-authorization.md#4-操作授权)）。外部交互提交面的设计没有实施。

### 2.2 InteractionPayload：共同封口交互

任务进程在结算阶段提交 `InteractionPayload`，`interaction_id` 取 `process_id` 的值；有输出的 completed/cancelled/failed 都带结局提交（[任务进程](../workspace/task-process.md)）。下列外部输入字段草案不代表当前 schema。

```text
InteractionPayload（演进现有模型）
  interaction_id
  session_id
  sequence（Session 内交互顺序）
  started_at / completed_at
  completion_state: completed | partial | cancelled | failed
  seal_reason
  turn_events: ordered TurnEvent
  topic_routing_directive
  source_metadata
  optional execution_reference（来源关联，不携带第二份正文）
  used_attachments / model_used（见第 6 节）
```

`InteractionPayload` 表达已经完成或明确封口的一次交互，是跨 Actor 的共同提交输入。它可以包含普通消息、助手回复、工具调用和工具结果，不等同于 Alice run，也不要求特定 prompt history；不引入独立 `segment_id` 或 Segment→Payload 的内容转换层。

`interaction_id` 同时标识封口交互及其逻辑提交。重交和公开结果沿用同一值。外部轮次与事件标识、执行引用只用于关联来源。[会话内、话题内和轮内的顺序](./topic-system.md#24-每条时间线各自向前)也要分开。接入侧根据可信会话标识与来源顺序交付，`TurnEvent.sequence` 只排列同一轮的事件。来源确实提供的时间另作[原始资料](./PatchouliPageFoldingRawEvidenceDesign.md#54-导入轮次的原始时间候选)保存。

开放段是 accumulator 的可变工作记录，公开提交的是封口后的不可变快照。`completion_state` 描述交互实际结束结果，`seal_reason` 描述为何封口，两者都不表示 Patchouli 已接纳。取消与失败也可有可保存内容，不因没有成功的最终回复而丢弃全部记录。一份交互不硬性要求恰好一条 user 和一条 assistant；可包含多条消息或不完整工具事件。授权仍由入口按次核对，正文中的来源信息不能成为第二份授权身份。Alice 使用 `outcome=completed/cancelled/failed`，有输出即封口提交；外部输入的 `completion_state` 与 `seal_reason` 是候选，不是另一套现行结局字段。

路由指令只表达本次请求的处理意图，不携带正文或授权。新开时由 Patchouli 建立具体话题。Controller 在执行前就能让交互进入话题，Plugin 可能到轮内操作或整轮回流时才见到本轮。两者都遵循[同一轮只确定一次归属](./topic-system.md#41-同一轮只确定一次归属)。

### 2.3 TurnEvent：复用并扩展事件表达

```text
TurnEvent 现有字段
  kind: user_message | assistant_message | thought | subagent_message | tool_call
  sequence / content
  tool_call：action_id、verb 或 tool_name（互斥）、targets、tool_args
  tool_call 的结局：status / result、produced_aliases

外部输入的候选扩展
  kind: system_message | external_summary | unknown
  occurred_at / received_at
  source_metadata（来源、外部 event id、外部 call 关联、connector provenance）
  多模态引用
```

工具调用相关字段已经实现：调用必带 `action_id`，`verb` 与 `tool_name` 互斥，结局记在同一个调用事件上，没有结局表示结局没有记录（[数据模型](../architecture/data-model.md#49-交互记录turnevent-与-interactionpayload)）。上面只有第二部分是候选设计。

候选设计补齐 system_message、external_summary、unknown、事件时间、外部 event/call 关联和 provenance 的表达，不另建等价 Part 模型。来源字段采用独立字段还是受约束 metadata 待定；外部 event ID 可选，不能为了统一强造新的全局 part_id。来源未知须可显式表达。

未知或缺少关联的工具事件必须保留在共同 TurnEvent 序列中，不因无法配对调用与结局而丢弃或伪造关系。source、occurred_at、received_at、外部 event id 和 connector provenance 是来源元数据，不是 Actor 认证凭证。

工具相关字段只适用于相应 kind，schema 应按类型约束，避免所有字段随意可空。外部 call ID 用于关联原始工具调用，不要求等于 Alice action_id；映射时保留来源，缺少关联时不能仅凭相邻位置补全。delta/chunk 在开放段合并为消息或显式分片后才投影，不把每个 token 伪装成独立动作。附件沿用 ref、revision 与实际使用快照，TurnEvent 按需补齐多模态引用表达，不把图片或文件强制塞进文本。`thought` 只保留调用方实际提供的信息，不要求外部 harness 暴露内部推理。

## 3. Session 与 Topic 的边界

| 对象 | 负责 | 不负责 |
|:---|:---|:---|
| ConversationSession | 对外连续性、历史顺序、open/paused/closed、展示索引 | 记忆生成的相关性、Topic 摘要及 CPU 派生工作视图的预算算法 |
| InteractionPayload | 一次封口交互、TurnEvent 顺序、来源、提交幂等 | 直接决定最终 Memory 或强制绑定一个用户 Topic |
| Topic | 按上下文承接关系组织交互，保留归属和话题内顺序 | 外部 session 生命周期、全量对话展示与短期进展写作 |

一个 Session 可以跨多个 Topic，同一 Workspace 的多个 Session 也可以接续同一个 Topic。[一轮交互只归入一个话题](./topic-system.md#21-从分段到接续)，其他话题可以引用原话。Topic 归属 Workspace，保留来源会话的关联，不合并不同 Session 的历史。

交互保留 `session_id` 和 `interaction_id`。会话压缩或结束，不影响已接收的原文。话题换出、改名或记忆加工也不回写会话历史。详见[话题与交互各自保留的事实](./topic-system.md#33-哪些事实要经得起重启)。

## 4. Topic 路由指令与交接

[同一轮只确定一次归属](./topic-system.md#41-同一轮只确定一次归属)。需要轮内操作时可以先建立空话题。若直到轮末才知道有这次交互，交付时再确定。普通换出不能让已确认的目标失效。接入方把上文和稳定的交互标识交给系统，无须先向话题系统查询上一轮。

外部输入允许哪些路由指令、是否开放结果查询，仍是候选。可比较 `auto`、`continue(topic_id)`、`explicit(topic_id)` 和 `new`。结果若对外可查，需要明确可见范围和保留期，区分已确定的归属和成功追加的事实。

`auto` 在允许的候选中判断；`continue` 将上次 Topic 作为提示，允许明确的改路由；`explicit` 在通过授权后固定目标；`new` 强制新建并排除自动并回相似 Topic。若 `continue` 与 `explicit` 在真实调用中没有不同语义，应合并枚举，不能留下两个同义分支。confidence 与 router_revision 只有路由器实际提供时才返回，不伪造精度和版本。

用户新建 Session 只创建会话容器；显式新 Topic 才约束内层路由。清空 Actor 的 prompt context 也不等同删除 Session 历史或 Topic，adapter 若还要强制新 Topic 须另发 `new`。这让手动选择和自动路由遵循显式优先级，避免“标题相似”覆盖用户选择。UI 按钮、会话分支与批量重路由另行规划。adapter 不把外部 session_id 伪装成 topic_id。

整轮交接时，外部来源交付有序事件，入口封口并授权。系统先核对同一轮的已知结果，需要时才路由和建立话题。Patchouli 将交互追加到已确认的话题，入口据此确认接收。

[来源会话的先后与话题追加顺序](./topic-system.md#24-每条时间线各自向前)分别维护。来源已表明缺口、同一来源位置有两份不同快照时，由接入侧处理。Patchouli 在所属 Workspace 内独立核对[重交的内容和首次归属](./topic-system.md#43-回执丢失后怎样认出重交)。

### 4.1 分开维护的状态与迟到事件

| 对象 | 状态由谁推进 | 与其他状态的关系 |
|:---|:---|:---|
| Session | workspace 会话服务；open/paused/closed | 不等于 Actor 正在运行或 Topic 已 settle |
| 开放段/封口快照 | adapter + Session accumulator；open→sealed，附 completion outcome | sealed 不等于已接纳或成功回复 |
| 交互提交 | Patchouli 按首次成功追加确认 | 写入原文不保证生成记忆 |
| Topic 路由关联 | Patchouli 路由/应用结果 | 对同一已应用交互稳定，不成为访问凭证；不新增独立状态机 |
| Memory/写入意图的物化 | Patchouli 领域任务；属于后续消费 | 独立于 Session 关闭和普通交互结果 |

**迟到的一整轮与已封口轮次的追加事件要分开处理。** 一个会话离线后按原顺序补交若干整轮，其他会话可能已经推进了同一话题。补交的各轮在话题末尾依次追加。若同一来源已知有缺口或逆序，交付前需核对来源顺序。入口如何报告缺口、等待或请求补交仍需确定。

同一结束信号再次到达时沿用原来的封口结果。交付未获接纳时保留封口快照，回执丢失时用原交互标识查询或重交。若已经写成，只确认原来的归属和位置。迟到的消息或工具结果不能改写已封口的 `InteractionPayload`。候选做法是明确报告迟到，或由调用方以新的交互带来源引用补交。

### 4.2 Topic 引用词汇与责任

轮内操作可能早于原文交付。下表区分几种引用能证明什么。

| 对象 | 表达什么 | 不代表什么 |
|:---|:---|:---|
| Topic identity/ref | Workspace 中的具体 Topic 身份 | 访问许可、资料版本或某次交互已应用 |
| Topic 路由关联（assignment） | 本轮已经确定的目标。交回后由时间线保留首次归属 | 仅有目标不能证明已经收到原文 |
| interaction receipt | 交互接纳、应用或失败及其关联结果 | Topic 的整个生命周期，也不等于 Memory 已生成 |
| 资料快照 | 某一读取时点实际可用的原文范围、元信息与来源 | 全部会话历史、永久有效的内容版本 |
| 主动意图的 Topic 资料绑定 | 该意图实际选择的 Topic 来源及资料快照关联 | Session 的可变 route cursor |

Patchouli 拥有路由关联与资料读取的语义；Topic 领域实现只有一处，API 目录和主动生成只是消费者，不产生新的运行时所有者。System 与 Actor adapter 持有引用并请求操作，不能凭持有引用绕过后续授权，也不能从引用字符串自行推断 Topic 身份。

### 4.3 提交与应用的生命周期

以下是行为约束和责任转移，不是一套固定状态枚举。

| 阶段/触发 | 必须保持的行为 | 后续责任 |
|:---|:---|:---|
| 尚未提交或接纳结果未知 | 调用方保留封口内容和提交 identity；响应丢失先查询或受控重试 | 结果未知不能推断为未接纳；不悄悄换 Topic |
| 交互提交的校验与接纳 | 校验 scope 与路由指令；需要路由时在提交方法内查重、路由 | 接纳后由 Patchouli 接管已承诺的领域工作；adapter 断连不撤销 |
| 交互写回 | 按已确认的归属追加，核对重交结果 | 已写成的交互保留首次位置，重交不重复建题或追加 |
| 调用方失败或放弃 | 已接收的交互与已发生的写入各自成立 | 话题为空不能证明没有发生过主动写入 |

管理员主动 settle 或 evict 是另一种操作语义，不代替提交路径上的任何补偿。附件 lease 的持有与释放按既有契约处理，与 Topic 的回收互不依赖。

### 4.4 向主动意图交接资料

Topic 身份、路由关联和资料快照分别交接。主动意图不要求先有 Session 或交互；若调用方明确要求纳入某次交互，先通过授权结果查询确认该交互 applied，并取得其实际 topic_id，再提交意图。只收到 accepted 或路由结果不能证明该交互内容已进入 Topic。两条提交不合并事务，也不建立等待未来交互的全局屏障。

| 输入情形 | 共同处理要求 |
|:---|:---|
| 明确指定已有 Topic | 校验存在、Workspace 归属和当前读取权限，再交付真实资料；失败不当作空资料 |
| 已建立的空话题 | 返回成功的空资料。意图仍可成立 |
| 来源为已应用交互 | 按实际应用结果中的 Topic 关联选择，不使用当前 Session cursor 重选 |
| 轮内操作未显式提供 Topic | 沿用本轮归属。若外部入口此时才见到这一轮，先经授权让本轮进入话题，再派发依赖话题的写入 |

资料读取与绑定须固定本次任务的来源，后续 Session 路由变化不能让同一任务重试悄悄切换 Topic。若处理需要继续访问活 Topic，应明确保护何时取得和释放；若已取得独立资料快照，则按快照保留约定处理。选择哪种绑定、取样时点、Topic 内容变化后的重试行为以及可用版本证据待定（第 8 节），不假定 Topic 已有可持久化 revision 或通用 pin 能力。

主动写入生成时的材料见[写入链路](../plans/memory-flow-write-path.md#22-主动写入的背景与短期记忆)，写入意图见[读取视图与写入意图](../workspace/read-view-and-write-intents.md)。资料为空、来源没有交付原文、读取失败和无权读取必须区分。

## 5. 结构化事件的构建时机

交互内容只以 `turn_events` 表达，一次工具调用与它的结局是同一个事件，没有可靠关联的调用不经归约器配对（[数据模型](../architecture/data-model.md#49-交互记录turnevent-与-interactionpayload)）。

外部 adapter 在接收阶段把实际收到的事件归一化为 TurnEvent，放入开放段（候选）；共同归一化规则复用，来源特有的协议解释留在 adapter。交互封口可以由完成回调、assistant 结束、工具结果完整、显式 flush、shutdown 或取消信号触发；缺少结束信号不能推断成功完成，partial/cancelled 必须保留其状态。

以阶段而非定时器确定构建时机：接收时建立最小事件，封口时冻结内容，Patchouli 在应用前建立领域投影。已有足够结构的直接复用，只有依赖完整交互的才延后处理：

1. 接收时保存有序 `TurnEvent` 及来源；未知 kind、缺失说话者或工具关联按 schema 显式表达，不等完整 Action 才记录。
2. 封口时冻结 `InteractionPayload`、interaction_id、Session sequence 与结束状态；不另造 Segment 或 execution_projection 正文。
3. 调用与结局的配对在接收时完成：调用事件写出后，结局到达时按调用标识补到同一个事件上；结局缺失的调用照常保留，表示结局没有记录，不虚构成功结果，也不凭相邻位置把无法关联的结果配给某个调用。
4. 原始交互保留事件与来源。生成材料等视图按需从事件渲染，不能反向改写原文。

外部客户端只须按外部接入协议（见[外部 Actor 的接入登记与运行时访问](./external-actor-registration-and-runtime-access.md)）提交它实际拥有的消息与工具事件；内部 adapter 负责转换为 TurnEvent，不要求客户端实例化 Python 类型或构造 `TurnRecord`。Alice 直接保留既有 TurnEvent 的结构与 action 关联，提交相同的 InteractionPayload，Patchouli 使用同一领域投影规则。来源会话与参与者均不授予权限。

现有来源各自给出可靠关联：Alice 的 MTP 调用带自己的 action_id，Claude Code 与 dsh 的连接器按工具调用标识把结果补到调用上，找不到调用的结果跳过（[Import Bus](../system/import-bus.md)第 8.3、9.3 节）。外部输入沿用这一规则：只接受显式关联或可证明的来源映射，无法关联时按上一条保留，不引入按相邻位置推断的归约。

现有封口模型要求序号 0 的用户消息。若要接收无用户消息的合法事件序列，需先核对入口契约。遇到无法映射的事件类型或多模态引用，应明确哪些内容未能交付。

## 6. InteractionPayload、交互标识与主动意图

`InteractionPayload` 只有 `outcome`、`turn_events`、`model_used` 与 `used_attachments`：用户消息与回复正文以只读属性从事件读取，不保存、不序列化。迁移目标（候选）：

- 演进 `InteractionPayload` 为外部输入的正式共同输入，补齐 Session、顺序、封口与来源语义；`turn_events` 已是唯一的内容来源。
- 同一轮的轮内操作与最终交付使用同一个 `interaction_id`。来源轮次标识的映射由入口负责，访问权限仍按次核对。
- 主动 WRITE/UPDATE 保持独立提交责任，不进入 interaction 输入，其公共模型 `MemoryIntent` 见[公开路由与事件](../contracts/routes-and-events.md)。

| 现有字段 | 目标承接 | 兼容要求 |
|:---|:---|:---|
| outcome | 三种结局已实现；外部输入的 `completion_state` 与 `seal_reason` 是候选 | 不另起一套与 `outcome` 并行的现行结局字段 |
| turn_events | 唯一有序事件正文（已是现状）；扩展来源与不完整事件表达 | Alice 与连接器的调用关联保留；外部缺失允许表达；不再增加 parts/execution_projection |
| used_attachments | 已实际编译使用的 ref/revision 快照与 provenance | retry 原样重用；应用成功后才建立 binding，不回查 UI 或上传列表 |
| model_used | 来源展示信息/可选执行元数据 | 外部未提供时未知，不要求绑定本地模型注册表 |

重交要能重建同一份封口资料，不能重新生成交互标识，也不能用新的调用参数悄悄替换原文。

一次交互可以没有主动意图；一个主动意图可以没有交互或 Session。交互结果向主动意图交接 Topic 资料的条件见第 4.4 节。独立主动任务的提交不与交互入口合并。

## 7. 外部上下文与输入资料的交接边界

外部 harness 自主管理 prompt history；adapter 接收它实际提供的交互事件，不因接收记录就接管执行上下文。外部 summary/checkpoint 需携带可识别的来源，不能替代原始交互或直接覆盖 Topic 摘要；详细压缩关系由[短期记忆](./short-term-memory-and-context-compaction.md#82-两边的关系与不变量)维护。

本文只维护 Session、interaction 与 Topic 的关联及共同输入的来源表达。完整资料保存和 Artifact 来源链见 [Raw Evidence](./PatchouliPageFoldingRawEvidenceDesign.md)，未结束 turn 的摄入见[长 Turn 专项](./long-running-agent-intra-turn-context-folding.md)。

## 8. 开放问题

本文讨论外部输入、路由与资料交接。会话键的映射与 Workspace 分区见 [Import Bus](../system/import-bus.md)，Alice 的会话压缩见[执行器的会话上下文视图](../alice/agent-runtime.md#31-会话上下文视图)。

### 8.1 设计问题的归属

外部输入立项时，根据第 2 至 6 节收敛事件表达、幂等、顺序、路由结果与资料交接。[原始资料保存](./PatchouliPageFoldingRawEvidenceDesign.md)说明保留与生成来源的约束。[短期记忆](./short-term-memory-and-context-compaction.md#72-系统帮助恢复候选)讨论进展送达对上下文预算和前缀缓存的影响。

### 8.2 外部会话的后续事项

各留一行，需要时再展开；括号内为相关章节与归属方向。

- TurnEvent 新增 kind、来源与时间、外部调用关联和多模态引用；外部来源的调用关联规则（第 2.3、5 节；controller 模式）。
- `InteractionPayload` 增加会话与顺序字段，明确外部轮次标识与 `interaction_id` 的映射（第 2.2、6 节，controller 模式）。
- 封口信号、迟到、重复与 sequence 缺口；开放段容量与无 user 事件的接收（第 4.1、5 节；controller 模式）。
- Topic 资料的来源与保留、归属和追加结果是否对外可查、如何控制可见性（第 4 节）。
- 路由指令的优先级与显式 attach，以及是否允许补入池外的历史候选（第 4 节）。
- Gateway 的会话提示（恢复已有会话或新开会话）的判断方式、提议的呈现与确认（0.1、0.2；后续版本，路由上下文的矛盾见 0.2）。会话提示不要求外部会话保存话题标识。

## 9. 设计需满足的行为约束

以下是候选设计必须满足的行为，不是测试计划：

- 同 Session 跨多个 Topic 仍按序提交；显式 new/continue/attach 不合并历史；生成材料折叠不改写仍在保留范围内的 Session 原事件；完整资料集合与删除语义按 Raw Evidence 收敛。
- 两个相邻工具调用后的无关联结果不会被强配到最后一个动作；孤立结果、无 user 消息、未知事件、多模态引用和部分失败交互可保留并报告投影缺口。
- 重复封口与提交沿用同一交互标识。原文写成后丢失回执，重试不重复建题或追加。重启时原文还没写成的，按[话题系统能核实的归属](./topic-system.md#43-回执丢失后怎样认出重交)处理。同标识内容不同、来源顺序冲突、迟到事件分别处理。
- 同名外部 conversation 在不同 source 或 Workspace 中隔离；Session 读取和结果查询均校验权限，猜中 interaction_id 或 topic_id 不授予访问权。
- 归属确认与原文写成可以分别核对。结果查询过期不能作为从未提交的证据。

## 10. 交互提交收束与话题按需创建

[任务进程](../workspace/task-process.md)与 [Import Bus](../system/import-bus.md)都需要让轮内操作与交回的原文指向同一个话题，并得到写回结果。重建后的目标见[从进入话题到原文写回](./topic-system.md#23-一轮交互何时算收下)。以下 10.1、10.2 说明宿主保留的按需创建流程及其前提。接入新的话题系统时，再按入口实际需要设计公开路由。

### 10.1 背景

- **预建话题把提交绑在准备上**：结算要补偿准备阶段新建的空话题，并为准备阶段检索到的记忆记录命中；Patchouli 为此要持有结算续行、对实际所在话题的核对与清理路由。
- **交互提交曾有两个互不相通的入口**：Alice 一侧由 Patchouli 内部入队并等待，plugin 一侧的查重、等待与失败归类都在 Import Bus 里。
- **写入在派发时需要话题**：WRITE/UPDATE 在执行期间派发给 Patchouli 生成，生成按话题取材料（话题的进展记录与最近几轮的原文；话题不存在时按空材料），并按话题登记主动写入生成的记忆；workspace 一侧的意图登记挂在这一轮上（`process_id`）。
- **清理会误删**。Agent 先写入、CPU 随后没有输出时，话题仍可能没有收到交互。仅凭时间线为空就回滚话题，会忽略已经发生的写入。

### 10.2 宿主保留的按需创建流程

1. **宿主原有的建题时机**。主动对话选择新开时，[任务进程](../workspace/task-process.md#53-话题何时确定)将建题推迟到首次写入或交互提交。重建后的 Controller 在执行前即可取得具体话题，空话题可以保留，无须在提交时补偿删除。
2. **轮内操作不代替交互提交**。主动写入可以使用[已经建立的空话题](./topic-system.md#23-一轮交互何时算收下)。交互没有交回时，调用方不回滚话题或已发生的写入。
3. **检索命中在每次检索时记录**，不等到交互提交。
4. **准备与提交拆成单独的能力层调用**，不与 Patchouli 强耦合。
5. **入口共用一次提交的语义**。提交成功以写入话题时间线为准，无须约定内部排队方式。
6. **Alice 一侧与 Import Bus 共用 root API 的方法**，这是统一交互提交的核心。
7. **写入先授权、再建立话题**，MCP 同样：被拒的写入不触发路由、建立话题或 话题换出。
8. **交互提交与写入时确定话题收束为 root API 的两个方法**，入口各授权一次：
   - “提交交互”接收封口后的交互与话题来源（已确定的话题、Gateway 的新话题决定，或一轮待路由的导入）。需要路由时先在方法内查重，未接纳或应用失败的才做 PASSIVE_MEMORY 路由，然后交给 Patchouli 的“提交并等待应用”，返回结构化结局；
   - “为一轮确定话题”：按 Gateway 的决定，或在方法内查重、路由之后，确认或建立话题；
   - 查进度、路由与等待不是单独的 root 方法；接纳失败、应用失败与超时的归类只在 Patchouli 一侧做一次；
   - 写入的顺序是：授权 → UPDATE 的基础冷读 → 确定话题 → 同步段登记 → 派发；请求级提交的派发话题参数是一个确定话题的回调。
9. **主线程在 PREPARE 开始时派生**：Profile 解析之后派生主线程，预检索按 Gateway 的检索计划经操作入口以主线程提交，与 Alice 的 SEARCH 走同一条路；请求级提交只给不建进程的入口。主线程从 PREPARE 存在到 Actor 阶段结束，停止被接受后预检索随线程结束被拒绝。

### 10.3 与短期记忆形态的关系

进入话题后，即便尚未发起写入、也没有短期进展，轮内操作仍有具体的话题可用。可取用的原文取决于入口实际交付了哪些材料。话题已经建立，并不能证明本轮事件已可供生成使用。

同一轮后来被另一项工作引用，仍然可以核对[当时的归属](./topic-system.md#23-一轮交互何时算收下)。[短期进展](./short-term-memory-and-context-compaction.md#12-定位)按话题内的交互顺序整理，无须按会话重新切段。
