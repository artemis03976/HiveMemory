---
title: 原始资料保存：交互、话题归属与生成来源
status: idea
horizon: candidate
owner:
  - workspace
  - patchouli
scope: session-topic-artifact-raw-evidence-lifecycle
related_current:
  - docs/workspace/README.md
  - docs/patchouli/perception.md
  - docs/patchouli/artifacts.md
  - docs/patchouli/generation.md
  - docs/system/import-bus.md
related_ideas:
  - docs/ideas/topic-system.md
  - docs/ideas/short-term-memory-and-context-compaction.md
  - docs/ideas/long-running-agent-intra-turn-context-folding.md
  - docs/ideas/tool-results-in-memory-processing.md
  - docs/ideas/external-session-and-topic-projection.md
  - docs/archive/ideas/settlement-multi-memory-extraction-and-dedup.md
related_docs:
  - docs/archive/plans/v0.7.2-generation-material-and-raw-evidence.md
  - docs/archive/todo/generation-material-filtering-and-truncation.md
last_reviewed: 2026-12-18
---

# 原始资料保存：交互、话题归属与生成来源

回查一段工作时，读者想知道当时发生了什么。核对某一版记忆时，读者还要知道生成那一版时有哪些材料，哪些片段被引用。前者需要随工作增长的历史，后者需要固定当时的范围。两者可以共用原文。

当前能力以 [Workspace](../workspace/README.md)、[短期记忆](../architecture/short-term-memory.md)、[Artifacts 与来源追踪](../patchouli/artifacts.md)和[记忆生成](../patchouli/generation.md)为准。Alice 压缩算法与检查点见 [Agent Runtime](../alice/agent-runtime.md#31-会话上下文视图)与[会话资源](../workspace/sessions.md)。本文维护原始资料的保存、交接与来源生命周期。正文是已定的设计，候选设计标“候选”。

## 0. Topic 之后的原始证据保存与生成材料

[短期记忆](../architecture/short-term-memory.md)保留已接收的原文，折叠只改变生成视图。一次沉淀捕获的[交互快照](../patchouli/artifacts.md#21-interactionartifact)包含已折叠的轮次和已有折叠记录。多次沉淀会重复保存先前的原文，进展目录则只留在话题日志中，随日志清理而消失。保存工作历史和固定某次生成的来源范围需要分别考虑。

### 0.1 已定的设计

- **不截断一轮交互**。保全实际收到的工具调用与结果。生成视图可以限制单次外部工具结果的展示长度（`max_result_chars`），不能据此裁掉保存的原文或截断整轮。展示长度与[记忆加工时的计量、表达与取用](./tool-results-in-memory-processing.md)分别考虑。
- **价值不由入口判定**：结算不按入口的价值标记筛选材料，`worth_saving` 已移除；价值体系另行重新设计，不在现有信号上增补。
- **R-1 不分片**：完整材料超出提取模型的窗口时，不按范围分片生成。话题本来就是用来聚合同一语义的片段，再按范围分片生成，相当于人为打散这一结构；按范围分片、再由后台异步 refinement 的做法同样不采用。单个超大轮次照常接收；一次性生成在沉淀时照常折叠，读各次折叠的摘要与最后一次折叠之后的原文，完整资料只做保存。
- **R-2 交互原文的保全**。Patchouli 全量保存成功交给话题的每轮交互及其首次归属。进展与折叠是后来根据原文写成的记录，也要保留各自的覆盖范围。即使没有产出任何中期知识，工作历史仍可核对。

一次性生成遇到单轮上百次工具调用时，输入仍可能超出提取模型的窗口，任务以 `model_context_window_exceeded` 失败，原文留在来源 InteractionArtifact 中但没有记忆引用它（[记忆生成](../patchouli/generation.md#8-当前限制)）。[轮内的事件边界](./long-running-agent-intra-turn-context-folding.md#23-turnsegment不可随意拆分的容量单元)可以帮助[生成取材](./short-term-memory-and-context-compaction.md#61-折叠)控制预算。是否提前写出短期进展是另一项判断。

## 1. 问题与范围

上下文压缩允许原文退出模型的工作视图，但摘要具有损失，不能因此让原文在资料层消失。后续用户纠正、记忆更新、高保真提取、审计和调试，都可能重新需要当时未被摘要选中的细节。未来的对话编辑、回退和分支，也需要能够区分完整记录与某次执行使用的派生视图。

同一份资料涉及四个可以分别判断的问题。

- 原文保存划定交接成功的边界，保证已接收的资料在话题退出活跃池后仍可查回。
- 上下文压缩决定某次模型调用需要看到哪些内容。Alice 与 Patchouli 分别维护各自视图。
- 记忆生成决定哪些内容形成或更新正式 Memory，并记录其来源。
- [历史回查](./memory-read-side.md#41-两条读法共用一份证据)决定读者能从什么线索重新找到原文。生成时未被选作依据的材料，将来仍可能有用。

“已退出上下文”不等于“资料可删除”，“保存了资料”也不等于“已生成 Memory”。本文所说的完整，是约定接收范围内实际取得的原始事件、工具输入输出、交互结局和关联资料，不承诺恢复外部 harness 从未交付的内容，也不包含模型未公开的内部推理。

## 2. 当前实现基线与缺口

以代码为准。

| 环节 | 当前证据 | 与全链路目标的差距 |
|:---|:---|:---|
| Session | [ConversationSessionService](../../src/hivememory/workspace/sessions/service.py)按封口顺序保存 `ConversationTurn` 与 payload 深拷贝；有容量限制，同会话只允许一个进程认领；删除不级联 Topic/Memory，关闭时清空（[会话资源](../workspace/sessions.md)） | 进程内记录，没有编辑、回退、分支或会话持久化；保存范围受 payload 与生产者实际输出约束 |
| 主动交接 | [交互封口](../../src/hivememory/core/protocol/sealing.py)组装 `InteractionPayload`。任务进程对有输出的 completed/cancelled/failed 轮次封口，提交交互后写入会话 | 只在轮次封口时交接。Session 写入与 Patchouli 应用没有跨系统原子事务 |
| Topic | PerceptionFamiliar（`patchouli/services/perception.py`，删除前最后版本见 `0d304b3f`）按顺序保存全部交互记录与折叠记录，折叠只推进折叠位置；一次性生成的材料在沉淀任务里由二者推出 | 每个话题一条只追加的日志，发生时落盘，正常关闭与进程崩溃之后都读回（不 fsync，断电可能丢失最后几行）；退役前保存全部记录，没有容量上限以外的背压（[短期记忆](../architecture/short-term-memory.md#7-保存与重启)） |
| 沉淀与生成 | [沉淀材料](../../src/hivememory/engines/perception/models.py)冻结全部原文、已有折叠与进展。模型视图由[请求准备](../../src/hivememory/patchouli/control/memory_generation/request_preparer.py)按沉淀方式构建，主动写入另取进展与最近几轮 | 话题扫描（`patchouli/services/perception.py`，删除前最后版本见 `0d304b3f`）启动写进展后即可触发沉淀，冻结时可能还没有这批交互的进展 |
| 来源 Artifact | [生成协调器](../../src/hivememory/patchouli/control/memory_generation/coordinator.py)把进展交给生成请求。[交互快照](../../src/hivememory/engines/artifacts/interaction.py)保存交互与折叠，未保存进展 | 捕获失败时生成仍能继续，版本记录成功也无法证明原文已保全 |

Session 是进程内资源，不跨重启恢复；Topic 的日志跨重启读回，Artifact 已有文件保存能力。

## 3. 谁保管资料，谁使用资料

```mermaid
flowchart TD
    C[任务进程封口的交互] --> S[Workspace 会话记录]
    S --> A[Alice 执行视图]
    C --> P[Patchouli 应用交互]
    X[外部入口交付的交互] --> P
    P --> R[保存原文与首次话题归属]
    R --> T[按话题维护短期进展]
    R --> G[生成时取用原文]
    T -->|进展目录| G
    G --> F[固定本次来源范围]
    F --> M[记忆版本引用来源和片段]
```

图中的连线表示资料依赖。Workspace 的会话服务于前台连续性，按会话保留对话顺序。任务进程直接交付交互，外部入口可以在没有本地会话的情况下交付。同一会话可以切换话题，同一话题也可以汇集多个会话、多个参与者的交互。

Patchouli 保管交付成功的原文与归属。会话删除、压缩或关闭之后，仍须能独立读取这些资料。短期进展与中期版本指向同一份原文，各自说明覆盖或引用了哪些部分。生成可以多次使用这些交互，原文只需保留一份。具体的文件布局与存储介质可以独立选择。

## 4. 完整资料与一次性生成的材料

话题历史保留全部已接收的交互，模型按本次任务取材。一次性生成读取较早部分的折叠摘要与后续原文。折叠位置只对这种取材方式有用，它不能证明前面的内容已形成知识，也不能作为释放历史的依据。当前实现见[短期记忆的折叠](../architecture/short-term-memory.md#44-折叠)。

Alice 压缩执行视图与一次性生成折叠材料可以复用 token 计算、分段与摘要校验等机制。它们分别维护覆盖范围、检查点和保留策略。Alice 已压缩的进度不能证明 Patchouli 已接收资料，折叠也不能证明 Memory 已生成。见[会话压缩与进展的边界](./short-term-memory-and-context-compaction.md#82-两边的关系与不变量)。

外部 harness 交付的 summary/checkpoint 应标明来源、覆盖范围与已知损失，作为辅助资料保存，不能冒充未提供的原始事件，也不能直接覆盖 Topic 的既有摘要。对于未知事件、多模态引用或无法形成完整 action 的片段，保存原事件与报告投影缺口优先于静默丢弃。

## 5. 交接、冻结与来源引用

### 5.1 已封口的交互与首次归属

按[话题的接收边界](./topic-system.md#23-一轮交互何时算收下)，整轮成功追加时一并保存原文、唯一话题归属和话题内的位置。保留交互标识以便重交时核对，保留轮次标识与轮内事件序号以便引用。另一项工作后来引用这一轮，不新增一份归属。外部来源与顺序见[外部会话 Idea](./external-session-and-topic-projection.md#41-分开维护的状态与迟到事件)。

[提交队列](../patchouli/perception.md)的接纳发生在应用之前。成功追加后，短期工作视图才能包含这一轮。只有确认此前没有写成时，才按交接规则重试。回执丢失或队列结果过期，都不能证明这一轮没有写成。普通运行时事件只供观测。

V1 处理已封口且归属明确的整轮交互。若要在归属未定或轮次尚未结束时就保全输入，提前接收的内容如何与最终原文核对，见[长 Turn 的候选数据流](./long-running-agent-intra-turn-context-folding.md#32-候选数据流)。

### 5.2 从 Topic 资料到 Artifact

某次生成可以按话题位置固定当时的取材范围。比如截止于第 12 轮，下一轮即使是几天前发生、今天才补交的讨论，也不会进入这个旧范围。[短期进展](./short-term-memory-and-context-compaction.md#3-话题的进展)和一次性生成的折叠各自记录覆盖的原文范围。生成时有机会选用的原文，与模型实际读到的片段需要分别核对。

按[版本的段引用](../patchouli/generation.md#22-段标签与记忆引用)核对原文时，用轮次标识与轮内事件序号定位，段标签只在当次生成材料中有效。原文范围、进展目录与折叠摘要需要分别说明。只拿到工具结果的短标识或指向临时附件的引用时，不能据此声称已经保全正文。

[交互快照](../patchouli/artifacts.md#21-interactionartifact)当前在生成时捕获，可能失败。若只依靠这些快照，清理话题日志会让没有其他副本的内容丢失。保全原文应当在交互成功应用时完成，生成再固定来源。

### 5.3 Memory 的来源关联

Memory 关联来源 Artifact，不把原始对话嵌入每条知识正文。一份来源可以支撑多条 Memory，也可以在后续修订中被再次读取；生成任务的身份与原始交互身份不互相替代。

当前，交互快照捕获成功后，即使提取失败、没有产出或结果为 TOUCH，也可能留下一份没有记忆指向的快照。不同结果的挂载行为见 [Artifacts](../patchouli/artifacts.md#3-生成链中的写入顺序)。缺少记忆引用不能成为清理历史的理由。

### 5.4 导入轮次的原始时间（候选）

[当前导入模型](../../src/hivememory/system/services/import_bus/models.py)没有传递外部轮次的开始和结束时间。[话题交互记录](../../src/hivememory_lab/legacy/topic_log.py)中的时间记录这一轮何时被接收。集中导入时，几周的交谈可能在几十分钟内送达。仅凭接收间隔无法复原用户当时的停顿。

按[话题时间线](./topic-system.md#25-事情何时发生系统何时知道)区分来源时间与接收时间。候选做法是导入时随原文保留来源确实提供的开始、结束或事件时间，缺失时明确为未知。接收时间另记。同一话题的稳定位置由成功追加的顺序确定，不按任一时间戳重排。

传递这些信息会涉及 Import Bus 公开契约。历史回放可以在同一来源的时间可信时，按原来的间隔检验进展和沉淀的触发规则。回放不能假定当时已经收到后来才补交的资料，也不能用另一个会话的时钟替本会话补出时间。

## 6. 材料消费

保存完整资料不意味着一次生成请求读完全部历史。分析与生成使用有界视图，不分片、不做后台的异步 refinement（第 0.1 节）。

同一份原文可能被主动 WRITE/UPDATE 与结算重复消费。Perception 管理资料及话题生命周期，不负责追踪“每一块是否已经生成过一条记忆”；生成侧管理重复与来源关系，不为了保存完整资料再引入一套与 Memory 结算竞争的状态机。

前台响应的延迟目标保持不变。来源保存可以与生成分开安排，但不能先释放唯一资料副本，再期待后台补回。

## 7. 保留、容量、删除与失败

### 7.1 历史与工作状态

已成功接收的交互全量保留。时间流逝、话题池容量、短期窗口和对记忆价值的判断都不能触发原文淘汰。正常退役和主动丢弃都会结束活跃状态，既有原文、进展、折叠和记忆仍然存在。主动丢弃还要阻止后续新发起的整理和沉淀，已接纳的生成按原范围收尾。

会话正文、外部入口尚未交付的部分与未封口的材料各有独立的保存边界。保全已接收的交互不要求会话服务跨进程恢复。

### 7.2 保存承诺决定失败处理

容量不足或追加失败时，交互不能算作应用成功。已经保存的历史不能依赖后续生成成功才能保住。生成来源固定失败、读取时资料损坏、上游从未提供正文，三种情形需要分别报告。

候选做法是让依赖交互的版本在来源范围固定后才能提交。需评估来源存储不可用时对生成的影响。现行的[来源捕获失败语义](../patchouli/artifacts.md#5-可选旁路与失败语义)允许生成继续。

### 7.3 引用、隐私与删除

保留原文不会扩大权限。看得到一条知识，不代表可以读它引用的全部交互。回查仍须校验 Workspace 归属和来源可见性。

明确要求擦除来源资料是独立的问题。多条记忆可能共享来源，进展与折叠也可能含有敏感内容。需要另行确定擦除范围、派生内容的处置以及如何告知读者旧依据已不可用。

## 8. 与编辑、回退和分支的关系

完整会话记录是这些能力的前提，但不会自动带来版本化能力。要区分“当前选中的会话历史”与“当时已经交接并用于生成的来源”。修改或回退 Session，不原地改写已有 Artifact，也不无条件撤回独立提交的写入或删除正式 Memory。

候选方向：资料交接、压缩检查点和来源引用绑定具体历史范围；引入修订或分支后，再绑定对应版本。受影响的 Alice/Topic 派生视图可以失效并重建，既有 Artifact 保留当时事实；已生成的 Memory 怎样纠正，由显式的更新、失效或回档规则决定。

不提前引入完整分支图、统一事件日志或修订字段。只需避免把“某个 Session 当前内容”作为长期稳定证据，并为旧版资料保留、分支共享、删除和重算留下清晰边界。

## 9. 已知缺口与待设计范围

### 9.1 范围的划分

本文维护原文保存、跨入口来源、生成与删除的生命周期。[一次性生成取材](./short-term-memory-and-context-compaction.md#61-折叠)讨论材料块数和 token 预算、摘要增长与超长轮次。[长时间运行 Agent](./long-running-agent-intra-turn-context-folding.md#14-跨入口上下文的已知缺口与专项范围)讨论前台的跨入口上下文缺口。Alice 的对话历史来自 Session。Gateway 的分析、进展写作、主动写入与馆长都不读折叠摘要。

### 9.2 保留的资料链问题

| 工作域 | 尚需回答的问题 |
|:---|:---|
| 完整范围与跨入口 | 哪些事件、工具结果、多模态与附件内容被承诺保存；来源未提供与投影丢失如何区分；混合来源 Topic 如何保留可靠 provenance |
| 交接与引用 | 在话题确定前或轮次未封口时提前接收，如何保存身份、顺序与缺口，重试时如何续接 |
| 冻结与生成 | 如何校验固定范围而不重复存放原文，来源记录失败时怎样处理依赖它的版本 |
| 容量与生命周期 | 长期积累的容量如何观测和管理，存储不足时如何告知提交方，显式擦除时如何处理共享引用和派生内容 |
| 后续编辑能力 | 未来修订/分支如何寻址来源、使派生视图失效并处理既有记忆；与会话持久化的范围如何分别安排 |

### 9.3 怎样确定一次交付的边界

从实际缺口提取可独立验收的工作。每次只对涉及的交接与保存范围回答以下问题，不要求同时完成压缩、增量交接、持久化和高级会话功能。

1. 通过实际案例明确要保全的资料范围、质量收益与当前丢失点，并决定接收和交接成功的含义。
2. 确定 Session、Topic、任务持有材料与 Artifact 的生命周期和稳定引用保障，覆盖跨入口、失败、重试、取消与关闭。
3. 明确保留、容量、隐私和删除规则，核对资料保全与延迟目标、失败处理是否相容。
4. 按 [Plans](../plans/README.md#成型时补齐的内容) 在成型时确定相关契约、迁移与验证归属。

会话原始数据持久化可以独立立项，不是开始梳理和贯通进程内完整资料链的前置条件。
