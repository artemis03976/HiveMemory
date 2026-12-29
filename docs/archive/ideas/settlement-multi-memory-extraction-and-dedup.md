---
title: 话题结算的多条提取、查重与更新
status: archived
archived_at: 2026-11-01
implemented_by: v0.7.2 查重与更新（archive/plans/v0.7.2-dedup-merge.md，PR #154）与一个话题提取多条记忆（archive/plans/v0.7.2-multi-memory-extraction.md，PR #155）
superseded_by: docs/patchouli/generation.md
owner: patchouli
scope: settlement-multi-memory-extraction-dedup-signal-and-update-mechanism
related_current:
  - docs/patchouli/generation.md
  - docs/archive/legacy-architecture/patchouli/retrieval.md
  - docs/patchouli/memory-compiler.md
  - docs/patchouli/memory-library.md
  - docs/archive/legacy-architecture/patchouli/lifecycle.md
related_todos:
  - docs/todo/generation-dedup-decision-signal.md
related_ideas:
  - docs/ideas/PatchouliPageFoldingRawEvidenceDesign.md
  - docs/ideas/external-actor-registration-and-runtime-access.md
  - docs/ideas/VitalityScoringLongTermEvolutionIdeas.md
last_reviewed: 2026-11-01
---

# 话题结算的多条提取、查重与更新

> 已归档（2026-11-01，v0.7.2）。G-1、G-3 已随两份计划实施，当前事实见 [Patchouli 生成](../legacy-architecture/patchouli/generation.md)；未决定的 G-2 判定信号移交[查重 Todo](../../todo/generation-dedup-decision-signal.md)，其余事项的去向见文末“归档说明”。以下正文保留归档前的原文，链接已改为归档后的相对路径。

## 0. 文档性质

本文是 v0.7.2（生成质量）的设计讨论，为两份计划供料：一个话题提取多条记忆，以及查重与更新机制。两份计划各自在阻塞问题决定、能够立即执行时建立，彼此不预设先后。当前行为以 [Patchouli 生成](../legacy-architecture/patchouli/generation.md)为准；查重失灵的证据与完成条件见[生成查重的决策信号 Todo](../../todo/generation-dedup-decision-signal.md)。

同一版本的另外两个方向分别在其他 Idea 中讨论：生成材料修正与 Topic 之后的原始证据保存见 [Raw Evidence Idea](../../ideas/PatchouliPageFoldingRawEvidenceDesign.md#0-topic-之后的原始证据保存与生成材料) 第 0 节；plugin 模式开放 WRITE 与 UPDATE 见[外部 Actor Idea](../../ideas/external-actor-registration-and-runtime-access.md#v072plugin-模式开放-write-与-update)。

## 1. owner 决定

- （2026-10-30）v0.7.2 的版本目标是生成质量，版本内要完成一个话题提取多条记忆的能力。
- （2026-10-30）owner 判断：Claude Code 真实使用中暴露的生成问题，约有一半是因为 plugin 模式没有接回 agent 对记忆的写入能力。该模式下 WRITE 与 UPDATE 从未发生，而主动链路中显式的 UPDATE 能正常更新记忆。v0.7.2 同步开放这两项能力，见外部 Actor Idea。
- （2026-10-31）查重命中已有记忆后不再整体覆盖（G-3）。查重判定合并时，先照常把草稿落库为一条新记忆，再向生成队列提交融合任务，由 Patchouli 把两条相似的记忆融合为一条。
  - 这种融合接近原本为记忆生命周期安排的合并：输入是两条正式记忆。
  - 不复用 Mode C。Mode C 的输入是一条记忆加修改指令与新素材，强制它接收两条记忆，会让它失去对 UPDATE 的支持。
- （2026-10-31）查重的判定信号（G-2）暂不改动，不阻塞查重与更新的计划。理由是现行信号姑且能达成查重的目的；之后可能另行调研新技术来解决。
- （2026-10-31）记忆的写入与访问主要由执行者经记忆工具主动完成：只有执行者知道什么是一手且重要的。话题结算的被动提取（Mode A）作为兜底。owner 之后为没有原生记忆的 harness 编写 skill，引导 agent 主动使用记忆工具（第二个 harness 见 [DeepSeek Harness 调研需求](../../research/deepseek-harness-plugin-survey.md)）。多条提取仍在版本内完成，G-1 先以 HiveMemory 自己的话题离线回放取证（第 4 节）。
- （2026-11-01）多条提取采用 G-1 的选项 A：extractor 一次调用输出草稿列表；同时把 Librarian 的输出上限提高到 16384 或更高。主动写入的内容被 Mode A 再提取一遍，是早已接受的代价，依赖查重与合并完成去重与迭代更新。计划：[一个话题提取多条记忆](../plans/v0.7.2-multi-memory-extraction.md)（2026-11-01 归档）。

## 2. 问题

### 2.1 一个话题至多一条记忆

Mode A 的 extractor 对整段话题材料只返回一份草稿，同一话题中讨论过的多项决定、事实或偏好只能压进一条记忆，次要内容往往只留在正文里。检索的稠密与稀疏向量只由标题、类型、标签与摘要编译，只写在正文中的内容因此检索不到（[Patchouli 生成](../legacy-architecture/patchouli/generation.md#8-当前限制)第 8 节）。MCP 记忆访问的第一个检索落空样本，原因之一就是这一点（[已归档的观察 Todo](../todo/import-bus-real-use-observation.md)）。

### 2.2 查重分不开相关记忆，命中后整体覆盖

Todo 记录了 2026-10-29 的离线复现：用当前的嵌入模型做“记忆对记忆”的比较时，dense top-1 余弦区分不了“同一件事”与“同一项目里的其他事”，相关对与无关对的分数之间没有间隔；同一条记忆拿自己来比也够不到 TOUCH 的阈值。

Todo 登记时查重只做过 CREATE。2026-10-29 晚至 10-30，同一项目的记忆增多后，UPDATE 开始发生。Claude Code 插件接入（10-27）以来共 19 次查重决策：15 次 CREATE、4 次 UPDATE、没有 TOUCH。4 次 UPDATE 的相似度在 0.81～0.85 之间，构成两条链，每条都被连续覆盖了两次：

| 最初的记忆 | 第一次覆盖后 | 第二次覆盖后（当前版本） | 当前版本丢掉的内容 |
|:---|:---|:---|:---|
| v0.7.1 记忆访问设计决定：P-1c/P-9c/E-2/E-3b/E-7 与 harness principal 复核 | v0.7.1 记忆访问 MCP：阶段 1-2 实现与操作入口统一出口设计 | v0.7.1 记忆访问：操作入口单一出口与 actor 授权合并 | E-2、E-3b、E-7 等设计决定；当前正文只剩阶段二的返工 |
| v0.7.1 版本剩余工作梳理与收尾建议 | v0.7.1 收尾审计：Import Bus 归档、int8 移出与文档收口 | v0.7.1 版本收尾：提交、推送并创建 PR #148 | 剩余工作的分析与建议；当前正文中“合并后待办”在生成时即已过时 |

两条链都出自同一会话中先后进行的几段工作：空闲结算把它们拆成不同话题，后一段的草稿与前一段的记忆相似度落入 UPDATE 区间，按现行规则整体覆盖。被覆盖的版本保留在 MemoryVersionArtifact 中，检索与读取只看到最新版本。同一项目的记忆越多，这种情况越常见。

## 3. 现状事实（代码核对，2026-10-30）

> 查重与两种 UPDATE 两条已随[查重与更新计划](../plans/v0.7.2-dedup-merge.md)改变（2026-10-31），提取一条已随[多条提取计划](../plans/v0.7.2-multi-memory-extraction.md)改变（2026-11-01），当前行为见 [Patchouli 生成](../legacy-architecture/patchouli/generation.md)第 3.1、4 节；其余各条仍然成立。

- **提取**：`BaseMemoryExtractor.extract` 返回 `ExtractedMemoryDraft | None`（[生成接口](../../../src/hivememory/engines/generation/interfaces.py)）；Mode B 以 `WriteFocus` 为核心，Mode C 以 `UpdateFocus` 为核心，各自只产出一份草稿。
- **查重**：Mode A/B 以 `title + summary` 对中期库做 dense top-1 检索；大于 0.95 时按内容是否一致判为 TOUCH 或 UPDATE，0.75～0.95 判为 UPDATE，其余判为 CREATE（[Deduplicator](../../../src/hivememory/engines/generation/deduplicator.py)，阈值见 `configs/config.yaml` 的 `patchouli.generation.deduplicator`）。
- **两种 UPDATE**：查重判出的 UPDATE 用草稿内容整体覆盖已有记忆的 head；显式的 UPDATE（Mode C）用 extractor merge 生成新正文与 changelog，merge 失败时有追加或保留旧正文的回退（[Patchouli 生成](../legacy-architecture/patchouli/generation.md#33-mode-c主动-update)第 3.3、4 节）。
- **嵌入文本**：入库按 `Title/Type/Tags/Summary` 模板编译，查询文本是 `title summary`，两者形态不同（[嵌入处理器](../../../src/hivememory/engines/memory_compiler/handlers/embedding.py)）。
- **来源**：一次结算捕获一份 InteractionArtifact，按生成结果挂载来源引用（[Artifacts](../legacy-architecture/patchouli/artifacts.md)）。

## 4. 待决问题

每个问题只列选项及其影响，不作选择；选项顺序不代表倾向。

### G-1 一个话题的多条记忆怎样提取

阻塞多条提取的计划。

**owner（2026-11-01）**：采用选项 A，Librarian 的输出上限提高到 16384 或更高；问题关闭（第 1 节）。

> 2026-11-01 已随[多条提取计划](../plans/v0.7.2-multi-memory-extraction.md)落地，当前事实以 [Patchouli 生成](../legacy-architecture/patchouli/generation.md#31-mode-a被动观察--archive)第 3.1 节为准；本节的选项、影响与回放记录保留为设计依据，不再随实现更新。

| 选项 | 内容 | 影响 |
|:---|:---|:---|
| A | extractor 一次调用输出草稿列表 | 每个话题仍是一次模型调用；草稿之间的边界完全由模型决定；全部草稿共用 Librarian 的输出上限（`max_tokens` 8192），而现在单条正文就可达数千字；输出截断或无法解析时全部草稿失效，Mode A 把它记为没有产出、不报错（生成侧不读 `finish_reason`） |
| B | 先由模型列出话题中的议题，再逐个议题提取 | 每个话题 1+K 次模型调用，每次都读完整材料，可借提供商的前缀缓存减少重复输入；议题清单可以检查与记录；每条各有输出上限，单条失败只影响该条 |
| C | 按材料的稳定范围（例如连续的轮次段）分片，逐片提取 | 与原始证据的分片读取一致，可以承接超出模型窗口的材料；同一议题跨片时会拆成多条，依赖查重合并 |
| D | 其他 | —— |

**owner（2026-10-30）**：选项 C 不予采纳。话题本来就是用来聚合同一语义的片段，再按范围分片生成相当于人为打散这一结构；理由与 [Raw Evidence Idea](../../ideas/PatchouliPageFoldingRawEvidenceDesign.md#01-已定的设计) 第 0.1 节的 R-1 相同。G-1 仍在其余选项之间待决。

两种选项共同的影响（分析，2026-10-31）：

- **查重可能把拆开的草稿合回去**：同一话题的多条草稿大多出自同一项目，而 dense top-1 分不开同一工作与同项目的其他记忆（第 2.2 节、G-2）。拆开的草稿可能多数落入 SIMILAR，再被合并任务并回已有记忆；同一批中两条命中同一条记忆时，并发执行的后一个合并因版本已变失败，留下重复。回放中没有出现这种情况（见下文的离线回放）。
- **一批草稿的提交**：现在一次任务至多提交一条记忆，以下情况在计划中按候选设计处理，不另设问题。别名生成只检查已落库的占用，同一批中后缀相同的草稿会拿到同一 alias；Familiar 依次提交，中途失败时已提交的记忆保留而任务失败，控制面只在任务成功时提交合并提名；同一批草稿之间不互相查重。多条只涉及 Mode A，Mode B/C 与写入句柄仍是一条。
- **评估**：G-1 决定前，用已保存的结算原文离线回放约 10 个真实话题，比较 A、B 的拆分结果，再把每条草稿对当前库查重，统计落入 SIMILAR 的比例。这一比例同时用于判断 G-2 是否需要在多条提取的计划之前重新讨论。已于 2026-11-01 完成，结果见下。

离线回放（2026-11-01）：

- **样本与方法**：
  - 取 10 个 10-30 之后的真实结算原文，都是 Claude Code 开发 HiveMemory 的会话，2–21 轮，1 万～82 万字符。
  - 用 Librarian 模型（`deepseek/deepseek-chat`）分别跑现行单条提取、选项 A 与选项 B。A、B 使用同一段拆分粒度说明，B 的每条提取都读完整材料。
  - 每条草稿按现行规则对当前库做 dense top-1 查重，同一话题此前生成的记忆不参与比较。
  - 回放脚本是临时脚本，不在仓库中。

| | 现行单条 | A | B |
|:---|:---|:---|:---|
| 草稿数（每个话题） | 10（1） | 73（4–12） | 115（4–25） |
| 正文长度中位数 | 1700 字符 | 656 字符 | 1143 字符 |
| 对当前库判为 SIMILAR | 1 | 1 | 2 |
| 同一话题内有相似度高于 0.75 的另一条 | — | 5% | 23% |
| 总用量 | 88 万 token | 91 万 token | 1288 万 token |
| 输出截断或无法解析 | 0 | 0 | 0 |

- **单条提取丢掉大部分内容**：例如“生成材料修正与原始证据保存实现”话题只得到一条关于折叠阈值默认值的记忆，Topic 保存交互与折叠记录等主线工作都没有留下。
- **拆开的草稿没有被查重合回去**：拆细后与已有记忆的相似度下降，A 的中位数为 0.646，单条为 0.718。
- **A 的输出接近上限**：在最大的话题（21 轮、12 条草稿）上，A 的输出估计约 7.7k token，接近 Librarian 的输出上限 8192；更长的话题会被截断。
- **B 拆得更细，用量高**：同一项决定在同一批中出现两次的情况较多（例如 E-8 的决定与它的提交各成一条）；每条都重读完整材料，用量是 A 的 14 倍。
- **草稿全部入库之后的查重**：把 A 的草稿两两比较，模拟它们都入库之后再查重。
  - 73 条中有 18 条（25%）在其他话题中有高于 0.75 的近邻。其中 17 对是同一件事或同一工作的不同阶段，1 对是不同的 PR（#148 与 #153）。
  - 阈值附近两侧都有例外：低于阈值的真重复（0.744），以及刚低于阈值的误配（0.748）。
  - 在细粒度记忆上，现行阈值大体能区分，但边界两侧仍有重叠；合并任务的数量会随之增加。
- **进度与状态类条目**：草稿中有一类这样的条目（例如“工作区当前状态”“计划当前进度与阶段三待办”“阶段二验证结果”），生成后很快过时；拆成多条后，它们各自成为一条记忆。
- **样本局限**：样本全部来自同一项目的开发会话，内容高度同质，结论能否推广到其他领域未知。

### G-2 查重的判定信号

**owner（2026-10-31）**：暂不改动，不阻塞查重与更新的计划；问题保留，留待之后调研。融合任务落地后，误判的代价从丢失内容变为把无关内容融进同一条记忆（第 5.1 节）。

| 选项 | 内容 | 影响 |
|:---|:---|:---|
| A | 保留 dense top-1 与固定阈值，对齐查询与入库的嵌入文本后重新标定 | 不增加模型调用；离线复现显示相关对与无关对没有分数间隔，对齐文本只解决自相似够不到 TOUCH |
| B | dense top-k 召回后由已常驻的交叉编码器打分，按分数判定 | 不增加 LLM 调用；唯一一组记忆对样本中分开了相关与无关，问题式短查询上排序不稳定；原始分数会随重排模型量化改变（int8 暂不做） |
| C | dense 宽门槛召回 top-k，由 LLM 判定新建、更新、合并或只建立关联 | 每条草稿多一次模型调用；判定理由可以记录；需要输出契约与提供商失败时的回退 |
| D | 其他 | —— |

### G-3 查重命中已有记忆后的写入方式

**owner（2026-10-31）**：已决定，问题关闭。采用下表之外的做法：

- 先落库，再由融合任务把两条相似的记忆融合为一条（第 1 节）；
- 选项 B 不采用，理由同第 1 节：Mode C 只接收一条记忆加修改材料。

候选设计见第 5.1 节。

| 选项 | 内容 | 影响 |
|:---|:---|:---|
| A | 整体覆盖（现状） | 实现最简单；后一段工作的草稿会冲掉前一段仍然有效的内容（第 2.2 节） |
| B | 与显式 UPDATE（Mode C）共用 extractor merge | 被动与主动的更新是同一套逻辑；每次命中多一次 merge 调用，结果取决于 merge 质量 |
| C | 不改写已有记忆，新建一条并与之建立关联或替代关系 | 不丢内容；同一件事分散为多条，需要关联模型或读取侧聚合 |
| D | 按记忆类型区分写入方式（例如进行中的工作替换进度，事实与决定合并） | 规则变多；类型判错时退化为其他选项的问题 |
| E | 其他 | —— |

## 5. 候选设计（分析，不是 owner 决定，可在计划评审时调整）

- **两份计划的关系**：两份计划互不为前提，每条草稿逐条经过查重。
  - 多条提取先实施：草稿变多，查重命中更频繁；在融合落地之前，整体覆盖的影响也随之放大，计划需写明这一风险。
  - 融合先实施：之后同一次结算的多条草稿可能命中同一条记忆，融合的版本冲突会更常见（第 5.1 节）。
- **来源**：同一次结算产出的多条记忆共享这次结算冻结的来源 Artifact，各自挂载来源引用；一份来源可以支撑多条 Memory（[Raw Evidence Idea](../../ideas/PatchouliPageFoldingRawEvidenceDesign.md#53-memory-的来源关联)第 5.3 节）。
- **评估样本**：判定信号暂不改动。覆盖四类关系（重复、同一工作的不同阶段、同项目但无关、完全无关）的标注样本，留到重新讨论 G-2 时整理。融合的验收样本取第 2.2 节的两条覆盖链（第 5.1 节）。
- **docstring**：`MemoryDeduplicator` 把 0.75～0.95 区间写成“内容合并”，与整体覆盖的行为不符。融合落地后，这一区间的实际行为是“新建并提名融合”，docstring 随查重与更新的计划改写。

### 5.1 先落库再融合

> 2026-10-31 已随[查重与更新计划](../plans/v0.7.2-dedup-merge.md)落地，当前事实以 [Patchouli 生成](../legacy-architecture/patchouli/generation.md#4-查重与合并)第 4 节为准；本节保留为设计依据，不再随实现更新。

现状核对（2026-10-31）：

- 记忆没有“已被合并”的状态。离开中期库只有删除与归档两种方式；归档进入长期库，是可以复活的冷存储（[MemoryLibrary](../legacy-architecture/patchouli/memory-library.md#13-休眠记忆)第 1.3 节）。
- 读取视图的重定向只用于写入句柄：句柄结算后，按结算中的 canonical 身份读取正式记忆（[读取视图](../../../src/hivememory/workspace/resolution/memory.py)）。
- 已结算的句柄只能转入 EXPIRED（[PendingAtom 模型](../../../src/hivememory/core/models/pending.py)）。

```text
草稿 -> 查重（信号与阈值不变）
  ├─ 低于下限 ---------------------> CREATE
  ├─ 高于上限且内容一致 -----------> TOUCH
  └─ 其余命中（现在判为 UPDATE）---> 新建记忆 N（与 CREATE 相同）
                                      -> 控制面提交融合任务（M, N）
                                           -> 读取 M、N -> 融合 -> 写回 M 的新版本 -> 删除 N
                                           -> N 来自 WRITE 时，句柄改指 M
```

- **查重**：
  - 现在判为 UPDATE 的两种情况改为“新建并提名融合”：相似度高于上限但内容不一致，以及落在两个阈值之间。
  - 查重不再修改已有记忆，用草稿覆盖已有记忆正文与索引的路径删除。
  - TOUCH、CREATE 与 Mode C 不变。
- **新建**：N 与普通 CREATE 完全相同，分配 alias，写 v1 版本记录与来源引用；来自 WRITE 时照常结算为 CREATED。融合完成之前，检索会同时看到 M 与 N。
- **融合任务**：
  - 是生成队列中一种新的任务来源 `MERGE`，以 Librarian 模型执行；
  - 由第一个任务成功结束后的控制面提交；
  - 沿用第一个任务的归属与发起者，携带 M、N 的 ID。
- **融合条件**：M、N 访问策略相同，且都不是 Profile；不满足时不提交融合任务。生成的记忆都是 PUBLIC，策略不同只会出现在经管理入口改过策略的记忆上。
- **保留与吸收**：保留已有的 M，ID 与 alias 不变，N 被吸收。M 在查重时已经存在，所以保留的总是较早的一条。
- **输入与输出**：
  - 输入两条记忆的标题、摘要、标签、类型与正文；
  - 输出融合后的标题、摘要、标签、类型、正文与 changelog；
  - 提示词说明两条记忆描述同一件事或同一工作的不同阶段，要求保留两边仍然有效的内容，状态冲突时以较新的为准，不整体替换任何一方。
- **提交顺序**：
  1. 执行时读取 M 与 N 的最新版本；
  2. 调用模型融合；
  3. 写回前确认两者的版本没有变化，变了以结构化冲突失败；
  4. M 按内容修订的现行规则推进版本与内容时间。版本记录的来源为 `MERGE`，来源引用包含 N 的来源引用与 N 的版本记录；贡献者取并集，来源主体字段不变；
  5. M 写回后删除 N，N 的 alias 随之释放；
  6. N 来自主动 WRITE 时，把该写入句柄改指 M（下一条）。

  先写 M 再删 N，中途失败最多留下重复，不会丢内容；N 的完整内容保存在它的 v1 版本记录中。
- **写入句柄**：
  - N 是新建的，指向它的句柄只有创建它的那次写入；融合任务携带这次写入意图的 `pending_alias` 与 `intent_id`。
  - 融合提交后发布一次指向 M 的结算，分类为 `MERGED`。登记对同一 `intent_id` 接受一次从 `CREATED` 到 `MERGED` 的改指；除此之外，已结算的句柄仍只能转入 EXPIRED。读取句柄因此跟随到 M，沿用现有的重定向读取与提示文案。
  - 融合失败不改变这个句柄。
  - `MERGED` 现在表示“查重判出 UPDATE”，这个产生方随覆盖路径一起删除，此后它的含义改为“新建后被融合”。
- **失败**：以下情况任务失败，两条记忆都保留，不回退为追加或覆盖：提供商失败、输出无法解析、任一记忆缺失、不再满足融合条件、版本冲突。关闭时尚未执行的融合任务会丢失，结果同样是两条都保留，排空不需要等待它们。
- **所有权**：查重提供这一次的融合信号，融合任务在 Generation 中计算内容，写回与删除经 MemoryLibrary 执行，Artifact 保存两边的历史。这与 [Lifecycle](../legacy-architecture/patchouli/lifecycle.md#8-当前限制)第 8 节对将来 split/merge 的所有权约定一致。以后由 Lifecycle 定期发现的合并（[生命力演进 Idea](../../ideas/VitalityScoringLongTermEvolutionIdeas.md) 方向 2）可以复用同一个融合任务。
- **暂不处理**：
  - 不经句柄、直接按 N 的 alias 或 UUID 读取或更新时得不到结果，与访问已归档的记忆相同；融合紧随新建，这个窗口通常很短。更完整的可选做法是为被吸收的记忆保留重定向记录；
  - 同一条 M 上的并发融合：后写回的一方版本冲突失败，留下重复；
  - 融合失败后不重新提名，重复保留到下一次查重命中；
  - 判定信号误判的两条记忆也会被融合，只能经版本记录与人工编辑纠正；
  - Lifecycle 的定期合并扫描不在本方向。
- **验收样本**：第 2.2 节两条覆盖链的各个版本都保存在版本记录中。回放时把前后两版各作为一条记忆依次融合，检查最初版本的内容是否保留：第一条链是 E-2、E-3b、E-7 等设计决定，第二条链是剩余工作的分析与建议。之后再以 Claude Code 的真实会话验收。

## 6. 不在本文

- 正文进入检索索引：只写在正文中的内容召回不到的另一条处理路径，搁置。
- 价值体系：由 owner 重新设计，见 [ROADMAP](../../ROADMAP.md#47-记忆价值体系重新设计候选)。
- 重排模型 int8：未排期，见 [Todo](../../todo/reranker-int8-and-onnx-memory.md)。

## 7. 升级为 Plan 的条件

- 多条提取的计划：G-1 已决定（2026-11-01）。计划已于同日建立并实施、归档：[一个话题提取多条记忆](../plans/v0.7.2-multi-memory-extraction.md)；当前事实见 [Patchouli 生成](../legacy-architecture/patchouli/generation.md#31-mode-a被动观察--archive)。
- 查重与更新的计划：G-3 已决定（2026-10-31），G-2 不阻塞，验收样本取第 5.1 节的两条覆盖链。计划已于 2026-10-31 建立并实施，同日归档：[查重与更新：先落库再合并](../plans/v0.7.2-dedup-merge.md)；当前事实见 [Patchouli 生成](../legacy-architecture/patchouli/generation.md#4-查重与合并)。

两份计划都以 `target: v0.7.2` 建立，在 [Plans 导航](../../plans/README.md)登记（已归档，见 [Archived Plans](../plans/README.md#v072)）；实施、验收与代码审查完成后，按最终代码更新 [Patchouli 生成](../legacy-architecture/patchouli/generation.md)与相关事实文档。

## 归档说明（2026-11-01）

v0.7.2 的两份计划都已实施并归档，本文不再跟踪以下事项：

| 事项 | 去向 |
|:---|:---|
| G-2 查重的判定信号 | [查重 Todo](../../todo/generation-dedup-decision-signal.md)：第 4 节 G-2 的选项与影响、第 5 节的评估样本，以及 G-1 回放中草稿两两比较的结果一并移入 |
| 正文进入检索索引（第 6 节） | 搁置，不单独跟踪；限制见 [Patchouli 生成](../legacy-architecture/patchouli/generation.md#8-当前限制)第 8 节 |
| 第 5.1 节“暂不处理”的各项 | 随查重与更新计划收口，当前限制以 Patchouli 生成第 8 节为准；Lifecycle 定期发现的合并见[生命力演进 Idea](../../ideas/VitalityScoringLongTermEvolutionIdeas.md)方向 2 |
| G-1 回放中的进度与状态类条目 | 不单独跟踪 |
