---
title: 记忆核心：v0.8.2 之后的候选演进切片
status: idea
horizon: candidate
owner: patchouli
scope: memory-core-post-v082-candidate-evolution-slices-and-validation-gates
related_current:
  - docs/ROADMAP.md
  - docs/patchouli/generation.md
  - docs/patchouli/memory-library.md
related_docs:
  - docs/archive/legacy-architecture/patchouli/short-term-memory.md
  - docs/ideas/memory-three-tier-architecture.md
  - docs/ideas/memory-read-side.md
  - docs/plans/memory-flow-write-path.md
  - docs/ideas/memory-maintenance.md
  - docs/evaluation/memory-evaluation.md
  - docs/evaluation/halumem-2026-12-09.md
  - docs/evaluation/merit-2026-12-11.md
  - docs/plans/topic-opened-by-explicit-request.md
  - docs/ideas/memory-confidence.md
  - docs/ideas/memory-type-system.md
  - docs/ideas/PatchouliPageFoldingRawEvidenceDesign.md
  - docs/ideas/lightweight-footprint.md
  - docs/governance/baselines/librarian-cost-and-model-usage-observation-2026-12-09.md
  - docs/todo/query-understanding-prefix-cache.md
  - docs/todo/update-base-version-and-base-changed-hint.md
  - docs/ideas/memory-write-side.md
last_reviewed: 2026-12-27
---

# 记忆核心：v0.8.2 之后的候选演进切片

## 0. 文档性质

本文承接[三层架构、同构代谢与工作态驱动](./memory-three-tier-architecture.md)，说明哪些问题可以分别验证、各自依赖什么证据。切片编号方便引用，近期优先顺序只在 [ROADMAP](../ROADMAP.md#近期工作) 维护。

一个切片可以包含多项独立工作。owner 选定其中一项要解决的问题后，按 [Plans 规则](../plans/README.md#从问题到草稿)提取草稿。其余问题仍是候选，具体方案的取舍可以在草稿中完成。

这里的切片 0、1 记录旧系统已做过的评测和存储改造。重建分支能用哪些库，另见[短期库与中期库的原型对照](./memory-three-tier-architecture.md#34-短期库与中期库分别保存什么)。

## 1. 拆分原则

- **先拿基线再改架构**：在改动写入主线或新建大型索引之前，先补齐已有新机制（馆长与编辑集）的评测与日常花费数据，避免被旧机制（已冻结的 `one_shot`）遗留的症状误导判断。
- **从具体的查找需求推导索引**。交互、进展和记忆版本各自保留原有含义。新增索引前，先说明读者缺哪一条查找路径，能否从已有记录推出来。
- **先打通日常主力闭环，再向远期能力延伸**：优先让 plugin 模式（外部 harness 经 MCP + Import Bus）在真实日常使用中获得可验证的改善；中期 → 长期的自动凝结与 controller 模式的主动式运行时延伸明确后置，等待真实中期结构与反馈信号跑稳。
- **每片可单独检验**：每个切片都对应一个具体缺口与可观察结果，不把多个未验证的假设绑在一次大重构里。

## 2. 候选演进切片总览

写入与读取可以分别验证。切片 2 用现有资料检验历史能否找回，切片 3 处理写入。切片 4 区分各种反馈的含义，切片 5 在有对照的情况下试验如何选取和交付材料。跨层的读取问题集中在[读取链路](./memory-read-side.md)。

| 切片 | 核心目标 | 主要依赖 | 设计与证据 |
| :--- | :--- | :--- | :--- |
| 切片 0 | 补齐馆长（编辑集版）的 HaluMem 复测、MERIT 评测与日常花费基线（已完成） | 无（仅基于现状运行） | [HaluMem 复测](../evaluation/halumem-2026-12-09.md)、[MERIT 评测](../evaluation/merit-2026-12-11.md)、[馆长花费基线](../governance/baselines/librarian-cost-and-model-usage-observation-2026-12-09.md) |
| 切片 1 | SQLite 保存中期记录，Qdrant 提供可重建的热索引，冷热用记录状态表达 | 无 | [旧系统已实施，重建尚未装配](./memory-three-tier-architecture.md#34-短期库与中期库分别保存什么) |
| 切片 2 | 话题退役后找回进展，在记忆版本与历史交互之间双向回查 | 切片 1 | [读取链路](./memory-read-side.md#4-切片-2-如何接通短期与中期候选)、[原始资料保存](./PatchouliPageFoldingRawEvidenceDesign.md) |
| 切片 3 | 补齐馆长生产缺口并评估替代 `one_shot`，对齐主动写入与被动结算 | 切片 0 | [生成系统](./memory-write-side.md#4-主动写入与被动沉淀在哪里汇合)和[原有草稿](../plans/memory-flow-write-path.md) |
| 切片 4 | 让维护能区分选读、采纳与纠错，利用修订、删除与取代记录 | 切片 1、3 | [置信度](./memory-confidence.md)、[记忆的维护与演化](./memory-maintenance.md)、[读取反馈](./memory-read-side.md#6-怎样从读取中学习候选) |
| 切片 5 | 验证结合当前工作选择和交付记忆是否改善行动 | 生产检索的对照数据，按需使用切片 2 的来源或切片 4 的反馈 | [读取链路](./memory-read-side.md#5-从线索到交付候选) |
| 切片 6 | 从相关中期记忆提炼长期原则，验证工作态驱动在 controller / Alice 中的作用 | 切片 4、5 及长程数据 | [三层架构 Idea](./memory-three-tier-architecture.md) |

---

### 切片 0：馆长写入主线的基线摸底（已完成）

- **解决什么问题**：评测时默认沉淀仍是已冻结的 `one_shot`，许多登记的痛点（被动提取膨胀、dense top-1 误合并、折叠复杂度）都来自旧机制；而新机制“馆长 + 编辑集修订”合入后，需要补齐 HaluMem 复测、真实使用行为评测与日常花费基线。
- **已完成产出**：
  - 编辑集版馆长的 HaluMem 复测（[2026-12-09 报告](../evaluation/halumem-2026-12-09.md)）；
  - 接入 MERIT 观察 agent 在低难度任务中主动使用记忆的行为基线（[2026-12-11 报告](../evaluation/merit-2026-12-11.md)）；
  - 日常实例馆长步数、前缀缓存命中与费用统计（[馆长花费基线](../governance/baselines/librarian-cost-and-model-usage-observation-2026-12-09.md)）。
- 这些基线可用于比较馆长的质量与花费。MERIT 的[读取方式](../evaluation/merit-2026-12-11.md#2-被测代码数据与设置)不能回答工作中途回查原文能否改善行动。

### 切片 1：事务型记录系统底座与冷热状态化（旧基线）

旧系统用 SQLite 保存正式记录，以 Qdrant 为可重建的热检索索引。原先关于存储形式的选择（`storage-form`）由此结束。[当时的存储层](../patchouli/memory-library.md#中期记录与检索索引)记录了精确读取、按状态归档与索引对账的依据。

[合并的单次事务（重建前）](../archive/legacy-architecture/patchouli/generation.md#41-合并任务)覆盖保留记忆的写回与被吸收记忆的删除。一次结算的多项改动怎样提交见切片 3，如何使用显式删除记录见切片 4。

### 切片 2：短期与中期的关联及历史回查

旧系统的[话题退役（重建前）](../archive/legacy-architecture/patchouli/short-term-memory.md#46-退役与删除)会让进展目录从前台消失。上次停下的位置未必值得写成中期知识。反过来，已经写成记忆的决定即使有段引用，读者也很难从决定回到当时的原话。

**候选范围**

- 从工作对象、关键词等线索找回正常退役话题的进展与原文，包括没有产出记忆的部分。历史回查不让话题重新参与路由。
- 让读者能从某一版记忆回查它引用的原文，也能从一段工作找到引用过它的版本，再查看现行结论。沿用轮次和事件序号，不要求退役时再生成一份总结。
- 用同一批任务比较现有检索、直接查原文和按进展与版本回查，记录哪些材料没找到、读了多少才足以继续。重复快照的存储开销单独评估。

验证时分开检查[原始资料是否保全](./PatchouliPageFoldingRawEvidenceDesign.md#7-保留容量删除与失败)与[读者能否找到并使用](./memory-read-side.md#43-退役以后保留什么)。分别记录旧资料缺失、来源不可见和缺少查找入口的情况。主动丢弃的工作不进入自动回忆。

### 切片 3：馆长转正与写入主线收口

- **解决什么问题**：消除新旧两套写入主线长期并行带来的心智与维护负担，收敛主动写入（Mode B）与被动结算的职责分工。
- **范围（候选）**：
  - 补齐馆长已知缺口（单 Workspace 并发馆长串行锁、可见性隔离策略、按需读取已有记忆的引用段）；
  - 若切片 0 基线通过，推动馆长成为默认沉淀方式，并明确 `one_shot` 与折叠机制的退场或保留边界；
  - 对照独立修订与必须一起生效的修改，分别评估[提交前的语义核验与多条结果的提交范围](../plans/memory-flow-write-path.md#35-一次结算中哪些改动应当一起提交候选)。
  - 重新收口 [写入链路计划](../plans/memory-flow-write-path.md) 的 `path-meet`：在馆长作为终态收尾者的前提下，确定主动写入的背景来源（同步点 vs 保持轻量 + 来源链接）以及是否退出脆弱的 dense top-1 查重合并。
- 根据切片 0 的质量与花费证据判断馆长能否成为默认。涉及写入材料或沉淀方式的计划成型前，分别由 owner 决定 `path-meet` 的取舍与 `one_shot` 的去留。

### 切片 4：最小反馈闭环与质量信号落地

- **频繁访问不能证明记忆可信或有用**。plugin 模式缺少显式负反馈，修订原因与验证结果也不足以指导维护。切片 1 已有[显式删除记录](../patchouli/memory-library.md#记录系统)，如何在整理时利用它仍需设计。
- **范围（候选）**：
  - 落地 [置信度 Idea](./memory-confidence.md) 的最小路径：修订不再一律重置为 1.0；按系统可知来源给出起始值；馆长 `revise_memory` 区分“当初记错了”与“后来情况变了”；
  - 馆长读取删除记录与长期指令，避免重复提取用户已明确删掉的噪声类型；
  - 试验让读取利用[经核实的取代或冲突判断](./memory-maintenance.md#33-哪些判断需要保存)。查现状时保留仍适用的例外，查历史时说明当时生效的规定和后来发生的变化。
  - 把检索后打开全文作为选读信号，用于检验检索结果。资源路径、符号和版本锚能否核对成功，另作验证依据。
- 验证时要明确每种信号的生产方、使用方与能支持的判断。只有存在跨记忆查证或纠正判断的实际需求，才考虑单独保存判断。涉及置信度时需说明存量记忆与 `min_confidence` 过滤的兼容方案。

### 切片 5：结合当前工作选择和交付记忆

同一条旧决定，在设计、实施和核实时可能分别需要摘要、适用条件和原始依据。即使找到了相关记忆，重复交付已知材料或把旧版当成现行约束，仍会影响行动。

**候选范围**

- 按当前能取得的工作线索，比较只用查询、补充当前工作背景和利用历史使用记录三种做法。精确线索下回查休眠内容的价值可以单独检验。
- 在插件实际能介入的时机，比较按需拉取、提示指针和直接交付内容。主题目录、常驻入口都是可独立试验的手段。
- 分开评判候选有没有找全、读者拿到了什么、任务有没有做对。检索质量以[生产检索（重建前）](../archive/legacy-architecture/patchouli/retrieval.md)为对照，行动效果见[记忆评测](../evaluation/memory-evaluation.md)。

验证需要一个可复现的漏读或误用场景，明确当时能看到哪些线索、怎样送达，以及如何衡量任务收益与上下文开销。

### 切片 6（远期）：中期 → 长期同构沉淀与主动式运行时延伸

- **解决什么问题**：真正落地 [三层架构 Idea](./memory-three-tier-architecture.md) 中的长期记忆层，并检验[愿景中的 H4](../VISION.md#h4alice-能产生外挂模式无法轻易获得的优势)，看原生运行时能否带来外部接入难以获得的稳定收益。
- **范围（候选）**：
  - 从一组相关的中期记忆中提炼跨周期原则、心智模型与可复用 Pattern，比较阶段结束时复盘和跨语境反复印证后提前提炼的效果，保留指向中期记忆与短期原文的来源。
  - 将“长期先验 + 短期焦点激活中期工作集 + 演化/冲突信号”接入 controller 模式与 Alice 原生运行时，验证上下文编译、任务恢复与记忆状态变化驱动的主动唤醒。
- 只有积累了跨多次工作的记忆、真实反馈和较长周期的使用记录，才有条件检验一条原则能否长期成立。

## 3. 与其他工作的边界

以下事项可以独立验证，不构成上述切片的前置条件。

- [话题路由：新话题只由明确的请求开启](../plans/topic-opened-by-explicit-request.md)（消除派生会话与无请求无话题边界）；
- [查询分析的提示词命中前缀缓存](../todo/query-understanding-prefix-cache.md)；
- [UPDATE 登记的基础版本与“基础已变”的提示](../todo/update-base-version-and-base-changed-hint.md)。

## 4. 可能改变设计取舍的证据

- 若切片 0 显示馆长在编辑集后的更新幻觉率仍高、或日常花费难以接受，应先针对瓶颈调整（例如优先补轻量索引帮馆长找准旧记忆，或优化馆长对话页预算），暂缓切片 3 转正。
- 若工作背景与现有来源已足以找回所需材料，切片 5 可只验证交付时机与阅读成本。仅当读者仍难以缩小查找范围时，再比较主题目录的收益。
- 若 [轻量化 Idea](./lightweight-footprint.md) 中的检索评测表明嵌入式存储配合 FTS5 与轻量向量足以支撑个人规模，切片 1 的记录系统可顺势评估是否进一步简化本地向量引擎依赖。
