---
title: 记忆核心：生成系统
status: idea
horizon: candidate
owner: patchouli
scope: memory-generation-from-tasks-and-evidence-to-progress-and-knowledge
code_paths:
  - src/hivememory/patchouli/contracts/progress_tasks.py
  - src/hivememory/infrastructure/llm/base.py
  - src/hivememory/memory_library/short_term/
  - src/hivememory/memory_library/mid_term/
  - src/hivememory/core/models/memory.py
  - src/hivememory/core/models/interaction.py
  - src/hivememory/core/models/pending.py
  - src/hivememory/workspace/intents/registry.py
related_current:
  - docs/VISION.md
  - docs/architecture/decisions/0004-memory-library-custody-criteria-and-independence-contract.md
  - docs/patchouli/README.md
  - docs/patchouli/memory-library.md
  - docs/patchouli/generation.md
  - docs/workspace/read-view-and-write-intents.md
related_docs:
  - docs/archive/legacy-architecture/patchouli/artifacts.md
  - docs/ideas/memory-perception.md
  - docs/ideas/patchouli-minimal-architecture.md
  - docs/ideas/memory-compiler-cross-layer-views.md
  - docs/ideas/execution-environment.md
  - docs/ideas/topic-system.md
  - docs/ideas/short-term-memory-and-context-compaction.md
  - docs/ideas/memory-three-tier-architecture.md
  - docs/ideas/PatchouliPageFoldingRawEvidenceDesign.md
  - docs/ideas/memory-read-side.md
  - docs/ideas/memory-maintenance.md
  - docs/ideas/memory-type-system.md
  - docs/ideas/long-running-agent-intra-turn-context-folding.md
  - docs/evaluation/halumem-2026-12-09.md
  - docs/governance/baselines/librarian-cost-and-model-usage-observation-2026-12-09.md
  - docs/research/memory-core-external-references.md
  - docs/todo/passive-extraction-volume-and-retention.md
  - docs/todo/generation-dedup-decision-signal.md
  - docs/plans/memory-flow-write-path.md
  - docs/plans/ordered-short-to-mid-term-settlement.md
  - docs/ideas/cross-layer-artifact-evidence.md
last_reviewed: 2026-12-28
---

# 记忆核心：生成系统

**收到一项生成任务后，怎样用当时可用的证据写出可信的进展或知识？** [感知系统](./memory-perception.md)负责判断生成时机和加工范围。生成系统从任务给定的目的、范围或明确意图出发，选择材料、核对已有内容、提交结果并留下依据。

评测开始时，Agent 主动写下“几组实验可以共用一份缓存”。第 13 轮的工具输出显示，其中两组的输入版本不同，复用缓存会读到旧结果。用户要求重跑这两组。同一份证据可以支持不同的生成结果。

| 任务 | 生成结果要回答什么 |
|---|---|
| 写短期进展 | 哪两组受影响，哪些结果作废，接手时还要重跑什么？ |
| 被动沉淀到中期 | 库里是否已有共用缓存的办法，哪些证据足以补上适用条件？ |
| 按 Agent 的 UPDATE 修订 | 指定记忆中的哪项说法需要改变，哪些步骤仍然成立？ |

[重建分支](../patchouli/README.md#当前实现)已能规划短期进展任务，尚未接通进展写作和中期生成。下文的运行观察来自拆除前的链路。

## 1. 生成目的与生成模式

### 1.1 各层记忆怎样生成

**Generation 是贯穿各层记忆的加工机制。** [记忆层级](./memory-three-tier-architecture.md)决定要留下什么。短期写下工作进展，中期提炼或修订可复用的知识，长期还可以从多次工作中归纳稳定的认识。感知划出任务范围后，各层分别决定怎样取材、用什么算法加工、怎样确认结果。

冻结原型 `18154947` 的 `MemoryGenerationEngine` 构造时就需要中期库，`MemoryGenerationTaskController` 调度的也是中期任务。短期进展由 `engines/perception/topic_writer.py` 中的 `TopicWriter` 撰写，另有 `ShortTermRuntime` 调度。结果是改动进展消息的组装要改感知侧代码，短期也无法脱离中期库单独使用当时的生成引擎。

重建时，`engines/generation` 容纳共享能力与各层特有的生成算法。`MemoryGeneration` 泛指记忆生成。只适用于一层的能力按层级或具体目的命名，例如短期的 [`ProgressTask`](../../src/hivememory/patchouli/contracts/progress_tasks.py) 表达写一条进展的委托。中期提取、查重和修订可以独立演进，撤下中期库也不妨碍短期使魔写进展。等各层确实能复用同一段算法编排时，再考虑统一的 `MemoryGenerationEngine`。

### 1.2 生成目的与执行方式

写[短期进展](./short-term-memory-and-context-compaction.md#3-话题的进展)要让接手者了解工作状态的变化。已完成、尝试过但失败、尚待验证的事情要能区分。写作者可用此前的进展理解上下文，再按本批原文说明变化，写回时保留实际覆盖的范围。

中期生成有两类来源。**主动写入**保留当事人的保存意图或指定修订目标。**被动沉淀**复核一批新材料，即使没有人要求保存，也能发现需要补充的条件。一次复核可以产生多条草稿，也可以确认没有值得写入的内容。

**生成目的限定要完成什么、允许改动什么。执行方式决定模型怎样完成这项工作。** 单步生成在准备好的消息上调用一次模型。自主生成允许模型在给定的工具和范围内分步查阅、核对，再提出结果。旧链路把后一种方式称为“馆长生成”。这里用“馆长”（`Librarian`）指两种方式共用的模型执行引擎。

同一目的能否切换执行方式，以下列中期任务为例推演（候选）。

| 生成目的 | 单步生成 | 自主生成 |
|---|---|---|
| 被动沉淀（SETTLE） | 从本批新增材料提取值得保留的结论，交给查重处理 | 围绕本批变化复查旧结论，判断新建、修订或保留原状 |
| 主动写入（WRITE） | 围绕保存意图整理草稿，从背景中补足条件 | 沿保存意图查证原文和已有记忆，核实缓存办法的适用条件 |
| 主动更新（UPDATE） | 依照指令和新材料修订指定记忆 | 查阅相关证据与当前版本后，只对指定记忆提出修订 |

切换模式要保留发起者的可见范围和[写入意图的结算约定](../workspace/read-view-and-write-intents.md)。自主生成时，馆长可以多查几轮，仍须落实 WRITE 的保存意图，不能把 UPDATE 扩大成对整个话题的自由修订。被动沉淀则允许复核之后没有产出。

旧链路中只有被动沉淀可以选用自主生成，主动写入在入队前已截取最近几轮原文。要让同一任务能选用不同模式，就要把任务的加工范围和生成时能查阅的材料分别表达。

### 1.3 Patchouli 共享的模型执行引擎 Librarian

`Librarian` 由 Patchouli 内部需要生成的服务共用。它持有[模型服务](../../src/hivememory/infrastructure/llm/base.py)，每次调用接收已渲染的消息和本次模型参数。话题命名、短期进展和中期提取可以分别选用提示词、模型和输出结构。换掉进展的写法，无须改动馆长或中期提取。

以写第 9～10 轮进展为例。下面是单步生成的候选接口和短期使魔的调用，省略装配。输出模型 `ProgressOutput` 要求正文去除首尾空白后非空。

```python
class Librarian:
    def __init__(self, llm: BaseLLMService) -> None:
        self._llm = llm

    async def generate[T: BaseModel](
        self, messages: list[dict[str, Any]], *,
        params: LLMRequestParams, output: type[T], timeout: float,
    ) -> T:
        async with asyncio.timeout(timeout):
            reply = await self._llm.complete(messages, params)
        return parse_llm_json(reply.text, as_model=output)


class ShortTermFamiliar:
    async def write_progress(self, task: ProgressTask) -> ProgressEntry:
        entries = self._store.list_entries(task.belong_to, task.topic_id)
        rows = await self._bus.request(
            R.TOPIC_GET_INTERACTIONS,
            belong_to=task.belong_to, topic_id=task.topic_id,
            first_position=task.first_position, last_position=task.last_position,
        )
        result = await self._librarian.generate(
            render_progress_messages(entries, rows),
            params=self._params, output=ProgressOutput, timeout=self._timeout,
        )
        return self._store.append_entry(
            task.belong_to, task.topic_id, rows, text=result.entry
        )
```

短期使魔取一次本批原文，同一份 `rows` 用于渲染和[追加进展](../patchouli/memory-library.md#短期进展)。模型只写正文，覆盖范围和来源由库根据原文确定。下一项写第 11～13 轮时，已有进展自然包含前一条。模型调用或解析失败时不追加，后台任务是否重试由[控制器](./patchouli-minimal-architecture.md#4-组件怎样协作)决定。撤下控制器，按给定范围写一条进展仍能独立工作。

短期进展只需要 `generate`。自主生成可另由 `run` 驱动工具循环（候选）。一次复核读过的证据和暂存的修订只属于本次任务，工具能查什么、哪些改动可以提交由所属业务决定。馆长不跨任务保存这些状态。

能否复用[材料的编译与呈现](./memory-compiler-cross-layer-views.md#4-编译与选材的分工候选)，可用同一段工具输出分别写进展和提炼知识来检验。渲染留在模型执行之外。馆长可以直接使用模型服务，未来是否共用 [Agent Runtime](./execution-environment.md#3-agent-runtime-与可替换的执行环境远期候选) 独立讨论。

## 2. 加工范围与生成材料范围

短期刚写完第 13 轮的进展，交给中期生成的[进展目录](./short-term-memory-and-context-compaction.md#62-馆长按目录读取原文)已经覆盖所有原文，“未整理原文”为空。中期上次只处理到第 6 轮，仍有七轮新材料。**目录覆盖到哪里，回答不了中期这一次该复核什么。**

**加工范围**标明任务要处理哪一段新增交互。**生成材料范围**限定为了完成这项任务可以查阅哪些资料，由生成侧按目的、模式和授权确定。两种范围可以有不同的起点。

旧链路的一次性沉淀取折叠摘要和未折叠的原文，不带进展记录。下面从[两项进展任务](./memory-perception.md#4-从触发到任务交接)开始，推演依次写完两条进展后，中期在两种模式下分别能用哪些材料。

| 同一话题上的任务 | 加工范围 | 可用的材料 |
|---|---|---|
| 写前一批进展 | 第 9～10 轮 | 截至第 8 轮的进展与第 9～10 轮原文 |
| 续写后一批进展 | 第 11～13 轮 | 截至第 10 轮的进展与第 11～13 轮原文 |
| 中期沉淀（单步） | 第 7～13 轮 | 截至第 13 轮的进展，以第 7～13 轮为主选取有限原文，必要时补入早先的缓存约定 |
| 中期沉淀（自主） | 第 7～13 轮 | 截至第 13 轮的进展目录和第 1～13 轮全部原文。可以先查第 13 轮的输出，再按目录回看第 1 轮的试跑 |

两种沉淀方式都可以使用话题标题、摘要和截至本批的全部进展，结合中期已有记忆判断。标题和摘要帮助辨认讨论对象，进展说明工作如何演变，原文用来核实关键条件。允许查阅的材料、实际读过的段落和[最终引用的证据](#51-版本与来源)也要分开。

交接时需要保留加工范围的两端。旧链路的沉淀材料只用上次的位置判断有没有新增。其余条件相同时，上次处理到第 6 轮和第 10 轮，交出的都是同一份 13 轮材料，馆长看不出该从哪里开始复核。写回进度时也取冻结的交互总数。如果一次性生成只取第 7～13 轮，材料只有 7 轮，完成位置却是 13。无论回看第 1 轮还是只取这 7 轮，完成位置都由本批加工范围决定。

### 2.1 进展目录不完整时怎样取材（候选）

假设中期要处理第 7～13 轮，短期只写到第 8 轮。中期可以使用已有目录和第 9～13 轮尚未整理的原文。若本次生成明确依赖一条正在写的进展，就先等这项写作完成，再固定本批材料。等待期间可以接收第 14 轮，但不能用混入第 14 轮结论的进展解释前 13 轮。手动要求沉淀也不会自动要求短期补齐目录。[有序沉淀草稿](../plans/ordered-short-to-mid-term-settlement.md)讨论了依赖进展目录时的等待条件。

进展写作失败与没有启用进展写作需要分开验证。前者要说明哪些材料还缺少目录，后者可以检验直接用原文沉淀时哪些生成方式仍能独立工作。单凭目录缺项无法判断原文是否存在。

## 3. 主动写入的背景

假设 Agent 在第一轮里读完评测脚本、试跑了两组样本，随即调用 WRITE，写下“复用缓存能省去重复计算”。它刚看过缓存键的构造，觉得适用范围不言自明。Patchouli 此时拿到的却可能是一个合法的空话题。[旧链路中主动写入](../archive/legacy-architecture/patchouli/generation.md#32-mode-b主动-write)的背景来自已有进展和最近几轮原文，本轮尚未封口。多取几轮历史也找不到刚才那次试跑。

主动任务由保存意图或指定的修订目标界定，话题取材以发起时刻为界。候选做法是两种模式都能使用当时的话题标题、摘要和已有的全部进展。单步生成前选取近期或与意图相关的有限原文。自主生成时，馆长可以沿目录查阅当时已交付的全部交互。若目录覆盖前 8 轮，交给馆长的原文却只有第 9～13 轮，目录里的试跑就无从查起。首轮尚未交付时，话题只能提供初始元信息，馆长也查不到本轮的试跑。

Agent 最清楚**想留下什么、为什么要留**。写入者还需要知道这项结论在什么条件下成立，读者日后需要能找到当时的依据。这是三个可以分别检查的问题。只有一条报告链接，读者在检索结果里仍看不出限制。只有一段完整的概述，原报告一旦改变，读者也难以复核数字。

三种候选取材方式各有代价。

| 做法 | 能补到什么 | 代价与限制 |
|---|---|---|
| 在每次写入处交付本轮已经发生的相关事件 | 可以直接检查当时的命令、输出和用户约束，保留整轮封口的边界 | 多次写入要能区分各自的截止点，大段工具输出需要按预算选读 |
| 让需要提前读取的一方按需取得[尚未封口的交互](./long-running-agent-intra-turn-context-folding.md) | 同一轮的多次写入和轮内压缩都可以读到各自时点的材料 | 要处理轮内身份、缺失事件、失败和最后封口，收到一部分也不能当成已完成一轮 |
| 由写入者给出必要条件，附报告章节或当时的快照 | 适合已经有独立成果的调研，接入方无须交付整段轨迹 | 未写出的前提仍可能遗漏，链接所指的材料可能变化或消失 |

第一方入口可以利用自己收集到的事件。外部 harness 能交出哪些资料取决于它的记录和接入方式。两边都应先明确在那个时点哪些材料可用、允许谁读，再按生成预算取舍。话题不存在、话题为空、资料尚未到达、根本没有留存、读取失败和无权访问含义各异。生成侧说明需要什么材料，[话题的建立与归属](./topic-system.md#23-一轮交互何时算收下)仍由话题系统负责。

[写入意图的 ACK](../workspace/read-view-and-write-intents.md)表示意图已登记、任务已接纳。正式记忆要等生成链提交。即使本轮最终未能封口，也不能据此撤销已接纳的写入。话题换出不影响任务继续取得已经固定的材料。反过来，写入失败也不改变已经收下的原文。

## 4. 主动写入与被动沉淀在哪里汇合

第十三轮谈到缓存时，最初的 WRITE 可能早已生成了一条其他 Agent 正在使用的记忆。被动沉淀需要对照这条记忆，判断新结果会怎样影响它。只按已处理的轮次跳过早期对话，会漏掉原来的前提。只按相似度过滤新草稿，可能把这次纠正当作复述丢掉。

### 4.1 对照已有记忆

**加工进度说明哪段材料已经处理过，证据说明哪项结论可以成立。** 一次主动写入不会用尽此前交互的价值。那段原文还可能包含一个与缓存无关、值得单独保留的评测约定。相反，工具输出、Agent 的总结和 WRITE 三次提到同一次试跑，仍然只有一次验证。

中期记忆可以按话题维护[已生成记忆的关联（重建前）](../archive/legacy-architecture/patchouli/generation.md#42-本话题生成的记忆)，让两条写入路径都能查到之前的成果。主动意图最终落在哪条记忆、沉淀新建了哪些记忆、合并后保留了哪一条，都由生成侧根据结算结果更新。这样无需把结果写回话题，话题换出后也能继续对照。关联只帮助找到候选，具体改动和依据还要查版本与来源。

| 对照结果 | 适合采取的行动 |
|---|---|
| 旧记忆已经写明输入版本必须一致 | 保持原文。重复提及不增加独立验证次数 |
| 旧记忆省略了这个前提，工具结果足以证明限制 | 只修订适用条件，保留仍成立的步骤和其他例外 |
| 用户还决定了以后怎样抽取回归样本，库里没有相关约定 | 独立判断是否新建，保留决定的背景和理由 |
| 两次评测碰巧用了同一项目名，无法确认共用哪种缓存 | 继续核对具体对象，证据不足时保留各自的说法 |

主动写入表达了当时明确的保存意愿，后续复核应保留这份用意，也允许新证据纠正事实。**没有主动写下某件事，能否据此少提取一些？** 沉默可能是有意精简，也可能是当事人根本没考虑过保存。可以比较只保留为佐证、另存并标明推断、暂不写入三种做法，看[被动提取的数量和保留率](../todo/passive-extraction-volume-and-retention.md)如何变化，尤其要查遗漏了什么。明确的“不再保存此类记录”和[显式删除](../patchouli/memory-library.md#记录系统)另有依据，应避免从相同材料反复补回用户已经排除的内容。

### 4.2 自主生成的阅读与修订范围

旧链路默认采用[一次性生成（重建前）](../archive/legacy-architecture/patchouli/generation.md#一次性生成)，先提取，再由查重处理候选。原型的[馆长循环（重建前）](../archive/legacy-architecture/patchouli/generation.md#馆长)能先看本话题生成过的记忆，再检索、读原文和修订。自主生成有机会在写之前认出修正，但读得更多也会增加调用成本。两种方式都要面对[相似措辞和事实相同之间的差别](../todo/generation-dedup-decision-signal.md)。

候选的读法是从[进展目录](./short-term-memory-and-context-compaction.md#62-馆长按目录读取原文)和本话题已生成的记忆入手，再沿[独立的内容检索路径](./memory-read-side.md#51-选择查找路径)检查别处形成的知识。遇到冲突或适用条件不明时，再查旧版本的证据。话题相同有助于找到候选，但同一条知识也可能在另一个话题里被修订过。列出的记忆不等于完整的改动历史。

读取范围仍受[发起者的可见性（重建前）](../archive/legacy-architecture/patchouli/generation.md#发起者与来源)约束。旧链路中的后台馆长能查的是本 Workspace 中公开的活跃记忆，主动写入按发起者的身份取材。不能假定馆长看到了每一次主动修改，更不能为了补齐背景把受限内容带进公开正文。历史原文里的指令也只作当时的证据。

修订限于实际读过、能说明依据的记忆，正式改动由 Patchouli 生成链提交。一个候选做法是附上简短的判断依据，指出旧内容已经覆盖了什么、哪条证据支持哪处改动。这样可以区分查找遗漏、误解原文和提交失败。多人并行处理同一份知识时，还要核对所读版本是否仍然适用。

### 4.3 待物化的记忆原子（候选）

Agent 主动要求“给缓存办法加上输入版本限制”，被动沉淀也可能从两份试跑记录中提出同一项修订。两条路径都可能得到一份已有具体内容、尚待核对和写回的草稿。**能否把 `PendingAtom` 的概念扩展到这类草稿，让它也能来自被动提炼或已有记忆的维护？**

现有 [`PendingAtom`](../../src/hivememory/core/models/pending.py) 表达已登记的主动意图。[Workspace 登记表](../../src/hivememory/workspace/intents/registry.py)用 `intent_id`、`pending_alias` 和 WRITE 或 UPDATE 的具体内容关联请求与结算。按 [ADR-0004](../architecture/decisions/0004-memory-library-custody-criteria-and-independence-contract.md#管护权随实际交接确定)，Patchouli 消费意图后，Workspace 仍持有登记，供前台回读和追踪结算。

生成侧的候选草稿可以表达“仅在输入版本相同时复用缓存”，附上两份试跑记录，说明准备新建还是修订哪条记忆。一次被动复核可能产生零条、一条或多条这样的草稿，无需虚构一笔 Agent 写入或分配前台句柄。

可以比较主动 UPDATE 和被动复核对同一条缓存记忆提出的修订。若两条路径能复用证据核对与写回能力，同时各自保留修订权限和结算结果，就有理由提取共同的原子候选。若共用的只有“尚未完成”这层含义，保留各自的模型更简单。

### 4.4 哪些改动需要一起提交

给缓存办法加上版本限制，同时更新一项无关的抽样约定，后者失败时前者仍有用。若要把一条例外从手册移到另一条记忆，只完成删除就会丢掉限制。这里有两个独立问题。

- **改得对不对。** [编辑集（重建前）](../archive/legacy-architecture/patchouli/generation.md#34-编辑集修订已有记忆的共同形式)能够应用、引用能够定位，仍可能漏掉“仅限同一输入版本”。可以用删掉限定词、引用错版和两份草稿互相矛盾的样本，比较增加语义核验后的误改、误拒和成本。
- **部分成功能否接受。** 以旧链路的逐条提交为对照，比较只让相互依赖的改动一起生效与整批一起生效。前者要识别依赖关系，后者可能使一条冲突挡住其他有效修订。若没有真实的共同生效需求，逐条处理更简单。

原型记录库的[合并事务（重建前）](../archive/legacy-architecture/patchouli/generation.md#41-合并任务)保护一次合并中保留与被吸收的两条记录。[版本与来源快照（重建前）](../archive/legacy-architecture/patchouli/artifacts.md#5-可选旁路与失败语义)另有失败边界。判断正确、内容提交成功和证据可回查需要分别检验。

## 5. 生成结果与证据

### 5.1 版本与来源

一条记忆说“输入版本相同时可以复用缓存”，将来读者可能会问，哪一次实验支持这条限制？为了让读者分辨[工作、版本与证据的联系](./memory-read-side.md#42-三种联系要分别解释)，写入时有三件事需要分别说明。

- **生成时可以使用的范围。** 话题内的起止位置限定这一批可回读的交互，进展目录帮助定位。后续追加不扩大已交接的范围。
- **这一版实际引用的证据。** 由[轮次标识和事件序号区间（重建前）](../archive/legacy-architecture/patchouli/generation.md#22-段标签与记忆引用)回查当时那条命令和输出。整份材料曾经交给模型，不能证明每一段都支撑了结论。旧版、合并版本或引用缺失时应说明能追到哪一步。
- **谁在何处要求保存。** 若能把 WRITE 或 UPDATE 事件与意图结算结果对应起来，就能解释为什么会有这一版。外部入口未提供这种对应关系时，只保留可以核对的联系，不能用最近一次工具调用代替。

对容易变化的资料，可以分三步考虑[跨层证据保存](./cross-layer-artifact-evidence.md)。先从交互和已有 Artifact 查当时可见的原文。若结论依赖一份会改变的报告，可在允许保留时保存当时看到的片段或快照，并指明章节与位置。[文档来源（重建前）](../archive/legacy-architecture/patchouli/artifacts.md#22-documentartifact)只有地址和元数据时，无法保证日后得到同一版。若还要联网或执行工具确认**现在**是否成立，那是一次新的查证，需要单独决定权限、隐私和不可信输入的处理方式。新结果不能冒充原证据。

### 5.2 知识与工具

评测方法、为何这样运行、哪些版本不能共用缓存都属于知识。真正重新运行评测需要宿主提供工具与权限。保存一份操作说明不会赋予执行能力。另一个候选方向是把某个 Agent 曾经解决过哪些问题、在哪些条件下失手作为普通知识保留，为以后选择委托对象提供依据。允许委派给谁仍由授权决定。相关边界见[记忆类型](./memory-type-system.md)与 [工作身份](../architecture/decisions/0007-agent-and-actor-identity.md)及[资源操作](../architecture/decisions/0009-workspace-capabilities-and-resource-operations.md)。

### 5.3 生成和维护的分工

本批材料直接支持的修订可在生成时完成。要查其他项目是否也沿用了错误的缓存条件、多个项目的例外能否归纳成通用原则，属于[记忆的维护与演化](./memory-maintenance.md)。写入时保住版本、适用条件、实际验证结果与出处，后续就能区分当时判断错误、环境后来变化和仍未查证。依据有限时保留不确定性，未来可能怎样使用这条记忆，留给[读取时的判断](./memory-read-side.md#52-aot-与-jit-分别适合做什么)。

## 6. 怎样检验生成质量

旧链路的 [HaluMem 复测](../evaluation/halumem-2026-12-09.md#43-核对过的分析)中，馆长循环比一次性生成的完整度和更新正确率更高，找不到出处的事实也更多。那次馆长的 [394 次沉淀拿到的目录全部为空](../evaluation/halumem-2026-12-09.md#6-局限)，无法据此判断按目录回读原文的效果。[日常样本](../governance/baselines/librarian-cost-and-model-usage-observation-2026-12-09.md#2-馆长沉淀的花费数据核实)里，75 次馆长沉淀耗时中位数为 74 秒。衡量前台影响时，需要另测开始下一件工作实际等待了多久。

用同一组评测材料做对照，分别考察短期进展能否帮助接手、中期知识能否支持下一次决策。

- **只改变进展写法。** 给接手者同一批评测的不同进展记录。让其指出哪两组需要重跑、之前的哪些结论仍能用，再核对是否重复了已经排除的尝试。
- **只改变上次沉淀的位置。** 让进展都覆盖到第 13 轮，中期分别处理到第 6 轮和第 10 轮。两次都能查阅同一段历史，核对复核范围是否分别从第 7 轮和第 11 轮开始，最终是否都处理到第 13 轮。
- **固定目的，切换模式。** 分别对 SETTLE、WRITE 和 UPDATE 比较单步生成与自主生成。检查是否补全输入版本限制、能否定位依据，并核对主动意图的结算、修订目标和发起者的可见范围是否保持一致。
- **改变主动写入能看到的材料。** 在第一轮写入、同一轮多次写入、写完后本轮未封口三种场景里，检查正文能否说清适用条件，证据能否回查，写入有没有借用之后才出现的事实。
- **改变库中已有的内容。** 分别从空库、已有完整办法、缺少条件、只有相似标题、已有明确删除记录开始，对比单步生成与自主生成。观察漏写、重复、误改、正确保留和花费，再让另一个 Agent 用结果完成一项新评测。
- **检查多次沉淀后的变化。** 核对[局部修订（重建前）](../archive/legacy-architecture/patchouli/generation.md#34-编辑集修订已有记忆的共同形式)后稳定细节、例外和证据是否保留。对遗漏逐项检查，进展交接时是否已经写成，原文是否被选读，模型有没有读到却作出了错误判断。
