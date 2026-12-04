---
title: 话题路由：菜单为每个话题带上最后一轮
status: active
owner: gateway
target: v0.8.2
scope: topic-router-menu-latest-turn-t-shaped-context
code_paths:
  - src/hivememory/engines/gateway/topic_router.py
  - src/hivememory/engines/gateway/query_understanding.py
  - src/hivememory/prompts/gateway.py
  - src/hivememory/i18n/prompts.py
  - src/hivememory/core/models/topic.py
  - src/hivememory/core/protocol/gateway.py
related_docs:
  - docs/gateway/analysis.md
  - docs/architecture/short-term-memory.md
updates:
  - docs/gateway/analysis.md
  - docs/architecture/short-term-memory.md
  - docs/architecture/data-model.md
last_reviewed: 2026-12-04
---

# 话题路由：菜单为每个话题带上最后一轮

## 1. 问题

话题路由为一轮交互选择话题时，看两样东西：候选话题的菜单，以及本会话最近几轮的原文。要判断这一轮是接着本会话正在做的事，还是属于另一个话题，路由需要知道三件事：

1. 本会话刚才在做什么；
2. 每个候选话题现在在做什么；
3. 哪个候选话题就是本会话刚才所在的那个。

现在的提示词只直接给出第一件。

- **菜单描述的是话题的开头与较早的进展**：菜单的每一行是标题、摘要与最近一条进展记录的节选。标题与摘要由命名在话题收到第一轮交互之后写一次，之后不随话题的进展改写；进展记录按停下或积量写，最近几轮往往还没有整理进任何一条。所以菜单说不出一个话题眼下在做什么。
- **对应只能靠推断**：会话最近几轮不带它们所在的话题，菜单里也没有任何话题的原文。路由只能拿最近几轮的内容去比各行的标题与摘要，自己推断哪一行是本会话的话题。话题转向之后，这个推断就没有了依据：接着做的一轮可能被送进标题更像的另一个话题，下一轮又被送回来。

## 2. 目标与原则

- **T 型上下文**：路由看到的上下文分两个方向。横向是每个候选话题最新的一轮，回答“每个话题现在在做什么”；纵向是本会话最近几轮，回答“本会话刚才在做什么”。纵向一栏已经由会话提供，本计划补上横向一栏。会话与话题分开之后，话题不再充当上下文，纵向的几轮自然由会话给出，菜单只需要给每个话题最新的一轮。
- **对应由原文给出**：本会话上一轮所在的话题，它最新的一轮通常就是本会话的上一轮，与会话最近几轮的最后一条是同一段原文。路由由此认出它，不另外标注。选哪个话题仍由路由判断。
- **与短期记忆的划分一致**：一个话题走到了哪一步，由已整理的进展记录与它之后还没整理的原文合起来回答。菜单现在只带前一半；最后一轮补上后一半中最新的那一轮。
- **不加新的判断**：不改路由的输出、兜底与续接规则，也不改命名与写进展记录。
- **与项目其他提示词的写法一致**：交给模型的材料用 XML 标签分块。

## 3. 设计

### 3.1 菜单与会话最近轮次的写法

菜单与会话最近轮次各包在一个 XML 标签里，与项目中其他提示词的写法一致：检索到的记忆包在 `<memory_context>` 中、每条一个 `<memory>`；折叠摘要的输入分在 `<earlier_summary>` 与 `<folded_turns>` 中。

```text
<active_topics>
<topic id="<话题标识>" title="<标题>">
<summary><摘要></summary>
<latest_progress><最近一条进展记录的节选></latest_progress>
<last_turn>
<user><用户消息节选></user>
<assistant><回复节选></assistant>
</last_turn>
</topic>
……
</active_topics>

<session_recent_turns>
<turn n="1">
<user><用户消息></user>
<assistant><回复></assistant>
</turn>
……
</session_recent_turns>
```

- **标签隔离块的边界**：节选与原文保留原来的换行，回复里的 Markdown 标题、表格与列表都留在标签之内，不会打乱菜单的结构。
- **重合的一轮写法相同**：`<last_turn>` 与会话的 `<turn>` 用同样的 `<user>`、`<assistant>`。本会话上一轮同时出现在两处时结构相同；用户消息不超过 200 字时两处一字不差，更长时菜单中是同一条消息的开头。
- **话题标识与标题放在属性里**：路由输出的 `target_topic` 取 `<topic>` 的 `id`。
- 没有进展记录时不写 `<latest_progress>`；最后一轮没有回复时不写 `<assistant>`。会话没有最近轮次时，块内写“无”。
- **转义**：会话内容常含类似标签的文本，例如粘贴进来的带标签的内容，或讨论提示词时写下的标签；字面上的闭合标签会提前结束一个块。所以正文转义 `&`、`<`、`>`，属性值另外转义引号。两处用同一种转义，重合的一轮仍然对得上。

### 3.2 最后一轮

- **总是取最后一个交互**：不取未整理轮次的节选。进展记录刚好覆盖到最后一轮时，未整理轮次的节选为空，而这时本会话的上一轮仍是这个话题的最后一轮。
- **截法与话题池的节选相同**：用户消息从开头截到 200 字；回复从这一轮最后一条助手正文往前取 200 字，因为最后一条通常是这一轮的完成汇报；截掉内容的地方写截断提示。
- **代价**：每个候选话题多约 400 字的节选与几行标签，话题池容量为 5 时，每次路由多两千余字。

### 3.3 节选从哪里来

话题快照已经带着最后一轮的全文（供话题池页面展示）与未整理轮次的节选。回复的截法要用到这一轮的事件，而快照中的最后一轮只有全文。所以快照另带一份最后一轮的节选，与未整理轮次的节选是同一种值、用同一种截法生成；HTTP 话题列表不带它，页面照旧展示全文。

### 3.4 提示词

- **分段**：路由提示词去掉“活跃话题”“当前会话最近轮次”两个方括号标题，改为在每个块之前用一句话说明它的标签：`<topic>` 的属性与子标签各是什么；`<session_recent_turns>` 是当前会话最近几轮，按先后编号。
- **会话最近轮次的用途**：现在写明只用于理解用户输入中的指代与省略，改为也用于判断这一轮接着哪个话题。
- **不写对照规则**：只说明两部分各自的用途，由模型自己对照，不写“`<last_turn>` 与会话最近一轮相同的话题就是本会话的话题”这样的规则。写成规则会让路由偏向留在原话题，效果与显式标注相同（第 5 节）。
- **会话最近轮次的渲染是共用的**：查询分析也用同一个函数渲染会话最近轮次。两处一起换成 `<session_recent_turns>`，只留一种写法；查询分析提示词中“当前会话最近轮次”一段随之改为这个块，它读的话题背景不变。
- 中英两份提示词同改。

### 3.5 渲染示例

下面是按本节的设计、对一份真实会话记录中的一轮渲染出的提示词，用于看格式。这一轮的用户输入是“建分支并实施”，它接着本会话上一轮“先做整理计划”：

- 菜单中第一个话题的 `<last_turn>`，就是会话最近轮次的 `<turn n="3">`，用户消息一字不差；第二、第三个话题的 `<last_turn>`，分别是 `<turn n="2">` 与 `<turn n="1">`。路由由此看得出，本会话最近三轮分在三个话题里，最近一轮在第一个话题。
- 菜单的回复节选是最后一条助手正文的开头 200 字，会话最近轮次的回复截到 2000 字、从最后一条助手正文往前取，所以两边的回复只是部分重合；用户消息不超过 200 字时两边相同。
- 会话最近轮次由连接器截断，截断提示固定为英文 `(truncated)`；菜单的节选由 HiveMemory 截断，截断提示随语言设置。

示例中的中文措辞就是要写进提示词的措辞，英文版同义。会话最近轮次只留每轮回复的开头，其余省略；菜单原样。

```text
你是 HiveMemory 的话题路由器，只负责选择用户输入所属的话题，不执行查询重写、关键词提取或意图分类。

<active_topics> 中每个 <topic> 是一个活跃话题：id 与 title 属性是话题标识与标题，<summary> 是话题摘要，<latest_progress> 是最近一条进展记录的节选（写过进展记录时才有），<last_turn> 是它最后一轮交互的节选。
<active_topics>
<topic id="381d5c17-dd21-4d91-baab-940931c5a981" title="工作状态的生成材料与展示形态">
<summary>讨论折叠后工作状态用什么材料生成，比较全量、旧工作状态加新轮次、纯新轮次及翻新与只增，并对应到甲、乙、丙三种展示形态。</summary>
<last_turn>
<user>先做整理计划。ShortTermStoragePort不考虑删除</user>
<assistant>(已截断)

整理计划已起草：[v0.8.1-short-term-code-tidy.md](docs/plans/v0.8.1-short-term-code-tidy.md)，状态 Planned。改动都在 master 工作区，没有提交，也没有建分支。

**计划做的四件事**（名字是起草时的默认值，评审时可以改）
1. **写回由存储层保证**：给 `ShortTermMemoryStore` 加 `(已截断)</assistant>
</last_turn>
</topic>
<topic id="712d0047-a263-4f41-8591-46541081d168" title="短期记忆与长程上下文压缩">
<summary>讨论长程上下文压缩中的细节丢失、注意力漂移等问题，并将会话压缩、话题串联与短期记忆、中期记忆对应起来。</summary>
<latest_progress>这一轮先把轮内两条触发定下来：owner 说按量生成工作状态只在单轮内生效、现在先不做，计划完成一步也停掉、与 todo/plan 的渲染一样暂缓设计，agent 据此改了 Idea 第 2、4、7、9 节与 ROADMAP 第 3.4 节、备忘第 4 节并补第 12 轮记录，owner 自己改的 Idea 第 3 节那句「todo 与 plan 的渲染设计待定，取决于各家 harness 的实现(已截断)</latest_progress>
<last_turn>
<user>我已经归档。接下来我想整理一下代码。请评估一下现在短期记忆系统的代码复杂度与结构，这会部分决定之后的工作状态落地方式</user>
<assistant>(已截断)

短期记忆的代码整体规模不大、边界也清楚，但工作状态要碰的几个地方都有结构问题。下面依次说规模和结构、四个热点、可以删掉的遗留，最后是对工作状态落地的建议。

## 一、规模与结构

| 部分 | 主要文件 | 行数 | 职责 |
|:--|:--|:--|:--|
| 话题模型 | `core/models/topic.py` | 343 | `TopicData` 快照和四个写函数 |
| 感知(已截断)</assistant>
</last_turn>
</topic>
<topic id="1d1187fb-2f50-48b6-9940-e2d0feac2827" title="feat:v0.8.1-topic-restart-persistence 话题跨重启保存">
<summary>在 feat:v0.8.1-topic-restart-persistence 上实现话题池在正常关闭时保存到 .hivememory/topic_pool.json、启动时读回并删除，并调整关闭时话题结算与 TopicData.topic_write_memory_ids 写入记录。</summary>
<latest_progress>在 feat/v0.8.1-topic-restart-persistence 分支上，一位独立的只读 reviewer 审查了话题跨重启保存的未提交实现（692 项测试通过，`ruff`、`black`、`mypy` 均无报错），提出 8 项发现。Agent 按其报告修了仍描述旧语义的说明（`perception.py`、`server/__main__.py` 的换行、`engines/per(已截断)</latest_progress>
<last_turn>
<user>已合并，请更新</user>
<assistant>本地和状态图都已更新。

- **本地仓库**：master 已快进到合并提交 `210e9564`，工作区干净。合并之前我核对过，分支最后一个提交和 master 的文件树完全一致。本地分支 `feat/v0.8.1-topic-restart-persistence` 已删除，远端分支 GitHub 已经删了。
- **全局状态图**：分支改回 master。“话题跨重启保存”的完成行和“下一(已截断)</assistant>
</last_turn>
</topic>
<topic id="0fd0dda1-d195-432b-8cab-0ddcf298a605" title="后续修复">
<summary>确认 owner 要求在本次会话中完成的 follow-up fixes 先处理哪一项，并在写代码前与用户确认。</summary>
<latest_progress>owner 问 LLMService 是否本来有带重试的 complete、没有的话该放在 infra 层而不是 extractor 独写；agent 查实 infra 层没有重试、仓库唯一的循环在 extractor，git 历史显示 PR #129（a4f2d9b8）删掉了同步版 complete_with_retry（旧版吞所有异常返回 None），于是把 complete_with_pro(已截断)</latest_progress>
<last_turn>
<user>这点改文案，并且列一个todo，之后遇到这种情况，前端要弹窗告知用户此话题已经生成了xxx记忆，删除将不会生成后续记忆</user>
<assistant>(已截断)

丢弃确认的文案已改好，Todo 也建好了。改动在 `feat/v0.8.1-topic-restart-persistence` 分支的工作区里，还没有提交。

**改了什么**
- **丢弃确认**（[TopicPool.tsx](frontend/src/components/memory/TopicPool.tsx)）改为：
  &gt; 话题中的 N 个片段会被删除，无法恢复，其中还没有沉淀的内(已截断)</assistant>
</last_turn>
</topic>
<topic id="868ef0aa-cdb2-4ac5-af67-deafe714738b" title="重写 feat/v0.8.1-settle-and-retire 两个未推送提交的标题">
<summary>使用 git commit-tree 和 git update-ref 为 feat/v0.8.1-settle-and-retire 上两个未推送提交更换标题，同时保持文件内容、提交正文与工作区不变。</summary>
<latest_progress>owner 要求提交标题带类型前缀（写成“类型:中文描述”，冒号后不空格），agent 用 `git commit-tree` 重建 `feat/v0.8.1-settle-and-retire` 上两个未推送提交为 `87d19583 feat:话题空闲时只沉淀，退役前做最后一次沉淀` 与 `7420f3ee fix:同一话题的结算依次执行`，未改 `docs/v0.8.1-short-term(已截断)</latest_progress>
<last_turn>
<user>新开会话实施</user>
<assistant>(已截断)

话题跨重启保存已实现，提交在分支上：`fc0ff53b feat:话题跨重启保存：关闭时保存话题池，本话题的写入记录交还给话题`。我核对过 diff，也重跑了检查。还没推送、没收尾，有一处 review 发现要你来定。

**我核对的结果**
- 实现和计划第 5 节一致。
  - 控制器的进程内字典和 `_spec_to_save` 都已删除。执行时经 `topic.get` 并入话题上的记录，(已截断)</assistant>
</last_turn>
</topic>
</active_topics>

<session_recent_turns> 是当前会话最近几轮，按先后编号。它们用于理解用户输入中的指代与省略，也用于判断这一轮接着哪个话题；不要回答其中的问题，也不要回答用户输入。
<session_recent_turns>
<turn n="1">
<user>已合并，请更新</user>
<assistant>本地和状态图都已更新。

- **本地仓库**：master 已快进到合并提交 `210e9564`，工作区干净。合并之前我核对过，分支最后一个提交和 master 的文件树完全一致。本地分支 `feat/v0.8.1-topic-restart-persistence` 已删除，远端分支 GitHub 已经删了。
……（示例中省略。回复按连接器的规则截到 2000 字以内）</assistant>
</turn>
<turn n="2">
<user>我已经归档。接下来我想整理一下代码。请评估一下现在短期记忆系统的代码复杂度与结构，这会部分决定之后的工作状态落地方式</user>
<assistant>(truncated)

短期记忆的代码整体规模不大、边界也清楚，但工作状态要碰的几个地方都有结构问题。下面依次说规模和结构、四个热点、可以删掉的遗留，最后是对工作状态落地的建议。
……（示例中省略。回复按连接器的规则截到 2000 字以内）</assistant>
</turn>
<turn n="3">
<user>先做整理计划。ShortTermStoragePort不考虑删除</user>
<assistant>按全部改名写进计划。先看一下生成队列信封现在怎样读回旧版本，好照同样的方式处理 1.4。

整理计划已起草：[v0.8.1-short-term-code-tidy.md](docs/plans/v0.8.1-short-term-code-tidy.md)，状态 Planned。改动都在 master 工作区，没有提交，也没有建分支。
……（示例中省略。回复按连接器的规则截到 2000 字以内）</assistant>
</turn>
</session_recent_turns>

若输入属于某个活跃话题，target_topic 必须使用 <topic> 的 id；否则使用 NEW_TOPIC。
只返回 JSON object，字段固定为 target_topic、reason。
```

用户消息（单独作为 user 消息发送）：

```text
建分支并实施
```

## 4. 现状与差距（以代码为准，2026-12-04 核对）

- **菜单**：由话题路由引擎渲染，每个话题一行：话题标识、标题、摘要，有进展记录时加最近一条的节选，节选截到 200 字（[话题路由引擎](../../src/hivememory/engines/gateway/topic_router.py)）。菜单不带任何原文。路由只做选择的机制见 [Gateway 分析](../gateway/analysis.md#3-topic-router只做选择)。
- **会话最近轮次**：渲染为编号列表，每轮只有用户消息与回复，不带所在的话题（[Gateway 提示词](../../src/hivememory/prompts/gateway.py)）。会话轮次上记着它所在的话题，但只用于路由失败时的兜底与用户消息为空时的续接（[会话轮次](../../src/hivememory/core/protocol/gateway.py)）。
- **话题快照**：最后一轮是用户消息与回复的全文；未整理轮次的节选只覆盖最后一条进展记录之后、至多最近 3 轮，进展记录覆盖到最后一轮时为空（[话题模型](../../src/hivememory/core/models/topic.py)）。
- **提示词**：路由与查询分析的提示词用方括号标题分段，中英两份都写明会话最近轮次只用于理解指代与省略（[提示词](../../src/hivememory/i18n/prompts.py)）。会话最近轮次由同一个函数为两者渲染（[查询分析](../../src/hivememory/engines/gateway/query_understanding.py)）。检索到的记忆与折叠摘要的提示词用 XML 标签分块，记忆的渲染不转义正文（[Memory Compiler 文案](../../src/hivememory/i18n/memory_compiler.py)）。

## 5. 非目标

- **不显式标出本会话上一轮所在的话题**：它给出的对应，多数情况下与最后一轮的原文重合；它额外的效果是让路由偏向留在原话题。只有在多个会话同时写同一个话题、最后一轮来自别的会话时，它才有独立的作用。需要时另立计划。
- 不改命名的时机与内容，不改写进展记录的触发。
- 不改话题池的容量与挤出规则。
- 不改会话第一轮的判断标准。
- 不改查询分析读的话题背景；查询分析的会话最近轮次只随共用的渲染换写法（第 3.4 节）。

## 6. 阻塞问题

没有。

## 7. 受影响的系统、契约和数据

- **Patchouli 的话题快照**：多带一份最后一轮的节选，是已有的轮次节选值，与未整理轮次的节选同一种类型。快照经公开路由 `patchouli.public.topic.list_active` 交给 Gateway，路由的形状不变，只是快照多一个字段。HTTP 话题列表由它自己的响应模型逐字段投影，不带这个字段。
- **Gateway 的话题路由**：菜单改为 `<active_topics>` 块，带最后一轮；提示词换成 XML 分块的写法。
- **Gateway 的查询分析**：会话最近轮次随共用的渲染换成 `<session_recent_turns>` 块，提示词中这一段的说明随之改写；它读的话题背景不变。
- **数据**：没有持久化的改动。快照由话题的读取值每次推出，不写日志；话题日志、交互提交载荷与生成队列的保存格式都不变。
- **配置**：不变。

## 8. 兼容与迁移

不需要迁移。快照的新字段可以为空，构造快照的地方不必改；话题日志与保存的工作照旧读回。路由与查询分析的提示词改变之后，模型的输出契约（字段与取值）不变，下游照旧解析。

## 9. 实施阶段

各阶段在同一个 PR 中依次提交。

1. **快照带最后一轮的节选**：话题读取值推出快照时，为最后一个交互生成节选，截法与未整理轮次的节选相同（用户消息从开头截，回复从最后一条助手正文往前取，各 200 字）。改动在 `core/models/topic.py`。审查：快照的节选在进展记录覆盖到最后一轮时也存在；HTTP 话题列表的投影没有变化。
2. **XML 渲染与提示词**：
   - Gateway 提示词模块提供正文与属性的转义，会话最近轮次渲染为 `<session_recent_turns>`；
   - 话题路由引擎把候选话题渲染为 `<active_topics>`，带进展节选与最后一轮；
   - 中英两份路由提示词改为第 3.5 节示例的写法，查询分析提示词的会话一段同步改写。

   改动在 `prompts/gateway.py`、`engines/gateway/topic_router.py` 与 `i18n/prompts.py`。审查：用第 3.5 节的同一轮渲染，结构与示例一致；带闭合标签字样的正文不会提前结束块。
3. **收尾**：按第 12 节更新当前文档，删除本计划，实施记录写进收尾提交的说明。

## 10. 测试和验收标准

需要守住的不变量与归属层：

| 不变量 | 归属层 |
|:---|:---|
| 快照总带最后一个交互的节选，进展记录覆盖到最后一轮时也带；截法与未整理轮次的节选相同 | `tests/unit/core/models/test_topic.py`，扩展快照节选的现有用例 |
| 菜单中每个候选话题一个 `<topic>`，标识与标题在属性里；进展节选与最后一轮按有无出现；正文与属性中的标签字样被转义 | `tests/unit/engines/gateway/test_topic_router.py`，改写候选话题渲染的现有用例 |
| 会话最近轮次渲染为编号的 `<turn>`，正文转义，没有轮次时写“无” | `tests/unit/prompts/test_gateway_prompt.py`，改写会话轮次渲染的现有用例 |
| 两份提示词都嵌入会话块与菜单块，占位符不被二次替换 | 同上，沿用现有用例 |

旧格式（编号列表、每个话题一行）的断言在同一改动中改写，不留只守护旧格式的测试。不为“某字段存在”这类由类型系统保证的性质写测试。

验证命令：

```bash
pytest tests/unit/core/models/test_topic.py tests/unit/engines/gateway tests/unit/prompts -q
pytest tests/unit tests/integration -q --tb=short -m "not live_llm and not e2e and not slow and not real_infra" -n auto --cov=hivememory --cov-fail-under=85
ruff check .
black --check .
uv run --no-sync mypy --warn-unused-ignores src scripts/typecheck_bus_routes.py
python scripts/status_map.py check
```

## 11. 风险

- **路由的输入变长**：每次路由多两千余字。路由有单步时限，输入变长会让模型返回得慢一些，超时时按现有规则兜底续接上一轮。
- **查询分析的提示词跟着变**：它的会话一段换了写法，模型的改写与关键词可能随之变化。
- **路由更倾向留在原话题**：原文重合让路由更容易认出本会话的话题，这是本计划要的效果；同时也可能让该换话题的一轮留在原话题。
- **最后一轮来自别的会话**：多个会话同时写同一个话题时，菜单中的最后一轮可能不是本会话的那一轮，这时对应要靠内容判断，与现在相同。

## 12. 完成时必须更新的当前文档

- [Gateway 分析](../gateway/analysis.md)：第 2 节会话最近轮次的写法，第 3 节候选菜单的内容与写法。
- [短期记忆](../architecture/short-term-memory.md)：第 4.7 节中路由读到的候选话题，第 5 节中路由看到的内容。
- [数据模型](../architecture/data-model.md)：话题快照带出的节选。

## 13. 实施与收尾记录

- 2026-12-04 开始实施，分支 `docs/topic-router-menu-latest-turn-plan`。
- 阶段一：`TopicSnapshot` 新增 `last_turn_excerpt`（`TopicTurnExcerpt`），由 `TopicData.to_topic_snapshot` 为最后一个交互生成；未整理轮次的节选与它共用同一个生成函数。快照的测试类改名为按节选组织，新增“进展记录覆盖到最后一轮时仍带最后一轮的节选”的用例。HTTP 投影没有改动。
- 阶段二：Gateway 提示词模块新增 `render_turn_body`，生成一轮的 `<user>` 与 `<assistant>`，正文转义，会话最近轮次与候选话题的最后一轮共用它，保证两处写法相同；`render_session_turns` 改为编号的 `<turn>`；话题路由引擎的候选话题改为 `<topic>`，属性转义；两个外层元素写在中英两份提示词模板里，渲染函数只出其中的元素，没有内容时模板中照旧填“无”。查询分析提示词的会话一段随之改写，用途仍只是理解指代与省略。
- 测试：改写 `test_gateway_prompt.py` 的会话渲染用例与 `test_topic_router.py` 的候选话题渲染用例；计划没有列出的 `tests/integration/workspace/test_session_context.py` 断言了旧的编号列表写法，同步改为新写法。
- 核对：用实现后的代码渲染第 3.5 节示例的同一轮，与示例所依据的完整渲染逐字一致。
- 验证：`pytest tests/unit tests/integration -q --tb=short -m "not live_llm and not e2e and not slow and not real_infra" -n auto --cov=hivememory --cov-fail-under=85` 3673 passed、1 skipped，覆盖率 95.02%；`ruff`、`black --check`、`mypy`、`status_map.py check`、`git diff --check` 通过。
