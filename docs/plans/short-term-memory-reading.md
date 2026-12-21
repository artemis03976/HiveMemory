---
title: 短期记忆的读取与交付
status: draft
owner: patchouli
scope: short-term-memory-reading
depends_on: []
code_paths:
  - src/hivememory/core/models/topic.py
  - src/hivememory/memory_library/short_term/store.py
  - src/hivememory/patchouli/services/short_term.py
  - src/hivememory/patchouli/runtime/core.py
  - src/hivememory/patchouli/runtime/route_bindings.py
  - src/hivememory/patchouli/application/topic_management_service.py
  - src/hivememory/patchouli/contracts/public_routes.py
  - src/hivememory/workspace/resolution/memory.py
  - src/hivememory/engines/memory_compiler/builders/topic.py
  - src/hivememory/engines/memory_compiler/handlers/topic.py
  - src/hivememory/gateway/context.py
  - src/hivememory/prompts/compilation.py
  - src/hivememory/server/models/topic.py
  - frontend/src/components/memory/TopicPool.tsx
related_contracts:
  - docs/architecture/short-term-memory.md
  - docs/contracts/mcp.md
  - docs/contracts/mtp.md
  - docs/contracts/subsystem-contracts.md
related_ideas:
  - docs/ideas/topic-system.md
  - docs/ideas/short-term-memory-and-context-compaction.md
  - docs/ideas/memory-read-side.md
last_reviewed: 2026-12-21
---

# 短期记忆的读取与交付

## 1. 接手评测时，还要重跑吗？

会话压缩后，Agent 手里只剩评测的话题句柄 `topic:A`。第 3 条进展覆盖第 9～13 轮，记下了两组实验读到旧缓存、用户决定重跑的经过。第 14 轮用户又说“先别重跑，先核对两组的缓存键”。这一轮已写进话题时间线，还没有写成进展。

接手者要知道为什么提过重跑，也要看见后来的改口。只给最新几轮，旧缓存的来由可能已经看不见了。只给进展，又容易照着过时的决定开始重跑。**打开一次话题，就应有机会把已写成的进展与最近的交互对照起来。** 需要核对缓存键时，读者再沿第 3 条的覆盖范围去看工具实际返回了什么。

## 2. 已有材料与缺口

按开发线 `1f508468` 核对，两套资料已经分别存在。

- [话题阅读](../patchouli/README.md#读者凭话题句柄阅读历史)支持打开话题、浏览节选、展开原文和单读事件。[话题应用服务](../../src/hivememory/patchouli/application/topic_management_service.py)打开时取最近三轮，[读取处理器](../../src/hivememory/engines/memory_compiler/handlers/topic.py)交付概况、节选和导航。前台还读不到新库的进展。
- [短期库](../../src/hivememory/memory_library/short_term/store.py)能列出条目、按编号取单条，也能只查已写成的位置。[短期使魔](../../src/hivememory/patchouli/services/short_term.py)向感知提供的已安排位置还包含待办。现有[短期局部路由](../../src/hivememory/patchouli/runtime/route_bindings.py)只服务于加工。[运行时](../../src/hivememory/patchouli/runtime/core.py)在没有写作者时可以开库，却没有装配短期使魔。

## 3. 两份可以独立阅读的概览

### 3.1 只运行话题系统时，打开话题能看到什么

`topic:A` 让读者辨认话题、了解最近在谈什么，并决定是否继续翻阅。话题自身提供三部分内容。

| 内容 | 交付给读者的信息 |
|---|---|
| 话题概况 | 具体句柄、标题、已有的摘要、建立时间、最近接收时间和已收到的轮数。接收时间与交互发生时间分开标明 |
| 最近交互 | 保留最近三轮的[节选](../architecture/short-term-memory.md#62-读到什么)，标明实际展示范围。标题与摘要可能还停留在话题开头，节选能看出后来在谈什么 |
| 历史导航 | 每轮给出展开原文的目标。有更早或未展示的轮次时给出接续目标。空话题只交付已有元信息，说明还没有收到交互 |

最近交互属于话题自身。进展一条都没写、只写到第 13 轮、已经写完第 14 轮，打开同一个 14 轮的话题都保留第 12～14 轮的节选。按范围浏览与细读仍只读相应的交互。

### 3.2 单独读短期记忆，能知道什么

**短期记忆概览由一段连续的进展正文组成。** 在获准访问的 Workspace 内，给定话题标识和展示篇幅，短期记忆凭[已写成的条目](../../src/hivememory/core/models/topic.py)就能交付这份概览。无需获取话题标题、当前末轮或交互原文，也不查队列、不等补写。

每条进展只写相对前文的变化。“两组都要重跑”可能依赖上一条对分组的说明。正文已经是对原文的整理，按顺序列出就能兼作目录，无需再生成提要或一份工作状态摘要。

以评测 A 为例，假设这次只放得下最后两条进展。

```text
话题 A 的工作进展 · 共 3 条 · 已整理至第 13 轮
本次展示第 2～3 条

第 2 条 · 第 5～8 轮 · 12 月 15 日 10:20 写成
两组实验分别使用完整轨迹和截断轨迹。初步结果显示完整轨迹组得分更高。

第 3 条 · 第 9～13 轮 · 12 月 15 日 14:32 写成
发现两组实验读到了旧缓存，用户决定暂不采用这次结果，清理缓存后重跑两组。

第 1 条未展示，可继续向前阅读。
```

- 篇幅足够就展示全部条目。放不下时，从最新一条向前选取连续、完整的条目，再按编号递增展示。中间一条放不下就停，不跳过去补更短的旧条目。
- 显示总条数、已整理到的末轮、本次展示和省略的编号范围。每条保留稳定编号、覆盖的首末轮、写成时间和完整正文。移出[展示窗口](../ideas/short-term-memory-and-context-compaction.md#5-进展目录一直增长时怎样维持当前状态)不改变存储、编号或覆盖范围，早期约束也可能仍然有效。
- 直接读第 3 条时交付该条全文与可继续阅读的线索。第 9～13 轮说明这条进展依据哪段历史，读进展本身不加载或附送这五轮原文。

### 3.3 打开话题时怎样组合

Patchouli 应用服务按本次读取的权限与用途，经局部总线分别取材，按需组合后交付。短期记忆负责读取进展，话题系统负责读取概况与交互。组合结果只服务于本次阅读，不把条目挂回话题，不恢复持有各层状态的 `TopicData`，也不经过检索使魔挑选相关性。

**只有组合时才能判断还有几轮没整理。** 话题给出这次已收到的末轮，短期记忆给出已写成的末轮。未展示的旧进展和未整理的新交互是两件事。

| 话题 A 已收到 14 轮 | 打开时除话题自身内容外，还看到什么 |
|---|---|
| 短期记忆关闭 | 不附进展，不推断还有几轮没整理 |
| 短期库可读，尚无条目 | 尚未写成进展，已收到的 14 轮均未整理 |
| 第 3 条写到第 13 轮 | 进展正文与覆盖位置，另标明第 14 轮尚未整理。最近交互里已经有用户暂缓重跑的要求，不重复展示这一轮 |
| 第 4 条写到第 14 轮 | 接上第 4 条，标明已整理至本次看到的末轮。第 3 条仍保留当时的判断与原来的范围 |

第 14 轮即使已经排队、正在重试或加工暂停，也仍算未整理。如果只整理到第 8 轮，尚未整理的范围是第 9～14 轮。最近交互已展示第 12～14 轮，给出 `topic:A#browse:9-11` 就能补读缺少的三轮。

## 4. 什么时候提供下一步入口

**让读者在需要作选择的地方继续读。** 第一次打开话题时直接提供可读的进展，沿用[历史资料提示](../architecture/short-term-memory.md#62-读到什么)。接手者看到第 3 条和第 14 轮，就能回答“现在要重跑吗”。要核对缓存键时，再沿第 3 条给出的目标浏览 `topic:A#browse:9-13`，也可以直读 `topic:A#raw:9-13` 或已经定位的事件。条目保留的首末交互标识和末事件序号可用于核对依据。只读过进展时，不能声称已核实原文。

### 4.1 进展的独立句柄（候选）

[短期库](../patchouli/memory-library.md#11-短期进展条目)按 Workspace、话题与条目编号定位进展。沿用编号，无需另设全局标识。

- `progress:A` 可用于单独阅读进展，或在话题概览省略了早期条目时给出更充分的展示篇幅。已经展示完的目录无需再提示读者重复打开。
- `progress:A#3` 可用于精确读取、引用或批量对照第 3 条。正文已经展示时，无需再读一次才能找到原文入口。

批量读取只能合并[读者已经知道的目标](../ideas/memory-read-side.md#36-这次交付之后读者能请求什么)。只给 `topic:A` 时，不能要求 Agent 猜出 `progress:A` 并在首次请求中一并提交。各入口的篇幅、单条过长时的表达与向前续读的写法留待细化。

采用独立句柄前先核对[中期库](../../src/hivememory/memory_library/mid_term/store.py)的已有别名是否占用 `progress:`。目前[旧句柄](../contracts/mcp.md#31-读话题句柄) `topic:A#3` 提示读者重新打开话题，不得把旧引用解释为第 3 轮原文。

### 4.2 其他读者与可读性

- **每次读取都要授权。** 沿用 [MCP](../contracts/mcp.md#31-读话题句柄) 与 [MTP READ](../contracts/mtp.md#32-read) 的操作授权。各资源在展示内容或入口前核对 Workspace 归属与可见性，跨域请求不泄露资料是否存在。
- **普通换出后继续读。** 读者可以凭原句柄读池外的进展和原文，读取不刷新访问或使话题换入。手动退役或丢弃的话题仍不开放。
- **读取只要求短期库可读。** 写作者不可用或感知扫描关闭不妨碍读取。区分尚无条目、明确停用、暂时故障、句柄过期和条目编号无效。短期不可用时，获准的读者仍能阅读话题，不能把未知的覆盖位置当成零。
- **Gateway 与管理页按用途取材。** 候选做法是给话题路由最近一条进展的节选，管理页按需展示完整进展与尚未整理的范围。短期不可用时仍沿用原有话题信息。候选集合与话题池顺序不受影响，具体交付内容留待细化。

## 5. 独立验收与边界

1. 只提供短期库中已写成的材料，验证概览与单条均能交付。篇幅充足时读到全部正文，缩小篇幅后只移出最早的条目，省略范围可辨认，编号和覆盖位置保持不变。读取不调用模型、不取交互原文。
2. 固定同一批原文、同一个初始句柄和可比的交付预算，经真实操作入口对照只读话题与附带进展两种情况。检查能否解释为什么提过重跑、发现第 14 轮的改口并避免重复执行。另要求核对缓存键，沿实际给出的目标找到工具输出。记录阅读次数、翻过的轮数和无关内容，已知目标的批读单独评价。
3. 第 14 轮追加并重启后，在新条目写成前后分别打开话题。最近三轮保持不变，未整理范围随实际写成位置变化。第 3 条始终覆盖第 9～13 轮，沿它找到的原文与按位置直读一致。
4. 保留 A 的句柄，让其他会话把 A 换出。核对旧条目和池外写成的新条目，纯读取不触发写作、换入或刷新访问。另验 `topic:current` 确定话题后的阅读、跨 Workspace 与无权访问。
5. 中期关闭时，核对短期有进展、尚无进展、只读、停用与暂时不可用时的工具结果、前台提示、路由候选和管理页展示。短期可读不代表中期检索、WRITE 和 UPDATE 可用。

本次只交付已有资料。不开历史搜索，不通过读取复活话题，不改变进展生成、停用后的补写、话题路由算法或原文保存方式。中期记忆的接入、主动写入和通用的记忆层开关均在范围外。

## 阻塞问题

没有。
