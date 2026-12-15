---
title: 话题系统与短期记忆的分离
status: draft
owner: patchouli
scope: topic-short-term-separation
code_paths:
  - src/hivememory/core/models/topic.py
  - src/hivememory/core/models/interaction.py
  - src/hivememory/memory_library/library.py
  - src/hivememory/memory_library/short_term/
  - src/hivememory/patchouli/runtime/core.py
  - src/hivememory/patchouli/system.py
  - src/hivememory/patchouli/services/perception.py
  - src/hivememory/patchouli/services/retrieval.py
  - src/hivememory/patchouli/services/topic_working_set.py
  - src/hivememory/patchouli/services/topic_lifecycle.py
  - src/hivememory/patchouli/services/topic_maintenance.py
  - src/hivememory/engines/perception/models.py
last_reviewed: 2026-12-14
---

# 话题系统与短期记忆的分离

## 1. 背景和问题

用户在一个会话里设计提示词评测，换个会话接着跑样本。要接着做，agent 需要知道上次试了哪些办法、还有哪些样本没跑。要核对某次判断，又得找出当时的输入和模型回答。

假设评测话题已经收到 12 轮，最近一条进展写到第 8 轮，沉淀完成到第 6 轮。Gateway 将新会话的第一轮接到这个话题上，它就成了话题的第 13 轮。此时有三个不同的问题。

- **这一轮接在哪里？** 话题按接收顺序把它排在第 12 轮之后。即使从未写过进展，前 12 轮也有确定的归属和顺序。
- **工作进行到哪里？** 短期记忆要把前 8 轮的进展与第 9～13 轮的原文接起来。只读最后一条进展，可能把已经跑完的样本再跑一次。
- **哪些交互还没有沉淀？** 已完成的沉淀只覆盖前 6 轮。第 7～8 轮虽然已经写进了进展，仍在上次沉淀的范围之外。

[现有实现](../architecture/short-term-memory.md#102-话题上记的位置)已经分别推进这些位置。但**三件事共用一份由短期记忆维护的话题数据**。哪怕只想确认一轮属于哪个话题，重启时也要先把进展、折叠和生成结果一起重放。话题退役收尾后，系统清理这份工作状态时，也会删掉话题保存的原文。

这让两个本应可以分别决定的问题绑在了一起。一段工作要不要继续整理进展，取决于它是否还活跃。已经交付的原文怎样保存和核对，则关系到所有使用它的记忆。要让两者有各自的生命周期，先要让话题能够独立成立。

## 2. 目标与非目标

**目标**是让 Patchouli 在没有短期进展和生成结果的情况下，也能独立建立、续接和恢复话题，核对每轮的归属与原文。短期记忆按话题维护进展，生成按需取材。话题与交互是[三层记忆共用的原始资料](../ideas/memory-three-tier-architecture.md#33-话题与短期记忆的边界)，不增加记忆层次。

本次同时分开数据模型、运行时职责和存储文件，完成旧日志迁移。**是否还在池中、是否仍有工作待处理、是否要删除资料，分别判断。** 本次沿用现有清理时机，不延长离池后的保留期。

不改变话题路由策略、前台句柄与展示、提交查重窗口、沉淀是否等待进展、生成任务载荷和来源快照。轮内增量接收与受损轮次隔离也不在范围内。

## 3. 当前状态与缺口

按 2026-12-14 的 `92794acb` 核对。沿第 13 轮从接收到重启的路径，有三处需要一起拆开。

### 3.1 追加一轮要更新整份话题

[感知](../../src/hivememory/patchouli/services/perception.py)确认目标话题、取得占用，调用 [`ShortTermMemoryStore.append_interaction`](../../src/hivememory/memory_library/short_term/store.py)。磁盘只追加一条，内存却要构造新的 [`TopicData`](../../src/hivememory/core/models/topic.py)，一并校验旧进展是否相邻、折叠是否覆盖原文前缀、沉淀位置是否越界。

这些校验各有用途。问题是接收第 13 轮也要知道怎样校验前 8 轮的进展。即使把交互挪到单独的文件，只要写入还经过同一个读取值，进展表达方式的变化仍会牵动交互写入。

### 3.2 话题池和记忆处理共用驻留记录

[话题池](../../src/hivememory/patchouli/services/topic_working_set.py)按 Workspace 记录最近访问和占用，供满池时选择退役对象。驻留记录还保存进展写作上次失败的位置和生成队列已接纳的沉淀位置。前者防止反复付费重试，后者防止重复交接。这两项都与哪个话题最久未用无关。

[定时扫描](../../src/hivememory/patchouli/services/perception.py)遍历未被占用的话题，先尝试启动进展写作，再判断是否沉淀。[话题列表与详情](../../src/hivememory/patchouli/services/retrieval.py)则从短期存储取活跃话题。分离后仍需要一处管理可续接的话题，供路由、前台与后台扫描共同使用。

### 3.3 恢复话题池要重放所有种类的记录

[每个话题一份日志](../../src/hivememory/memory_library/short_term/jsonl_storage.py)，里面交错追加建立、交互、命名、进展、折叠、沉淀完成、生成记忆与退役等[记录](../../src/hivememory/memory_library/short_term/topic_log.py)。[启动时](../../src/hivememory/patchouli/runtime/core.py)由短期存储重放成完整话题，再恢复驻留与待收尾的沉淀。[退役收尾或主动丢弃](../../src/hivememory/patchouli/services/topic_lifecycle.py)删除日志时，也一并删除了原文与交互归属。

因此还要把原文与进展分文件保存，让话题可以单独读回。只拆内存对象，原文的恢复和清理仍受短期日志支配。

## 4. 目标设计

### 4.1 话题、短期记忆与生成各自写什么

话题和各层记忆都由 Patchouli 负责。话题身份和交互仍用 `core` 的公共模型表达。候选做法是在 [MemoryLibrary](../../src/hivememory/memory_library/library.py) 中将话题存储与 `short_term` 并列。

| 维护方 | 随资料保存的内容 | 只在本次运行中维护的内容 |
|---|---|---|
| 话题系统 | 话题身份、Workspace 归属、命名与离池原因，原始交互、首次归属、接收顺序与附件关联 | 驻留、最近访问、占用 |
| 短期记忆 | 按话题追加的进展条目与覆盖范围 | 上次写进展失败时覆盖到哪里 |
| 沉淀与生成 | 沉淀完成位置、一次性生成的折叠、本话题已生成的记忆及合并改指 | 已接纳且尚未完成的沉淀覆盖到哪里 |

**原始交互与短期进展分文件保存。** 两者分别追加、独立读回，按 Workspace、话题标识和交互范围关联。以下文件名为候选。

- `interactions.jsonl` 由话题系统按接收顺序追加[已封口的交互](../ideas/PatchouliPageFoldingRawEvidenceDesign.md#51-已封口的交互与首次归属)。保留参与者、结局、接收时间、模型、[`TurnRecord`](../../src/hivememory/core/models/interaction.py) 中的原始事件与序号，以及实际交付的附件引用。引用只能证明附件关联。
- `progress.jsonl` 由短期记忆在写成一条进展时追加。保存进展正文、首末轮次标识、末事件序号与覆盖位置。读者沿范围回到话题取原文，进展文件不重复存放交互。

话题自身的变更与生成侧的处理记录由各自的维护方保存和重放，具体落点在本次设计中确定。两份文件都不兼作其他处理结果的日志。

### 4.2 第 13 轮怎样写入和读回

1. **接收。** 话题系统确认本轮归属，取得占用，向原始交互文件追加一轮。完整写成即确定原文、首次归属和位置。队列接纳只说明已入队，应用成功无须再向短期写一条收据。追加失败不发布新一轮，结果不明时先核对原记录。
2. **整理。** 假设第 13 轮后触发一次[进展写作](../../src/hivememory/patchouli/services/topic_maintenance.py)。短期记忆从第 8 轮之后读取原文，写成后只追加覆盖第 9～13 轮的条目。写作失败时进展仍到第 8 轮，下一轮照常接收。进展和生成各自校验所用范围，不能改写已接收的交互。
3. **读取。** 写进展前，前台能看到已有进展和未整理轮次的节选。写成后，读者可沿新条目核对同一段原文。Gateway 从池中已收到交互的话题选取候选，读取标题、摘要与最后一轮，有进展时再取最近一条的节选。生成继续按[各自的取材方式](../architecture/short-term-memory.md#45-沉淀)读取，沉淀完成位置仍为 6，直到相应的沉淀结束。

原文是核对交互与首次归属的唯一依据。`interaction_id` 识别一次提交，`turn_id` 和轮内事件序号定位原话，`block_id` 保留已有折叠与原文的对应。会话压缩或删除不影响已经交付的原文。现有消费者需要的 `TopicData` 可以在读取时组合，建立话题、追加交互与恢复活跃池都不依赖这份组合结果。

### 4.3 谁决定话题还能不能接续

**话题池由 Patchouli 的话题管理逻辑维护。** 容量限制的是当前可接续的工作数。进入池中的空话题可以等待第一轮，尚未写成进展的话题可以继续收交互，已有多条进展的话题也可能因容量退出。

候选做法是沿用现有话题池和一次定时扫描，按下列分工调整。

- `TopicWorkingSet` 管驻留、访问与占用。后台命名、写进展、折叠和结算不刷新访问时间。进展失败与在途沉淀分别由处理它们的一方跟踪。
- [`PatchouliSystem`](../../src/hivememory/patchouli/system.py) 向共享调度器登记扫描。每次扫描从话题池取出未被占用的话题和停下时长。短期按进展位置判断要不要写，沉淀按自己的位置判断要不要交接。非空话题停下或积够材料只触发相应处理，仍留在池中。空话题停下够久可直接退役。
- `TopicLifecycle` 协调入池、退役与丢弃。池满时按 LRU 选同一 Workspace 内最久未用且未被占用的话题。需要最后一次沉淀时，等队列接纳再腾位，接纳失败保留原话题。用户主动丢弃时跳过最后一次沉淀。退出活跃池不代表已接纳的生成完成。

## 5. 兼容与迁移

新建与存量话题使用相同的存储方式。候选做法是在开始接收交互前，按话题拆分旧的 `<topic_id>.jsonl`。按原序分写，核对身份与归属、事件顺序、附件关联、进展和折叠范围、沉淀位置、记忆改指及离池状态后再切换。旧文件只作备份。迁移中断后从一套有效记录恢复，不重复导入。无法核实身份或归属时保留原资料并明确报告。

启动时先从话题侧恢复活跃池和交互归属，短期与生成分别读回自己的记录，按原文范围核对。释放短期工作状态不连带删除原文。Patchouli 按[现有清理时机](../architecture/short-term-memory.md#46-退役与删除)分别清理对应资料。只要文件仍在，就能凭归属和话题标识读回，无须重新入池。

## 6. 验收标准

- **独立接收。** 池有空位时，不运行进展写作和记忆生成，跨会话向同一话题追加交互。重启后能从话题侧恢复归属、顺序和原文，接续下一轮。
- **分别追加。** 对新建和从[旧日志](../../tests/unit/memory_library/short_term/test_topic_log.py)迁移的话题各走一次第 13 轮的例子。接收时进展文件不变，[写成进展](../../tests/integration/patchouli/test_topic_maintenance.py)时原文文件不变。按条目读回恰好是第 9～13 轮。写进展失败仍能追加，重启后各处理位置与已写成的记录一致。
- **生命周期。** 用[话题生命周期用例](../../tests/integration/patchouli/test_topic_lifecycle.py)核对占用、LRU、接纳失败、手动退役与丢弃。后台写回不改变驱逐次序，已离池话题不再参与路由，未完成的退役收尾仍能继续。跨 Workspace 访问仍被拒绝。

## 阻塞问题

没有。
