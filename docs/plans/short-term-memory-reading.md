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
last_reviewed: 2026-12-20
---

# 短期记忆的读取与交付

## 1. 接手评测时，怎样从进展找到依据

会话压缩后，Agent 手里只剩评测 A 的话题句柄。进展目录的第 3 条说两组实验读到了旧缓存，需要重跑。Agent 想先看还有哪些工作没做，再核实第 3 条依据的工具输出。此时话题已有第 14 轮，第 3 条写成时只覆盖第 9～13 轮。

**在按话题阅读原文的基础上，用已写成的进展帮助读者接续工作。** 即使中期检索与生成关闭，读者仍能从目录看出工作发生了哪些变化，补读后续交互，并按条目核对当时的依据。

## 2. 怎样分清已经写成和正在写的部分

按开发线提交 `ca19fbfc` 核对，[短期库](../../src/hivememory/memory_library/short_term/store.py)已能按话题列出进展、按编号取回单条。[短期使魔](../../src/hivememory/patchouli/services/short_term.py)向感知提供的是已安排到的位置，可能包含尚未写成的任务。[话题快照](../../src/hivememory/patchouli/application/topic_management_service.py)还没有交付新库的进展，[旧的条目渲染](../../src/hivememory/engines/memory_compiler/handlers/topic.py)依赖完整话题和相邻条目推算范围。

以最后一条已写成进展的末轮和这次看到的话题末轮为准。第 14 轮即使已经排队、正在重试或暂停，目录仍应提示它尚未整理。只有第 4 条写成并覆盖第 14 轮，读者才能在目录中看到这次变化。无须查询队列或等待补写。[进展与后续原文](../ideas/short-term-memory-and-context-compaction.md#31-进展条目与未整理的部分)各自保持可读。

## 3. 交给不同读者的内容

### 3.1 从话题发现进展

**话题提供原始交互，短期记忆提供进展。两份资料可以独立读取，也可以一起交付。** 压缩后只给了 `topic:A`，Agent 首次打开话题时还不知道有没有可读的进展。即使支持批量读取，也不能要求它在这次请求里一并写出尚未见过的目录句柄。

打开话题时要让获准的读者发现可读的进展。可以比较两种候选做法。

| 话题概况附带什么 | 接手评测 A 时还要做什么 | 代价 |
|---|---|---|
| 进展目录的入口、条数与覆盖到的轮次 | 知道已整理到第 13 轮。要找出为什么需要重跑，先打开目录，再选择第 3 条 | 只想查原文时附带的内容少，想接续工作时多一次读取 |
| 在上述信息之外直接附上最近几条的提要与条目句柄 | 如果第 3 条已在其中，看到旧缓存的线索就能直接核对这一条。更早的条目仍可从目录找 | 可少读一次目录，最近条目也可能占去展示新交互的空间 |

目录给出条目提要、句柄与覆盖范围，并标明尚未整理的轮数和交互节选。读者可以直接查第 14 轮，也可以跳过目录核对更早的原文。展开条目时，短期记忆按 [`ProgressEntry`](../../src/hivememory/core/models/topic.py) 的稳定编号提供全文，Patchouli 应用服务按条目记录的首末位置向话题系统取原文，核对两端依据后一起交付。沿用[历史资料提示与截断规则](../architecture/short-term-memory.md#62-读到什么)，无需把整个话题交给编译器。

### 3.2 进展的独立句柄（候选）

[短期库](../patchouli/memory-library.md#11-短期进展条目)在当前 Workspace 内用话题标识和条目编号定位进展。话题标识说明这份进展在讲哪件事。由短期记忆提供的目录和条目可以用资源名 `progress` 标明，沿用原有编号，无需为条目另设全局标识。

- `progress:A` 读话题 A 的进展目录。话题概况可以给出这个句柄。
- `progress:A#3` 读第 3 条及其依据。目录或随话题交付的条目提要可以给出这个句柄。第 3 条覆盖第 9～13 轮，与话题第 3 轮含义不同。

只有系统已经分别给出话题和目录的句柄，Agent 才能发出 `⟪ READ | [topic:A, progress:A] | ⟫`。不能要求 Agent 把话题句柄换个前缀来猜测进展目录的存在。

采用独立句柄前要核对两个兼容问题。[中期库](../../src/hivememory/memory_library/mid_term/store.py)目前只为话题保留 `topic:` 前缀，需先检查已有别名是否占用 `progress:`。对[已有的条目句柄](../contracts/mcp.md#31-读话题句柄) `topic:A#3`，保留旧入口或明确告知读者如何重新取得句柄，都不能把旧引用转成对原文轮号的请求。

### 3.3 其他入口与可读性

- **每次读取都要授权。** 沿用 [MCP](../contracts/mcp.md#31-读话题句柄) 与 [MTP READ](../contracts/mtp.md#32-read) 的操作授权。展示目录入口、条目和原文前分别核对 Workspace 归属与可见性，跨域请求不泄露资料是否存在。
- **普通换出后继续读。** 话题池只表达近期注意范围。会话压缩时留下的具体话题句柄在普通换出后仍有效，读者可以查目录、核对已有条目和原文，也能看到换出后写成的进展。读取不使话题重新进入路由候选。手动退役或丢弃的话题仍不开放。
- **Gateway 与管理页。** 在已有话题候选、近期上下文和[话题快照](../../src/hivememory/server/models/topic.py)上补充各自需要的进展与未整理部分。短期不可用时仍可使用原有话题信息，候选范围和话题池顺序不受影响。
- **可读性与访问限制。** 短期库已打开时，写作者不可用或感知扫描关闭不妨碍读取已有进展。尚无条目、明确停用、暂时故障、句柄过期和条目编号无效应有可区分的结果。无法取得进展时仍可按授权阅读话题原文，不能推断未整理轮数。

## 4. 独立验收与边界

1. 初始只给话题句柄和“为什么需要重跑评测”的问题。经真实操作入口，沿[每次交付时可见的线索](../ideas/memory-read-side.md#36-这次交付之后读者能请求什么)找到第 3 条和工具输出。记录何时发现入口、需要几次读取、交付了多少无关内容。另用两个事先已知的句柄验证批量读取，单独评价。
2. 追加第 14 轮并重启，在新条目写成前，目录仍提示第 14 轮未整理。它写成后再查，第 3 条仍只覆盖第 9～13 轮，沿条目取得的依据和按位置直读一致。纯读取不触发写作、换入或刷新访问。
3. 保留会话压缩时的 A 句柄，让其他会话把 A 换出。用原句柄核对第 3 条及其依据，再读到池外写成的第 4 条，池中成员与顺序保持不变。`topic:current` 确定话题后的读取遵守同一可见规则。另验跨 Workspace 与无权访问。
4. 中期关闭时，核对短期有进展、尚无进展、只读、停用与暂时不可用时的工具结果、前台提示、路由候选和管理页展示。短期可读不代表中期检索、WRITE 和 UPDATE 可用。

本次只交付已有资料。不开历史搜索，不通过读取复活话题，不改变进展生成、停用后的补写、话题路由或原文保存方式。中期检索、主动写入和通用的记忆层开关均在范围外。

## 阻塞问题

没有。
