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

- **Agent 读目录。** 在 `topic:<id>` 的话题概况上补充进展目录、条目句柄和尚未整理的轮数与节选。沿用 [MCP 话题句柄](../contracts/mcp.md#31-读话题句柄)与 MTP READ 的授权和编号规则。读者可以直接查阅未整理的原文，也可以跳过目录核对更早的交互。
- **Agent 核对条目。** `topic:<id>#<n>` 按 [`ProgressEntry`](../../src/hivememory/core/models/topic.py) 的稳定编号取回条目全文，按条目记录的首末位置回读原文、核对两端依据，沿用[历史资料提示与截断规则](../architecture/short-term-memory.md#62-读到什么)。不要求把话题全部原文装回短期库或交给编译器。
- **普通换出后继续读。** 话题池只表达近期注意范围。会话压缩时留下的具体话题句柄在普通换出后仍有效，读者可以查目录、核对已有条目和原文，也能看到换出后写成的进展。读取不使话题重新进入路由候选。手动退役或丢弃的话题仍不开放。
- **Gateway 与管理页。** 在已有话题候选、近期上下文和[话题快照](../../src/hivememory/server/models/topic.py)上补充各自需要的进展与未整理部分。短期不可用时仍可使用原有话题信息，候选范围和话题池顺序不受影响。
- **可读性与访问限制。** 短期库已打开时，写作者不可用或感知扫描关闭不妨碍读取已有进展。尚无条目、明确停用、暂时故障、句柄过期和条目编号无效应有可区分的结果。无法取得进展时仍可按授权阅读话题原文，不能推断未整理轮数。授权与 Workspace 归属检查先于交付，跨域请求不泄露话题是否存在。

## 4. 独立验收与边界

1. 用已有进展，经真实操作入口分别读目录和第 3 条。追加第 14 轮并重启，在新条目写成前，目录仍提示第 14 轮未整理。它写成后再查，第 3 条仍只覆盖第 9～13 轮，沿条目取得的依据和按位置直读一致。纯读取不触发写作、换入或刷新访问。
2. 保留会话压缩时的 A 句柄，让其他会话把 A 换出。用原句柄核对第 3 条及其依据，再读到池外写成的第 4 条，池中成员与顺序保持不变。`topic:current` 确定话题后的读取遵守同一可见规则。另验跨 Workspace 与无权访问。
3. 中期关闭时，核对短期有进展、尚无进展、只读、停用与暂时不可用时的工具结果、前台提示、路由候选和管理页展示。短期可读不代表中期检索、WRITE 和 UPDATE 可用。

本次只交付已有资料。不开历史搜索，不通过读取复活话题，不改变进展生成、停用后的补写、话题路由或原文保存方式。中期检索、主动写入和通用的记忆层开关均在范围外。

## 阻塞问题

没有。
