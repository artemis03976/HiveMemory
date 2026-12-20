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
- **Gateway 与管理页。** 在已有话题候选、近期上下文和[话题快照](../../src/hivememory/server/models/topic.py)上补充各自需要的进展与未整理部分。短期不可用时仍可使用原有话题信息，候选范围和话题池顺序不受影响。
- **可读性与访问限制。** 短期库已打开时，写作者不可用或感知扫描关闭不妨碍读取已有进展。尚无条目、明确停用、暂时故障、句柄过期和条目编号无效应有可区分的结果。无法取得进展时仍可按授权阅读话题原文，不能推断未整理轮数。授权与 Workspace 归属检查先于交付，跨域请求不泄露话题是否存在。

## 4. 独立验收与边界

1. 用已有进展，经真实操作入口分别读目录和第 3 条。追加第 14 轮并重启，在新条目写成前，目录仍提示第 14 轮未整理。它写成后再查，第 3 条仍只覆盖第 9～13 轮，沿条目取得的依据和按位置直读一致。纯读取不触发写作、换入或刷新访问。
2. 分别核对池内、普通换出、跨 Workspace 和无权访问。验证压缩指针与 `topic:current` 的后续读取遵守同一可见规则。
3. 中期关闭时，核对短期有进展、尚无进展、只读、停用与暂时不可用时的工具结果、前台提示、路由候选和管理页展示。短期可读不代表中期检索、WRITE 和 UPDATE 可用。

本次只交付已有资料。不开历史搜索，不通过读取复活话题，不改变进展生成、停用后的补写、话题路由或原文保存方式。中期检索、主动写入和通用的记忆层开关均在范围外。

## 阻塞问题

### swapped-topic-handle：普通换出后，已有话题句柄还能否读取

[上一个基线的句柄契约](../architecture/short-term-memory.md#61-拉取按句柄读话题)只允许读池内话题。A 可以在池外继续收到原文、写成进展。假如 Agent 在换出前拿到 A 的句柄，换出后再请求话题概况、指定轮次原文或第 3 条进展，返回内容还是过期提示，会直接改变使用者能读到的范围。

- **候选 A，持有具体句柄仍可读。** 通过现有操作授权和 Workspace 归属检查，且没有手动退役或丢弃时，允许读取话题原文与已有进展。压缩前留下的指针仍有效，但池容量不再限制凭已知标识可读的历史范围。
- **候选 B，继续只读池内。** 普通换出也返回过期提示，再次换入后可读。沿用当前可见边界，但另一会话切换工作会让手上仍在用的指针暂时失效。

两种做法都不开放已手动退役或丢弃的话题。重复确定归属不刷新访问。后台按已确认归属交付原文和加工进展，不受前台可见范围影响。
