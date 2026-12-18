---
title: 短期记忆的读取与交付
status: draft
owner: patchouli
scope: short-term-memory-reading
depends_on:
  - docs/plans/short-term-memory-store-and-runtime.md
code_paths:
  - src/hivememory/patchouli/application/topic_management_service.py
  - src/hivememory/patchouli/contracts/public_routes.py
  - src/hivememory/workspace/capability/actor/memory.py
  - src/hivememory/workspace/capability/backing.py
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
last_reviewed: 2026-12-17
---

# 短期记忆的读取与交付

## 1. 接手评测时，怎样从进展找到依据

会话压缩后，Agent 手里只剩评测 A 的话题句柄。进展目录的第 3 条说两组实验读到了旧缓存，需要重跑。Agent 想先看还有哪些工作没做，再核实第 3 条依据的工具输出。此时话题已有第 14 轮，第 3 条写成时只覆盖第 9～13 轮。

**在已有独立保存的进展和可定位的原文范围的前提下，让获准的读者能取回目录、未整理的部分和指定条目的依据。** 即使中期检索与生成关闭，仍能通过话题句柄接续工作。

## 2. 现有入口为什么读不到

按 2026-12-17 的开发分支提交 `58bcd0ad` 核对。[Gateway](../../src/hivememory/gateway/context.py) 读取选中话题时指定最近轮数，[话题管理服务](../../src/hivememory/patchouli/application/topic_management_service.py) 交回元信息和最近的原文。[Workspace](../../src/hivememory/workspace/capability/backing.py) 仍按旧签名请求完整的 `TopicData`，缺少最近轮数参数。[句柄解析](../../src/hivememory/workspace/resolution/memory.py)要求其中有进展目录，[MemoryCompiler](../../src/hivememory/engines/memory_compiler/handlers/topic.py)还从其中的全部交互切出条目原文。补一个最近轮数只能读到滚动变化的末尾，无法定位第 3 条的固定范围。

开发分支的[存储可用性](../patchouli/README.md#43-开发线上装配的能力)固定回答不可用。短期可读时，操作入口和提示词要能说明哪些资料可取，避免一并宣告中期检索、WRITE 和 UPDATE 可用。

## 3. 交给不同读者的内容

- **Agent 读目录。** 沿用 [MCP 话题句柄](../contracts/mcp.md#31-读话题句柄)与 MTP READ 的授权和编号规则。`topic:<id>` 给出进展目录、条目句柄和尚未整理部分的提示。获准读取 `topic:current` 时，先按本轮确定真实归属。确定归属与随后读取各自遵守访问规则。
- **Agent 核对条目。** `topic:<id>#<n>` 返回该条全文及其覆盖的原文，沿用[原文展示范围与截断规则](../architecture/short-term-memory.md#62-读到什么)。按条目记录的边界取材，保留历史资料提示。无须把话题全部原文装回短期库或交给编译器。
- **Gateway 与管理页。** 在已有话题候选、近期上下文和[话题快照](../../src/hivememory/server/models/topic.py)上补充各自需要的进展与未整理部分。短期不可用时仍可使用原有话题信息，候选范围和话题池顺序不受影响。
- **不可用与访问限制。** 短期已启用但尚无条目、明确停用、暂时故障、句柄过期和条目编号无效应有可区分的结果。授权与 Workspace 归属检查先于资料交付，跨域请求不泄露话题是否存在。不能把不可用显示为已经整理完，也不能把普通换出说成已经沉淀。

## 4. 独立验收与边界

1. 用已有进展，经真实操作入口分别读目录和第 3 条。追加第 14 轮并重启后，目录仍显示未整理的第 14 轮，第 3 条只引用第 9～13 轮。纯读取不触发写作、换入或刷新访问。核对 Workspace 的实际调用与公开读取契约一致，参数和返回类型均通过静态检查。
2. 分别核对池内、普通换出、跨 Workspace 和无权访问。验证压缩指针与 `topic:current` 的后续读取遵守同一可见规则。
3. 中期关闭时，核对短期有进展、尚无进展、停用与暂时不可用时的工具结果、前台提示、路由候选和管理页展示。

本次只交付已有资料。不开历史搜索，不通过读取复活话题，不改变进展生成、停用后的补写、话题路由或原文保存方式。中期检索、主动写入和通用的记忆层开关均在范围外。

## 阻塞问题

### swapped-topic-handle：普通换出后，已有话题句柄还能否读取

[现有契约](../architecture/short-term-memory.md#61-拉取按句柄读话题)只允许读池内话题。A 可以在池外继续收到原文、写成进展。假如 Agent 在换出前拿到 A 的句柄，换出后再请求目录或第 3 条进展，返回内容还是过期提示，会直接改变使用者能读到的范围。

- **候选 A，持有具体句柄仍可读。** 通过现有操作授权和 Workspace 归属检查，且没有手动退役或丢弃时，允许读取原有目录与条目。压缩前留下的指针仍有效，但池容量不再限制凭已知标识可读的历史范围。
- **候选 B，继续只读池内。** 普通换出也返回过期提示，再次换入后可读。沿用当前可见边界，但另一会话切换工作会让手上仍在用的指针暂时失效。

两种做法都不开放已手动退役或丢弃的话题。重复确定归属不刷新访问。后台按已确认归属交付原文和加工进展，不受前台可见范围影响。
