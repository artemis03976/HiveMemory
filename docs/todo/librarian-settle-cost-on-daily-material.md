---
title: 馆长沉淀在日常材料上的花费
status: todo
owner: patchouli
scope: librarian-settle-cost-baseline
code_paths:
  - src/hivememory/engines/generation/librarian.py
  - configs/config.yaml
related_docs:
  - docs/patchouli/generation.md
  - docs/archive/plans/v0.8.1-release-closeout-audit.md
last_reviewed: 2026-12-07
---

# 馆长沉淀在日常材料上的花费

馆长沉淀一次要调用多次模型，花费只在对照试验里量过，没有在日常的沉淀材料上量过；选不选馆长作为沉淀方式，缺少这个依据。

## 问题与证据（2026-12-07 核对代码）

- **花费的来源**：馆长是一个工具循环，每次请求都带上整段对话，读回的原文与工具结果留在对话里，下一次请求重发（[记忆生成](../patchouli/generation.md#馆长)第 3.1 节“馆长”）；一次沉淀最多 50 步（`patchouli.generation.librarian.max_steps`，[随附配置](../../configs/config.yaml)）。仓库默认的沉淀方式是一次性生成（`settle_mode: one_shot`），配置的说明写明馆长“模型调用次数是数倍”。
- **只量过试验**：v0.8.1 按目录读取原文的对照试验中，馆长的花费比对照高 29%～60%，日常材料下的花费没有量过（[v0.8.1 收尾审计](../archive/plans/v0.8.1-release-closeout-audit.md#4-未纳入-v081-的事项)第 4 节，归档的历史记录）。
- **数据已经在日志里**：每次馆长沉淀结束时，日志 `馆长结算结束` 记下结束方式（写完或步数用完）、步数、请求数、暂存的条数、`total_tokens`、`prompt_tokens`、`cached_prompt_tokens`、各工具的调用次数与修订条数（[馆长](../../src/hivememory/engines/generation/librarian.py)）；还没有人按实例统计过。

## 影响

沉淀方式是用户选项；不知道馆长在真实材料上一次沉淀要多少请求与 token、前缀缓存命中多少，就无法判断默认值该不该换，也无法判断读回原文留在对话里的代价是否需要处理。

## 完成条件

- [ ] 从使用馆长的实例日志中统计一段时间内每次馆长沉淀的请求数、步数、输入与缓存命中的 token、因步数用完而结束的比例，按模型的缓存计价换算费用，以账单为准核对，结果写进本 Todo 作为基线。
- [ ] 按基线判断是否需要处理花费；需要时另立计划或 Todo。
