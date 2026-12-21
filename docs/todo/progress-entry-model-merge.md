---
title: 中期生成重新接入时合并两种进展模型
status: todo
owner: patchouli
scope: progress-entry-model-merge
code_paths:
  - src/hivememory/core/models/topic.py
  - src/hivememory/patchouli/control/memory_generation/
  - src/hivememory/engines/generation/
  - src/hivememory/engines/memory_compiler/handlers/topic.py
  - src/hivememory/prompts/transcript/generation.py
  - src/hivememory/server/models/topic.py
related_docs:
  - docs/architecture/short-term-memory.md
  - docs/patchouli/memory-library.md
last_reviewed: 2026-12-20
---

# 中期生成重新接入时合并两种进展模型

## 问题与证据

短期记忆的进展现在以 `ProgressEntry` 保存在独立的短期库：按 Workspace、话题与编号定位，记着覆盖的首末位置、首末两轮的交互标识与末轮最后一个事件的原始序号（[MemoryLibrary](../patchouli/memory-library.md#11-短期进展条目)第 1.1 节）。

上一个基线的话题读取值 `TopicData` 仍带着另一种进展 `TopicProgressEntry`：按交互前缀长度（`covered_until`）与轮次标识定位。它已经没有写入方，只剩保留、不装配的中期生成（沉淀请求的进展记录、馆长的目录）、生成的提示词与服务端的话题模型在用。读话题句柄已经重新接入，交付的是原文历史，不读任何一种进展。同一个概念有两种模型（[短期记忆](../architecture/short-term-memory.md#9-已知限制)第 9 节）。

## 影响范围

读者要分辨两种进展。中期生成重新接入时，如果读的仍是 `TopicProgressEntry`，就读不到短期库中按范围写成的进展。

## 完成条件

- 中期生成重新接入时改读 `ProgressEntry`，或明确它不需要进展；
- 删除 `TopicProgressEntry` 与 `TopicData` 上相应的字段与校验，同步更新依赖它的提示词、服务端模型与测试。

## 追踪

- [短期记忆](../architecture/short-term-memory.md#9-已知限制)第 9 节
- [MemoryLibrary](../patchouli/memory-library.md#11-短期进展条目)第 1.1 节
