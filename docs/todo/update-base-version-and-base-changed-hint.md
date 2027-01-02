---
title: UPDATE 登记的基础版本与“基础已变”的提示
status: todo
owner: patchouli
scope: update-intent-base-version-and-base-changed-hint
code_paths:
  - src/hivememory/core/models/pending.py
  - src/hivememory/workspace/capability/actor/memory.py
  - src/hivememory/i18n/memory_compiler.py
  - src/hivememory/engines/memory_compiler/handlers/common.py
related_docs:
  - docs/archive/legacy-architecture/patchouli/generation.md
  - docs/ideas/memory-write-side.md
  - docs/contracts/error-model.md
  - docs/workspace/read-view-and-write-intents.md
last_reviewed: 2027-01-01
---

# UPDATE 登记的基础版本与“基础已变”的提示

重建前，UPDATE 登记时记下的基础版本是跨子系统意图模型的必填字段，写回时却按执行阶段读到的版本判断。基础变化导致更新失败时，读取句柄给出的原因与实际的失败条件不符。重建分支保留了 [`UpdateFocus.base_version`](../../src/hivememory/core/models/pending.py) 和相关提示，旧的 `MemoryIntent`、中期队列与提交服务已移除。

## 问题与证据（2026-12-07 核对代码）

- **登记、计算和提交的版本可能不同。** 旧 `MemoryIntent` 要求 UPDATE 带登记时的版本，队列读回旧记录时还会补值。修订以执行时取得的版本为底计算编辑集，提交前若底稿有变化就尝试重放。错误详情给出计算时读到的版本。见[编辑集与基础变化（重建前）](../archive/legacy-architecture/patchouli/generation.md#34-编辑集修订已有记忆的共同形式)和 `2484e52a` 的 `patchouli/contracts/memory_intent.py`、`patchouli/control/memory_generation/queue.py`、`patchouli/services/memory_generation.py`。
- **提示与失败条件不符**：`MemoryUpdateBaseChangedError` 只在模型计算修订期间基础被改到了编辑集引用的原文、编辑集无法重放时出现（[错误模型](../contracts/error-model.md)）；读取句柄时的提示却写“基础记忆在排队期间被修改，这次更新没有写回”（[提示文本](../../src/hivememory/i18n/memory_compiler.py) 的 `resolve_failed_base_changed`，选用它的分支注释也写“在排队期间被修改”，[`handlers/common.py`](../../src/hivememory/engines/memory_compiler/handlers/common.py)）。当时排队期间的修改由执行时重读吸收，不会让更新失败。

## 影响

- 恢复[主动更新](../ideas/memory-write-side.md#22-不同委托怎样使用同一份资料候选)时，先核对登记版本能回答什么，再检查是否有跨边界的消费者和需要兼容的旧记录。
- agent 读到“排队期间被修改”会以为原样重交就能成功，而实际要重新读取、基于最新内容再提交更新。

## 完成条件

- [ ] 决定 `base_version` 的去留。保留时写明用途，移除时一并核对意图登记、交接与既有记录。
- [ ] 分别检验排队时变化、计算时变化但能重放、提交前无法重放的情形。读取句柄时的提示和分支注释与最终失败条件一致。
