---
title: UPDATE 登记的基础版本与“基础已变”的提示
status: todo
owner: patchouli
scope: update-intent-base-version-and-base-changed-hint
code_paths:
  - src/hivememory/core/models/pending.py
  - src/hivememory/patchouli/contracts/memory_intent.py
  - src/hivememory/workspace/capability/actor/memory.py
  - src/hivememory/patchouli/control/memory_generation/queue.py
  - src/hivememory/patchouli/services/memory_generation.py
  - src/hivememory/i18n/memory_compiler.py
  - src/hivememory/engines/memory_compiler/handlers/common.py
related_docs:
  - docs/patchouli/generation.md
  - docs/contracts/error-model.md
  - docs/workspace/read-view-and-write-intents.md
last_reviewed: 2026-12-07
---

# UPDATE 登记的基础版本与“基础已变”的提示

UPDATE 登记时记下的基础版本已经不参与写回判断，却仍是跨子系统意图模型的必填字段；基础变化导致更新失败时，读取句柄给出的原因与实际的失败条件不符。

## 问题与证据（2026-12-07 核对代码）

- **基础版本只作记录**：workspace 的 actor API 登记 UPDATE 时，把读到的基础记忆版本写进 `UpdateFocus.base_version`（[actor 记忆操作](../../src/hivememory/workspace/capability/actor/memory.py)）；Patchouli 公开路由提交的 `MemoryIntent` 要求 update 意图带上它（[意图模型](../../src/hivememory/patchouli/contracts/memory_intent.py)），工作信封读回升级前的记录时还为它补值（[生成队列](../../src/hivememory/patchouli/control/memory_generation/queue.py)）。写回不看它：修订以执行时重读到的版本为底计算编辑集，提交前版本变了就把编辑集重放到当前版本（[`UpdateFocus`](../../src/hivememory/core/models/pending.py) 的说明，以及[记忆生成（重建前）](../archive/legacy-architecture/patchouli/generation.md#34-编辑集修订已有记忆的共同形式)第 3.4 节的基础变化规则）。基础变化的错误详情带的是计算时读到的版本，不是登记时的这一个（[生成服务](../../src/hivememory/patchouli/services/memory_generation.py)）。
- **提示与失败条件不符**：`MemoryUpdateBaseChangedError` 只在模型计算修订期间基础被改到了编辑集引用的原文、编辑集无法重放时出现（[错误模型](../contracts/error-model.md)）；读取句柄时的提示却写“基础记忆在排队期间被修改，这次更新没有写回”（[提示文本](../../src/hivememory/i18n/memory_compiler.py) 的 `resolve_failed_base_changed`，选用它的分支注释也写“在排队期间被修改”，[`handlers/common.py`](../../src/hivememory/engines/memory_compiler/handlers/common.py)）。排队期间的修改现在由执行时重读吸收，不会让更新失败。

## 影响

- `MemoryIntent` 是 workspace 与 Patchouli 之间的公共模型，去掉字段要同步契约文档、工作信封的版本与读回旧记录的升级；保留则要写明它只是登记时的记录。
- agent 读到“排队期间被修改”会以为原样重交就能成功，而实际要重新读取、基于最新内容再提交更新。

## 完成条件

- [ ] 决定 `base_version` 的去留：保留并在模型说明中写明只作记录，或从 `MemoryIntent`、`UpdateFocus` 与工作信封中一并移除。
- [ ] 读取句柄时的提示与分支注释改为与基础变化规则一致：基础在计算修订期间被改到了编辑引用的原文，编辑集无法重放，修订没有写回。
