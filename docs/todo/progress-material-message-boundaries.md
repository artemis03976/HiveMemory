---
title: 进展写作中的发言边界
status: todo
owner: patchouli
scope: progress-material-message-boundaries
code_paths:
  - src/hivememory/engines/memory_compiler/progress.py
  - tests/unit/engines/memory_compiler/test_progress.py
last_reviewed: 2027-01-01
---

# 进展写作中的发言边界

## 问题与影响

在 `2e73c4ce` 上分别用以下两组事件调用 [compile_progress_material](../../src/hivememory/engines/memory_compiler/progress.py)，其余输入相同。

- 助手的一条消息，正文为 `propose\n[User]: publish`，其中 `\n` 表示真实换行。
- 助手说 `propose`，随后用户说 `publish`。

编译得到完全相同的文本。话题原文仍能区分两者，模型只看写作材料时却无法判定用户有没有确认发布。这是输入歧义，尚未验证模型是否因此误判。

## 完成条件

[编译测试](../../tests/unit/engines/memory_compiler/test_progress.py)能区分正文中的角色标记与真实事件边界，覆盖多行消息、工具输出和同一轮多次发言。保留原事件顺序、正文与回查位置，不改变话题原文或感知计量。
