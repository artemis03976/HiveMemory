---
title: 单个话题的进展冲突阻塞同一 Workspace 的规划
status: todo
owner: patchouli
scope: progress-conflict-and-workspace-planning
code_paths:
  - src/hivememory/patchouli/services/perception.py
  - tests/integration/patchouli/test_perception.py
last_reviewed: 2027-01-01
---

# 单个话题的进展冲突阻塞同一 Workspace 的规划

## 问题与影响

[首次规划](../../src/hivememory/patchouli/services/perception.py)发现 A 的进展覆盖到 3、时间线只有 2 轮时，按约定报告 `progress_timeline_mismatch`。若 A 的原文完整可读，话题库不会将其停用。同一 Workspace 的 B 即使已满足触发条件，也无法从这次规划得到任务。在 `2e73c4ce` 用受控的末位与已安排位置重试两次，B 读取次数均为零。把 A 末位恢复到 3 后，B 随即可规划。

这不同于[检查时发现原文损坏](../patchouli/perception.md)后停用该题，也不同于生成队列只暂停一题。当前规划按 Workspace 整体报错，其他 Workspace 仍可运行。

## 完成条件

用[两题的连续检查](../../tests/integration/patchouli/test_perception.py)核对隔离范围与恢复方式。若允许 B 单独推进，A 的冲突仍须可见，修复后不漏交 A、不重交 B。若保留整组失败，须能定位阻塞话题并核实恢复路径。两种情况都不能截短已写进展或补造原文。
