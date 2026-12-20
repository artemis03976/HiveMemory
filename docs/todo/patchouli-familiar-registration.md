---
title: 使魔统一在 _register_services 注册
status: todo
owner: patchouli
scope: patchouli-familiar-registration
code_paths:
  - src/hivememory/patchouli/runtime/core.py
  - src/hivememory/patchouli/runtime/route_bindings.py
  - src/hivememory/patchouli/system.py
  - tests/unit/patchouli/runtime/test_core.py
related_docs:
  - docs/patchouli/README.md
last_reviewed: 2026-12-19
---

# 使魔统一在 _register_services 注册

## 问题与证据

[Patchouli 运行时](../../src/hivememory/patchouli/runtime/core.py)以 `_register_services` 注册使魔：注册结果放进 `_PatchouliServices`，再经属性取用。现在使魔分在两个装配点：

- 话题使魔、感知使魔与短期使魔在构造函数里直接构造为实例属性（`topics`、`perception`、`short_term`），生产中都会构造。
- 检索、记忆生成与生命周期使魔，以及记忆生成的协调器与任务控制器，在 `_register_services` 中注册。它依赖 `_init_infrastructure` 建立的书库与 `_build_engines` 构建的引擎；开发线不装配中期记忆，这三步都不调用，`_register_services` 在生产中从不执行，只有 `test_core` 的夹具 patch 它。
- 同样在生产中不调用的还有 `build_memory_route_bindings`、`PatchouliSystem.register_maintenance_tasks` 与 `PatchouliRuntime.start_memory_generation_queue`。
- 引擎一侧有同样的分裂：话题写作者由 `_build_topic_writer` 构造，感知引擎在 `_build_perception` 里构造，都不在 `_build_engines` 中。

## 影响范围

- 读 `_PatchouliServices` 看不到生产中实际构造的三个使魔，使魔清单分在两处；新增使魔时没有唯一的放置位置，后加的使魔容易沿用相邻的直接构造。
- 不能只把三个构造挪进 `_register_services`：调用它会执行中期使魔的注册，因为没有书库与引擎而失败。

## 完成条件

dev 分支合并之后，与中期记忆的装配一起收敛：

- 所有使魔都在 `_register_services` 注册，构造函数不再直接构造使魔；`topics`、`perception`、`short_term` 与其他使魔一样经属性从 `_services` 取用，调用方不变。
- 中期使魔的注册，以及 `_init_infrastructure`、`_build_engines` 中的中期部分，按合并时中期记忆的装配接回装配链，或删除不再使用的部分。
- 引擎一侧一并核对：话题写作者与感知引擎是否也在 `_build_engines` 构建、再注入使魔。
- `test_core` 的夹具不再 patch 不调用的装配步骤，也不整体覆盖 `_services`。

## 追踪

- [Patchouli](../patchouli/README.md#43-开发线上装配的能力)第 4.3 节（开发线上装配的能力）与第 6 节（代码入口）
