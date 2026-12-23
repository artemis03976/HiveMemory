---
title: HiveMemorySystem 启动失败时的收尾
status: todo
owner: system
scope: system-startup-failure-cleanup
code_paths:
  - src/hivememory/system/system.py
  - tests/unit/system/test_hivememory_system.py
  - tests/unit/system/test_lifecycle.py
related_docs:
  - docs/system/composition.md
last_reviewed: 2026-12-23
---

# HiveMemorySystem 启动失败时的收尾

## 问题与证据

假设 Gateway 和 Patchouli 已经启动，Alice 启动失败。此时 Gateway 的路由已经挂载，整个实例却没有就绪。调用方即使随后执行 `HiveMemorySystem.stop()`，这些子系统也收不到停止请求。

[`HiveMemorySystem.start()`](../../src/hivememory/system/system.py) 在 Gateway、Patchouli、Alice 和调度器全部启动后才将 `_started` 设为真。中途异常时只记录失败步骤并重新抛出，取消也会直接传出。`stop()` 看到 `_started` 为假，在关闭部分共享设施后便返回，跳过三个子系统。它无法区分从未开始启动和已经启动了一部分。

在 `e2ed4d23` 上复用[门面测试夹具](../../tests/unit/system/test_hivememory_system.py)，保留真实的顶层启停流程，以子系统替身分别让 Alice 启动抛出异常、等待期间取消启动任务。两次都已进入三个子系统的 `start()`，启动退出后以及额外调用一次顶层 `stop()` 后，三个子系统的 `stop()` 调用次数均为零。该复现只核对停止请求的派发，三个子系统都是替身。

## 影响范围

启动任一步骤抛出异常或被取消时，先前已启动的子系统和当前启动到一半的组件都可能遗留路由、线程或连接。即使每个子系统都能收好自身启动失败时的资源，已经成功启动的子系统也无法自行得知后续步骤失败。

## 完成条件

- 顶层启动因异常或取消退出前，按依赖逆序停止已进入启动的组件，包括失败步骤中可能已取得资源的组件。无需调用方再执行一次 `stop()`。从未进入启动的组件不记为已停止。
- 收尾中的单步错误不阻断其余清理，原始异常或取消仍可辨认。普通启动失败的生命周期事件仍准确报告已完成的步骤和失败位置，实例不发布就绪事件。
- 核对 Alice 启动失败、启动中途取消及调度器启动失败后没有遗留运行中的下属组件。保持从未启动就停止、正常停机时等待在途工作及重复停止的既有行为。按实际结果更新系统组合文档。

## 追踪

- [系统组合的启动顺序](../system/composition.md#2-启动顺序)与[停止顺序](../system/composition.md#3-停止顺序)
- [门面启动失败事件](../../tests/unit/system/test_hivememory_system.py)与[启停及在途交互收尾](../../tests/unit/system/test_lifecycle.py)
