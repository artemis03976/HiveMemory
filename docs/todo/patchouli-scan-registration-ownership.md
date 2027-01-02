---
title: 周期检查被同名替换后的注销归属
status: todo
owner: patchouli
scope: scan-registration-ownership-on-shutdown
code_paths:
  - src/hivememory/patchouli/system.py
  - src/hivememory/components/scheduler/async_scheduler.py
  - tests/unit/patchouli/test_system.py
last_reviewed: 2027-01-01
---

# 周期检查被同名替换后的注销归属

## 问题与影响

[Patchouli](../../src/hivememory/patchouli/system.py) 启动前检查任务键是否空闲，停止时按键注销。[调度器](../../src/hivememory/components/scheduler/async_scheduler.py)允许同名替换。在 `2e73c4ce` 的隔离实例启动后，用同一键 `patchouli.perception_scan` 登记间隔 71 秒的另一回调，停止实例后替代登记也被移除。其他键仍在。尚未发现当前宿主主动替换该键的调用路径。

## 完成条件

核对[启动失败、重复启停](../../tests/unit/patchouli/test_system.py)与运行期间同名替换三种情形。借用调度器的实例只撤销自己仍持有的登记。若选择在替换时拒绝，需要核对现有调用方与错误行为。
