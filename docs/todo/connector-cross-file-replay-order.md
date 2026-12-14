---
title: 连接器补发同一会话的多份记录时发生乱序
status: todo
owner: system
scope: connector-cross-file-replay-order
code_paths:
  - integrations/hivememory/connector/codex/hooks.py
  - integrations/hivememory/connector/codex/reader.py
  - integrations/hivememory/connector/core/state.py
  - integrations/hivememory/connector/core/sync.py
  - integrations/hivememory/connector/__main__.py
  - integrations/hivememory/connector/claude_code/hooks.py
  - integrations/hivememory/node/dsh/sync.js
  - integrations/hivememory/node/pi/sync.js
last_reviewed: 2026-12-13
---

# 连接器补发同一会话的多份记录时发生乱序

## 现象与影响

2026-12-13 在日常实例核对到，同一 Codex 线程分布在按时间先后产生的三份会话记录中。后端恢复后，第三份先在 11:33 续传，第二份和第一份分别于 13:49:16 和 13:49:26 开始补发。已结束的 25 轮均有确认和对应快照，包含中断与重新发起的不同轮次。

其中一个话题先收到第 2～12 条消息，再收到第 1 条和一轮中断的第 2 条。生成的进展把最初的要求写成最后再次提出的要求。即使原文最终全部到齐，已经生成的进展也可能误述决定的先后。

## 影响范围与追踪入口

- **Codex 已复现。** [读取器](../../integrations/hivememory/connector/codex/reader.py)按线程确定外部会话，[游标和同步锁](../../integrations/hivememory/connector/core/state.py)却按记录文件路径区分。[当前文件同步](../../integrations/hivememory/connector/codex/hooks.py)可以越过旧文件的积压，[全量补发](../../integrations/hivememory/connector/__main__.py)又按路径散列生成的状态文件名依次处理。只改全量扫描顺序仍会遗漏前一种情况。[Import Bus](../system/import-bus.md#43-交互标识与串行)按到达顺序串行处理，不能从中还原原始顺序。
- **其他入口待核对。** [Claude Code](../../integrations/hivememory/connector/claude_code/hooks.py)共用 Python 同步逻辑，需要确认同一外部会话能否跨记录文件。[DeepSeek Harness](../../integrations/hivememory/node/dsh/sync.js)按会话记录轮次进度，[pi](../../integrations/hivememory/node/pi/sync.js)按会话保存待提交轮次与文件路径。分别核对恢复或切换文件时是否可能跳过积压，不能据 Codex 的现象断定其他入口也有同一缺陷。

## 完成条件

- [ ] 用同一外部会话的多份记录复现离线积压，覆盖当前文件先被唤醒、全量扫描与局部同步交错。后端接收的轮次遵循可确定的原始先后，不能按路径散列或唤醒顺序排列。
- [ ] 旧轮次遇到可重试失败时，后续轮次不能越过它。恢复后保持轮次身份和确认进度，中断后重新发起的轮次不按相似正文合并。其他会话仍能独立同步。
- [ ] 在[同步测试](../../tests/unit/connectors/test_sync.py)和[Codex hook 测试](../../tests/unit/connectors/test_codex_hooks.py)核对实际提交次序。对其余入口记录复现结果或不适用的依据，按已确认的影响范围修正并验证。
