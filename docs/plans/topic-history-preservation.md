---
title: 话题历史的持续保存
status: draft
owner: patchouli
scope: topic-history-preservation
depends_on:
  - docs/plans/topic-short-term-separation.md
code_paths:
  - src/hivememory/patchouli/services/topic_lifecycle.py
  - src/hivememory/patchouli/runtime/core.py
  - src/hivememory/patchouli/application/interaction_submission_service.py
  - src/hivememory/patchouli/control/interaction_submission.py
  - src/hivememory/workspace/capability/root/interaction.py
  - src/hivememory/workspace/capability/root/topic.py
  - src/hivememory/system/services/import_bus/ingestor.py
  - frontend/src/components/memory/TopicPool.tsx
last_reviewed: 2026-12-14
---

# 话题历史的持续保存

## 1. 背景和问题

日常实例中，有一次提示词评测持续了 64 轮，先后在第 49、57、64 轮沉淀。话题退役以后，沿记忆的来源能找到三份交互快照，分别覆盖第 1～49、1～57、1～64 轮。64 轮原文在三份快照中共出现 170 次，话题写过的五条进展却一条也找不到。要接着做这项评测，想知道试过哪几组提示词、哪次比较改变了判断、最后还有什么没有验证，都得重新翻原文。

另一项工作中，进展在捕获快照前约半小时就已写成，退役后同样找不到目录。**进展写得足够早，也不保证事后查得到。** 如果一次工作完全没有交给中期生成，连回查原文所依赖的交互快照也可能没有。

话题还在池中时也有回查的需要。例如，连接器交来一轮交互，后端已经写入，但确认没有送达。后端重启后，连接器把这一轮重新送来。如果查不到上次写入的结果，系统可能再次路由、再写一轮。

前一种回查从话题出发，问“这项工作收到了哪些交互、整理到了哪里”。后一种从一轮交互出发，问“这一轮是否收过、当时归到了哪个话题”。**交互与话题的归属关系要能从两个方向查到，即使话题已经退役，或提交队列已经清理了这次任务。**

## 2. 目标与非目标

**退役或丢弃以后，Patchouli 仍能按话题查回全部原文和已写成的进展。队列记录过期或后端重启以后，重发仍能查回首次归属。** 保存不以产生中期记忆为条件，回查也不使话题重新参与路由。

本计划以原始交互与短期进展已分文件保存、存量话题已迁移为前提。只调整离池后的保留、启动恢复和提交查重，沿用各自的存储职责、文件格式、追加和读回方式。

本次不改变生成任务与 `InteractionArtifact` 的取材和保存方式，不消除三份快照中的重复原文。不增加前台历史检索，不改进展与沉淀的交接顺序、主动写入时机或生成任务的恢复。话题拆分与改派、显式擦除和受损轮次隔离均不在范围内。

## 3. 当前状态与缺口

按 2026-12-14 的 `92794acb` 核对。两次回查各有一处缺口。原文和进展分文件保存以后，仍需分别解决这两个问题。

### 3.1 记录保存到最后一次沉淀收尾

[退役](../../src/hivememory/patchouli/services/topic_lifecycle.py)时，还有沉淀没完成才留下话题日志，完成后就删除。用户主动丢弃时直接删除。[启动读回](../../src/hivememory/memory_library/short_term/store.py)遇到已经完成沉淀的退役话题，也会清理日志。这套规则让最后一次生成可以继续取材，保留期限也就止于这次生成。

[生成协调器](../../src/hivememory/patchouli/control/memory_generation/coordinator.py)把进展交给生成请求，但[交互快照](../patchouli/artifacts.md#21-interactionartifact)保存的是当次捕获的交互与折叠等资料，没有进展目录。第 64 轮的快照能留下全部原文，不能替代那五条进展。只延后沉淀、等进展写完，仍会在退役收尾时丢掉目录。

### 3.2 能续接上一轮，不一定能识别同一轮重发

[为下一轮路由](../../src/hivememory/workspace/capability/root/passive_routing.py)时，可以按上一轮的交互标识查话题，尚存日志中的归属能在重启后重建。但[提交同一轮之前](../../src/hivememory/workspace/capability/root/interaction.py)，[进度查询](../../src/hivememory/patchouli/application/interaction_submission_service.py)只查提交队列。两条路径能看到的资料不同。

| 已经写成的一轮再次送达时 | [当前导入结果](../system/import-bus.md#44-进度查询与重发) |
|---|---|
| 队列还保留成功结果 | 返回 `duplicate` 和实际话题 |
| 工作结果已裁剪，只剩队列旁路索引 | 进度为 `unknown`，返回 `duplicate`，没有话题标识 |
| 两者都已裁剪，或重启后队列为空 | 查不到此前的提交，可能重新路由并再次写入 |

延长队列保留窗口只能推迟问题出现。即使所有原文都在，查重时仍须实际核对它们。

## 4. 目标设计

### 4.1 离池结束日常维护，保留工作经过

有交互的话题离池时记下原因，释放驻留和用完的工作状态。全量保留原文、已写成的进展和折叠、已有记忆与来源。时间、话题池容量、生成失败、取消或没有产出都不触发原文清理。

| 离池原因 | 尚未交接的交互 | 已接纳的生成 | 重启后 |
|---|---|---|---|
| 正常退役 | 按[退役规则](../architecture/short-term-memory.md#46-退役与删除)交接最后一批，已覆盖的范围不重复派发 | 按原范围完成，照常记录结果 | 只有仍需最后一次沉淀的退役话题进入收尾 |
| 用户主动丢弃 | 停止发起整理和沉淀，不再主动召回 | 可按原范围完成，结果不再写回已丢弃话题 | 不恢复日常维护，不补做沉淀 |

例如，已接收 15 轮，前 8 轮已沉淀，覆盖到第 12 轮的任务已接纳。此时丢弃，历史仍有 15 轮。原任务可以完成，第 13～15 轮不能因丢弃、回查或重启被送去生成。[丢弃确认](../../frontend/src/components/memory/TopicPool.tsx)应说明保留哪些资料、哪些工作仍会继续。已生成记忆的展示见[独立 Todo](../todo/topic-discard-shows-generated-memories.md)。

从未接收交互的空话题离池时可直接清理，已经发生的主动写入不撤销。回查只在 Patchouli 内核对已知话题，仍要校验 Workspace 归属，不扩大[前台句柄](../architecture/short-term-memory.md#61-拉取按句柄读话题)的读取范围。

### 4.2 用已接收的交互核对首次归属

Workspace 在 root API 入口授权后、路由前查询。Patchouli 按[交互标识](../system/import-bus.md#43-交互标识与串行)核对首次归属，覆盖活跃、正常退役和主动丢弃的话题。跨 Workspace 的同名交互仍须拒绝，不能返回话题标识。

- **已经写成**，沿用首次结果。导入返回 `duplicate` 和首次话题，不再路由、建话题、追加或刷新驻留。同一标识重发时不按新内容补写，不同标识即使正文相同也分别保留。
- **仍在应用**，继续等待原工作，等待后再核对写入结果。两个并发提交只能写成一轮。
- **从未接纳，或前次已结束且确认没有写成**，允许提交。仅有队列的过期记录不能证明写入成功。查重依据暂时不可读时返回可重试的存储错误。

候选做法是在启动接收前，从保留的交互记录重建交互标识到首次话题的索引。只为活跃话题和必要的退役收尾恢复工作状态，无须把历年话题的正文全部留在内存里。

## 5. 验收标准

1. **从旧话题查工作经过。** 按第 1 节的样本分别在第 49、57、64 轮沉淀。退役并重启后，凭话题标识能核对 64 轮原文、五条进展和各自覆盖的范围。让最后一条进展在末次沉淀后、离池前写成，再让相同的交互完全不交给中期生成，两种情况下均能查回。
2. **从重发查首次归属。** 用[同一外部轮次](../../tests/integration/system/test_import_bus_submission.py)模拟确认丢失，覆盖第 3.2 节的三种情况。即使重新路由会选另一个话题，仍返回首次话题，原文只有一轮。原话题已离池时也不会重新成为候选。
3. **保留与继续处理分开验收。** 按第 4.1 节的 15 轮例子丢弃并重启，既要能查到最后三轮，也要确认它们没有被交给生成。

以上用已有资料直接验证，不再迁移或重写原文与进展，不改写[旧快照与校验值](../patchouli/artifacts.md#4-存储与完整性)，不从快照推测已经丢失的进展。

## 阻塞问题

没有。
