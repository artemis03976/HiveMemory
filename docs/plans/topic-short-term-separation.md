---
title: 短期记忆的重新接入
status: draft
owner: patchouli
scope: short-term-memory-reintegration
depends_on:
  - docs/plans/topic-system-integration.md
code_paths:
  - src/hivememory/memory_library/topics/
  - src/hivememory/memory_library/short_term/
  - src/hivememory/patchouli/services/perception.py
  - src/hivememory/patchouli/services/topic_maintenance.py
  - src/hivememory/patchouli/services/topic_working_set.py
  - src/hivememory/engines/perception/topic_writer.py
  - src/hivememory/engines/memory_compiler/handlers/topic.py
related_contracts:
  - docs/architecture/short-term-memory.md
  - docs/contracts/mcp.md
last_reviewed: 2026-12-16
---

# 短期记忆的重新接入

## 1. 话题收下了第 13 轮，谁来补进展

评测 A 的进展写到了第 8 轮。用户转去处理 B～F，A 离开了话题池。第 13 轮交回时，工具输出说明两组实验读到了旧缓存，仍需重跑。即使再也没有第 14 轮，下一次接手的人也应该从进展里看出哪两组还没完成，并能沿条目核对第 9～13 轮的原话。

**在已有独立话题时间线的前提下，恢复短期记忆对工作进展的增量整理和回读。** 即使中期生成关闭，短期也能独立完成这项工作。短期停用、写作失败或恢复时，话题继续正常接收。

## 2. 当前为什么会漏掉这项工作

按 2026-12-16 的 `5643340f` 核对。[感知扫描](../../src/hivememory/patchouli/services/perception.py)只遍历未被占用的驻留话题。[进展写作](../../src/hivememory/patchouli/services/topic_maintenance.py)从短期库的完整话题中取材，话题退役后可能无法写回。失败位置跟着[驻留记录](../../src/hivememory/patchouli/services/topic_working_set.py)走，进展又与原文同写在[话题日志](../../src/hivememory/memory_library/short_term/topic_log.py)中。仅凭池内名单，无法找到仍有进展要写的 A。

沿用[短期记忆的进展记录](../architecture/short-term-memory.md)及其增量写法。要解决的是怎样从独立时间线取得新交互、保住[进展及其依据](../ideas/short-term-memory-and-context-compaction.md#2-进展如何接上原文)，并把目录交还读者。

## 3. 由短期记忆维护自己的进度

1. **发现新增材料。** 感知依据[脏数据追踪与时空触发](../ideas/memory-write-side.md#2-脏数据追踪怎样发现候选)找到尚有进展要写的话题。候选做法是分批补读 Workspace 中的新增交互，结合短期自己的覆盖位置登记待办。停顿从最近一轮首次接收算起，积量只计尚未安排的原文。换出、重交、改名和回查都不增加材料或重置计时。
2. **写下一条进展。** 短期根据已有目录与第 9～13 轮原文总结这段工作的变化，在原文目录之外独立保存条目、对应的首末交互标识、末事件序号和覆盖位置。同一话题同时只写一条，写回时核对上一条末端、原文范围与用户处置。写作期间第 14 轮可以追加，本条仍只覆盖到第 13 轮。写失败不推进位置，不在同一末端反复付费重试。
3. **离线后接续。** 恢复已有进展及其与旧原文的对应关系。区分哪些变化已发现、哪些范围已写成。既要补到停用期间收到的交互，也要找回停机前尚未触发或仍在写的工作。核对处置和已有进度，不能因重新启用就把全部历史重新加工。候选方案与取舍见[离线与重启](../ideas/memory-write-side.md#4-离线与重启后怎样接上)。
4. **恢复阅读。** 保留[话题句柄和条目编号](../contracts/mcp.md)。目录显示进展和未整理部分，指定条目按原范围取回交互。Gateway 和管理页可以补充可用的进展。未写过、暂时读不到、无权查看应有不同结果。回读不换入话题，不刷新访问时间。

## 4. 可以独立验证的结果

- 在隔离库中让 A 换出，保持中期生成关闭。分别用停顿与积量触发进展。A 不用回到池中也能补写第 9～13 轮，在两项条件同时满足时只写一条。
- 在原文写成而通知尚未送达、待办已登记、写进展尚未完成时分别中断。重启后不依赖第 14 轮就能接续。让第 14 轮在写作途中到达，验证下一条从它开始。正常扫描无需遍历两千个历史话题的正文。
- 按授权读取新旧条目，核对目录、对应原文和未整理部分。短期离线时话题仍可写，短期恢复或重建话题索引都不改动原文和已写进展。

本次不调整话题的接收、归属、命名、换入换出或原文存储契约。不重新设计进展的含义，不引入轮内事件流或进展滑窗。不承担中期沉淀、主动写入、折叠、生成任务恢复及其交接顺序。

## 阻塞问题

### swapped-topic-handle：普通换出后，已有话题句柄还能否读取

[现有契约](../architecture/short-term-memory.md#61-拉取按句柄读话题)只允许读池内话题。恢复进展写作后，A 可以在池外继续收到原文、写成进展。假如 Agent 在换出前拿到 A 的句柄，换出后再请求目录或第 3 条进展，返回内容还是过期提示，会直接改变使用者能读到的范围。

- **候选 A，持有具体句柄仍可读。** 通过现有操作授权和 Workspace 归属检查，且没有手动退役或丢弃时，允许读取原有目录与条目。压缩前留下的指针仍有效，但池容量不再限制凭已知标识可读的历史范围。
- **候选 B，继续只读池内。** 普通换出也返回过期提示，再次换入后可读。沿用当前可见边界，但另一会话切换工作会让手上仍在用的指针暂时失效，提示也不能假定离池时已经沉淀。

两种做法都不通过读取刷新访问、补入候选或开放历史搜索。`topic:current` 在授权后先按本轮取得真实归属，后续读取遵守同一可见规则，不能借重复确定刷新访问。内部交付与加工按已确认的归属继续，不受这个选择影响。
