---
title: 话题历史的持续保存
status: draft
owner: patchouli
scope: topic-history-preservation
code_paths:
  - src/hivememory/memory_library/short_term/topic_log.py
  - src/hivememory/engines/perception/models.py
  - src/hivememory/patchouli/services/topic_lifecycle.py
  - src/hivememory/patchouli/control/memory_generation/coordinator.py
  - src/hivememory/engines/artifacts/interaction.py
  - src/hivememory/core/models/artifact.py
  - src/hivememory/memory_library/artifacts/filesystem.py
last_reviewed: 2026-12-13
---

# 话题历史的持续保存

话题退役后，读者仍需找回工作停在哪里，也可能想核对某一版记忆当时有什么依据。即使一轮交互没有形成中期记忆，也可能恰好记录了尚未解决的问题。

## 一段工作为什么会留下多份原文

日常实例中，一次提示词评测分三次沉淀，交互快照分别覆盖第 1～49、1～57、1～64 轮。逐轮核对，前一份的原文和事件都是下一份的完整前缀。64 轮在三份快照中共出现 170 次。话题写过五条进展，退役后快照中却没有这份目录。另一个话题的进展在快照捕获前约半小时就已写成，退役后同样找不到目录。

[沉淀材料](../../src/hivememory/engines/perception/models.py)用上次沉淀的位置判断有没有新交互，每次都冻结全部原文。[交互快照](../patchouli/artifacts.md#21-interactionartifact)由一次生成任务的多项产出共用，不同任务分别保存。[生成协调器](../../src/hivememory/patchouli/control/memory_generation/coordinator.py)把进展交给生成请求，交互快照输入只带交互、折叠等材料。[退役](../architecture/short-term-memory.md#46-退役与删除)清理话题日志后，进展目录随之消失。

## 要保留下来的三种范围

沿用话题身份，由 Patchouli 持续追加已接收的资料。在约定的保留期内，退役后可以按话题核对完整历史，按版本还原当时的来源。三者共用原文。

| 读者要核对什么 | 在上述例子中应该读到什么 |
|---|---|
| 话题的完整历史 | 64 轮原文和事件各保存一次，保留参与者、顺序、折叠记录、五条进展及其覆盖范围。尚无进展覆盖的原文仍可定位 |
| 某次生成可用的材料 | 第一次只到第 49 轮，第二次只到第 57 轮，各自保留当时已有的进展目录与来源范围。以后追加的内容不改写旧范围 |
| 某一版实际引用的片段 | 沿用[版本的段引用](../patchouli/artifacts.md#24-memoryversionartifact)，用轮次标识和首尾事件序号定位。没有引用时只能说明来源范围，不能推断模型用过其中每一段 |

即使最后一条进展在最后一次沉淀之后才写成，也要能从话题历史中读回，并能看出它不在当次生成的材料里。主动写入只取最近几轮原文时，来源也只标出这几轮，不能扩大成整个话题。

退役只结束话题在池中的工作。历史不重新参与路由，也不依赖原会话仍在。没有产出、生成失败或取消都不能单独决定是否释放原文。保留范围内的唯一副本须在交接成功后才能释放，捕获失败不得被当作已保存。读取仍要分别核对 Workspace 归属和来源可见性。

**候选做法**是复用[只追加的话题日志](../architecture/short-term-memory.md#7-保存与重启)，或让不可变的 Artifact 分段保存新增材料，每次生成只固定自己覆盖的范围。两种做法都需保住[旧引用与完整性校验](../patchouli/artifacts.md#4-存储与完整性)。生成仍可基于全部历史判断，去重存储不缩小模型可用的材料。

本次只处理已交给话题的资料和来源引用。外部交接、会话持久化、主动写入的取材策略和面向 Agent 的历史检索另行考虑。旧快照不能还原已经丢失的进展。背景见[原始资料保存](../ideas/PatchouliPageFoldingRawEvidenceDesign.md#5-交接冻结与来源引用)和[历史回查的两条读法](../ideas/memory-read-side.md#41-两条读法共用一份证据)。

## 阻塞问题

### topic-history-retention：退役后原文与进展保留到什么时候

没有生成记忆的工作也有回查价值，长期保存原文同时带来容量和隐私成本。可以保留到用户明确删除，也可以按期限或容量释放。后者需要决定仍被版本引用的材料是否例外，以及到期后读者能知道哪些资料已经缺失。两种选择都要区分正常退役、主动丢弃话题和明确删除共享来源，避免一次删除让其他引用悄悄失效或继续暴露已删除内容。取舍见[保留、容量、删除与失败](../ideas/PatchouliPageFoldingRawEvidenceDesign.md#7-保留容量删除与失败候选)。
