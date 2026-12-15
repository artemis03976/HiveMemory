---
title: 记忆生成的来源引用
status: draft
owner: patchouli
scope: memory-generation-source-references
depends_on:
  - docs/plans/topic-history-preservation.md
code_paths:
  - src/hivememory/core/models/artifact.py
  - src/hivememory/engines/generation/models.py
  - src/hivememory/engines/artifacts/interaction.py
  - src/hivememory/engines/artifacts/memory.py
  - src/hivememory/patchouli/services/source_artifacts.py
  - src/hivememory/patchouli/services/memory_generation.py
  - src/hivememory/memory_library/artifacts/filesystem.py
last_reviewed: 2026-12-14
---

# 记忆生成的来源引用

**从一版记忆回查当时可用的交互，再核对这一版实际引用的原话。** 话题历史可以继续增长，旧版本的依据必须保持不变。

日常实例中，同一项工作三次沉淀，[交互快照](../patchouli/artifacts.md#21-interactionartifact)分别保存第 1～49、1～57、1～64 轮。前一份的原文和事件都是下一份的完整前缀。64 轮原文在三份快照里共出现 170 次。独立保存话题原文后，生成时只需说明这次取了哪一段。

## 从版本找到原话

新写入的 **`InteractionArtifact` 只记录一次生成的交互出处**。它标明源话题和本次取材覆盖的固定区间，附上定位与核验这些区间所需的信息。原文、进展和折叠正文各自留在原来的保存位置，均不复制进这个 Artifact。

同一次生成新建或修订多条记忆时，可以共用同一份交互出处。各版本分别引用自己的段，不能把生成可取用的整段历史都算作每条结论的依据。

- **生成的来源范围**。被动沉淀可取用截至本批末轮的交互，主动 WRITE、UPDATE 可能只带最近几轮。目录覆盖更早的轮次，不能扩大原文范围。本轮封口前已经派发的写入，不能在事后补入本轮原文。馆长能够选读某段也不能证明它读过这段。
- **版本的段引用**。沿[版本记录](../patchouli/artifacts.md#24-memoryversionartifact)的 `source_artifacts` 找到出处，用 `cited_segments` 中的轮次标识和轮内事件序号定位片段，再核对它位于来源范围内。没有段引用时，只能核对来源范围。

例如，话题共 12 轮，主动写入带着进展目录和最近五轮原文。第 9 轮的第一段在完整材料里标为 `9.1`，在第 8～12 轮的材料里标为 `2.1`。两者应当[换算成同一个原文区间](../../src/hivememory/engines/generation/models.py)。目录提到前七轮，不代表主动写入拿到了那七轮的原文。

跨轮范围按源话题的接收顺序解释。话题内轮号、生成材料中的段标签和处理进度都不能单独充当永久引用。回查时单独核对 Workspace 归属和来源可见性，读者不能凭一条记忆取得整段历史的访问权。

**候选做法**。用源话题和稳定的轮次标识定位区间，只对这个区间内的原始记录计算校验值。这样追加新轮次不会影响旧引用，区间内事件被改动则能检出。

## 验证与边界

按样本的三次沉淀各生成一版记忆。追加第 65 轮并退役后，三次来源仍分别止于第 49、57、64 轮，能按版本核对原话。再验证同一次生成的两条记忆分别引用不同片段、没有段引用、原文缺失和区间内事件被改动的情况。读回时区分新引用和旧快照，保留[旧快照的完整性校验](../patchouli/artifacts.md#4-存储与完整性)，不为存量版本推测缺失的出处或引用段。

本次在 Patchouli 内按已知版本验证。可直接从[现有生成输入](../../src/hivememory/patchouli/control/memory_generation/models.py)确定范围，不改变任务载荷和派发时机，不增加前台检索或反向索引。背景见[交接、冻结与来源引用](../ideas/PatchouliPageFoldingRawEvidenceDesign.md#5-交接冻结与来源引用)。

每条新记忆的[创建记录](../../src/hivememory/engines/artifacts/memory.py)还保存一份 `generation_view`。这份材料视图不能替代原文，是否精简它暂时搁置。

## 阻塞问题

### generation-source-failure：无法固定交互来源时能否提交依赖它的版本

[当前来源捕获](../../src/hivememory/patchouli/services/source_artifacts.py)失败时记录警告，生成仍可继续，[交互 Artifact 也可以单独关闭](../patchouli/artifacts.md#5-可选旁路与失败语义)。若要求先固定来源再提交，能够保证依赖交互的新版本都有出处，但关闭来源记录或存储失败会阻断这类写入。若允许提交，需明确标出来源缺失，读者可能永远无法核实该版本。两种选择都保留已经接收的原文。没有使用交互材料的写入无须构造来源。
