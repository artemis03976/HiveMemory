---
title: Artifact 如何为各层记忆保存证据
status: idea
horizon: candidate
owner: patchouli
scope: cross-layer-artifact-evidence
code_paths:
  - src/hivememory/core/models/artifact.py
  - src/hivememory/patchouli/runtime/core.py
  - src/hivememory/patchouli/services/memory_generation.py
  - src/hivememory/patchouli/services/source_artifacts.py
  - src/hivememory/engines/artifacts/document.py
  - src/hivememory/memory_library/artifacts/store.py
  - src/hivememory/memory_library/artifacts/filesystem.py
related_current:
  - docs/patchouli/artifacts.md
  - docs/system/attachments.md
  - docs/workspace/assets.md
related_ideas:
  - docs/ideas/PatchouliPageFoldingRawEvidenceDesign.md
  - docs/ideas/short-term-memory-and-context-compaction.md
  - docs/ideas/tool-results-in-memory-processing.md
  - docs/ideas/memory-read-side.md
last_reviewed: 2026-12-19
---

# Artifact 如何为各层记忆保存证据

## 1. 三个月后，还能核对当时的报告吗

评测 A 的第 2 条进展说“两组实验初步显示提升”。当时 Agent 看过用户上传的报告，交互里只留下对几行结果的转述。第 3 条进展说“两组实验都读了旧缓存，需要重跑”。三个月后，用户想核对报告当时列出的缓存键。即使没有生成过中期记忆，这个问题也成立。

沿[进展条目](./short-term-memory-and-context-compaction.md#2-进展如何接上原文)可以找到当时的交互，看出 Agent 说了什么。[话题时间线](../patchouli/memory-library.md#16-话题时间线独立保存的交互原文)保留的附件引用却可能已经失效。若交互中没有那几行原文，只靠进展、文件名或哈希都无法回答。

**候选方向是让各层记忆可以共同引用一份独立保存的证据。** 资料何时可能消失，决定最迟何时需要保全。哪条进展、哪个记忆版本实际使用过它，决定引用记在哪里。两件事可以相隔很久。

## 2. 已有的保存能力与缺口

[Artifact](../patchouli/artifacts.md) 已有独立标识，归属 Workspace。[交互与文档](../../src/hivememory/core/models/artifact.py)可以独立存在，创建记录与版本快照则描述特定记忆的历史。当前[装配](../../src/hivememory/patchouli/runtime/core.py)把 Artifact 仓库放在书库的装配路径中，[来源捕获](../../src/hivememory/patchouli/services/memory_generation.py)主要由中期生成驱动。

这会留下两种相反的缺口。多次沉淀同一话题时，交互快照可以反复保存共同的原文前缀。仅写进展、没有中期新建或更新时，[附件提升](../system/attachments.md#7-settlement-与-artifact-promotion)却不会发生。即使提升成功，现有路径也只写文档元数据，返回的引用没有挂到相应记忆上。开发线只装配话题接收时，附件使用引用随交互保存，不执行这条提升路径。

### 附件解析结果的哈希在落盘时被覆盖

这里要区分三个校验对象。上传文件有原始字节的哈希。[附件解析结果](../system/attachments.md#33-内容对象定位与哈希)有包含正文、定位信息等内容的规范化对象哈希。记录这些来源信息的 Artifact 还需要自己的完整性哈希。

已在隔离目录复现后两者共用同一字段的问题。

1. [附件提升](../../src/hivememory/patchouli/services/source_artifacts.py)把 `representation.content_hash` 传给[文档构建器](../../src/hivememory/engines/artifacts/document.py)，写入 `DocumentArtifact.content_hash`。
2. [文件存储](../../src/hivememory/memory_library/artifacts/filesystem.py)把序列化结果的 `content_hash` 置空，计算整个 Artifact 的 SHA-256，再把结果写回同一字段。
3. 关闭附件存储、重新打开 Artifact 仓库回读，来源 URI 仍有版本信息，`content_hash` 与 Artifact 校验值相符，但整条记录找不到传入的解析结果哈希。现有[附件提升测试](../../tests/unit/patchouli/services/test_memory_generation_promotion.py)在构建器入口核对参数，未覆盖这次落盘。

Artifact 校验通过，只能说明这份记录与它的校验值相符。读者仍然无法用它核对后来取得的解析结果。旧记录缺少的来源哈希不能从 Artifact 哈希反推，也不能用今天重新解析的结果冒充。

**候选修正**是给解析结果的哈希独立的字段，沿用现有 Artifact 完整性校验。换用其他存储介质时也要能回读两个值。只保留哈希可以验证另行取得的同一份材料，不能恢复已经消失的正文。

## 3. 哪些资料值得另外保存（候选）

先问读者将来要核对什么，再看现有记录能否稳定回答。只有资料可能变化或失效、现有记录无法恢复所需内容、且有明确回查用途时，才考虑在授权范围内额外保存。

| 读者想知道什么 | 已经可以作为依据的记录 | 可能需要补充的证据 |
|---|---|---|
| 第 3 条进展覆盖哪几轮，工具当时返回了什么 | 条目上的原文范围和[已保全的交互](./PatchouliPageFoldingRawEvidenceDesign.md#52-从-topic-资料到-artifact) | 原文完整时可[按问题展开同一次调用的结果](./tool-results-in-memory-processing.md#5-各层怎样取用证据候选)，无须为每条进展复制快照 |
| 当时为什么认为实验成功 | 只追加的第 2 条进展保留当时的判断，第 3 条记录后来的纠正 | 若判断依赖会消失的报告，按需要保存对应版本的片段和定位，或完整快照 |
| 某一版中期记忆使用了哪些材料 | 记忆版本、原文范围与明确引用的段 | 可分别引用当时可见的进展条目、实际展开的原文和文档片段。看过目录不代表读过全部原文 |
| 写作者为何漏掉了一个限制条件 | 条目的覆盖范围说明整理了哪段工作 | 有诊断需求时再考虑记录材料选择、截断和模型版本。默认不复制整份提示词和模型输入 |

短期进展本身可以长期保存。退出活跃窗口无需再生成一份 `ProgressArtifact`。若以后允许改写旧进展，再评估如何保留改写前的判断。长期记忆有实际回查需要时也可沿用同一证据，不预设其存储模型。

## 4. 从保全到回查（候选）

**保全时机。** 若需要保留报告原文，可在获准使用的那个版本仍可读取时，保存实际进入上下文的片段及定位。保存完整版本能回答更多事后问题，也会保留更多当时没有用到的内容。等到形成记忆后才保存可以减少写入，却有可能已经取得不了当时的版本。上传或选择文件本身不构成长久保留的授权。

**建立引用。** 同一 Workspace 中，一份获准保留的报告版本可以支撑多条进展和多个记忆版本。证据保存一次，每个使用方分别说明用到了哪里。例如，报告自身可保留完整的页码和行号映射，某一版记忆引用的第 4 页第 3 行可由引用关系（候选 `SourceEvidenceRef`）表达。仅凭附件使用记录无法推断它支撑了某个具体结论。引用已有证据无需改写证据本身，也无需让短期写作依赖中期库启动。

**按需核对。** 沿[读取链路](./memory-read-side.md#41-两条读法共用一份证据)从结论回到当时的条目，再到原文或报告片段。逐次核对 Workspace 归属与资料的读取权限，能看见结论不自动获得附件访问权。对获准回查的读者区分只有定位、可校验、有片段、有完整快照和证据缺失。重新取得的新版本只能用于新的查证。

## 5. 如何判断收益

用同一份报告比较只保留来源信息、保留被引用片段、保留完整版本三种做法。让第 2 条和第 3 条进展先后引用它，分别观察没有中期产出和多个记忆版本共用来源的情况。释放临时附件并重启，再提供一份同名但内容变化的报告。

- **能否查回。** 分别问当时引用的缓存键和未引用的表格行。记录哪些能直接回答，哪些只能校验另行提供的副本，哪些必须报告缺失。新报告不能替换旧证据。
- **能否核验。** 用真实构建器和文件存储完成写入与重新打开，分别核对解析结果和 Artifact 的哈希。换一份来源材料与改动已存记录应能被分别识别。对旧记录保留已有校验，缺少来源哈希时明确其局限。
- **代价与边界。** 比较重复保存的字节数、实际回查命中和无法核实的结论数。改变读者权限，确认共享引用不扩大可见范围。显式擦除时如何处理共享证据与既有引用，仍需结合[保留和删除边界](./PatchouliPageFoldingRawEvidenceDesign.md#73-引用隐私与删除)判断。
