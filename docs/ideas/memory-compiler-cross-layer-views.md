---
title: MemoryCompiler 如何统一表达话题交互与三层记忆
status: idea
horizon: long-term
owner: patchouli
scope: memory-compiler-cross-layer-views
code_paths:
  - src/hivememory/core/models/topic.py
  - src/hivememory/engines/memory_compiler/
  - src/hivememory/memory_library/topics/models.py
  - src/hivememory/core/models/memory.py
related_current:
  - docs/VISION.md
  - docs/patchouli/memory-compiler.md
  - docs/patchouli/memory-library.md
  - docs/architecture/decisions/0012-memory-assets-and-consumption-views.md
related_ideas:
  - docs/ideas/topic-system.md
  - docs/ideas/short-term-memory-and-context-compaction.md
  - docs/ideas/memory-three-tier-architecture.md
  - docs/ideas/memory-read-side.md
  - docs/ideas/memory-perception.md
  - docs/ideas/memory-write-side.md
  - docs/ideas/tool-results-in-memory-processing.md
last_reviewed: 2026-12-27
---

# MemoryCompiler 如何统一表达话题交互与三层记忆

## 1. 同一件事，接手、查证和学习时各要读什么

用户问能不能把评测 A 的结果写进论文。第 8 轮曾得到正向结果，第 13 轮发现两组实验共用了旧缓存，用户要求重跑。几个月后，另一个项目也出现了可疑的提升。

接手评测的人需要先知道“旧结果暂不可用，重跑还没完成”。核对原因时，需要展开第 13 轮工具输出，找到两组运行实际使用的缓存键。另一个项目可以借用检查缓存隔离的方法，但那次实验的错误不能直接证明这次也有问题。整理记忆的馆长还需要分清哪些是当时的判断、哪些是后来补充的证据。

这些读者面对同一组材料，却需要不同的顺序、细节和引用。**记忆系统自身也是记忆的读者。** [按需编译临时工作视图](../VISION.md#31-持久化资产与临时上下文)既适用于 Agent 接手工作，也适用于生成和维护记忆时组织依据。

## 2. 表达规则散落在哪里

[MemoryCompiler](../patchouli/memory-compiler.md) 曾将同一份记忆编译为检索注入、读取、共享和向量化所需的表达。冻结原型 `18154947` 还保留了按目标展示话题节选、原文与导航的处理器。[短期记忆概览](./short-term-memory-and-context-compaction.md#31-进展条目与未整理的部分)可以只用已写成的条目表达。两者一起交付时也无需重建持有完整历史和加工状态的 `TopicData`。

在原型的 `src/hivememory/` 下，`engines/perception/topic_writer.py` 分别为命名和进展挑选细节，`engines/perception/material.py` 处理事件顺序、结局和工具输出，`prompts/transcript/generation.py` 还要标注可引用的段。命名只读问答节选有其理由，查证却必须知道哪次工具调用失败、哪部分原文曾被截断。若各处分别解释原文位置、完成状态和引用，读者可能很难判断两段文字是否在说同一件事。

[资产与消费视图](../architecture/decisions/0012-memory-assets-and-consumption-views.md)可以分别演进。短期与中期存储只需能交付各自的资料。等长期记忆有实际形态后，再用真实的跨层消费场景判断哪些表达值得统一。

## 3. 先保留语义，再按用途呈现（候选）

候选方向是让话题交互与[三层记忆](./memory-three-tier-architecture.md#32-三层的职责边界)进入统一的中间表示（IR），按编译目标生成文本和可核对的来源信息。先看读者必须区分的内容，再判断哪些可以共用。

| 输入 | 编译时需要保留的区别 | 评测示例 |
|---|---|---|
| 话题与原始交互 | 哪一轮、哪个事件、谁说了什么、工具实际返回了什么 | 两个缓存键相同，可以回查工具输出 |
| 短期进展 | 写成时间、正文和覆盖范围。与话题末轮对照后才能说明还有哪些交互未整理 | 第 2 条曾判断提升，第 3 条要求重跑 |
| 中期记忆 | 哪个版本的知识、适用条件、支持或修正它的依据 | 评测时怎样检查缓存隔离 |
| 长期记忆 | 跨工作仍有意义的认识、适用范围与例外，具体形态待验证 | 假设形成了先复核异常提升的习惯，它可以提示检查，不能替代本次证据 |

统一表示应让不同来源能够组合、相互指认，同时保留各自的结构。可以比较两条路径。一种给各类材料共用身份、来源和关系表达，分别保留事件序列、进展范围及知识版本。另一种让各类材料维持独立表示，只在组装工作视图时统一引用和顺序。前者可能减少跨目标重复判断，后者更容易保住各层独有的语义。若为了表达第 13 轮就得填入一组没有含义的知识原子字段，说明共用范围过大。

同一份材料可以按目标生成不同视图。话题命名只看开头的交谈。进展写作需要已形成的认识和本次变化。馆长需要能展开原文的目录。Agent 交接先看到纠正后的状态，核对时再展开指定证据。向量化还可以只取有助于匹配的部分。不同目标之间应能对齐同一个来源，提示截断或省略，不要求输出同一份文字。

## 4. 编译与选材的分工（候选）

[读取链路](./memory-read-side.md#33-广度与深度的渐进)决定当前问题还缺什么、是否继续寻找证据。[感知系统](./memory-perception.md#4-从触发到任务交接)划定加工范围，[生成系统](./memory-write-side.md#2-加工范围与生成材料范围)据此选择需要查阅的历史。调用方完成授权与取材，给出用途、可用预算和必须保留的内容。编译器只在已交付的范围内组合表达，交回实际呈现的依据及未能容纳的部分。预算可以影响一次呈现多少内容，不能改变[已经确定的材料范围](../VISION.md#51-设计原则)。例如一条进展必须使用的材料放不下，写作者应报告失败，不能缩短这条进展所覆盖的历史。

例如第 8 轮只用于核对接续处，不能因为读过就列入第 3 条的新增依据。向 Agent 展示第 3 条时可以[只呈现工具结果的节选](./tool-results-in-memory-processing.md#4-怎样表达一次调用候选)，同时保留省略说明和原文定位。多层都源于同一条工具输出时，展示时可以合并重复内容，不能把三次转述当成三份独立证据。这也为判断[记忆之间的互补性](./memory-read-side.md#32-记忆之间的互补性)提供了线索。

编译器不自行查库、扩展权限、启动生成或提交记忆。Patchouli 内部可以共用一份 `BaseLLMService` 实例，话题命名与进展写作各自决定任务指令、输出长度和采样参数。编译产物随本次任务使用，原始交互、正式条目和知识版本仍由各自的存储负责。

## 5. 怎样判断值得收束

用同一批允许访问的材料、相同的任务和输入预算，对照各处独立渲染与统一编译。先检验三件事。

1. **接续时能否保留纠正。** 缩小预算后，接手者仍能判断旧结果不能发布，分清已经执行与准备执行的工作，并知道哪段原文尚未整理。
2. **换一种读法能否找到同一份证据。** 从进展、知识版本和交接摘要分别展开，检查是否指向同一轮同一事件，截断、过期和无权展开能否被区分。
3. **增加一种用途要改动多少地方。** 用一个真实的新消费场景比较两种 IR 路径。记录重复渲染、材料遗漏、完整输入用量和需要改动的模块。若统一表达仍要求每个消费方拆开文本重新解释，就继续保留分层表达，先收束已经验证的共性。
