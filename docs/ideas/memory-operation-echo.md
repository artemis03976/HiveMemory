---
title: 记忆操作回流后的回声处理
status: idea
horizon: candidate
owner: patchouli
scope: memory-operation-echo
code_paths:
  - integrations/hivememory/connector/core/memory_tools.py
  - src/hivememory/system/services/import_bus/models.py
  - src/hivememory/core/models/interaction.py
  - src/hivememory/memory_library/topics/index.py
  - src/hivememory/engines/perception/material.py
  - src/hivememory/engines/perception/topic_writer.py
related_current:
  - docs/contracts/mcp.md
  - docs/contracts/mtp.md
  - docs/system/import-bus.md
  - docs/patchouli/memory-library.md
  - docs/patchouli/perception.md
related_ideas:
  - docs/ideas/PatchouliPageFoldingRawEvidenceDesign.md
  - docs/ideas/tool-results-in-memory-processing.md
  - docs/ideas/memory-read-side.md
  - docs/ideas/memory-write-side.md
  - docs/ideas/memory-compiler-cross-layer-views.md
last_reviewed: 2026-12-20
---

# 记忆操作回流后的回声处理

## 1. 读过一次的报告，会在历史里出现几次

第 10 轮，Agent 跑了一次评测，工具返回完整报告。第 24 轮，它读回第 10 轮，对照新日志发现两组实验共用了缓存。第 39 轮，另一个 Agent 想知道为什么当时决定重跑，于是打开第 24 轮。

如果第 24 轮的读取结果也原样展开，第 39 轮就再次取得了整份旧报告。第 39 轮交回话题后，下一次回查还可能把前两次的报告一起带回来。最值得接手者看到的“发现两组共用缓存”反而淹没在重复的输出里。

写入也有类似的问题。Agent 已用 `UPDATE` 提交“缓存键需包含输入版本”。这条指令随对话进入话题，若被动沉淀又把指令当作新材料，可能再生成一条相同的记忆，甚至把待核实的修改建议写成既成事实。

这里把记忆系统已经交付或接手处理的内容，随交互回流后再次被当作新材料使用的现象称为**回声**。同一轮里，查过哪份报告、发现了什么差异、提出过哪次修订，都是新发生的事实。

## 2. 原始交互完整保存，取用时才处理回声

[原始证据](./PatchouliPageFoldingRawEvidenceDesign.md#1-问题与范围)保留实际收到的调用、参数、返回、结局与原事件序号。接收、持久化和重建索引都不因回声删改原文。操作当次该返回的结果照常交给调用者，主动写入与修订也必须拿到本次提交的完整意图。过滤只影响后续如何再用这段历史。

| 回流的内容 | 可以从这次交互得到什么 | 再次取用时避免什么 |
|---|---|---|
| `READ`、`SEARCH` | 当时查了什么、读了哪些目标、结果如何，之后作出了什么判断 | 把返回的已有资料再嵌入历史、再提取为新知识，或算成另一份独立佐证。适用于所有读取目标，包括混合批读 |
| `WRITE`、`UPDATE` | 曾发起写入或针对某个目标提出修订，以及当时记录的接纳或失败状态 | 从调用参数、指令原文或返回内容中再次执行或被动提取同一请求。接纳不能证明已经写成，失败也不能自动转为被动重试 |
| 调用前后的独立事件 | 用户纠正、助手判断、实际执行结果与后续验证 | 因为同一轮发生了记忆操作就丢掉整轮，或仅凭文本相似抹去新的事实 |

以[结构化调用](../../src/hivememory/core/models/interaction.py)的来源和动词识别操作。外部工具也可能叫 `READ`。它从文件读到的新证据不能因同名被删去。一次操作可能同时留下结构化参数和指令文本，只过滤其中一份仍然会让正文重新出现。

保留行为线索还有独立价值。知道执行者查过什么，可以帮助[复盘读取路径](./memory-read-side.md#61-让真实用法改善下一次查找)，但一次命中、一次展开和实际采纳是三件事。重新读取目标仍须按当次权限解析。别名指向的版本可能变化，历史中的 `topic:current` 也只记录当时的请求，不能拿今天的结果证明当时看到了什么。

## 3. 同一份历史在不同环节怎样使用

[连接器的回声标记](../contracts/mcp.md#6-连接器调用名轮次信息与回声标记)让外部记忆操作和 MTP 使用相同的动词。[生成材料](../../src/hivememory/engines/perception/material.py)对读取和检索只留一行线索，省去主动写入和修订。[话题索引的计量](../../src/hivememory/core/models/interaction.py)则包含实际记录的完整结果。这些差异影响三个独立的问题。

- **阅读历史。** 交付第 24 轮时，让读者看见读取行为和后续判断。嵌入的旧报告不占展示预算，直接寻址该事件也不能展开它。因篇幅不足而暂时看不到的普通工具结果仍可另行读取。
- **生成记忆。** 从[加工范围内的交互](./memory-write-side.md#33-加工范围与生成材料范围)取材时，短期进展可以说明“对照报告后发现缓存冲突”。中期沉淀要能提取新发现的条件，不能单凭旧报告再次出现就增加置信度。一次性生成与馆长按需回查原文都面对这个问题。
- **感知积量。** 只把一次 `READ` 的结果从 4 个英文字符换成 4,004 个，在现有估算规则下可多计 1,000 token，[进展写作者](../../src/hivememory/engines/perception/topic_writer.py)看到的材料却完全相同。频繁读取可能让进展提前划段。是否要调整[工具结果的计量](./tool-results-in-memory-processing.md#3-怎样计量工具结果候选)，需要单独比较。

### 3.1 哪些规则值得共用（候选）

可以共用对记忆操作和回流字段的识别，再由各用途决定需要多少行为线索。例如历史核对要区分接纳与报错，生成材料可以省去整次写入。共用识别可以防止单读事件、展开进展依据或馆长回查时绕开同一条规则。让所有用途直接使用同一段渲染文本，则容易把展示长度带入计量，或让核对者看不到调用结局。分工见[编译与选材](./memory-compiler-cross-layer-views.md#4-编译与选材的分工候选)。

计量可以沿用全部原文，也可以只为这些操作计入可用于加工的行为线索。前者反映实际交互规模，后者可能减少只因重复读取而产生的短批次。改变计量规则会影响历史划批，需要能从完整原文重建并解释差异。

当宿主只记录一层通用命令、内部调用没有[回声标记](../system/import-bus.md#13-已知限制)时，依据文本猜测来源容易误伤真实的命令结果。可以先保留普通工具语义，比较补充来源标记能覆盖多少遗漏。Agent 自己复述旧材料、用户引用旧结论加以纠正，也需要与结构化调用分开评估。

## 4. 怎样检验

固定一组交互，分别改变旧报告的长度、读取次数和主动写入的结局。保持后续判断不变，再单独加入一条推翻旧结论的证据。

1. 从时间线回读，核对调用和结果原文完整。沿多次嵌套读取回查，检查旧正文是否层层带回、是否还能找到调用位置和新判断。
2. 对照只读、读后纠正、主动修改已接纳和主动修改失败。分别记录被动生成的重复项、新证据遗漏和把接纳误作写成的次数。
3. 用相同的时间与空间阈值比较两种计量，观察划批边界、写作请求次数和每批新增材料。单独核对同名外部工具、缺少标记的调用和用户原话，防止以误删换取更少的回声。
