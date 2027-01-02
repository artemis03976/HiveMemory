---
title: 中期记忆生成材料的构建
status: draft
owner: patchouli
scope: mid-term-memory-generation-material
code_paths:
  - src/hivememory/patchouli/contracts/local_routes.py
  - src/hivememory/engines/generation/
  - src/hivememory/engines/memory_compiler/
  - src/hivememory/memory_library/topics/
  - src/hivememory/memory_library/short_term/
  - src/hivememory/memory_library/mid_term/
  - src/hivememory_lab/replay/
related_docs:
  - docs/ideas/memory-write-side.md
  - docs/ideas/memory-compiler-cross-layer-views.md
  - docs/ideas/PatchouliPageFoldingRawEvidenceDesign.md
  - docs/plans/memory-generation-task-material.md
  - docs/plans/ordered-short-to-mid-term-settlement.md
  - docs/patchouli/memory-library.md
  - docs/help/lab-replay.md
last_reviewed: 2027-01-01
---

# 中期记忆生成材料的构建

**给定 Workspace、话题和本次要复核的首末轮，Patchouli 怎样从现有资料构建一份可供中期被动沉淀（`SETTLE`）使用的材料？** 换掉生成方式，仍要知道哪些轮次需要复核、哪些原文可以回看、已有知识从哪里取得。

评测话题已经收到第 14 轮。这一次只复核第 7～13 轮。第 7 轮用户决定了回归样本的抽取规则，第 13 轮的试跑发现跨输入版本复用缓存会读到旧结果。短期只有一条覆盖第 1～8 轮的进展。生成需要看到这两处证据，还可能要回看第 1 轮约定的缓存办法、查阅库里现行的说明。第 14 轮的新结论不能混入本批话题材料。

本次交付止于**取得、组织和核对材料**。用 [Lab 回放](../help/lab-replay.md)直接调用 Patchouli 的同一套取材逻辑，无需生成模型或后台任务就能检查结果。构建成功不代表这七轮已经沉淀，不写正式记忆、不推进处理位置。

## 一次取材怎样工作（候选）

```text
Lab 从导入清单取得归属和实际话题，指定复核第 7～13 轮
  → Patchouli 核对话题和原文范围，选出截至第 13 轮可用的进展
  → 保留本批复核范围、可回看的原文范围和选中的目录条目
  → 按用途构建原文与目录，展开指定条目，查阅当前可见的已有知识
  → Lab 对照原请求、实际取得的材料与每段文字的出处
```

Lab 只提供请求和试验数据。目录筛选、回读和来源对应都由 Patchouli 完成。以下只示意一次直接调用，函数名、装配方式及内部调用路径待实现时核对。

```python
material = await prepare_settlement_material(
    belong_to=manifest.owner,
    topic_id=manifest.imported_topics().topic_ids[source_topic_id],
    first_position=7,
    last_position=13,
)
```

调用方给出完整区间。取材不推算上次沉淀位置，不查询队尾，也不触发短期补写。请求两个不同的区间可以各自构建材料，哪一批能作为任务接纳另行判断。

## 旧入口的哪些假设已经改变

[重建前的生成入口](../archive/legacy-architecture/patchouli/generation.md#1-控制面与数据面)可以从同一份 `TopicData` 取出交互、折叠、进展、附件绑定和本话题生成的记忆标识。执行时再按生成方式组装上下文，补查本话题已有成果。[重建后的书库](../patchouli/memory-library.md)分别保存话题原文、短期进展和中期记录，已经没有一份同时持有这些事实的话题快照。

用冻结原型 `18154947` 的 `TopicSettleMaterial.from_topic_data` 和 `GenerationTranscriptBuilder.build_librarian_material` 做过隔离对照。用合成轮次模拟旧输入，把当前进展的首末交互标识对应到旧轮次标识。下表是旧方法的结果，未运行完整原型或模型。

| 输入 | 旧方法的结果 | 对新入口的影响 |
|---|---|---|
| 同一份 13 轮原文，上次分别处理到 6 和 10 | 两次交出相同材料，上次位置只影响是否触发 | 显式保留 7～13 或 11～13，不能从材料长度推回范围 |
| 只给 7～13，附目录 1～8 | 找不到目录起点，构建失败 | 用目录时要能读回它覆盖的完整原文 |
| 只给 7～13，不附目录 | 原第 7 轮被标为 `Turn 1` | 即使局部编号，也要能换回话题位置和交互标识 |
| 给 1～13，目录先覆盖到 8，再覆盖到 13 | 未整理原文先从 9 开始，随后为空 | 目录覆盖情况不改变复核范围 |

## 材料从哪里取得（候选）

### 加工范围、进展目录与原文

沿用[加工范围与生成材料范围](../ideas/memory-write-side.md#2-加工范围与生成材料范围)的区分。本例用四个值说明各自的用途。

| 本次交付 | 示例 | 取得方式 |
|---|---|---|
| 要复核的交互 | 7～13 | 保留请求的两个端点，核对归属、话题和整段原文是否可读 |
| 可以回看的原文 | 1～13 | [话题库](../patchouli/memory-library.md#话题原文)按话题位置交付连续整轮。早先的轮次可作背景 |
| 已选进展目录 | 第 1 条，覆盖 1～8 | [短期库](../patchouli/memory-library.md#短期进展)按条目编号读回，按末轮选取不越界的连续前缀，保留原编号与覆盖范围 |
| 目录未覆盖的原文 | 9～13 | 由最后一条已选进展的末轮和本批截止位置算出。第 7、8 轮仍在复核范围内，可从第 1 条展开 |

[现有局部读取入口](../../src/hivememory/patchouli/contracts/local_routes.py)已经提供 `TOPIC_GET_INTERACTIONS` 和 `SHORT_TERM_LIST_ENTRIES`。后者的 `last_entry` 是条目编号。需要辨认话题时可从[话题库](../../src/hivememory/memory_library/topics/store.py)取得标题和摘要，两者允许为空，只作背景。

在重建分支 `2e73c4ce` 上用临时库、[Lab 的观测与规划](../../src/hivememory_lab/replay/short_term.py)和替身模型回放过这个例子。前八轮在第 0～7 秒接收，后六轮在第 2000～2005 秒接收。第 1808 秒写成第 1 条进展，覆盖 1～8。第 2004 秒已经收到第 13 轮，9～13 仍是尾段。到第 3806 秒，第 2 条覆盖了 9～14，传 `last_entry=13` 会拿到两条。此时构建截至 13 的目录，应整条排除第 2 条。只改末轮数字，正文仍可能带有第 14 轮的结论。

本次使用已经写成的进展。选定目录后，即使又写成一条恰好覆盖 9～13 的进展，也不改变这份材料。单独发起的新请求可以选到它。未装短期库或尚无进展时可以直接读原文。已装配的库读取失败、原文缺失、条目指回的首末交互或末尾事件与原文不符时，明确报告，不能退回空目录掩盖错误。

### 生成侧怎样使用原文

- **按目录查阅。** 参照[旧馆长的材料](../archive/legacy-architecture/patchouli/generation.md#馆长)，首次交付本批复核范围、目录和未整理的原文。展开第 1 条可查第 1～8 轮。没有目录时未整理部分为可回看的全部原文。可以先按截止位置一次读回，再按条目组织，核对输出后再衡量按需回读的收益。
- **预先选材。** 直接交付第 7～13 轮，按需补入更早的背景。旧一次性生成还会使用折叠摘要，当前没有恢复折叠记录，不能将进展冒充折叠。两种读法用同一批资料检验，不在这里选定生成模式或恢复模型循环。

[原文与消费视图](../architecture/decisions/0012-memory-assets-and-consumption-views.md)分开。保留每轮在话题中的位置、交互标识、参与者、结局和事件原序号。呈现可引用的段时，能从标签定位到交互和事件区间。例如按目录展开与直接选取第 7 轮时，即使标签不同，也应指回同一条抽样决定。读了目录不能算读过它覆盖的原文，节选中省略的内容也不能算作已读。

需要核对被节选的工具输出时，能回到对应事件。沿用[整轮保全与不分片](../ideas/PatchouliPageFoldingRawEvidenceDesign.md#01-已定的设计)，不因展示预算改变加工范围。附件仅沿用[交互已记录的使用事实](../../src/hivememory/core/models/interaction.py)，不假定引用仍可取回附件。

### 已有知识怎样进入材料

[旧入口](../archive/legacy-architecture/patchouli/generation.md#42-本话题生成的记忆)在执行时补查本话题的成果。这里同样区分已经固定的话题材料和查阅时才确定的记忆版本。话题截止到第 13 轮，并不提供中期库在第 13 轮时的历史快照。

- **本话题的成果。** 当前[中期库](../../src/hivememory/memory_library/mid_term/store.py)能按标识取现行版本，还没有从话题反查生成结果的记录。试验可给出已知关联的记忆标识，验证按标识读回。实际没有关联来源时标明此项不可用，不能声称本话题从未生成记忆，也不靠标题或相似度猜测归属。
- **其他相关知识。** 同一条缓存办法可能写在话题 B。按[所属 Workspace 的 system 身份](../../src/hivememory/core/models/identity.py)读取当前可见的 PUBLIC 记忆，按需列出候选、按标识取正文。使用语义检索时，区分索引不可用与查询无命中。记录实际读到的记忆标识和内容版本，遵守[资源可见性](../architecture/decisions/0008-resource-access-and-authorization.md)，不扩大对其他话题原文的访问。

这里检验能否取得、辨认和回查资料。怎样自主发现候选、判断是否修订、保存生成结果与话题的关联，留给相应的生成与写入工作。

## 怎样独立核对（候选）

用同一份导入样本和给定的旧记忆，在不启动感知、写作队列或生成模型的条件下，直接核对 Patchouli 返回的材料。Lab 展示选中的目录、未整理原文、实际展开的原文段、已读记忆版本以及不可用的材料来源。

| 改变一个条件 | 应能观察到 |
|---|---|
| 同一截止位置，分别请求 7～13 与 11～13 | 两次可回看相同历史，复核起点不同。第 7 轮的抽样决定只在前一次属于本批 |
| 进展止于 8、止于 13、跨到 14、未启用短期库 | 未整理原文分别为 9～13、空、9～13、1～13。四次都能核对第 7 和第 13 轮，均不混入第 14 轮 |
| 选好目录后再追加原文或补写进展 | 原请求的范围和目录不变。展开条目可核对首末交互和末尾事件，直接选取同一段能定位到相同的原文 |
| 两份第 13 轮只有长工具结果中段不同 | 即使节选相同，也能定位原事件，区分跨版本读到旧缓存与根本没有启用缓存 |
| 旧办法来自另一话题、内容已修订或读取策略已收紧 | 可见时读到现行版本，受限内容不交付。无法取得话题关联与已查过但无结果可以区分 |
| 截止位置越界、归属不符或已选材料无法读回 | 明确失败，不能用别的话题、最新目录或缩短后的范围替代 |

## 范围之外

[任务携带哪些材料引用](./memory-generation-task-material.md)和[如何等待指定进展](./ordered-short-to-mid-term-settlement.md)分别讨论任务交接和显式依赖。本稿不定义任务接纳、排队、重试或恢复，不决定使魔、引擎与控制器的最终划分。

[复核方式](../ideas/memory-write-side.md#12-生成目的与执行方式)、[正式写入与部分提交](../ideas/memory-write-side.md#44-哪些改动需要一起提交)、[版本来源](./memory-generation-source-references.md)及处理结果的持久化各有独立的判断。这里核对的是生成前可取得的输入，不实施主动 WRITE / UPDATE，也不要求先恢复完整沉淀。

## 阻塞问题

没有。
