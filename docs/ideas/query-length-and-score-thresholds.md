---
title: 查询长度与分数阈值：agent 短查询的稳定性，固定余弦阈值在不同文本长度下的含义
status: idea
horizon: candidate
owner: patchouli
scope: query-length-sensitivity-and-length-dependent-cosine-thresholds
code_paths:
  - src/hivememory/mcp_server/server.py
  - src/hivememory/infrastructure/embedding.py
  - src/hivememory/memory_library/mid_term/index.py
  - configs/config.yaml
related_docs:
  - docs/archive/legacy-architecture/patchouli/retrieval.md
  - docs/contracts/mcp.md
  - docs/todo/generation-dedup-decision-signal.md
  - docs/ideas/experiment-field.md
  - docs/ideas/memory-read-side.md
  - docs/research/single-vector-retrieval-limits-and-usage-signals.md
last_reviewed: 2027-01-01
---

# 查询长度与分数阈值

## 来由

下文的检索、查重阈值和试验证据属于重建前的链路。重建分支可单独验证[中期检索索引](../patchouli/memory-library.md#派生索引与对账)。取回相似候选和决定能否修订已有记忆仍是两个问题，不能把旧阈值当作新库的写入规则。

嵌入模型的分数会随查询的长度与措辞漂移，长文本的嵌入会彼此靠拢，余弦的尺度也因模型而异（[外部调研](../research/single-vector-retrieval-limits-and-usage-signals.md)第 1、4 节）。落到 HiveMemory 上，是两个具体问题：agent 写的短查询稳不稳；固定的余弦阈值，在不同长度的查询上是否还是同一个意思。本文只记这两个问题；查询怎样参与召回与交付，见[读取链路](./memory-read-side.md)。

## 一、agent 写的短查询

### 重建前的查询

- MCP `memory_search` 把 agent 给的 `query` 原样作为 `semantic_query`（`mcp_server/server.py`，[MCP 契约](../contracts/mcp.md)）。dense 与 sparse 两路都用它生成向量；Gateway 给出的 keywords 还没有进入检索（[检索（重建前）](../archive/legacy-architecture/patchouli/retrieval.md)第 4 节）。
- 记忆一侧的向量文本由标题（不超过 200 字符）、类型、标签与摘要（不超过 500 字符）编译而成。agent 的查询常常只有一二十个字，两侧长度相差一个数量级。
- 已有的缓解：混合检索按 RRF 融合 dense 与 sparse 两路，之后由 bge-reranker-base 重排。
- 已有的证据（[生成查重的决策信号](../todo/generation-dedup-decision-signal.md)，2026-10-29）：5 个问题式短查询在 30 条记忆中，dense 检索都把目标排在第 1（0.556～0.744）；重排只把其中 3 个排在第 1。库很小，这个结论不能外推。

### 问题

- 同一个意图换一种短说法，召回结果变化多大？
- 查询要多长，排名才稳定？
- 记忆增多之后，短查询的排名还站得住吗？

### 可能的方向（分析，未决定）

| 方向 | 内容 | 影响 |
|:---|:---|:---|
| A | 在工具说明与 skill 中要求 agent 用一整句描述要找的事，带上项目、组件等具体名词 | 不增加调用；效果取决于 agent 是否遵守。HiveMemory skill 已部分这样要求 |
| B | 查询太短时，由 Gateway 的 LLM 扩写成一段“假设的记忆”再检索（HyDE、query2doc 一类） | 每次检索多一次模型调用；扩写可能带进原查询没有的词 |
| C | 把 Gateway 的 keywords 接入 sparse 一路 | 补上检索文档已登记的缺口；不改变 dense 一路的短查询问题 |

## 二、固定余弦阈值在不同长度下的含义

### 重建前的判定

- dense 召回对原始余弦设了 0.5 的阈值，这是检索链路中唯一的分数阈值（[检索（重建前）](../archive/legacy-architecture/patchouli/retrieval.md)第 4 节，`configs/config.yaml` 的 `patchouli.retrieval.retriever.dense.score_threshold`）。
- 查重用 0.95 与 0.75 两个阈值。查重比较的是记忆对记忆，两侧模板已于 2026-11-01 对齐，长度相近，长度带来的偏差较小。那里的问题是相关对与无关对之间没有分数间隔，已由[生成查重的决策信号](../todo/generation-dedup-decision-signal.md)跟踪，本文不重复。
- 检索的 0.5 则是查询对记忆，两侧长度相差很大。无关文本之间的分数分布（噪声底）会随文本长度移动。如果 BGE-M3 上也是这样，同一个 0.5 对一句十个字的查询和一段一百字的查询，就是两种不同的严格程度。
- 已知的噪声底只有记忆对记忆的：40 条记忆两两比较，p50 为 0.451、p90 为 0.542、p99 为 0.655（2026-10-29）。查询对记忆的噪声底没有测过，更没有按查询长度分开测过。

### 问题

- 在 BGE-M3（服务端用的是 `Xenova/bge-m3` 的 int8 ONNX）上，不同长度的查询对无关记忆的分数是什么分布？
- 0.5 在每个长度上分别会挡掉多少相关结果，又放进多少无关结果？

### 可能的方向（分析，未决定）

| 方向 | 内容 | 影响 |
|:---|:---|:---|
| A | 按查询长度分档设阈值 | 实现简单；档位与每档的值都要标定 |
| B | 用相对阈值：按本库的噪声底（例如无关对的 p99）换算 | 随库与模型自适应；需要维护一份分布统计，库小时统计不稳 |
| C | 去掉 dense 阈值，按重排分数截断 | 重排已常驻；但问题式短查询上的重排排序不稳（见第一部分的证据） |

## 验证方法

两个问题都可以在[试验场](./experiment-field.md)里离线回答，不必改动生产代码：

1. **长度与噪声底**：用 BGE-M3 计算一批查询对无关记忆的余弦分布，把查询按长度分档（5、10、20、50、100、300 字），看 p50 与 p99 是否随长度移动，以及移动多少。
2. **短查询的稳定性**：同一个意图写出多种长度、多种说法的查询，在冻结的记忆库副本上检索，比较各种说法的 top-5 重合度，以及目标记忆的名次。

第 1 项已用替身数据做过一轮，见下一节；第 2 项还没有做。

## 试验证据（2026-12-09，替身数据）

**设置**

- 模型：与服务端相同，`Xenova/bge-m3` 的 int8 ONNX，经 fastembed 加载，CLS 池化并归一化，按 1024 token 截断。
- 记忆的替身：PatchoulisDream 知识库的论文解析卡片，共 220 张，来自 68 篇论文。向量文本是卡片名加上 what 与 how 两个字段，截到 500 字；没有套 HiveMemory 的入库模板。
- 查询：同一张卡片的 why 字段截取前 L 个字。why 写的是同一件事的动机，和记忆文本的内容不重叠。
- 范围：只测 dense 一路，没有 sparse、融合与重排。“无关”指来自其他论文的卡片；这些论文都是 agent 与记忆方向，其中会有话题相近的卡片。

**结果**

| 查询字数 | 无关对 p50 / p99 | 相关对 p50 | 相关对 ≥ 0.5 的比例 | 每个查询放进的无关记忆数 | 目标卡片进入 top-5 |
|:---|:---|:---|:---|:---|:---|
| 8 | 0.421 / 0.548 | 0.478 | 36% | 15.0 | 32% |
| 16 | 0.445 / 0.566 | 0.527 | 66% | 30.2 | 48% |
| 32 | 0.482 / 0.598 | 0.588 | 91% | 77.2 | 60% |
| 64 | 0.514 / 0.630 | 0.648 | 99% | 133.0 | 77% |

每个查询的无关记忆约 216 条。作为对照，记忆对记忆的无关对是 p50 0.525、p90 0.590、p99 0.645；2026-10-29 在真实库上测得的是 0.451、0.542、0.655。

**读法**

- 第二部分证实了。噪声底随查询长度上移，从 8 字到 64 字，p50 由 0.421 升到 0.514。同一个 0.5 的阈值，对 8 字查询挡掉了 64% 的相关记忆，同时仍放进平均 15 条其他论文的记忆；对 64 字查询几乎不起过滤作用：相关记忆 99% 通过，其他论文的记忆也放进了约六成。
- 第一部分只得到部分支持。dense 一路对短查询明显变差，目标卡片进入 top-5 的比例从 77%（64 字）降到 32%（8 字）。但这里的查询是截断出来的片段，不是 agent 自然写出的短查询。像标题那样写出的自然短查询、以及 sparse 与重排的补偿作用，都还没有测。
- 同一组试验还测了 Qwen3-Embedding-0.6B（取最后一个 token）和 multilingual-e5-large（均值池化）。噪声底随长度上移的方向相同，但分数尺度相差很远：e5 上无关对的 p50 在 0.81 以上。所以阈值只能针对具体模型标定，不能跨模型沿用（[外部调研](../research/single-vector-retrieval-limits-and-usage-signals.md)第 4 节）。
- 试验脚本与原始结果在 PatchoulisDream 的 `trials/embedding-length/`（本地，不进 git）。
