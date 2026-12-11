---
title: 记忆评测集调研
status: baseline
snapshot_at: 2026-11-16
owner: patchouli
scope: public-memory-and-agent-workflow-benchmarks-for-memory-core-evaluation
related_docs:
  - docs/evaluation/memory-evaluation.md
last_reviewed: 2026-12-11
---

# 记忆评测集调研

## 1. 研究问题与取证方法

**问题**：HiveMemory 的记忆核心要用公开评测集检验，有哪些候选？它们各测什么、规模与发布方式怎样、有哪些已知问题？

**范围**：
- 对话记忆的评测集；
- 专门建模 agent 工作流的评测集；
- 没有标注、但可以作为回放输入的 agent 轨迹数据。

**取证**：
- 依据论文摘要与数据页整理，检索于 2026-11-16。没有读全文，也没有复现其中的任何数字。
- MERIT 一行另按它的代码仓库核对过（2026-12-10）。
- 表中“已知问题”一栏另有出处的，给出链接。

HiveMemory 选用了哪些评测集、结果怎样，见[记忆评测](../evaluation/memory-evaluation.md)。

## 2. 对话记忆

| 评测集 | 测什么 | 规模与发布 | 已知问题 |
|:---|:---|:---|:---|
| [LongMemEval](https://arxiv.org/abs/2410.10813)（ICLR 2025） | 信息抽取、跨会话推理、时间推理、知识更新、拒答五种能力 | 500 题；每题一份独立的历史，S 版约 40 次会话、约 115k token，M 版约 500 次会话；数据与代码公开 | 论文中长上下文模型在 S 版上下降 30%–60%，“全部历史直接交给模型”是现成的对照 |
| [LoCoMo](https://arxiv.org/abs/2402.17753) | 长对话问答：单跳、多跳、时间、开放域与对抗 | 10 段对话，每段约 300 轮、最多 35 次会话；公开 | 一份独立[审计](https://penfieldlabs.substack.com/p/we-audited-locomo-64-of-the-answer)称 1,540 道非对抗题中 6.4% 的答案有误，LLM 判分偏宽；各家记忆厂商对彼此的分数有[争议](https://blog.getzep.com/lies-damn-lies-statistics-is-mem0-really-sota-in-agent-memory/) |
| [HaluMem](https://arxiv.org/abs/2511.03506) | 逐个环节打分：抽取（完整度、准确度）、更新（幻觉率）、问答 | Medium 与 Long 两版，各 20 个用户、14,948 个标注的记忆要点、3,467 题，Long 版每个用户约 1M token；[Hugging Face](https://huggingface.co/datasets/IAAR-Shanghai/HaluMem) 发布，英文，许可 CC-BY-NC-ND | 记忆要点的粒度与 HiveMemory 的记忆不同，对照要靠模型判断 |
| [MemoryAgentBench](https://arxiv.org/abs/2507.05257)（ICLR 2026） | 准确检索、部署中学习、长程理解、冲突消解（FactConsolidation） | Hugging Face 发布 | — |

## 3. agent 工作流

| 评测集 | 测什么 | 发布 |
|:---|:---|:---|
| [MemoryArena](https://arxiv.org/abs/2602.16313)（ICML 2026） | 多次会话、子任务互相依赖：组合网购、渐进搜索、团体旅行规划、形式推理；按任务完成度打分，不按答题；在 LoCoMo 上接近满分的系统在这里成功率很低 | 数据在 Hugging Face（CC-BY-4.0），代码在 GitHub（[项目页](https://memoryarena.github.io)） |
| [MEMTRACK](https://arxiv.org/abs/2510.01353)（Patronus，NeurIPS 2025 workshop） | 模拟软件团队：Slack、Linear、Git 之间按时间线交错发生的事件，含噪声、冲突与相互引用；按正确率、效率与冗余打分，GPT-5 的正确率约 60% | 47 个实例（据二手摘要）；数据经 Google Drive 发布，需要搭它的环境 |
| [DreamBench-SWE](https://arxiv.org/abs/2608.20664)（2026-08） | 多次编码会话，后面的任务依赖前面会话中推不出来的细节，并检查是否用了过时的记忆；由可执行的隐藏测试判分 | 代码在 GitHub 发布；单作者 |
| [VibeMemBench](https://arxiv.org/abs/2609.23570)（2026-09） | 记忆系统能否帮编码 agent 在真实仓库上完成任务；4 个记忆系统与 3 个求解器的 12 种组合中，11 种不如不用记忆 | 没有找到发布的数据 |
| [SWE-ContextBench](https://arxiv.org/abs/2602.08316)（2026-02） | 相关的 SWE-Bench 任务组成序列，看能否复用此前轨迹中的经验 | 论文 |
| [MERIT](https://arxiv.org/abs/2609.05441)（2026-09） | 带工具的 agent 按世界的最终状态判成败，并计量每次记忆操作的成本；检索到正确值之后，agent 只有约 55% 的情况据此行动 | 代码、全部结果与轨迹在 [GitHub](https://github.com/smshweta/merit-bench) 发布（MIT）；只需要 Python 与 SQLite（2026-12-10 按仓库核对） |

**没有标注的轨迹数据**：例如 [Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces)，约 20.7 万条 OpenHands 与 SWE-agent 轨迹。它们没有题目，可以作为回放的输入，检验被动生成在 owner 自己的会话之外产出什么；但都是自动运行的单个任务，没有真人参与，也不跨会话。

## 4. 对 HiveMemory 的适配分析

- **HaluMem 的标准答案与生成者的旁观者原则相反**：它把助手按用户档案说出的内容算作用户的事实，而 HiveMemory 的生成者不把只出现在助手话里的内容写成用户的事实。在三个用户的前 20 次会话中，这类要点约占更新要点的四成，在它的完整度与更新判法中多计为遗漏或幻觉。这一条是接入之后在数据上核对的，不是摘要中的信息。
- **HaluMem 官方的准确度判法不适合长文记忆**：它按会话、整条判一条记忆。HiveMemory 修订与合并过的记忆带着此前会话的内容，在这种判法下几乎必然只得一半分。HiveMemory 改为按原子事实判最终的库，官方判法只用于与论文对照。这一条也是接入之后核对的。
- **按任务成败判分的评测集更接近 HiveMemory 的方向**：MemoryArena、DreamBench-SWE 与 MERIT 判的是 agent 用了记忆之后有没有把事做成，对应统一对话与长程 agent 工作的方向。其中只有 MERIT 的环境不用搭外部服务；DreamBench-SWE 的场景最接近 owner 日常的编码会话。
- **原始时间**：这些评测集的会话都带日期，HiveMemory 的 Import Bus 一轮没有时间字段，依赖日期的题接入时会失真。

## 5. 仍需验证的

- 各评测集论文中的数字都没有复现，也没有读全文。
- MEMTRACK 的实例数来自二手摘要；VibeMemBench 与 SWE-ContextBench 没有找到可用的数据。
- 许可：除 HaluMem（CC-BY-NC-ND）、MemoryArena（CC-BY-4.0）与 MERIT（MIT）之外，接入前要逐个核对。
