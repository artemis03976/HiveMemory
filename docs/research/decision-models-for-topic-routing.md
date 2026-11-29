---
title: Decision Model 技术调研与 HiveMemory 话题路由评估
status: baseline
owner: gateway
scope: typed-decision-models-and-topic-routing
snapshot_at: 2026-11-29
source_commit: 86ab646dbde9463edd573bd3f0892d70907e9e8f
last_reviewed: 2026-11-29
related_docs:
  - docs/gateway/analysis.md
  - docs/architecture/short-term-memory.md
  - docs/system/import-bus.md
  - docs/todo/cross-conversation-topic-placement.md
---

# Decision Model 技术调研与 HiveMemory 话题路由评估

**值得先验证的用法，是让决策模型从本轮可见的话题中选出确实在延续的工作。** HiveMemory v0.8.1 的随附配置每个 Workspace 最多驻留 5 个话题，加上“新话题”，恰好构成一道小规模单选题。决策模型还能给出各候选的概率，使我们有机会识别难例。它能否提升准确度，取决于模型能不能分清“同一件事”和“用了相同的词”，也取决于正确话题是否在候选中、话题描述是否足够新。

TypeSafe 的 **Jev 1.14**、Google 的 **Gemini Decision 1** 和 OpenAI 的 **GPT-6 Luna 经 Decisions API** 都能直接做这道选择题。现行路由还要给新话题拟标题和摘要，单选接口只能完成其中的选择。本文建议用相同的历史输入对照现行路由，先看误并、误拆和跨会话续接，再看速度与费用。[TypeSafe 模型目录](https://docs.typesafe.ai/models) · [Google 模型卡](https://aistudio.google.com/docs/models/gemini-decision-1) · [OpenAI Decisions 指南](https://developers.openai.com/api/docs/guides/decisions)

取证截至 **2026-11-29**。厂商接口、价格和发布状态取自官方文档，实验数字标明原评测者及任务。项目侧以发布标签 `v0.8.1` 为基线，核对源码、配置、11 月 3 日误并案例的本地证据和 Gateway 定向测试。此次没有向厂商发送项目会话、调用付费模型或跑标注集，因而没有三家在 HiveMemory 上的准确率、时延或排名。

## 1. 模型究竟做了什么

调用方给出一份材料、一个问题和本次允许的答案。例如，材料是“继续查昨天那次退款为什么入错账”，选项可以是“支付对账”“退货物流”“新话题”。模型对这几个选项同时给分，返回首选和概率分布。下次调用可以给它完全不同的话题。即使训练时没见过某个话题 ID，模型也能读本次附带的描述来理解选项。这使它能处理不断建立和退役的话题。[TypeSafe Choice 文档](https://docs.typesafe.ai/primitives/choice) · [Gemini Decisions 文档](https://aistudio.google.com/docs/decisions-api)

| 问题形态 | 得到什么 | 在话题路由里能回答什么 |
|:---|:---|:---|
| 单选 Choice | 一个候选和所有候选的相对概率 | “本轮延续哪项工作，还是应该新建？”同时比较两个相近话题，最贴近实际决策。 |
| 是非判断 Noul / Predicate | 一个命题成立的估计概率 | “已有候选里是否有明确延续？”可用来检验模型是否过于偏向匹配旧话题。逐话题独立提问可能得到多个“是”，还需要消解冲突。 |
| 有序评分 Score | 按事先定义的等级打分，可带各等级概率 | 可对“续接证据有多强”作辅助分析。几道独立评分没有天然统一的选择阈值。 |

**为什么快。** 生成式路由器要依次写出 JSON 中的 ID、理由，必要时还要写标题和摘要。针对选择优化的模型可以读一次输入，在有限答案上直接计算分数，省去逐词写答案的时间。约束通用 LLM 输出合法枚举也能消除很多格式错误。决策端点还会返回候选分布，并能针对这种工作优化推理。返回格式合法只保证选项在菜单里，语义归错仍然可能发生。[Google 发布说明](https://blog.google/innovation-and-ai/technology/developers-tools/gemini-decisions-api/) · [OpenAI Decisions 指南](https://developers.openai.com/api/docs/guides/decisions)

**相同接口可以来自不同技术。** TypeSafe 将自己的训练方法称为 RLCD（Reinforcement Learning for Calibrated Decisions），目标是让模型在可判定任务上如实给出不确定性，完整训练配方和权重未公开。Perplexity 公布了另一条路线，用有标签的数据训练分类模型，再让较小模型学习教师给各备选答案的整份分布。研究者还演示过保留通用 LLM 的结构，共享一次输入计算，并行算出各个候选编号作为答案后缀的概率，再归一化。可见，比较闭源服务时能核验的是接口与实测表现，不能从相似的返回值倒推内部架构。[TypeSafe 发布说明](https://typesafe.ai/blog/introducing-system-one-models-and-jev) · [Perplexity 训练报告](https://www.perplexity.ai/en-GB/hub/blog/perplexity-decider) · [LLM-as-Jev，v3，§3](https://arxiv.org/html/2610.02076v3)

**怎样读概率。** 如果长期来看，模型把首选概率报在 0.8 左右的样本中约八成选对，这一档才称得上校准良好。首选概率与接口另给的 `confidence` 容易混用。Jev 的 Choice 置信度概括整份分布的集中程度。Google 将 Choice 置信度定义为首选概率。OpenAI 同时返回分布和独立字段，并要求用应用标签确定阈值。比较三家时应从分布提取首选概率，另记第一、第二名之差，再分别检验它们对本项目错误的预测能力。候选少了一项时，剩余选项照样可以分完全部概率。[Jev 置信度定义](https://docs.typesafe.ai/confidence) · [Google 答案语义](https://aistudio.google.com/docs/decisions-api) · [OpenAI 答案解释](https://developers.openai.com/api/docs/guides/decisions)

## 2. 三个主要服务与一个可自托管的对照

下表是证据日期的公开报价。金额均为美元／百万输入 token，按普通、未缓存的付费用量比较，三家的决策输出均不另收输出 token 费用。

| 服务与发布依据 | 可核实的决策接口 | 与 HiveMemory 有关的取舍 |
|:---|:---|:---|
| TypeSafe **Jev 1.14**，2026-10-14 发布，可固定 `jev-1.14.0` | 向 `POST /v1/systemone` 提交 `state` 和题目。Choice 通过 `criteria` 给出名称和描述，最多 255 项。默认整请求 64k、单题连同材料 32k token。**$0.042**。 | 适合作为低成本首个对照。厂商特别提示选项顺序、间接指代和长上下文会影响质量。对“以上皆非”有疑虑时，还给出了独立询问是否匹配的做法，值得与单选做对照。[模型与定价](https://docs.typesafe.ai/models) · [Choice](https://docs.typesafe.ai/primitives/choice) · [已知局限](https://docs.typesafe.ai/model-jaggedness) |
| Google **Gemini Decision 1**，2026-11-11 发布，模型 ID 为 `gemini-decision-1` | 通过 Gemini API 的 `POST /v1beta/decisions` 调用。Choice 有 2–255 项，共享输入上限 262,144 token，单请求最多 1,000 道独立题。**$0.10**。 | 单次前向计算，支持文本、图像、音频、视频、PDF。Google 报告在所测的不超过 16k token 的上下文上端到端延迟约 150–250 ms。最大上下文和本地网络的 P95 都需要另测。当前路由只用文本。服务会按选项键排序，检验位置偏差时需要交换“键与话题”的对应。[发布与测速条件](https://blog.google/innovation-and-ai/technology/developers-tools/gemini-decisions-api/) · [模型卡](https://aistudio.google.com/docs/models/gemini-decision-1) · [接口规则](https://aistudio.google.com/docs/decisions-api) |
| OpenAI **Decisions API + GPT-6 Luna**，2026-10-22 正式可用，指南列出的支持模型是 `gpt-6-luna` | `POST /v1/decisions` 接受文本、图像和 JSON。`questions` 中一题 Choice 有 2–255 个唯一值，可附描述。单请求 1–400 道题。**$0.10**。 | 能直接表达一轮的结构化材料，也可能返回 `refusal`，应用必须识别回答类型。官方“约快 10 倍”的参照是 Responses API。缓存、长上下文和区域处理会影响费用。在现有聊天客户端里换模型 ID 并不会切到该端点。[发布日志](https://developers.openai.com/api/docs/changelog) · [Decisions 指南与定价](https://developers.openai.com/api/docs/guides/decisions) · [请求契约](https://developers.openai.com/api/reference/resources/decisions/methods/create) |

另有两个有实际意义的参照。**Microsoft-Decision-1.1** 于 2026-11-17 在 Microsoft Foundry 正式可用，Global Standard 标价 $0.042／百万 token，适合已有 Foundry 部署的团队。**Perplexity Decider v1.3 / Flash v1.3** 同时提供托管接口和 Apache 2.0 开放权重。若会话文本必须留在本地，Flash 是可以实际部署再测的候选，成本需要计入硬件、常驻内存和并发利用率。[Microsoft 发布说明](https://commandline.microsoft.com/microsoft-decision-model-ga/) · [Perplexity 发布说明](https://www.perplexity.ai/en-GB/hub/blog/perplexity-decider) · [Perplexity 模型卡](https://huggingface.co/perplexity-ai/pplx-decider-v1.3)

**价格的量级。** 假设 1,000 个有候选的轮次，每轮连同问题和候选共计 2,000 个计费输入 token，仅一次决策调用约为 Jev **$0.084**、Google 或 OpenAI **$0.20**。这是按上表报价计算的示例。真实比较需要用各服务返回的计费量，加上新话题命名和难例复判。相同中文文本在各模型上的 token 数也可能不同。这个规模下，应优先看一次误并会把多少后续工作带进错误的话题。

## 3. 哪些外部实验可以借鉴

| 实验与观察 | 对路由评估的启发 |
|:---|:---|
| Wang 等在可程序判分的受控实验中测试 **Jev 1.13.0**。从最长 20k token 的材料、最多 64 个选项里找一条明确记录，模型能全选对。换成需要综合同一对象 16 次更新的任务，准确率降至 53%–80%。在最长 4k 的一组子实验中，用首选概率识别模型自身错误的 AUROC 为 0.83。给它过期摘要后，识别错误的 AUROC 为 0.53，接近随机。[论文全文，§3–5、图 3/6](https://arxiv.org/html/2610.24929v1) | 对象、目标和当前步骤都写得清楚时，话题选择很有希望。项目恰好会把最新一条进展的节选送入路由，若节选已经过时，高分也可能表示模型确信了错误的描述。应单独统计这一组。 |
| Li 与 Wagle 在固定的 77 类银行意图数据 Banking77 上，用免训练的 4B 模型和候选后缀打分取得 69.0% 零样本准确率。作者也观察到微调收益随骨干大小和任务而变。[LLM-as-Jev，v3，§4](https://arxiv.org/html/2610.02076v3) | 固定意图库已有明确的类别定义。HiveMemory 的候选会退出、会改写进展，也可能重名。该结果支持设置一个低成本分类对照，无法换算成本项目的准确率。 |
| Artificial Analysis 的 Decision Index 把答对与概率质量一起计分，还用 AA-Symmetry 检验选项换位、换标签等语义等价的变形。评测对象包括工具调用、文档和知识题。[评测方方法](https://artificialanalysis.ai/methodology/decision-index) | 可借用它的换位试验和校准指标。榜单没有测同一 Workspace 内两段会话是否在推进同一工作，也没有计入错并后的进展记录和沉淀。 |

这些证据分别来自论文作者与基准维护者，未在本项目复现。尤其要区分旧版 Jev 的受控结果、厂商的接口上限和 v0.8.1 实际可供模型判断的材料。

## 4. 在 v0.8.1 中能接住哪一段

**一次模型判断能看到什么。** Gateway 通过 Patchouli 取得当前 Workspace 中可见的活跃话题快照，默认不含空话题。每项给出 ID、标题、话题摘要，有进展记录时再附最近一条的前 200 字符（超长加省略号）。路由读取本轮用户消息和最近会话轮次（默认最多 3 轮用户／助手文本）。上一轮的 `topic_id` 供确定性续接使用，不渲染进提示词。系统在选定已有话题后才读取它的完整话题数据。给每个供应商比较时，应固定在这个时点和这些信息上。[Gateway 分析](../gateway/analysis.md) · [候选来源](../../src/hivememory/gateway/context.py) · [路由器](../../src/hivememory/engines/gateway/topic_router.py) · [节选规则](../../src/hivememory/core/models/topic.py)

**为什么错一次会影响后面。** 仓库留有一个 v0.8.1 发布前的实际案例。dsh 新会话要求用 repo-deep-dive 调研 dsh-agent-soul，另一个 Claude Code 话题讨论的是 dsh 调研记忆质量和 repo-deep-dive 工具改进。首轮被并入后者，沉淀时 4 轮 Claude Code 与 1 轮 dsh 进入了同一份材料。历史问题记录还列出 9 条主动写入的贡献者多了 Claude Code。今天跨会话继续同一项工作仍是预期行为。判断归属时，需要看工作对象、目标和前后动作是否接得上。把真实延续拆成新话题同样会切断按话题读取进展的连续性，并占用有限的驻留名额。[历史案例与证据入口](../todo/cross-conversation-topic-placement.md) · [短期记忆](../architecture/short-term-memory.md)

以下是根据历史案例构造的一对评测题。两题共用候选“评估 dsh 调研记忆质量并改进 repo-deep-dive”，假定其余候选都无关。表内是人工预期，没有模型输出。

| 新会话首轮的用户消息 | 预期归属 | 决定性线索 |
|:---|:---|:---|
| “用 repo-deep-dive 调研 dsh-agent-soul 的实现。” | 新话题 | 工具相同，交付物变成了对另一个对象的实现调研。 |
| “接着昨天那次 dsh 调研，把漏掉来源的记忆样例补进 repo-deep-dive 的评估。” | 续接已有话题 | 延续了原先的评估对象、已发现的问题和下一项动作，换 harness 不影响归属。 |

**可以单独试验的决策。** 对每个含候选、需要语义判断的轮次，用一个 Choice 比较全部可见候选和 `NEW_TOPIC`，把话题描述放入选项，把本轮消息及最近轮次作为共享材料。题目要说清“是否延续同一项工作”，并允许在没有匹配时新建。本地把选项映射回本轮候选 ID，检查它属于本次快照。实际的话题确认、建立、归属校验、交互提交仍由 v0.8.1 的所有者执行。同一外部轮次若已在写入或读当前话题时确定归属，导入时应沿用该结果。[路由与建题边界](../gateway/analysis.md) · [Import Bus](../system/import-bus.md)

| 本轮情况 | 对照实验如何保留现行行为 |
|:---|:---|
| 已有话题且选择证据强 | 这是最容易独立采用的结果。现行引擎在此只需返回候选 ID，可以省下生成理由的调用。 |
| 选择 `NEW_TOPIC`，或候选正常读取但为空 | 正常模型路径要求非空新标题和一句摘要，供下一轮辨认话题。可以用现行生成式路由处理整轮，候选为空时直接进入这一步。若要锁定 Decision Model 的新建选择，应单独测只生成标题／摘要的做法及失败语义。两种结果在实验中分别记账。 |
| 两个旧话题很接近、是否新建拿不准 | 可以让现行路由独立复判，用同一份输入统计复判挽回或新增了多少错误。低置信表示证据不足，本身不等于 `NEW_TOPIC`。 |
| 明确指定话题、空消息续作、已确定归属的回流 | 沿用确定性路径，分别核对，排除于模型准确率分母。指定不可用的话题会失败。空消息优先续接仍在候选中的上一轮话题，否则新建。 |
| 提供商拒答、预期调用失败或超时 | 与正常预测分开计数。在既有时限内处理。路由能力失败时，上一轮话题仍在候选中就续接，否则按新话题兜底（可无标题和摘要）。候选读取故障也独立记录。程序错误、授权错误及取消仍须传播。 |

假如 Jev 正确地把上面的 dsh 调研判成新题，随后让原路由重新选一次，原路由仍可能把它并回旧题。只放行“高把握续接”的策略可以节省调用，却未必能修复已知误并。因此，若盲测发现收益主要来自识别真正的新任务，应另比较“高把握新建就固定该选择，只请生成模型命名”。评估要以最终落位计分，并检查生成的标题与摘要能否让后续轮次认回该话题。

随附配置的 `gateway.llm` 用 `deepseek-chat`，话题选择与后续查询分析共享这项配置。当前引擎调用聊天补全并解析 JSON。因而**单改模型名无法公平试验这项技术**。最小比较可以在离线回放中只替换“给定候选与材料，作出选择”这一步。主动聊天的查询理解、被动导入只取话题、Patchouli 维护进展与沉淀，都有各自的职责。[随附配置](../../configs/config.yaml) · [路由引擎](../../src/hivememory/engines/gateway/topic_router.py) · [工作流分支与兜底](../../src/hivememory/gateway/workflow/topology.py)

## 5. 怎样判断值得接入

每个样本保存决策发生时的本轮输入、当时可见的完整候选菜单及进展节选、当时可得的最近轮次、入口和路由结果。由人工根据实际工作对象和目标标注可接受的话题或新建，并单列“当时信息不足以唯一判断”。历史路由结果只作基线预测，拿它当真值会让旧误并永远被算对。若只能拿到结算后的话题、事后生成的进展或本轮后半段的工具结果，将该例列为案例分析，不能用这些材料冒充当时的输入。跨会话延续的同一项工作整体放进同一数据分组，留出较晚的独立工作做盲测。

建议保留自然流量的发生比例，另做一份难例集，分别报结果。难例至少覆盖同词不同任务、跨 harness 真续接、同会话突然换题、两个近似旧话题、中文“继续／那个”与中英混合、进展过时或为空、正确旧话题已退役。后者单报**候选覆盖率**（人工判为应续接的轮次中，正确旧话题仍在菜单的比例）。目标缺席时可以按现有契约正确选新，同时记录一次历史连续性损失，便能看出该改善候选供给还是模型判断。

| 对照 | 回答的问题 |
|:---|:---|
| 常规语义轮次也一律“上一轮仍可见就续接，否则新建” | 只靠相邻轮次连续性能拿到几分？可暴露被大量简单续接掩盖的错误。它是实验基线，生产中这条规则只用于相应的确定性或故障路径。 |
| 发布版本的生成式路由，以及在同一生成模型上明确加入“同一工作”判据的版本 | 分开衡量“规则说清楚了”和“模型换了”的收益。记录实际解析到的模型版本、提示词、超时和退化结果。 |
| Jev 1.14、Gemini Decision 1、GPT-6 Luna Decisions，各做一道相同 Choice | 在相同菜单、相同信息和人工标注上比较原始选择。交换选项顺序及临时键与话题的映射再跑一次，观察同一案例是否翻转。 |
| 用独立校准集选出“高把握的已有话题直接采用，其余交回现行路由”的阈值 | 同时报直接采用的覆盖率、该部分的误并率、复判次数和最终全量结果。另以同输入去掉进展节选做成对比较，可查出提升或退步是否来自输入。 |
| 同时允许锁定高把握的 `NEW_TOPIC`，复用同一生成模型命名 | 与上一行做成对比较，统计从误并恢复的新建、被错误拆开的续接、标题摘要缺失及新建整轮耗时。低把握的样本仍交回现行路由。 |

### 评估指标

- 用**精确话题命中率**衡量归属质量，给出可唯一判定且正确选项可选的样本数。将“本应新建却并入旧题”“应续接却新建”“应续接 A 却落进 B”三种错误分开计数。同时给出“模型决定续接的轮次里有多少续错”和“真正跨会话延续的轮次里有多少续对”。前者衡量污染，后者防止靠一味新建取胜。
- 用保留真实频率的盲测集检验**不确定性**。画出“自动接受比例—误并率”曲线，按首选概率分箱核对实际正确率。新话题、中文首轮、相似旧题及过期进展分别检查。各模型各自选阈值，盲测前冻结。给成对差值按独立工作分组估计区间并报告错例数。少量难例零误并仍然不足以判断总体风险。
- 按每千次完整路由估算**成本**，包含决策、命名、复判和实际发生的重试。分别报告已有话题直接通过、回到生成式路由、新建三类的调用次数及端到端 P50/P95、超时率和故障兜底率。v0.8.1 默认话题步骤预算为 3 秒，整次 Gateway 为 8 秒，串行复判和命名共享剩余时间。[Gateway 默认时限](../../src/hivememory/config/gateway.py)
- 检验**对短期记忆的影响**需要观察错误如何累积。另选多轮轨迹按原时间顺序回放（保留同一 Workspace 各会话的交错），让每套策略产生自己的后续候选和新题描述。观察无关交互混入同一话题、同一工作散落几个话题，以及进展记录是否仍能接回原任务。把第一处路由错误和后续受影响轮次分开。

**采纳判断。** 最有说服力的结果，是在相近的真实跨会话续接率下，相对于现行路由稳定减少误并，且加上复判与命名后仍满足时间预算。如果只有明确续接的子集达到这个条件，应用范围就限于该子集。如果改进判据后的现行路由取得同样收益，优先采用更简单的改动。如果错误集中在候选缺失或进展失真，下一项工作应针对话题可见性或描述质量。跨会话判据的现有项目入口是[跨会话话题归属 Todo](../todo/cross-conversation-topic-placement.md)。

**本地核验。** 对发布标签与当前检出的 Gateway 相关源码核对后，运行 `pytest tests/unit/engines/gateway/test_topic_router.py tests/unit/gateway/test_workflow.py tests/unit/prompts/test_gateway_prompt.py -q`，36 项通过，覆盖候选约束、新题元数据、指定话题、空消息、被动导入、失败续接及提示词材料。这些是行为契约测试。真实语义质量、厂商端点在部署网络中的可用性和整体收益仍待上述回放验证。[路由器测试](../../tests/unit/engines/gateway/test_topic_router.py) · [工作流测试](../../tests/unit/gateway/test_workflow.py) · [提示词测试](../../tests/unit/prompts/test_gateway_prompt.py)
