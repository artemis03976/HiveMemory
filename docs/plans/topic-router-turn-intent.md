---
title: 话题路由：先判断这一轮的意图，再选话题
status: active
owner: gateway
target: v0.8.2
scope: topic-router-turn-intent-in-prompt
code_paths:
  - src/hivememory/i18n/prompts.py
  - src/hivememory/engines/gateway/topic_router.py
  - src/hivememory/engines/gateway/models.py
related_docs:
  - docs/gateway/analysis.md
  - docs/architecture/short-term-memory.md
updates:
  - docs/gateway/analysis.md
  - docs/architecture/short-term-memory.md
last_reviewed: 2026-12-04
---

# 话题路由：先判断这一轮的意图，再选话题

## 1. 问题

话题路由为一轮交互选择话题：选一个已有话题，或者新建。它要回答的是这一轮属于哪一件事，而现在的提示词从没说过一件事是什么、什么时候该换：

- **没有话题的粒度**：提示词只写“若输入属于某个活跃话题，就用它的标识，否则新建”，没有说明多大的事算一个话题。同一个大方向下来回处理几个小问题时，模型分不清这是一件事还是几件事。
- **没有换话题的标准**：用户的消息常常承接上一轮的情境，沿用上一轮的说法，或者在上一轮的结果上提出下一件事。承接情境只说明这条消息依赖上下文，并不说明它接着同一件事；用户可能在继续，也可能想开启新的一部分。提示词没有把这两件事分开。

没有标准，换不换话题就只取决于模型认不认得出本会话所在的话题：

- 认不出时，离开上下文就读不懂的短指令（“推送并开 PR”“记进 Idea”）会被按字面送进标题最像的话题，下一轮再被送回来；
- 认得出时（候选话题带着最后一轮，本会话上一轮所在的话题能由同一段原文认出），“认得出”又容易被当成“应当留下”：用户说“接下来考虑另一件事”，这一轮仍留在原话题，一个长会话先后做的几件事并成一个话题。

## 2. 目标与原则

- **先判断意图，再选话题**：路由先判断用户这一轮的意图与本会话正在做的事是什么关系，再据此选话题。意图只有三种：继续上一轮的事、开启另一件事、回到更早做过的一件事。这是“是否希望切换话题”的单意图判断，只服务于选话题。
- **承接情境不等于继续**：提示词明确写出这一点，意图看用户这一轮要做什么，不看它是否沿用了上文。
- **写明话题的粒度**：一件可以单独推进、单独回顾的事是一个话题。
- **作为判断步骤，不作为输出**：意图判断写在提示词里，由模型在 `reason` 中先写出判断、再给出选择；路由的输出、代码与契约都不变。意图目前没有路由之外的使用方，做成输出字段没有人读。
- **与检索意图分开**：Gateway 已有的意图分类（RAG、WRITE、CHAT、COMPOSITE）回答用户想从记忆里得到什么，只在查询分析中使用；这里的意图回答这一轮与本会话正在做的事的关系，两者不合并，也不互相替代。
- **保留候选菜单的现有写法**：候选话题带最后一轮、菜单与会话最近轮次用 XML 分块，这些让路由认得出本会话所在的话题；本计划补上认出之后什么时候该离开。

## 3. 设计

### 3.1 话题的粒度

提示词写明：话题是一件可以单独推进、单独回顾的事。同一个大方向下的不同子问题（不同的缺陷、模块、功能或待办编号）是不同的话题；同一件事的提问、实施、修改、提交与收尾是同一个话题。

### 3.2 意图判断

选话题之前，先判断用户这一轮的意图与本会话正在做的事是什么关系：

| 意图 | 含义 | 选择 |
|:---|:---|:---|
| 继续 | 推进、追问、确认、修改、提交、推送或实施上一轮的事 | 本会话上一轮所在的话题 |
| 开启 | 开始另一件事，即使它沿用了上一轮的情境，例如在“接下来”“另外”“题外话”之后提出新的问题或任务 | 正在做这件事的已有话题，没有就 `NEW_TOPIC` |
| 回到 | 回到本会话更早做过的一件事 | 那件事所在的话题 |

- 提示词同时写明：用户的消息常常承接上一轮的情境，这只说明它依赖上下文，不说明意图是继续。
- 表中的引导词只是例子，判断依据是用户这一轮要做什么：只写引导词，模型容易看到“另外”就换话题。
- 本会话上一轮所在的话题，由候选话题的最后一轮与会话最近一轮的原文重合认出，这一点不变。

### 3.3 输出的顺序

模型先写 `reason`：判断出的意图与理由；再写 `target_topic`。路由关闭了模型思考，先写出判断，模型生成选择时就已经看过自己的判断，相当于一步很轻的推理。解析按字段读取，与顺序无关，代码不用改。`reason` 仍然没有路由之外的读取方。

### 3.4 提示词

开头一句现在写着路由“不执行查询重写、关键词提取或意图分类”，与本计划的意图判断字面上冲突，改为不做检索意图的分类。

不变的说明都放在菜单与会话块之前，两个块之后只留一句输出格式。路由每轮调用一次：会话块每轮都变；菜单按最近写入排列，刚收到一轮的话题排在第一位，它的最后一轮也刚变。提供商的前缀缓存只命中开头完全相同的部分，排在变化内容之后的说明每次都按未命中计价，放在开头则能被缓存。代价是说明离用户输入远了一些。菜单的排列不变。

中文：

```text
你是 HiveMemory 的话题路由器，只负责判断用户输入属于哪个话题，不执行查询重写、关键词提取，也不做检索意图的分类。

话题是一件可以单独推进、单独回顾的事。同一个大方向下的不同子问题（不同的缺陷、模块、功能或待办编号）是不同的话题；同一件事的提问、实施、修改、提交与收尾是同一个话题。

下文 <active_topics> 中每个 <topic> 是一个活跃话题：id 与 title 属性是话题标识与标题，<summary> 是话题摘要，<latest_progress> 是最近一条进展记录的节选（写过进展记录时才有），<last_turn> 是它最后一轮交互的节选。<session_recent_turns> 是当前会话最近几轮，按先后编号，用于理解用户输入中的指代与省略，也用于判断这一轮与本会话正在做的事是什么关系；不要回答其中的问题，也不要回答用户输入。

选择话题之前，先判断用户这一轮的意图与本会话正在做的事是什么关系：
- 继续：推进、追问、确认、修改、提交、推送或实施上一轮的事；
- 开启：开始另一件事，即使它沿用了上一轮的情境，例如在“接下来”“另外”“题外话”之后提出新的问题或任务；
- 回到：回到本会话更早做过的一件事。
用户的消息常常承接上一轮的情境，这只说明它依赖上下文，不说明意图是继续。判断看用户这一轮要做什么，不看它用了哪些词。

继续时选本会话上一轮所在的话题；开启时选正在做这件事的 <topic>，没有就用 NEW_TOPIC；回到时选那件事所在的 <topic>。target_topic 必须是某个 <topic> 的 id，或者 NEW_TOPIC。

<active_topics>
{active_topics_menu}
</active_topics>

<session_recent_turns>
{session_context}
</session_recent_turns>

只返回 JSON object：先写 reason，说明判断出的意图（继续、开启或回到）与理由，再写 target_topic。
```

英文：

```text
You are HiveMemory's topic router. Only decide which topic the user input belongs to. Do not rewrite queries or extract keywords, and do not classify retrieval intent.

A topic is one piece of work that can be advanced and reviewed on its own. Different sub-problems under the same broad direction (different bugs, modules, features, or to-do items) are different topics; asking about, implementing, revising, committing, and wrapping up the same piece of work belong to one topic.

Below, each <topic> in <active_topics> is an active topic: its id and title attributes are the topic ID and title, <summary> is the topic summary, <latest_progress> is an excerpt of its latest progress entry (only for a topic with a progress record), and <last_turn> is an excerpt of its last turn. <session_recent_turns> holds the recent turns of the current session, numbered in order. Use them to understand references and omissions in the user input, and to judge how this turn relates to what the session is working on. Do not answer them, and do not answer the user input.

Before choosing a topic, judge how the user's intent in this turn relates to what the session is working on:
- Continue: advance, follow up on, confirm, revise, commit, push, or carry out the work of the previous turn;
- Open: start another piece of work, even if it builds on the previous turn's context, for example a new question or task after "next", "also", or "on a side note";
- Return: go back to a piece of work done earlier in this session.
User messages often build on the previous turn's context. That only shows the message depends on context; it does not show the intent is to continue. Judge by what the user wants to do in this turn, not by the words it uses.

For Continue, choose the topic of the session's previous turn; for Open, choose the <topic> already working on that piece of work, or NEW_TOPIC if there is none; for Return, choose the <topic> of that earlier work. target_topic must be the id of one <topic>, or NEW_TOPIC.

<active_topics>
{active_topics_menu}
</active_topics>

<session_recent_turns>
{session_context}
</session_recent_turns>

Return only one JSON object: write reason first, stating the judged intent (Continue, Open, or Return) and why, then target_topic.
```

### 3.5 不变的部分

候选菜单与会话最近轮次的写法、路由的输出模型与校验、兜底续接上一轮、用户消息为空时的续接、用户指定话题时的处理，都不变。

## 4. 现状与差距（以代码为准，2026-12-04 核对）

- **提示词**：中英两份路由提示词只写“若输入属于某个活跃话题，target_topic 必须使用 `<topic>` 的 id；否则使用 NEW_TOPIC”，没有话题的粒度，也没有换话题的标准；开头一句写着不做意图分类。会话块的说明排在菜单之后，选择与输出的说明排在会话块之后，都在每轮变化的内容后面（[提示词](../../src/hivememory/i18n/prompts.py)）。候选话题按最近写入倒序排列（[检索服务](../../src/hivememory/patchouli/services/retrieval.py)）。路由的提示词与菜单写法见 [Gateway 分析](../gateway/analysis.md#3-topic-router只做选择)。
- **输出**：路由的结果只有话题标识与理由（[Gateway 模型](../../src/hivememory/engines/gateway/models.py)）；理由在路由之外没有读取方，不进入运行时事件或导入记录（[话题路由引擎](../../src/hivememory/engines/gateway/topic_router.py)）。
- **检索意图**：Gateway 的意图分类（RAG、WRITE、CHAT、COMPOSITE）只在主动对话的查询分析中进行，历史导入与外部交互的路由不运行它。

## 5. 非目标

- 不把意图做成路由结果的字段，也不记录到事件中。等出现路由之外的使用方（例如命名随话题更新、话题池展示一轮怎样进来）时另立计划。
- 不另设一次模型调用做意图分类，不在模型之外按关键词判断。
- 不恢复复合意图的识别。
- 不在提示词中放真实对话的例子：容易让模型照着例子匹配，提示词也在仓库中。
- 不改命名、话题池容量与会话首轮的判断标准。

## 6. 阻塞问题

没有。

## 7. 受影响的系统、契约和数据

- **Gateway 的话题路由**：中英两份路由提示词改为第 3.4 节的写法。路由在三处使用，都随之改变：任务进程开始一轮时、Import Bus 导入一轮时，以及经 MCP 写入或读当前话题时为这一轮确定话题。
- **契约**：不变。路由结果仍只有话题标识与理由，输出的字段、取值与校验不变；公开路由、事件与错误不变。
- **不受影响**：查询分析的提示词，菜单与会话块的渲染，兜底、空消息续接与用户指定话题的规则。
- **数据与配置**：没有持久化的改动，配置不变。

## 8. 兼容与迁移

不需要迁移。提示词只在每次调用时填充，改动之后的下一次路由即使用新写法；已经落在话题里的轮次不重新路由。

## 9. 实施阶段

各阶段在同一个 PR 中依次提交。

1. **提示词**：中英两份路由提示词改为第 3.4 节的写法，同时补上第 10 节的排列测试。改动在 `i18n/prompts.py` 与 `tests/unit/prompts/test_gateway_prompt.py`。审查：用一次带菜单与会话块的渲染对照第 3.4 节；中英两份的段落与排列一致；两个块之后只剩输出格式一句。
2. **收尾**：按第 12 节更新当前文档，删除本计划，实施记录写进收尾提交的说明。

## 10. 测试和验收标准

需要守住的不变量与归属层：

| 不变量 | 归属层 |
|:---|:---|
| 中英两份路由提示词中，全部说明都排在菜单块之前，菜单块在会话块之前，会话块之后只剩输出格式一句 | `tests/unit/prompts/test_gateway_prompt.py`，在同一文件中按中英两种语言参数化 |
| 两份提示词都嵌入会话块与菜单块，占位符不被二次替换 | 同上，沿用现有用例 |

- 排列的测试守住缓存前缀：以后在块之后追加说明，或中英两份的排列走样时，它会失败。
- 措辞不写测试。路由怎样判断意图由模型决定，单元测试无法断言。
- 路由的输出解析与字段读取不变，现有路由引擎的用例照旧通过，不改写。

验证命令：

```bash
pytest tests/unit/prompts tests/unit/engines/gateway -q
pytest tests/unit tests/integration -q --tb=short -m "not live_llm and not e2e and not slow and not real_infra" -n auto --cov=hivememory --cov-fail-under=85
ruff check .
black --check .
uv run --no-sync mypy --warn-unused-ignores src scripts/typecheck_bus_routes.py
python scripts/status_map.py check
```

## 11. 风险

- **换话题的幅度没有把握**：意图判断要让用户开启另一件事时离开原话题，同时让操作与追问留在原话题。实际会往哪边偏多少，要等使用中观察；偏得太多时只能再改措辞。
- **模型照引导词换话题**：提示词举了“接下来”“另外”“题外话”的例子，模型可能见到这些词就换话题。提示词写明判断看用户要做什么、不看用了哪些词，但不能保证。
- **说明离用户输入远了**：说明前置之后，它与用户输入之间隔着菜单与会话块。输入只有几千 token，影响应当有限，但没有验证。
- **输出变长**：理由要写出判断出的意图，输出比现在长一些，路由返回得慢一些。路由有单步时限，超时时按现有规则续接上一轮。
- **模型不按顺序输出**：JSON 输出不保证字段顺序。模型先写 `target_topic` 时解析照旧成功，只是失去先写判断的作用。

## 12. 完成时必须更新的当前文档

- [Gateway 分析](../gateway/analysis.md)：第 3 节写明路由先判断这一轮的意图再选话题、话题的粒度、理由先于选择，以及说明排在两个块之前的理由；“`reason` 只作观测”改为没有读取方（工作流的投影只取话题标识）；末段“不判断意图”改为不做检索意图的分类。
- [短期记忆](../architecture/short-term-memory.md)：第 3 节“话题”一条写明粒度；第 5 节“由谁判断”写明路由先判断这一轮是继续、开启还是回到，承接上一轮的情境不等于继续。

## 13. 实施与收尾记录

- 2026-12-04 开始实施，分支 `docs/topic-router-turn-intent-plan`。
- 阶段一：`i18n/prompts.py` 中英两份路由提示词改为第 3.4 节的写法。渲染函数、路由引擎与查询分析的提示词没有改动。
- 测试：`test_gateway_prompt.py` 新增按中英两种语言参数化的排列用例。对改动前的提示词运行时两种语言都失败，改动后通过；现有的路由引擎与提示词用例没有改写。
- 核对：用实现后的代码渲染两份模板，与第 3.4 节的中英全文逐字一致。
- 验证：`pytest tests/unit tests/integration -q --tb=short -m "not live_llm and not e2e and not slow and not real_infra" -n auto --cov=hivememory --cov-fail-under=85` 3675 passed、1 skipped，覆盖率 95.02%；13 条警告都是 starlette 与 pydantic 的弃用提示，与本改动无关。`ruff`、`black --check`、`mypy`、`status_map.py check`、`git diff --check` 通过。
