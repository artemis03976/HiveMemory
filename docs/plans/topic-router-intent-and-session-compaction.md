---
title: 话题路由：按上下文独立性判断、单列上一轮的话题与压缩会话轮次
status: planned
owner: gateway
target: v0.8.2
depends_on: []
updates:
  - docs/gateway/analysis.md
  - docs/architecture/short-term-memory.md
  - docs/system/import-bus.md
  - docs/contracts/routes-and-events.md
  - docs/ROADMAP.md
last_reviewed: 2026-12-05
---

# 话题路由：按上下文独立性判断、单列上一轮的话题与压缩会话轮次

## 1. 问题

话题路由为每一轮交互选一个话题，写进展记录、命名与沉淀都以话题为单位读材料，所以路由把一件事拆散或把两件事混在一起，后面读到的材料就跟着散或乱。现行路由（[Gateway 分析](../gateway/analysis.md#3-topic-router只做选择)第 3 节）有三个问题：

- **换话题太轻易**：提示词没有说明多大的一件事算一个话题。同一件事的“打新包”“开 PR”“两处一起改”这类短指令，常被换到另一个话题，随后又换回来。
- **认不出本会话刚才在哪个话题**：路由只能靠候选话题的最后一轮与会话最近一轮是同一段原文来认出它；多个会话写同一个话题、或最后一轮来自别的会话时，只剩内容可比。
- **每次调用都几乎从头计费**：候选话题与会话最近几轮写在 system 提示词里，每轮都变，提供商的前缀缓存几乎命不中；会话最近几轮每段最多 2,000 字，是输入中最长、每轮都变的部分，路由的步骤超时也集中在这里。

在 2026-11-24 至 12-02 的 556 轮（32 个会话）上，从空话题池逐轮导入试验实例，现行路由与本计划的写法同一时段并行运行：

| 读数 | 现行路由 | 本计划的写法 |
|:---|---:|---:|
| 自选换话题（去已有 / 新建） | 50（43 / 7） | 10（4 / 6） |
| 来回切换 / 一轮就绕回来 | 24 / 5 | 1 / 0 |
| 只在一个话题里的会话（共 32） | 22 | 26 |
| 路由超时兜底 | 15 | 0 |
| 前缀缓存命中率 | 2.3% | 59.9% |
| 平均输入 / 输出 token | 3,799 / 77.9 | 2,390 / 35.3 |
| 路由耗时 P50 / P95（ms） | 937 / 1,266 | 703 / 984 |

同一份现行路由跑两次，自选换话题是 42 与 50、来回切换是 16 与 24；本计划的写法与它的差别远大于这个起伏。

## 2. 目标与原则

- **话题的粒度按上下文独立性判断**：把这一轮及之后的内容单独拿出来回顾或沉淀，完全不需要刚才的上下文，它才是新话题；离开刚才的上下文就说不清来龙去脉的，留在当前话题。边界模糊时留下，与话题机制最初的保守取向相同。
- **先判断这一轮做什么，再选话题**：模型先写这一轮的意图（继续、开启、回到），再写目标话题。
- **本会话上一轮所在的话题单独给出**：不让模型靠比对原文去猜。
- **不变的部分在前、每轮都变的部分在后**：固定的说明独占 system，能被前缀缓存命中；候选话题按固定的顺序排列，一个话题收到新的一轮不改变其他话题的位置。
- **截断由服务端的渲染决定**：一轮回复的节选只取正文；交给路由的长度、截断提示的写法与语言都由 HiveMemory 渲染提示词时决定，插件只上传原文。

## 3. 设计

### 3.1 提示词

system 提示词只有下面这段固定的说明，不含任何每轮都变的内容。英文设置下逐句对应。

```text
你是 HiveMemory 的话题路由器，只负责判断当前用户输入属于哪个话题，不执行查询重写、关键词提取或检索意图分类。

话题粒度：
- 离开前文也能独立推进、独立回顾的事，才是新话题；
- 同一件事的推进、追问、顺带排查、修改、提交、打包与收尾，都留在同一个话题；
- 边界模糊时，优先留在当前话题，不轻易拆碎。

输入结构（位于 user 消息中）：
- <other_topics>：其他活跃话题（按固定顺序排列，仅作候选）；
- <session_prev_topic>：本会话上一轮所在的话题（会话首轮或该话题已离开池时无此块）；
- <session_recent_turns>：本会话最近几轮，仅用于理解指代与判断延续，不要回答；
- <current_input>：本轮用户输入，不要回答。

判断步骤：
先判断本轮意图（intent）：
- continue：继续 <session_prev_topic> 的事，包括推进、追问、确认、顺带排查、修改、提交、推送、打包与收尾，或离开前文读不懂的短指令；
- open：开启一件离开前文也能独立推进、独立回顾的新事（例如明确转向另一项任务、另一话题或题外话）；
- return：明确回到 <other_topics> 中的某件旧事。

选择规则：
- continue 时，target_topic 必须选 <session_prev_topic> 的 id；
- open 时，若 <other_topics> 已有正在做这件事的话题则选其 id，否则选 NEW_TOPIC；
- return 时，选 <other_topics> 中对应话题的 id；
- 没有 <session_prev_topic> 时（如会话首轮），只能选 open 或 return，从 <other_topics> 中选对应 id，没有正在做同一件事的就选 NEW_TOPIC。

只输出一行合法 JSON，先写 intent 再写 target_topic，不要输出其他字段、解释或代码块：
{"intent":"continue|open|return","target_topic":"<topic_id或NEW_TOPIC>"}
```

### 3.2 user 消息的排布

每轮都变的材料按下面的顺序写进 user 消息。没有上一轮所在的话题时，`<session_prev_topic>` 一块整个省去；`<other_topics>` 或会话最近几轮为空时写“无”。

```text
<other_topics>
<topic id="…" title="…">…</topic>
<topic id="…" title="…">…</topic>
</other_topics>

<session_prev_topic id="…" title="…">…</session_prev_topic>

<session_recent_turns>
<turn n="1">…</turn>
<turn n="2">…</turn>
</session_recent_turns>

<current_input>
本轮用户输入
</current_input>
```

- **上一轮所在的话题**：取会话最近一轮记下的话题（任务进程取会话中记录的话题，Import Bus 取最近一轮写入时确定或应用后实际所在的话题，取法不变）。它在本次候选中时单列为 `<session_prev_topic>`，不再出现在 `<other_topics>` 中；不在候选中（会话首轮、话题未知、已退役或删除）时不写这一块。判定与路由失败时续接上一轮的兜底相同。
- **其余候选按话题标识排序**：Patchouli 按最近写入的先后给出候选，一个话题收到新的一轮就移到最前；按标识排序后，菜单只在话题进出话题池或内容变化时才变。

### 3.3 候选话题的写法

`<session_prev_topic>` 与 `<other_topics>` 中的每个话题写法相同：标识与标题是属性，子元素依次是话题摘要（`<summary>`）、最近一条进展记录的节选（`<latest_progress>`，写过进展记录时）与最后一轮的节选（`<last_turn>`，收到过交互时，其中是这一轮的 `<user>` 与 `<assistant>`）。进展记录覆盖到最后一轮时，最后一轮照样写出。节选的长度不变，各 200 字。

### 3.4 输出

模型输出 `intent` 与 `target_topic`。选择只读 `target_topic`，校验不变：必须是候选中的话题标识或 `NEW_TOPIC`，否则 Engine 抛出 `TopicRouterError`，由 workflow 按续接上一轮兜底。

- **`intent` 不读取（候选）**：它是让模型先写出判断的一步，选择规则已经写在提示词里。不校验它是否合法、是否与选择一致，也不进入路由结果、决定或观测。
- **删除 `TopicRoutingResult.reason`（候选）**：模型不再写理由；现在的理由也没有读取方，workflow 只投影话题标识。路由禁用时的结果不再带“Topic Router 已禁用”。

### 3.5 一轮回复的正文

一轮回复的正文是**这一轮最后一条助手消息**。凡是只给模型或读者看一轮回复的一部分的地方，都从正文的开头截到各自的长度，截掉了内容时在结尾写上截断提示；之前的助手消息不并进来，开头也不写“前面的消息已省略”。截断提示由服务端按语言设置写（中文“(已截断)”，英文“(truncated)”），不计入字数。

按这条规则截的地方：

- 话题快照中一轮的节选（候选话题的 `<last_turn>`、话题池与读话题时的节选），各 200 字；
- 交给 Gateway 的会话最近几轮（第 3.6 节）；
- 查询分析读到的话题辅助背景（`context_text_limit`）与写进展记录、命名读到的材料（2,000 字）一并改为这条规则（候选：这两处不在比较的范围内，默认与其余各处统一，只留一种截法）。

### 3.6 会话最近几轮

会话最近几轮由交给 Gateway 的一方给出用户消息与正文，长度由各自的渲染决定：

- **话题路由**：最近一轮的用户消息与正文各截到 300 字，更早的轮次各截到 150 字。会话块每轮都变，命不中缓存；它每段 2,000 字时，同一窗口中缓存命中率只有 36%，路由超时与现行路由一样多。
- **查询分析**：仍是各 2,000 字，截法改为第 3.5 节的规则（候选：在查询分析的渲染中截，而不是由给出会话轮次的一方截）。
- **给出会话轮次的一方不截**：任务进程从会话轮次取用户消息与正文，Import Bus 原样转交请求中的 `recent_turns`。
- **长度是代码中的常量（候选）**：300、150 不进配置；它们与提示词一同调整，没有需要单独改动它们的使用方。

### 3.7 插件上传的最近几轮

插件（Claude Code 与 Codex 共用的 Python 连接器，dsh 与 pi 共用的 Node 部分）上传 `recent_turns` 时，`assistant_text` 是这一轮的正文（最后一条助手消息），不再按“从最后一条往前取”拼接，也不写截断提示。

- **只保留传输上限（候选）**：每段仍有上限，防止一轮很长的内容随后三轮的请求一起超过请求体上限（`import_bus.max_request_bytes`）。上限取 4,000 字，截掉时不写提示：它大于服务端任何一处渲染的长度，被插件截过的文字在渲染时总会再被截一次，截断提示由服务端写。
- 写入、更新与读当前话题时插件补上的在途轮次用同一个函数构造，跟着改变。

### 3.8 本轮输入

本轮输入超过 800 字时，只留开头 500 字与结尾 250 字，中间写一行省略提示（中文“…[已省略中间内容]…”，英文“…[middle omitted]…”），然后转义写进 `<current_input>`。粘贴大段日志或文档的输入，开头说明要做什么，结尾常是对它的要求，中间的正文对选择话题没有帮助。

## 4. 现状与差距（以代码为准，2026-12-05）

| 组成部分 | 现状 | 差距 |
|:---|:---|:---|
| 提示词 | `topic_router_prompt` 只要求返回 `target_topic` 与 `reason`，没有粒度与意图判断；候选菜单与会话最近几轮填进 system 模板，user 消息是原始输入（`prompts/gateway.py` 的 `get_topic_router_system_prompt`） | 第 3.1、3.2 节：system 只有固定说明，材料移入 user 消息 |
| 候选话题 | `TopicRouterEngine._render_topics` 按 Patchouli 给出的顺序（最近写入的在前）写进 `<active_topics>`，不单列上一轮所在的话题；每个话题带摘要、进展记录与最后一轮 | 第 3.2、3.3 节：单列 `<session_prev_topic>`，其余按标识排序 |
| 输出 | `_validate_result` 读 `target_topic` 与 `reason`；`TopicRoutingResult.reason` 只由路由写，workflow 的 `_project_topic_routing` 只投影 `topic_id` | 第 3.4 节 |
| 回复的节选 | `truncate_turn_reply`（`core/models/interaction.py`）从最后一条助手消息往前取，放得下的整条并入，丢掉更早的消息时开头单独写截断提示；话题快照的 `_turn_excerpt`、任务进程的 `_gateway_session_turn`、查询分析的话题背景与 `topic_writer` 的材料都用它 | 第 3.5 节：只取最后一条助手消息 |
| 会话最近几轮 | 任务进程按 2,000 字截好再交给 Gateway；Python 连接器（`connector/core/sync.py` 的 `truncated_reply`）与 Node 部分（`node/core/memory-tools.js` 的 `truncateReply`）按同样的往前取规则截到 2,000 字，固定写“(truncated)”；Import Bus 原样转交；路由与查询分析都按给到的长度渲染 | 第 3.6、3.7 节：渲染时截，路由 300 / 150，插件只留传输上限 |
| 本轮输入 | 原样作为 user 消息，不截 | 第 3.8 节 |

## 5. 非目标

- 话题路由失败时续接上一轮的兜底、空消息续接上一轮、用户指定话题、路由禁用时新建话题，以及步骤时限（`gateway.topic_router` 的超时）都不变。
- 会话第一轮没有上一轮的话题，仍由模型在已有话题与新建之间选；不为首轮另加规则。
- 不按 `intent` 修正或拒绝模型的选择，也不记录 `intent` 的分布。
- 话题池的容量、退役、命名与写进展记录的触发都不变。
- 比较时用来记录每次路由用量的日志不进入主线。

## 6. 阻塞问题

没有。

## 7. 受影响的系统、契约和数据

- **Gateway**：`engines/gateway/topic_router.py`（user 消息的组装、上一轮的话题、排序、会话轮次的长度、输出解析）、`engines/gateway/models.py`（`TopicRoutingResult`）、`engines/gateway/query_understanding.py`（话题背景的截法、会话轮次在渲染时截）、`prompts/gateway.py`（system 与 user 两段、本轮输入的截法、会话轮次按长度渲染）、`i18n/prompts.py`（中英文提示词、省略提示）。
- **Core**：`core/models/interaction.py`（正文与它的截法，删除 `truncate_turn_reply`）、`core/models/topic.py`（`_turn_excerpt`）。
- **Workspace**：`workspace/process/runner.py`（`_gateway_session_turn` 只给用户消息与正文，不截）。
- **Patchouli**：`engines/perception/topic_writer.py`（写进展记录与命名的材料，候选）。
- **Import Bus 契约**：`ImportedRecentTurn` 的字段与校验不变；`assistant_text` 的含义写明为这一轮最后一条助手消息，长度由服务端截。`gateway.public.process`、`GatewaySessionTurn`、公开 route、事件与配置都不变。
- **插件**：`integrations/hivememory/connector/core/sync.py`；`integrations/hivememory/node/core/memory-tools.js`、`node/dsh/turns.js`、`node/pi/turns.js`。
- **数据**：没有。节选在读取话题时从交互记录得到，不保存。

## 8. 兼容与迁移

- **还没有更新的插件**：照旧上传按往前取规则截好的回复，服务端照常接受，路由再截到 300 / 150；插件丢掉过更早消息的回复，开头会带着插件写的“(truncated)”，插件更新之后不再出现。
- **话题池与交互记录**：不迁移。新的提示词对已有话题直接生效。
- **语言设置**：中英文两份提示词同时更新，截断与省略提示随语言设置。

## 9. 实施阶段

各阶段在同一个 PR 中依次提交。

1. **一轮回复的正文，会话轮次在渲染时截**：`core/models/interaction.py` 给出正文与它的截法并删除 `truncate_turn_reply`，各调用方改用它（第 3.5 节）；任务进程的 `_gateway_session_turn` 不再截；会话最近几轮的渲染按调用方给的长度截，路由与查询分析这一阶段都用 2,000。审查：路由与查询分析的提示词结构不变，只有回复节选的取法与截断的位置变了。
2. **路由的新写法**：中英文提示词，system 与 user 两段，上一轮所在的话题与排序，会话轮次 300 / 150，本轮输入的截法，输出解析与 `TopicRoutingResult`（第 3.1～3.4、3.6、3.8 节）。审查：给定候选、会话轮次与输入，渲染出的两段消息符合第 3.2 节；system 不随它们变化。
3. **插件**：Python 连接器与 Node 部分上传正文，只留 4,000 字的传输上限（第 3.7 节）。审查：两种实现上传的 `recent_turns` 形状相同，在途轮次与导入一致。
4. **收尾**：更新第 12 节的当前文档与 ROADMAP，删除本计划，实施记录写进收尾提交的说明。

## 10. 测试和验收标准

| 不变量 | 归属层 | 测试位置 |
|:---|:---|:---|
| 回复的节选只取最后一条助手消息，从开头截，截掉时结尾写服务端的截断提示，开头不写提示 | 单元：core 模型 | `tests/unit/core/models/test_interaction.py` |
| 会话最近几轮按调用方给的长度截（路由最近一轮 300、更早 150；查询分析 2,000）；本轮输入超过 800 字时只留开头 500 与结尾 250 | 单元：提示词渲染 | `tests/unit/prompts/test_gateway_prompt.py` |
| 上一轮所在的话题在候选中时单列，不再出现在其余候选中；不在候选中时没有这一块；其余候选按标识排序；system 不随候选、会话轮次与输入变化 | 单元：路由 Engine | `tests/unit/engines/gateway/test_topic_router.py` |
| 只认候选中的话题或 `NEW_TOPIC`，其余返回能力错误；缺少或不合法的 `intent` 不影响选择 | 单元：路由 Engine | `tests/unit/engines/gateway/test_topic_router.py` |
| 任务进程交给 Gateway 的会话轮次是用户消息与正文 | 集成：workspace | `tests/integration/workspace/test_session_context.py` |
| 插件上传的最近几轮是用户消息与正文，不写截断提示，超过传输上限时截断 | 单元：连接器 | `tests/unit/connectors/test_sync.py`、`integrations/hivememory/node/test/core.test.js` 与 `turns.test.js` |

验证命令：

```bash
pytest tests/unit/core/models tests/unit/prompts tests/unit/engines/gateway tests/unit/gateway tests/unit/connectors -q
pytest tests/integration/workspace -q -m "not real_infra"
pytest tests/unit tests/integration -v --tb=short -m "not live_llm and not e2e and not slow and not real_infra" -n auto --cov=hivememory --cov-report=term-missing --cov-fail-under=85
ruff check . && black --check .
uv run --no-sync mypy --warn-unused-ignores src scripts/typecheck_bus_routes.py
cd integrations/hivememory && npm test
```

## 11. 风险

- **会话首轮被宽泛的话题吸走**：首轮没有上一轮的话题，模型挑中标题宽泛的已有话题后，之后的轮次按 `continue` 一直留下。比较的窗口中最大的话题收到 4 个会话的 139 轮，现行路由最大 108 轮。
- **比较没有覆盖的部分**：第 3.5 节把写进展记录、命名与查询分析的材料也改为只取最后一条助手消息；最后一条很短时，这些材料比现在少了之前的过程消息。命名写下的标题与摘要会进入路由的菜单。
- **只比较了导入路径**：任务进程的会话轮次来自服务端的会话记录，比较没有经过它；两条路径交给路由的写法相同。
- **单次运行、窗口小**：两种写法去向不同的轮次只有几轮，读数的起伏见第 1 节。

## 12. 完成时必须更新的当前文档

- [Gateway 分析](../gateway/analysis.md)：会话最近几轮的取法与截法（第 2 节）、Topic Router 的输入与输出（第 3 节）、查询分析的话题背景与消息结构。
- [短期记忆](../architecture/short-term-memory.md)：路由读到什么、怎样判断（第 5 节）；命名的材料（第 4.7 节）与读话题的节选（第 6.2 节）的截法。
- [Import Bus](../system/import-bus.md)：`recent_turns` 的含义与插件的上传规则（第 8.3 节及 Codex、dsh、pi 各节）。
- [路由与事件](../contracts/routes-and-events.md)：Import Bus 请求的 `recent_turns`。
- [ROADMAP](../ROADMAP.md) 第 3.5 节。
