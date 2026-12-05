---
title: Gateway Analysis
status: current
owner: gateway
scope: topic-routing-and-user-query-analysis
code_paths:
  - src/hivememory/gateway/analysis/
  - src/hivememory/gateway/context.py
  - src/hivememory/gateway/workflow/topology.py
  - src/hivememory/engines/gateway/
  - src/hivememory/prompts/gateway.py
  - src/hivememory/infrastructure/llm/base.py
related_contracts:
  - docs/contracts/subsystem-contracts.md
  - docs/architecture/boundaries.md
related_docs:
  - docs/workspace/README.md
last_reviewed: 2026-12-04
---

# Gateway 话题与查询分析

Gateway 的分析层要回答两个不同的问题：这条消息属于哪段对话连续性，以及下游应如何理解和检索它。旧一步 LLM router 把两者连同记忆价值判断塞进一次输出，看似能够“一次计算，多处复用”，实际却把多个失败域绑定在一起：话题选择错误会污染 query rewrite，某个字段解析失败也可能让整份决策不可用。

当前设计保留共享上下文和单次提交，但拆开能力边界：Topic Router 只选择话题；User Query Analysis 在话题已确定后统一生成意图、重写、关键词和检索计划。拆分不是追求 Engine 数量，而是让不同问题拥有独立输入、不变量和 fallback。

## 1. 分析链路

```text
raw message + IdentityScope
  -> L1 entry interception
  -> candidate TopicSnapshot list
  -> Topic Router
  -> selected TopicData（已有话题时）
  -> simple chat defaults（简单寒暄与 PASSIVE_MEMORY）
     或 UserQueryAnalysisResolver
  -> GatewayDecision
```

L1 只做确定性快速判断。系统命令属于[命令文档](./commands.md)；简单寒暄命中后，workflow 跳过 Query Understanding，直接使用 `CHAT` 意图与不检索的默认值。`PASSIVE_MEMORY` 的每一轮同样不运行查询分析：[Import Bus](../system/import-bus.md) 只使用决定中的目标话题，它来自话题路由，查询分析的产物（重写、关键词与检索计划）没有使用方，因此以同一组默认值收口，每个导入轮次少一次模型调用。`ACTIVE_CHAT` 的普通消息进入完整分析。

## 2. 两阶段话题上下文

Gateway 不拥有话题数据。`GlobalBusGatewayContextProvider` 通过 Patchouli 公共 route 分两次读取：

1. `prepare_candidate_topics()` 获取不可变 `TopicSnapshot` tuple，用于候选菜单和路由；
2. `prepare_routed_topic()` 只为最终选中的已有话题获取 `TopicData`；`NEW_TOPIC` 直接返回 `None`。

Provider 负责读取和类型验证，不做决策。Patchouli 若返回非 tuple、非 `TopicSnapshot` 或非 `TopicData`，属于契约违约并直接失败；中立存储/资源不可用才转换为 `RecoverableGatewayError`，由 workflow 决定是否降级。缺失 route、授权拒绝和 handler 程序错误原样传播，不能当作没有话题。

这种设计避免 Gateway 缓存第二份权威话题状态，也避免把所有活跃话题的完整 transcript 送入模型。代价是路由后可能多一次读取，但失败可以局部降级为“没有 routed topic context”，而不必推翻已经完成的话题选择。

调用方另传最近 `gateway.context_preparation.session_turn_limit` 轮（默认 3）的用户/助手文本，即 `session_turns`。两个调用方各自取得这些轮次：任务进程取当前会话的最近轮次，每轮附上会话中记录的所在话题；[Import Bus](../system/import-bus.md) 取请求 `recent_turns` 的最后若干轮，只有最近一轮带外部轮次标识时，才附上它写入时确定的话题，或由 root API 查询它的交互进度得到的实际所在的话题（该轮已应用成功时才有）。每轮的用户消息与回复各截到 2000 字符：用户消息从开头截；回复从这一轮最后一条助手正文开始往前取，放得下的整条放进去，放不下的那一条从它的开头截到剩下的字数，更早的不再取，取到的各条按原来的先后以空行拼接，空行也计入字数。一轮的最后一条助手正文通常是工作完成的汇报，比之前的过程播报完整；从整段回复的开头截，留下的往往只是过程播报。截掉了内容的地方写上截断提示，让模型知道这不是全文：一段文字截掉了结尾，就写在结尾；回复前面整条不取的消息，在回复开头单独一段写一次。提示随语言设置，中文为“(已截断)”、英文为“(truncated)”，不计入字数；插件不知道 HiveMemory 的语言设置，固定写“(truncated)”。话题一侧的节选（话题池、读话题的索引、命名之前的摘要、命名写回的标题与摘要）截掉内容时写同样的提示。任务进程在取会话轮次时这样截；外部 harness 的轮次由插件在上传 `recent_turns` 时以同一规则截好，服务端不再截。`GatewaySessionTurn` 不携带工具事件、身份或权限；其中的 `topic_id` 只供话题路由失败时续接上一轮（第 3 节），不渲染进模型提示词。Topic 菜单和路由后辅助背景仍按既有路径读取，会话文本才是指代消解的对话来源。该输入不进入 `GatewayDecision` 或 InteractionPayload。

## 3. Topic Router：只做选择

`TopicRouterEngine` 接收原始消息、候选 `TopicSnapshot` 和会话 `session_turns`。候选话题在提示词的 `<active_topics>` 块中各是一个 `<topic>` 元素：话题标识与标题是 `id`、`title` 属性，子元素是话题摘要（`<summary>`）、最近一条进展记录的节选（`<latest_progress>`，写过进展记录时，截到 200 字符）与最后一轮的节选（`<last_turn>`，收到过交互时，取自快照的 `last_turn_excerpt`：用户消息从开头截，回复从最后一条助手正文往前取，各 200 字符）。最后一轮补上菜单缺的“话题眼下在做什么”：标题与摘要只在命名时写一次，进展记录又落后于最近几轮。它也让路由认出本会话上一轮所在的话题：那个话题的最后一轮通常就是会话最近轮次中的最后一轮，两处的 `<user>`、`<assistant>` 由同一个函数生成，写法相同，所以不另外标注前一轮所在的话题；多个会话同时写同一个话题、最后一轮来自别的会话时，对应只能靠内容判断。话题的折叠摘要不进入路由：它只给一次性生成沉淀时读。还没有命名的话题，标题是“新建话题”，摘要是它的第一条用户消息；新话题的标题与摘要不由路由写，而由 Patchouli 在话题收到交互之后命名（[短期记忆](../architecture/short-term-memory.md)第 4.7 节）。

提示词先说明什么算一个话题，再让模型判断这一轮的意图，最后才选择。话题是一件可以单独推进、单独回顾的事：同一个大方向下的不同子问题（不同的缺陷、模块、功能或待办编号）是不同的话题，同一件事的提问、实施、修改、提交与收尾是同一个话题。用户的消息常常承接上一轮的情境，沿用上一轮的说法，或者在上一轮的结果上提出下一件事；承接只说明这条消息依赖上下文，不说明它接着同一件事。没有这条区分，路由要么把离开上下文就读不懂的短指令（“推送并开 PR”）按字面送进标题最像的话题，要么认出本会话的话题之后，用户说“接下来考虑另一件事”时仍留在那里。所以模型先判断这一轮与本会话正在做的事的关系，再据此选择：

- 继续，即推进、追问、确认、修改、提交、推送或实施上一轮的事：选本会话上一轮所在的话题；
- 开启，即开始另一件事，即使它沿用了上一轮的情境：选正在做这件事的候选话题，没有就新建；
- 回到，即回到本会话更早做过的一件事：选那件事所在的话题。

判断看用户这一轮要做什么，不看它用了哪些词，“接下来”“另外”“题外话”只是例子。意图只是提示词中的一步，不是输出字段：模型先写理由，说明判断出的意图，再写选择。主配置为 Gateway 关闭了模型思考，先写出判断，模型生成选择时就已经看过自己的判断；解析按字段读取，与顺序无关。

提示词中不变的说明都排在菜单块之前，两个块之后只留输出格式一句。会话最近轮次每轮都变；候选话题按最近写入倒序排列，刚收到一轮的话题排在第一位，它的最后一轮也刚变。提供商的前缀缓存只命中开头完全相同的部分，排在变化内容之后的说明每次都按未命中计价，放在开头则能被缓存。

路由的输出只有选择，它只允许返回：

- 候选列表中的一个 `topic_id`；
- `NEW_TOPIC`。

结果只带话题标识与理由；workflow 只取话题标识，理由没有读取方，也不进入事件。模型的输出多出其他字段（例如按旧的输出写出新话题的标题与摘要）时忽略，不算失败。模型返回候选列表外 ID、非 object 或缺少 target 时，Engine 抛出 `TopicRouterError`。LLM 服务报告的提供商失败（`ModelProviderError`，含超窗与提供商没有返回文本）和模型 JSON 解析失败也转为该能力错误，再由 workflow 按下文的兜底选择话题；未知程序错误、投影失败与取消继续传播。QueryUnderstanding 使用同样的窄分类，不把全部 Exception 当作模型不可用；两个 Engine 都不识别提供商 SDK 的异常类型。

话题路由失败（能力错误、步骤超时或整次请求 deadline 在这一步耗尽）时，workflow 的兜底是续接上一轮：`session_turns` 最近一轮的 `topic_id` 仍在本次候选话题中时，路由到该话题；会话的第一轮、上一轮所在的话题未知、该话题已退役或被删除而不在候选中，或候选话题读取本身已降级为空时，按 `NEW_TOPIC` 兜底。同一会话的相邻轮次大多仍在同一话题上，续接比每次失败都新建话题归错的代价小；代价是用户恰在故障期间换话题时，这一轮会被归入旧话题。只认候选中的话题，保证兜底不会落到已经不存在的话题上。这一兜底在 Gateway 内实现，任务进程与 Import Bus 共用。

用户消息去掉空白后为空时，workflow 不调用 Topic Router，按同样的判定续接上一轮仍在候选中的话题，否则新建话题。这样的轮次来自外部 harness：agent 空闲时被后台任务的完成通知、子 Agent 交回的报告或宿主事件唤醒后的续作（[Import Bus](../system/import-bus.md#83-轮次的切分与映射)第 8.3 节），dsh 中被子 Agent 结算通知开启的轮次与 pi 中由其他扩展的消息开始的运行也是如此。空输入没有可供模型判断的内容，交给模型时它多半会新建话题，后台通知与 Monitor 事件因此会各占一个话题；而续作几乎总在处理上一轮发起的工作。这条规则不是降级，步骤不标记为 fallback；导入与为一轮确定话题（写入或读当前话题时）都经过它，续作中的写入、读当前话题与回流落在同一个话题。

用户为这一轮指定了话题（chat 请求的 `topic_id`）时，workflow 先于上述规则处理，同样不调用 Topic Router：指定的话题在候选中就直接取用，否则这一轮以 `gateway.topic.designated_unavailable` 失败，不走续接上一轮的兜底（[固定工作流](./workflow.md#22-decision-前缀)第 2.2 节）。

当 Topic Router 配置为禁用时，Engine 不调用模型，正常返回默认 `NEW_TOPIC`；这不是失败，不走兜底，也就不续接上一轮。当它启用但没有 LLM 服务或 Gateway 请求参数（组件未配置模型）时，Engine 报告能力不可用，workflow 走上述兜底。两条路径的观测原因不同，业务结果也可能不同。

Topic Router 不生成关键词、不做检索意图的分类、不读完整 `TopicData`，也不决定是否检索。否则它会重新退化为旧的一步 router。它判断的意图只是这一轮与本会话正在做的事的关系，只服务于选话题；用户想从记忆里得到什么由查询分析判断（第 4 节）。

## 4. User Query Analysis 的稳定边界

`UserQueryAnalysisResolver` 接收冻结的 `UserQueryAnalysisContext`：原始消息、已从完整 `IdentityScope` 派生的 `ActorIdentity`、候选话题、路由结果、可选的 routed `TopicData` 与会话 `session_turns`。候选话题与 `TopicData` 已由带 scope 的 Context Provider 取得，因此查询分析本身不重新承担 Workspace ownership 校验。它必须一次性返回完整的 `UserQueryAnalysisResult`：

```text
intent_type
rewritten_query
search_keywords
retrieval_plan
```

这个结果是“不可拆分提交”的原因不是所有字段必须由同一个模型产生，而是 Gateway state 不能先写入一半分析、再让下游观察到中间态。Resolver 内部将来可以替换 Engine 或改变并发方式，只要保持输出语义。

### 4.1 第一代 Resolver

当前 LLM Resolver 分三层工作：

```text
Tier 0：本地规则
  -> 显式“记住 / 以后 / remember / from now on” => WRITE 意图

Tier 1：一次 QueryUnderstanding LLM 调用
  -> intent_type
  -> rewritten_query
  -> search_keywords
  -> 私有 sub_intents

Tier 2：纯函数派生 retrieval plan
  -> CHAT / WRITE => SKIP
  -> 无关键词 => DENSE
  -> 有关键词 => HYBRID
```

Tier 0 只覆盖低成本、高确定性的规则，命中时覆盖模型给出的意图。

Topic Router 与 QueryUnderstanding 的模型消息都只有 system 与当前输入两条：最近会话轮次渲染为 `<session_recent_turns>` 块中按先后编号的 `<turn>` 元素（`prompts/gateway.py` 的 `render_session_turns`；每轮的 `<user>` 与 `<assistant>` 由 `render_turn_body` 生成，回复保留原来的换行），话题菜单是同样写法的 `<active_topics>` 块，两个外层元素写在提示词模板里，块内没有内容时写“无”。正文转义 `&`、`<`、`>`，属性另外转义引号：会话内容常含类似标签的文字，字面上的闭合标签会提前结束元素。Topic Router 的提示词注明会话最近轮次用于理解指代与省略、也用于判断这一轮与本会话正在做的事是什么关系；QueryUnderstanding 的提示词只用于前者；两者都注明不需要回答。会话轮次不作为对话消息发送：以用户/助手消息提供时，真实模型会接着对话回答用户而不是完成分析，JSON 输出随之为空，两项分析都会降级。消息经组合根注入的共享 LLM 服务以完整调用发出。请求参数由 `gateway.llm` 经模型注册表解析得到，两个 Engine 使用同一个模型，都追加 JSON 输出要求（[System 组合根](../system/composition.md#13-llm-bundle)）。Tier 1 的 `QueryUnderstandingEngine` 共享一次 LLM 调用，同时产生意图、重写与关键词。这是第一代实现的成本/延迟取舍，不是永久规定。Engine 还能解析 `sub_intents`，但 Resolver 当前没有把它投影到公共 `UserQueryAnalysisResult`，因此没有下游消费者，也不能被描述为已支持复合意图执行。

路由到已有话题时，QueryUnderstanding 的输入另带该话题的辅助背景：标题、话题摘要、最近一条进展记录（`latest progress:`），以及交互记录中最近若干轮（`context_block_limit`，默认 3）的用户消息与回复正文，不随一次性沉淀写回的折叠变少，各截断到 `context_text_limit` 字符（默认 200），截法与上面的会话最近轮次相同：用户消息从开头截，回复从最后一条助手正文开始往前取。这两段文字由逻辑块从本轮事件读取，不另存；思考与工具过程不进入 Gateway 的提示词。

Tier 2 不再调用模型。检索模式是 Gateway 根据已提交分析派生的提示，不代表 Patchouli 已经执行检索。

## 5. 非模型路径的默认值不能混为一谈

当前代码存在以下不经模型的路径：

| 场景 | Intent | Retrieval | 说明 |
|:---|:---|:---|:---|
| L1 简单寒暄 | `CHAT` | `SKIP` | 明确规则命中 |
| `PASSIVE_MEMORY` 的每一轮 | `CHAT` | `SKIP` | 与简单寒暄同一个默认值步骤；导入只使用话题路由 |
| Runtime 未装配 LLM 或分析被禁用 | `RAG` | `HYBRID` | `FallbackUserQueryAnalysisResolver` 的配置级保守结果 |
| LLM Resolver 运行中超时/可恢复失败 | `RAG` | `HYBRID` | workflow 的 Step fallback |

后两行的取值相同，来源不同：前者是装配级配置，查询分析步骤正常完成；后者是运行时失败的降级，步骤事件标出 fallback 与原因。观测与排障时不能把两者当作同一种情况。

## 6. `GatewayDecision` 的含义

- `target_topic_id` 是话题路由建议，话题实体仍由 Patchouli 管理；决定不带新话题的标题与摘要，目标为 `NEW_TOPIC` 时，Patchouli 以这一轮的用户消息建立话题，在它收到交互之后命名；
- `rewritten_query` 与 `search_keywords` 是检索输入，不是新的用户原文；
- `intent_type` 是入口主意图，不是 Alice 任务图；
- `retrieval_plan` 是依赖中立的模式与权重提示，不包含具体 Retriever 或索引实现，也不携带条数：检索条数只由 Patchouli 的检索器配置决定。

`RetrievalPlan` 当前可以携带 dense/sparse weight，但下游对权重的消费仍有限。不能因为字段存在，就宣称稀疏/稠密融合在所有链路中都严格按该权重执行。

## 7. 第一代实现的技术债

### 7.1 共享调用需要数据再拆分

一次 Query Understanding 调用可能产生字段耦合，但直接拆成多个串行 Engine 也会增加延迟、成本和新的不一致。合理的演化依据应是能力级耗时、解析失败率和字段质量观测，而不是仅凭职责名称就预设固定 Engine 数量。

### 7.2 规则仍是硬编码启发式

WRITE 表达式和简单寒暄正则直接写在代码中，语言覆盖有限；自定义入口规则尚没有完整配置与热注入路径。规则应保持窄而确定，不能不断扩张为另一套难以解释的自然语言分类器。

### 7.3 复合意图尚未形成公共能力

私有 `sub_intents` 目前在 Resolver 投影时丢弃，`COMPOSITE` 也没有稳定的下游任务/决策契约。相关设想仍属于计划，不得从 Engine 私有字段反推当前已支持复合任务执行。

### 7.4 未消费字段与配置边界仍需收敛

`RetrievalPlan` 携带 mode 与 dense/sparse weight，但任务进程的预检索当前只消费是否跳过，具体融合权重仍由 Retrieval 自身配置决定。`UserQueryAnalysisConfig` 也同时承载 Resolver 开关、模型覆盖和 context 截断等实现细节，尚未形成“稳定公共策略”与“Resolver 私有参数”的清晰分层。

这些问题不能通过继续增加 DTO 字段解决。第二代调整前应先观察 rewrite 重复率、keywords 质量和 `COMPOSITE` 样本，再决定删除无消费者字段、下沉私有配置、扩展 Patchouli 消费，或拆分独立能力。观测只保存计数、耗时和脱敏摘要，不应把原始用户输入塞进 RuntimeEvent。复合意图的协议与样本门禁曾在[复合意图分解 Idea](../archive/ideas/composite-intent-decomposition.md)中讨论，该 Idea 已于 2026-11-16 归档，不再跟踪。

## 8. 设计矛盾检查

修改分析能力时检查：

1. Topic Router 是否开始输出意图或关键词，重新制造一步 router？
2. Query Analysis 是否绕过 Context Provider 自行读取 Patchouli 私有状态？
3. Engine 新字段是否真的进入公共 Resolver 结果并有下游消费者？
4. 是否在入口重新引入记忆价值判断？入口只看到用户输入，看不到回答、工具结果与写入证据，一轮的长期价值由 Patchouli 在完整材料上判断。
5. 是否把模型解析错误、候选越界或类型违约静默改成任意默认值？
6. 是否未经数据验证就把共享调用拆成更慢的串行调用？
7. 是否把配置级 fallback 与运行时失败 fallback 描述成相同语义？
8. 是否把 RetrievalPlan 的存在误写为具体检索实现已经完全消费？
9. 新字段是否有明确消费者和所有者，还是只扩大了第一代共享调用的私有输出？
10. 第二代方案是否有可复现样本和质量指标支撑，而不是只按类名拆分 Engine？

## 9. 验证入口

- `tests/unit/gateway/test_context_provider.py`
- `tests/unit/gateway/test_workflow.py`（话题路由失败或用户消息为空时续接上一轮；指定的话题在候选中时直接取用，不在时拒绝、不走兜底）
- `tests/unit/gateway/test_analysis_resolver.py`
- `tests/unit/engines/gateway/test_topic_router.py`（候选话题渲染为 `<topic>`，带进展节选与最后一轮，属性转义）
- `tests/unit/prompts/test_gateway_prompt.py`（会话最近轮次渲染为编号的 `<turn>`，正文转义；路由提示词的说明都排在两个块之前）
- `tests/unit/engines/gateway/test_query_understanding.py`
- `tests/unit/engines/gateway/test_interceptors.py`
- `tests/unit/workspace/process/test_gateway_chat_flow.py`（任务进程按检索计划预检索）
