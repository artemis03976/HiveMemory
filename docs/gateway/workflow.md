---
title: Gateway Workflow
status: current
owner: gateway
scope: fixed-workflow-state-control-and-fallbacks
code_paths:
  - src/hivememory/gateway/service.py
  - src/hivememory/gateway/workflow/
  - src/hivememory/gateway/runtime/core.py
  - src/hivememory/gateway/errors.py
related_contracts:
  - docs/contracts/subsystem-contracts.md
  - docs/contracts/routes-and-events.md
  - docs/contracts/error-model.md
related_docs:
  - docs/workspace/README.md
last_reviewed: 2026-12-21
---

# Gateway 固定工作流

Gateway workflow 解决的不是“如何自由编排任意 Agent 任务”，而是“如何把每条入口消息可靠地收敛为唯一、完整、可验证的决策终态”。因此它选择固定拓扑、显式分支和单一状态提交点，而不是动态 DAG、隐式中间件链或由 LLM 决定下一步。

这个取舍来自旧一步 router 的教训：当模型在一次返回中同时决定话题、意图、关键词和记忆价值时，系统看似少了一些步骤，却失去了局部超时、独立降级、边界验证和错误定位。固定 workflow 把不确定能力放进受控 Step，让流程本身保持确定。

## 1. 装配与所有权

`GatewayRuntime` 在启动时装配：

```text
GatewayContextProvider
RuleInterceptor + CommandRegistry
TopicRouterEngine
UserQueryAnalysisResolver
        |
        v
build_gateway_workflow()
        |
        v
GatewayWorkflow
```

`GatewayWorkflow` 是请求级执行协调者，`GatewayExecutionState` 只由它持有。Engine、Provider 和 Resolver 可以替换，但不能改变公共终态结构；拓扑若发生变化，应显式修改 `build_gateway_workflow()` 和当前文档，而不是让某个 Engine 私下跳转到另一步。

`GatewayService.process()` 会先收敛请求 timeout：调用方可以给出更短的 `request_timeout_ms`，但不能用它扩大配置中的 `default_request_timeout_ms`。随后 Service 将消息、完整的 `IdentityScope`、入口模式、最近轮次、可选的指定话题和有效 deadline 交给 workflow；Gateway 不接收 Chat Run 控制对象或取消参数。

## 2. 当前固定拓扑

```text
entry_interception
  |
  +-- system_command --> finalize command outcome（只携带解析结果）
  |
  `-- decision -------> candidate_topics_preparation
                         -> topic_routing
                         -> routed_topic_preparation
                         -> simple_chat_defaults
                            或 user_query_analysis
                         -> finalize decision outcome
```

### 2.1 入口分支

`entry_interception` 执行低成本确定性判断。在 `ACTIVE_CHAT` 中，它可以把 slash command 标记为 `system_command`；在 `PASSIVE_MEMORY`（Import Bus 使用的模式）中，`allow_system=false`，因此命令分支在结构上不可达，`finalize()` 也拒绝这一模式产生命令结果。命令分支在入口步骤之后直接 finalize：Gateway 只解析命令，不运行任何执行步骤（见[全局命令](./commands.md)）。

简单寒暄也可以被 L1 规则命中，但它不会提前结束整个 decision flow。Gateway 仍准备候选话题并完成话题路由，只在最后以 `simple_chat_defaults` 代替 LLM 查询分析。这保持了话题连续性，同时避免为明确的寒暄调用查询分析模型。

`PASSIVE_MEMORY` 的每一轮也走 `simple_chat_defaults`，不运行 `user_query_analysis`：被动入口不检索记忆，调用方 Import Bus 只使用决定中的话题路由，查询分析的产物（重写、关键词与检索计划）没有使用方。决策前缀照常运行，话题路由与它的兜底不受影响。

### 2.2 Decision 前缀

Decision 分支固定经过三个步骤：

1. `candidate_topics_preparation` 通过 Patchouli 公共 route 读取话题池列表项 `TopicListItem`（每个话题只带末轮节选与末条进展）；
2. `topic_routing` 只选择候选话题或 `NEW_TOPIC`；
3. `routed_topic_preparation` 仅在选中已有话题后读取它最近几轮的 `TopicRecentInteractions`。

两阶段准备避免为了做候选选择而加载所有话题全文，也避免 Query Analysis 自行再查一套上下文。它牺牲了一次潜在 route round trip，换取了更小的模型输入、更明确的数据所有权和可独立降级的边界。

`session_turns` 随公开/本地 process 路由进入 workflow，作为受保护的入口字段保存在 state/snapshot，steps 不得覆盖。Topic Routing、它的兜底与 User Query Analysis 都消费它，最终投影不输出它。近期轮数与各轮所在的话题由调用方（任务进程、Import Bus）按配置裁剪并附上，workflow 不读取 workspace 会话服务，也不查询 Patchouli 的交互状态。

`designated_topic_id` 是用户为这一轮指定的话题，同样是受保护的入口字段；只有任务进程传入它（chat 请求的 `topic_id`，见[任务进程](../workspace/task-process.md#51-主动链路)），Import Bus 不传。给出它时，`topic_routing` 不调用 Topic Router：指定的话题在本次候选话题中就直接作为路由结果，后续步骤照常进行；不在候选中时抛出 `DesignatedTopicUnavailableError`（`gateway.topic.designated_unavailable`，`gateway/errors.py`，Workspace 领域错误，`details` 带 `topic_id`），这一轮在 Gateway 阶段失败。这个拒绝不是话题路由失败：它不是 `RecoverableGatewayError`，不进入续接上一轮的兜底（第 6 节）。用户明确选了话题，把这一轮悄悄落到上一轮的话题或新话题上，比让用户重新选择更难察觉、也更难纠正；只认候选中的话题，又保证指定不会落到已经退役或被删除的话题上。

## 3. Step 是一次受控提交

每个 `GatewayWorkflowStep` 都遵循相同协议：

```text
state.snapshot()
  -> select_input(snapshot)
  -> invoke(typed input)
  -> project(output)
  -> GatewayStepResult
  -> state._apply_step_result()
```

这个结构把一次外部调用分为“读什么、调用什么、写什么”三个可审查阶段。

- `select_input` 只能读取当前只读快照，不能直接修改 execution state；
- `invoke` 接收类型化输入，不得到整个可变状态；
- `project` 把能力输出转换为允许提交的字段；
- `_apply_step_result()` 是唯一写入口，先校验字段集合，再提交结果。

`raw_message`、`identity_scope`、`ingress_mode`、`session_turns` 和 `designated_topic_id` 是初始化字段，任何 Step 都不能覆盖。未知字段会被拒绝；`flow_end_reason` 只能设置一次；状态完成后不允许继续提交。这不是数据库事务或跨子系统 rollback，而是请求内的单写入口：它防止 Engine 在调用途中留下半份 Gateway 状态。

`GatewayStepResult.is_fallback` 与 `fallback_reason` 只用于观测本次提交，不进入公共 `GatewayDecision`。reason 使用请求 deadline、步骤 timeout 或依赖不可用的稳定码，失败事件使用固定说明，异常类名仅作诊断；取值见[事件契约](../contracts/routes-and-events.md#44-失败与降级观测)。下游不应通过猜测 fallback 原因改变业务行为。

## 4. 终态投影

内部 state 不会直接泄露给 System 或 transport。只有 `finalize()` 能构造公共结果：

- `system_command` 分支必须来自 `ACTIVE_CHAT`，必须已有 `CommandParseResult`，且不能包含查询分析；
- decision 分支不得包含命令解析结果，必须已有 `topic_id` 和完整 `UserQueryAnalysisResult`；
- 成功构造后 state 标记为 `completed`，再次 finalize 或提交都会失败。

最终结果只有：

```text
GatewayCommandOutcome
  -> command_parse_result

GatewayDecisionOutcome
  -> target_topic_id
  -> rewritten_query / search_keywords
  -> intent_type
  -> retrieval_plan
```

这一投影刻意不包含候选话题、完整 `TopicData`、L1 命中原因、Step 顺序、fallback 原因或 trace。它们是 Gateway 私有执行事实，不是跨子系统契约。决定也不带新话题的标题与摘要：话题路由只做选择，新话题由 Patchouli 以这一轮的用户消息建立、在收到交互之后命名（[短期记忆](../architecture/short-term-memory.md)第 4.7 节）。

## 5. 取消与 deadline

请求控制遵循两个原则：取消优先传播，deadline 限制整条链路。

Gateway 不接收 Chat Run 的取消句柄，也不轮询取消状态。Chat application 在进入 Gateway 阶段时创建 child task；用户 stop 直接取消这个 task，原生 `asyncio.CancelledError` 沿当前 await 传播。取消不是能力退化，因此不能转为本地 fallback 或普通 decision；request deadline 和 Step timeout 仍由 workflow 自己负责，并继续使用现有 fallback 规则。

请求 deadline 从 workflow 开始时计算。每个 Step 的实际等待时间是“Step timeout”与“整次请求剩余时间”的较小值。若整次 deadline 在某个可降级 Step 中耗尽，该 Step 先提交 fallback，后续带 fallback 的 Step 不再调用能力，而是继续提交保守默认值，直到形成完整 decision；若当前 Step 没有 fallback，则抛出 `GatewayTimeoutError`。

因此，“整次超时”并不总等于“没有结果”。Gateway 只在每个剩余字段都有安全默认值时继续完成；入口不变量或没有 fallback 的能力不能被伪装成成功。

## 6. 当前 fallback 矩阵

| Step | 可恢复失败后的提交 | 设计理由 |
|:---|:---|:---|
| `entry_interception` | 无 fallback | 入口分类失败会影响分支合法性，不能猜测 |
| `candidate_topics_preparation` | 空 `CandidateTopics` | 仍可创建新话题，不伪造已有话题 |
| `topic_routing` | 最近一轮会话的 `topic_id` 仍在候选话题中时续接该话题，否则 `NEW_TOPIC` | 相邻轮次大多仍在同一话题，续接比新建话题归错的代价小；只认候选中的话题，不落到已退役或被删除的话题，也不在不知道上一轮所在的话题时猜测其他已有话题 |
| `routed_topic_preparation` | `None` | 查询分析可以在缺少历史上下文时继续 |
| `simple_chat_defaults` | 原文、`CHAT`、写入 `SKIP`、检索 `SKIP` | 寒暄不值得因分析能力失败阻塞入口 |
| `user_query_analysis` | 原文、`RAG`、写入 `UNKNOWN`、`HYBRID` | 保留检索机会，不把未知误判为明确写入或跳过 |

只有 `TimeoutError` 与 `RecoverableGatewayError` 会触发 Step fallback。类型错误、输入选择错误、投影错误、未知状态字段和 finalize 不变量失败都会原样失败；用户指定的话题不在候选中时的 `DesignatedTopicUnavailableError` 同样原样传播（第 2.2 节）。这个边界非常重要：fallback 用来隔离能力不可用，不用来掩盖代码或契约错误，也不替用户改选话题。

## 7. 观测不是控制面

Workflow 在组合根注入的 publisher 上发布 started、completed 和 failed RuntimeEvent，不逐步发事件：一次处理走固定的几步，绝大多数步骤耗时可以忽略、也不降级，逐步发事件只会让事件量成倍增长。各步的结果汇总在终态事件的 `data` 中：`step_durations_ms` 是按执行顺序的各步耗时，`fallbacks` 是发生过的降级（步骤名与原因），平时为空列表。终态事件另记录 outcome kind 与总耗时；命令结果还记录 `command_id`（解析失败时为解析出的命令名）；failed 另记录出错的步骤。原生 task cancellation 直接离开 Gateway，不发终态事件，也不伪装成 failed 观测：Gateway 事件归入所在的运行（任务进程或一轮导入），由那次运行的终态收尾。

话题路由由模型选出话题时，终态事件还带这次调用的 token 用量：输入 token 数、其中命中提供商上下文缓存的部分（提供商没有报告时为 0）与总 token 数。路由的提示词按前缀缓存排布，命中多少直接决定它的延迟与花费，调试时需要看到。规则续接上一轮、取用指定的话题、路由降级与命令结果都没有这一项，所以有没有它就说明这一轮的话题是不是模型选的。事件只记 token 数，命中率在离线汇总时用命中之和除以输入之和：各次的输入长短不一，取各次比例的平均会让短请求与长请求同样有分量，与提供商按 token 计费的口径也对不上。

RuntimeEvent sink 失败不得改变 Gateway 结果。观测字段也不进入公共 outcome。关于 RuntimeEvent 的统一边界见 [运行时事件与可观测性](../components/observability.md)。

## 8. 当前限制

- workflow 是进程内一次性执行，不持久化中间状态，也不能在重启后恢复；
- 当前没有 Step retry、熔断、并行分支或动态插件拓扑；
- fallback 不会回滚已经完成的外部只读调用；
- `NEW_TOPIC` fallback 是保守路由，不是模型的判断：兜底新建的话题与模型选新建的话题一样，以这一轮的用户消息建立、收到交互之后命名；
- 话题路由兜底续接上一轮时，用户恰在故障期间换了话题，这一轮会被归入旧话题；
- 指定话题只认本次候选话题（与话题池列表一样默认不含空话题）：候选话题读取降级为空（例如存储暂时不可用）时，任何指定都以 `gateway.topic.designated_unavailable` 拒绝，调用方无法把它与话题确实已退役区分开；
- 取消依赖被调用协程正确响应 asyncio cancellation，不能保证终止外部提供商已经接收的请求；
- RuntimeEvent 可以解释发生了 fallback，但公共调用方不会直接得到逐 Step 诊断；
- 话题路由的模型调用已经返回、回复却没有通过校验（JSON 无效、缺少目标话题或选了候选之外的话题）时，这次调用的 token 用量不进入事件；步骤超时时调用被取消，拿不到提供商报告的用量，提供商仍可能计费。

这些限制与未来 Job Queue、动态任务编排不是同一问题。只有当 Gateway 入口决策本身出现稳定的并行需求时，才应扩展当前拓扑；不能为了未来 Agent 任务图而提前把 Gateway 变成通用工作流引擎。

## 9. 设计矛盾检查

修改 workflow 时检查：

1. 新 Step 是否真的属于入口决策，而不是 Patchouli/Alice/System 的执行职责？
2. 是否绕过 `_apply_step_result()` 直接修改 execution state？
3. 是否让 Engine 读取完整可变 state，或让下游依赖私有 snapshot？
4. 是否把普通编程错误也转成了 fallback，从而掩盖契约违约？
5. 是否让调用方 timeout 大于系统默认值，破坏运行预算？
6. 是否在 `PASSIVE_MEMORY` 中重新开放 command 分支？
7. 是否在取消后继续提交结果，或把 RuntimeEvent 当成控制信号？
8. 是否新增了无法在 `finalize()` 中证明完整性的第三种半终态？

## 10. 验证入口

- `tests/unit/gateway/test_system.py`
- `tests/unit/gateway/test_contracts.py`
- `tests/unit/gateway/test_workflow.py`
- `tests/unit/gateway/test_context_provider.py`
- `tests/unit/gateway/test_request_control.py`
- `tests/unit/workspace/process/test_gateway_chat_flow.py`
- `tests/unit/workspace/capability/root/test_interaction.py`（root API 以 `PASSIVE_MEMORY` 路由一轮外部交互，并按收下上一轮的话题续接）、`tests/unit/system/services/import_bus/test_ingestor.py`（Import Bus 的路由输入附最近轮次与上一轮所在的话题）
- `tests/integration/workspace/test_session_context.py`（任务进程交给 Gateway 的会话轮次带各自所在的话题）
