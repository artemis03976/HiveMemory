---
title: Patchouli Retrieval
status: current
owner: patchouli
scope: memory-recall-ranking-and-read-side-effects
code_paths:
  - src/hivememory/engines/retrieval/
  - src/hivememory/patchouli/services/retrieval.py
  - src/hivememory/infrastructure/storage/vector_store.py
  - src/hivememory/memory_library/mid_term/
  - src/hivememory/infrastructure/rerank/
  - src/hivememory/patchouli/service.py
  - src/hivememory/core/models/agent.py
  - src/hivememory/memory_library/agent_profiles.py
  - src/hivememory/patchouli/services/agent_profiles.py
  - src/hivememory/patchouli/runtime/route_bindings.py
related_contracts:
  - docs/contracts/subsystem-contracts.md
  - docs/contracts/mtp.md
  - docs/architecture/boundaries.md
related_docs:
  - docs/workspace/README.md
last_reviewed: 2026-12-22
---

# 记忆检索

检索从中期库的活跃记忆中找出候选，返回记忆原子与搜索元信息。MemoryCompiler 根据主动对话、MTP READ、子 Agent 共享或嵌入等用途编译文本视图。候选中的哪些内容可以采信，由使用者判断。

每个公共 `RetrievalRequest` 必须携带授权点组装的 `IdentityScope`。Patchouli 在公共应用服务边界把它转换为内部 `RetrievalQuery`，独立保存 `belong_to: WorkspaceIdentity` 与 `from_actor: ActorIdentity`；使魔、引擎、检索器和中期库只接收各自需要的归属与发起者。读取先限定请求 Workspace 的资源归属，再应用记忆自身的 actor read policy；身份坐标与资源寻址以[Workspace](../workspace/README.md)为准。

这个分离修正了旧设计中的一个根本混淆：检索器应该优化“找什么、排多高”，编译器应该决定“给谁看、展示多少、用何种语言”。若 Retrieval 同时持有 renderer，任何 prompt 变化都会污染排序接口，其他消费者也只能重复实现一套记忆格式。

开发线上的版本不装配中期记忆（[Patchouli](./README.md)）：检索使魔、检索引擎与中期存储都不构造，下文描述的是保留下来、不装配的检索。经公开路由发起的检索、精确读取与记忆列表都以局部路由未注册失败，不返回空结果；任务进程也不做预检索。Agent Profile 的解析不依赖检索，照常可用（第 2.4 节）。

## 1. 当前链路

```text
RetrievalRequest
  -> MemoryManagementService（公共 owner 边界拆分 scope）
       -> RetrievalQuery(belong_to, from_actor, business filters)
  -> RetrievalFamiliar
  -> RetrievalEngine
       -> 召回：Dense / Sparse / Hybrid Retriever
            -> MidTermMemoryStore.search（向量索引给出候选，记录系统取回原子）
            -> Fusion（仅 Hybrid）
       -> 重排：Reranker（CrossEncoderReranker；关闭时 NoopReranker）
       -> 截取：retrieval.retriever.top_k（只在这里进行一次）
  -> RetrievalResult
  -> MemoryAtom[]（公共路由返回列表）
  -> caller-owned MemoryCompiler
```

`RetrievalEngine` 是很薄的执行层：编排召回与重排两个阶段，在重排之后做唯一一次截取，并统计 latency/count。业务过滤与生命周期副作用由 RetrievalFamiliar 承担。

## 2. 读取面

### 2.1 话题读取

话题不经检索读取。Gateway 路由用的话题池快照、管理页的话题列表与选中话题的最近几轮交互，都由话题系统经话题线程从话题时间线读出（[Patchouli](./README.md#34-话题时间线上的交互归属与话题池)）。这些读取不算对话题的访问，不改变话题池的顺序。

### 2.2 中期记忆读取

检索使魔直接使用传入的中期库，按 UUID 或别名读取、列出记忆和搜索时都显式传入归属与发起者。按 UUID、alias 与列表的精确读取只读记录系统，不经向量索引，Qdrant 离线时照常工作；相关性搜索由向量索引给出候选记忆 ID 与分数，再从记录系统取回活跃的原子并复核，Qdrant 离线或索引重建中时显式失败（[MemoryLibrary](./memory-library.md#12-中期记录系统与派生索引)第 1.2 节）。

### 2.3 休眠记忆

低活跃的记忆休眠后退出向量索引，检索与精确读取都只看活跃记忆。回收器按 Workspace 和记忆标识向中期库核对休眠状态。检索没有命中时不会自动复活记忆。

### 2.4 Agent Profile 解析

任务进程加载执行者的图纸与 CALL 解析被调用方时，都经同一条局部路由按别名解析 Profile。解析函数与管理服务共用[书库提供的文件存储](./memory-library.md#15-agent-profile人偶图纸)。这条路由独立于检索使魔，中期记忆未装配时也能工作。管理员保存或直接编辑文件，下一次解析就会读到修改。

未指定 Profile、别名为空或明确选择 `default`、`omni_doll` 时，返回内置 Profile 的独立副本。其他别名按 Agent 标识读取同名文件。文件缺失、内容无效或已停用时分别报告对应的错误，不回退到内置 Profile。

| 解析结果 | 代码与错误 |
| :--- | :--- |
| 解析入口 | [`GET_AGENT_PROFILE`](../../src/hivememory/patchouli/runtime/route_bindings.py) 调用 [`resolve_agent_profile`](../../src/hivememory/patchouli/services/agent_profiles.py) |
| 内置 Profile | `OMNI_DOLL_PROFILE` |
| 文件缺失 | `ResourceNotFoundError` |
| 文件不合格 | `ProfileResolutionError(reason="invalid_config")` |
| 已停用 | `ProfileResolutionError(reason="profile_disabled")` |

Profile 是全局的，没有可见性，解析路由不接收 `IdentityScope`：调用方在解析之前已经完成授权（任务进程以 root 授权，CALL 以 `agent.call`）。以停用的 Agent 发起对话时，任务进程在 PREPARE 开始解析 Profile 时失败；CALL 到停用的子 Agent 时，调用方得到“目标不可用”（[错误模型](../contracts/error-model.md#45-memory-输入校验与存储错误)）。停用只决定图纸能否用于执行，不是操作权限，权限仍只由 Workspace 访问登记表达；Agent Profile 列表照常返回停用的 Profile，管理页据此显示与切换。拒绝放在唯一的解析实现中，任务进程与 CALL 两条加载路径因此得到同一个判定。

Profile 不是记忆，不出现在检索结果中：预检索、MTP SEARCH 与 MCP `memory_search` 都只返回记忆原子。迁移之前留在中期库的 `AGENT_PROFILE` 原子照常解码，按普通记忆交付，但不再被解析为 agent。

## 3. 身份与可见性过滤

安全基线在公共 owner 边界从 `RetrievalRequest.identity_scope` 拆出，内部只用已经拆分的归属与发起者构造查询；任务进程的预检索与 MTP SEARCH、MCP 检索一样经 actor API 构造请求。调用方 filters 只能补充 memory type、source agent 与 min confidence 等业务维度，不能替换身份或 Workspace 边界。

向量索引与记录系统的预过滤都先要求记忆的 `workspace_identity` 与请求 Workspace 完全匹配；归属只由 canonical owner/workspace 投影字段表达，对旧 main-workspace 记录的受控兼容分支已随存量迁移完成删除（不再存在 `meta.user_id` OR 分支与 legacy visibility 分支）。通过 ownership hard filter 后，再按记忆的 actor read policy 选择：`PUBLIC` 对 Workspace 内所有已获准执行者可读，`TEAM` 仅目标 team 可读，`PRIVATE` 仅目标 agent 可读。因而 `PUBLIC` 也不表示跨 Workspace 或跨用户公开。

中期存储对 UUID、alias、列表与检索返回的每个原子重验归属与读取策略，不能仅信任索引或数据库条件的过滤结果。`enforce_actor_visibility=False` 只用于已经授权的管理读取，预过滤与返回校验均跳过 actor policy，Workspace hard boundary 和业务过滤仍生效；Agent 检索不使用该开关。来源字段和贡献者筛选只是业务过滤，不构成读取授权。

当前 converter 尚未把 `tags` 与 `time_range` 转为 Qdrant 条件；它们出现在模型中，但不是已经生效的过滤能力。记忆列表与计数对它们以及来源 Agent 显式拒绝，不静默忽略。文档和 API 不能仅因字段存在就宣称完整支持。

## 4. Dense 与 Sparse 召回

DenseRetriever 使用语义向量相似度，并可应用：

- 按 `score_threshold`（默认 0.5）在存储召回时过滤原始 cosine 相似度，这是检索链路中唯一的分数阈值；
- 基于 `decay_anchor_at`（与生命力评分共用的衰减基准）与 half-life 配置的时间衰减惩罚；
- 基于 confidence 的轻量加成。

时间影响当前只由 DenseRetriever 的 `enable_time_decay` 与 `time_decay_days` 解释。Fusion 不再暴露没有消费者的独立 `time_weight`，以免把未来的复习调度或时间线排序误写成当前能力。

SparseRetriever 使用 Qdrant 稀疏向量，目标是保留函数名、错误码和专有实体等词汇级信号，不应用时间衰减，也不设分数阈值：BM25 原始分没有上界，阈值会依赖语料。

默认 HybridRetriever 并行执行两路召回；任一路普通异常会退化为空结果，但 `StorageOfflineError` / `StorageReadError` 会重新抛出，使上层能够区分存储不可用与“确实没有相关记忆”。取消等非 `Exception` 的 `BaseException` 同样向上传播，不会被当作某一路的检索结果交给融合。

Hybrid 的 dense/sparse 两路可以分别在配置中关闭；关闭的一路由 `NoOpRetriever`（总是返回空结果）顶替，Hybrid 始终持有两个检索器并照常融合，不在调用处判空。两路同时关闭没有召回来源，配置加载时显式失败。

`RetrievalQuery.keywords` 当前没有进入 `get_search_text()`，两路实际都使用 `semantic_query` 生成向量。换言之，Gateway 已能给出 keywords，但它们尚未形成独立 sparse query 输入，这是当前分析契约与检索实现之间的缺口。

## 5. Fusion 与 Rerank

Hybrid 融合 Dense/Sparse `SearchResults` 后，按调用方请求的候选数截取；融合本身返回全部结果，既不截取，也不设分数阈值。

当前 Fusion 有两种：

- Reciprocal Rank Fusion：按两路名次合并，适合不直接比较异构原始分数；
- Adaptive Weighted Fusion：按 debug/concept/timeline/brainstorm 模式组合 dense、sparse、confidence 和 vitality 因素。

默认配置使用 RRF。

重排序不属于任何检索器，而是 RetrievalEngine 在召回之后的独立阶段：引擎先按重排器的 `candidate_count(top_k)` 向检索器索取候选，交给重排器后再截取 top-k。重排能独立于召回策略启用，dense、sparse 与 hybrid 都接收同一个重排阶段；检索器只负责“找什么”，不感知后续是否精排。配置位于 `patchouli.retrieval.reranker`，与 `retriever` 并列；写在旧位置 `retrieval.retriever.reranker` 时配置加载显式失败并提示迁移，而不是被静默忽略。

重排阶段始终存在：`retrieval.reranker` 关闭时由 `NoopReranker` 顶替，候选数等于 top-k、结果原样返回；配置开启但未装配重排服务时同样退化为 `NoopReranker` 并记录 warning。CrossEncoderReranker 以配置的 `top_k`（默认 20）作为候选池，通过 MemoryCompiler 的 `DENSE_EMBEDDING` target 构造候选文本，避免维护另一套排序文本拼接。

CrossEncoderReranker 不等待重排模型加载：模型空闲卸载后或尚未加载完成时（驻留状态不是已加载，见 [Patchouli](./README.md#41-模型驻留与空闲卸载)），这一次按召回顺序原样返回、由引擎截取最终条数，记录 warning 并触发后台预取，之后的检索恢复重排。重排计算抛出异常时同样返回召回结果并记录 warning。两种降级的结果相同：这一次的排序质量下降，只在日志中可见。重排是对召回的精排，让一次检索等待 2～3 秒的模型加载，代价高于一次未经精排的结果；嵌入模型没有这样的退路，dense 召回与写入都等待它加载。

召回、融合与重排的分数尺度互不相同，同一个阈值数字只能对其中一种有意义，因此分数阈值只作用于 Dense 召回，交给重排的候选即粗筛后的结果：

- Sparse 不设阈值（见第 4 节）；
- 融合分数不设阈值：RRF 只反映名次，无意义查询的第 1 名与相关查询的第 1 名得分相同；加权融合直接相加 cosine 与 BM25 原始分，尺度随查询变化；
- 重排分数不设阈值：CrossEncoderReranker 用 sigmoid 把分数映射到 0–1，只用于排序与展示。

阈值与条数都不由调用方传入。检索结果条数只由 `patchouli.retrieval.retriever.top_k` 决定（混合检索默认 5）：任务进程的预检索、MTP SEARCH 与 MCP 检索都不携带条数，三者每次得到的条数上限相同；经 dense 阈值粗筛后可能更少。Import Bus 不检索。引擎在每次检索时读取这一项，按它向重排器索取候选池，并且只在重排之后截取一次；运行配置中的这一项被原地改写后，下一次检索即按新值截取，设置页保存后立即生效（[System 配置](../system/configuration.md#21-个人覆盖与保存)）。检索器为 dense 或 sparse 时，同一字段（默认 50）既是该检索器的召回条数，也是结果条数；在混合检索中，`retriever.dense.top_k` 与 `retriever.sparse.top_k` 只是两路召回的条数。

已删除的配置键在出现时使配置加载显式失败，而不是被静默忽略：`retrieval.retriever.sparse.score_threshold`（以及 Sparse 检索器的 `score_threshold`）、Hybrid 顶层的 `score_threshold`、融合配置的 `final_top_k`（由 `retrieval.retriever.top_k` 取代）。

## 6. 与 MemoryCompiler 的边界

Retrieval 只返回 atoms。当前主要调用者分别编译：

- workspace 任务进程（在 CPU 分配时编译预检索返回的检索原子）：`RETRIEVAL_CONTEXT`；
- Koakuma MTP SEARCH/READ：retrieval envelope 或 `READ_RESULT`；
- MCP 入口的 `memory_search`/`memory_read`：关闭 header/footer 的 retrieval envelope 或 `READ_RESULT`；
- 子 Agent orchestration：`SHARED_CONTEXT_INJECTION`；
- 向量索引与 reranker：dense/sparse embedding targets。

详细 target 与预算策略见[MemoryCompiler](./memory-compiler.md)。Retrieval 不应再次引入 full/cascade/compact renderer。

## 7. 访问与生命力副作用

检索结果产生与“记忆确实被使用”不是同一事实：

- `retrieve_async()` 会对返回 atoms 重新计算内存中的 vitality，当前 `persist=False`；
- workspace actor API 在每次检索交付结果之后，以 `memory.search` 授权返回的 scope 调用 `patchouli.public.memory.record_retrieval_hits`，为交付的记忆逐条记录 HIT（来源 `workspace.search`）：任务进程的预检索、Alice 的 SEARCH 与 MCP 的 `memory_search` 都经这里；同一批按记忆去重，尽力而为，单条失败只记日志，没有结果时不记录；root API 的管理读取不记录 HIT；
- MTP 明确引用可走 citation route，触发生命周期强化；
- `update_access_stats()` 提供批量访问统计入口，但不是 RetrievalEngine 内部隐式副作用。

将副作用放在调用方明确的时点而非底层 retriever 中，可以避免预览、重试或内部排序无条件增加访问次数。命中在检索时记录（owner，2026-11-07），不等 Actor 有输出，也不区分结果是否被用上：HIT 表示记忆被交付给了 Agent，本轮之后失败、停止或没有输出也不撤回。HIT 只刷新最近访问时间，不计访问次数、不加事件加成，与问题无关的检索结果因此不会抬高 vitality；记忆确实被使用由 CITATION 表达（[生命周期](./lifecycle.md#3-强化事件)）。

## 8. 失败与降级

普通检索传播存储故障、未知程序异常与取消。稠密、稀疏或混合召回失败时，不返回空结果。重排模型未加载或重排计算失败时可以直接交付召回结果（第 5 节）。[Profile 解析](#24-agent-profile-解析)的错误由 CALL 或 CPU 分配边界各自处理，调用方可以区分文件缺失、配置无效与停用，详见[错误模型](../contracts/error-model.md)。

空结果表示成功读取后没有命中，或调用策略显式跳过检索。提示词使用[公开的记忆可用性](./memory-library.md#4-健康语义)，不能从一次空结果或一次成功的 Profile 读取推断中期存储是否可用。

## 9. 当前限制

- `tags`、`time_range` 尚未转换为 Qdrant filters；
- Gateway keywords 尚未进入独立 sparse query；
- Hybrid 下 Sparse 不受阈值约束，弱相关查询的结果可能主要来自 BM25 命中，无意义查询不保证返回空结果；
- 加权融合直接相加 cosine 与未归一化的 BM25 原始分，尺度随查询变化（默认配置使用 RRF，不受影响）；
- 普通异常可能被投影为空结果，调用方只能通过观测区分；
- 普通检索不搜索休眠记忆，也不自动 revive；
- 当前 retrieval response 主要暴露 atoms，`SearchResult.match_reason` 等解释元信息没有完整进入公共响应；
- Workspace ownership hard filter 与 actor policy 已由中期存储统一执行；Generation 的 dedup search 同样独立传入归属与发起者，SETTLE 使用无 Team 的保留 system actor，只能查重本域 PUBLIC 记忆（legacy record 兼容已随存量迁移删除）。

修复这些缺口时应优先保持身份硬过滤和 Retrieval/Compiler 解耦，不能为了快速接入一个新字段而把 prompt 或跨系统状态重新塞回 retriever。
