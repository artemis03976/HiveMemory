---
title: Runtime State Durability and Recovery Governance
status: governance
owner: system
scope: cross-subsystem-state-durability-and-crash-recovery
code_paths:
  - src/hivememory/components/
  - src/hivememory/patchouli/runtime/
  - src/hivememory/patchouli/control/
  - src/hivememory/agent_runtime/
  - src/hivememory/alice/interface/
  - src/hivememory/alice/run/
  - src/hivememory/alice/orchestration/
  - src/hivememory/workspace/intents/
  - src/hivememory/workspace/cache/
  - src/hivememory/memory_library/
related_docs:
  - docs/components/runtime-and-bus.md
  - docs/archive/plans/v0.6.1-local-work-queue-runtime.md
  - docs/governance/reliability/idempotency-and-retry.md
  - docs/workspace/README.md
  - docs/patchouli/artifacts.md
  - docs/alice/pending-atom.md
  - docs/alice/agent-runtime.md
  - docs/components/observability.md
last_reviewed: 2026-12-28
---

# 运行时状态持久化与故障恢复治理

本文统一处理 HiveMemory 中“进程退出、worker 崩溃、请求迁移或单次写入失败后，哪些状态必须能够恢复，以及恢复时如何避免重复副作用”的跨版本治理问题。它不要求把所有对象都写入数据库，也不替代[进程内工作队列](../../components/runtime-and-bus.md#3-进程内工作队列)对调度的设计。具体的持久化切片只有在绑定版本和验收出口后才形成独立 Plan（第 4.5 节）。

项目的核心命题是把易逝 Context 转化为可寻址、可验证、可演化的 Memory 资产。如果 Agent frame、PendingAtom、Generation task 和来源写入在进程退出后全部消失，这条命题只能在单次进程生命周期内成立。因此本治理主题首先建立“状态的耐久性等级”，再按所有权逐步补齐持久化和恢复，不把 RuntimeEvent 或日志误当成业务状态数据库。

## 1. 当前状态与问题证据

| 状态或资产 | 当前真相源 | 当前缺口 | 处理方向 |
|:---|:---|:---|:---|
| `MemoryAtom`（含活跃/休眠状态）与向量索引 | 中期记忆的记录系统（SQLite 单文件）；Qdrant 只是从它派生、可重建的索引，差异由对账补齐（[MemoryLibrary](../../patchouli/memory-library.md#12-中期记录系统与派生索引)） | 与 Artifact 写入不是原子事务，失败可能留下未引用的版本 Artifact；记录系统同步级别为 NORMAL，断电可能丢失最后几次提交 | Artifact 与记录系统之间的写入序列与幂等提交 |
| Artifact | filesystem adapter | 没有完整反向索引、orphan/ref 扫描和 compare-and-set；同一 id 的覆盖保护不足 | 版本化写入、引用一致性扫描、保留/删除策略 |
| Active topic / `TopicData` | 每个话题一条只追加的日志（`patchouli.perception.topic_dir`），随时落盘，启动时重放读回；内存中只放池中话题的读取值（[短期记忆](../../architecture/short-term-memory.md#7-保存与重启)） | 日志不 fsync，断电可能丢失最后几行；沉淀进度在生成完成时才记下，崩溃或关闭时没有完成的沉淀在重启后重做，已写下的记忆可能被复述，交给查重；日志只增长，话题退役后整个删除 | 断电耐久（fsync）与日志压缩按真实需要另定 |
| WorkspaceAsset / opaque ref | workspace 的进程内 `WorkspaceAssetStore`（组合根装配） | asset、representation、ref 与 lease 不跨重启保留；shutdown 时随 Store 清空 | 保持当前进程内 ephemeral 语义；仅在已有 Topic settlement 交接中由 ref 反查当前 Store，不为旧 ref 建立恢复承诺 |
| Passive/Active interaction submission | 重建分支没有交互提交队列：话题库[写成一轮之后才返回回执](../../patchouli/README.md#接收一轮交互)，原文即真相 | 拆除前的进程内提交队列在重启后丢失已接纳的提交，这一缺口随队列一起移除；原文的耐久性见 Active topic 一行 | 整轮交互直接接收，不经队列 |
| Memory generation task | 重建分支尚未恢复生成任务。拆除前为 `MemoryGenerationQueue` 加进程内工作存储，Controller 保留有限领域投影；正常关闭时未执行的 work 写进保存文件（[记忆生成](../../patchouli/generation.md#62-提交阶段关闭时保存与启动时继续)） | 拆除前：崩溃或强制结束时 work 丢失；已结束任务的快照在正常关闭时写进任务历史（最近 100 条、7 天以内），崩溃时丢失；运行中 extractor 不能 checkpoint，关闭时在提交之前被中止的任务从头重跑 | 进程内工作队列不提供存储；恢复承诺见[生成任务的持久化与恢复](../../plans/memory-generation-task-recovery.md)（草稿），lease 仅作为候选机制 |
| PendingAtom / alias / intent | workspace `WriteIntentRegistry`，唯一状态机；正常关闭时写盘、启动时先于 Patchouli 恢复保存的工作读回（[读取视图与写入意图](../../workspace/read-view-and-write-intents.md#31-写盘读回与保留期)） | 句柄自登记起保留 7 天；崩溃时这段时间的登记丢失；没有 replay 或通知未送达补偿，结局不明经重试提交仍然不明时保持 MATERIALIZING 直到保留期满 | 持久化 intent、状态、resolution 和 settlement cursor |
| Agent frame / run | `ExecutionFrame` 与 Alice runtime 内存对象 | frame、迭代进度和消息事实不可恢复；请求迁移后不能继续执行 | 版本化 checkpoint 与明确 resume policy |
| workspace Profile/atom cache（含 CALL 目标） | `WorkspaceReadView` 持有按 Workspace/UUID 与 alias 定位的 AtomCache、按 Workspace/alias 定位并在命中时重验当前 actor 的 ProfileCache | 已接 canonical 变更的内联失效与在途回填代次校验；通知无重试/replay，不跨重启保留 | 保持 ephemeral derived 语义；失效只删除派生项，冷读重建并重验归属与 actor policy，不把 cache 当事实 |
| RuntimeEvent | 进程内 bounded ring buffer | 允许丢失、不可跨进程连续，不是审计账本 | 继续作为 best-effort 观测；需要历史时建立独立审计/任务查询模型 |
| feedback/reinforcement history 与 GC stats | 主要为进程内历史 | 跨会话无法解释反馈来源，维护统计重启即归零 | 按产品与审计需要选择持久化事件或聚合快照 |

canonical 变更事件已经覆盖每次中期提交尝试的进程内失效（只改 `meta.lifecycle` 动态状态的 patch 不影响读取视图，不发布），但它不是 durable accepted 或持久化确认。PendingAtom 结算仍经功能事件更新 registry；事件丢失可能留下 MATERIALIZING，当前没有权威任务结果对账恢复。登记直接进入 MATERIALIZING，ACK 等待生成队列接纳；后续 CPU 失败、取消或进程关闭不撤回写入。正常关闭时登记与未执行的工作一起写盘、下次启动读回，崩溃时一起丢失，不能把 ACK 当作 durable accepted。证据见[写入意图与读取缓存集成测试](../../../tests/integration/workspace/test_intent_registry_and_read_cache.py)和[中期变更事件集成测试](../../../tests/integration/patchouli/test_memory_change_events.py)。

这些对象不能使用同一个“是否持久化”开关解决。Active topic 的原始 blocks 可能因隐私、容量和成本而保持短期；PendingAtom 的写意图、已接受的 interaction 和已经对用户承诺的 task 状态则不能在重启后无声消失。

## 2. 目标与非目标

### 2.1 目标

1. 为核心状态建立耐久性等级、所有者、schema version、恢复入口和删除语义；
2. 让已经对调用方返回 durable accepted 的工作在进程重启后能够查询、继续、重试或进入明确失败终态；
3. 使 Artifact、MemoryAtom 和 PendingAtom settlement 的跨存储失败可诊断、可重试、可补偿；
4. 为 Agent frame 和生成任务定义安全 checkpoint 边界，不伪造任意模型调用都可恢复；
5. 以单机 SQLite/文件等轻量方案优先，不先引入分布式协调服务；
6. 让持久化状态与 RuntimeEvent、日志和缓存保持清晰分工；
7. 为每一类恢复路径提供故障注入、幂等和数据一致性测试。

### 2.2 非目标

- 不在本治理主题中要求分布式数据库、跨节点 leader election 或 exactly-once execution；
- 不把所有 RuntimeEvent 变成永久审计日志；
- 不承诺同步模型调用、任意 syscall 或外部 HTTP 调用可以从中间 token 位置恢复；
- 不把所有短期 topic blocks 自动写入长期记忆或 raw evidence store；
- 不替代进程内工作队列对领取、重试、容量与关闭的具体设计；
- 不在没有产品证据的情况下承诺完整 chat history restore 或 conversation branching。

## 3. 耐久性等级

所有需要纳入本治理主题的状态先归入以下等级：

### 3.1 Durable authoritative

这是业务成功后必须保留的事实，例如 MemoryAtom、Artifact、版本、明确接受的 interaction、PendingAtom settlement 结果和可查询的用户 Job。它必须拥有稳定身份、schema version、写入成功条件和恢复查询入口。

### 3.2 Recoverable execution state

这是为了继续或安全终止一次工作而保存的状态，例如 queued/running/retry-wait work、PendingAtom materialization intent 和 Agent run checkpoint。它可以最终过期，但不能在进程退出后无声消失。

### 3.3 Ephemeral derived state

这是可以通过 authoritative state 重建、或明确允许丢失的状态，例如 RuntimeEvent ring buffer、retrieval cache、Profile cache、临时 topic working set 和进程内统计。文档必须明确它的重建和丢失语义，代码不得把它当成唯一业务真相。

## 4. 目标架构原则

### 4.1 状态所有者不因持久化而改变

持久化 adapter 保存领域状态，但不取得领域解释权：

```text
Alice owns run / frame / MTP execution semantics
Workspace owns task process / PendingAtom registry / derived read views
Patchouli owns MemoryAtom / Artifact / lifecycle / memory task semantics
Components provides work lifecycle mechanisms; System assembles shared facilities
Storage adapter owns bytes, transactions and indexes
```

如果一个通用 recovery service 开始解释 MemoryAtom、MTP 或 Agent Profile，它就会重新成为跨域 God Object。

### 4.2 写入成功必须有明确含义

调用方只能在相应持久化条件满足后收到 `accepted`、`created` 或 `completed`。如果首期只承诺进程内 accepted，响应和文档必须明确是 best-effort，不得使用 durable 语言掩盖丢失窗口。

### 4.3 恢复优先使用状态记录，而不是重放观测事件

RuntimeEvent 可帮助诊断恢复过程，但它可能丢失、乱序或被禁用。恢复必须读取任务登记、PendingAtom record、Artifact ref、MemoryAtom version 和 saga state 等权威记录。

### 4.4 以 at-least-once 为默认，依赖幂等避免重复副作用

持久化不会自动带来 exactly-once。每个恢复动作都必须配合稳定 idempotency key、状态迁移保护或 compare-and-set；完整规则由[跨子系统幂等性与重试治理](./idempotency-and-retry.md)统一定义。

### 4.5 已接纳工作的持久化门槛

进程内[工作队列](../../components/runtime-and-bus.md#3-进程内工作队列)只在一次进程生命周期内交接已接纳的值，没有存储端口，也不保存执行结局。跨重启的承诺由使用队列的业务另行设计，不能让队列与业务的任务登记各存一份状态真相。旧的 Local Work Queue Runtime 曾以 SQLite WorkStore 为跨重启的优先候选，相关约束随存储端口一起退出，历史见 [v0.6.1 归档计划](../../archive/plans/v0.6.1-local-work-queue-runtime.md)。

至少满足以下条件之一后，才评审具体的持久化实施：

1. 已接纳的工作必须在进程重启后继续、重试或可查询；
2. 真实后台解析、Document/Research 等负载需要 durable accepted 语义；
3. 人工恢复需要稳定的列出、重放或放弃操作面；
4. 现有进程内状态丢失已经形成可复现的数据丢失或重复副作用。

首个切片仍限定为单机、零额外服务，不引入 Redis、分布式 worker、leader election、DAG 或 exactly-once 承诺。实施时守住以下约束：

- **崩溃恢复先定所有权。** 等待中的工作重启后可以按原顺序恢复；崩溃时正在执行的工作必须先有明确的所有权、崩溃检测和安全重放规则，不能启动时一律改回等待。若选择 lease，必须同时冻结 owner token、续租、过期时钟、最大执行期、过期后的竞争和旧 worker 晚到结果的拒绝规则。
- **持久化不带来 exactly-once。** 处理方仍按至少一次投递设计；记录的原子迁移不能自动让 Qdrant、Artifact 文件、模型调用或 PendingAtom 结算只发生一次。
- **状态真相只保存一份。** 重复提交、冲突检测、结局与保留期都以持久化记录及其唯一约束为准；为加快查找建立的索引只能是可失效、可重建的缓存。
- **schema 可迁移。** 保存的任务定义带版本，旧版本可以迁移或安全进入阻塞状态；不能把未知字段静默丢弃，也不能持久化任意 Python 对象、closure、lock、client 或 coroutine。
- **不静默降级。** 存储不可用或 schema 不兼容时，就绪与诊断明确报告，不得回退到进程内实现后继续声称 durable accepted。一次迁移要说明哪些工作已获得 durable accepted，不能在同一响应口径下混用两种承诺。

建立具体实施 Plan 时，验收至少覆盖：重启后等待中的工作可以恢复、终态可以查询；崩溃时正在执行的工作按选定算法进入可验证的恢复路径，旧的执行者不能提交晚到的终态；重复提交不产生重复工作或业务副作用，同一标识不同内容明确冲突；事务中断、数据库锁定、磁盘写满、损坏的 schema 与迁移失败都有故障注入；保留期清理不破坏唯一键、查询与恢复；存储不可用时健康状态与公开的 accepted 用语准确降级；当前设计、配置、Help、运维恢复步骤和数据删除语义同步更新。生成任务的恢复承诺见[生成任务的持久化与恢复](../../plans/memory-generation-task-recovery.md)（草稿）。

## 5. 未排期治理工作包

### Phase D0：状态清单与承诺分级

1. 为 System、Gateway、Alice、Patchouli、Artifact、Lifecycle、Frontend request 建立 durability matrix；
2. 标记每个 API 的 `ephemeral accepted`、`durable accepted`、`completed` 和 `recovered` 含义；
3. 为已有文件、Qdrant、内存 registry 和 cache 画出 owner/source-of-truth 图；
4. 明确 retention、删除、隐私隔离和 schema migration 责任。

### Phase D1：工作项与 PendingAtom 恢复

1. 按第 4.5 节的门槛与约束，为已经对外承诺的工作（如 memory generation）保存可承诺的状态，状态真相只保存一份；
2. 为 PendingAtom intent、pending alias、settlement、resolution 和 cancel reason 建立可持久化 record；
3. 启动时恢复等待中的工作，处理崩溃时正在执行的工作，并把未知 schema 安全放入阻塞状态；若采用 lease，再把过期判定和安全重新领取纳入同一恢复算法；
4. 保证 task、settlement 和 pending state 的终态只由一个所有者推进；
5. 恢复时不重新派发已经结算的意图：结算是终态，恢复只处理尚未结算的意图。

### Phase D2：Artifact 与 MemoryAtom 恢复

1. 为 creation/version artifact 与 MemoryAtom 提交设计可重试写入序列和引用状态；
2. 增加 orphan artifact、dangling ref 与 hash mismatch 扫描（向量索引与记录系统的差异已由对账处理）；
3. 为 artifact retention、用户删除和版本保留策略提供明确入口。

### Phase D3：Agent run 与 frame checkpoint

1. 先定义可以安全 checkpoint 的边界：frame 输入、已确认 TurnEvent、MTP action result、PendingAtom intent 和 iteration budget；
2. 不保存不可序列化的 coroutine、lock、model client 或外部连接；
3. 恢复时必须重新解析配置、身份、Profile 和可用工具，并验证 checkpoint schema/version；
4. 对不能恢复的同步 syscall、模型流和外部副作用进入明确 interrupted/needs-retry 终态；
5. 只有真实产品场景需要时，才把 chat history restore 暴露给前端。

### Phase D4：反馈、维护和运营恢复

1. 根据产品与审计需要持久化 feedback event 或用户可解释的聚合状态；
2. 为 lifecycle gardening、GC、reconciliation 和 cleanup 记录可查询的 run/outcome；
3. 区分可重建的健康快照、历史审计和业务状态；
4. 为 retention、压缩、删除和归档建立定期维护任务，但不让维护直接改变业务正确性。

## 6. 治理成熟度目标

- 关键状态清单中每个对象都有 owner、source of truth、durability level、schema version、retention 和恢复策略；
- 重启后等待中的 memory task 和 PendingAtom settlement 能继续、重试或进入明确终态；
- abandoned running work 不会永久卡住，也不会无保护地重复产生副作用；若采用 lease，其过期语义有完整测试；
- Artifact/MemoryAtom 的故障注入可以发现并补偿中间态；
- Agent checkpoint 不会把取消、超时、同步 syscall 或不完整模型输出伪装成成功恢复；
- RuntimeEvent 丢失、禁用或订阅者失败不会改变持久化业务结果；
- 旧 schema 能迁移或安全进入 blocked 状态，不能静默按错误版本执行；
- 已接纳工作的结局、冲突检测与保留期只来自一份持久化记录，不依赖第二份不可重建索引；
- 相关单元、重启模拟、故障注入和数据一致性测试全部通过；
- 当前文档、公开 API 和 Help 明确区分进程内 accepted 与 durable accepted。

## 7. 依赖与风险

本治理主题依赖[跨子系统幂等性与重试语义](./idempotency-and-retry.md)。[进程内工作队列](../../components/runtime-and-bus.md#3-进程内工作队列)不提供存储与 lease 契约；持久化阶段必须先定义 claim ownership、崩溃检测与安全重放，再决定是否采用 lease。身份隔离治理必须先定义哪些 record 对哪个 `IdentityScope` 可见，以及 Workspace ownership 在哪个最终边界校验。

主要风险是过早把所有内存对象写入持久化层，导致 schema、隐私和迁移成本快速膨胀；因此首期应优先保护已经对外承诺的工作项和写入意图，保留短期 topic、cache 与 RuntimeEvent 的明确 ephemeral 语义。
