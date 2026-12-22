---
title: Patchouli Memory Lifecycle
status: current
owner: patchouli
scope: vitality-reinforcement-gardening-and-archive
code_paths:
  - src/hivememory/engines/lifecycle/
  - src/hivememory/patchouli/services/lifecycle.py
  - src/hivememory/memory_library/mid_term/store.py
  - src/hivememory/patchouli/runtime/route_bindings.py
related_contracts:
  - docs/components/runtime-and-bus.md
  - docs/contracts/routes-and-events.md
last_reviewed: 2026-12-22
---

# 记忆生命周期

长期记忆不能只增不减。若每次检索命中都永久提高优先级、每次对话都新增副本而从不衰减，检索结果最终会被“曾经有用”但已经过时的内容占满。Lifecycle 为记忆建立一组可解释的时间、使用与反馈信号，并把低生命力记忆移出中期检索热集合，同时保留显式复活路径。

生命周期不是自动判真器。高生命力只表示一条记忆近期、常用或得到正向信号，不代表内容一定正确；负反馈降低 confidence 与 vitality，也不会替代人工删除或版本修订。

**[开发线](./README.md#43-开发线上装配的能力)不装配中期记忆。** 下文说明保留的生命周期实现。启用 Profile 或短期记忆都不会启动回收任务，归档与复活也不经过书库。

## 1. 分层责任

```text
LifecycleFamiliar
  -> MemoryLifecycleEngine
       -> VitalityCalculator
       -> DynamicReinforcementEngine
       -> PeriodicGarbageCollector -> MidTermMemoryStore.is_archived / archive
  -> MidTermMemoryStore.reconcile_quietly / revive
```

- Familiar 暴露业务入口与 scheduler callback；
- LifecycleEngine 协调评分、事件和 GC；
- Calculator 是纯分数计算（注入决策时刻，读取 `decay_anchor_at`）；
- ReinforcementEngine 读取当前原子、纯计算本事件授权字段，经受限 `patch_payload` 提交；
- 回收器从刷新过分数的记忆中筛选候选，直接交给中期库执行归档。

全局调度器只决定 gardening 何时运行，不拥有生命力公式或 archive 规则。

公共 citation、feedback 与管理入口在 owner 边界从授权 `IdentityScope` 拆出归属；Lifecycle 内部的强化、patch、archive 与 revive 只接收 `belong_to: WorkspaceIdentity` 或对应复合键，不传递 scope，也不借来源 Agent 推导权限。资源归属始终校验；这些已获授权的状态变更不再按某个 actor 的读取策略筛选目标，避免 PRIVATE/TEAM 记忆的维护随最后访问者而改变。Gardening 是跨 Workspace 的可信维护遍历，不对外提供 actor 读取视图。

## 2. 生命力模型

当前公式为：

```text
V(t) = clamp(V0 * D(t) + A(access) + B(events), 0, 100)

D(t) = exp(-lambda_eff * days_since_decay_anchor)
lambda_eff = decay_lambda * (2 - intrinsic_value)
A(access) = access_boost_coef * log(1 + access_count)
B(events) = event_vitality_boost
```

- `V0` 默认 100，使新记忆从高生命力开始；
- 衰减基准是 `meta.lifecycle.decay_anchor_at`（创建时等于 created_at，CITATION 与内容修订推进；HIT、普通访问、反馈与评分刷新不推进）——`updated_at` 是内容事实，不参与衰减；决策时刻经注入的 `now` 提供，可在测试中固定；
- intrinsic value 按 memory type 调节衰减速度，取 `patchouli.lifecycle.vitality_calculator` 的 `fact_weight`（0.9）、`resource_weight`（0.8）、`reflection_weight`（0.7）与 `user_profile_weight`（0.6），其他类型取 `default_weight`（0.5）。资源记忆的真相在源头、会过时，所以不是最抗衰减的一类；配置模型禁止多余的键，个人覆盖中残留已删除的权重键会让启动失败；
- access boost 使用对数曲线，访问越多仍增长，但边际增益下降；
- event boost 单独累积，避免每次重算时丢失强化历史；
- confidence 当前不参与起始分数或衰减公式，只在负反馈等其他环节使用。

这种模型保留了“遗忘是默认趋势，使用与复习可以抵抗遗忘”的设计理念。它不是统计学习得出的最优公式；权重仍是可配置的工程启发式，需要以实际命中质量评估。

## 3. 强化事件

当前四种事件为：

| 事件 | 默认 event boost | access count | last_accessed_at | decay_anchor_at | confidence |
|:---|---:|:---:|:---:|:---:|:---:|
| `HIT` | 不变 | 不变 | 推进 | 不推进 | 不变 |
| `CITATION` | +20 | +1 | 推进 | 推进 | 不变 |
| `FEEDBACK_POSITIVE` | +50 | +1 | 推进 | 不推进 | 不变 |
| `FEEDBACK_NEGATIVE` | -50 | +1 | 推进 | 不推进 | ×0.5 |

HIT 表示一次被动检索命中：记忆被交付给了 Agent，不说明被用上。每次检索都为全部结果记录 HIT，若计入访问次数或事件加成，经常被带出的无关记忆会被持续抬高；推进衰减基准则会让经常被召回的旧事实永不衰减。因此 HIT 只刷新 `last_accessed_at`，生命力不变（owner，2026-11-07）。CITATION 表示 Agent 或用户显式使用，当前把它视作主动复习并推进 `decay_anchor_at`，对应“主动回忆重置遗忘曲线”。内容事实（`meta.updated_at`、`meta.version`）与版本 Artifact 不被任何强化事件触碰。

HIT 以外的事件读取当前原子、统一重算 vitality 后，把本事件授权的 lifecycle 字段经 `patch_payload` 受限提交：只提交 access_count、last_accessed_at、event_vitality_boost、vitality_score（及 CITATION 的 decay_anchor_at / 负反馈的 confidence_score）；HIT 只提交 last_accessed_at。所有事件都不做整原子 upsert、不重算向量。

事件 history 默认只在 ReinforcementEngine 内存中保留，最大 10000 条，用于当前进程的调试与统计；它不是持久化审计日志。动态状态随 `meta.lifecycle` 聚合持久化。

## 4. Gardening 与垃圾回收

记忆园艺是一次对账与回收。生命周期使魔先请中期库[核对向量索引](./memory-library.md#12-中期记录系统与派生索引)。对账失败时记录告警，保留索引可能落后的标记，继续回收。取消会向上传播。回收按以下顺序进行。

1. 从记录系统读出最多 10000 条活跃的中期记忆；
2. 重新计算每条 vitality 并持久化；
3. 选择 `vitality_score <= low_watermark` 的候选，`USER_PROFILE` 不参与；
4. 按分数升序截取 `batch_size`；
5. 用每条候选的 Workspace 归属与记忆标识查询同一份中期库，跳过已休眠的记忆，逐条归档其余候选。单条查询或归档失败时记录错误，继续下一条。
6. 返回成功归档的条数和本次耗时。

默认 low watermark 为 20，batch size 为 10。`force` 参数当前会沿调用链传递，但 collector 没有额外调度限制可绕过，因此不会改变实际筛选逻辑。

`USER_PROFILE` 不按生命力归档：它记录用户的长期偏好，长时间没有被检索命中并不说明它已经过时。时间衰减与命中信号衡量的是“近期是否被用到”，衡量不了这类记忆的价值，因此 collector 在筛选候选时跳过它；它的 vitality 仍照常刷新与展示，不再需要时由用户删除或修订。Agent Profile 不是记忆，不在中期库中，不受生命周期影响（[MemoryLibrary](./memory-library.md#15-agent-profile人偶图纸)第 1.5 节）。

生命力刷新由调用用例决定是否持久化：普通读取可用 `persist=False` 得到临时新分数；`persist=True` 经 `patch_payload` 只提交 `vitality_score`，不重算向量、不写版本 Artifact（gardening 先刷新全部候选，再把已更新 atoms 交给 GarbageCollector）。回收器不重新读取整批记忆或计算分数，只在逐条归档前核对休眠状态。

## 5. Archive 与 Revive

回收器提出归档，生命周期使魔接收显式复活请求。两者都用 Workspace 归属与记忆标识定位目标，由同一份中期库[在记录系统内切换状态](./memory-library.md#2-状态转移)。归档后记忆退出普通检索并释放别名。复活时若别名已被占用，操作失败，记忆保持休眠。检索无结果时不会触发复活。

## 6. 调用边界

检索命中、引用与管理反馈分别提供使用信号。检索也可临时刷新结果的生命力，默认不持久化。回收与复活有独立的局部入口，均依赖中期记忆。开发线没有挂载这组局部路由，也不注册记忆园艺任务。话题交互与短期进展不参与生命力计算。

## 7. 维护与可观测性

保留的调度入口将回收交给生命周期使魔。正常结束时返回归档数与耗时，整批读取或刷新分数失败时将错误传给调度器，由调度器发出 `maintenance.task.failed`。回收器在进程内累计扫描、归档、跳过与运行次数。

业务状态与观测状态保持分开：事件发布或统计失败不能改变已经完成的 archive，日志也不能作为恢复 MemoryAtom 的来源。

## 8. 当前限制

- 公式与权重是启发式配置，尚无基于真实任务的系统校准；
- `confidence` 尚未进入衰减调制，配置注释仍保留未来方向；
- reinforcement event history 与 GC stats 只在进程内；
- feedback 当前只折叠进 MemoryAtom 的 confidence/event boost 与进程内事件历史，没有可供 UI 跨会话恢复的逐用户反馈状态；
- gardening 每次最多读 10000 条，没有分页游标或分片 job；
- 休眠记忆没有自动检索与复活策略；
- `force` 当前不改变 collector 行为；
- 生命力高不等于事实正确，生命周期不能替代 provenance、版本和用户修订。

两条记忆的合并由生成查重提供信号，[合并任务](./generation.md#41-合并任务)计算内容，中期库在一个事务中写回与删除，Artifact 保存两边的版本历史。生命周期使魔不负责发现合并候选。

实际回收与休眠见[生命周期集成测试](../../tests/integration/test_lifecycle.py)，复活与索引同步见[中期库测试](../../tests/unit/memory_library/mid_term/test_store.py)。
