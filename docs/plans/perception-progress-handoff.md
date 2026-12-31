---
title: 话题时间线观测、感知划分与短期进展任务交接
status: active
owner: patchouli
scope: perception-progress-handoff
updates:
  - docs/patchouli/README.md
  - docs/patchouli/memory-library.md
  - docs/patchouli/perception.md
  - docs/patchouli/generation.md
  - docs/components/runtime-and-bus.md
last_reviewed: 2026-12-30
---

# 话题时间线观测、感知划分与短期进展任务交接

话题 A 刚收到第 13 轮。上次看到第 10 轮的读者，这次要读 11～13。上次看到第 12 轮的读者，只读 13。**话题库能说出 A 到了哪里。哪几轮算新增，取决于读者拿哪两次观测来比较。**

先独立推演[话题时间线的观测与比较](#1-话题时间线的观测与比较)，再把这项能力用到[感知修正](#2-感知修正)。沿[同一条时间线](#6-沿同一条时间线核对交接)核对到短期生成队列，见[分阶段实施与验收](#7-分阶段实施与验收)。

**已定设计。** 话题库交付一个 Workspace 的完整位置表，读者用普通字典按题比较两次观测。感知把观测、规划、推进分开。`plan_progress_tasks` 可以独立调用，上一轮划分中只有 `PendingProgress` 能参与下次计算。已经交接的段由短期负责，同题前一段还在写，新段也能按序接上。周期检查只是感知的一种用法。

**交付范围。** 从话题库读取末位，到感知划分、提交和推进，再到短期报告已安排位置并按序执行。本次一并交付局部路由、装配、调用方和测试。沿用已有的写作与存储格式，不改变公开路由，不依赖 Lab、任务持久化或中期沉淀计划。

下文的接口签名和代码为候选实现。现状对照取自 `dev/patchouli-rebuild` 的 `fc92606b`，实测取自 2026-12-30 基于该提交的隔离实验。分支实施后按第 7 节重新验收。

## 1. 话题时间线的观测与比较

只装话题库，两个读者可以各自选择观测时机。任何一个读者取走结果，另一个读者仍能按自己的上次观测求增量。

```text
读者选定 Workspace，记下本次时刻
  └─ TOPIC_GET_TIMELINE_POSITIONS → TopicFamiliar → TopicStore → TopicIndex
       └─ 同一归属下各非空话题的末位 → 读者取得 TimelineObservation
读者选择两次观测
  └─ current.diff(previous) → 有增长的话题及各自的新增区间
       └─ 需要原文时按区间调用 TOPIC_GET_INTERACTIONS
```

### 一次观测固定什么

按[话题的追加顺序](../architecture/decisions/0013-sessions-interactions-and-topics.md)，[每题的轮次](../../src/hivememory/memory_library/topics/models.py)从 1 连续编号。把同一 Workspace 各题的末位排在一起，就得到一个位置向量，用话题标识作键。一次观测还记下归属和观测时刻。位置决定读到哪一轮，时刻供后续判断停顿。

| 观测 | 时刻（秒） | 位置表 | 与第一次相比新增 | 与第二次相比新增 |
|---|---:|---|---|---|
| 第一次 | 300 | `{A: 10, B: 3}` | — | — |
| 第二次 | 3,720 | `{A: 12, B: 3}` | A 11～12 | — |
| 第三次 | 3,900 | `{A: 13, B: 4, C: 2}` | A 11～13、B 4、C 1～2 | A 13、B 4、C 1～2 |

每题只比较自己的两个末位。旧末位为 `p`，新末位为 `q`，增长时交付首末位置 `(p + 1, q)`，两端都包含。新话题从 1 起。第三次观测相对第一次得到 `{"A": (11, 13), "B": (4, 4), "C": (1, 2)}`。

**没有上次观测**与**上次观测为空表**有区别。前者只知道现状，后者能确定现在的原文全部新增。

```python
# 话题时间线的值对象。话题库交付独立的只读位置表。
@dataclass(frozen=True)
class TimelineObservation:
    belong_to: WorkspaceIdentity
    observed_at: float
    positions: Mapping[str, int | None]

    def diff(self, previous: "TimelineObservation") -> dict[str, tuple[int, int]]:
        if self.belong_to != previous.belong_to:
            raise WorkspaceMismatchError(details={"resource": "topic"})
        if previous.positions.keys() - self.positions.keys():
            raise ValueError("A previously observed timeline is missing")

        changed = {}
        for topic_id, last in self.positions.items():
            if last is None:
                continue
            before = previous.positions.get(topic_id, 0)
            if before is None or last < before:
                raise ValueError("Incompatible timeline observations")
            if last > before:
                changed[topic_id] = (before + 1, last)
        return changed
```

只比较同一次开馆、同一归属、按观测顺序取得的快照。停用话题保留键，值为 `None`，在本次开馆内不再可读。已知话题缺失或末位倒退时不能当作没有增长。闭馆时读者清空旧观测。位置相同也无法证明两次独立恢复的材料内容相同。

### 话题库交付的位置

当前[话题索引](../../src/hivememory/memory_library/topics/index.py)已经在 `topics.last_position` 维护每题末位。`TOPIC_SCAN_TIMELINES` 还把 `interactions` 的全库 `MAX(rowid)` 作为 `upper` 交给感知，下次由感知传回 `after`。其他 Workspace 写一轮也会改变这个数。

候选的[局部路由](../../src/hivememory/patchouli/contracts/local_routes.py) `TOPIC_GET_TIMELINE_POSITIONS(*, belong_to)` 取代上述扫描路由。[话题使魔](../../src/hivememory/patchouli/services/topics.py)经[话题库](../../src/hivememory/memory_library/topics/store.py)一次读出该归属下非空话题的标识与末位，按本次开馆的停用记录标出 `None`。只读索引，建空话题、登记归属和原样重交都不增加轮次。观测后再追加的原文留给下次。

位置表按[快照交付](../governance/data-model/mutability.md#2-边界交付)。话题库把本次查询新建的字典以 `MappingProxyType` 交出，不保留可写引用。各读者自行保存观测。只装话题库时，[话题路由](../../src/hivememory/patchouli/route_bindings.py)和观测值的比较仍可使用。

### 为什么直接比较完整位置表

**本次接受每次观测读取全部末位的开销。** 一个 Workspace 有 `N` 个非空话题、`K` 个增长，普通字典保存和比较位置表的开销随 `N` 线性增长。正常增量规划只按比较得到的 `K` 个区间读取原文。没有增长时仍读位置表，无需重读原文。[首次规划与恢复](#3-首次规划和恢复共用已安排位置)另算补读范围。

周期检查[默认每 30 秒一次](../../src/hivememory/config/runtime.py)。在一个 Workspace 中写入 2,000 个话题及其进展，分别建库两次，测得完整 `scan` 的耗时中位数如下。新增的一轮很短，未触发写作。

| 场景 | 现有实现 | 完整位置表 |
|---|---:|---:|
| 空闲 | 0.11 毫秒 | 1.04～1.08 毫秒 |
| 一题新增一轮 | 0.74～0.81 毫秒 | 1.54～1.65 毫秒 |

另用 10,000 个话题的合成索引单独测量位置读取与比较。一题增长时，两步合计中位数为 4.91 毫秒，其中单独比较已有的两张表为 0.79 毫秒。主要开销在读取和构造位置表。

[调度器](../../src/hivememory/components/scheduler/async_scheduler.py)在后台发起检查，扫描中的同步读取与计算仍会占用前台请求共用的事件循环。本次没有测量并发请求延迟。

按当前规模，先不引入结构共享、额外的版本索引或变更追踪。`topics` 目前没有按 Workspace 归属建索引。若实际出现性能瓶颈，先核对逐个 Workspace 查询末位的成本。优化读取与比较时，保持观测的含义和引擎的输入不变。

## 2. 感知修正

### 从观测到推进

感知使魔是读者之一。它为每个 Workspace 保存**上次采用的观测**和**当时各题的残余**。读到一份新观测，或者算出一份划分，都不会改动这对值。推进时一起替换。

```text
PerceptionFamiliar.observe_timelines(belong_to=workspace) → 本次观测
PerceptionFamiliar.plan_progress_tasks(observation=本次观测)
  ├─ 有上次观测 → 本次观测.diff(上次观测)
  ├─ 无上次观测 → 查 SHORT_TERM_GET_SCHEDULED_UNTIL，确定补读范围
  └─ 逐题处理有原文要读或有旧残余的时间线
       ├─ 有范围才查 TOPIC_GET_INTERACTIONS，读到本次观测的末位为止
       └─ MemoryPerceptionEngine.plan_progress_ranges(整轮, 旧残余, 本次时刻)
            → 按题返回 ProgressPlan(ranges, pending)，独立规划到此结束

周期检查 scan 依次调用以上两步
  ├─ 各题 ranges → 每段一个 ProgressTask → 同题一次 PROGRESS_ACCEPT
  │    └─ ProgressGenerationController.accept → WorkQueue.submit_many
  └─ 本 Workspace 全部交接成功 → advance_progress，采用本次观测与残余
```

沿用[现有周期检查用例](../../tests/integration/patchouli/test_perception.py)的输入和写作暂停点，以模型替身控制写作时机。现有实现提交五批，三批被拒。第 5,821 秒，11～13 和 14 一起被拒，直到 11～13 写成并再次检查，14 才入队。**实验版只提交两批。第 5,821 秒只交 14，短期把它排在 11～13 后面。** 两版均由感知读两次原文、写作者取材三次，最终写成三条进展。

| 入口 | 当前实现 | 本稿推演 |
|---|---|---|
| [感知使魔](../../src/hivememory/patchouli/services/perception.py) | 存扫描游标和旧划分，每次查已写位置，裁剪后交出扁平任务 | 比较观测，按题交出划分。只在首次与恢复时查短期 |
| [感知引擎](../../src/hivememory/engines/perception/memory_perception_engine.py) | 因本次停顿结束的段既交给调用者，又留在尾段中 | 已结束的段只出现在 `ranges`，余下部分只出现在 `pending` |
| [短期生成控制器](../../src/hivememory/patchouli/control/progress.py) | 同题有在途任务就拒收新批次 | 允许追加，队首写成后再执行下一项 |

### 谁记住哪个位置

沿用原型《话题系统读取契约的收束与增量发现》（`57ce8279`）和《新感知系统的建立》（`e1c7dfc3`）对读者进度与短期已安排位置的区分。以话题 A 为例。

| 位置 | 权威来源 | 此刻能说明什么 |
|---|---|---|
| 原文到 16 | 话题库 | 当前可读到第 16 轮 |
| 已观测到 14 | 感知上次采用的观测中 `positions[A]` | 本次新增 15～16。上次留下的 `PendingProgress` 另记第 14 轮的积量和首次接收时间 |
| 已安排到 13 | 短期生成队尾，队列为空时取已写位置 | 9～10、11～13 已由短期接手 |
| 已写到 8 | 短期库末条进展 | 1～8 已经写成 |

即使 14 恰好划完、没有残余，观测里仍有 A 的末位 14。这个值在划分之前就已取得。无需从交出去的段推算下次起点，也不持有那些段。

### 观测与独立规划

`PERCEPTION_PLAN_PROGRESS_TASKS` 仍直接绑定 `plan_progress_tasks`。候选签名将原来的 `belong_to` 换成含归属的本次观测，返回按题组织的划分。这样调用者能同时看到本次输入的边界和输出的范围，`ProgressPlan` 只表达划分。

```python
# PerceptionFamiliar
async def observe_timelines(self, *, belong_to: WorkspaceIdentity) -> TimelineObservation:
    now = self._clock()
    positions = await self._bus.request(R.TOPIC_GET_TIMELINE_POSITIONS, belong_to=belong_to)
    return TimelineObservation(belong_to, now, positions)

async def plan_progress_tasks(
    self, *, observation: TimelineObservation,
) -> dict[str, ProgressPlan]:
    owner = observation.belong_to
    previous, pending = self._observations.get(owner, (None, {}))
    if previous is not None:
        spans = observation.diff(previous)
    else:
        ends = {t: end for t, end in observation.positions.items() if end is not None}
        spans = {}
        if ends:
            scheduled = await self._bus.request(
                R.SHORT_TERM_GET_SCHEDULED_UNTIL, belong_to=owner, topic_ids=tuple(ends),
            )
            for topic_id, last in ends.items():
                covered = scheduled[topic_id]
                if covered > last:
                    raise TopicConflictError(details={"reason": "progress_timeline_mismatch"})
                if covered < last:
                    spans[topic_id] = (covered + 1, last)

    plans = {}
    for topic_id in spans.keys() | pending.keys():
        if observation.positions[topic_id] is None:
            continue
        rows = ()
        if topic_id in spans:
            first, last = spans[topic_id]
            rows = await self._bus.request(
                R.TOPIC_GET_INTERACTIONS, belong_to=owner, topic_id=topic_id,
                first_position=first, last_position=last,
            )
        plans[topic_id] = self._engine.plan_progress_ranges(
            rows, pending=pending.get(topic_id), observed_at=observation.observed_at,
        )
    return plans
```

读位置前取一次时刻，整个 Workspace 共用。只有残余的话题也要交给引擎，用空序列检查停顿。停用的话题不参加计算，下次推进时一并移除其残余。观测、读原文或划分失败都保留上次状态。

### 单独推进

```python
def advance_progress(self, observation, plans) -> None:
    self._observations[observation.belong_to] = (
        observation, {t: p.pending for t, p in plans.items() if p.pending is not None},
    )
```

| 用法 | 如何处理划分 | 何时推进 |
|---|---|---|
| 只看一次划分 | 查看各段、积量、原因和残余 | 不推进。正式检查仍从原处开始 |
| 连续观察划分 | 在独立实例逐次记录结果，无需写作者 | 每次记录后推进该实例，不影响生产 |
| 周期检查 | 组装并交接已结束的段 | 本次各题全部接纳后推进。没有任务时也推进，保留已经计量的尾段 |

推进时采用本次观测，只从相应的划分中提取残余。生产路径由不重入的周期检查顺序完成这三步，不采用先前的预览结果。连续观察若一直不推进，每次都会从同一个起点重新读取和计量。

## 3. 首次规划和恢复共用已安排位置

**补读范围和新增范围可能不同。** A 上次观测到 10，残余为 9～10，短期承担到 8。现在 A 到了 13。

| 感知还持有什么 | 读取原文 | 交给引擎的旧残余 |
|---|---|---|
| 上次观测和残余都在 | 比较 10 与 13，只读新增的 11～13 | 9～10 |
| 首次启用或整对状态已丢失 | 从短期已安排位置 8 之后补读 9～13 | 无 |

丢失观测时连同残余一起丢弃，否则第 9～10 轮会计量两次。短期只能给出接续工作的起点，无法还原原来的观测时机。已安排位置等于本次末位时无需读取，越过末位时报告冲突。

`SHORT_TERM_GET_SCHEDULED_UNTIL` 回答每个话题**短期已经连续承担到哪一轮**。正在写、等待重试或暂停的任务都还在队列里。队列中有任务时取队尾末轮，队列为空时取短期库末条进展的末轮，没有进展则为 0。感知和短期都不另存这个数。

[通用队列](../../src/hivememory/components/work_queue/queue.py)只增加读取指定键最后一项的能力。由控制器解释任务中的业务位置。只有缺少队尾的话题才合查一次[短期库](../../src/hivememory/memory_library/short_term/store.py)。

**本次沿用短期库的单次查询。** 本机实测一次查询 32,767 个不同话题时超过 SQLite 的绑定参数上限。预计未来一年内单个 Workspace 不会达到这个规模，本次不引入分批查询。

```python
# WorkQueue[T]
def peek_last(self, key: Hashable) -> T | None:
    group = self._groups.get(key)
    return group[-1].item if group else None

# ProgressGenerationController
async def scheduled_until(self, *, belong_to, topic_ids) -> dict[str, int]:
    positions = {}
    missing = []
    queue = self._queue
    for topic_id in topic_ids:
        tail = queue.peek_last((belong_to, topic_id)) if queue is not None else None
        if tail is None:
            missing.append(topic_id)
        else:
            positions[topic_id] = tail.last_position

    if missing:
        written = await self._bus.request(
            R.SHORT_TERM_LAST_POSITIONS, belong_to=belong_to, topic_ids=tuple(missing),
        )
        positions.update(written)
    return positions
```

[装配](../../src/hivememory/patchouli/runtime.py)按实际能力选择[局部路由处理者](../../src/hivememory/patchouli/route_bindings.py)。有短期库时，`SHORT_TERM_LAST_POSITIONS` 仍由 `ShortTermFamiliar.last_positions` 回答实际已写位置。新增的已安排位置查询只绑定一个处理者。

```python
RouteBinding.of(
    R.SHORT_TERM_GET_SCHEDULED_UNTIL,
    controller.scheduled_until if controller is not None else short_term.last_positions,
)
```

只有话题库、短期库和感知时，已安排等于已写，独立规划无需写作者或控制器。两个库的独立开闭与读取保持不变，见 [ADR-0004](../architecture/decisions/0004-memory-library-custody-criteria-and-independence-contract.md)。

**同一份原文在不同恢复场景下的读取范围不同。** A 到第 14 轮，以下都从空残余开始。

| 恢复时短期的状态 | 已安排至 | 感知读取 | 原因 |
|---|---:|---|---|
| 只丢失感知状态，进展写到 8，9～10、11～13 仍在队列 | 13 | 14 | 队尾已覆盖至 13，只重算尾段 |
| 整个实例重开，队列已清空，进展仍停在 8 | 8 | 9～14 | 库中只有前 8 轮已写成 |
| 重开时进展已写到 14 | 14 | 无 | 全部已覆盖 |

## 4. 引擎只接续未结束的尾段

沿用[整轮计量](../../src/hivememory/engines/perception/memory_perception_engine.py)和[不可变的范围与残余](../../src/hivememory/engines/perception/models.py)。`ProgressRange` 保留首末位置、积量和划分原因。`PendingProgress` 保留首末位置、末轮首次接收时间和积量。话题标识由外层映射提供。

**旧残余与本次读入的原文，恰好分成这次结束的各段和一个可选尾段。** 引擎只接收单题的连续整轮、不可变的旧残余和本次观测时刻。它不比较位置表，也不查询短期。结束的段不回流，删除 `ProgressPlan.remaining_after`、`ProgressPlan.last_position` 和单独的 `ready` 返回值。

```python
@dataclass(frozen=True)
class ProgressPlan:
    ranges: tuple[ProgressRange, ...] = ()
    pending: PendingProgress | None = None

# MemoryPerceptionEngine，展示自然划分路径
def plan_progress_ranges(self, rows, *, pending=None, observed_at) -> ProgressPlan:
    ranges = []
    for row in rows:
        if pending is not None and self._idle(pending.last_received_at, row.received_at):
            ranges.append(pending.span("idle_timeout"))
            pending = None

        first = row.position
        amount = estimate_turn_tokens(row.interaction.turn_events)
        if pending is not None:
            first = pending.first_position
            amount += pending.amount

        pending = PendingProgress(first, row.position, row.received_at, amount)
        if amount > self._after_tokens:
            ranges.append(pending.span("volume_threshold"))
            pending = None

    if pending is not None and self._idle(pending.last_received_at, observed_at):
        ranges.append(pending.span("idle_timeout"))
        pending = None

    return ProgressPlan(tuple(ranges), pending)
```

积量和停顿都取严格大于。第 11 轮的到来可以证明第 10 轮之后发生了停顿，第 11 轮自身又可能独立超过积量阈值。一次划分中整轮只计一次，超过阈值的部分不结转。计量到本次观测的末位后，用本次观测时刻减去末轮首次接收时间来检查停顿。

保留引擎已有的明确截止能力。`force_through` 只能指定本次输入能确认的计量末位。先按积量和停顿划分，仍有尾段才按明确截止结束，同一段只交出一次。样本结束、关闭系统和重新开馆都不构成明确截止请求。

## 5. 由 scan 组装任务，短期接纳后按序执行

周期检查直接消费规划结果。每个结束的范围对应一个不可变的 [ProgressTask](../../src/hivememory/patchouli/contracts/progress_tasks.py)，同题按顺序整批入队。`scan` 返回接纳的批数，进展写成到哪里由短期库回答。

```python
# PerceptionFamiliar，省略已有的逐 Workspace 规划错误汇总
async def scan(self) -> int:
    accepted = 0
    for owner in await self._bus.request(R.TOPIC_LIST_WORKSPACES):
        observation = await self.observe_timelines(belong_to=owner)
        plans = await self.plan_progress_tasks(observation=observation)
        try:
            for topic_id, plan in plans.items():
                if not plan.ranges:
                    continue
                tasks = tuple(
                    ProgressTask(owner, topic_id, span.first_position, span.last_position)
                    for span in plan.ranges
                )
                await self._bus.request(R.PROGRESS_ACCEPT, tasks=tasks)
                accepted += 1
            self.advance_progress(observation, plans)
        except (Exception, asyncio.CancelledError):
            self._observations.pop(owner, None)
            raise
    return accepted

# ProgressGenerationController
async def accept(self, *, tasks: tuple[ProgressTask, ...]) -> None:
    queue = self._queue
    if self._consumer is None or self._consumer.done() or queue is None:
        raise WorkQueueClosedError("Progress consumer is not running")

    head = tasks[0]
    queue.submit_many(tasks, key=(head.belong_to, head.topic_id))
```

- **交接失败。** 若 A 已接纳而 B 提交失败，采用新观测会漏掉 B，继续沿用旧观测又会重交 A。交接中断时清掉该 Workspace 的观测与残余并传播错误或取消。下次按各题已安排位置补读，跳过 A 已接纳的范围，重新计算 B 未交接的原文。其他 Workspace 的状态不变。
- **同题追加。** 去掉 `has_pending` 对整批接纳的限制。`PROGRESS_ACCEPT` 正常返回即接纳，不再返回拒收布尔值。自动提交只由不重入的周期检查发起。通用队列维持同键顺序，不负责判断业务范围是否重复。
- **执行顺序。** [短期使魔](../../src/hivememory/patchouli/services/short_term.py)在实际领取时取已有进展和本段原文。11～13 开始写时需要截至 10 的进展，14 开始写时需要截至 13 的进展。前项等待重试或暂停时，后项在同键下等待，其他话题仍可执行。暂停期间追加的任务可能积压至本次运行结束。
- **停止。** [停机](../../src/hivememory/patchouli/system.py)先撤周期检查，关闭队列并丢弃未领取项，等已领取项收尾，再撤局部路由、清空感知状态并闭馆。重新开馆从实际写成处接续。本次不增加任务持久化、并行提交方或 Lab 导入与写作命令。

## 6. 沿同一条时间线核对交接

下面是推演，沿用[第 9～14 轮样本](../patchouli/perception.md#一个例子)。停顿阈值 1,800 秒，积量阈值 32,768。先让进展写到 8。表中只在首次规划查询短期，之后的已安排与已写位置供核对。

| 时刻（秒）与动作 | 上次采用 → 本次观测 | 感知读原文 | 本次结束的段 | 推进后残余 | 本次入队 | 已安排至 | 已写至 |
|---|---|---|---|---|---|---:|---:|
| 300 首次检查 | 无 → 10 | 补读 9～10 | 无 | 9～10，7,000 | 无 | 8 | 8 |
| 3,900 新到 11～13 | 10 → 13 | 11～13 | 9～10 停顿，11～13 积量 36,000 | 无 | 一批两项 | 13 | 8 |
| 4,020 新到 14 | 13 → 14 | 14 | 无 | 14，2,000 | 无 | 13 | 8 |
| 4,200 第一项写成，第二项在写 | 未检查 | 无 | — | 14，不变 | 无 | 13 | 10 |
| 5,820 恰好停顿 1,800 秒 | 14 → 14 | 无 | 无 | 14 | 无 | 13 | 10 |
| 5,821 超过阈值 | 14 → 14 | 无 | 14 停顿 | 无 | 一批一项 | 14 | 10 |
| 同一时刻再检查 | 14 → 14 | 无 | 无 | 无 | 无 | 14 | 10 |
| 第二项写完，第三项接着写 | 未检查 | 无 | — | 无 | 无 | 14 | 13 → 14 |

第 5,820 秒和第 5,821 秒的增量都是空表。两次都给引擎空原文和残余 14，只有观测时刻相差一秒。第一次恰好到阈值，第二次结束尾段。接纳后采用的观测仍到 14，残余已空，同一时刻再检查就不调用该题的引擎。

若在第 4,200 秒额外清掉感知状态再检查，队尾仍在 13。这一次只重读 14，积量仍为 2,000。

若与现有集成用例一样直到第 3,900 秒才首次检查，感知两次读原文，先读 9～13，再读 14。两种检查节奏都只提交两批，写作者另按 9～10、11～13、14 各取一次材料。

### 还应能直接看出的差异

- **独立观测。** 只装话题库，按第一节的三个时刻取观测。分别用第一、第二次观测和第三次比较，顺序互换仍得到各自的区间。追加第 14 轮后，第三次观测中的 A 仍到 13。
- **预览与连续划分。** 三个短轮在第 0、300、3,600 秒收到。第 3,600 秒预览得 1～2，剩 3。只预览时，同一时刻正式检查仍能提交 1～2。独立实例若在记录划分后逐次推进，第 5,400 秒只剩 3，第 5,401 秒只交出 3。若从未推进且短期没有接手，直到第 5,401 秒再规划会得到 1～2 和 3。
- **连续积量。** [18 轮样本](../ideas/memory-perception.md#一次检查怎样还原多次触发)每轮贡献 7,006，无停顿。逐轮、每 6 轮、最后一次检查，按题串起历次提交的各项，均为 1～5、6～10、11～15，余下 16～18。直接比较顺序与次数，不先去重。前项仍在写时后两项可以入队。
- **交接与停止。** 分开记录两次观测、实际读取与计量的轮次、接纳请求及其范围、采用的观测与残余、写作者实际取材和已写位置。停机时用接纳入口核对是否停止接纳，用进展库确认写成位置。规划为空也可能仍有任务在途。

现有[时间线扫描用例](../../tests/unit/memory_library/topics/test_store.py)、[引擎用例](../../tests/unit/engines/perception/)、[感知集成用例](../../tests/integration/patchouli/test_perception.py)、[控制器用例](../../tests/unit/patchouli/control/test_progress.py)和[装配用例](../../tests/unit/patchouli/test_system.py)中，依赖行号游标、复用整份划分、重复返回已接纳任务或在途拒收的断言随相应契约一起调整。保留归属隔离、话题停用、进度越界、重试与停机收尾的核对。

## 7. 分阶段实施与验收

话题末位和短期已安排位置可以分别验收。**感知停止重交和短期允许追加必须一起切换。** 单独放开接纳，旧感知会把 11～13 再次排进队列。单独改感知，短期仍会拒收第 14 轮，感知就不能按新约定推进。

### 第一阶段　只装话题库，两个读者各自求增量

打通话题索引、话题库、使魔和局部路由，交付只读位置表与观测比较。保留原扫描入口供现有感知使用，第三阶段随调用方一起移除。

用[话题库测试](../../tests/unit/memory_library/topics/)核对归属、空话题、重交与停用。只装话题库，经局部总线重放第 1 节的三次观测，记录位置表、两个读者算出的区间和实际读回的轮次。交换比较顺序后结果不变，追加第 14 轮也不改变旧观测。核对开馆后路由可用、闭馆后撤下。

### 第二阶段　短期分别回答已安排和已写位置

为[工作队列](../../src/hivememory/components/work_queue/queue.py)增加按键读取队尾的能力，由控制器结合短期库回答已安排位置。周期检查仍走原路径，保留同题在途拒收。

用真实队列一次接纳 9～10、11～13，分别在两项写作中暂停模型返回。经两条局部路由记录（已安排，已写），应依次得到 `(13, 8)`、`(13, 10)`，写完为 `(13, 13)`。用[队列用例](../../tests/unit/components/work_queue/test_queue.py)核对重试或暂停时队尾仍在。混查多个话题时，已安排位置查询只向库查没有队尾的话题，未写过的返回 0。无控制器时按已写位置回答，无短期库时不挂载查询。

### 第三阶段　从独立划分到周期交接

一起切换引擎、规划路由及调用方、`scan`、推进和接纳契约。移除旧扫描路由、行号游标、整份划分的复用和在途拒收。按第 6 节用可控时钟、模型替身和真实的两座库、总线与队列验证。

- **独立划分。** 不装写作者，分别只预览和逐次推进，对照三轮样本的范围与残余。核对积量、停顿、明确截止的边界和优先顺序。再在自动加工实例中先预览后检查，确认预览没有提前推进。
- **周期交接。** 分别从第 300 秒和第 3,900 秒开始检查，按第 6 节表格记录实际运行结果。两种节奏都只提交两批。第 5,821 秒只提交 14，再检查无提交。放行 11～13 后无需再检查，写作者直接取截至 13 的进展和第 14 轮原文。另按三种频率重放 18 轮，逐项比较交付顺序与次数。
- **中断与恢复。** 规划失败要保留原观测与残余，其他 Workspace 仍能规划。让同一 Workspace 的第二批接纳失败或被取消，确认下次只补交未接纳的范围。分别清空感知状态和停机重开，按第 3 节核对实际补读范围与最终写成位置。

### 各阶段的交付与回退

每阶段按[阶段验收规则](./README.md#分阶段实施与验收)运行所改组件与装配用例，复跑感知集成用例。自审、提交后，报告实际主调用链和上述运行记录，标明与基线、设计的差异，等 owner 验收。第三阶段再验证[宿主装配](../../tests/integration/system/test_patchouli_generation.py)，运行 [PR 快速集](../governance/testing/test-design-standards.md#35-运行集合)与静态检查。全部通过后按[晋升门禁](../DOCUMENTATION.md#27-开发分支设计稿晋升门禁)收尾。

各阶段都可独立读库和运行周期检查，无需迁移数据。回退前正常停机，等已领取的写作收尾，保留话题原文、索引和已写进展。按实施逆序整阶段回退，重开后从实际已写位置重新规划。未领取的任务随进程内队列清空。

## 8. 实施与收尾记录

### 第一阶段　只装话题库，两个读者各自求增量

起始于计划提交 `5e4816fd`，实施提交 `0b910340`，owner 已验收。

- **交付。** 局部路由 `TOPIC_GET_TIMELINE_POSITIONS` 经话题使魔的 `get_timeline_positions`、`TopicStore.timeline_positions` 与 `TopicIndex.timeline_positions`，一次查询读出该归属下各非空话题的末位，停用的话题标为 `None`，以 `MappingProxyType` 交出。`TimelineObservation` 及其 `diff` 按第 1 节的示例实现。原扫描路由与感知的调用不变，新路由暂时只有测试调用方。
- **与示例的差异。** `TimelineObservation` 放在话题库的领域模型 `memory_library/topics/models.py`，与 `TopicInteraction` 同处，计划没有指定位置。索引新增独立的末位查询，与旧扫描的查询条件相同，旧查询在第三阶段随扫描一起删除。
- **验证。** 只装话题库，经局部总线重放第 1 节的三次观测，位置表、两个读者的区间和读回的轮次都与表格一致。两个读者的观测先后互换，结果不变。续写第 14 轮后旧观测仍到 13，下一次比较只得 14。停用、重交、补进索引、同名归属和只读快照由话题库单元测试覆盖。位置表路由开馆后可用、闭馆后撤下。感知集成用例照原样通过。
- **回退。** 回退本阶段只撤下位置表路由与观测值，扫描与感知不受影响，无需迁移数据。

### 第二阶段　短期分别回答已安排和已写位置

起始于第一阶段的实施提交 `0b910340`，实施提交 `aa656367`，owner 已验收。

- **交付。** `WorkQueue.peek_last` 只读地交出一个键最后提交、还没移除的一项。`ProgressGenerationController.scheduled_until` 对有队尾的话题取队尾任务的末位，没有队尾的话题合查一次 `SHORT_TERM_LAST_POSITIONS`，全部都有队尾时不查库。局部路由 `SHORT_TERM_GET_SCHEDULED_UNTIL` 随短期库挂载：装配了进展的接纳与执行时绑定控制器，否则绑定 `ShortTermFamiliar.last_positions`。两种处理者的选择放在 `short_term_local_bindings`，由运行时传入可能为空的控制器。周期检查、在途拒收与 `PROGRESS_ACCEPT` 的布尔返回值不变。
- **与示例的差异。** 没有偏离第 3 节的示例。
- **验证。** 用真实的两座库、总线、队列与馆长，进展先写到 A 的第 8 轮、B 的第 2 轮，再经 `PROGRESS_ACCEPT` 一次接纳 9～10、11～13。两项写作分别停在模型里，A 的（已安排，已写）依次为 `(8, 8)`、`(13, 8)`、`(13, 10)`、`(13, 13)`，B 没有任务，始终为 `(2, 2)`。控制器用例中，暂停、领取中与等待的任务都算已安排，已写位置只为没有队尾的话题查询一次，未写过的话题为 0。启动之前、停止之后都按已写位置回答。队列用例中，延迟重试和暂停时队尾不变。只开短期，或两库同开而不规划时，两条路由的回答相同。装配用例核对了这条路由随短期库挂载。
- **回退。** 回退本阶段只撤下已安排位置的路由与队尾读取，接纳、写作和周期检查不受影响，无需迁移数据。

### 第三阶段　从独立划分到周期交接

起始于第二阶段的实施提交 `aa656367`，等待 owner 验收。

- **交付。** 引擎的 `plan_progress_ranges(rows, *, pending, observed_at, force_through)` 只返回 `ProgressPlan(ranges, pending)`。结束的段只出现在 `ranges`，删除 `ProgressPlan.remaining_after`、`last_position` 与单独的 `ready`。感知使魔分为 `observe_timelines`、`plan_progress_tasks(observation=...)` 与 `advance_progress`，每个 Workspace 只保存上次采用的观测与各题残余。没有上次观测时查一次 `SHORT_TERM_GET_SCHEDULED_UNTIL`，从已安排位置之后补读。`scan` 交接一个归属的全部段之后才推进它，交接中断时清掉这个归属的状态并传出。`PROGRESS_ACCEPT` 改为正常返回即接纳，同题新批次排在已有任务之后。删除 `TOPIC_SCAN_TIMELINES` 及话题使魔、话题库、索引上的扫描方法，以及失去生产调用方的 `WorkQueue.has_pending`。
- **与示例的差异。** 规划按本次观测的位置表顺序逐题处理，不遍历两个键集合的并集。位置表来自话题索引没有指定顺序的查询，感知不承诺话题之间的先后，用例也不依赖它。首次与恢复时的补读范围提取为 `_unscheduled_spans`。`scan` 保留逐个 Workspace 的规划错误汇总：只有领域错误算规划失败，其他 Workspace 照常检查，最后传出第一个失败。明确截止核对的是这一次计量到的末轮，没有原文也没有旧残余时拒绝截止。删除 `has_pending` 超出计划写明的范围，原因是它在本阶段失去唯一的生产调用方。队列用例改用 `peek_last` 观察键上是否还有项。
- **验证。** 用可控时钟、模型替身和真实的两座库、总线与队列，按第 6 节重放第 9～14 轮。首次检查在第 300 秒和第 3,900 秒时都只交接两批：第 5,821 秒只交出 14，同一时刻再检查不再交接。感知分别读 9～10、11～13、14 和 9～13、14，写作者各按 9～10、11～13、14 取一次材料。每次检查后的已安排与已写位置都与表格一致。18 轮样本逐轮、每 6 轮和只在最后检查，串起的各项都是 1～5、6～10、11～15，首项停在模型里时后两项照样入队。三轮样本中，只预览时第 5,401 秒得 1～2 与 3；独立实例逐次推进时，第 5,400 秒只剩 3，第 5,401 秒只交出 3。自动加工实例先预览后检查，检查仍交出 1～2。规划失败时保留原观测与尾段，下一次只读 A 的 11～13 并划出 9～10、11～13。A、B 都留有尾段时，后交接的一题接纳失败或被取消，下一次只重交它。11～13 仍在写时清掉感知状态，只重读 14，尾段积量仍为 2,000。重启时队列已清空，从已写的 8 之后补读 9～14；全部写成后重开不再读原文。PR 快速集 2830 项通过、1 项跳过，覆盖率 96%，改动的感知、引擎、队列与控制器模块均为 100%。ruff、black、mypy、status_map 检查与 `git diff --check` 通过。未运行 real_infra、live_llm 与 e2e。
- **验收反馈。** owner 让 SQLite 反转未指定顺序的查询结果后，中断与停机用例因写死话题的交接先后而失败，重开后两种顺序都写完全部进展。写作替身改为可以按轮给出结局。中断用例按实际先后断言，并让两题都先留有尾段。停机用例让 C 在 A、B 都有结局之后才交接，因为只有一个消费者，先领取的一项停在模型里会挡住其余话题。PR 快速集在正序与反序下都通过。
- **回退。** 回退本阶段恢复扫描游标、整份划分的复用与在途拒收，前两阶段的位置表与已安排位置查询仍可用，无需迁移数据。未领取的任务随进程内队列清空，重开后从实际已写位置重新规划。

## 阻塞问题

没有。
