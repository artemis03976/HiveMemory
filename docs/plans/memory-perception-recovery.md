---
title: 恢复感知系统并组装短期进展生成任务
status: active
owner: patchouli
scope: patchouli-perception-progress-tasks
updates:
  - docs/PROJECT.md
  - docs/ROADMAP.md
  - docs/patchouli/README.md
  - docs/patchouli/memory-library.md
  - docs/patchouli/perception.md
  - docs/system/configuration.md
last_reviewed: 2026-12-28
---

# 恢复感知系统并组装短期进展生成任务

**交付到返回一批 `ProgressTask` 为止。** 对一个 Workspace，Patchouli 能按需发现新增交互，核对已有进展，按停顿和积量划出连续整轮，交回现在可以写的各段。启用规划并启动系统后，用下面一次局部调用就能验收。本文用 `R` 指 `PatchouliLocalRoutes`，用 `P` 指 `PatchouliRoutes`。代码展示调用关系，省略导入和与判断无关的细节。

```python
tasks = await local_bus.request(R.PERCEPTION_PLAN_PROGRESS_TASKS, belong_to=workspace)
# 例：A 写到第 8 轮，时间线到了第 14 轮。
assert [(t.topic_id, t.first_position, t.last_position) for t in tasks] == [
    (a, 9, 10), (a, 11, 13),
]
# 第 14 轮还在积累。没有提交任务，也没有追加进展。
```

## 1. 交付边界与依据

[话题库](../patchouli/memory-library.md#16-话题库每个话题一份完整的原文)能接收封口交互和按标识读一轮。[进展库](../patchouli/memory-library.md#11-短期进展库)能批量回答已经写到哪里。两库已可独立开闭，尚缺时间线的增量发现、范围读取和把二者组合起来的感知能力。前两次恢复的边界见[归档索引](../archive/plans/README.md#v082-之后版本未定)。

以冻结原型 `prototype/memory-redesign-1`（`18154947`）为行为对照。

| 原型依据（路径相对 `src/hivememory/`） | 本次保留与调整 |
|---|---|
| `patchouli/services/perception.py` | 保留话题池之外的发现、批量查进度和按题检查。现在共用一座多文件话题库，按指定归属扫描。原型能查已安排位置并提交，本次只查已写位置、返回任务 |
| `core/models/interaction.py` 的 `estimate_turn_tokens` | 保留原文计量口径。按加工目的在感知侧计算，避免让话题索引跟随算法变化 |
| `engines/perception/memory_perception_engine.py` 的 `plan_progress_ranges` | 保留时间、积量、整轮边界与明确截止的语义，允许复用前一次的计算 |
| `core/models/topic.py` 的 `ProgressTask` | 保留归属、话题和首末位置四个字段。本次只在 Patchouli 内交付 |

**按需规划返回当前结果。** 原文相同、已写位置和观察条件相同时，重复调用可返回同一批任务。组装不推进短期进度，也不代表接纳、排队或完成。将来接入生成时，已接纳但尚未写成的范围要由接收方提供。不能把这里返回的快照直接当成只投递一次的事件流。

感知只提供局部规划入口。第五阶段统一已有局部与公开路由的挂载，不增加公开契约。本次不启动周期扫描，不接队列、生成、写回、话题池、宿主、Lab 或中长期加工。保留[工具结果计量](../ideas/tool-results-in-memory-processing.md#3-怎样计量工具结果候选)与[记忆回声](../ideas/memory-operation-echo.md#3-同一份历史在不同环节怎样使用)的原型行为，不引入降权、语义切分或新触发信号。

- [ADR-0004](../architecture/decisions/0004-memory-library-custody-criteria-and-independence-contract.md) 与 [ADR-0006](../architecture/decisions/0006-resource-ownership-and-workspace.md) 确定书库独立运行、资源属于 Workspace。关闭感知规划后各库照常读写，任务只携带资源归属，不带工作身份或授权快照。
- [ADR-0012](../architecture/decisions/0012-memory-assets-and-consumption-views.md)、[ADR-0013](../architecture/decisions/0013-sessions-interactions-and-topics.md) 与[客观性和确定性原则](../VISION.md#51-设计原则)要求沿实际收下的原文定位。模型、提示词、工具展示长度和后台检查频率不决定范围。
- 按[组件设计与能力组合](../governance/design/component-design.md)和[边界交付](../governance/data-model/mutability.md)复用有效结果。话题管原文，短期管已写位置，感知使魔保管可重算的候选，引擎编排[衡量、触发与划分](../ideas/memory-perception.md#11-感知引擎怎样组合三项能力)。

## 2. 第一阶段　让话题库交付时间线变化和原文

### 2.1 发现增长

在 [TopicStore](../../src/hivememory/memory_library/topics/store.py) 上增加两项独立读取能力。本节的 `topics` 是话题库实例。扫描不依赖话题池、接收通知或短期进展。

```python
def scan_timelines(self, workspace: WorkspaceIdentity, *, after: int | None = None
                   ) -> tuple[int, dict[str, int | None]]:
    index = self._ready_index()
    with _reading("read"):
        upper, ends = index.timeline_ends(workspace, after=after, include=tuple(self._disabled))
    return upper, {
        topic: None if topic in self._disabled else end
        for topic, end in ends.items()
    }

# 首次取本归属全部非空时间线。之后 A 追加三轮，D 收到第一轮。
cursor, ends = topics.scan_timelines(workspace)                # {a: 10, b: 23}
cursor, ends = topics.scan_timelines(workspace, after=cursor)  # {a: 13, d: 1}
cursor, ends = topics.scan_timelines(workspace, after=cursor)  # {}
```

沿用 `_ready_index()` 先完成现有的未确认写入核对。由 [TopicIndex](../../src/hivememory/memory_library/topics/index.py) 在同一次同步操作内取 `SELECT COALESCE(MAX(rowid), 0) FROM interactions` 为上界，再查下表。首次只用前三项归属条件与 `last_position > 0`，增量时才加最后的 `IN`。每题只返回一个末位，交付新建的映射。

```sql
SELECT topic_id, last_position FROM topics
WHERE owner_user_id = ? AND workspace_key = ? AND workspace_id = ?
  AND last_position > 0
  AND topic_id IN (
      SELECT topic_id FROM interactions WHERE rowid > ? AND rowid <= ?
  )
```

当前开馆期间独占目录，交互索引只追加，普通追加和补读并入索引都会留下新行。建立空话题、登记归属、重交不会新增交互。游标只供同一开馆期、同一 Workspace 的下一次扫描使用，其他归属的增长可以使游标前进，却不能交出其话题。位置顺序始终取各题的 `position`，不用 `rowid`、来源时间或接收时间排序。无需改表、改文件格式、迁移或保存跨开馆游标。

**停用不会删除索引末位。** 开馆发现 A 的文件缩短，旧索引仍可能显示它有 10 轮。若每次都尝试读取 A，同一批健康的 B 也拿不到任务。已有停用题时，增量查询把最后一个条件展开为 `AND (topic_id IN (新增行子查询) OR topic_id IN (占位符列表))`，将 `include` 绑定到后一组参数，归属和非空条件仍约束两项。Store 将查询命中且已停用的题标为 `None`。本次开馆期间每次扫描都要报告该归属的这些停用题，让调用方撤下旧候选。没有停用题且游标未动时，取得上界即可返回空映射。

### 2.2 连续范围与单轮共用原文核对

```python
def get_interactions(self, workspace: WorkspaceIdentity, topic_id: str,
                     first_position: int, last_position: int) -> tuple[TopicInteraction, ...]:
    if first_position < 1 or last_position < first_position:
        raise ValueError("invalid interaction range")
    index = self._ready_index()
    _, topic_row = self._read_entry(index, workspace, topic_id)
    if last_position > topic_row.last_position:
        raise ResourceNotFoundError(details={"resource": "interaction"})
    with _reading("read"):
        locations = index.interactions_between(topic_id, first_position, last_position)
        return self._load_interactions(topic_id, locations, first_position, last_position)

rows = topics.get_interactions(workspace, a, 9, 10)
one = topics.get_interaction(workspace, rows[0].interaction.interaction_id)
assert rows[0] == one  # 两条独立读法的验收对照，规划时只走范围读取
```

范围首尾均包含。按题核对可用性、首行和完整归属一次，使用 `_read_entry` 同时带回的末位，不先调 `get_topic`。沿用 `(topic_id, position)` 唯一索引，一次取得范围内现有 `InteractionRow`。

```sql
SELECT * FROM interactions
WHERE topic_id = ? AND position BETWEEN ? AND ?
ORDER BY position
```

单轮已由 `_locate` 取得定位行，继续直接使用它。将现有 `_load`、`_load_interaction` 中的读取解码和逐轮对照提取到两条路径共用的部分。首行核对后，范围正文只开一次文件，定位第一条交互后顺读。下例中 `_open_for_read` 和 `_read_record` 沿用现有的文件缺失、完整行、截短、损坏与停用处理，首行读取也复用它们。保留 `_verify_end` 对追加前末轮的核对。

```python
# 已有单轮入口保留按标识查不到时返回 None 的语义。
def _load_interaction(self, row):
    with self._open_for_read(row.topic_id) as file:
        file.seek(row.line_offset)
        return self._read_indexed_interaction(file, row)

def _load_interactions(self, topic_id, locations, first, last):
    result = []
    with self._open_for_read(topic_id) as file:
        for row in locations:
            if row.position != first + len(result):
                self._reject_index_mismatch(topic_id, row.line_offset)
            if not result:
                file.seek(row.line_offset)
            result.append(self._read_indexed_interaction(file, row))
        if len(result) != last - first + 1:
            self._reject_index_mismatch(topic_id, file.tell())
    return tuple(result)

def _read_indexed_interaction(self, file, row):
    if file.tell() != row.line_offset:
        self._reject_index_mismatch(row.topic_id, row.line_offset)
    record = self._read_record(file, row.topic_id, row.line_offset, row.line_length)
    # 沿用原有的类型、交互标识、话题、位置、首次接收时间对照。
    self._check_interaction(record, row)
    return record
```

读文件失败、停用和索引不符仍走现有错误语义，保留对单个话题的隔离。不得静默交出短段。扫描只提供索引位置，不能代替原文交付的归属与一致性核对。无需按轮查询标识、反查归属或重新打开正文文件，也不新增 `get_measures`、消费者参数或计量索引。

## 3. 第二阶段　恢复感知引擎

### 3.1 一轮原文只衡量一次

在 `engines/perception/` 恢复 `MemoryPerceptionEngine`、原型的原文计量函数和进展划分模型。引擎直接接收 [TopicInteraction](../../src/hivememory/memory_library/topics/models.py)，不持有库、总线、游标或跨调用状态。移回原型的 `estimate_turn_tokens` 时沿用[固定字符估算](../../src/hivememory/utils/token_estimator.py)。在同一轮内拼好再估算一次，逐字段取整后相加会改变结果。

```python
def estimate_turn_tokens(events):
    parts = []
    for event in events:
        if event.kind != "tool_call":
            parts.append(event.content)
            continue
        name = event.verb or event.tool_name
        if name is None:
            parts.append(event.content)
        else:
            parts.append(name)
            parts.extend(event.targets)
            if event.tool_args is not None:
                parts.append(json.dumps(
                    event.tool_args, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                ))
        if event.result is not None:
            parts.append(event.result)
    return estimate_tokens("".join(parts))
```

用户、助手、思考与子 Agent 消息均取正文。结构化指令不重复计原文，未解析的指令保留原文，完整结果包括记忆操作的返回。无需还原生成视图、识别语义或判断工作是否完成。

### 3.2 从一次计算取得范围和可复用的积累

```python
@dataclass(frozen=True)
class ProgressRange:
    first_position: int
    last_position: int
    amount: int
    reason: Literal["volume_threshold", "idle_timeout", "explicit"]

@dataclass(frozen=True)
class PendingProgress:
    first_position: int
    last_position: int
    last_received_at: float
    amount: int

    def span(self, reason):
        return ProgressRange(self.first_position, self.last_position, self.amount, reason)

@dataclass(frozen=True)
class ProgressPlan:
    ranges: tuple[ProgressRange, ...] = ()
    pending: PendingProgress | None = None

    @property
    def last_position(self):
        if self.pending is not None:
            return self.pending.last_position
        return self.ranges[-1].last_position if self.ranges else None

    def remaining_after(self, covered):
        first = self.ranges[0] if self.ranges else self.pending
        if first is None or first.first_position == covered + 1:
            return self
        ranges = tuple(r for r in self.ranges if r.last_position > covered)
        first = ranges[0] if ranges else self.pending
        if first is not None and first.first_position != covered + 1:
            return ProgressPlan()
        return ProgressPlan(ranges, self.pending)
```

`ProgressPlan` 是从连续原文算出的结果。已划出的整段可以按已写位置整段移除。若短期写到段内，起点变化会影响后面每个积量边界，从新起点重新计算。例子见第 5 节。

**区分原文已经确定的边界与本次观察才成立的尾段。** 第 11 轮确实晚了 55 分钟，前段就止于第 10 轮。若尚无第 11 轮，只能按本次观察时间判断。组装任务后仍无人接纳，下次仍应按当次的原文和观察条件得出结果。引擎一次返回可复用的 `ProgressPlan` 和本次应交付的范围。平常两者共用同一个范围元组。只有尾段因观察时刻或明确截止而结束时，本次多交一段，保留原有积量供下次继续判断，不永久记下临时切点。

```python
class MemoryPerceptionEngine:
    def __init__(self, config):
        self.after_seconds = config.progress_record_after_seconds
        self.after_tokens = config.progress_record_after_tokens

    def idle(self, last, now):
        return now - last > self.after_seconds

    def plan_progress_ranges(self, rows, *, observed_at, previous=ProgressPlan(),
                             force_through=None):
        pending = previous.pending
        new_ranges = []
        for row in rows:
            # 新一轮的到来先证明上一段是否已经停下。
            if pending is not None and self.idle(pending.last_received_at, row.received_at):
                new_ranges.append(pending.span("idle_timeout"))
                pending = None

            amount = estimate_turn_tokens(row.interaction.turn_events)
            pending = PendingProgress(
                first_position=row.position if pending is None else pending.first_position,
                last_position=row.position,
                last_received_at=row.received_at,
                amount=amount if pending is None else pending.amount + amount,
            )
            if pending.amount > self.after_tokens:
                new_ranges.append(pending.span("volume_threshold"))
                pending = None

        plan = ProgressPlan(previous.ranges + tuple(new_ranges), pending)
        if force_through is not None and force_through != plan.last_position:
            raise ValueError("cutoff must be the observed end")

        ready = plan.ranges
        if pending is not None:
            if self.idle(pending.last_received_at, observed_at):
                ready += (pending.span("idle_timeout"),)
            elif force_through is not None:
                ready += (pending.span("explicit"),)
        return plan, ready
```

一轮只进入一次累加。先检查前一段的停顿，随后计入本轮并检查积量。单轮超过阈值保持完整，结束后从零累计，无余量结转。同一位置只划一次，原因按积量、停顿、明确截止的顺序确定。时间差为负不算停顿。输入由话题库交付连续整轮，使魔只接上未计算的后缀，不对原文再做一轮连续性或归属校验。

```python
# 第 10 轮刚到。一次读取的末端必须是观察确认的末轮。
prior, ready = engine.plan_progress_ranges(rows_9_10, observed_at=300)
assert ready == () and prior.pending.amount == 7000

# 以下是从同一状态出发的三种情况。
_, after_pause = engine.plan_progress_ranges((), previous=prior, observed_at=2101)
_, with_more = engine.plan_progress_ranges(rows_11_13, previous=prior, observed_at=3900)
_, cutoff = engine.plan_progress_ranges((), previous=prior, observed_at=300, force_through=10)
```

空增量也能判断停顿。`force_through` 保留冻结原型中回放者显式整理到末轮的算法语义（`src/hivememory_lab/replay/short_term.py`），已形成的边界不移动。示例中停顿和明确截止都只交付 9～10，新增三轮的结果是 9～10、11～13。日常局部入口只做自然判断，取完一页、关闭系统或重启都不产生截止请求。

## 4. 第三阶段　通过局部总线组合并返回生成任务

### 4.1 配置与装配

在 [PatchouliConfig](../../src/hivememory/config/patchouli.py) 和 [随附配置](../../configs/config.yaml) 增加 `perception` 段。开关缺省关闭，两个阈值均为正整数。原型模型的积量缺省为 8,192，随附配置为 32,768。本次两处统一为原型随附配置的 32,768。按当前配置机制，改动后重启生效。下例只开启本路径所需的能力。

```yaml
patchouli:
  topics:
    enabled: true
  short_term:
    enabled: true
  perception:
    enabled: true
    progress_record_after_seconds: 1800
    progress_record_after_tokens: 32768
```

[PatchouliRuntime](../../src/hivememory/patchouli/runtime.py) 在装配时检查显式启用的依赖，缺话题或短期任一项就明确报配置错误，不暗中启库。单独开启某个库仍合法。保留 Profile、中期及现有公开路由的独立装配。无需解析 LLM、构造短期写作者、增设感知运行时或改动 [MemoryLibrary](../../src/hivememory/memory_library/library.py)。

[局部路由](../../src/hivememory/patchouli/contracts/local_routes.py) 采用现有类型化异步契约。下表列出第四阶段修正后的处理者，装配条件见[第 6.1 节](#61-依赖与路由)。

| 路由 | 处理者与输入 | 输出 |
|---|---|---|
| `TOPIC_SCAN_TIMELINES` | `TopicFamiliar.scan_timelines(*, belong_to, after=None)` | `tuple[int, dict[str, int \| None]]` |
| `TOPIC_GET_INTERACTIONS` | `TopicFamiliar.get_interactions(*, belong_to, topic_id, first_position, last_position)` | `tuple[TopicInteraction, ...]` |
| `SHORT_TERM_LAST_POSITIONS` | `ShortTermFamiliar.last_positions(*, belong_to, topic_ids)` | `dict[str, int]` |
| `PERCEPTION_PLAN_PROGRESS_TASKS` | `PerceptionFamiliar.plan_progress_tasks(*, belong_to)` | `tuple[ProgressTask, ...]` |

`belong_to` 使用 `WorkspaceIdentity`，`after` 为 `int | None`，位置用正整数，批量话题为 `tuple[str, ...]`。话题使魔的异步入口直接调用相应 Store 方法。

```python
# TopicFamiliar 的两个局部读取入口。接收与提前登记路径不调用感知。
async def scan_timelines(self, *, belong_to, after=None):
    return self._store.scan_timelines(belong_to, after=after)

async def get_interactions(self, *, belong_to, topic_id, first_position, last_position):
    return self._store.get_interactions(belong_to, topic_id, first_position, last_position)
```

[PatchouliSystem](../../src/hivememory/patchouli/system.py) 继续管理开闭馆。局部规划限系统运行期间按需调用，现有处理链只使用同步存储和内存计算，不增加后台等待点。在 `stop()` 撤下两级路由之后、关闭书库之前，调用 `self._runtime.perception.clear()`。同一实例再启动也从首次扫描开始，书库无需感知这些状态。

### 4.2 感知使魔的完整路径

任务沿用原型的不可变值语义，放在 Patchouli 内部契约中。只描述哪份资源的哪段整轮需要写成一条进展。同一话题按首末位置有序，不给不同话题规定业务先后。原文、历史进展、积量、触发原因、执行状态和任务编号都不随任务交付。

```python
@dataclass(frozen=True)
class ProgressTask:
    belong_to: WorkspaceIdentity
    topic_id: str
    first_position: int
    last_position: int
```

使魔按完整的 Workspace 归属保存游标和仍有未写材料的话题。候选直接复用引擎的 `ProgressPlan`，不另存话题末位表或任务列表。每次先记观察时刻再扫描，取原文的时间不算停顿。已写进度取自现有 [last_positions](../../src/hivememory/memory_library/short_term/store.py)，同一批候选只查一次。

```python
class PerceptionFamiliar:
    def __init__(self, *, bus, engine, clock=time.time):
        self._bus = bus
        self._engine = engine
        self._clock = clock
        self._observations = {}  # WorkspaceIdentity -> (cursor, {topic_id: ProgressPlan})

    def clear(self):
        self._observations.clear()  # 闭馆时调用

    async def plan_progress_tasks(self, *, belong_to):
        cursor, old = self._observations.get(belong_to, (None, {}))
        now = self._clock()
        upper, changed = await self._bus.request(
            R.TOPIC_SCAN_TIMELINES, belong_to=belong_to, after=cursor
        )
        ends = {topic: plan.last_position for topic, plan in old.items()}
        for topic, end in changed.items():
            if end is None:  # 同一开馆期内该题已停用
                ends.pop(topic, None)
            else:
                ends[topic] = end
        written = {}
        if ends:
            written = await self._bus.request(
                R.SHORT_TERM_LAST_POSITIONS, belong_to=belong_to, topic_ids=tuple(ends)
            )

        candidates, tasks = {}, []
        for topic, end in ends.items():
            covered = written[topic]
            if covered == end:
                continue
            if covered > end:
                raise TopicConflictError(details={"reason": "progress_timeline_mismatch"})

            previous = old.get(topic, ProgressPlan()).remaining_after(covered)
            first = (previous.last_position or covered) + 1
            rows = ()
            if first <= end:
                rows = await self._bus.request(
                    R.TOPIC_GET_INTERACTIONS, belong_to=belong_to, topic_id=topic,
                    first_position=first, last_position=end,
                )

            plan, ready = self._engine.plan_progress_ranges(
                rows, previous=previous, observed_at=now
            )
            candidates[topic] = plan
            tasks.extend(
                ProgressTask(
                    belong_to=belong_to, topic_id=topic,
                    first_position=span.first_position, last_position=span.last_position,
                )
                for span in ready
            )

        self._observations[belong_to] = upper, candidates
        return tuple(tasks)
```

**为什么还要查已写位置。** 进展可以在两次规划之间独立追加。即使话题没有增长，上一批任务也可能已有一部分写成。批读位置就够了，不取进展正文。若全部覆盖，直接移出候选。没有新题也没有旧候选时，只做索引发现。仍有候选但没有新原文时，只要已写位置保持不变或恰好移到整段的边界，就只需复核进度和尾段时间。若写到旧段内部，从新起点重算剩余材料。返回已有范围仍需按输出条数组装任务，感知不持有待执行任务。

现有进展库一次查询为每个话题绑定一个参数，候选批量受本机 SQLite 变量数上限限制。本次不扩展超大批读，也不在感知层复制存储限制。

**为什么最后才换游标。** 这次取得的新末位全部纳入计算后，才能从新游标继续。若扫描、查进度或读取原文失败，沿用原错误，不返回假空结果或推进本次观察。若这次读取才发现 A 受损，下次扫描会识别已停用的 A，让 B 继续。修复后重新开馆再发现 A。已写位置越过话题末轮时报告冲突，不截短进展或补造原文。清空观察后，下次按话题末位和实际已写位置重算，无需维护持久化扫描记录或重试队列。

## 5. 用一条时间线核对读写次数与恢复

假设 A 已写到 8，B 已写到自身末轮，C 只是空话题。以下按 `(位置, 首次接收秒, 估算量)` 列出 A 各轮的输入。

```text
(9, 0, 3000)   (10, 300, 4000)   (11, 3600, 12000)
(12, 3720, 15000)   (13, 3900, 9000)   (14, 4020, 2000)
```

以下均调用开头的局部入口。表中进展变化由短期库的独立写入产生。每次观察都扫描一次，表中范围读取只列交互正文。阈值为 1,800 秒和 32,768。

| 观察时刻与前提 | 批读进度 | 从话题库取原文 | 新衡量轮数 | 本次任务 |
|---|---|---|---:|---|
| 300，第一次看到 A 到 10 | A、B | A 的 9～10 | 2 | 无，积量 7,000 |
| 500，无新增或重交第 10 轮 | A | 无 | 0 | 无 |
| 3,900，A 新增 11～13 | A | 11～13 | 3 | 9～10 停顿，11～13 积量 36,000 |
| 3,910，重复检查 | A | 无 | 0 | 同上 |
| 4,020，新增第 14 轮 | A | 14 | 1 | 同上，14 仍在积累 |
| 4,200，短期写到 10 | A | 无 | 0 | 11～13 |
| 4,200，闭馆重开，短期仍到 10 | A、B | 11～14 | 4 | 11～13 |
| 5,820，短期写到 13，恰好停顿 1,800 秒 | A | 无 | 0 | 无 |
| 5,821，超过停顿阈值 | A | 无 | 0 | 14 |
| 短期写到 14 后再检查 | A | 无 | 0 | 无，移出候选 |
| 再次检查且无增长 | 无 | 无 | 0 | 无 |

另从 4,020 分出一条路径。若短期已写到 12，旧段 11～13 的起点失效，从 13 读到 14，合计 11,000。此时不能只保留第 14 轮的 2,000，也不必回读第 12 轮。新起点无法由旧段的总量推出，这是允许重新读取的原因。整个过程中感知对两个库的业务写入均为零。

```python
# 单独演示 4,020 后写到 10 的分支。验收环境持有参与同一装配的两座库，写入在感知之外。
rows = topics.get_interactions(workspace, a, 9, 10)
short_term.append_entry(workspace, a, rows, text="核对了两组实验的输入版本")
tasks = await local_bus.request(R.PERCEPTION_PLAN_PROGRESS_TASKS, belong_to=workspace)
assert [(t.first_position, t.last_position) for t in tasks if t.topic_id == a] == [(11, 13)]
assert short_term.last_positions(workspace, (a,)) == {a: 10}
```

## 6. 第四阶段　使魔始终装配，局部路由随提供方接通

第三阶段的 `8f42a921` 把三条读取路由都放进了 [`_assemble_perception`](../../src/hivememory/patchouli/runtime.py)，还用其中的闭包直接访问进展库。只开启话题和短期时，两库仍能读，局部总线却只剩话题接收。另一个调用方想回读原文也得开启感知。

冻结原型 `18154947` 的 `src/hivememory/patchouli/runtime/core.py` 始终构造短期与感知使魔，短期库与写作者按需提供。这样即使没有写作者，已有进展仍能读。本阶段将**使魔始终装配、依赖按需提供**落实到图纸、话题、短期和感知。每个 Patchouli 实例各持有一份，跨启停复用。中期沿用现有的独立存储装配，不为它增设空使魔。

### 6.1 依赖与路由

在 [PatchouliRuntime](../../src/hivememory/patchouli/runtime.py) 中，按配置取得各自的依赖，再构造所有使魔。使魔可以没有对应的库或引擎。缺少依赖的能力不挂路由，业务方法无需读取配置。感知只能通过局部总线取材，装配感知时无需传入话题使魔或进展库。

```python
# PatchouliRuntime.__init__。中期记录库和可选检索索引沿用原有装配，下面省略。
self.local_bus = AsyncSystemBus()
self.memory_library = MemoryLibrary(config.memory_library)
library, bus = self.memory_library, self.local_bus
profiles = library.add_agent_profiles() if config.agent_profiles.enabled else None
topics = library.add_topics() if config.topics.enabled else None
progress = library.add_short_term() if config.short_term.enabled else None

engine = None
if config.perception.enabled:
    if topics is None or progress is None:
        raise ValueError("感知需要同时启用话题与短期进展")
    engine = MemoryPerceptionEngine(
        after_seconds=config.perception.progress_record_after_seconds,
        after_tokens=config.perception.progress_record_after_tokens,
    )

self.agent_profiles = AgentProfileFamiliar(profiles)
self.topics = TopicFamiliar(topics)
self.short_term = ShortTermFamiliar(progress)
self.perception = PerceptionFamiliar(bus=bus, engine=engine)
```

第四阶段确定了各条路由由谁提供。第五阶段沿用这里取得的库、引擎与使魔[选择绑定](#72-按已装配的依赖选择绑定)，把构造期间的直接注册移到系统启动时。

短期使魔承担[局部总线](../../src/hivememory/components/bus/async_bus.py)的异步入口。把装配处的闭包移到这里，由同一座进展库批量给出已写位置。归属核对、缺记录时返回 0 都沿用库的语义。

```python
class ShortTermFamiliar:
    def __init__(self, store):
        self._store = store

    async def last_positions(self, *, belong_to: WorkspaceIdentity,
                             topic_ids: tuple[str, ...]) -> dict[str, int]:
        return self._store.last_positions(belong_to, topic_ids)
```

示例省略可选依赖的类型收窄。配置项及缺省值不变，在 `PerceptionConfig` 与随附配置中写明 `perception.enabled` 控制进展规划。关闭时不创建引擎，`stop()` 仍可直接清空感知使魔的观察。保留第 4.2 节的规划路径，不增加探测请求、短期运行时或存储端口。

### 6.2 撤下感知后实际读取

沿用第 5 节中 A 有 14 轮、短期写到 10 的两座库。各次装配共用文件，前一个实例停止后再启动下一个。下面的 `bus` 是各次 `PatchouliSystem.start()` 完成后的局部总线。

只开话题。公开接收与局部读取使用同一座库。

```python
_, ends = await bus.request(R.TOPIC_SCAN_TIMELINES, belong_to=workspace)
assert ends[a] == 14
rows = await bus.request(
    R.TOPIC_GET_INTERACTIONS, belong_to=workspace, topic_id=a,
    first_position=11, last_position=14,
)
assert [row.position for row in rows] == [11, 12, 13, 14]
```

只开短期。沿用已知话题标识，无需打开话题库或查询时间线。

```python
written = await bus.request(R.SHORT_TERM_LAST_POSITIONS, belong_to=workspace, topic_ids=(a,))
assert written == {a: 10}
```

两库同开、感知关闭时，在同一个实例上重复以上三次请求，结果相同，规划路由未注册。最后启用感知重新装配，沿用集成测试的时钟，将观察时刻设为 4,200 秒，直接请求规划。

```python
tasks = await bus.request(R.PERCEPTION_PLAN_PROGRESS_TASKS, belong_to=workspace)
assert [(t.topic_id, t.first_position, t.last_position) for t in tasks] == [(a, 11, 13)]
```

前面三次读取用于独立验收。实际规划只走第 4.2 节的一次扫描、一次批读和 A 的一次范围读取。再次规划时复用划分，保留第 5 节的读取与计量结果。

## 7. 第五阶段　恢复声明式路由绑定与两级路由的启停

第四阶段的 `71e78a84` 已经让读取能力随提供方独立装配，但 [Runtime](../../src/hivememory/patchouli/runtime.py) 构造时就注册局部路由，图纸又单独在 `_assemble_agent_profiles` 中处理。图纸、话题、短期和感知都启用时，停止后 6 条公开路由已经撤下，10 条局部路由仍可寻址。此时内置图纸还能解析，时间线扫描却报存储离线。

沿用冻结原型 `18154947` 中 `patchouli/runtime/route_bindings.py` 的声明式绑定与 `patchouli/system.py` 的挂载顺序。**装配决定本实例提供哪些能力，启停决定何时可以调用。** 原型的公开表曾列入 `MEMORY_LIST`，但启动时没有调用提供对应局部绑定的 `build_memory_route_bindings`。为避免公开入口找不到实际处理者，两级绑定共用第四阶段对提供方的装配结果。

### 7.1 路由与处理者

新增 `src/hivememory/patchouli/route_bindings.py`。沿用[局部契约](../../src/hivememory/patchouli/contracts/local_routes.py)和[公开契约](../../src/hivememory/patchouli/contracts/public_routes.py)，用 [RouteBinding.of](../../src/hivememory/components/bus/binding.py) 在汇总不同签名之前逐条做静态检查。这里只配对已有的路由和处理者，不操作总线、读配置或构造业务组件。

```python
def profile_local_bindings(f: AgentProfileFamiliar) -> tuple[RouteBinding, ...]:
    return (
        RouteBinding.of(R.AGENT_PROFILE_CREATE, f.create),
        RouteBinding.of(R.AGENT_PROFILE_UPDATE, f.update),
        RouteBinding.of(R.AGENT_PROFILE_LIST, f.list),
        RouteBinding.of(R.AGENT_PROFILE_DELETE, f.delete),
        RouteBinding.of(R.AGENT_PROFILE_RESOLVE, f.resolve),
    )


def profile_public_bindings(api: AgentProfilePublicApi) -> tuple[RouteBinding, ...]:
    return (
        RouteBinding.of(P.AGENT_PROFILE_CREATE, api.create_agent_profile),
        RouteBinding.of(P.AGENT_PROFILE_UPDATE, api.update_agent_profile),
        RouteBinding.of(P.AGENT_PROFILE_LIST, api.list_agent_profiles),
        RouteBinding.of(P.AGENT_PROFILE_DELETE, api.delete_agent_profile),
        RouteBinding.of(P.GET_AGENT_PROFILE, api.get_agent_profile),
    )


def topic_local_bindings(f: TopicFamiliar) -> tuple[RouteBinding, ...]:
    return (
        RouteBinding.of(R.TOPIC_RECEIVE, f.receive),
        RouteBinding.of(R.TOPIC_SCAN_TIMELINES, f.scan_timelines),
        RouteBinding.of(R.TOPIC_GET_INTERACTIONS, f.get_interactions),
    )


def topic_public_bindings(api: TopicPublicApi) -> tuple[RouteBinding, ...]:
    return (RouteBinding.of(P.TOPIC_RECEIVE, api.receive_interaction),)


def short_term_local_bindings(f: ShortTermFamiliar) -> tuple[RouteBinding, ...]:
    return (RouteBinding.of(R.SHORT_TERM_LAST_POSITIONS, f.last_positions),)


def perception_local_bindings(f: PerceptionFamiliar) -> tuple[RouteBinding, ...]:
    return (RouteBinding.of(R.PERCEPTION_PLAN_PROGRESS_TASKS, f.plan_progress_tasks),)
```

[图纸 API](../../src/hivememory/patchouli/application/agent_profiles.py) 将增、改、列、删交给对应局部入口，将 `GET_AGENT_PROFILE` 交给 `AGENT_PROFILE_RESOLVE`。[话题 API](../../src/hivememory/patchouli/application/topics.py) 核对系统操作，拆出归属后请求 `R.TOPIC_RECEIVE`。扫描、范围读取、进展批读和规划只在局部使用，三项读取由第 4.2 节的规划路径组合。提前登记归属仍不加路由。

### 7.2 按已装配的依赖选择绑定

接第 6.1 节，在同一个构造函数中完成选择。删去原先散在构造函数和 `_assemble_agent_profiles` 中的注册与绑定。每个启用的公开 API 只构造一次，只持有本实例的局部总线。

```python
self.local_routes: tuple[RouteBinding, ...] = ()
self.public_routes: tuple[RouteBinding, ...] = ()

if profiles is not None:
    self.local_routes += profile_local_bindings(self.agent_profiles)
    self.public_routes += profile_public_bindings(AgentProfilePublicApi(bus))
if topics is not None:
    self.local_routes += topic_local_bindings(self.topics)
    self.public_routes += topic_public_bindings(TopicPublicApi(bus))
if progress is not None:
    self.local_routes += short_term_local_bindings(self.short_term)
if engine is not None:
    self.local_routes += perception_local_bindings(self.perception)
```

两份元组随实例复用，构造完成时两条总线均未注册本实例的处理者。使魔始终存在，不能靠使魔是否为空决定是否选入。绑定函数、挂载和请求路径都不再解释开关。

| 话题 | 短期 | 感知 | 启动后局部路由 | 启动后公开路由 |
|---|---|---|---|---|
| 关 | 关 | 关 | 无 | 无 |
| 开 | 关 | 关 | 接收、扫描、范围读取 | 接收 |
| 关 | 开 | 关 | 进展批读 | 无 |
| 开 | 开 | 关 | 接收、扫描、范围读取、进展批读 | 接收 |
| 开 | 开 | 开 | 上述四项及规划 | 接收 |
| 关 | 任意 | 开 | 缺话题，构造时报 `ValueError` | 不挂载 |
| 开 | 关 | 开 | 缺短期，构造时报 `ValueError` | 不挂载 |

在每一行上分别切换图纸和中期，感知的依赖要求不变。装配成功时，开启图纸只增加五条局部和五条公开路由。中期单开或组合均不增加路由，选用检索索引仍按原有规则提供依赖。以索引关闭为例，五个业务开关共 32 种组合，20 种合法，12 种缺少感知依赖。只开中期和空书库的路由都为空，运行时健康状态分别为 `ok` 和 `empty`。

### 7.3 开馆、挂载与卸载

局部总线归 Runtime 独占。[AsyncSystemBus.unregister](../../src/hivememory/components/bus/async_bus.py) 同时移除处理者与参数检查器，名称不存在时无副作用。因此挂载和卸载可以遍历同一份选中的绑定，即使只挂到一半，也无需另存局部注册进度。

```python
# PatchouliRuntime
def mount_local_routes(self) -> None:
    for route, handler in self.local_routes:
        self.local_bus.register(route, handler)


def unmount_local_routes(self) -> None:
    for route, _ in self.local_routes:
        self.local_bus.unregister(route)
```

全局总线由宿主借出，同名注册会覆盖原处理者。[PatchouliSystem](../../src/hivememory/patchouli/system.py) 保留整批名称预检与 `_mounted_routes`。总线先写入处理者，再建立参数检查器，注册抛错时当前名称可能已经写入，因此仍然先记名再注册。预检到本批挂载结束没有异步等待点。

```python
# PatchouliSystem，沿用构造时的 _started = False 和 _mounted_routes = []
def _mount_public_routes(self) -> None:
    bindings = self._runtime.public_routes
    occupied = {item.route for item in bindings}.intersection(self._global_bus.list_routes())
    if occupied:
        raise RuntimeError(f"全局总线上已有同名的公开路由: {', '.join(sorted(occupied))}")
    for route, handler in bindings:
        self._mounted_routes.append(route)
        self._global_bus.register(route, handler)


def _unmount_public_routes(self) -> None:
    while self._mounted_routes:
        self._global_bus.unregister(self._mounted_routes.pop())


async def start(self) -> None:
    if self._started:
        return
    try:
        await self._runtime.memory_library.open()
        self._runtime.mount_local_routes()
        self._mount_public_routes()
    except BaseException:
        try:
            await self.stop()
        except (Exception, asyncio.CancelledError):
            logger.exception("Patchouli 启动中断后的收尾出错: reason=release_failed")
        raise
    self._started = True


async def stop(self) -> None:
    self._started = False
    self._unmount_public_routes()
    self._runtime.unmount_local_routes()
    self._runtime.perception.clear()
    await self._runtime.memory_library.close()
```

先让局部能力可用，最后才对外接收请求。停止时先切断新请求，再撤下局部能力。当前处理路径在读写与计算期间不让出事件循环，没有后台消费者，沿用现有的同步撤下顺序即可。书库仍能独立开闭，单独调用 `MemoryLibrary.open()` 不挂载任何路由。无需恢复 `PatchouliBridge`、专用总线子类、全量路由名清单或事件转发。

| 到达的位置 | 经同一个 `stop()` 收尾后的结果 |
|---|---|
| 尚未启动、已经停止 | 没有公开名称可撤，局部注销与闭馆均允许重复。借用总线上的其他处理者保留 |
| 开馆失败或取消 | 两级都还没有挂载，释放已取得的库，传出原错误或取消 |
| 局部注册中断 | 按局部绑定表撤下已写入的部分，公开总线尚未变动 |
| 公开名称冲突 | 公开预检先失败，原处理者保留，整批局部路由撤下 |
| 公开注册中断 | 按本次记名逆序撤下，包含抛错的这一条，再撤下局部路由 |
| 正常停止 | 清空感知观察并闭馆，两个绑定表、使魔与局部总线留待同实例重启 |

启动失败后即使闭馆又报错，仍记录收尾错误并传出最初的失败。运行中再次 `start()` 直接返回。停止后重新启动时，重新开馆并挂载原有绑定，感知由实际资料重建观察，不重新选库或追加绑定。

### 7.4 从两条总线核对完整调用

以下使用[系统测试](../../tests/unit/patchouli/test_system.py)的临时目录与 `shared_bus`，总线上已注册其他服务的路由。示例串起全部入口，实施时沿用各自归属的测试。局部总线只在 Patchouli 内部验收时取得，不向宿主公开。

```python
config = PatchouliConfig.model_validate({
    "memory_library": _locations(tmp_path),
    "agent_profiles": {"enabled": True},
    "topics": {"enabled": True},
    "short_term": {"enabled": True},
    "perception": {"enabled": True, "progress_record_after_tokens": 1},
})
before = shared_bus.list_routes()
system = PatchouliSystem(config=config, global_bus=shared_bus)
local = system._runtime.local_bus
assert local.list_routes() == [] and shared_bus.list_routes() == before

await system.start()
try:
    await system.start()  # 运行中重复启动
    assert len(local.list_routes()) == 10
    assert len(shared_bus.list_routes()) == len(before) + 6

    # 五条公开图纸路由经过五条局部路由，读写同一份资料。
    await shared_bus.request(P.AGENT_PROFILE_CREATE, "reviewer", {})
    await shared_bus.request(P.AGENT_PROFILE_UPDATE, "reviewer", {"title": "审查员"})
    listed = await shared_bus.request(P.AGENT_PROFILE_LIST)
    resolved = await shared_bus.request(P.GET_AGENT_PROFILE, "reviewer")
    assert listed[0].profile == resolved and resolved.title == "审查员"
    assert await shared_bus.request(P.AGENT_PROFILE_DELETE, "reviewer")

    # 公开接收交给话题使魔。规划从内部组合其余三条读取路由。
    scope = make_identity_scope(agent_id=SYSTEM_AGENT_ID)
    workspace = scope.workspace_identity
    receipt = await shared_bus.request(
        P.TOPIC_RECEIVE, identity_scope=scope, requested_topic_id=NEW_TOPIC,
        interaction=make_interaction("a1"),
    )
    tasks = await local.request(R.PERCEPTION_PLAN_PROGRESS_TASKS, belong_to=workspace)
    assert [(t.topic_id, t.first_position, t.last_position) for t in tasks] == [
        (receipt.topic_id, 1, 1)
    ]
finally:
    await system.stop()

await system.stop()
assert local.list_routes() == [] and shared_bus.list_routes() == before
with pytest.raises(KeyError, match="not registered"):
    await local.request(R.AGENT_PROFILE_RESOLVE, agent_alias=None)
with pytest.raises(KeyError, match="not registered"):
    await shared_bus.request(P.GET_AGENT_PROFILE, None)

await system.start()
try:
    assert await shared_bus.request(P.AGENT_PROFILE_LIST) == []
    assert await local.request(R.PERCEPTION_PLAN_PROGRESS_TASKS, belong_to=workspace) == tasks
finally:
    await system.stop()
```

正常重启应读回同一批任务。另保留现有同实例重启测试，在两次开馆之间移走、再恢复话题文件，验证感知确实重新扫描。用第 6.2 节验证撤掉规划依然可以读取，不能靠全开时一次成功代替单库验证。

[装配测试](../../tests/unit/patchouli/test_system.py)改在门面启动前、运行中和停止后核对两条总线。按第 7.2 节逐组比较实际路由名集合，保留处理者标注可解析的检查，不再手动注册公开路由。沿用开馆失败与取消、同名占用、公开挂载中断的用例，补验局部总线清空和原处理者仍可用。局部挂载中断时同样验证清理，解除中断后原实例应能再次启动。

[感知集成测试](../../tests/integration/patchouli/test_perception.py)的 `running` 夹具目前直接开闭书库。改由门面完成两级挂载，继续使用原有的时钟与真实进展库。测试不另写一套挂载流程。

```python
# running 内部的 run
before = len(assembled)
system = PatchouliSystem(
    config=_config(tmp_path, enabled, **perception), global_bus=GlobalSystemBus()
)
await system.start()
try:
    yield _Harness(system._runtime, assembled[-1] if len(assembled) > before else None)
finally:
    await system.stop()
```

## 8. 分阶段验收与回退

按[阶段验收](./README.md#分阶段实施与验收)逐阶段独立验证、提交并等待验收。下列示例和路径用于说明行为，内部命名与拆分可调整。遵循[测试设计规范](../governance/testing/test-design-standards.md)，每条判断在负责它的最低层完整验证。

| 阶段 | 交付与权威验证 | 此时的边界与回退 |
|---|---|---|
| 一　话题库 | 扩展 [话题库测试](../../tests/unit/memory_library/topics/)。真实 SQLite 与多 JSONL 覆盖空库、首次与增量、不同所有者同名 Workspace、单轮与区间、越界、重交、补读入索引、停用和重建。对照单轮与范围读取交付相同原文 | 只交付两项同步读能力。无新增持久化数据，撤下读法即可回退 |
| 二　引擎 | 在 `tests/unit/engines/perception/` 固定原文、接收时间和旧规则的预期结果。覆盖结构化参数、缺失结果、完整工具结果、严格等号、单轮超量、同位触发、时间回拨、空增量、明确截止。连续 18 轮各 7,006，无停顿时整批和分批都得到 1～5、6～10、11～15，16～18 留待以后。显式截止才加尾段。无需测试环境检出原型 | 算法可直接使用第一阶段交付的整轮，尚未装入 Patchouli。撤下算法不改变库 |
| 三　真实组合 | [配置](../../tests/unit/config/test_patchouli.py)与[装配](../../tests/unit/patchouli/test_system.py)验证缺省关闭、开启缺依赖、两库各自单开、同开但无感知、感知启用、同实例重启。中期独立开关不影响结果。在[集成测试](../../tests/integration/patchouli/)中按第 5 节经真实局部总线和两库取得任务，核对旧候选、跨归属隔离、部分覆盖与重建 | 不需要 LLM、Qdrant 或后台任务。关闭感知即可撤下规划入口，再回退代码时移除新增配置段，已有文件仍可直接使用 |
| 四　使魔与装配 | 自审空配置与组合配置的构造路径，核对四个使魔始终存在、每个处理者归属正确。改写[装配测试](../../tests/unit/patchouli/test_system.py)将四条路由统归感知的断言，按第 6.2 节经[真实局部总线与两库](../../tests/integration/patchouli/test_perception.py)独立读回，再组合规划 | 空书库仍可启停且不创建文件。图纸与话题公开路由集合不变。保持显式启用感知缺库时的装配错误。回退本阶段只恢复第三阶段的装配和绑定，配置与存量资料不变 |
| 五　路由绑定与启停 | 以 `71e78a84` 为对照，按第 7 节核对各配置的两级路由、真实请求、重复启停、失败清理和同实例重启。复核第 5 节与第 6.2 节，并用 mypy 检查 `src` 和 `scripts/typecheck_bus_routes.py` | 运行期间的路由名称、签名与业务结果不变。启动前、停止后及启动失败后，局部总线为空，全局总线保留原有处理者。回退时一并恢复第四阶段的注册时机和测试入口，无数据或配置迁移 |

组合复核时，从已有 `TOPIC_RECEIVE` 接收至少一轮，确认没有自动写进展或增加全局路由。用一次有针对性的读取观察核对第 5 节的读取范围和计量次数，避免把私有函数调用次数固定成测试契约。验证同一批任务不随分次检查、重交和感知重建变化。另用同归属的 A、B 验证首次扫描前已停用 A、已有 A 候选后停用 A 两种情况。B 仍能交付，不返回 A 的旧任务，也不泄露其他归属的停用题。跑相关配置、存储、引擎、Patchouli 和[分层测试](../../tests/unit/architecture/test_package_layers.py)，并执行 `python scripts/status_map.py check`、`git diff --check`。

通过[晋升门禁](../DOCUMENTATION.md#27-开发分支设计稿晋升门禁)后按 `updates` 更新当前实现、时间线读法、感知机制和配置说明。修订[业务装配说明](../patchouli/README.md#配置决定装配哪些业务)中关闭业务时整段跳过的描述，区分常驻使魔、选用的依赖、构造时确定的绑定与运行期间挂载的两级路由。按实际实现收尾，不把尚未交付的调度或生成行为写成当前能力。同步项目概览和路线图，移除这份计划及其活动索引项，在归档索引登记。

## 9. 实施与收尾记录

从 `9f6e6ce4` 开始，在 `codex/patchouli-perception-ideas` 分支上实施。

### 阶段一（已验收）

`TopicStore` 新增 `scan_timelines` 与 `get_interactions`，`TopicIndex` 新增 `timeline_ends` 与 `interactions_between`。原有的 `_load` 拆成打开文件与读一行两部分，首行、单轮与范围读取共用文件缺失、截短、不合格与停用的处理，逐轮对照集中在 `_read_indexed_interaction`。表结构、文件格式与开库流程不变，没有新增持久化数据。

实施时确定的细节：

- 范围读取不逐行比对位置，改为打开文件之前比对条数。同一话题的位置唯一，按首末取出的行数等于首末之差加一，就说明从首到末一轮不缺。缺位时停用话题，停用记录不带字节位置。各行仍逐项对照标识、话题、位置与首次接收时间，并要求在文件中首尾相接。
- 上界与话题末位分两次查询，同在一次同步调用内，期间没有写入。

验证：

- 离线快速集 `pytest tests/unit tests/integration -m "not live_llm and not e2e and not slow and not real_infra" -n auto --cov=hivememory` 全部通过，覆盖率 95%。ruff、black 与 mypy（`src` 与 `scripts/typecheck_bus_routes.py`）通过。
- 在工作树中逐个植入 13 处缺陷，测试后还原，均被话题库测试发现：首次扫描列出空话题、忽略所有者、无增长时漏报停用题、停用题不纳入增量、停用题越过归属条件、游标所在行重复列出、停用题仍报末位、扫描不传停用题、畸形区间不拒绝、末位越界不拒绝、缺位时交出短段、不核对各行相接、范围内容不对照索引。脚本未提交。
- 未运行 `real_infra`、`live_llm` 与 `e2e`。

### 阶段二（已验收）

在 `engines/perception/` 恢复 `MemoryPerceptionEngine`、`estimate_turn_tokens` 与划分模型 `ProgressRange`、`PendingProgress`、`ProgressPlan`。计量规则与原型相同，改为在感知侧按原文现算，不随话题保存。引擎直接接收话题库交付的 `TopicInteraction`，不持有书库、总线或跨调用状态，没有装入 Patchouli，也没有新增配置。

实施时确定的细节：

- 引擎构造时只接收两个阈值 `after_seconds`、`after_tokens`，不接收配置段。`perception` 配置段到第三阶段才建立，届时由装配处传入其中的两个阈值，引擎签名不变。
- `ProgressPlan.remaining_after` 只判断剩下的第一段是否从已写位置的下一轮开始，相符时保留其余各段与尾段，不符时返回空的划分。已写位置落在段内、落在尾段内或早于划分起点，都按这一条重算。
- 不再核对输入的位置是否连续，也不再拒绝不连续的输入。整轮由话题库按范围交付，感知只接上未计算的后缀。

验证：

- 新增 `tests/unit/engines/perception/` 的 22 项测试，覆盖率 100%。时间线沿用原型样例，覆盖结构化参数、缺失结果、完整工具结果、整轮只估算一次、两个阈值的严格大于、单轮超量、同位触发、时间回拨、空增量、明确截止，以及 18 轮各 7,006 时一次、分三批与逐轮计量得到相同的划分。
- 在工作树中逐个植入 18 处缺陷，测试后还原，均被发现：逐段取整、计入指令原文、漏计目标、参数转义非 ASCII、漏计结果、停顿与积量的等号、回拨算作停顿、积量止住后继续累计、以观察时刻代替新一轮判断停顿、丢弃上一次的范围、不核对截止、截止优先于停顿、按观察或截止结束的尾段写进划分、写满的段仍保留、写到段内仍复用、末轮忽略尾段。脚本未提交。

### 阶段三（已实现，装配问题转入第四阶段，待验收）

新增 `patchouli.perception` 配置段（缺省关闭，停顿 1,800 秒、积量 32,768，两个阈值都须为正整数），随附配置同步。`PatchouliRuntime` 在启用感知时核对话题与短期进展都已启用，缺任一项以 `ValueError` 拒绝装配，然后在局部总线上接通 `TOPIC_SCAN_TIMELINES`、`TOPIC_GET_INTERACTIONS`、`SHORT_TERM_LAST_POSITIONS` 与 `PERCEPTION_PLAN_PROGRESS_TASKS`，不挂载公开路由。新增 `ProgressTask` 与 `PerceptionFamiliar`，`TopicFamiliar` 增加 `scan_timelines` 与 `get_interactions` 两个异步入口，进展库的同步批读在装配处绑成异步处理者。`PatchouliSystem.stop` 撤下公开路由之后、闭馆之前清空感知的观察。`TopicConflictError` 的说明补上 `progress_timeline_mismatch`。

实施时确定的细节：

- 依赖在启用感知的装配点核对：各库这时只是添加、没有打开，构造失败时不访问磁盘，结果与先核对相同。
- 话题使魔在原有装配点建立一次，`_assemble_topics` 改为接收它，感知取用同一个实例。
- `ProgressTask` 放在 `patchouli/contracts/progress_tasks.py`，不从 `patchouli.contracts` 导出，局部路由只在类型检查时引用它。
- 同实例重启的单元测试经 `PatchouliSystem` 的内部运行时取得局部总线：感知还没有公开路由。集成测试替换书库与运行时模块中的构造名，为话题库与感知使魔注入测试时钟，并取得装配时建出的进展库，用来在感知之外写进展。

验证：

- 离线快速集 `pytest tests/unit tests/integration -m "not live_llm and not e2e and not slow and not real_infra" -n auto --cov=hivememory` 全部通过，覆盖率 96%，`patchouli/runtime.py`、`patchouli/system.py`、`patchouli/services/` 与 `engines/perception/` 均为 100%。ruff、black 与 mypy（`src` 与 `scripts/typecheck_bus_routes.py`）通过。
- 配置测试覆盖缺省关闭、随附配置与缺省值一致、阈值须为正。装配测试覆盖各库单开、话题与短期同开但无感知、感知启用、缺依赖拒绝、同实例重启（带与不带中期），并核对感知不增加公开路由、局部路径只在启用时接通、处理者标注都能解析。集成测试按第 5 节的时间线经真实局部总线与两库取得任务，覆盖重交、重复检查、部分覆盖、写到段内重算、重启、跨归属隔离、首次扫描前与已有候选后停用、失败时不记下观察，以及进展越过时间线的冲突。
- 用一次性脚本重放第 5 节，逐次记录批读的话题、读取的范围与计量轮数，与第 5 节的表逐行一致。脚本未提交。
- 在工作树中逐个植入 14 处缺陷，测试后还原。12 处被发现：闭馆不清空观察、缺依赖仍装配、停用题仍保留、写满的题仍保留、进展越过末轮不报错、失败前先记下观察、写满的段不移除、两个阈值接反、范围末位传错、阈值可以为零、随附积量不同、缺省开启。另两处是总从已写位置重读、总做全量扫描，任务不变，只多读原文；按计划不把读取次数写成测试契约，由上一条的重放核对。
- 未运行 `real_infra`、`live_llm` 与 `e2e`。

### 阶段四（已实现并验证，等待 owner 验收）

第三阶段复核时，两库同开、感知关闭，三个读取请求均因路由未注册失败。按第 6 节修正装配，复核第 5 节的组合结果。进展越过时间线时整批报错的语义和积压原文的同步计算方式保持现状。

`PatchouliRuntime` 先按配置取得图纸库、话题库、进展库与划分引擎，再始终构造 `agent_profiles`、`topics`、`short_term` 与 `perception` 四个使魔，局部路由随提供能力的依赖接通：话题库接通接收、扫描与范围读取，进展库接通 `SHORT_TERM_LAST_POSITIONS`，只有开启规划时才接通 `PERCEPTION_PLAN_PROGRESS_TASKS`。新增 `ShortTermFamiliar` 取代装配处的闭包，删去 `_assemble_topics` 与 `_assemble_perception`，`_assemble_agent_profiles` 改为接收图纸使魔。`PatchouliSystem.stop` 无条件清空感知的观察。`PerceptionConfig` 与随附配置写明 `perception.enabled` 只控制进展规划。

实施时确定的细节：

- 图纸与话题使魔的可选库在一个私有属性里收窄，各方法照旧使用 `self._store`；短期与感知使魔只有一个方法用到依赖，就在方法开头收窄。依赖缺失时对应路由没有挂载，收窄只服务类型检查。
- 中期记录库仍只由书库持有，没有使魔。

验证：

- 离线快速集 `pytest tests/unit tests/integration -m "not live_llm and not e2e and not slow and not real_infra" -n auto --cov=hivememory` 全部通过，覆盖率 96%，`patchouli/runtime.py`、`patchouli/system.py` 与 `patchouli/services/` 均为 100%。ruff、black、mypy（`src` 与 `scripts/typecheck_bus_routes.py`）通过。
- 装配测试改为逐个组合写明应接通的局部路由，不再把四条路由统归感知。集成测试按第 6.2 节先只开话题、只开短期、两库同开而不规划，分别读回时间线末位、第 11～14 轮与已写位置，确认规划路由未注册，再开启规划在 4,200 秒得到 A 的 11～13。把运行时、门面与三个使魔换回 `8f42a921` 的版本时，这项集成测试与装配测试中只开话题、只开短期、两库同开的四个组合都失败。
- 用一次性脚本按新装配重放第 5 节，批读的话题、读取的范围与计量轮数仍与第 5 节的表逐行一致。脚本未提交。
- 在工作树中逐个植入 8 处缺陷，测试后还原，均被发现：扫描或范围读取只随规划接通、进展读取依赖话题库、没有引擎也接通规划、缺依赖仍装配、没有引擎就不构造感知使魔、闭馆不清空观察、没有图纸库也挂载图纸路由。
- 未运行 `real_infra`、`live_llm` 与 `e2e`。

### 阶段五（已实现并验证，等待 owner 验收）

第四阶段复核发现，构造时注册的局部路由跨闭馆保留。按第 7 节恢复声明式绑定，统一两级路由的启停，保留第四阶段的能力选择和使魔生命周期。

新增 `patchouli/route_bindings.py`，六个函数只把已有契约与处理者配对。`PatchouliRuntime` 构造时按装配了的依赖选出 `local_routes` 与 `public_routes`，不再注册任何路由，删去 `_assemble_agent_profiles`；新增 `mount_local_routes` 与 `unmount_local_routes`，按同一份局部绑定挂载与撤下。`PatchouliSystem.start` 依次开馆、挂局部、挂公开，`stop` 依次撤公开、撤局部、清空感知的观察、闭馆，公开撤下提成 `_unmount_public_routes`。

实施时确定的细节：

- 绑定模块只在类型检查时引用使魔与公开 API 的类型，运行时只依赖 `RouteBinding` 与两份路由契约。
- 装配测试与集成测试经门面的内部运行时取得局部总线：局部总线不向宿主公开。

验证：

- 离线快速集 `pytest tests/unit tests/integration -m "not live_llm and not e2e and not slow and not real_infra" -n auto --cov=hivememory` 全部通过，覆盖率 96%，`patchouli/route_bindings.py`、`runtime.py`、`system.py` 与 `services/` 均为 100%。ruff、black 与 mypy（`src` 与 `scripts/typecheck_bus_routes.py`）通过。
- 装配测试按第 7.2 节覆盖五个开关的全部组合：20 种合法组合在构造后、运行中与停止后逐组比较两条总线的路由名集合并核对标注可解析，12 种缺感知依赖的组合在构造时拒绝且不改动借用的总线。新增第 7.4 节的完整调用：重复启动、五条公开图纸路由经局部路由读写同一份图纸、公开接收与规划、停止后两级都不可寻址、重启读回同一批任务。开馆失败与取消、同名占用、公开挂载中断都补验局部总线清空，公开挂载中断时核对每条公开路由写入时局部路由已经挂好；新增局部挂载中断后整批撤下、同一实例再次启动。感知集成测试改由门面启停。
- 把运行时与门面换回 `71e78a84` 的版本时，上述 7 项两级启停测试共 25 个用例失败。
- 按新装配重放第 5 节，批读的话题、读取的范围与计量轮数仍与第 5 节的表逐行一致。第 6.2 节的独立读回经门面照常通过。脚本未提交。
- 在工作树中逐个植入 11 处缺陷，测试后还原，均被发现：不挂局部、停止后保留局部或公开、先闭馆后撤路由、开馆前挂载、先挂公开再挂局部、构造时注册、只撤下最后一条局部、没有图纸库也选入图纸绑定、闭馆不清空观察、启动失败不收尾。
- 未运行 `real_infra`、`live_llm` 与 `e2e`。
