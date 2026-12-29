---
title: 恢复短期记忆生成系统
status: active
owner: patchouli
scope: short-term-progress-from-periodic-perception-to-persisted-entries
updates:
  - docs/patchouli/README.md
  - docs/patchouli/perception.md
  - docs/patchouli/generation.md
  - docs/patchouli/memory-compiler.md
  - docs/patchouli/memory-library.md
  - docs/system/composition.md
  - docs/system/configuration.md
  - docs/components/runtime-and-bus.md
  - docs/PROJECT.md
  - docs/ROADMAP.md
last_reviewed: 2026-12-29
---

# 恢复短期记忆生成系统

**启用自动加工后，即使用户没有再说一句话，Patchouli 也能把话题中已经停下或积够的工作写成进展。** 每条只说明这一段工作发生的变化，接续上条，并能沿范围回查原文。关闭自动加工后，规划、单条写作和各库的读写仍能按各自的依赖使用。

[现有集成回放](../../tests/integration/patchouli/test_perception.py)已从第 8 轮写到第 14 轮，但由测试分组、检查队列、领取并写入固定正文。本次把这段工作交回生产组件。最终用同一个例子经过生产装配、调度器、真实材料、模型服务接口和两座库验证。

## 1. 交付范围

| 谁掌握事实 | 由它决定什么 | 交给下一步什么 |
|---|---|---|
| 话题库 | 哪些归属有原文，时间线增长到哪里，指定位置上是哪一轮 | 完整归属、末位或连续整轮 |
| 感知使魔与感知引擎 | 依据实际写成的位置、积量和停顿，哪些范围现在可以写 | 按话题分组的 [ProgressTask](../../src/hivememory/patchouli/contracts/progress_tasks.py) |
| 进展 Controller | 同话题是否已有一批，失败后何时再试或暂停 | 每次交给短期使魔一项任务 |
| 短期使魔 | 这次取哪些背景和原文，怎样写一条进展 | 用同一份原文和生成的正文请求追加 |
| 短期库 | 这一段能否接续，实际写到了哪里 | 持久化的 [ProgressEntry](../../src/hivememory/memory_library/short_term/models.py) |

冻结原型 `18154947` 的 `patchouli/services/perception.py` 和 `patchouli/system.py` 已有周期检查与历史接续，`engines/perception/topic_writer.py` 用全部旧进展和本段整轮写一条。保留这些行为。按[感知](../patchouli/perception.md#当前实现规划进展生成任务)和[队列](../components/runtime-and-bus.md#3-进程内工作队列)的重建结果调整分工，短期不再自建轮转与唤醒机制。原型的按话题排队处置见 `patchouli/short_term/runtime.py`，通用队列计划的交接推演见提交 `2ee40c3e` 第 3 节。

- **恢复周期驱动。** 显式启用后处理所有符合条件的历史材料和新增材料。启用前没有进展的长话题可能产生多次模型调用。只开库、只规划或保留模型配置都不会发起生成。
- **超出模型上下文窗口仍然失败。** 本次运行暂停这个话题，后项不得越过缺口。不开第二条缩减、分段或跳过材料的路径。
- 本次止于整轮进展落库。不改感知算法、通用队列、存储格式或交互提交回执。不接 chat、Import Bus、命名、中期沉淀、主动写入、管理接口或持久任务恢复。不展开统一 IR、模型工具循环或 Agent Runtime 改造。

[ADR-0004](../architecture/decisions/0004-memory-library-custody-criteria-and-independence-contract.md) 与 [ADR-0006](../architecture/decisions/0006-resource-ownership-and-workspace.md) 在这里同时起作用。话题与进展属于 Workspace，系统由 Patchouli 运行。书库不持有队列、模型、观察游标或后台消费者。检查已有资源不需要在线会话、工作 actor、`IdentityScope` 或新的授权缓存。没有新增公开路由。

以下用 `R` 表示 [PatchouliLocalRoutes](../../src/hivememory/patchouli/contracts/local_routes.py)。示例连起提供方与调用方，省略导入、既有错误转换和日志细节。方法名、配置字段拼写与文件拆分可随实现调整。

## 2. 一次周期检查怎样找到工作

### 2.1 从话题索引发现归属

[现有扫描](../../src/hivememory/memory_library/topics/store.py)需要先指定 Workspace。原型按 Workspace 存文件，现在每个话题一份 JSONL，全库共用索引。只记本次接收过交互的归属，重启后会漏掉再也没有新消息的历史话题。

话题库补充一项读取，列出有非空时间线的归属。沿用 [TopicIndex](../../src/hivememory/memory_library/topics/index.py) 的连接、归属字段还原方式和 Store 的读取错误语义。

```python
# TopicIndex
def timeline_owners(self) -> tuple[WorkspaceIdentity, ...]:
    rows = self._connection.execute(
        "SELECT DISTINCT owner_user_id, workspace_key, workspace_id "
        "FROM topics WHERE last_position > 0"
    )
    return tuple(
        WorkspaceIdentity(owner_user_id=user, workspace_key=key, workspace_id=wid)
        for user, key, wid in rows
    )

# TopicStore
def list_workspaces(self) -> tuple[WorkspaceIdentity, ...]:
    index = self._ready_index()
    with _reading("read"):
        return index.timeline_owners()

# TopicFamiliar，局部路由 TOPIC_LIST_WORKSPACES
async def list_workspaces(self) -> tuple[WorkspaceIdentity, ...]:
    return self._store.list_workspaces()
```

空话题和只登记了归属的交互不会启动生成。某归属下有停用话题时，仍由原有 `scan_timelines` 报告该话题末位为 `None`，让感知移除候选。后面的每次读写都限定完整归属。

每周期做一次索引去重，不建 Workspace 登记表。`_ready_index` 沿用对未确认写入的核对，索引就绪后列归属本身不读 JSONL。随后各归属的 `timeline_ends` 仍分别取全库交互行上界，增长时可能再次扫描相同的索引行。这是复用现有按归属扫描的成本，不能据此承诺每周期只访问一次索引。

### 2.2 感知主动交付

调度器只唤起一次检查。保留 `plan_progress_tasks` 的只读契约，周期入口直接复用它。每个 Workspace 单独规划，按实际出现顺序分组，无须重新排序。一次检查只等接纳结果。

```python
# PerceptionFamiliar，作为周期回调登记
async def scan(self) -> int:
    owners = await self._bus.request(R.TOPIC_LIST_WORKSPACES)
    accepted = 0
    failure = None
    for owner in owners:
        try:
            tasks = await self.plan_progress_tasks(belong_to=owner)
        except DomainError as error:
            # 一个归属读不到时，其他归属仍有本周期的检查机会。
            if failure is None:
                failure = error
            continue

        groups: dict[str, list[ProgressTask]] = {}
        for task in tasks:
            groups.setdefault(task.topic_id, []).append(task)
        for group in groups.values():
            if await self._bus.request(R.PROGRESS_ACCEPT, tasks=tuple(group)):
                accepted += 1

    if failure is not None:
        raise failure
    return accepted
```

归属清单读取失败则整次检查失败。单个归属规划失败时沿用原来的观察，检查完其他归属后向调度器报告失败，已接纳的工作照常执行。正常返回值只表示接纳的话题批数，空转返回 0。取消照常传播。

[已有规划实现](../../src/hivememory/patchouli/services/perception.py)只保留一份。下面展开其中的数据依赖，说明周期与按需规划为何能共用它。

```python
# plan_progress_tasks 内部，保留现有算法
upper, changed = await bus.request(
    R.TOPIC_SCAN_TIMELINES, belong_to=owner, after=cursor,
)
# ends 由上次未写完的候选合入 changed 得到，去掉停用话题。
written = await bus.request(
    R.SHORT_TERM_LAST_POSITIONS, belong_to=owner, topic_ids=tuple(ends),
) if ends else {}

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
        rows = await bus.request(
            R.TOPIC_GET_INTERACTIONS, belong_to=owner, topic_id=topic,
            first_position=first, last_position=end,
        )
    plan, ready = engine.plan_progress_ranges(
        rows, previous=previous, observed_at=observed_at,
    )
    candidates[topic] = plan
    tasks.extend(ProgressTask(owner, topic, r.first_position, r.last_position)
                 for r in ready)
# 全部成功才记下 upper 和 candidates。observed_at 在该归属扫描前取得。
```

首次检查按已写位置补读，后续只读增长或需要重算的部分。没有新轮次也要让 [感知引擎](../../src/hivememory/engines/perception/memory_perception_engine.py)用空 `rows` 检查尾段停顿。已写位置落在旧划分内部时，由 `remaining_after` 放弃不能接续的划分。定时器既不强制结束尾段，也不把等待模型的时长算成一次新的交互。

### 2.3 整批接纳与在途去重

```python
# ProgressGenerationController，局部路由 PROGRESS_ACCEPT
async def accept(self, *, tasks: tuple[ProgressTask, ...]) -> bool:
    if self._consumer is None or self._consumer.done():
        raise WorkQueueClosedError("Progress consumer is not running")
    head = tasks[0]
    key = (head.belong_to, head.topic_id)
    if self._queue.has_pending(key):
        return False
    self._queue.submit_many(tasks, key=key)
    return True
```

感知是唯一提交方，只交出同一归属、同一话题、已按轮次排列的非空组。[局部总线](../../src/hivememory/components/bus/async_bus.py)直接调用处理者。目前从读到位置到整批交接只有同步存储和内存操作，没有实际挂起点。这里不暂存旧计划，不逐项复查范围，也不在 Controller 再读一遍库。若以后把这段改为异步取材或允许外部提交旧计划，需要重审这一前提。

[WorkQueue](../../src/hivememory/components/work_queue/queue.py)允许同键追加。**只容纳一批**由 Controller 用同步的 `has_pending` 和 `submit_many` 保证。等待、已领取、延迟和暂停都占位。`False` 仅说明有一批在途，关闭等错误照常传出。批量接纳不更新覆盖位置。短期队列不设容量上限，以免历史大批永远无法整批放入，代价是积压时要容纳全部范围值。无需第二份任务表或队尾进度。

## 3. 一次领取怎样写成一条进展

### 3.1 取材和写回由短期使魔完成

```python
# ShortTermFamiliar，局部路由 SHORT_TERM_WRITE_PROGRESS
async def write_progress(self, *, task: ProgressTask) -> ProgressEntry:
    owner, topic = task.belong_to, task.topic_id
    entries = self._store.list_entries(owner, topic)
    covered = entries[-1].last_position if entries else 0
    check_progress_start(covered, task.first_position)
    rows = await self._bus.request(
        R.TOPIC_GET_INTERACTIONS, belong_to=owner, topic_id=topic,
        first_position=task.first_position, last_position=task.last_position,
    )
    messages = render_progress_messages(entries, rows)
    result = await self._librarian.generate(
        messages, params=self._params, output=ProgressOutput, timeout=self._timeout,
    )
    return self._store.append_entry(owner, topic, rows, text=result.entry)
```

按[加工范围与生成材料范围](../ideas/memory-write-side.md#2-加工范围与生成材料范围)区分两类输入。**取材在领取后进行。** 第 9～10 轮写成前，提前给第 11～13 轮准备整份请求会漏掉最新进展。第一条没有历史时用空背景提示，后续每次取得当时已有的全部正文。只取任务首尾之间的整轮，排队时到来的第 14 轮不能混入。

同一份 `rows` 同时给编译和[追加进展](../../src/hivememory/memory_library/short_term/store.py)。把库里已有的接续判定提取为短期领域的纯函数，两次调用使用不同时间点的事实。

```python
# 短期领域中共用的接续规则，不访问数据库
def check_progress_start(covered: int, first: int) -> None:
    if first != covered + 1:
        raise TopicConflictError(
            details={"reason": "progress_not_contiguous", "recorded_until": covered},
        )

# ShortTermMemoryStore.append_entry 内部，简写
# rows 必须非空，同一话题，位置连续。
with writing(conn, resource):
    tail = _tail(conn, workspace, topic_id)     # 含归属核对
    number, covered = (0, 0) if tail is None else tail
    check_progress_start(covered, rows[0].position)
    # 以 number + 1、库的写入时刻、正文及 rows 的首末位置、
    # 首末交互标识、末轮最后一个事件的 sequence 建立并插入条目。
return entry
```

- **取材时核对背景。** 已写到 8，却直接交来 11～13，若先生成，模型缺了 9～10 的背景。用本次 `entries` 的末条拒绝错位任务，省去原文读取和模型调用。首条按已写到 0 处理。
- **提交时核对落点。** 模型调用会挂起，取材时正确的起点到提交时可能已被占用。事务用此时的末条和实际 `rows` 判断能否追加。写成后直接返回条目，无须回读、更新进度表或通知感知推进游标。

话题库保证交付的是指定归属下完整的范围。使魔不逐轮再查一次，不把 `get_entry(-1)` 或 `last_positions` 放到 `list_entries` 前后。原型曾连同上条的末轮一起读来核对历史来源。当前以只追加的原文为前提，不为外部替换两库历史增加锚点回读。

### 3.2 只编译这一种生成材料

按 [ADR-0012](../architecture/decisions/0012-memory-assets-and-consumption-views.md) 保留原文，把节选与[记忆操作回声](../ideas/memory-operation-echo.md)处理限定在这次写作。采用直接从领域值编译的做法，在 `engines/memory_compiler` 内为进展提供纯函数。当前只有一个生成目标，不扩展现有 `MemoryCompiler.compile` 的通用源集合，不把感知计量改成先渲染再估算。

```python
# engines/memory_compiler，直接生成两段材料
def compile_progress_material(entries, rows) -> tuple[str, str]:
    previous = "\n\n".join(f"- {entry.text}" for entry in entries)
    turns = []
    for row in rows:
        interaction = row.interaction
        lines = [f"[Turn {row.position}] {interaction.outcome}"]
        for event in interaction.turn_events:
            line = _event_text(event)
            if line is not None:
                lines.append(line)
        turns.append("\n".join(lines))
    return previous, "\n\n".join(turns)

def _event_text(event):
    if event.kind != "tool_call":
        if event.kind == "thought" and not event.content.strip():
            return None
        return f"[{event.kind}] {event.content}"

    if event.verb == "READ":
        return f"READ: {', '.join(event.targets)}"
    if event.verb == "SEARCH":
        return f"SEARCH: {(event.tool_args or {}).get('query', '')}"
    if event.verb == "RUN":
        return f"RUN: {', '.join(event.targets)} ({event.status or 'no result'})"
    if event.tool_name is None:
        return None

    args = "" if event.tool_args is None else json.dumps(event.tool_args, ensure_ascii=False)
    call = f"TOOL: {event.tool_name} {args}"
    if event.result is None:
        return call
    result = event.result
    if len(result) > 800:
        result = f"{result[:400]} …[{len(result) - 800} chars omitted]… {result[-400:]}"
    label = "RESULT (error)" if event.status == "error" else "RESULT"
    return f"{call}\n{label}: {result or '(empty)'}"
```

沿用原型 `engines/perception/material.py` 的取舍。按原序保留实际存在的用户、助手、思考和子 Agent 消息，标出失败或取消的轮次，不补造用户请求。按 [TurnEvent](../../src/hivememory/core/models/interaction.py) 互斥的 `verb` 与 `tool_name` 分流，记忆 READ 只留目标，SEARCH 留查询，RUN 留目标和已知状态。WRITE、UPDATE、CALL 和解析不了的指令不进入材料，不再拼接指令原文、ACK 或返回正文。独立的子 Agent 消息仍保留。外部工具即使叫 READ 也保留参数和结果，区分无结果记录、空结果和报错。

沿用原型默认的单个外部结果首尾共 800 字符，省略标记另计。完整参数和多次调用仍可能很长。这个限制只影响交给模型的文本，感知仍按原文计量。没有整段预算、二次摘要或超窗后再裁一次的策略。

### 3.3 从材料到单步生成

进展提示词决定怎样区分先前背景和本段变化。复用[已有中英文模板](../../src/hivememory/i18n/prompts.py)，其中包括区分用户决定、助手建议和已执行事实的要求。示例中的 `prompt` 是 `get_progress_record_prompt_text`。

```python
# 短期生成的消息组装
def render_progress_messages(entries, rows):
    previous, turns = compile_progress_material(entries, rows)
    body = prompt("user_prompt").format(
        previous_record=previous or prompt("previous_record_empty"),
        interactions=turns,
    )
    return [
        {"role": "system", "content": prompt("system_prompt")},
        {"role": "user", "content": body},
    ]

class ProgressOutput(BaseModel):
    entry: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

# engines/generation，Patchouli 共用的单步执行能力
_OUTPUT_PARSER = LLMJSONParser(log_errors=False)

class Librarian:
    def __init__(self, llm: BaseLLMService):
        self._llm = llm

    async def generate[T: BaseModel](
        self, messages: list[dict[str, Any]], *,
        params: LLMRequestParams, output: type[T], timeout: float,
    ) -> T:
        async with asyncio.timeout(timeout):
            reply = await self._llm.complete(messages, params)
        return _OUTPUT_PARSER.parse(reply.text, as_model=output)
```

`ProgressOutput` 属于本次生成目的。用[现有解析器](../../src/hivememory/utils/json_parser.py)一次解析并转成指定模型，不提供默认正文。空白、解析失败和结构不符都走 `JSONParseError`，使魔不再解析或检查一次。`ProgressEntry` 仍维护独立存储所需的不变量。

复用解析器的 `parse`，在馆长这里关闭它的错误日志。默认解析器会把校验异常写入调试日志，可能夹带模型返回的字段。异常仍交给调用方处理，失败记录只取类别和任务坐标。

[Librarian](../ideas/memory-write-side.md#13-patchouli-共享的模型执行引擎-librarian) 只持有[共享模型服务](../../src/hivememory/infrastructure/llm/base.py)，每次尝试调用一次 `complete`。它不认识话题、队列或进展库，不持有本次材料，不在内部使用 `complete_with_provider_retry`。不另建只转发调用的 `TopicWriter` 或统一的 `MemoryGenerationEngine`。

## 4. 成功、延迟、暂停与接续

Controller 启动一个消费者。领取覆盖整次写作，正常退出领取范围才移除这个任务。既有队列负责异键轮转、计时和唤醒。单消费者下其他话题等当前尝试结束，不等这个话题的重试延迟。

```python
# ProgressGenerationController
async def _consume(self, queue: WorkQueue[ProgressTask]):
    delays = (30, 300)
    while True:
        async with queue.take() as work:
            if work is None:
                return
            try:
                await self._bus.request(R.SHORT_TERM_WRITE_PROGRESS, task=work.item)
            except asyncio.CancelledError:
                if asyncio.current_task().cancelling():
                    raise
                work.hold()                         # 写作依赖单独取消
            except ModelContextWindowExceededError:
                work.hold()                         # 必须先于 ModelProviderError
            except (TimeoutError, ModelProviderError, JSONParseError, StorageReadError):
                if work.attempt <= len(delays):
                    work.retry_after(delays[work.attempt - 1])
                else:
                    work.hold()
            except Exception:
                work.hold()                         # 冲突、写入不明和其他失败
```

- **写成。** 直接交还。下一项无需等下个周期。实际写成以短期库为准。
- **写入前的暂时失败。** 沿用原型间隔，首次失败后等 30 秒，第二次失败后等 300 秒，第三次失败暂停。再次领取仍是原范围，重新走一次取材与生成，不重跑感知，也不在等待期间缓存原文。模型调用可能多次计费。
- **超窗、接续冲突、无法确认写成或重试耗尽。** 暂停该键至本次运行结束。特别是 [StorageWriteError](../../src/hivememory/core/errors/storage.py) 没有承诺未生效，不把它当作可直接重试的读取错误。`hold` 保留队首，后项不能绕过，新的同话题批次也不能追加。不开放撤下单项和跳过缺口的入口。
- **取消。** 写作依赖单独取消时暂停该话题，消费者继续。消费者自身被取消时传播，`take` 对异常退出保留队首。正常停机让已领取项收尾。
- 失败分支按[日志规范](../governance/observability/logs-and-events.md)记录原因、处置、尝试次数、归属标识、话题、范围和异常类。保留超窗与重试耗尽的区别，不输出模型消息、原文、解析失败的原始回复或凭证。

### 第 14 轮到来时

沿用[感知样例](../patchouli/perception.md#一个例子)。A 已写到 8，停顿阈值 1,800 秒，第 14 轮在 4,020 秒收到。表中推进的是话题接收与感知观察使用的时钟，回放时不让模型实际等待几千秒。模型时限和队列重试计时独立。真实运行在满足条件后的检查周期处理。

| 时刻 | 感知读取与交付 | 接纳、执行与实际写成 |
|---|---|---|
| 3,900 | 首次补读 9～13，划出 9～10、11～13 | 整批接纳。首项取截至 8 的进展及 9～10 原文 |
| 4,020 | 只补读并计量 14，仍交出前两项 | 已有一批，拒绝整组，不重复写作 |
| 4,200 | 首项写成，下一次规划可移除 9～10 | 直接领取第二项，取截至 10 的进展及 11～13 原文 |
| 5,820 | 恰好停顿 1,800 秒，14 尚未到期 | 11～13 仍在写，覆盖仍为 10 |
| 5,821 | 无新原文，交出 11～13 和 14 | 暂不接纳，14 仍在感知候选中 |
| 第二项写成后的下一周期 | 覆盖已到 13，只交出 14 | 接纳，写成后覆盖到 14，再检查无工作 |

**同一轮在两种时刻会被读取。** 规划读增长来计量，执行按既定范围取证。排队可能很久，任务只带坐标。重复检查会再查候选的已写位置、构造未写任务值和判断在途，不会因此重读已计量的整段或再次调用模型。每次写作读取全部旧进展有随目录增长的代价，先保留这一背景语义。

若第二项超窗，A 留在 10，B 仍可执行。若第二项写作期间停机并成功提交，重启从 13 之后检查。若没有写成，重启从 10 之后重新规划。不会重放旧队列、延迟或暂停状态。未写范围按当时原文和观察条件重新确定，超窗原因未消除时仍可能失败。

## 5. 从配置到独立装配

### 5.1 谁需要什么

在 [ShortTermConfig](../../src/hivememory/config/patchouli.py) 增加默认关闭的进展生成开关和单次模型时限（沿用原型默认 60 秒，须大于零）。沿用已有 `patchouli.llm` 与[调度配置](../../src/hivememory/config/runtime.py)。以下是启用自动加工的例子，模型选择沿用实例已有的有效配置。

```yaml
patchouli:
  topics:
    enabled: true
  short_term:
    enabled: true
    generation_enabled: true
    generation_timeout_seconds: 60
  perception:
    enabled: true
scheduler:
  tasks:
    enable_perception_scan: true
    perception_scan_interval_seconds: 30
```

`short_term.enabled` 决定是否有库，`generation_enabled` 决定是否装配单条写作。后者与 `perception.enabled` 各自需要话题和短期库，二者互不要求。自动加工需要规划、写作和周期驱动同时成立。已有的扫描开关默认开启，因此首次启用写作且已有规划的宿主要明确知晓历史调用成本。只想分开使用两项能力时关闭扫描。

[宿主组合根](../../src/hivememory/system/assembler.py) 只交付已有设施。解析端口只需 `Callable[[ModelSelection], LLMRequestParams]`，直接传注册表的绑定方法。Patchouli 无需导入 System、Alice 或 `agent_runtime`，宿主也无需知道哪些使魔要用模型。

```python
# SystemAssembler._build_subsystems
patchouli = PatchouliSystem(
    config=self._config.patchouli, global_bus=runtime.global_bus,
    embedding=self._config.shared.embedding.default,
    llm_service=llm.service, resolve_model=registries.model_registry.resolve,
    scheduler=runtime.scheduler, maintenance=self._config.scheduler.tasks,
)

# 独立运行同一个门面。调用方只提供所选能力需要的依赖。
storage = PatchouliSystem(stores_only, bus)
planner = PatchouliSystem(stores_and_perception, bus)
writer = PatchouliSystem(
    stores_and_writer, bus, llm_service=service, resolve_model=resolve,
)
automatic = PatchouliSystem(
    full, bus, llm_service=service, resolve_model=resolve,
    scheduler=scheduler, maintenance=MaintenanceTasksConfig(),
)
```

四个实例表示互斥的使用示例。独立调用方不传周期配置时不请求自动加工。显式选择周期加工且两端齐备时，缺调度器或检查间隔非正就装配失败。宿主沿用现有配置段，独立实例也能借用同一种调度器。选用模型但找不到模型、缺少模型选择、服务或解析端口时，在开馆前失败。未选择写作时，即使配置保留了无效的模型名也不解析。

### 5.2 依赖选择和路由绑定

[PatchouliRuntime](../../src/hivememory/patchouli/runtime.py) 仍在构造时装配依赖和绑定。每个使魔始终构造一次，跨启停复用。示例省略不变的图纸、中期库和索引装配。

```python
# PatchouliSystem 持有借来的 scheduler，向 Runtime 传配置段与模型依赖。
# PatchouliRuntime.__init__
bus, library = self.local_bus, self.memory_library
short = config.short_term
topics = library.add_topics() if config.topics.enabled else None
store = library.add_short_term() if short.enabled else None
if config.perception.enabled or short.generation_enabled:
    if topics is None or store is None:
        raise ValueError("进展规划或写作需要话题与短期库")

engine = None
if config.perception.enabled:
    engine = MemoryPerceptionEngine(
        after_seconds=config.perception.progress_record_after_seconds,
        after_tokens=config.perception.progress_record_after_tokens,
    )

librarian = params = None
if short.generation_enabled:
    if config.llm is None or llm_service is None or resolve_model is None:
        raise ValueError("进展写作缺少模型依赖")
    params = resolve_model(config.llm).model_copy(update={"json_output": True, "tools": ()})
    librarian = Librarian(llm_service)

self.topics = TopicFamiliar(topics)
self.short_term = ShortTermFamiliar(
    store, bus=bus, librarian=librarian, params=params,
    timeout=short.generation_timeout_seconds,
)
self.perception = PerceptionFamiliar(bus=bus, engine=engine)
self.progress = self.scan_spec = None
if (engine is not None and librarian is not None
        and maintenance is not None and maintenance.enable_perception_scan):
    interval = maintenance.perception_scan_interval_seconds
    if interval <= 0:
        raise ValueError("感知检查间隔必须大于零")
    self.progress = ProgressGenerationController(bus=bus)
    self.scan_spec = MaintenanceTaskSpec(
        owner="patchouli", name="perception_scan", interval_seconds=interval,
    )
# 门面在构造时核对 runtime.scan_spec 非空时提供了 scheduler。
```

模型参数只解析一次，派生进展专用的 JSON 请求参数，原配置和其他使用者的参数不变。时限和输出模型随调用交给馆长。控制器只在存在周期发起方时装配，停用扫描时连空等的消费者一起省掉。构造期间不发请求、不启动任务、不打开库。

沿用 [route_bindings.py](../../src/hivememory/patchouli/route_bindings.py) 和 `RouteBinding.of`。以下三项加入局部契约，按原有约定声明类型化路由。处理者包含接纳工作的 Controller。周期回调直接登记感知使魔的 `scan`，无需再包一条无人请求的路由。

```python
# PatchouliLocalRoutes 中新增的三个声明
@route("patchouli.local.topic.list_workspaces")
async def TOPIC_LIST_WORKSPACES() -> tuple[WorkspaceIdentity, ...]: ...

@route("patchouli.local.short_term.write_progress")
async def SHORT_TERM_WRITE_PROGRESS(*, task: ProgressTask) -> ProgressEntry: ...

@route("patchouli.local.progress.accept")
async def PROGRESS_ACCEPT(*, tasks: tuple[ProgressTask, ...]) -> bool: ...

# route_bindings.py
def topic_local_bindings(familiar):
    return (
        RouteBinding.of(R.TOPIC_RECEIVE, familiar.receive),
        RouteBinding.of(R.TOPIC_LIST_WORKSPACES, familiar.list_workspaces),
        RouteBinding.of(R.TOPIC_SCAN_TIMELINES, familiar.scan_timelines),
        RouteBinding.of(R.TOPIC_GET_INTERACTIONS, familiar.get_interactions),
    )

def progress_write_bindings(familiar):
    return (RouteBinding.of(R.SHORT_TERM_WRITE_PROGRESS, familiar.write_progress),)

def progress_accept_bindings(controller):
    return (RouteBinding.of(R.PROGRESS_ACCEPT, controller.accept),)

# Runtime 按提供方选入，已有绑定保持原样
if topics is not None:
    self.local_routes += topic_local_bindings(self.topics)
    self.public_routes += topic_public_bindings(TopicPublicApi(bus))
if store is not None:
    self.local_routes += short_term_local_bindings(self.short_term)
if engine is not None:
    self.local_routes += perception_local_bindings(self.perception)
if librarian is not None:
    self.local_routes += progress_write_bindings(self.short_term)
if self.progress is not None:
    self.local_routes += progress_accept_bindings(self.progress)
```

| 配置组合 | 实际可以走的路径 | 不应发生的工作 |
|---|---|---|
| 空装配、仅图纸或仅中期 | 维持原能力 | 不访问话题和进展文件，不解析进展模型 |
| 仅话题 | 接收，列归属，扫描，按范围读原文 | 不开进展库 |
| 仅短期 | 短期库独立读写，局部可查已写位置 | 不开话题库，不启动写作 |
| 两库，无规划与写作 | 上述两组操作 | 不装配引擎、队列和周期工作 |
| 两库＋规划 | 只读规划任务 | 不解析模型、不接纳、不写进展 |
| 两库＋写作 | 给定范围，写一条 | 不需要感知引擎、Controller 或调度器 |
| 两库＋规划＋写作，扫描关 | 两项独立可用 | 规划不会触发写作，无接纳路由 |
| 两库＋规划＋写作，扫描开 | 周期唤醒、分组接纳、逐项写回 | 不需要中期库、索引、在线会话或额外公开接口 |

图纸、中期和中期索引继续按原配置叠加。下例用未开启扫描的局部总线核对独立性，分别在有对应能力的装配上执行。

```python
tasks = await bus.request(R.PERCEPTION_PLAN_PROGRESS_TASKS, belong_to=owner)
# 无写作者也能取回 tasks，重复规划不消耗它们。

entry = await bus.request(
    R.SHORT_TERM_WRITE_PROGRESS,
    task=ProgressTask(owner, topic, 9, 10),   # 进展已到 8
)
# 无感知也能以给定范围完成一次写作，返回的就是写成的条目。
```

这两种用法验证内部能力可以分开运行。自动加工时唯一写作调用方是 Controller。未增加绕过队列的公开提交、手工强制截止或并行写入入口。

## 6. 开馆、停机与再次启动

### 6.1 每次开馆一份队列

路由绑定的是跨启停复用的 Controller 实例。已关闭的队列不能再打开。新一轮运行由同一个 Controller 创建新的队列和消费者，旧的队列、尝试次数和暂停状态随上一次运行结束。

```python
# ProgressGenerationController，初始 _consumer 为 None
def start(self):
    self._queue = WorkQueue[ProgressTask]()
    self._consumer = asyncio.create_task(self._consume(self._queue))

async def stop(self):
    consumer = self._consumer
    if consumer is None:
        return
    self._consumer = None                    # 拒绝新的接纳
    self._queue.close()
    await join_shielded(consumer)
```

`close` 同步拒绝新提交和领取，移除等待、延迟、暂停项并唤醒空等的领取者。已取项仍能把本次写作做完，交还时不再安排重试。先 `join` 会被暂停项无限挡住。复用 [join_shielded](../../src/hivememory/components/cancellation.py) 等消费者退出，停止调用方在等待中被取消时先完成这次收尾，再传出取消。

### 6.2 门面按使用顺序维护依赖

[现有门面](../../src/hivememory/patchouli/system.py)在卸下局部路由之前没有异步写作。恢复模型调用以后，必须先等最后一个使用者离开。下面保留同一实例顺序启停、重复启动无效和启动失败沿停止路径清理的约定。

```python
# PatchouliSystem，_scan_key 初始为 None
async def start(self):
    if self._started:
        return
    rt = self._runtime
    try:
        await rt.memory_library.open()
        rt.mount_local_routes()
        if rt.progress is not None:
            rt.progress.start()
        self._mount_public_routes()
        spec = rt.scan_spec
        if spec is not None:
            scheduler = self._scheduler
            if any(task.task_key == spec.task_key for task in scheduler.list_tasks()):
                raise RuntimeError("感知周期任务名已被占用")
            self._scan_key = spec.task_key
            scheduler.register(spec, rt.perception.scan)
        self._started = True
    except BaseException:
        try:
            await self.stop()
        except (Exception, asyncio.CancelledError):
            logger.exception("Patchouli 启动清理失败: reason=release_failed")
        raise

async def stop(self):
    self._started = False
    rt = self._runtime
    if self._scan_key is not None:
        self._scheduler.unregister(self._scan_key)
        self._scan_key = None
    self._unmount_public_routes()
    try:
        if rt.progress is not None:
            await rt.progress.stop()
    finally:
        rt.unmount_local_routes()
        rt.perception.clear()
        await rt.memory_library.close()
```

- [维护调度器](../../src/hivememory/components/scheduler/async_scheduler.py) 的回调无参数，按 `MaintenanceTaskSpec` 默认不重入，注册后满一个间隔才首次检查。它允许同名覆盖，故先核对任务键，只撤销自己登记的任务。沿用原有公开路由占用检查与部分挂载回退。
- 周期检查到接纳都不挂起，卸载登记时只可能有尚未执行的回调或已经交接的工作。写作是唯一引入模型等待的局部路径。自动运行中所有写作均由消费者等待。单独组合写作能力的内部调用者须等请求退出再结束该次使用，不把局部总线交给宿主。
- 开馆或局部挂载中断时尚无消费者。公开挂载或周期登记失败时可能已有空等消费者。两者都按已取得的资源清理，保留原始失败。未启动或已停止时重复停止安全。
- [宿主](../../src/hivememory/system/system.py)先启动 Patchouli 再启动调度器。宿主停止调度器后，还要等任务进程、会话与 Alice 收尾，期间消费者仍可领取已有工作。**停止领取以进展队列 `close` 为界。** `HiveMemorySystem` 停止后重启要重新装配，同实例重启指 `PatchouliSystem`。
- 独立使用时也由提供者启停调度器，调度器已在运行时可直接登记。Patchouli 不关闭借来的总线、调度器或模型服务。

```python
# 独立自动加工，示例中由外部调用方持有专用调度器
await automatic.start()
try:
    scheduler.start()
    await run_until_stopped()
finally:
    try:
        await scheduler.stop()
    finally:
        await automatic.stop()
```

## 7. 实施与验收

一份 PR，分三个可独立验证的阶段。各阶段按 [Plans](./README.md#分阶段实施与验收) 验证、自审、提交并等 owner 验收。每阶段将契约、实际调用、配置和对应测试一起落地，按[测试归属](../governance/testing/test-design-standards.md)扩展现有用例。

### 第一阶段　给定一段原文，写成一条进展

接通单条写作的局部路由、短期使魔、材料编译、已有提示词、单步 Librarian 和宿主按需解析。保持感知只读，无队列消费和周期工作。

1. 直接编译混合事件，核对原次序、角色、实际轮号、无用户消息、取消与失败结局。外部 READ 与记忆 READ 同时出现，核对回声、独立子 Agent 消息、无结果与空结果、800 和 801 字边界。原文和感知计量不变。已有编译目标回归。
2. 真实两库与局部路由，只在模型服务边界提供可控回复。核对首次写作的空背景、续写时的旧正文、请求参数、每次尝试一次调用、正文去空白和首末来源。已有进展与本段原文各取一次。超窗、超时、空白与无效输出均不写入，直接调用保留原错误。用带唯一标记的错误字段验证调试日志中无回复内容。已有进展写到 8 时直接给出 11～13，核对没有读取原文或调用模型。
3. 在[门面测试](../../tests/unit/patchouli/test_system.py)和[宿主装配测试](../../tests/unit/system/test_assembler.py)中验证只规划、只写作、两者并存和无关模型配置。缺依赖仅在选用时失败。撤下写作者可重开原库读回条目，回退不删除数据。

### 第二阶段　从感知交接到队列逐项执行

接通归属查询、感知主动交付、Controller、接纳路由与消费者启停。先在组合验证中直接调用生产 `scan`，调度器登记留到第三阶段。复用最终的装配条件，阶段内不加临时开关或公开入口。

1. 用两个归属、空话题、仅登记交互和停用话题验证发现与隔离。对照一次旧归属规划失败、另一归属成功的结果，核对观察和已接纳工作。
2. 将[现有组合回放](../../tests/integration/patchouli/test_perception.py)里测试自行分组、接纳和手写正文的部分换成生产路径。第一项挂起时送入第 14 轮，再让第一项写成。第二项挂起时将感知时钟推进到第 5,820 和 5,821 秒。核对第 4 节时间表、模型实际看到的材料和落库范围。重复检查只补读新增轮次，首次写成前不会预取第二项背景。
3. A 暂时失败时 B 能运行，A 重试成功后 A2 才能开始。超窗只调用一次，重试耗尽、写入结果不明和依赖单独取消时同键暂停。用队列已有的时钟能力验证延迟，无须真实等待数分钟。关闭有暂停项的队列也能退出。回退这一阶段后仍能单条写作。

### 第三阶段　独立实例与宿主按周期自动加工

完成借用调度器、登记注销、失败清理与跨启停组合。使用真实调度器验证回调确实触发，长停顿和历史接续用可控的观察时刻验证。

1. 逐项核对第 5 节装配表。验证无生成配置时不会解析模型或登记工作。开启后首次发现上次运行未整理的历史，最后一次交互以后无新请求也能触发。再次检查不重复追加。关闭扫描后规划与写作各自可用。
2. 启动、重复启动、停止、再次启动同一个 `PatchouliSystem`。宿主重启另用新装配。检查两级路由、任务登记、消费者和观察的寿命。公开路由冲突、挂载中断、周期登记失败时不留消费者和自有登记，其他处理者与周期任务不受影响。
3. 模型挂起时请求停机，另有等待、延迟或暂停项。先观察接纳停止、局部路由与书库仍可用，再交回模型结果。队列关闭后仅已领取项能写成，等消费者退出才闭馆。取消停止等待也不提前拆依赖。重开后分别验证写成与未写成两条接续路径。回退自动驱动时先停机撤销登记，保留两库数据。

整体验收以能从周期检查写到第 14 轮、在失去可选组件后仍能使用其余能力为准。按[现有 CI](../../.github/workflows/ci.yml)核对包分层、路由类型、定向测试与相关回归。受控模型能证明取材、解析和状态变化。实际文案质量需另有服务、凭据与费用授权后才能抽查，不用编译试验替代模型证据。按[晋升门禁](../DOCUMENTATION.md#27-开发分支设计稿晋升门禁)在最终收尾时更新事实文档和配置说明。

## 8. 实施与收尾记录

### 第一阶段　给定一段原文，写成一条进展

起始于计划提交 `17d3031a`，owner 已验收。

- **交付。** 接通写作的局部路由、短期使魔的取材与写回、`engines/memory_compiler` 的进展材料、`engines/generation` 的 `Librarian`，以及 `ShortTermConfig` 的写作开关与时限。宿主交出共享的模型服务与注册表的解析入口。接续判定提取为短期领域的 `check_progress_start`，库与使魔共用。感知仍只读，没有队列消费与周期工作。
- **与示例的差异。** 材料按原型的写法呈现：消息写作 `[User]:`、`[Assistant]:`、`[Subagent]:`，其余步骤写成列表项，未完成的一轮在轮号下另起一行注明结局。思考与外部工具结果先去掉首尾空白，只有空白的结果按空结果写出。规划与写作缺库时报同一个错误。`ProgressOutput` 与消息组装放在短期使魔的模块里。馆长的时限、解析与日志由真实组合验证，没有另写馆长的单元测试。另加一项组合验证：同一段的两次写作都通过取材时的核对，后追加的一次被拒绝。
- **验证。** 离线快速集 2775 项通过、1 项跳过，覆盖率 96%，新增模块 100%。ruff、black、mypy、status_map 检查与 `git diff --check` 通过。植入的 17 处缺陷均被新测试发现。未运行 real_infra、live_llm 与 e2e，没有用真实模型抽查文案。
- **回退。** 回退本阶段只撤下写作入口与配置项，已写的进展留在库里，规划不受影响。

### 第二阶段　从感知交接到队列逐项执行

起始于第一阶段的提交 `2106a5e8`，owner 已验收。

- **交付。** 话题库的 `list_workspaces` 与局部路由 `TOPIC_LIST_WORKSPACES`，感知使魔的 `scan`，`patchouli/control` 的 `ProgressGenerationController` 与接纳路由 `PROGRESS_ACCEPT`。门面开馆时在局部路由之后启动消费者，停止时先停下消费者再撤下局部路由。装配条件已是最终形态：规划、写作与开启的周期检查同时成立才装配 Controller，门面多了 `maintenance` 参数。宿主尚未传入它，调度器登记留到第三阶段，本阶段由组合验证直接调用 `scan`。
- **与示例的差异。** Controller 接收队列的时钟，供验证重试间隔，生产中是单调时钟。失败日志带原因、处置、尝试次数、`workspace_id`、话题、范围与异常类；重试记 warning，暂停记 error，只有未预期的失败带堆栈。原组合回放中测试自行分组、提交队列并写入固定正文的用例，改为经生产的检查、接纳、消费者与写作完成。
- **验证。** 离线快速集 2797 项通过、1 项跳过，覆盖率 96%，Controller、感知、运行时与门面 100%。ruff、black、mypy、status_map 检查与 `git diff --check` 通过。植入的 17 处缺陷均被测试发现。未运行 real_infra、live_llm 与 e2e，调度器与宿主尚未接上。
- **回退。** 回退本阶段只撤下归属查询、检查与接纳，规划与单条写作照常可用，已写的进展留在库里。

### 第三阶段　独立实例与宿主按周期自动加工

起始于第二阶段的提交 `02db0547`，等待 owner 验收。

- **交付。** 装配 Controller 时同时给出周期检查的规格（`patchouli.perception_scan`，间隔取周期维护的配置段），间隔非正时装配失败。门面借用调度器：请求周期检查却没有调度器时构造失败；开馆最后登记检查，同名任务已存在时启动失败、不覆盖它；停止时先撤销自己的登记。宿主传入全局调度器与 `scheduler.tasks`。配置说明写明，与感知和周期检查一同开启写作时会自动处理全部未写的历史。
- **与示例的差异。** 没有设计偏差。宿主不公开调度器，宿主验证改为观察结果：宿主自己的周期检查写成进展，另一次装配重启后接着写下一条。
- **验证。** 离线快速集 2807 项通过、1 项跳过，覆盖率 96%，门面、运行时与 Controller 100%。ruff、black、mypy、status_map 检查与 `git diff --check` 通过。植入的 9 处缺陷均被测试发现。用真实调度器的两项验证连续运行 6 次都通过。未运行 real_infra、live_llm 与 e2e，没有用真实模型抽查文案。
- **验收修正。** Runtime 分开构建感知引擎、写作依赖和周期任务。独立空馆不加载模型 SDK，单步写作清除工具并要求 JSON。暂停日志保留领域错误码或意外错误的堆栈位置，省去异常正文和原因链。感知配置标明自动加工历史的条件。[宿主写作验证](../../tests/integration/system/test_patchouli_generation.py)移入集成测试，独立实例用真实调度器从第 8 轮续写到第 14 轮，再等下一次检查完成以确认没有重复写作。
- **修正后复核。** 定向测试 143 项通过，离线快速集 2809 项通过、1 项跳过，覆盖率 95.90%。Ruff、Black 和 mypy 通过。未执行变异测试、真实基础设施、真实模型及 E2E 测试。
- **回退。** 回退本阶段只撤下周期登记与宿主接入，规划、写作与接纳仍可由调用方组合，两库数据保留。
