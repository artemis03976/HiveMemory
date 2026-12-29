---
title: 通用任务队列轻量化重构
status: active
owner: components
scope: in-process-work-queue
updates:
  - docs/components/runtime-and-bus.md
  - docs/components/README.md
  - docs/components/observability.md
  - docs/architecture/overview.md
  - docs/PROJECT.md
  - docs/system/README.md
  - docs/contracts/subsystem-contracts.md
  - docs/contracts/routes-and-events.md
  - docs/contracts/error-model.md
  - docs/workspace/identity-and-authorization.md
  - docs/governance/reliability/communication-and-delivery.md
  - docs/governance/reliability/idempotency-and-retry.md
  - docs/governance/reliability/durability-and-recovery.md
last_reviewed: 2026-12-28
---

# 通用任务队列轻量化重构

**交付一个进程内、由消费者主动领取工作的类型化队列。** 短期进展按话题整批接纳，批内逐项执行。中期同话题的两次沉淀需要按序执行，主动 WRITE、UPDATE 即使属于这个话题也可以并行。用这两种消费方式检验同一套队列能否成立。

本次只改 `components.work_queue`、撤掉其专用的内存存储适配器，更新相关测试和文档。**不接通生成、不实现 Controller、不增改 Patchouli 路由或配置。** 下文的调用方是用来检验接口的候选示例。冻结的是队列行为和职责边界，示例的类名、方法拆分、内部数据结构可以调整。

## 1. 先核对谁需要等待

| 路径 | 必须保住的行为 | 可省去的工作 |
|---|---|---|
| [现有队列](../../src/hivememory/components/work_queue/)和[内存存储](../../src/hivememory/infrastructure/work_queue/)，重建分支 `d234c8b5` | 接纳结果明确，同键有序、异键独立，支持延迟、撤下和关闭 | 当前没有生产调用方。进程内传值不再需要 lane 注册、版本编码、按 ID 查回工作记录和结果适配 |
| 短期原型 `prototype/memory-redesign-1`（`18154947`）的 `patchouli/short_term/runtime.py` 和 `patchouli/services/short_term.py` | A1 没写成时 A2 不能越过，B1 仍可执行 | 移除短期自建的轮转、计时、唤醒和消费者回调。每个话题同时只接纳一批，不续排，无需查询队尾 |
| 中期旧实现 `master`（`2484e52a`）的 `patchouli/control/memory_generation/{controller,queue}.py` | 主动意图重交、任务查询与取消、沉淀按序。含写入副作用的整项生成不自动重放 | Controller 已经登记任务。队列不再按工作 ID 和编码后的载荷查第二次，不保存另一份执行结局 |

历史源码路径相对当时的 `src/hivememory/`。两个历史版本中，`patchouli/application/memory_task_management_service.py` 提供列表、查询与取消。`memory_task.wait` 等局部路由有绑定，未找到生产业务经这些路由等结果。Controller 自己的 `wait_all`、`wait_many` 服务于停止与保存未完成工作。

本次排除持久化后，**消费者等可执行项，停机等已有工作收尾**。短期是否写成查进展库，主动意图是否结算看领域登记。即使将来沉淀要等进展覆盖到某一轮，工作出队也无法证明这一事实。

### 谁决定下一步

```text
周期检查或显式请求 → 感知使魔 → 进展 Controller → 短期使魔
                                  ↕
                         WorkQueue[ProgressTask]

沉淀任务或已授权的写入意图 → 中期 Controller → 生成使魔
                              ↕         └─ 任务登记表
                        WorkQueue[str]
```

| 组件 | 自己维护的事实与决定 |
|---|---|
| 发起方 | 何时加工、加工哪些材料。感知主动交付，Controller 不回调感知找下一批工作 |
| [Controller](../ideas/patchouli-minimal-architecture.md#4-组件怎样协作) | 是否接纳、哪些工作有先后关系、启动几个消费者、失败后如何处置、取消与结算。只有中期需要登记业务任务 |
| 队列 | 还占用多少容量、哪个键的首项可取、何时再试。统一做整批提交、轮转、唤醒、撤下和整体等待 |
| 使魔与存储 | 使魔经局部路由提供独立的取材、生成与写回能力。Store 保护写入时的约束 |

两类工作各用一个进程内队列，不按 Workspace 建队列。Controller 用完整的 `(belong_to, topic_id)` 表达同一份资料的顺序，队列只比较键。依照 [ADR-0006](../architecture/decisions/0006-resource-ownership-and-workspace.md)，归属沿用原资源，观测标签不作排序或授权依据。

按 [ADR-0004](../architecture/decisions/0004-memory-library-custody-criteria-and-independence-contract.md) 和 [ADR-0009](../architecture/decisions/0009-workspace-capabilities-and-resource-operations.md)，Workspace 管写入意图，Patchouli 管生成任务与正式记忆。后台只带必要的归属和发起者，不带 `IdentityScope`、工作 actor 或授权缓存。当前[感知只规划任务](../patchouli/perception.md#当前实现规划进展生成任务)，[整轮交互直接接收](../patchouli/README.md#接收一轮交互)，不恢复旧交互提交队列。

## 2. 队列只负责调度

### 2.1 提交和领取

`WorkQueue[T]` 直接交付[已经稳定的值](../governance/data-model/mutability.md)。短期直接排 [ProgressTask](../../src/hivememory/patchouli/contracts/progress_tasks.py)，中期排任务标识。单项复用批量提交，成功即已登记，无返回句柄。

```python
class WorkQueue[T]:
    def submit(self, item: T, *, key=None) -> None:
        self.submit_many((item,), key=object() if key is None else key)

    def submit_many(self, items: tuple[T, ...], *, key) -> None:
        if not items:
            raise ValueError("empty batch")
        if self.closed:
            raise QueueClosed
        if self.capacity is not None and self.count + len(items) > self.capacity:
            raise QueueFull
        batch = tuple(_Work(item) for item in items)
        self.groups.setdefault(key, deque()).extend(batch)
        self.count += len(batch)
        self.empty.clear()
        self.wake.set()

    def has_pending(self, key) -> bool:
        return key in self.groups
```

同一事件循环内，检查、整批登记和唤醒之间不挂起。拒绝时没有半批或占位。容量按尚未移除的项数计算，包括已领取、延迟和暂停的项。短期不设上限，避免历史导入的一批永远放不进去。中期可设置容量。未指定顺序键的各次单项提交互不等待。

每个键一列，按键轮转。示例用 `OrderedDict`，`_Work` 保存输入值和本项调度状态。初始尝试次数为零，尚未领取、未暂停、无重试时刻。`empty` 初始置位，`wake` 用于唤醒领取者，都是队列级信号。

```python
async def _claim(self):
    while not self.closed:
        now, due = self.clock(), None
        for key, group in self.groups.items():
            head = group[0]
            if head.taken or head.held:
                continue
            if head.retry_at is not None and head.retry_at > now:
                due = head.retry_at if due is None else min(due, head.retry_at)
                continue
            head.taken = True
            head.retry_at = None
            head.attempt += 1
            return key, head
        self.wake.clear()
        await wait_until_signalled_or_due(self.wake, due)
    return None
```

已取的项留在队首。`A:[A1,A2], B:[B1]` 交给一个消费者，正常顺序是 A1、B1、A2。两个消费者能同时拿到 A1 和 B1，A2 不占用等待 A1 的消费者。没有可执行项时等唤醒或最近的单调时刻，不为每个延迟项另启协程。

### 2.2 一次领取只有三种去向

```python
@asynccontextmanager
async def take(self):
    claimed = await self._claim()
    if claimed is None:
        yield None
        return
    key, work = claimed
    try:
        yield work
    except BaseException:
        work.hold()                 # 未正常交还，保留队首并向外传播
        raise
    finally:
        work.taken = False
        if self.closed or (not work.held and work.retry_at is None):
            self._remove(key, work)
        if key in self.groups:
            self.groups.move_to_end(key)
        self.wake.set()
```

- **正常交还**移除这一项。写成进展和已处理完的中期失败都可以正常交还，队列不据此判断业务成功。
- **`work.retry_after(seconds)`** 记录下次可取的单调时刻，保留原项，释放消费者。
- **`work.hold()`** 暂停该键，清除重试时刻，其他键继续轮转。短期明确选择暂停时消费者继续工作。异常逃出领取范围时也不自动放行后项，由 Controller 处理消费者退出。

调用方只在本次领取内读取 `item`、`attempt` 和选择处置，不持有内部队列。去掉 `Ticket`、通用结果、`work.run()` 和逐项等待。队列不创建执行子任务。

### 2.3 撤下、等空和关闭

```python
def _remove(self, key, work):
    group = self.groups[key]
    group.remove(work)              # 按内部项的对象身份移除
    if not group:
        del self.groups[key]
    self.count -= 1
    if self.count == 0:
        self.empty.set()

def withdraw(self, item):
    for key, group in self.groups.items():
        for work in group:
            if not work.taken and work.item == item:
                self._remove(key, work)
                self.wake.set()
                return True
    return False

async def join(self):
    await self.empty.wait()

def close(self):
    self.closed = True
    for key, group in tuple(self.groups.items()):
        for work in tuple(group):
            if not work.taken:
                self._remove(key, work)
    self.wake.set()
```

`withdraw` 同步撤下首个相等且未领取的项。中期传入唯一任务标识，低频取消可按值查找，队列无须再维护标识索引。返回 `False` 只说明未撤下，不推断是否成功或允许中断。已领取的项由消费者交还。

`join` 只等队内项归零，不停止接纳，不等待已经撤下的任务在队外结算。暂停项仍占位。`close` 同步拒绝新提交、停止领取、丢弃未领取项并唤醒等待者。已领取项退出时移除，关闭后不再延迟或暂停。空等和下次进入 `take` 得到 `None`。如何选用两者见第 5 节。

## 3. 短期进展如何消费

### 3.1 主动检查与整批接纳（候选）

[规划入口](../../src/hivememory/patchouli/services/perception.py)保持只读。未来启用生成时，周期调度或显式请求唤起感知，由感知调用已有规划能力。每个话题的任务已按轮次排好，不同话题可能交错，按首次遇到的顺序归组即可。

```python
# PerceptionFamiliar，主动检查路径
async def check_progress(self, *, belong_to):
    tasks = await self.plan_progress_tasks(belong_to=belong_to)
    groups = {}
    for task in tasks:
        groups.setdefault((task.belong_to, task.topic_id), []).append(task)

    accepted = []
    for key, group in groups.items():
        if await self.bus.request(R.PROGRESS_ACCEPT, tasks=tuple(group)):
            accepted.append(key)
    return tuple(accepted)

# ProgressController，局部路由 PROGRESS_ACCEPT 的处理者
async def accept(self, *, tasks: tuple[ProgressTask, ...]) -> bool:
    head = tasks[0]
    key = (head.belong_to, head.topic_id)
    if self.queue.has_pending(key):
        return False
    self.queue.submit_many(tasks, key=key)
    return True
```

这里 `False` 只表示该话题已有一批，稍后由感知再检查。关闭等拒绝保留明确原因。接纳结果只说明交接是否发生，不推进进展库的已写位置。没有交出的任务仍由感知从材料和已有划分得到。短期 Controller 只持有队列与消费者，不建登记表。

**短期独占一批是 Controller 的决定。** 从查在途到提交同步完成，队列允许同键追加，中期正好用得上。感知是这里唯一的任务来源，按同一话题连续划段并直接交付。按当前同步读取与局部调用路径，规划到交接之间不挂起，不再逐批查一次 `last_positions`，也不重复校验每段。若以后允许暂存旧计划再提交，这个前提需要重审。

### 3.2 写成一项后才能取下一项

两类 Controller 都按以下方式消费。循环由各自的 Controller 持有，队列不注册 handler。这里只展示相同的使用方式，不需要增加 Controller 基类。

```python
async def consume(self):
    while True:
        async with self.queue.take() as work:
            if work is None:
                return
            await self.execute_one(work)
```

```python
# ProgressController，消费者每次只处理一个 ProgressTask
async def execute_one(self, work):
    try:
        await self.bus.request(R.SHORT_TERM_WRITE_PROGRESS_ENTRY, task=work.item)
    except asyncio.CancelledError:
        if asyncio.current_task().cancelling():
            raise                            # 消费者自身正被取消
        work.hold()                          # 写作依赖单独取消
    except ProgressAttemptError as error:
        delays = (30, 300)                   # 沿用原型举例，次数从 1 开始
        if error.retriable and work.attempt <= len(delays):
            work.retry_after(delays[work.attempt - 1])
        else:
            work.hold()
    except Exception as error:
        self.report_failure(work.item, error)
        work.hold()

# ShortTermFamiliar，展示一次写作中材料与结果怎样复用
async def write_progress_entry(self, *, task):
    owner, topic = task.belong_to, task.topic_id
    entries = self.store.list_entries(owner, topic)
    rows = await self.bus.request(
        R.TOPIC_GET_INTERACTIONS, belong_to=owner, topic_id=topic,
        first_position=task.first_position, last_position=task.last_position,
    )
    text = await self.writer.write_progress_entry(entries, rows)
    return self.store.append_entry(owner, topic, rows, text=text)
```

感知计量时只读增长或需重算的原文，任务只带范围。实际写作需要原文和最新进展，此时按范围取一次，同一份 `rows` 交给写作者和 [append_entry](../../src/hivememory/memory_library/short_term/store.py)。A2 的 `entries` 必须包含刚写成的 A1。写作可能耗时，Store 在事务内核对能否接续，保护的是写入时的事实。若写作前需要对照末条，复用 `entries` 即可。

只对确认未生效且可重试的错误延迟重试。无法确认是否已经写成或重试耗尽时，暂停 A 到本次运行结束，B 仍可领取。直接吃掉异常再正常交还会让 A2 越过缺口。原型 `tests/unit/patchouli/short_term/test_runtime.py` 已覆盖依赖单独取消的情况。短期不开放撤下一项、单独放行后项的入口。

### 3.3 第 14 轮到来

沿用[感知样例](../patchouli/perception.md#一个例子)，让第 11～13 轮到第 5,821 秒仍未写成。

| 时刻 | 实际写到 | 感知交出的范围 | Controller 的选择 |
|---|---:|---|---|
| 3,900 | 8 | A1（9～10）、A2（11～13） | 一次接纳两项。重复检查不再接纳 |
| 4,020 | 8 | A1、A2，第 14 轮尚在积累 | 保留原批，感知只补读第 14 轮 |
| 4,200 | 10 | A2 | A1 成功后直接领取 A2，无须再等一次检查 |
| 5,821 | 10 | A2、A3（14） | A2 仍在途，整批暂不接纳 |
| 5,822 | 13 | A3 | 独立检查再次发现 A3，接纳它 |
| 写成后 | 14 | 空 | 无交付 |

代价是 A3 要等到原批完成后的下一次检查，届时按实际材料重新判断，暂未接纳的边界不冻结。即使没有新交互，已有候选也会参加下一次检查，复用 [ProgressPlan.remaining_after](../../src/hivememory/engines/perception/models.py)。仅手动检查一次就只推进那次接纳的批次。无需队尾查询、第二份进度或从 Controller 回调感知。

## 4. 中期由 Controller 登记任务（候选）

### 4.1 接纳、重交与查询

[主动写入与被动沉淀](../ideas/memory-write-side.md#4-主动写入与被动沉淀在哪里汇合)需要不同的顺序。中期还要按意图识别重交、查询任务、接受管理取消。这些用途共用 Controller 的一个字典。去掉任务管理页面，意图重交仍需要这份登记。短期不继承它，也不抽取通用 `TaskRegistry`。

**先识别意图，再取生成材料。** 旧版 `coordinator.py` 每次提交都会按当时的话题、进展和 UPDATE 基础构造任务。重交时这些材料可能已变。本例的主动 `spec` 只保存原意图（含话题、别名和原先指定的基础版本）、资源归属和发起者。使魔执行时才取所需材料。材料的取样时点是中期候选选择，不能用派生材料判断是否为同一意图。

```python
# Controller 内部的可变记录。spec 是交接时已固定的任务定义。
@dataclass
class GenerationTask:
    task_id: str
    spec: GenerationSpec
    status: Status = QUEUED
    execution: asyncio.Task | None = None
    cancel_reason: str | None = None
    timed_out: bool = False
    commit_started: bool = False
    # 省略终态摘要字段及快照方法

async def admit(self, spec):
    active = spec.source in (WRITE, UPDATE)
    task_id = f"active:{spec.intent_id}" if active else new_task_id()
    old = self.tasks.get(task_id)
    if old is not None:
        if old.spec != spec:
            return unknown()                 # 原任务仍拥有结算权
        return accepted(old.snapshot())

    task = GenerationTask(task_id, spec)
    key = (spec.belong_to, spec.topic_id) if spec.source == SETTLE else None
    try:
        self.queue.submit(task_id, key=key)
    except (QueueFull, QueueClosed):
        if active:
            await self.settler.failed(spec.pending_alias, spec.intent_id)
        return rejected()

    self.tasks[task_id] = task
    return accepted(task.snapshot())
```

`self.tasks` 只按任务标识查找，不维护待办顺序。队列只保存标识，不解引用、不查重。成功路径从查登记到提交和登记完成没有挂起点，消费者领到标识时已有对应任务。明确拒绝不登记假任务。调用方无法确定派发结果时，保留原意图，按[已有规则](../workspace/read-view-and-write-intents.md#5-派发与结算)重交。只有意图登记与接纳都成功才能回 ACK。调用方断开不撤回已派发的工作。

```python
await controller.admit(settle_a1)       # (owner, A)
await controller.admit(settle_a2)       # 同一键，排在 S1 之后
w = await controller.admit(active_spec(write, owner, initiator))
await controller.admit(active_spec(update, owner, initiator))

# 话题已有新交互，调用方仍重交原意图。复用首次登记，不重取材料。
again = await controller.admit(active_spec(write, owner, initiator))
assert again.task_id == w.task_id
```

两个消费者可同时执行 S1 和 W，W 交还后可执行 U，S2 等 S1 交还。若把短期的“在途就拒绝”下沉到队列，S2 就无法接纳。查询、列表和重复接纳都投影同一份登记，不暴露可变对象、协程或队列。管理入口仍须先经 Workspace 授权，资源侧核对归属。下面的取消示例从核对通过后开始。

### 4.2 排队取消与运行中取消

```python
async def cancel(self, task_id):
    task = self.tasks[task_id]
    if task.status == RUNNING:
        return self.request_stop(task, "user")
    if task.status != QUEUED or task.cancel_reason is not None:
        return False

    if task.spec.source == SETTLE:
        task.cancel_reason = "user"          # 到它的顺序时只做结算
        return True

    if not self.queue.withdraw(task_id):
        return False
    task.cancel_reason = "user"
    await join_shielded(asyncio.create_task(self.finish(task, cancelled("user"))))
    return True

def request_stop(self, task, reason):
    op = task.execution
    if op is None or op.done() or task.commit_started:
        return False
    if task.cancel_reason is not None:
        return True
    if not op.cancel():
        return False
    task.cancel_reason = reason
    return True
```

- **排队中的 W、U** 可以立即撤下。撤下成功的调用负责结算，消费者不会再执行它。复用 [join_shielded](../../src/hivememory/components/cancellation.py) 等这一次取消收尾，再向调用方传播断开。没有为每个已接纳任务安排常驻等待。
- **排队中的 S2** 若取消也需要按序处理沉淀进度，本例保留原位置，轮到它时跳过生成。这样 S1 还在执行时，S2 不会抢先结算。该项在此期间仍占容量。取消是否推进沉淀位置由中期业务决定，不冻结为通用规则。
- **执行中** 只请求中断这一项。示例中使魔在进入不可中断的写入前同步调用 `mark_commit_started`，之后等待实际结局。正在结算和已结束的任务不再接受取消。用户停止聊天与管理入口明确取消任务是两种操作。

### 4.3 执行、时限与消费者取消

```python
# 中期 Controller，沿用第 3.2 节的消费者循环
async def execute_one(self, work):
    task = self.tasks[work.item]
    if task.cancel_reason is not None:       # 有序取消的沉淀
        await self.finish(task, cancelled(task.cancel_reason))
        return

    task.status = RUNNING
    op = task.execution = asyncio.create_task(self.bus.request(
        R.GENERATION_EXECUTE_SPEC, spec=task.spec,
        on_commit_started=task.mark_commit_started,
    ))
    try:
        done, _ = await asyncio.wait((op,), timeout=self.execution_timeout)
        if not done:
            task.timed_out = True
            self.request_stop(task, "timeout")
            await asyncio.wait((op,))
    except asyncio.CancelledError:            # 等待者自身被取消
        self.request_stop(task, "consumer_stopped")
        await join_shielded(asyncio.create_task(self.collect(task)))
        raise
    await self.collect(task)

async def collect(self, task):
    op = task.execution
    if not op.done():                        # 消费者先被取消
        await asyncio.wait((op,))
    task.execution = None
    if op.cancelled():
        result = interrupted(task.cancel_reason)
    elif (error := op.exception()) is not None:
        result = failed(error)
    else:
        result = succeeded(op.result())
    if task.commit_started and not result.succeeded:
        result = unconfirmed(result.reason)  # 不能由中断或异常推断写入未生效
    await self.finish(task, result)
```

只有正在执行、需要支持定向中断的业务才创建子任务。`asyncio.wait` 观察子任务退出，子任务被取消不会结束长期消费者。消费者在等待执行时被取消，才另起一次受保护的收尾，等执行退出并尝试结算，再传播取消。已进入结算时的中断见下节。正常停机不靠取消消费者排空。这里的结果是中期业务的一次局部值，队列既不保存也不解释它。

| 观察到的事实 | 示例中的业务处置 |
|---|---|
| 子任务因用户请求中止 | 结算取消，消费者继续。只收到请求仍显示取消中 |
| 时限到达，子任务随后中止 | 记执行超时。无请求的依赖中止按执行异常交代 |
| 已请求取消或到达时限，仍取得实际成功结果 | 保留已写成的结果与请求或超时事实，不能靠计时器断言回滚 |
| 写入开始后没有确定结果 | 记为未确认，不推断已经回滚，不发送确定失败通知，不自动重放 |

`interrupted` 区分用户取消、超时、消费者停止和依赖意外中止。出现多个请求时保留第一次获准的原因，独立记录时限是否到达。上表用于检验职责归属，旧版[提交阶段的处理](../patchouli/generation.md#62-提交阶段关闭时保存与启动时继续)只是历史参考。提交期间的对外承诺由恢复中期生成时确定。

### 4.4 在交还之前结算

正式记忆已经写成，后续话题写回失败，仍要用原结果结算 W、U。若在同一段生成操作里把写回异常当作生成失败，[Workspace 的登记](../../src/hivememory/workspace/intents/registry.py)一旦转为 FAILED，迟到的成功通知也无法纠正。

```python
async def finish(self, task, result):
    task.status = SETTLING
    task.record_execution(result)
    spec = task.spec
    try:
        if result.unknown:
            return
        if result.succeeded and result.value.topic_changes:
            await self.deliver(task, "topic", self.bus.request(
                R.TOPIC_RECORD_GENERATED, changes=result.value.topic_changes,
            ))

        if spec.source == SETTLE:
            action = self.record_settlement(spec, result)
        elif result.succeeded:
            action = self.settler.settled(result.value.settlement)
        elif result.cancelled:
            action = self.settler.cancelled(spec.pending_alias, spec.intent_id)
        else:
            action = self.settler.failed(spec.pending_alias, spec.intent_id,
                                         reason=result.reason)
        await self.deliver(task, "settlement", action)
    finally:
        task.finish()                        # 封存已知结果，未完成的步骤不标成功

async def deliver(self, task, step, action):
    try:
        await action
        task.record_returned(step)           # 本地调用已返回
    except asyncio.CancelledError:
        task.record_unconfirmed(step, "interrupted")
        if asyncio.current_task().cancelling():
            raise
    except Exception as error:
        task.record_unconfirmed(step, classify(error))
        self.report_failure(task.task_id, error)
```

- **依赖单独取消或报错**时，记录具体步骤，继续其余独立工作。生成成功、话题回写未确认、已尝试发布成功通知可以同时成立。沿用[现有发布机制](../../src/hivememory/components/bus/async_bus.py)时只能观察本地错误，不能据此断言 Workspace 已收到通知。
- **消费者自身在结算中被取消**时，记录中断并向上传播，未开始的步骤保持未执行。由第 5 节处理退出，不重复生成或补发。正常停机不会这样打断结算。
- **沉淀**在交还前按顺序尝试写回和记录本项结局。示例只要求顺序，S1 的失败或未确认已记录后允许 S2 领取，不据此推进成功位置。若中期将来要求连续覆盖，应由它选择暂停后项。队列不解释沉淀位置。

`task.finish()` 留下可查询的摘要，释放临时材料、原始结果、异常与执行引用。意图在幂等保留期内保留可比较的原定义。查询和重交的保留期都结束后，由 Controller 从同一个字典移除终态任务。活跃任务不因历史清理被淘汰。实际保留期限不属于本次队列配置。

**取舍可以从容量看出。** 一个消费者、容量为 1，第一项生成完成但结算尚未返回，此时又交来三项。独立 `finalizer` 可以让四项都在队外等结算。本例让第一项继续占位，后三项明确拒绝。慢结算会降低接纳能力，换来同一消费者负责到底，停机也无须再遍历一组后台结算协程。已撤下的项和接纳拒绝由对应入口收尾，不计入队列容量。

## 5. 启停与任务寿命

队列构造后即可使用。未来由 Patchouli 装配相应能力，Controller 在依赖就绪后启动消费者，再开放接纳。短期与中期可分别启停，感知规划、书库和使魔不依赖队列才能工作。

```python
progress.queue = WorkQueue[ProgressTask]()
generation.queue = WorkQueue[str](capacity=limit)

# 各 Controller 启动自己的消费者。并发数随业务选择。
self.stopping = None
self.workers = []
for _ in range(concurrency):
    worker = asyncio.create_task(self.consume())
    self.workers.append(worker)
    worker.add_done_callback(self.worker_ended)

def begin_stop(self):
    if self.stopping is None:
        self.stop_accepting()
        self.stopping = asyncio.create_task(self.shutdown())
    return self.stopping

async def stop(self):
    await join_shielded(self.begin_stop())

def worker_ended(self, worker):
    if not self.queue.closed:                # 预期外退出，也可能发生在排空期间
        self.queue.close()                   # 不让 join 等待无人处理的项
        self.begin_stop()                    # 立即启动或复用同一次收尾
```

正常停止先撤销周期工作。`stop_accepting` 同步收住新的接纳和管理操作，`wait_inflight_requests` 等已经进入的调用退出。尤其要等明确拒绝、撤下后的取消结算完成，`join` 看不到这些调用。依赖的局部路由、存储和结算接收方继续可用。下面分别给出两个 Controller 各自的 `shutdown`。

```python
# ProgressController
async def shutdown(self):
    await self.wait_inflight_requests()
    self.queue.close()
    exits = await asyncio.gather(*self.workers, return_exceptions=True)
    report_errors(exits)
```

```python
# GenerationController
async def shutdown(self):
    await self.wait_inflight_requests()
    await self.queue.join()
    closed_early = self.queue.closed
    self.queue.close()
    exits = await asyncio.gather(*self.workers, return_exceptions=True)
    if closed_early:
        # 已等在途请求和执行者退出。只剩关闭时丢弃的未领取项需要处理。
        for task in self.tasks.values():
            if task.status != QUEUED:
                continue
            result = (cancelled(task.cancel_reason) if task.cancel_reason is not None
                      else failed_before_execution())
            await self.finish(task, result)
    report_errors(exits)
```

| 情况 | 停止时的顺序与结果 |
|---|---|
| 短期 A1 正在写，A2 等待，B1 已暂停 | 直接关闭，丢弃 A2、B1，等 A1 退出。先 `join` 会永远等待 B1。下次开馆根据实际写成的位置重新发现材料 |
| 中期 W 正在结算，S1、S2 已接纳 | 消费者继续处理到空，再关闭唤醒所有空等者。中期没有常驻暂停项。先 `close` 会丢掉已接纳工作 |
| 消费者意外退出 | 回调立即关队列并启动同一次收尾，无须等宿主再调用 `stop`。中期在其余执行者退出后处理未领取的登记，已获准取消的 S2 仍按取消结算，其他未执行项按未执行失败处理。报告原错误，不重启或重放 |
| 一套 Controller 尚未启动完成便失败 | 不开放入口，关闭已创建的队列并等待已启动的消费者退出。另一套队列无须配合 |

示例中的入口停用、在途请求等待和错误报告由业务装配侧提供。Controller 持有这一次关停任务。即使由异常触发，宿主停机时仍通过 `stop` 等待它。关停调用本身被取消时等收尾结束再传播。消费者和其他仍在用库的调用都退出后，才卸载依赖的局部路由并闭馆。重新启动使用新队列。

只承诺单进程、单事件循环内的交接。停机排空不保证进程崩溃后可恢复。旧中期的待办文件、任务历史与跨重启承诺均不纳入这次改造。

## 6. 替换范围与验收

### 6.1 旧实现怎样退出

- 在 `components/work_queue` 直接替换现有导出。移除多 lane 注册、Supervisor 与 handler 分派、通用策略与失败分类、编解码器和版本信封、Store 端口及 `infrastructure/work_queue` 的内存实现。进程内工作不再需要单独的工作 ID、死信库、终态索引和查回结果的适配层。无需兼容旧 Python API。
- 随契约改写[组件测试](../../tests/unit/components/work_queue/)，撤掉[旧存储契约测试](../../tests/unit/infrastructure/work_queue/)。核对旧包的所有导入和重导出。若实施前出现新的生产消费者，应先重新核对迁移范围。
- 旧 Runtime 的 `work.*` 发射器随实现撤下。当前分支没有装配它的生产队列。保留[事件类型](../../src/hivememory/core/contracts/runtime_events.py)和[已有记录的前端读取](../../frontend/src/stores/runs/groupRuns.ts)，不改写历史数据，不把观测当接纳凭据。本次不设计新的领域事件。
- 不触碰已保存的旧任务文件、数据库、配置或现有交互路径。按阶段提交回退代码和对应测试即可，不涉及数据迁移。

### 6.2 第一阶段　有序领取、交还与关闭

一起替换旧导出、实现与契约测试。交付 `submit`、`submit_many`、`has_pending`、`take`、延迟、暂停和 `close`。本阶段尚不支持单项撤下与整体等空，当前没有生产队列需要迁移。

1. **接纳。** 容量只余一项时整批提交两项，拒绝后仍可接纳一项，领取不到任何被拒项。无上限时整批按序交付。执行中、延迟、暂停均计入容量且键仍在途。
2. **顺序。** 用 A1、A2、B1 检验单消费者轮转、双消费者异键并行、重试时刻自动唤醒与尝试次数。A1 暂停时 B1 继续，A2 不得领取。异常退出传播且不放行后项。
3. **真实材料。** 复用[已有感知集成样例](../../tests/integration/patchouli/test_perception.py)的真实时间线、感知和两座库做一次组合回放。用实际 `ProgressTask` 逐项领取，沿样例的原文范围读取与进展追加路径写入固定文本，核对第 3.3 节的接纳顺序和最终覆盖到 14。只在验证时组织调用，不落测试专用 Controller、路由或写作者。
4. **关闭。** 停止新提交与领取，唤醒空等者，清除等待、延迟和暂停项。已领取项可以退出，关闭期间提出的重试不会再被领取。回退本阶段恢复原队列及测试，现有感知规划不受影响。

### 6.3 第二阶段　撤下未领项与等待整体收尾

只补齐 `withdraw` 与 `join`，复用同一份在途工作和移除逻辑。用显式控制交还时刻的消费者验证，不给通用队列增加管理取消、运行时限或领域结算策略。

1. **撤下。** 同键 S1、S2 与无键 W、U 共存。S1 和 W 可并行，S2 等待。撤下未领取的 U 释放一个容量，不能再取到 U。已领取的 W 撤下失败，仍由原消费者交还。
2. **等空。** 模拟 W 已生成但尚在结算。容量为 1 时新提交被拒，`join` 仍等待。交还或撤下最后一项后等空者退出。取消一次等空不取消工作。暂停项在关闭前持续占位，关闭时仍等已领取项退出。
3. **独立性。** 两实例并行，关闭含暂停项的短期队列，中期仍能取完已有工作。移除中期登记表及生成示例，队列仍可独立运行，短期路径无需任务 ID。检查 `components` 不导入 Patchouli，队列没有结果登记、执行子任务或逐项完成协程。回退本阶段只失去撤下与整体等待。

**组合复核与交付范围分开。** 用第 3～5 节示例逐条核对依赖取消、材料增长后的意图重交与冲突、排队撤下、按序取消、运行中断、超时后仍成功、写成后回写失败、结算中断和排空期间消费者退出。检查每条路径谁继续持有工作、谁结算、何时能释放键和任务记录。这些是对队列接口的使用检验。业务接入时再由相应 Controller 的真实测试验证，不能为通过本 PR 先造管理路由、通用登记表或测试专用业务框架。

各阶段按[计划验收规则](./README.md#分阶段实施与验收)独立验证、提交并等验收。先跑 `pytest tests/unit/components/work_queue tests/unit/architecture/test_package_layers.py`，再核对感知集成、组件测试及受影响的静态检查。按[测试设计规范](../governance/testing/test-design-standards.md)把机械行为留在组件层，组合回放只验证两种用法能成立，不在本次验收中声称已实现 ACK、意图结算或真实生成。

最终收尾按实际代码改写[运行时机制](../components/runtime-and-bus.md#3-local-work-queue-runtime)和相关入口，核对[系统启停](../system/README.md)与[子系统契约](../contracts/subsystem-contracts.md)，清理旧实现的代码链接、观测说明与依赖 lane、codec、WorkStore 的现状描述。复核[多 lane 待办](../todo/work-queue-runtime-lane-topology.md)及索引，既有持久化设想不构成本次约束。按[晋升门禁](../DOCUMENTATION.md#27-开发分支设计稿晋升门禁)处理计划与路线图。

## 7. 实施与收尾记录

从 `31bffb35` 开始，在 `codex/lightweight-work-queue-plan` 分支上实施。

### 阶段一（已验收）

`components/work_queue` 只剩一个模块，导出 `WorkQueue`、`Work`、`WorkQueueCapacityError` 与 `WorkQueueClosedError`。旧的多 lane Runtime、Supervisor、策略与失败分类、编解码器、Store 端口、`work.*` 发射器、取消令牌与任务适配，连同 `infrastructure/work_queue` 的内存存储和两组旧测试一并删除。仓库内没有其他导入方。`RuntimeEventType` 的 `work.*` 成员与前端读取不变。

实施时确定的细节：

- 领取时交给消费者的对象公开为 `Work[T]`，消费者读取 `item`、`attempt`，调用 `retry_after`、`hold`。调度状态是私有字段，不定义相等，按对象身份移除。Controller 标注消费方法时要用到这个名字。
- 容量拒绝沿用 `WorkQueueCapacityError`，停止接纳改名 `WorkQueueClosedError`，与 `close` 对应。两者直接继承 `RuntimeError`，不再保留没有捕获方的公共基类。
- 第 5 节示例读取的 `closed` 只出现在候选 Controller 中，两个阶段都没有调用方，暂不提供。
- 时钟可注入，默认 `time.monotonic`。等待的时限取最近的重试时刻与本次读数之差，到期后重新扫描。
- 空批以 `ValueError` 拒绝：空列会让这个键一直在途，又没有首项可取。

组合回放写在[感知集成测试](../../tests/integration/patchouli/test_perception.py)中。测试内按话题整批提交、逐项领取，用样例的范围读取与进展追加写入固定文本，得到第 3.3 节的接纳顺序，最终写到第 14 轮。没有新增 Controller、路由或写作者。

验证：

- `pytest tests/unit/components/work_queue tests/unit/architecture/test_package_layers.py` 28 项通过。
- 离线快速集 `pytest tests/unit tests/integration -m "not live_llm and not e2e and not slow and not real_infra" -n auto --cov=hivememory` 2741 项通过、1 项跳过，覆盖率 96%，队列模块 100%。ruff、black、mypy（`src` 与 `scripts/typecheck_bus_routes.py`）与 `python scripts/status_map.py check` 通过。
- 在工作树中逐个植入 21 处缺陷，测试后还原，均被队列测试发现：不查容量、延迟或暂停的项释放容量、在途判断忽略已领取的首项、同键并行、不轮转、暂停项被再次领取、取消放行后项、异常移除原项、重试不看时刻、到期不唤醒、不计尝试次数、领取后保留重试时刻、关闭不唤醒、关闭保留延迟与暂停项、关闭后仍按重试保留、关闭后仍接纳、关闭后仍领取、接纳空批、无键提交共用一列、提交不唤醒、交还不唤醒。脚本未提交。
- 未运行 `real_infra`、`live_llm` 与 `e2e`。

### 阶段二（已实现并验证，等待 owner 验收）

`WorkQueue` 新增 `withdraw` 与 `join`。撤下与交还、关闭共用同一个移除方法：移除让出容量，计数归零时等空者退出。撤下后唤醒领取者，因为撤下的可能是延迟或暂停的首项，同键后项随即可取。暂停的项也能撤下，`hold` 的说明随之改为“直到被撤下或队列关闭”。队列仍没有结果登记、执行子任务或逐项完成协程，也不导入 Patchouli。

组合复核在草稿区完成，没有提交：按第 3～5 节示例写出两个候选 Controller，接上真实队列与受控的依赖，逐条运行。

- 短期依赖单独取消时暂停该话题，消费者继续处理其他话题，同话题的新批次不接纳；可重试错误按次数延迟，耗尽后暂停。
- 中期重交同一意图复用原任务，队列只有一个标识；定义不同时返回未知，不结算。
- 排队中的 U 由取消方撤下并结算，让出的容量可接纳新任务；S2 留在原位，S1 成功后按序结算为取消；U 与 S2 都没有执行。
- 运行中的 W 被用户中止，结算为取消；U 已开始提交，到达时限后仍取得成功，保留成功与超时两项事实。
- 正式记忆写成、话题回写失败时，回写记为未确认，W 仍按成功结算。
- 消费者在结算中被取消：记下结算中断并传出，回调关闭队列、启动收尾，未执行的 U 按未执行失败结算。
- 排空期间一个消费者因缺陷退出：复用同一次收尾，另一个消费者的 W 照常结算，已取消的 S2 结算为取消，S3 按未执行失败结算，原错误保留在退出结果中。

复核中只发现一处接口缺口：第 5 节的 `worker_ended` 与中期 `shutdown` 需要读取队列是否已关闭。阶段一按无调用方未提供 `closed`，复核时读取私有字段代替。Controller 接入时再补这个只读属性。

验证：

- `pytest tests/unit/components/work_queue tests/unit/architecture/test_package_layers.py` 35 项通过。
- 离线快速集 2748 项通过、1 项跳过，覆盖率 96%，队列模块 100%。ruff、black、mypy 与 `python scripts/status_map.py check` 通过。
- 新植入 9 处缺陷，连同阶段一的 21 处均被队列测试发现：撤下已领取的项、撤下不让出容量、撤下不唤醒、等空立即返回、提交不清除等空、末项移除不通知等空、任一移除都通知等空、关闭直接结束等空、关闭状态跨实例共享。
- 未运行 `real_infra`、`live_llm` 与 `e2e`。
