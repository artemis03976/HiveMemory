---
title: 交互归属的统一确认与写回
status: planned
owner: patchouli
scope: interaction-topic-assignment
code_paths:
  - src/hivememory/patchouli/services/topics.py
  - src/hivememory/patchouli/runtime.py
  - src/hivememory/patchouli/system.py
  - src/hivememory/patchouli/contracts/local_routes.py
  - src/hivememory/patchouli/application/topics.py
  - src/hivememory/memory_library/topics/store.py
  - src/hivememory/memory_library/topics/models.py
  - src/hivememory/core/models/interaction.py
related_docs:
  - docs/ideas/topic-system.md
  - docs/ideas/patchouli-minimal-architecture.md
  - docs/contracts/subsystem-contracts.md
updates:
  - docs/patchouli/README.md
  - docs/patchouli/memory-library.md
  - docs/contracts/subsystem-contracts.md
  - docs/contracts/error-model.md
  - docs/plans/README.md
  - docs/ROADMAP.md
  - docs/archive/plans/README.md
last_reviewed: 2026-12-25
---

# 交互归属的统一确认与写回

## 1. 原文写回前，这一轮属于哪个话题

用户要求跑一组新评测。主线程先保存实验条件，CALL 子线程随后补写结果，两小时后才交回整轮原文。即使这期间别的会话已经转去讨论其他事情，本轮的操作与原文仍应落在同一个话题 A。哪怕这两个线程都没有主动写入，开始执行时也应该有具体的话题。

独立运行的 Patchouli 已能[接收一轮封口的交互](../patchouli/README.md#接收一轮交互)。[话题使魔](../../src/hivememory/patchouli/services/topics.py)拿到完整的 `Interaction` 后才执行话题选择。[话题库](../../src/hivememory/memory_library/topics/store.py)能按交互标识查回已写成的一轮。缺口在这两小时里，话题系统还无法回答本轮属于哪里。

**本次让话题系统在原文到达前记住归属，写成后由时间线保留归属。** 给定话题选择后，在话题使魔上验证[一轮交互的生命周期](../ideas/topic-system.md#23-一轮交互何时算收下)。独立运行的 Patchouli 仍通过现有公开入口接收整轮交互，两种到达时机共用同一套归属判断。

## 2. 话题独立建立，交互按写成顺序追加

话题可以先于任何交互存在。假设甲请求新开 A，乙从另一个会话接着 A 做测量。两个任务都在运行时，A 的时间线仍然为空。乙先交回，成为第 1 轮。甲虽然最先进入 A，交回时却是第 2 轮。

[TopicStore](../../src/hivememory/memory_library/topics/store.py) 只提供两种写操作。

- **`create` 建立话题。** 给定所属 Workspace 与初始元信息，由库独立生成 UUIDv4 作为 `topic_id`，记录建立时间，返回实际建立的 `Topic`。调用方不再构造带标识的 `Topic` 传入。建题不需要 `interaction_id` 或交互原文，不登记交互归属，不预占位置。
- **`append` 追加原文。** 给定所属 Workspace、具体话题和封口的 `Interaction`，首次写成才分配位置与接收时间。沿用现有的归属核对、交互查重和内容冲突检查，目标不存在时不顺带建题。

提前续接时，使魔也需要确认目标存在且属于当前 Workspace。由库复用 `append` 对既有话题的校验，目标不存在报 `ResourceNotFoundError`，归属不符报 `WorkspaceMismatchError`。现有 `get` 对这两种情况都返回 `None`，不能据此确认续接。

移除 `append_to_new_topic` 和从交互标识派生话题标识的规则。新开与续接最后都调用同一个 `append`。同一个话题不会再被建立第二次，`TopicConflictError` 的 `initial_metadata_differs` 随重复建题的核对一并移除，只保留 `interaction_differs`。已保存的话题沿用原标识，无须改写 JSONL 或变更索引格式。书库的装配与开闭仍归 `MemoryLibrary`。

## 3. 使魔如何保管本轮归属

启用话题业务时，[PatchouliRuntime](../../src/hivememory/patchouli/runtime.py) 为本实例创建一份 `TopicRuntime`，连同书库提供的 `TopicStore` 一起注入 `TopicFamiliar`。关闭话题业务时不装配这三者。

`TopicRuntime` 只按 `interaction_id` 暂存待写回的 Workspace 和 `topic_id`。同一话题可以有多轮同时进行。运行时不保存原文、授权信息或执行进度，也不持有话题库。

### 3.1 查询归属与接收交互

使魔的两个方法都在给定的 Workspace 内工作。可以先看[甲乙两轮的调用示例](#71-甲先进入乙先写回)。

| 调用 | 本轮提供的材料 | 返回与影响 |
|---|---|---|
| `lookup` 查询归属 | `interaction_id` | 返回具体 `topic_id`，确无归属时返回 `None`。不建题、不登记归属 |
| `receive`，原文还未到达 | `requested_topic_id`、`interaction_id`，可带建题用的初始摘要 | 返回具体 `topic_id`。新确定的归属留待写回，时间线不增加轮次 |
| `receive`，已有封口原文 | `requested_topic_id`、`Interaction`，标识只取自后者 | 写成或核实已经写成后返回 `InteractionReceipt`，其中包含实际话题、位置、首次接收时间与本次是否新增 |

两种接收方式都只给出一次交互标识。新开时标题留空，摘要最多取用户请求的前 500 个字符。提前进入时可提供这段节选，整轮首次到达时由使魔从第一条用户消息提取，没有就留空。写回已有话题时不重设元信息。摘要不算一轮原文，也不支持交付部分事件。

### 3.2 先认出这一轮，再执行话题选择

1. `receive` 先检查目标写法，只接受 `NEW_TOPIC` 或规范的话题标识。空白或格式错误沿用现有的 `ResourceNotFoundError`，重交也一样。
2. 与 `lookup` 共用同一条查询路径。先查待写回归属，未命中再由 `TopicStore.lookup` 查已写成的记录。两处都没有才算未知。跨 Workspace 时拒绝且不透露话题与位置，存储无法核实时传出错误。
3. 已知归属就沿用。即使这次要求新开或指定了另一个格式合法的 B，也不去核对 B 是否存在。只有未知时才核对续接目标或调用 `create`，成功后立即登记归属。已经写成的交互不重新登记。
4. 没有原文就返回话题标识。有原文就向确定的话题调用 `append`，由库核对封口内容并给出首次记录和本次是否新增。即使第一次见到的就是整轮，也先登记再追加，追加中断后仍知道本轮属于哪里。

调用方无须先查再确认。沿用使魔和话题库在同一事件循环内连续执行的方式，从核对归属到登记、追加与释放之间不插入等待点。同一轮并发到达时，后一次能看到前一次确定的归属，只有一次能新增原文。

[Controller 与 Plugin](../ideas/topic-system.md#41-同一轮只确定一次归属) 将来可按各自能观察到的时机使用这两种输入。Controller 在请求获准后、Actor 执行前让本轮进入话题。Plugin 可以在轮内首次获准操作时进入，也可以等整轮回流时一次写回，无须补发开始信号。即使此时已看到整轮，参与路由的本轮新材料仍限于用户消息。

## 4. 重启后以写成的原文为准

**保留已写成交互的跨重启去重，取消建题操作的跨重启幂等性保证。** 话题 A 的建立记录只能证明 A 存在。重启后要认定交互 I 属于 A，必须能在 A 的时间线上找到 I。

| 再次收到 I 时 | 处理结果 |
|---|---|
| 本次运行中已登记 I 属于 A，追加曾失败或结果不明 | 保留归属，沿用 A 核对并写回。即使再次要求新开，也不另建话题 |
| 重启前建好了 A，核实 I 尚未写成 | 待写回归属已丢失。明确指定 A 仍可续接，再次要求 `NEW_TOPIC` 可以新建 B。保留 A 及其已有内容 |
| I 已写入 A，重启后重交或回执丢失 | 在建题前认出 I。内容一致就返回首次话题、位置与接收时间，`appended=False`。内容不同则报告冲突。两者都不新建话题或重复追加 |

允许中断后留下空话题，也接受 A 已被其他交互续接时，后续工作可能分落在 A 和 B。无需持久化待写回归属、补偿删除或另设建题去重记录。即使没有收到回执，也要先核实原文是否写成。存储故障不能当作从未接收。

### 临时归属何时释放

- **写回成功。** 使魔取得首次写成或核实重交的结果后，让 `TopicRuntime` 只释放当前 Workspace 的这一轮。追加失败或结果不明时保留归属，不能在 `finally` 中无条件清除。
- **明确放弃交付。** 取消或失败时，已有的部分输出仍可按实际结局封口后交回。明确不再交付的一轮由 `TopicRuntime.release` 提前释放，与写回成功后的释放是同一项操作，保留话题及已接纳的写入。本次不为放弃增加使魔方法，无原文的 `receive` 始终表示进入话题。宿主如何通知放弃留到接入时设计，届时由调用方保证这一轮没有在途写回。
- **实例停止。** [PatchouliSystem](../../src/hivememory/patchouli/system.py) 在撤下公开路由后、关闭书库前清空已装配的话题运行时中的待写回归属。同一实例再次启动也只从时间线认出已写成交互。`MemoryLibrary` 不管理这份临时状态。

## 5. 交付边界

[现有整轮接收入口](../contracts/subsystem-contracts.md#37-接收一轮交互)仍由公开 API 校验系统操作身份，经[局部总线](../../src/hivememory/patchouli/contracts/local_routes.py)调用同一个使魔。保留这条调用链的整轮参数与明确的 `InteractionReceipt` 返回类型。提前进入、查询与放弃在话题业务内部验证，不为验收新增路由。**公开路由的扩展留到宿主接入时设计。**

本次不改 Controller、Gateway、Import Bus、MCP 或 Workspace 的调用流程。话题池、无明确请求时的路由策略、流式接收、空话题清理、命名、交互提交队列和三级记忆均不纳入。

## 6. 实施与验收（一个阶段）

**一次交付从确认归属到原文写成的完整行为。** 拆开建题与追加时，同步调整使魔、运行时的装配与清理、整轮接收链路及测试。只启用话题业务即可验证以下四个场景。全部通过后自审、提交并交由 owner 验收。

| 验收场景 | 可观察的结果 | 主要验证位置 |
|---|---|---|
| 独立建题与提前进入 | 无交互也能建题。未知交互查询无副作用，提前进入后能查到 A，经运行时的 `release` 放弃后查不到本轮，A 仍在且为零轮。目标不存在、跨 Workspace 或无法核实时不新增归属或话题 | [话题库](../../tests/unit/memory_library/topics/test_store.py)与[使魔](../../tests/unit/patchouli/services/test_topics.py)分别验证存储和业务判断，放弃在使魔测试中直接调用运行时 |
| 多轮共用话题 | 甲先进入 A，乙后进入却先写回。乙占第 1 轮，查询甲仍返回 A。甲交回时即使指定 B，也写入 A 的第 2 轮。同一轮并发交付只追加一次，内容不同报冲突 | 使魔使用真实运行时与话题库验证顺序，库验证内容冲突 |
| 首次追加中断 | 经整轮入口新开 A 后、写入 I 前中断。分别在同一次运行内和同一实例停止再启动后，以 `NEW_TOPIC` 重交。前者仍写入 A，后者核实 I 未写成后新开 B，保留 A。两种情况下 I 最终都只写成一份 | [Patchouli 集成测试](../../tests/integration/patchouli/test_topics.py)通过已有公开入口检验装配、临时归属和停止清理 |
| 写成后重交 | 分别在原文已落盘但索引未更新、回执丢失后重启重交。返回首次话题、位置与接收时间，`appended=False`，不多建话题或追加原文 | 拆分现有中断重交集成用例，保留索引恢复与公开回执的核对 |

同步调整[文件存储测试](../../tests/unit/memory_library/topics/test_file_storage.py)与库测试的建题方式。业务用例使用 `create` 返回的标识，需要指定文件标识的介质用例在存储端口准备记录。移除依赖派生标识、重复建题或重启后复用空话题的断言。核对整轮入口的授权、目标格式和静态类型，保留关闭话题业务时的装配验证。

**回退与收尾。** 本阶段可整体回退，已写成的话题和交互沿用原文件与索引，无须迁移。回退后只具备原来的整轮接收能力，未写成的临时归属不保留。验收后按最终实现更新 Patchouli 的归属与启停说明、话题库的建题及查重语义、整轮接收契约的重交边界，以及[错误模型](../contracts/error-model.md)中话题冲突的原因，再按 Plans 规则收尾。

## 7. 代码示例

以下片段沿用现有类型，省略导入和未改动的方法。示例展示第 2 至 5 节的协作关系，局部方法名与写法可在实施时调整。

### 7.1 甲先进入，乙先写回

在使魔边界用[现有构造器](../../tests/helpers/topics.py)准备封口原文。甲在执行前进入 A，乙直到整轮回流才出现。调用方无须预先查询，也不用为乙补发一次进入请求。

```python
async def example(familiar: TopicFamiliar, workspace: WorkspaceIdentity) -> None:
    topic_id = await familiar.receive(
        belong_to=workspace, requested_topic_id=NEW_TOPIC,
        interaction_id="a", summary="跑一组新评测",
    )
    first = await familiar.receive(
        belong_to=workspace, requested_topic_id=topic_id,
        interaction=make_interaction("b", "补测显存占用", session_id="session-2"),
    )
    assert (first.topic_id, first.position) == (topic_id, 1)
    assert familiar.lookup(belong_to=workspace, interaction_id="a") == topic_id

    # 甲交回时即使再次要求新开，也沿用先前确定的 A。
    turn = make_interaction("a", "跑一组新评测")
    second = await familiar.receive(
        belong_to=workspace, requested_topic_id=NEW_TOPIC, interaction=turn,
    )
    assert (second.topic_id, second.position) == (topic_id, 2)
    assert familiar.lookup(belong_to=workspace, interaction_id="a") == topic_id
```

两次查询得到同一答案。第一次由运行时回答，第二次由话题库回答。

### 7.2 话题库独立建题

以下是 `TopicStore` 的方法。将现有 `append` 中的目标校验提取为 `require_topic`，使提前续接也能使用。保留 `_received` 和 `_place`，由前者检查重交内容，后者分配位置与时间。

```python
def create(self, workspace: WorkspaceIdentity, *, summary: str = "") -> Topic:
    topic = Topic(
        topic_id=str(uuid4()),
        workspace_identity=workspace,
        created_at=self._clock(),
        topic_summary=summary,
    )
    if not self._storage.insert_topic(topic):
        raise StorageWriteError(details={"resource": "topic", "operation": "create"})
    return topic

def require_topic(self, workspace: WorkspaceIdentity, topic_id: str) -> Topic:
    topic = self._storage.read_topic(topic_id)
    if topic is None:
        raise ResourceNotFoundError(details={"resource": "topic", "topic_id": topic_id})
    _require_owner(topic, workspace)
    return topic

def append(
    self, workspace: WorkspaceIdentity, topic_id: str, interaction: Interaction
) -> tuple[TopicInteraction, bool]:
    received = self._received(workspace, interaction)
    if received is not None:
        return received, False
    self.require_topic(workspace, topic_id)
    return self._place(topic_id, interaction), True
```

### 7.3 运行时只保管待写回归属

以全局唯一的交互标识查找，取用和释放时都核对 Workspace。使魔只在确认归属未知并成功建题或续接后调用 `remember`。

```python
class TopicRuntime:
    def __init__(self) -> None:
        self._pending: dict[str, tuple[WorkspaceIdentity, str]] = {}

    def lookup(self, workspace: WorkspaceIdentity, interaction_id: str) -> str | None:
        pending = self._pending.get(interaction_id)
        if pending is None:
            return None
        owner, topic_id = pending
        if owner != workspace:
            raise WorkspaceMismatchError(details={"resource": "topic"})
        return topic_id

    def remember(self, workspace: WorkspaceIdentity, interaction_id: str, topic_id: str) -> None:
        self._pending[interaction_id] = (workspace, topic_id)

    def release(self, workspace: WorkspaceIdentity, interaction_id: str) -> None:
        if self.lookup(workspace, interaction_id) is not None:
            del self._pending[interaction_id]

    def clear(self) -> None:
        self._pending.clear()
```

### 7.4 使魔执行同一条接收路径

`@overload` 说明调用方分别能取得什么。两种输入共用一个方法体。留意 `remember` 在 `append` 之前，`release` 在它成功返回之后。明确放弃时直接调用运行时的 `release`，使魔没有对应的方法。

```python
class TopicFamiliar:
    def __init__(self, store: TopicStore, runtime: TopicRuntime) -> None:
        self._store = store
        self._runtime = runtime

    def lookup(self, *, belong_to: WorkspaceIdentity, interaction_id: str) -> str | None:
        pending = self._runtime.lookup(belong_to, interaction_id)
        if pending is not None:
            return pending
        record = self._store.lookup(belong_to, interaction_id)
        return record.topic_id if record is not None else None

    @overload
    async def receive(
        self, *, belong_to: WorkspaceIdentity, requested_topic_id: str,
        interaction_id: str, summary: str = "",
    ) -> str: ...

    @overload
    async def receive(
        self, *, belong_to: WorkspaceIdentity, requested_topic_id: str,
        interaction: Interaction,
    ) -> InteractionReceipt: ...

    async def receive(
        self, *, belong_to: WorkspaceIdentity, requested_topic_id: str,
        interaction_id: str | None = None, summary: str = "",
        interaction: Interaction | None = None,
    ) -> str | InteractionReceipt:
        if requested_topic_id != NEW_TOPIC and not is_topic_id(requested_topic_id):
            raise ResourceNotFoundError(
                details={"resource": "topic", "topic_id": requested_topic_id}
            )
        if interaction is not None:
            if interaction_id is not None or summary:
                raise TypeError("封口交互已包含标识与原文")
            interaction_id = interaction.interaction_id
        if not interaction_id:
            raise ValueError("缺少交互标识")

        topic_id = self.lookup(belong_to=belong_to, interaction_id=interaction_id)
        if topic_id is None:
            if requested_topic_id == NEW_TOPIC:
                text = _initial_request(interaction) if interaction is not None else summary
                topic = self._store.create(belong_to, summary=text[:_SUMMARY_MAX_CHARS])
            else:
                topic = self._store.require_topic(belong_to, requested_topic_id)
            topic_id = topic.topic_id
            self._runtime.remember(belong_to, interaction_id, topic_id)

        if interaction is None:
            return topic_id

        record, appended = self._store.append(belong_to, topic_id, interaction)
        self._runtime.release(belong_to, interaction_id)
        return InteractionReceipt(
            interaction_id=record.interaction.interaction_id,
            topic_id=record.topic_id,
            position=record.position,
            received_at=record.received_at,
            appended=appended,
        )
```

### 7.5 装配与停止

在 `PatchouliRuntime.__init__` 中先声明 `self.topic_runtime: TopicRuntime | None = None`，仍由 `config.topics.enabled` 决定是否调用下列方法。

[局部总线](../../src/hivememory/components/bus/async_bus.py)按注册函数的实际签名检查入参。`@overload` 只供静态检查，直接注册上面的方法体也会放行仅带标识的调用。这里用一个只接收整轮的局部处理函数保持原契约，所有归属判断仍由使魔执行。

```python
def _assemble_topics(self) -> tuple[RouteBinding, ...]:
    self.topic_runtime = TopicRuntime()
    familiar = TopicFamiliar(self.memory_library.add_topics(), self.topic_runtime)

    async def receive_sealed(
        *, belong_to: WorkspaceIdentity, requested_topic_id: str, interaction: Interaction
    ) -> InteractionReceipt:
        return await familiar.receive(
            belong_to=belong_to, requested_topic_id=requested_topic_id, interaction=interaction
        )

    self.local_bus.register(PatchouliLocalRoutes.TOPIC_RECEIVE, receive_sealed)
    api = TopicPublicApi(self.local_bus)
    return (RouteBinding.of(PatchouliRoutes.TOPIC_RECEIVE, api.receive_interaction),)
```

在 `PatchouliSystem.stop` 中保留原有的路由撤销和书库关闭顺序，只在两者之间清空临时归属。

```python
async def stop(self) -> None:
    self._started = False
    while self._mounted_routes:
        self._global_bus.unregister(self._mounted_routes.pop())
    if self._runtime.topic_runtime is not None:
        self._runtime.topic_runtime.clear()
    await self._runtime.memory_library.close()
```
