---
title: 交互归属的统一确认与写回
status: active
owner: patchouli
scope: interaction-topic-assignment
code_paths:
  - src/hivememory/core/constants.py
  - src/hivememory/memory_library/library.py
  - src/hivememory/memory_library/topics/__init__.py
  - src/hivememory/memory_library/topics/store.py
  - src/hivememory/memory_library/topics/models.py
  - src/hivememory/memory_library/topics/file_storage.py
  - src/hivememory/memory_library/topics/index.py
  - src/hivememory/memory_library/topics/records.py
  - src/hivememory/patchouli/services/topics.py
  - src/hivememory/patchouli/runtime.py
  - src/hivememory/patchouli/system.py
  - src/hivememory/patchouli/application/topics.py
  - src/hivememory/patchouli/contracts/interaction_submission.py
  - src/hivememory/patchouli/contracts/local_routes.py
related_docs:
  - docs/ideas/topic-system.md
  - docs/ideas/patchouli-minimal-architecture.md
  - docs/architecture/decisions/0004-memory-library-custody-criteria-and-independence-contract.md
  - docs/architecture/decisions/0005-resource-identity-and-lifecycle.md
  - docs/architecture/decisions/0006-resource-ownership-and-workspace.md
  - docs/architecture/decisions/0008-resource-access-and-authorization.md
  - docs/architecture/decisions/0011-native-and-external-integration.md
  - docs/architecture/decisions/0013-sessions-interactions-and-topics.md
  - docs/governance/design/component-design.md
  - docs/governance/reliability/idempotency-and-retry.md
  - docs/contracts/subsystem-contracts.md
updates:
  - docs/patchouli/README.md
  - docs/patchouli/memory-library.md
  - docs/architecture/data-model.md
  - docs/architecture/decisions/0004-memory-library-custody-criteria-and-independence-contract.md
  - docs/architecture/decisions/0005-resource-identity-and-lifecycle.md
  - docs/architecture/decisions/0013-sessions-interactions-and-topics.md
  - docs/governance/reliability/idempotency-and-retry.md
  - docs/contracts/subsystem-contracts.md
  - docs/contracts/error-model.md
  - docs/plans/README.md
  - docs/ROADMAP.md
  - docs/archive/plans/README.md
last_reviewed: 2026-12-27
---

# 交互归属的统一确认与写回

## 1. 交互归属是话题时间线的一部分

甲开始跑评测，执行前就要知道往哪个话题写实验条件。乙在另一个会话补测显存，先交回了整轮原文。此时能否同时回答“甲属于 A”和“A 只有乙这一轮”？若乙来自一批已封口的历史交互，每轮能否直接追加？

[当前实现](../patchouli/memory-library.md#16-话题库每个话题一份完整的原文)能在写成后按交互标识读回整轮。原文到达前，库里还没有甲和 A 的关系。若由使魔另记这层关系，单用话题库追加就可能绕过先前的决定。**由话题库统一管理归属与写成顺序。** 来源方决定交互何时开始、怎样结束和是否交付。话题系统只根据实际收到的登记和原文改变状态。

**话题时间线描述哪些交互归入这个话题，以及其中已经写成的交互按什么顺序排列。** 全库按 `interaction_id` 至多找到一个 `topic_id`，每个话题单独从 1 连续编号。知道甲的归属不代表已经收到甲的原文。

| 已发生的事 | 甲的归属 | 甲的原文 | A 上已经写成的原文 |
|---|---|---|---|
| 单独建立 A | 无 | 无 | 空 |
| 登记甲归入 A | A | 无 | 空 |
| 乙直接追加到 A | A | 无 | 乙 1 |
| 甲交回，仍要求新开 | A | 甲 2 | 乙 1、甲 2 |
| 同样的甲再次交回 | A | 甲 2 | 乙 1、甲 2 |

- [话题与交互各有身份](../architecture/decisions/0005-resource-identity-and-lifecycle.md)。`Topic` 只记录话题自身。建题不要求有首轮，建立时间、摘要和话题标识都不能证明谁写入过。
- [写成的位置](../architecture/decisions/0013-sessions-interactions-and-topics.md)只由追加顺序确定。提前登记不占位。写成后，`TopicInteraction` 中的原文、话题、位置和首次接收时间一同保留。重交不重排。
- `TopicStore` 在开馆期间暂存提前登记或追加结果未明的 `interaction_id → topic_id`。Workspace 归属沿用话题上的唯一记录。写成后依据原文及其可重建的索引回答。没有第二份已写成归属表，库内也不保存原文缓存、执行进度或授权结果。符合[书库独立运行的边界](../architecture/decisions/0004-memory-library-custody-criteria-and-independence-contract.md)。

时间线在本次是 `TopicStore` 管理的一组关系，不另设组件。[话题 Idea](../ideas/topic-system.md#73-用一轮交互检验组件边界)曾把临时归属交给运行时保管、使魔释放。本次由库接管，无需 `TopicRuntime`、单独的释放操作或交互起止信号。

## 2. 一个具体的 TopicStore

### 2.1 话题库的读写接口

话题库独立管理话题和时间线。使魔使用其中两项写操作，库内用同一组读写能力完成登记、追加和重交。合并文件存储实现保持以下分工。

| 管理对象 | TopicStore 方法 | 调用结果 | 本期 |
|---|---|---|---|
| 话题 | `create_topic` | 独立建立空话题，返回 `Topic`。不需要交互标识 | 交付 |
| 话题 | `get_topic` | 按话题标识取 `Topic`，区分不存在与不属于本 Workspace | 交付 |
| 交互归属 | `register_interaction` | 提前登记，返回实际话题标识。未写成前不分配位置 | 交付 |
| 交互归属 | `topic_of` | 查询已登记或已写成的归属，未知返回 `None`，不读交互正文 | 交付 |
| 时间线原文 | `append_interaction` | 一次追加封口交互，返回 `(TopicInteraction, 是否新增)` | 交付 |
| 时间线原文 | `get_interaction` | 按交互标识取已写成的单轮，尚无原文返回 `None` | 交付 |
| 时间线原文 | `get_interactions` | 按话题和位置范围有序读取多轮 | 后续随范围读取需求实施，本期不加占位方法 |

[当前使魔](../../src/hivememory/patchouli/services/topics.py)已有 `receive`。本期沿用它的签名，按已定签名补入内部的 `determine_topic`。提前确认调用 `register_interaction`，整轮接收直接调用 `append_interaction`。查询、建题与读回均可脱离使魔使用。

用[现有构造器](../../tests/helpers/topics.py)在空库中推演。`ws` 与 `other_ws` 是不同的 Workspace，`TOPIC_B` 格式合法但尚未建立。

```python
def example(root, ws, other_ws):
    store = TopicStore(root)
    store.open()
    try:
        topic = store.create_topic(ws, summary="跑评测")
        a = topic.topic_id
        assert store.get_topic(ws, a) == topic
        assert store.topic_of(ws, "a") is None
        assert store.get_interaction(ws, "a") is None

        assert store.register_interaction(ws, "a", a) == a
        assert store.topic_of(ws, "a") == a
        assert store.get_interaction(ws, "a") is None
        assert store.register_interaction(ws, "a", TOPIC_B) == a
        with pytest.raises(WorkspaceMismatchError):
            store.topic_of(other_ws, "a")

        # 乙直接交回整轮。甲的登记不占位置。
        b = make_interaction("b", "补测显存", session_id="session-2")
        first, added = store.append_interaction(ws, b, a)
        assert added and (first.topic_id, first.position) == (a, 1)
        assert store.topic_of(ws, "b") == a
        assert store.get_interaction(ws, "b") == first

        turn = make_interaction("a", "跑评测")
        second, added = store.append_interaction(ws, turn, NEW_TOPIC)
        assert added and (second.topic_id, second.position) == (a, 2)
        assert store.get_interaction(ws, "a") == second
        assert store.topic_of(ws, "a") == a
        assert store.append_interaction(ws, turn, TOPIC_B) == (second, False)
        assert store.register_interaction(ws, "a", NEW_TOPIC) == a
        with pytest.raises(WorkspaceMismatchError):
            store.get_interaction(other_ws, "a")
    finally:
        store.close()
```

这里用查询分别观察归属和原文。写入方直接登记或追加即可。移除提前登记，整轮直写和重交仍可独立工作。移除追加，空题建立、登记和查询仍能独立完成。

### 2.2 合并存储实现

[当前的 TopicStore](../../src/hivememory/memory_library/topics/store.py) 查重、取题和分配位置，[FileTopicStorage](../../src/hivememory/memory_library/topics/file_storage.py) 再次查重、核对位置、定位文件尾。取题时已读到末位和偏移，经过端口只留下了 `Topic`。让两个对象都独立判断追加，还会让同一个交互经历两遍检查。

**将这条写入链合到 `topics/store.py` 的 `TopicStore`。** 移除话题库的 `TopicStoragePort` 和 `FileTopicStorage`。文件读取、目录锁、开闭、恢复与停用逻辑随之迁入库内。更换存储介质时要调整这个具体库。此次取舍限于话题库，图纸库不随之改造。

| 数据 | 由谁使用和维护 |
|---|---|
| `<topic_id>.jsonl` | `TopicStore` 独占目录。首行是 `Topic`，后续每行是一条 `TopicInteraction`。[records.py](../../src/hivememory/memory_library/topics/records.py) 沿用现有编解码与格式版本 |
| `index.db` | [TopicIndex](../../src/hivememory/memory_library/topics/index.py) 保留 SQLite 查询、事务和可重建索引。话题行含归属、末位、文件末端。交互行含话题、位置、首次接收时间、原文偏移与长度 |
| `_pending` | `TopicStore` 在开馆期间持有的临时登记表。它与补读文件期间 SQLite 用来核对冲突的临时表分别服务于归属登记和索引恢复 |

[MemoryLibrary](../../src/hivememory/memory_library/library.py) 直接构造库。配置、装配时机和统一开闭馆的职责保持不变。下文代码为候选写法，省略导入和明确沿用的代码。需要保留的是数据由谁管理、调用结果及其可验证的组合关系。

```python
# MemoryLibrary
def add_topics(self) -> TopicStore:
    if self._topics is not None or self._opened:
        raise RuntimeError("话题库只能在开馆之前添加一次")
    self._topics = TopicStore(self._config.topics.root_dir)
    return self._topics
```

构造函数接收目录和现有的可注入时钟，初始化空的 `_pending: dict[str, str]` 及文件库已有的运行时状态，不访问目录。`open` 取得目录锁，打开并核对索引，必要时从原文补读或重建。启动失败与正常关闭均走第 5 节的闭馆路径。

## 3. 库内怎样复用读写结果

### 3.1 建题与取题

独立建题、取题和提前登记只需要 `Topic`。立即追加还需要刚刚取得的末位和偏移。`_create_entry` 和 `_read_entry` 各自只实现一次物理读写，建题与取题的公开方法只交付话题本身。`TopicRow` 不进入 `Topic`，也不交给使魔。

```python
def create_topic(self, workspace: WorkspaceIdentity, *, summary: str = "") -> Topic:
    index = self._ready_index()
    topic, _ = self._create_entry(index, workspace, summary)
    return topic

def get_topic(self, workspace: WorkspaceIdentity, topic_id: str) -> Topic:
    index = self._ready_index()
    topic, _ = self._read_entry(index, workspace, topic_id)
    return topic

def _create_entry(self, index: TopicIndex, workspace, summary) -> tuple[Topic, TopicRow]:
    topic = Topic(
        topic_id=str(uuid4()), workspace_identity=workspace,
        created_at=self._clock(), topic_summary=summary,
    )
    end = self._write(index, topic)
    return topic, TopicRow(workspace, 0, end)

def _read_entry(self, index: TopicIndex, workspace, topic_id) -> tuple[Topic, TopicRow]:
    self._require_usable(topic_id)
    with _reading("read"):
        row = index.topic(topic_id)
        if row is None:
            raise ResourceNotFoundError(details={"resource": "topic"})
        topic = self._load_topic(topic_id, row)
    _require_owner(topic, workspace)
    return topic, row
```

- 建题成功时已知末位为 0，首行实际写入的字节数就是文件末端。新文件独占创建，遇到同名文件不得覆盖或接管。移除 `append_to_new_topic`、UUIDv5 派生、重复建题和 `initial_metadata_differs` 分支。既有话题沿用原标识。
- 取题时，`_load_topic` 核对首行与索引是否一致。`_require_owner` 核对[实际话题与本次 Workspace](../architecture/decisions/0006-resource-ownership-and-workspace.md)，不符时报 `WorkspaceMismatchError`，不透露实际话题与位置。只保留一种严格取题语义。

### 3.2 查归属与读单轮

先恢复未确认的写入，再查交互索引。若上次原文已经写成而索引提交失败，先查临时登记会遮住已经写成的事实。`_locate` 对已写成的交互核对实际话题，保留这一行的偏移与长度。查归属用到话题标识为止，读单轮才继续读取正文。

```python
def _locate(self, workspace, interaction_id) -> InteractionRow | None:
    index = self._ready_index()
    with _reading("read"):
        saved = index.interaction(interaction_id)
    if saved is None:
        if interaction_id in self._unplaced:
            self._require_usable(self._unplaced[interaction_id])
        return None

    self.get_topic(workspace, saved.topic_id)
    self._pending.pop(interaction_id, None)
    return saved

def topic_of(self, workspace: WorkspaceIdentity, interaction_id: str) -> str | None:
    saved = self._locate(workspace, interaction_id)
    if saved is not None:
        return saved.topic_id
    pending = self._pending.get(interaction_id)
    if pending is None:
        return None
    return self.get_topic(workspace, pending).topic_id

def get_interaction(
    self, workspace: WorkspaceIdentity, interaction_id: str,
) -> TopicInteraction | None:
    saved = self._locate(workspace, interaction_id)
    if saved is None:
        return None
    with _reading("read"):
        return self._load_interaction(saved)
```

两项查询都不能建题、登记或追加。仅有登记、尚未写回时，`topic_of` 取实际话题核对 Workspace，`get_interaction` 直接回答尚无原文，不交付登记信息。停用、无法判明位置或恢复失败均传出存储错误。

恢复可能由另一轮触发。甲已写完原文却未确认索引，乙的到来把甲补进索引后，甲的临时登记即使还在也不再参与判断。下次定位甲并核对 Workspace 后清除它，若一直没有再访问则随闭馆清空。无需扫描登记表或为清理再查索引。

### 3.3 提前登记与完整追加

登记用 `topic_of`，追加用 `get_interaction`。前者只需知道归属，后者必须核对封口内容。两条路都先认已有事实，只有没有归属时才使用本次选择。

```python
def register_interaction(
    self, workspace: WorkspaceIdentity, interaction_id: str,
    target: str, summary: str = "",
) -> str:
    if not interaction_id:
        raise ValueError("缺少交互标识")
    known = self.topic_of(workspace, interaction_id)
    if known is not None:
        return known

    if target == NEW_TOPIC:
        topic = self.create_topic(workspace, summary=summary)
    else:
        topic = self.get_topic(workspace, target)
    self._pending[interaction_id] = topic.topic_id
    return topic.topic_id

def append_interaction(
    self, workspace: WorkspaceIdentity, interaction: Interaction,
    target: str, summary: str = "",
) -> tuple[TopicInteraction, bool]:
    key = interaction.interaction_id
    existing = self.get_interaction(workspace, key)
    if existing is not None:
        if existing.interaction != interaction:
            raise TopicConflictError(
                details={"reason": "interaction_differs", "interaction_id": key}
            )
        return existing, False

    # get_interaction 已取得可用索引，同步写回期间没有闭馆点。
    index = cast(TopicIndex, self._index)
    actual = self._pending.get(key, target)
    if actual == NEW_TOPIC:
        topic, tail = self._create_entry(index, workspace, summary)
    else:
        topic, tail = self._read_entry(index, workspace, actual)

    record = TopicInteraction(
        topic_id=topic.topic_id, position=tail.last_position + 1,
        received_at=self._clock(), interaction=interaction,
    )
    try:
        self._write(index, record, tail)
    except (StorageReadError, StorageWriteError):
        self._pending[key] = topic.topic_id
        raise
    self._pending.pop(key, None)
    return record, True
```

登记直接组合 `topic_of`、`create_topic` 和 `get_topic`。追加查不到原文时，已完成恢复和定位，可直接接住同一份建题或取题结果中的 `tail`。先调 `get_topic` 再单查末位会白读一次索引。先调 `topic_of` 再调 `get_interaction` 则会把同一轮定位两次。若实际话题是 A，两条路径都不访问候选 B。

重交沿用整个 `Interaction` 的值比较，包括事件、参与者、附件、结局和来源时间。只补上原来未知的结束时间也会冲突。相同内容返回首次记录，不重新分配时间或位置。

这沿用[现有模型](../../src/hivememory/core/models/immutable.py)的一个局限。工具参数里的 `True` 改成 `1`，Python 容器仍可能判为相等。本次不改变值相等的定义，也不承诺逐个区分 JSON 类型。

直写成功的整轮从未进入登记表。若确定了目标、随后追加发生存储故障，保留该目标并传播错误。建题本身未获确认、话题不存在或跨 Workspace 拒绝，都不会新增登记。输入或编码被拒绝时保留原有登记，不补登记，已经建好的空话题仍在。

### 3.4 一行原文怎样写成

两种记录共用同一套编码、原文写入和索引提交逻辑。`_write` 返回本行实际字节数，建题时正好也是新文件长度。交互追加时用同一次取得的 `tail` 分配位置、核对文件尾和记录字节偏移。

```python
def _write(
    self, index: TopicIndex, record: Topic | TopicInteraction, tail: TopicRow | None = None,
) -> int:
    line = encode_record(record)
    key = record.topic_id
    if tail is not None:
        self._verify_end(index, key, tail)

    with self._confirming(key) as step:
        with open(self._path(key), "xb" if tail is None else "r+b", buffering=0) as file:
            if tail is not None:
                file.seek(tail.indexed_offset)
            write_line(file, line)
            step("sync")
            os.fsync(file.fileno())
        if tail is None:
            _sync_directory(self._root)

        step("index")
        with index.transaction():
            if isinstance(record, Topic):
                index.add_topic(record, len(line))
            else:
                assert tail is not None
                index.add_interaction(record, tail.indexed_offset, len(line))
    return len(line)

def _verify_end(self, index: TopicIndex, topic_id, tail):
    with _reading("read"):
        if self._file_size(topic_id) != tail.indexed_offset:
            self._reconcile([topic_id])
            self._require_usable(topic_id)
            raise StorageReadError(
                details={"resource": "topic", "topic_id": topic_id, "reason": "file_changed"}
            )
        if topic_id not in self._appendable:
            if tail.last_position:
                last = index.interaction_at(topic_id, tail.last_position)
                assert last is not None
                self._load_interaction(last)
            self._appendable.add(topic_id)
```

`_confirming` 沿用现有写入、同步、索引三个阶段的故障报告。原文先同步落盘，再提交索引，直到两步都完成才确认成功。文件末端与索引不符时先核实变化，本次不得拿旧位置继续写。空话题的末行就是刚写过或读过的首行，已有原文的话题在本次开馆首次追加前仍要核对上一次的末行。

**为什么不再查重。** 目录由本库独占，唯一的交互写入入口是 `append_interaction`。`get_interaction` 定位之后，到本次同步写入完成前没有等待点和其他写者。[查重结果仍然有效](../governance/design/component-design.md)，`_write` 不再重复查询。保留索引的交互主键与话题内位置唯一约束。索引提交晚于原文，不能靠提交时的约束替代写入前的判断。若以后引入交错写入，须重新核对[并发前提](../governance/reliability/idempotency-and-retry.md)。

### 3.5 跟着甲乙两轮走一遍

回到第 2 节的空库。下文省略库内传递的索引参数。设 A 的首行长 `h` 字节，乙的交互行长 `b` 字节，均含换行符。

```text
独立建题 create_topic(ws, summary="跑评测")
    _create_entry → _write(Topic) → 得到 A、末位 0、末端 h。此时没有交互归属。

甲 register_interaction(ws, "a", A)
    topic_of → _locate 未命中 → 无登记 → get_topic(A) → 登记 a → A。
    若直接要求新开，未命中后改走 create_topic，不回读刚写的首行。

甲 topic_of(ws, "a") 与 get_interaction(ws, "a")
    前者定位未命中，按登记取 A 核对归属，返回 A。
    后者定位未命中，返回 None。两者都不读交互正文。

乙 append_interaction(ws, 乙, A)
    get_interaction → _locate 未命中 → 无登记 → _read_entry(A) 得到末位 0、末端 h。
    _write(乙, tail) → 在 h 写位置 1，索引末端变为 h + b。

甲 append_interaction(ws, 甲, NEW_TOPIC)
    get_interaction → _locate 未命中 → 登记命中 A → _read_entry(A)。
    得到末位 1、末端 h + b。_write(甲, tail) → 在 h + b 写位置 2，清除甲的登记。

甲 append_interaction(ws, 甲, B)
    get_interaction → _locate 命中 A 的位置 2 → get_topic(A) → 在 h + b 读甲。
    内容相同返回首次记录，否则报冲突。若只问 topic_of，核对 A 后即可返回。
```

登记与写回之间乙已经写入，甲必须取得新的末位。同一次写回中，分配位置和写文件共用刚取得的 `tail`。

## 4. 使魔和各个调用方

### 4.1 提前确认与整轮接收

[TopicFamiliar](../../src/hivememory/patchouli/services/topics.py) 校验选择的写法、取建题摘要、交付实际话题或回执。使魔把校验过的具体标识或 `NEW_TOPIC` 与建题摘要交给库。只有确认归属未知后，库才执行该选择。候选做法是把保留值的唯一定义放到 [core.constants](../../src/hivememory/core/constants.py)，由[原契约模块](../../src/hivememory/patchouli/contracts/interaction_submission.py)继续导出相同的字符串。库无需反向导入 Patchouli，公开契约也无需加载存储实现，见[包分层测试](../../tests/unit/architecture/test_package_layers.py)。

```python
def _validate_target(target: str) -> None:
    if target != NEW_TOPIC and not is_topic_id(target):
        raise ResourceNotFoundError(details={"resource": "topic", "topic_id": target})

class TopicFamiliar:
    def __init__(self, store: TopicStore):
        self._store = store

    def determine_topic(
        self, *, belong_to: WorkspaceIdentity, requested_topic_id: str,
        interaction_id: str, summary: str = "",
    ) -> str:
        _validate_target(requested_topic_id)
        return self._store.register_interaction(
            belong_to, interaction_id, requested_topic_id, summary[:_SUMMARY_MAX_CHARS],
        )

    async def receive(
        self, *, belong_to: WorkspaceIdentity, requested_topic_id: str,
        interaction: Interaction,
    ) -> InteractionReceipt:
        _validate_target(requested_topic_id)
        summary = (
            _initial_request(interaction)[:_SUMMARY_MAX_CHARS]
            if requested_topic_id == NEW_TOPIC else ""
        )
        record, added = self._store.append_interaction(
            belong_to, interaction, requested_topic_id, summary,
        )
        return InteractionReceipt(
            interaction_id=record.interaction.interaction_id,
            topic_id=record.topic_id, position=record.position,
            received_at=record.received_at, appended=added,
        )
```

空白或非法目标即使重交也拒绝。格式合法的目标是否存在，由库在实际续接时核对。新题标题留空，摘要取提前提供的请求节选或第一条用户消息的前 500 个字符，没有就留空。重交 `NEW_TOPIC` 时可能再次从入参提取节选，不额外访问存储或重设摘要。交回整轮时只从原文取得交互标识。

### 4.2 Controller、Plugin 和历史导入

下面按[不同来源能观察到的时机](../architecture/decisions/0011-native-and-external-integration.md)推演。在 Patchouli 内部调用使魔代表材料已经到达，宿主接入仍待后续设计。外部调用方不持有使魔或库。

```python
async def arrivals(familiar, ws):
    # Controller 在执行前已知交互标识。主线程与 CALL 子线程沿用返回的 A。
    a = familiar.determine_topic(
        belong_to=ws, requested_topic_id=NEW_TOPIC,
        interaction_id="a", summary="跑评测",
    )

    assert familiar.determine_topic(
        belong_to=ws, requested_topic_id=TOPIC_B, interaction_id="a",
    ) == a

    # Plugin 在轮内第一次获准操作时才需要话题，随后整轮回流。
    b = familiar.determine_topic(
        belong_to=ws, requested_topic_id=a, interaction_id="b",
    )
    assert b == a
    first = await familiar.receive(
        belong_to=ws, requested_topic_id=b,
        interaction=make_interaction("b", "补测显存", session_id="session-2"),
    )
    assert (first.topic_id, first.position) == (a, 1)

    # 甲交回时即使重新要求新开，也不会建立第二个话题。
    second = await familiar.receive(
        belong_to=ws, requested_topic_id=NEW_TOPIC, interaction=make_interaction("a", "跑评测"),
    )
    assert (second.topic_id, second.position) == (a, 2)

    # 指定一个格式合法但不存在的 B，不影响重交。内容变更仍须拒绝。
    replay = await familiar.receive(
        belong_to=ws, requested_topic_id=TOPIC_B, interaction=make_interaction("a", "跑评测"),
    )
    assert replay == replace(second, appended=False)
    with pytest.raises(TopicConflictError):
        await familiar.receive(
            belong_to=ws, requested_topic_id=a, interaction=make_interaction("a", "换个问题"),
        )

    # Plugin 首次带来的就是整轮。没有用户消息也可以按明确的选择建题。
    direct = await familiar.receive(
        belong_to=ws, requested_topic_id=NEW_TOPIC, interaction=make_background_interaction("c"),
    )
    assert direct.topic_id != a and direct.position == 1

    # 历史材料已封口，已知目标。每轮只交一次，不补登记，不倒插位置。
    for key, position in (("old-1", 3), ("old-2", 4)):
        turn = make_interaction(key, session_id="imported")
        receipt = await familiar.receive(belong_to=ws, requested_topic_id=a, interaction=turn)
        assert (receipt.topic_id, receipt.position) == (a, position)
```

这是对同一组能力的调用推演，不引入按来源分支的接口、批量导入器或新的路由策略。提前确认在本次只交付到使魔，尚无宿主调用者。实际有原文的入口一直只调用 `receive`。

### 4.3 独立运行与公开入口

保留[现有装配](../../src/hivememory/patchouli/runtime.py)和[公开契约](../contracts/subsystem-contracts.md#37-接收一轮交互)。启用话题业务后，整轮按以下路径进入同一个使魔。

```python
# PatchouliRuntime
def _assemble_topics(self) -> tuple[RouteBinding, ...]:
    familiar = TopicFamiliar(self.memory_library.add_topics())
    self.local_bus.register(PatchouliLocalRoutes.TOPIC_RECEIVE, familiar.receive)
    api = TopicPublicApi(self.local_bus)
    return (RouteBinding.of(PatchouliRoutes.TOPIC_RECEIVE, api.receive_interaction),)

# TopicPublicApi.receive_interaction
async def receive_interaction(
    self, *, identity_scope: IdentityScope, requested_topic_id: str, interaction: Interaction,
) -> InteractionReceipt:
    _require_system_operation(identity_scope)
    return await self._local_bus.request(
        PatchouliLocalRoutes.TOPIC_RECEIVE,
        belong_to=identity_scope.workspace_identity,
        requested_topic_id=requested_topic_id, interaction=interaction,
    )
```

[公开 API](../../src/hivememory/patchouli/application/topics.py) 核对这一次系统操作的身份。库核对资源属于哪个 Workspace。两者保护的事实不同，见[访问与授权](../architecture/decisions/0008-resource-access-and-authorization.md)。提前登记不新增公开或局部路由。关闭话题业务后不装配话题库、不访问目录、不挂载入口。

## 5. 中断与重交

**同一次开馆内沿用登记或追加存储故障后保留的目标，跨重启只凭写成的原文认定交互归属。** 建好 A 和在 A 写成首轮是两个可分别观察到的事实。

建题本身中断时还没有登记。未写完的首行原样留在目录，不成为话题。首行完整但尚未确认时，恢复后可见一个空话题。两种情况下再次请求 `NEW_TOPIC` 都可另建，不按原标识重写文件。已有话题末尾未完成的交互行仍沿用现有截断恢复。

[MemoryLibrary](../../src/hivememory/memory_library/library.py) 已经负责开闭话题库。[PatchouliSystem](../../src/hivememory/patchouli/system.py) 仍先撤路由再闭馆。登记表由 `TopicStore` 初始化，随闭馆清空。同一系统实例再次启动也从空表开始。

```python
# TopicStore，沿用文件库现有的关闭顺序
def close(self) -> None:
    index, self._index = self._index, None
    lock, self._lock = self._lock, None
    self._pending.clear()
    self._disabled.clear()
    self._unplaced.clear()
    self._unconfirmed.clear()
    self._appendable.clear()
    try:
        if index is not None:
            index.close()
    finally:
        if lock is not None:
            lock.close()
```

有部分输出时来源方可按实际结局封口交回。只登记却从未交回的交互留到闭馆，不生成占位记录，不删除空话题。长期运行时这些登记会累积。本次没有放弃通知、超时回收或补偿删除。

下面复用[集成用例](../../tests/integration/patchouli/test_topics.py)的故障注入与目录检查。实施时把拦截 `write_line` 的位置改到迁入后的 `store` 模块，索引故障仍注入 `TopicIndex.add_interaction`。每个组合使用独立空目录。中断前后都走同一条公开路由，重启分支复用同一实例。

```python
async def retry(root, interrupt, restart):
    bus = GlobalSystemBus()
    system = PatchouliSystem(config=_config(root), global_bus=bus)
    turn = make_interaction("i")

    async def submit():
        return await bus.request(
            PatchouliRoutes.TOPIC_RECEIVE, identity_scope=HERE,
            requested_topic_id=NEW_TOPIC, interaction=turn,
        )

    await system.start()
    try:
        with pytest.MonkeyPatch.context() as patch:
            interrupt(patch)
            with pytest.raises(StorageWriteError):
                await submit()
        [a] = _files(root)
        if restart:
            await system.stop()
            await system.start()
        result = await submit()
        written = interrupt is _fail_index
        assert result.appended == (not written)
        assert (result.topic_id == a) == (written or not restart)
        assert result.position == 1
        assert await submit() == replace(result, appended=False)
        files = _files(root)
        assert a in files and len(files) == (2 if restart and not written else 1)
        assert sum(len(data.splitlines()) - 1 for data in files.values()) == 1
    finally:
        await system.stop()

async def interruptions(tmp_path):
    for fault in (_fail_first_turn, _fail_index):
        for restart in (False, True):
            await retry(tmp_path / f"{fault.__name__}-{restart}", fault, restart)
```

| 中断点 | 不闭馆，再要求新开 | 闭馆重开，再要求新开 |
|---|---|---|
| `_fail_first_turn`，A 已建，原文未写 | 沿用 A，首次写成 | 可新建 B，保留 A。若显式续接 A 仍可写回 A |
| `_fail_index`，原文已落盘，索引未更新 | 先补索引，核对 A 上的原文后返回首次结果 | 开馆恢复，结果相同 |
| 写成后回执丢失 | 同内容返回原位置、原时间与 `appended=False`，内容不同报冲突 | 结果相同，索引丢失时也应能从原文重建 |

恢复仍然失败就传播错误，不能改投或当成从未收到。即使中断后 A 已有其他交互，重启也不能据此推断本轮属于 A。允许这部分工作在重启后分落 A、B。

## 6. 实施与验收（一个阶段）

一次交付 `TopicStore`、书库装配、使魔接入和相关测试。保持话题库可独立使用、整轮公开入口与返回类型不变。不接通宿主、Gateway、Import Bus 或 MCP，不引入范围读取、话题池、命名、流式接收、交互提交队列或三级记忆。按第 2.1 节交付六项可独立调用的操作，保留 `get_interactions` 的范围读取职责。新增的提前确认只到使魔，独立运行仍只挂载整轮接收路由。

### 6.1 沿一次调用核对读取

[当前实现](../../src/hivememory/memory_library/topics/store.py)首次向已有话题追加时，库和文件端各查一次交互。读取话题、分配位置、复查位置与核对文件尾合计四次查询话题索引。下面按新方案推演一次调用。假定已正常开馆，没有待恢复写入。数值只统计读取，不计索引写入，末列的原文只指本轮交互。

| 路径 | 实际取用的数据 | 查本轮索引 | 查话题索引 | 读首行 | 读本轮原文 |
|---|---|---:|---:|---:|---:|
| 独立建题 | `create_topic` → 写首行，不要求交互标识 | 0 | 0 | 0 | 0 |
| 单独取 A | `get_topic` → 核对首行和 Workspace | 0 | 1 | 1 | 0 |
| 查询未知归属 | `topic_of` → 未命中且无登记 | 1 | 0 | 0 | 0 |
| 查询已登记或已写成的归属 | `topic_of` → 核对实际话题 | 1 | 1 | 1 | 0 |
| 单轮未写成，含仅登记 | `get_interaction` → 直接返回 `None` | 1 | 0 | 0 | 0 |
| 读取已写成的单轮 | `get_interaction` → 核对实际话题 → 按偏移读取 | 1 | 1 | 1 | 1 |
| 提前登记，新开 | `topic_of` 未知 → `create_topic` → 登记 | 1 | 0 | 0 | 0 |
| 首次登记，续接 A | `topic_of` 未知 → `get_topic(A)` → 登记 | 1 | 1 | 1 | 0 |
| 已登记 A，再次登记 | `topic_of` 从登记取得 A 并核对 | 1 | 1 | 1 | 0 |
| 已写成后登记 | `topic_of` 从索引取得 A 并核对，不再登记 | 1 | 1 | 1 | 0 |
| 整轮直写，新开 | 未写成 → 新题首行字节数 → 写第 1 轮 | 1 | 0 | 0 | 0 |
| 整轮直写，续接 A | 未写成 → 本次指定的 A → 用同一份末位和偏移写入 | 1 | 1 | 1 | 0 |
| 登记后写回 | 未写成 → 暂存的 A → 取 A 的当前末位追加 | 1 | 1 | 1 | 0 |
| 重交或内容冲突 | `get_interaction` 取得首次记录，直接比较 | 1 | 1 | 1 | 1 |
| 另一 Workspace 重交 | 核对实际话题时拒绝，未读交互正文 | 1 | 1 | 1 | 0 |

`_ready_index` 检查开馆状态与未确认写入。定位后若进入可单独调用的 `get_topic` 或 `create_topic`，只会再次判断这两个内存条件，不会再做一次恢复。一次操作中，交互定位、实际话题的归属核对和本轮原文读取各至多一次。

登记和写回是两次独立操作。期间乙可能已经追加，不能沿用登记时的末位。开馆后的首次末行核对可能另读上一轮，恢复也可能补读文件。实施时在测试中对照索引查询和实际读行核验，不给生产代码加统计，也不为追求次数跳过恢复或完整性核对。

### 6.2 在能作出判断的地方验收

- [话题库](../../tests/unit/memory_library/topics/test_store.py)独立跑第 2 节。核对空题没有首轮、登记只改变归属、追加后两种查询均有结果。加入续接不存在的目标、交叉写回、只登记后重开、不同标识同内容和同标识不同结局。验证跨 Workspace 的取题、查归属、读已写成的原文、登记、续接和重交均被拒绝，不泄漏实际话题或位置，不影响合法交付。索引提交失败后，分别验证先重复登记、直接重交、交回不同内容、恢复持续失败和乙先触发恢复再访问甲。
- [文件与索引](../../tests/unit/memory_library/topics/test_file_storage.py)保留原文往返、缺失索引重建、半行恢复、损坏隔离、目录独占和首次追加核对。用 [records](../../src/hivememory/memory_library/topics/records.py) 解码实际文件验证唯一性、原文、位置和首次时间。建题中断分别验未写完首行和完整首行未确认，覆盖同次开馆与重开。需要固定标识的介质样例直接准备文件。原端口允许传入任意位置的测试改验真实追加结果，删除派生标识、重复建题和单独调用旧端口的断言。
- [话题使魔](../../tests/unit/patchouli/services/test_topics.py)使用真实的库跑第 4 节。验证摘要截取与留空、重交不改写摘要、非法目标在入库前拒绝，合法但未使用的候选 B 不影响结果。
- [独立 Patchouli](../../tests/integration/patchouli/test_topics.py)跑第 5 节 `interruptions` 的四种整轮提交组合。回执丢失后重启仍返回首次记录。同一轮并发提交只新增一次。保留非系统身份拒绝、禁用话题和启动失败后重开的验证。
- [书库](../../tests/unit/memory_library/test_library.py)用 `create_topic` 建立空题，重开后用 `get_topic` 读回，核对装配和开闭。同步修订话题包说明和受影响的导入，运行包分层测试与静态检查。检查原入口仍只接收封口原文，关掉图纸库也能单独完成上述交付。

**回退与收尾。** 本阶段可整体回退。JSONL 与索引格式不变，已写成的记录仍可读，未写成的登记随闭馆丢失。实施后独立验证、自审、提交并等待 owner 验收。验收后按实际结果更新话题库具体实现、归属、建题、[错误](../contracts/error-model.md)和重交边界，核销 ADR-0005 的实现偏差。同步 ADR-0004、ADR-0013 和幂等规范中受影响的调用示例，复核 Idea 中临时归属的分工与旧文件链接，按 [Plans](./README.md) 收尾。

## 7. 实施与收尾记录

从 `197f80d5` 开始，在 `feat/interaction-topic-assignment` 分支上实施。

### 阶段一（已实现并验证，等待 owner 验收）

话题库合并为一个具体的 `TopicStore`，移除 `TopicStoragePort` 与 `file_storage.py`，交付第 2.1 节的六项操作。使魔新增 `determine_topic`，`receive` 的签名不变。`NEW_TOPIC` 的唯一定义移到 `core.constants`，原契约模块导出同一个值。书库直接构造话题库，装配、门面、公开 API 与公开路由不变。

实施时确定的细节：

- 文件、索引、恢复与停用的逻辑原样迁入，只移除旧端口的 `read_topic`、`read_interaction`、`last_position`、`insert_topic` 和 `insert_interaction`。补读时遇到首行没有写完的文件，注释改为“原样留在目录”，与第 5 节一致。
- `TopicConflictError` 的说明去掉 `initial_metadata_differs`（`core/errors/resources.py`）。局部路由 `TOPIC_RECEIVE` 的说明补上已确定话题的一轮写进原来的话题。
- 话题库测试承担建题与取题、登记、追加与重交、索引提交失败后的认定和跨 Workspace 隔离。原文件测试中“整行写完后失败再重交”和“恢复持续失败”两组随之迁入。文件测试保留原文往返、索引重建、半行恢复、停用和目录独占，需要固定标识的样例在开馆前直接写下首行。删除只适用于旧端口的规范标识与任意位置用例。建题中断拆成完整首行与半行两组，另以固定的 `uuid4` 验证打开期间出现的同名文件不被覆盖。集成测试按第 5 节的四种组合替换依赖派生标识的中断用例。

验证：

- 离线快速集 `pytest tests/unit tests/integration -m "not live_llm and not e2e and not slow and not real_infra" -n auto --cov=hivememory` 通过 2536 项，跳过 1 项，覆盖率 95%。ruff、black 与 mypy（`src` 与 `scripts/typecheck_bus_routes.py`）通过。
- 在源码副本中逐个植入 7 处缺陷：忽略登记、追加出错时不保留目标、跳过归属核对、建题覆盖已有文件、闭馆不清空登记、登记不认已有归属、重交不比较内容，均被测试发现。
- 用一次性脚本统计第 6.1 节各路径的交互索引、话题索引、首行与本轮原文读取次数，15 条路径全部与表中一致。脚本未提交，生产代码没有统计。
- 未运行 `real_infra`、`live_llm` 与 `e2e`。

提前确认的整条链只有测试调用，包括 `determine_topic`、`register_interaction`、`topic_of`、`get_topic` 与 `create_topic`。生产路径上，登记表只在追加时存储出错才会写入。各事实文档、ADR 与契约的更新留到整份计划收尾。
