---
title: 话题库的重建与交互接收
status: active
owner: patchouli
scope: topic-store-and-interaction-intake
code_paths:
  - src/hivememory/config/patchouli.py
  - configs/config.yaml
  - src/hivememory/memory_library/library.py
  - src/hivememory/memory_library/agent_profiles/store.py
  - src/hivememory/patchouli/system.py
  - src/hivememory/patchouli/runtime.py
  - src/hivememory/patchouli/contracts/public_routes.py
  - src/hivememory/patchouli/contracts/local_routes.py
  - src/hivememory/workspace/capability/root/interaction.py
  - src/hivememory/core/models/interaction.py
  - src/hivememory/core/protocol/models.py
related_docs:
  - docs/ideas/topic-system.md
  - docs/ideas/patchouli-minimal-architecture.md
  - docs/patchouli/README.md
  - docs/workspace/identity-and-authorization.md
updates:
  - docs/patchouli/README.md
  - docs/patchouli/memory-library.md
  - docs/architecture/data-model.md
  - docs/workspace/identity-and-authorization.md
  - docs/contracts/routes-and-events.md
  - docs/contracts/subsystem-contracts.md
  - docs/contracts/error-model.md
  - docs/system/configuration.md
  - docs/ROADMAP.md
last_reviewed: 2026-12-24
---

# 话题库的重建与交互接收

假设调用方交来一轮已封口的交互，明确要求新开话题。Patchouli 把它写成了话题 A 的第一轮，回执却没有送达。重启后，调用方带着原来的交互标识再次要求新开。Patchouli 应能认出这轮交互，返回首次归属，既不重复追加，也不多建一个空话题。

[当前的 Patchouli](../patchouli/README.md#当前实现)只能装配 Agent Profile。[书库](../../src/hivememory/memory_library/library.py)没有话题库，[公开契约](../../src/hivememory/patchouli/contracts/public_routes.py)中仍有提交、查进度和等待的声明，但没有处理者。要回答上面的问题，需要先让书库能保存和核对一轮交互，再让独立运行的 Patchouli 经正式入口收下它。

## 第一阶段：重建话题库

### 话题、交互与时间线上的一轮

一轮交互可以在来源方封口，话题也可以在首轮交回前建立。只有成功追加时，才确定这轮交互在话题中的位置和首次接收时间。重启后要能分别核对[这三组事实](../ideas/topic-system.md#33-哪些事实要经得起重启)。

以下代码只列字段。三个模型及嵌套内容保持不可变，标识非空，时间戳使用 Unix 秒。新模型拒绝未知字段，读回原文时也不能静默丢弃嵌套字段。来源方和 Patchouli 共用的 `Interaction` 与 [`TurnEvent`](../../src/hivememory/core/models/interaction.py) 放在 `core/models/interaction.py`。`Topic` 与 `TopicInteraction` 只在话题库与 Patchouli 业务内部使用，放在 `memory_library/topics/models.py`。保持 [`patchouli.contracts` 的导入边界](../../tests/unit/architecture/test_package_layers.py)，公开契约不加载书库实现。

#### Topic 保存话题身份与描述

```python
class Topic(BaseModel):
    topic_id: str
    workspace_identity: WorkspaceIdentity
    created_at: float
    topic_title: str = ""
    topic_summary: str = ""
```

标识、所属 Workspace 和建立时间一经确定就不再改变。首轮尚未交回的空话题也能单独保存和取得。建立时标题留空，摘要取发起讨论的用户原始请求节选，没有请求时留空。节选不占交互位置，长度不依赖话题池的展示规则。“新建话题”等占位文案留给展示方按语言选择，不写入标题，也不增设 `named` 标记。

话题不内嵌历史。是否为空、已有几轮、最后一轮何时收到都可由时间线得出。驻留与访问由话题池管理，进展、折叠、沉淀位置和生成结果留给各自的加工方。

#### Interaction 保存来源交付的一轮原文

```python
class Interaction(BaseModel):
    interaction_id: str
    session_id: str
    identity: ActorIdentity
    model_used: str = ""
    started_at: float | None = None
    completed_at: float | None = None
    outcome: InteractionOutcome
    turn_events: tuple[TurnEvent, ...]
    used_attachments: tuple[WorkspaceAssetRef, ...] = ()
```

来源方提供稳定的 `interaction_id`，重交沿用。`session_id` 保留来源会话标识，即使本地没有对应会话。`identity` 记录实际参与的执行者，提交时的授权范围不落库。`model_used` 记录实际使用的模型，未知时留空。`outcome` 保留执行结局，包括取消。

来源起止时间各自允许未知。当前[主动对话](../../src/hivememory/workspace/process/runner.py)与 [Import Bus](../../src/hivememory/system/services/import_bus/models.py) 都没有向[封口入口](../../src/hivememory/core/protocol/sealing.py)交付这对时间。本次只保存调用方提供的值，缺失时保留 `None`，不用接收时间补齐。宿主接入时再处理采集与传递。

`turn_events` 是唯一正文。新库直接保存封口交互，不再转成 `TurnRecord` 或 `LogicalBlock`。保留全部事件，包括工具结果和没有结局的调用。事件至少一条，序号非负、严格递增，保留原起点与间隔。调用标识轮内唯一，模型响应序号在相关事件上全有或全无，随事件顺序不递减。

后台唤醒的一轮也可以被已有话题接收。现有 [`InteractionPayload`](../../src/hivememory/core/protocol/models.py) 要求首条事件为序号 0 的用户消息。`Interaction` 允许其他事件开头，保存时不补造用户消息。哪种交互应当开新话题由给出话题选择的调用方判断。

`used_attachments` 只保存当时实际交付的[附件引用](../../src/hivememory/core/models/workspace_asset.py)。其中的 `token` 只在原附件 Store 存活期间有效。读回引用能核对当时的关联，不能保证重启后仍可取得附件内容。

#### TopicInteraction 保存首次归属与原文

```python
class TopicInteraction(BaseModel):
    topic_id: str
    position: int
    received_at: float
    interaction: Interaction
```

每轮只归属一个话题。`TopicStore` 首次追加时确定实际的 `topic_id`、从 1 开始的话题内位置 `position` 和首次接收时间 `received_at`。位置按各话题成功追加的顺序分配。[迟到的交互](../ideas/topic-system.md#25-事情何时发生系统何时知道)只追加到末端，来源时间早晚、接收时钟回拨都不改变位置。

`interaction_id` 和 `(topic_id, position)` 定位同一份记录。无需再分配记录标识，也不单独保存一份 `Interaction`。本次是否新增属于调用结果，不写入历史。

### 一份话题库，按 Workspace 核对归属

沿用 [Agent Profile 的装配方式](../../src/hivememory/memory_library/library.py)。`MemoryLibrary.add_topics()` 构造 `FileTopicStorage`，经 `TopicStoragePort` 注入 `TopicStore`，并返回装配好的 Store。书库统一开闭已装配的 Store，构造时不做 I/O，未装配时不访问话题目录。所有 Workspace 共用一份话题库，不按 Workspace 创建目录、连接或 Store。

第一阶段只在 [`MemoryLibraryConfig`](../../src/hivememory/config/patchouli.py) 和[配置样例](../../configs/config.yaml)增加 `patchouli.memory_library.topics.root_dir`，默认使用数据根下的 `.hivememory/memory_library/topics`，避开[旧话题日志目录](../architecture/short-term-memory.md)。同一座书库只允许在开馆前添加一次话题库。独立验收时直接装配书库，第二阶段再由 Patchouli 选择是否装配。

`topic_id` 和 `interaction_id` 遵循[全局唯一身份](../architecture/decisions/0002-unique-identities-and-minimal-concurrency.md#1-身份-id-默认是全局唯一值)。Workspace 决定[资源归属与访问范围](../workspace/identity-and-authorization.md#5-资源归属与寻址)。建题时将目标 Workspace 的完整 `WorkspaceIdentity` 写入 `Topic`。交互经唯一的 `topic_id` 继承归属，Store 在交付内容、比较重交或追加前核对归属。参与者、观测标签和文件名都不能代替这项检查。

例如 I 已写入 W1 的话题 A。W2 无权取得 A 或 I，也不能另建同标识的 A，或把 I 当作新交互写进自己的话题。即使 W2 要求新开话题，也要在建题前拒绝，不能向它交付原话题标识、位置或正文。

### TopicStore 保证建立、归属和追加顺序

参照 [`AgentProfileStore` 与存储端口](../../src/hivememory/memory_library/agent_profiles/store.py) 的分工，调用方给出完整的领域值。Store 只依赖端口和取得建立与接收时间的时钟。

```python
class TopicStore:
    def __init__(
        self, storage: TopicStoragePort, *, clock: Callable[[], float] = time.time
    ) -> None: ...

    def open(self) -> None: ...
    def close(self) -> None: ...

    def create(self, topic: Topic) -> Topic: ...
    def get(self, workspace: WorkspaceIdentity, topic_id: str) -> Topic | None: ...
    def append(
        self, workspace: WorkspaceIdentity, topic_id: str, interaction: Interaction
    ) -> tuple[TopicInteraction, bool]: ...
    def append_to_new_topic(
        self, workspace: WorkspaceIdentity, interaction: Interaction, *, summary: str
    ) -> tuple[TopicInteraction, bool]: ...
    def lookup(
        self, workspace: WorkspaceIdentity, interaction_id: str
    ) -> TopicInteraction | None: ...
```

| 操作 | 持久化语义 |
|---|---|
| `create` | 调用方分配标识并准备初始元信息。重复建立时核对归属和初始标题、摘要，一致就返回原话题并保留首次建立时间。冲突时拒绝，不覆盖 |
| `get` | 只取指定话题。不存在或不属于本 Workspace 时返回 `None`，无需读取交互正文 |
| `lookup` | 按交互标识取得完整的首次记录。完成全库必要的恢复后，只有未命中才返回 `None`。归属不符则拒绝，命中停用话题或无法完成查找时报告失败，防止建题前把已有交互误判为新交互 |
| `append` | 先按交互标识核对重交。首次接收才检查指定话题存在且归属相符，取末位加一和当前接收时间，写成后返回 `(record, True)`。不隐式建题，不解释 `NEW_TOPIC` |
| `append_to_new_topic` | 为一轮交互新开话题并写成第一轮，返回值同 `append`。已经收下的一轮不建题，核对后返回首次记录。新话题的标识由交互标识派生，建立时间取 Store 的时钟，标题留空，摘要由调用方给出。派生出的话题已经存在时沿用它的建立时间与摘要，不比较这次给出的摘要。它属于另一个 Workspace 时拒绝 |

**重交时比较封口交互，返回首次写成的时间线记录。** 假设 I 已写在 A 的第 13 轮。同一 Workspace 内即使这次改投 B，仍逐项核对原记录中的 `Interaction`。相同就返回 `(record, False)`，沿用 A、第 13 轮和原接收时间。任何字段不同都报告冲突，即使只是补上原先未知的结束时间。另一个标识交来的相同正文仍是新的一轮。

### TopicStoragePort 提供存取与开闭

端口按全局标识定位记录。具体 Storage 处理文件、连接、同步落盘、索引及恢复，不向 Store 暴露路径、字节偏移或数据库对象。

```python
class TopicStoragePort(ABC):
    def open(self) -> None: ...
    def close(self) -> None: ...

    def read_topic(self, topic_id: str) -> Topic | None: ...
    def insert_topic(self, topic: Topic) -> bool: ...
    def read_interaction(self, interaction_id: str) -> TopicInteraction | None: ...
    def last_position(self, topic_id: str) -> int: ...
    def insert_interaction(self, record: TopicInteraction) -> None: ...
```

两个读取方法仅在确认记录不存在时返回 `None`。`insert_topic` 写成返回 `True`，标识已占用返回 `False`，由 Store 读回核对。`last_position` 对已建立的空话题返回 0。`insert_interaction` 只追加到指定话题的下一位置，不覆盖已用标识或位置。读写故障与结果不明都要显式报告。

按[单进程基线](../architecture/decisions/0002-unique-identities-and-minimal-concurrency.md#2-并发保护按实际业务契约添加)，一次追加从查重、分配位置到写成之间不能插入另一次写入。Store 保证这个操作边界，Storage 自行满足连接的执行条件。书库开闭和业务调用都不向话题运行时借线程。

### 每个话题一份 JSONL，全库一份可重建索引

```text
topics/
├── index.db
├── A.jsonl
└── B.jsonl
```

**单个文件即可独立阅读和导出一个话题。** `<topic_id>.jsonl` 按需打开。文件实现只接受可作为单个安全文件名的规范话题标识，不把外来文本直接拼成路径。首行保留完整的建立信息，足以恢复空话题。后续每轮交互追加一行。Storage 直接编解码领域模型，每行一个 UTF-8 JSON 对象，以 LF 结束，顶层随模型字段写入 `kind` 和 `format_version`（初始为 1）。

| `kind` | 保存的内容 |
|---|---|
| `created` | 建立时的 `Topic`，独立于首轮追加 |
| `interaction` | 完整的 `TopicInteraction`，内含 `Interaction` 及原序的 `TurnEvent` |

三个模型及嵌套的 `TurnEvent` 等共同决定保存格式。修改字段、枚举或校验规则时都要核对已有记录能否读回。例如收紧事件序号校验，即使字段没变，也可能拒绝过去合法的一轮。破坏性变更显式升级格式版本。遇到未知版本明确报错，本次不建多版本兼容或迁移框架。

**原始交互的存储契约独立于读取策略。** 改变阅读粒度、渲染方式或计量规则时不改写原文。文件顺序只表达[话题内的追加顺序](../ideas/topic-system.md#24-每条时间线各自向前)，不同文件的偏移不能互相比较，不为未来的增量发现增加全库序号。

**SQLite 索引丢失不能导致交互丢失。** 全库共用 `index.db`，只保存可由 JSONL 恢复的信息。

| 索引 | 用途 |
|---|---|
| 话题 | 按 `topic_id` 定位文件，记录归属、话题内末位与该文件已索引到的字节末端 `indexed_offset` |
| 交互 | `interaction_id` 全库唯一，`(topic_id, position)` 同样唯一。记录首次接收时间、行在所属文件内的字节偏移与长度，原文只保留在 JSONL 中 |

#### 原文已写成，索引还没跟上

假如 I 已追加到 A，进程在索引提交前退出。调用方重交 I 时要求新开话题，旧索引中却查不到 I。要避免多建一个话题，必须在回答“从未接收”之前发现 A 文件里尚未索引的那一轮。

**索引只会落后于原文，不会超前。** 在本库独占写入、原文只追加的前提下，每个文件从开头到 `indexed_offset` 的完整记录都已逐行核对并连续纳入索引，不能跳过其中一行。偏移以字节计，指向最后一条已索引记录的 LF 之后。索引项和进度在同一次 SQLite 事务中提交。允许异常退出后少掉最近的整笔索引提交，不额外要求每笔索引写入都同步落盘，但必须保留事务完整性。确认成功仍须原文同步和索引提交都完成。

| 文件长度与 `indexed_offset` | 含义 | 处理 |
|---|---|---|
| 相等 | 没有待补的字节 | 不读原文，实际使用时核对内容 |
| 文件更长 | 有待核对的完整行或末尾半行 | 从 `indexed_offset` 起补读 |
| 文件更短或缺失 | 已确认的原文不完整，超出正常中断的范围 | 保留索引，停用这个话题 |

追加一轮时，先核对文件长度等于 `indexed_offset`，再追加完整的一行并同步落盘，最后在一个事务里写入交互行、话题末位和新的 `indexed_offset`。建立话题时，索引中已有该标识就不再写入。首次建立以独占方式创建文件，确保文件及首行可靠保存后再提交话题行。遇到同名文件先核对，只有下表中的未建成文件可以重写。

| 写入停在哪里 | 留下的状态 | 恢复 |
|---|---|---|
| 一行只写了一部分 | 文件末尾有一段没有换行的半行 | 截掉半行 |
| 一行已写完，索引没有提交 | 文件比 `indexed_offset` 长出完整的一行 | 补读进索引，重交返回首次结果 |
| 文件已建立，话题行没有提交 | 索引中没有这个文件 | 从首行读入。仅当该标识从未入索引、文件为空或只有未写完的首行时，视为未建成，允许再次建立同一话题时重写 |

写入未能确认时以 `StorageWriteError` 报告失败步骤和结果不明，不回滚完整原文。Storage 在内存中记下需要恢复的话题。下一次调用无论针对哪个话题，都先完成恢复或明确隔离原文异常，因为按交互标识查找覆盖全库。进程重启后由目录核对重新发现待补文件。恢复仍遇到同步、权限或磁盘故障时，继续报告失败，不用旧索引回答未命中。

补读时先逐行核对完整的新增记录，同步落盘并写入索引。全部成功后才截掉末尾没有换行的半行，记录话题标识和截掉的字节数。截断放在最后，中途退出后重做的结果相同。带换行却无法解码、版本未知或与索引冲突的行不截掉，按下文停用这个话题，并报告它在文件中的位置。

#### 开库只比较长度，内容在用到时核对

开库先确认索引自身可用，再列举一次话题目录，与索引中各话题的 `indexed_offset` 逐个比较，按上表处理。索引中没有的文件从首行读入。正常重开不读取任何 JSONL 内容，不重放话题。日常追加与查重只定位相关记录。

逐个打开文件的核对随话题数增长。在一台开发机上粗测，文件系统缓存已热，每个文件 1.5～12 KB。两万个话题文件列举并比较长度约 40 毫秒，逐个读取末尾 4 KiB 需要 2 秒左右，与读出全部内容相当。开库因此不做内容哈希。验收观察打开和读取了哪些文件，不以这组耗时作门槛。

长度相同无法排除等长替换，这类核对放在读取和追加的时刻。

- 读取建立行时核对文件名、话题标识及完整归属。读取交互行时核对记录种类、交互标识、话题、位置和首次接收时间。
- 每个话题在本次运行中第一次追加前，读出索引认定的最后一行并作同样核对。空话题的最后一行就是建立行。

核对不符时停用这个话题。外部改写不在支持范围内。未读到的中间行、等长且上述字段不变的正文替换无法靠这些检查发现。

#### 索引自身不可用时重建

索引缺失、索引版本或表结构不符、SQLite 确认损坏时，在开库期间同步重建。索引版本独立于 JSONL 版本。权限不足、目录无法列举、设备读写失败或锁被占用都要报告原有故障，不能据此重建或初始化空库。

重建与补读共用逐行核对逻辑，起点改为每个文件的第 0 字节。首行必须建立与文件名相符的话题，后续交互只能归入该话题，位置从 1 连续递增，交互标识全库唯一。保留原位置与时间，原文里重复出现的完整记录不能按正常重交跳过。逐文件处理，不把全库历史装入内存。

重建先写临时索引，完成全目录核对和异常隔离后才启用。重建中断不交付半份索引，下次开库可以重新开始。历史很大时会延长启动，本次不引入后台重建。

#### 原文异常时只停用这一个话题

假如有人删掉了 A 的文件。B 仍应照常读写，A 名下的交互却不能因此被当成从未收下。

文件缺失、文件缩短、记录不合格、记录与索引不符，都要区分原因并停用受影响的话题。只有超出已索引范围、末尾没有换行的半行可以按上文处理。

| 操作 | 结果 |
|---|---|
| 读取这个话题、取它的末位、向它追加 | 报告存储故障。追加在写入前就被拒绝 |
| 按交互标识查到它名下的行 | 报告存储故障，不返回 `None`，也不交出未经核对的内容 |
| 以同一标识再次建立话题 | 报告存储故障。即使首行不合格、尚未进索引，也不覆盖原文件 |
| 其他话题的读写，其他交互的查找 | 不受影响 |

文件只是缩短时，前面完好的行也一并不可读，不把残缺的时间线当成完整的交给读者。首次停用时记录话题标识、原因和能定位的字节位置，不记正文。健康状态仍只报告装配与运行状态。

目录中新发现的文件也适用这条规则。文件名与首行不符时保留文件，禁止覆盖。补读到坏行时保留此前连续核对通过的索引项，原文留在原处，不越过坏行继续建立索引。

若补读的交互标识与原有索引冲突，保留原归属，停用冲突来源。若两份原文同时声称收下同一标识，恢复前又没有可用索引判明归属，不能按文件遍历顺序选一份。两个文件都只索引到冲突行之前，停用双方，查找或重交这个标识均报错。这样重新开库仍会遇到同一冲突。

**停用是每次开库和用到时重新得出的结论，不写入索引。** 文件缺失或缩短在开库比较长度时发现，不合格的行在每次补读时再次遇到，等长替换在读到那一行时发现。索引仍只保存可由 JSONL 恢复的信息。话题行与交互行都保留，这个话题名下的交互因此仍被认作已经收下。

**原文与可用索引对不上，不触发全库重建。** 恢复文件原样后重新开库，即可重新核对。若维护者决定只认现存原文，可在闭馆后移除索引。此时与索引自身丢失或损坏一样，重建只能保住现存文件中可核对的记录。缺失文件中的交互、缩短后丢失的后缀，以及坏行起无法辨认的标识，都不能再保证查重。完整原文和可用索引同时丢失的情况无法靠索引恢复。

#### 恢复期间不会插入别的写入

`FileTopicStorage.open()` 先独占话题目录，再核对和恢复。直到关闭才释放目录锁，第二个进程不能打开同一目录。运行中的恢复在下一次存储调用开头同步完成，期间不接受其他操作。大文件补读和原文落盘可能阻塞当前调用，本次不引入后台线程或队列。

书库保留异步开闭入口，直接开闭已装配的同步 Store。开库失败也要释放已取得的连接和锁，重复关闭安全。未打开或已关闭时读写明确失败。没有装配话题库时，空书库和 Agent Profile 的行为保持不变。

### 第一阶段验收

模型与 Store 的单元测试验证封口、归属和次序。文件与恢复用临时目录中的真实 JSONL 和 SQLite，经 [MemoryLibrary](../../src/hivememory/memory_library/library.py) 开闭，在写入边界模拟中断。此阶段不挂载话题路由。

1. 建立空话题 A，重开后仍能取得 A，标题为空，摘要保留初始请求的节选。无请求时摘要也为空。
2. 依次追加两轮，包含一轮没有用户消息、事件序号有间隔且来源时间未知的交互。重开后按标识读回，逐项核对原文、附件引用、未知时间、归属、位置和首次接收时间。
3. 重交相同内容沿用首次结果，同一标识下内容不同则报告冲突并保留原记录。两个 Workspace 共用一份库，各自只能读写自己的话题，不能分别占用相同的话题或交互标识。
4. 交错追加到两个话题，单独打开任一 JSONL 都能读到该话题完整的建立信息与原文。移除测试库的索引再开馆，空话题、归属、位置与首次接收时间均可恢复。
5. 模拟 A 的原文落盘后索引提交失败。分别在同一进程改投 B、重开后重交，均只能取回 A 的首次结果。正常重开不读 JSONL 内容，落后时只补未索引部分。半行可清理，已换行的坏记录和未知版本原样保留。
6. 删除或缩短 A 的文件后重开，B 仍可读写。查找 A 名下的交互与再次建立 A 都报告故障。放回文件后 A 恢复可用。改为在 A 缺失时删除索引后重开，A 不再存在。
7. 索引损坏时用完好原文重建，打断重建也不能交付半份索引。核对冲突标识、等长替换的可检测边界，以及目录锁互斥、打开失败后释放资源和重复关库。

回退第一阶段时撤销本阶段代码与配置，移除本地新增配置项。保留话题目录，之前的版本不会读写它。

## 第二阶段：接收一轮已封口的交互

### 只装配话题也能收下交互

经与完整宿主共用的 [PatchouliSystem 入口](../patchouli/README.md#独立运行与接入宿主是同一个入口)运行。在 `PatchouliConfig` 和配置样例中增加 `patchouli.topics.enabled`，默认关闭，与 Agent Profile 独立。存储配置只提供目录。

启用时，[PatchouliRuntime](../../src/hivememory/patchouli/runtime.py) 在装配期间取得 `memory_library.add_topics()` 返回的 Store，注入 `TopicFamiliar`，注册局部处理者。公开 API 只持有局部总线。门面开馆成功后才挂载公开路由，停止时先卸载再闭馆。启动失败或取消仍走[门面的收尾路径](../../src/hivememory/patchouli/system.py)，保留原始故障。关闭业务时不装配这条链路，不访问话题目录。

### 交付完整的 Interaction，回执说明实际写到了哪里

现有[宿主提交方](../../src/hivememory/workspace/capability/root/interaction.py)先查队列进度，可能直接返回上次结局。单靠 `InteractionPayload` 也拿不到交互标识、来源会话和参与者。沿用这套调用会跳过完整内容核对。本次保留 `INTERACTION_SUBMIT`、`INTERACTION_STATUS`、`INTERACTION_WAIT` 的声明与调用方，继续不挂载。宿主接入时再一起调整封口和提交。

新增一条[公开路由](../../src/hivememory/patchouli/contracts/public_routes.py) `PatchouliRoutes.TOPIC_RECEIVE`，列入 `ALL`。回执是 `patchouli.contracts` 中的不可变值，公开与局部调用共用，不返回原文或书库对象。

```python
@dataclass(frozen=True)
class InteractionReceipt:
    interaction_id: str
    topic_id: str
    position: int
    received_at: float
    appended: bool

@route("patchouli.public.topic.receive")
async def TOPIC_RECEIVE(
    *, identity_scope: IdentityScope, requested_topic_id: str, interaction: Interaction
) -> InteractionReceipt: ...
```

调用方在本次操作获准后给出 [`IdentityScope`](../workspace/identity-and-authorization.md#6-操作身份与资源归属交接)。`TopicPublicApi` 核对这是所属 Workspace 的 `system` 操作，参与者取自 `interaction.identity`，不能是 `system`，也不能凭参与者取得权限。经[局部路由](../../src/hivememory/patchouli/contracts/local_routes.py) `PatchouliLocalRoutes.TOPIC_RECEIVE`（`patchouli.local.topic.receive`）只传 `belong_to: WorkspaceIdentity`、`requested_topic_id` 和 `interaction`。授权范围不进入使魔或存储。

目标必须显式给出已有话题标识或保留值 `NEW_TOPIC`，缺失、空白或非法值都拒绝。这里只执行调用方已经作出的选择。没有用户消息不会自动新开，也不补造首条消息。[何时应当选择新开](./topic-opened-by-explicit-request.md)留给路由设计。

### 首次接收与两种中断

`TopicFamiliar` 在同一次局部调用中完成以下步骤。取得 Store 后直到形成回执都同步执行，中途不让出执行权。同一实例收到两份并发重交，也只有一次能追加。没有需要跨调用管理的待写回归属，不设 `TopicRuntime` 或提交队列。

1. 指定已有话题时，直接调用 `append`。新交互的目标不存在就拒绝，不能改为新开。[已写成的交互](../ideas/topic-system.md#43-回执丢失后怎样认出重交)即使改投也按首次归属核对。
2. 要求新开时，取用户请求的节选作摘要，调用 `append_to_new_topic`。Store 先按交互标识查重，已写成就核对完整交互并返回首次记录。归属不符或查找失败立即停止。只有确认未命中才建立话题并写入第一轮。
3. 从 Store 返回的实际记录与新增标记形成回执。首次写成时 `appended=True`，相同内容重交时为 `False`，其余字段完全相同。**成功写进时间线才确认收下。** 没有排队中、待应用或等待超时等中间结果。

| 中断位置 | 同一标识再次要求新开 |
|---|---|
| A 已建立，首轮还未写成 | Store 用固定命名空间和完整 `interaction_id` 计算 UUIDv5 作为新话题标识。重试得到同一个 A，沿用它的建立时间与摘要，不比较这次给出的摘要，再写入第一轮 |
| 首轮原文已写成，索引或回执未完成 | 书库先补齐索引，Store 查到原轮，直接核对并返回首次结果，不再尝试建题 |

派生规则和命名空间在重启后保持稳定，只用于重复执行新建。空话题本身不能证明交互已经收下，也不预占交互标识。若首次追加前改投其他已有话题，原空话题保留，不补偿删除。

归属不符、指定话题不存在、同标识内容冲突和存储故障要能通过[领域错误](../contracts/error-model.md)区分。公开错误不携带其他 Workspace 的话题、位置或正文。存储故障保留失败步骤和原因，不能确认结果时由调用方以相同标识和内容重交。回执丢失或取消不撤回已写成的原文。

### 第二阶段验收

使魔测试验证目标选择与回执。集成测试用临时目录、真实的 `PatchouliSystem` 和全局总线发起请求，不依赖 Gateway、模型、队列或 Lab 代为接收。

1. 只启用话题。分别在建题后追加前中断、写成后丢失回执，重启重交都只留下 A 和一轮完整原文。前者重试实际新增，后者取回首次结果。另一标识的相同正文可成为第二轮。
2. 并发交回同一轮只新增一次。核对改投、同标识内容冲突、目标缺失、无权调用和跨 Workspace 重交的结果。拒绝的请求不泄露原归属或产生额外文件。
3. 分别验证空装配、只启用 Profile、只启用话题和同时启用两者。核对实际挂载的路由，关闭话题后保留资料，重新启用仍能认出原交互。开馆或挂载失败后可再次打开目录，不残留本实例的路由。

回退第二阶段时撤销本阶段提交与本地业务开关，第一阶段仍能独立开库并核对已有数据。

## 整份 PR 的验收

两阶段分别提交并等待验收。组合后从公开入口新开 A、续接 A、关闭系统，在保留全部原文的测试目录中移除索引。重启后再交回首轮，回执仍指向 A 的第一轮，文件里恰有两轮，内容、顺序和首次时间均未改变。

回归现有的空装配、Profile、宿主提交契约与包分层测试。收尾按 `updates` 核对实际实现和公开契约，更新仓库规范中的当前能力说明，明确宿主尚未接入。

## 范围之外

本次止于独立接收。暂不接入 Gateway 路由、轮内提前确认、话题池、异步命名、面向 Agent 的阅读与检索、三级记忆加工或完整宿主的交互链路。不迁移旧话题日志，不另建 Lab 接收实现。

## 实施与收尾记录

从 `bd0b143a` 开始，在 `feat/topic-store-and-interaction-intake` 分支上实施。

### 第一阶段（owner 已验收，2026-12-24）

`MemoryLibrary.add_topics()` 返回装配好的 `TopicStore`，开馆后可以独立建立话题、追加和核对交互。`FileTopicStorage` 负责目录锁、逐行核对、恢复和停用，`TopicIndex` 封装 SQLite，一行的编解码单独放在 `records.py`。还没有生产代码调用 `add_topics()`，宿主和 Agent Profile 的行为不变。

实施时确定的细节：

- **话题标识只接受小写的规范 UUID。** 其他写法在建题时以 `ValueError` 拒绝，查找时视为不存在。第二阶段派生的 UUIDv5 符合这一写法。
- **写入前先读回一遍。** 工具参数里若有 JSON 表达不了的值（非有限的数、日期、数字键），拒绝写入并抛出 `ValueError`，不留下读不回来的原文。来源截断留下的半个代理对可以原样保存。
- **补读的行先登记，全部读完再判定冲突。** 两份原文争同一个标识时，结论与遍历顺序无关。冲突行之后已经核对过的交互也不进索引，但本次运行会记住它们，查到时报错。
- **停用的错误只带原因，不带话题标识与位置。** 另一个 Workspace 只凭交互标识查找时，也不会由此得知话题。标识和字节位置记在日志里。
- **打开期间文件被别的程序追加时，这一次追加以 `file_changed` 拒绝，不写入。** 新增的行核对后纳入索引，再次追加时接在它们之后。
- **索引被占用时立即报告，不等待 SQLite 默认的 5 秒。** 目录已经独占，等待只会阻塞事件循环。
- 内容冲突使用新的领域错误 `TopicConflictError`，`reason` 区分初始标题或摘要不同与交互内容不同。

验证：

- 七项验收都有对应用例，开闭经过真实的 `MemoryLibrary`、JSONL 与 SQLite，只在写行、同步和索引提交处注入故障。
- 在源码副本中逐个植入 18 处缺陷，例如跳过恢复、忽略冲突、省去目录锁，用例都能发现。
- 在开发机上用 5000 个话题、每个三轮粗测，正常重开约 0.02 秒，重建索引约 5 秒，每次追加约 2 毫秒。
- 开发机是 Windows。目录锁和目录同步在 Linux 上走另一条分支，已在 WSL 中另跑书库与交互模型的用例，全部通过。

没有验证真实断电后的恢复。开库使用目录列举给出的文件长度，已确认同步落盘后它与文件一致，但断电后 NTFS 的目录项是否可能落后于文件没有实测。若落后，漏掉的行要到再次追加这个话题时才会发现。

[书库](../patchouli/memory-library.md)、[配置](../system/configuration.md)与[错误模型](../contracts/error-model.md)等文档留到整份计划收尾时更新。

### 第二阶段（已实现并验证，等待 owner 验收）

启用 `patchouli.topics.enabled` 后，`PatchouliRuntime` 装配话题库、`TopicFamiliar` 和 `TopicPublicApi`，门面开馆后挂载 `PatchouliRoutes.TOPIC_RECEIVE`。宿主还没有调用方，原有的提交、查进度和等待声明照旧不挂载。

实施时确定的细节：

- **不规范的目标按话题不存在处理。** 空白、大写或任意文本都以 `ResourceNotFoundError` 拒绝，不增加错误类型。这项检查在查重之前，已收下的一轮带着这样的目标重交也会被拒绝。完全没给目标时，总线以 `RouteArgumentError` 拒绝。
- **新话题的摘要取第一条用户消息的前 500 个字符，不附截断提示。** 摘要只在建立话题时写入一次。
- **两项检查放进 `Interaction` 自身。** 参与者不能是 `system`，工具参数只能是 JSON 能表达的值。第一阶段到写入时才拒绝后一种情况，新开话题时会先留下一个空话题，现在构造时就拒绝。
- 话题标识的写法规则移到 `memory_library/topics/models.py`，存储与使魔共用。保留值 `NEW_TOPIC` 由 `patchouli.contracts` 给出。Workspace 与 Gateway 仍各自写着同一个字符串，留到宿主接入时统一。
- [身份边界的架构测试](../../tests/unit/architecture/test_resource_identity_boundaries.py)原先只允许 `application/*service.py` 引用 `IdentityScope`，拆除之后已没有这样的文件。现在允许整个 `application/`，它只放公开路由的处理者。

验证：

- 三项阶段验收与整份 PR 的组合场景都有集成用例，经真实的 `PatchouliSystem` 和全局总线请求。植入的 14 处缺陷全部被用例发现。
- 另用完整宿主试过一次。经真实认证与 root 授权交付一轮，重启后重交，回执指向同一话题和位置。
- 相关用例在 WSL 的 Linux 上同样通过。

验收反馈后的调整：

- **新开并追加改由 Store 的一个操作保证。** 原先由使魔依次查重、建题、追加，话题标识的派生规则也在使魔里。重交时原文因此被读出两遍。重试能否认出同一个话题还取决于使魔里的摘要规则，规则一变，建题后中断的那一轮再要求新开就会被判为初始摘要冲突。现在 `TopicStore.append_to_new_topic` 完成这三步，派生规则与话题的建立时间随之移入 Store，已有的派生话题直接沿用，不再比较摘要。使魔只解释 `NEW_TOPIC`、拒绝不规范的目标并给出摘要。
- 这次没有处理的有两处。新开的一轮在编码阶段被拒时仍会留下空话题，见下面的已知限制。`Interaction` 里“工具参数只能是 JSON 值”的检查也仍在核心模型中。要消除它们，需要让端口把建立记录和第一轮一起写入。
- 调整后离线测试集单元 2287 项、集成 457 项通过，1 项跳过，ruff、black、mypy 通过。在源码副本中植入的 7 处缺陷都被用例发现，包括查重之前先建题、重试时比较摘要、接手另一个 Workspace 留下的话题。

已知限制：文本中若有拆成两半、各占一个字符的代理对，写进 JSON 后会合成一个字符，这样的一轮以 `ValueError` 拒绝。它若要求新开，可能留下一个空话题。目前没有发现哪种来源会产生这样的文本，没有另作处理。
