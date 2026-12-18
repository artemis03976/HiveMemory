---
title: 话题系统读取契约的收束与增量发现
status: active
owner: patchouli
scope: topic-timeline-incremental-read
depends_on: []
updates:
  - docs/patchouli/README.md
  - docs/patchouli/memory-library.md
code_paths:
  - src/hivememory/core/models/topic.py
  - src/hivememory/memory_library/topics/
  - src/hivememory/patchouli/topics/runtime.py
  - src/hivememory/patchouli/topics/state.py
  - src/hivememory/patchouli/services/topics.py
  - src/hivememory/patchouli/contracts/local_routes.py
  - src/hivememory/patchouli/runtime/route_bindings.py
  - src/hivememory/patchouli/application/topic_management_service.py
  - src/hivememory/patchouli/contracts/public_routes.py
  - src/hivememory/gateway/context.py
  - src/hivememory_lab/replay/topics.py
related_contracts:
  - docs/patchouli/README.md
  - docs/patchouli/memory-library.md
  - docs/contracts/routes-and-events.md
  - docs/components/runtime-and-bus.md
last_reviewed: 2026-12-17
---

# 话题系统读取契约的收束与增量发现

## 1. 同一份话题历史，几个读者各取哪一段

评测 A 的第 13 轮已经确认归属。用户转去处理 B～F，A 被换出话题池，第 13 轮才交回。重启后用户没有再访问这个 Workspace。几种读取都要能成立。

| 读者 | 想知道什么 | 取材范围 |
|---|---|---|
| Gateway 准备路由 | 此刻有哪些候选，分别在谈什么 | 话题池中的概况，以及每个非空候选的最后一轮 |
| Gateway 已选中话题 | 最近几轮说了什么 | 指定话题的元信息与最近 N 轮 |
| 后台检查新增材料 | 即使 A 一直在池外，它是否又收到交互 | 首次核对全部概况，随后只取有交互追加的话题概况 |
| 已知 A 整理到第 8 轮的读者 | 第 9～13 轮的工具输出是什么 | 固定回读这五轮，即使读取前又收到了第 14 轮 |

**话题系统回答归属、话题概况和指定范围的原文。使用方决定查哪些话题、取哪几轮、怎样组织结果。** 枚举已有话题库由存储层完成，运行时只把它交给话题线程。只开话题系统就能完成以上读取，查询不改变话题池。

### 1.1 当前状态与缺口

按 2026-12-17 的开发分支核对。实施前（`3b8a953e`）有以下读取缺口。

- [TopicStore](../../src/hivememory/memory_library/topics/store.py) 已有 `get_topic`、`list_topics` 和按位置读取的 `read`。[索引](../../src/hivememory/memory_library/topics/index.py)保存每轮在文件中的偏移，尚不能找出某一轮之后有新增的话题。[运行时](../../src/hivememory/patchouli/topics/runtime.py)按需打开库，仅查看已打开的状态会漏掉重启后无人访问的库。
- [TopicFamiliar](../../src/hivememory/patchouli/services/topics.py) 的 `list_active_topics` 负责过滤空话题、提取末轮节选和组装 `TopicSnapshot`，`get_recent_interactions` 负责从末轮倒推最近 N 轮、组装 `TopicRecentInteractions`。[应用服务](../../src/hivememory/patchouli/application/topic_management_service.py)再经局部总线请求这两种成品。
- 现有局部读取已经限定了用途。候选列表里没有 A，最近五轮在 A14 追加后变成 A10～A14。给每一种新读法再加专用路由，会让话题使魔持续承担各个调用方的取材和展示规则。

阶段二（`d8779777`）已经走通概况与原文的组合读取。剩下的问题在 `TopicRuntime`：它除了准入、调度和启停，还要按归属摘要计算目录名、判断目录是否存在、打开已有库或首次建库、在首次建库失败后改按已有目录打开、检查旧版日志、枚举并核对目录，关闭时再逐库释放。这些都是“每个 Workspace 一份物理库”的存储规则，与交互归属和话题池无关，应当由存储层管理。

### 1.2 交付边界

在一个 PR 内收束 Patchouli 的话题局部路由，补齐库枚举、增量发现和固定范围回读。按 Workspace 分开的物理话题库改由存储层统一管理，每个 Workspace 继续独立保存一份原文和索引。保留[公开话题契约](../contracts/routes-and-events.md#24-patchouli-tasks--profiles--topics--readiness)、[交互归属与话题池](../patchouli/README.md#34-话题时间线上的交互归属与话题池)、原文格式、异步命名及交互提交的成功条件。

不合并物理库，不引入全实例交互游标、分区策略配置或按 Workspace 独立启停的机制。不开放新的 HTTP、MCP 或跨子系统读取权限，不改变前台句柄的可见范围。不接入感知扫描、短期库、进展写作或中期生成。历史导入、语义检索、分卷、坏轮次隔离和旧记忆路由的整体清理均在范围外。

## 2. 话题系统提供六项局部能力

[PatchouliLocalRoutes](../../src/hivememory/patchouli/contracts/local_routes.py) 中实际装配的话题路由如下。两个写入入口和归属查询保持原样。其余三项分别负责枚举库、查概况和读原文。

| 局部路由 | 路由常量 | `TopicFamiliar` 方法 | 结果 |
|---|---|---|---|
| `topic.prepare` | `TOPIC_PREPARE` | `prepare_topic` | 确认归属，必要时建立空话题，返回真实话题标识 |
| `topic.receive_interaction` | `TOPIC_RECEIVE_INTERACTION` | `receive_interaction` | 追加或核对重交，返回 `InteractionSubmitResult` |
| `topic.of_interaction` | `TOPIC_OF_INTERACTION` | `topic_of_interaction` | 已确认或已写成的归属，未知时为空 |
| `topic.list_workspaces` | `TOPIC_LIST_WORKSPACES` | `list_workspaces` | 本实例已建话题库的完整 `WorkspaceIdentity` 元组 |
| `topic.list_overviews` | `TOPIC_LIST_OVERVIEWS` | `list_topic_overviews` | 一组 `TopicOverview` 和本次检查到的交互标识 |
| `topic.read_interactions` | `TOPIC_READ_INTERACTIONS` | `read_interactions` | 指定范围内完整的 `TopicInteraction` 序列 |

只有枚举库不带目标 Workspace。其余操作均显式接收 `belong_to: WorkspaceIdentity`，所有标识只在目标库内解析。局部总线交付不可变的领域值，索引行、文件偏移、可变状态和存储句柄都留在话题系统内部。归属查询还要查本进程中已确认、尚未交付的登记。这时能查到所属话题，时间线上还没有这轮的位置，增量也不会提前出现。

[局部绑定表](../../src/hivememory/patchouli/runtime/route_bindings.py)、`PatchouliLocalRoutes.ALL`、实际处理方法及调用方一起切换。撤下局部 `topic.list_active` 和 `topic.get_recent_interactions`，不保留兼容别名，不挂回读取旧 `TopicData` 的 `topic.get`。公开的 `patchouli.public.topic.list_active` 和 `patchouli.public.topic.get_data` 继续提供服务。

## 3. 按范围查概况，用位置读原文

### 3.1 `topic.list_overviews` 的四种范围

复用现有不可变的 `TopicOverview`。它包含 `topic`（身份、归属、建立时间、标题和摘要）、`interaction_count`、`last_received_at` 和已有的命名标记 `named`。将这一个值类型移到[话题模型](../../src/hivememory/core/models/topic.py)，存储、话题状态、局部契约和[回放工具](../../src/hivememory_lab/replay/topics.py)共用同一定义。无需另建概况摘要或逐条变化的传输模型。

调用方通过 `selection` 显式选择一个范围，随范围提供所需参数。返回值统一为 `(overviews, cursor)`，前者是概况元组，后者是用于接续发现的本库交互标识或 `None`。游标属于整次查询，与各话题的位置分开。

| 范围 | 从哪里取 | 概况顺序 | 游标 |
|---|---|---|---|
| `pool` | 按话题池中的标识取概况，包含空话题 | 最近访问在前 | `None` |
| `by_id` | 给定 `topic_id`，直接查指定话题，池外也可查 | 零条或一条 | `None` |
| `all` | 全部已建立的话题，包含空话题 | 建立顺序 | 同一次读取时全库最后追加的交互标识，无交互时为 `None` |
| `changed` | 给定 `after_interaction_id`，只查起点之后收到新交互的话题 | 各话题最后一次追加的先后 | 同一次读取时全库最后追加的交互标识，起点之后没有新增时沿用起点 |

范围互斥，缺少必需参数或混用其他范围的条件均按 `ValueError` 拒绝。池内读取只取 [TopicState](../../src/hivememory/patchouli/topics/state.py) 中的近期标识，指定话题按标识直接查询，两者都不先列全库。全部概况和交互末端在同一次话题线程操作中取得。取完概况后新追加的内容从该末端之后接续。

空话题的轮数为 0，末轮时间为 `None`。无库时查询不建库，通常返回空概况。指定话题不存在时也返回空概况。增量指定了非空起点却找不到该交互时，按下节报错。

### 3.2 增量按交互找出话题，交付当前概况

假设全库核对时 A 到了第 10 轮，随后依次追加 A11、A12、B4、A13。这里用 A11 表示 A 的第 11 轮，实际游标使用该轮交互标识。

| 请求 | 起点之后的追加 | 交付的概况 | 返回游标 |
|---|---|---|---|
| 从全库核对的末端开始 | A11、A12、B4、A13 | B 到 4，A 到 13 | A13 的交互标识 |
| 从 A13 之后继续，暂无新增 | 无 | 空 | 仍为 A13 的交互标识 |

**一次查询覆盖起点之后的全部追加，不分页。** 同一话题的多轮合为一条概况，结果至多与本库话题数相同，与全部概况的上限一致。日常检查从上一次的末端开始，只扫描两次检查之间追加的索引行，不读原文。

1. 起点为 `None` 时从本库第一条交互开始。否则用 `TopicIndex.interaction` 查起点行。未知标识、仅在别库出现、只确认而未写成时均返回 `ResourceNotFoundError`。调用方可以重新核对全库概况和自身进度。
2. 在同一次话题线程操作中，对 `record_offset` 严格大于起点的交互按话题取最大偏移，依此升序返回各话题的当前概况。返回游标取该库最后追加的交互标识。结果覆盖到读取时的末端，概况中的轮数和末轮接收时间就是该话题此刻的末轮。时钟相同或回拨不改变顺序。
3. 标题、摘要和命名标记反映查询时的状态。建空话题、确认归属、重交、改名、换入换出和回查都不产生交互增量。
4. 调用方登记完结果后才能用返回游标继续，失败从原起点重查。重查可再次见到同一话题，按位置核对即可。话题库不保存读者进度。`indexed_offset` 还包括建题和元信息更新，只服务于存储恢复。

### 3.3 `topic.read_interactions` 只读明确指定的整轮范围

每段由 `(topic_id, first, last)` 给出，位置从 1 起，两端都包含。局部方法接收同一 Workspace 下的非空范围元组 `ranges`。单段用 `(("A", 9, 13),)`，多个候选的末轮用 `(("A", 13, 13), ("B", 4, 4))`。一次请求只交给话题线程一次，按输入段顺序、段内位置递增返回扁平的 `tuple[TopicInteraction, ...]`。每轮自带话题和位置，无须再包装一层快照。

逐段经 `TopicState.read` 复用 `TopicStore.read` 的连续性与原文校验，保留原始标识、来源会话、参与者、事件序号、结局和附件引用。未知话题返回 `ResourceNotFoundError`，空请求、倒序、零起点和越界按 `ValueError` 拒绝。空话题没有合法的非空范围。索引不符时沿用重建后重读一次的规则，仍失败则报告存储错误。任一段失败都不交付部分结果，不自动截短或追到最新。

## 4. 使用方怎样组合结果

[TopicManagementService](../../src/hivememory/patchouli/application/topic_management_service.py) 保留 `IdentityScope` 检查，取出目标归属后只经 `PatchouliBus` 请求。应用服务负责现有公开返回值的组装，不持有使魔、运行时或 Store。后台读者可经同一组局部查询自行取材，不经过前台快照。

### 4.1 池内候选与管理页

公开 `patchouli.public.topic.list_active` 先查 `pool`，按 `include_empty` 过滤并保持最近访问在前。为每个非空话题取概况中的末轮位置 `n`，把全部 `(topic_id, n, n)` 合成一次范围读取。无须取原文时省去第二次请求。池里有五个候选也至多交给话题线程两次。

应用服务沿用当前 `TopicSnapshot` 的组装规则。保留末轮用户消息、助手回复、展示节选、原轮号、所用模型和更新时间，兼容没有用户请求的首轮。空话题没有末轮，展示时间取建立时间。来自记忆加工的字段继续为 `None`。`pool` 查询固定按最近访问排序，原有的 `include_empty` 由应用服务处理，移除仅在局部使用的 `sort_by_recency`。

### 4.2 选中话题的近期上下文

公开 `patchouli.public.topic.get_data` 先查 `by_id`。不存在或返回归属不符时仍返回 `None`，不读原文。空话题或 `recent_limit ≤ 0` 时只交付元信息和空交互序列。否则以概况中的 `n` 为末端，读取 `max(1, n - recent_limit + 1)` 至 `n`，组装原有的 `TopicRecentInteractions`。池外话题仍可按已知标识读取。[Gateway 的两次公开调用](../../src/hivememory/gateway/context.py)及管理页的数据结构都保持不变。

**一次公开读取以取得概况时的事实为准。** 两次请求之间即使有换出、命名或追加，也保留第一次返回的成员、顺序、标题和位置。原文只追加，按固定位置读取就能与概况对齐。第二次请求被拒或取材失败时按现有错误语义失败，不返回缺少末轮的快照，也不重新查询后扩大范围。

### 4.3 后台核对

重启后枚举已有话题库，逐库取 `all`。即使没有新请求，也能从概况发现池外的 A 已经到了第 13 轮。若核对时 A 只到第 10 轮，随后按 `changed` 从核对时的末端接续一次即可。读者自己知道只整理到第 8 轮，所以还要取回初次核对时就已存在的第 9、10 轮。最终取 A9～A13，后来追加的 A14 留给下一次检查。这里验证查询可以组合，不启动定时任务，也不要求有短期库。

## 5. 运行、存储与兼容

### 5.1 物理话题库由存储层管理

**Workspace 决定话题的归属和业务状态的隔离范围，物理上怎样分库由存储层决定。** 现在每个 Workspace 一份物理库：话题根目录下一个以归属摘要命名的目录，其中有 `records.jsonl`、`topics.db` 和 `store.lock`。这套规则集中到 `memory_library/topics/` 新增的 `TopicStores`。[TopicStore](../../src/hivememory/memory_library/topics/store.py) 仍是一个 Workspace 的库，名称与单库读写不变。

| 负责方 | 持有的状态 | 承担的操作 |
|---|---|---|
| [TopicRuntime](../../src/hivememory/patchouli/topics/runtime.py) | 话题线程、在途操作与命名任务、一份 `TopicStores`、按完整 `WorkspaceIdentity` 索引的 `TopicState` | 准入、调度、把同一归属的话题状态交给一次操作、启动与收尾 |
| [TopicState](../../src/hivememory/patchouli/topics/state.py) | 本 Workspace 的 `TopicStore`（还没有库时为空）、待交付的交互归属、话题池 | 确认与复用归属、接收交互、话题池的访问与恢复、还没有库时的回答与首次新开 |
| `TopicStores` | 话题根目录、已打开的 `TopicStore` 及其归属 | 目录规则、旧版日志检查、打开已有库与首次建库、枚举、逐库关闭 |
| `TopicStore` | 一个 Workspace 的原文、索引与目录锁 | 单库的读写、校验与恢复，从首条建立记录读出归属 |

`TopicStores` 的操作都在话题线程上执行：

- 构造时检查话题根目录，下面直接留有旧版按话题保存的日志时拒绝，不读取、移动或改写这些文件。
- `open(workspace)` 交回这个归属的库。已打开的直接交回；目录存在就打开并登记，首次建库失败留下的目录也照此打开；目录不存在时返回 `None`，不建目录、锁文件或索引。
- `create(workspace, topic_id, initial_request)` 在这个归属的目录中建库，以这个话题为首条建立记录，成功后登记。
- `list_workspaces()` 列出建过的库，见第 5.2 节。
- `close()` 逐库关闭索引与原文文件并释放目录锁，某个库关闭失败时记录后继续释放其他库。

运行时只在一个 Workspace 的话题状态还没有库时向 `TopicStores.open` 要库，再以这个库和绑定了归属的 `create` 建立新的话题状态。还没有库的状态没有待交付登记，话题池也是空的，换掉它不丢东西。运行时不计算路径、不判断目录是否存在、不读首条记录，也不管理锁。`TopicState` 不知道自己属于哪个 Workspace，也不再负责关闭库。

**无库、空话题和打不开库要分清。** 无库时按第 3 节的空结果或未命中规则回答，不建目录。已有空话题时，话题可查，轮数为零，库可枚举。目录已存在却打不开时照常报错。首次建库失败留下目录后，下一次访问按已有目录打开：首条记录完整就核对并接续，首条不完整就报告存储错误，不覆盖目录，也不重复建题。

### 5.2 `topic.list_workspaces` 只列实际建过的库

每次收到枚举请求时，运行时在话题线程上调用 `TopicStores.list_workspaces()`。存储层重新检查话题根目录，按目录名排序返回完整归属。根目录尚不存在时返回空。检查目录名为 32 位小写十六进制摘要或含有 `records.jsonl` 的直接子目录，避免把缺失原文或被错误改名的库漏掉。

1. 已打开的目录直接用 `TopicStores` 打开它时核实的归属，避免对同一目录再次加锁。对于未打开的目录，由 `TopicStore` 复用目录锁和首条记录解码，读取 `records.jsonl` 第一条完整的建题记录，取得完整归属后释放临时句柄和锁。此时无需打开每份 SQLite 索引。
2. 存储层沿用 `owner_user_id`、`workspace_key`、`workspace_id` 以零字节分隔后取 SHA-256 前 32 个十六进制字符的规则，重新计算目录名并核对。真正打开该库时仍重新校验首条记录的完整归属和索引。目录摘要只用于定位，不能据此构造身份。
3. 不缓存枚举结果。只查询过、从未建库的归属不计入，已建立空话题的库和运行中新建的库均计入。运行中不支持从外部替换已打开的库。

目录残缺、首条记录无效或读取失败时报告 `StorageReadError`，归属不符时报告 `WorkspaceMismatchError`，锁被占用时沿用 `ResourceUnavailableError`。本次枚举失败，不返回残缺的清单，不以空库覆盖。已经知道归属的其他库仍能单独查询。诊断只含目录标识、阶段和原因，不记录原文。

### 5.3 启停、并发与成本

**启停。** 启动时运行时开启话题线程，在线程上建立 `TopicStores`。根目录下留有旧版日志时启动失败，线程随之关闭。关闭时先拒绝新的外部操作，等已接纳的确认与接收收尾，再停止命名并等已交出的存储操作结束，最后在原线程调用一次 `TopicStores.close()`，清空话题状态后退出线程。

**准入与取消。** 单库读取走 `TopicRuntime.run`。枚举复用同一线程的有界交接与完成登记，直接提交存储层的枚举，不制造占位身份。所有局部查询遵守外部查询的准入规则。满额或关闭时按 `ResourceUnavailableError` 拒绝，沿用 `capacity_rejected` 和 `shutting_down`。调用方取消或超时只结束等待，取消照常传播。操作结束才释放名额。纯读不确认归属、不刷新访问、不换入、不触发命名或建题通知。

**偏移索引。** 在 `topics.db` 的 `interactions(record_offset)` 上增加普通索引，服务末端定位与起点之后的顺序扫描，只在新建和重建时创建。格式版本不变，打开已有索引时不补建，也不因缺少这个索引触发重建。查询结果不依赖它，缺少时只是逐行扫描。已有的话题索引只在开发实例和回放目录中，重建后自然带上。`records.jsonl` 的记录、顺序和格式不变，偏移量只在存储内部使用。真正丢失或重建索引时，仍按原规则从原文恢复，近期话题表可能为空。原标识和范围仍然有效。

**成本与限制。** 枚举要为尚未打开的库读首条记录，首次概况要遍历本库话题。这些操作和大段回读会占用话题线程。枚举仍会检查根目录。已知归属的增量查询直接在该库按起点查索引，无须枚举目录或重列全部话题。单次增量的扫描量随两次检查之间的追加增长，暂不设页长。验收时区分冷启动和健康库的日常读取，核对查询路径与实际读取的原文字节。

健康库打开后，各范围的概况都只查索引。固定范围只读所指原文。公开读取从一次线程交接变为至多两次，第二次也可能遇到容量限制。通过批量回读控制交接次数，不为每个候选单独发请求，也不为拼装前台结果长期占用线程。

## 6. 分阶段实施与验收

三个阶段在同一 PR 内分别提交。每阶段验证后交 owner 验收，通过再继续。测试扩展归属层的现有文件。

### 阶段一，话题库能按追加位置返回增量概况

交付共用的概况模型、首条建题记录的归属读取、全库交互末端、起点之后的增量合并及偏移索引。同步概况类型的现有引用与回放工具。复用现有单题、全库和闭区间回读。此时仍由原有局部路由服务前台。

- 在[索引与存储单测](../../tests/unit/memory_library/topics/)核对同秒与时钟回拨、空库、起点失效、元信息更新，以及没有新增时游标不变。重点验证同一话题的多轮合为一条概况，轮数与末轮时间取读取时的末轮，游标与概况取自同一次读取。
- 在[真实库集成测试](../../tests/integration/memory_library/topics/test_store.py)验证另行重建后从原标识取得相同的增量结果和原文。核对正常概况查询不读正文、范围回读只读指定记录，残缺目录不被覆盖。
- 运行 `pytest -q tests/unit/memory_library/topics tests/integration/memory_library/topics tests/integration/hivememory_lab/replay/test_topics.py`。撤销本阶段提交即可退回旧读取。多出的辅助索引可留在原处，旧代码仍能打开，无须还原数据。

### 阶段二，局部读取收束，公开读法保持兼容

在同一阶段完成运行时枚举、使魔、局部声明与绑定、应用服务组装、所有局部调用方及测试迁移。公开路由及调用方继续按原签名读取。验收不依赖命名模型、短期库、中期记忆或外部服务。

- [运行时](../../tests/unit/patchouli/topics/test_runtime.py)与[话题使魔](../../tests/unit/patchouli/services/test_topics.py)核对冷启动、运行中新库、空状态、枚举失败后重查、单库隔离、拒绝、取消与关闭。用可控交接制造并发，不靠固定等待。
- 将旧使魔测试中关于候选、节选、空话题和最近 N 轮的断言移到[应用服务](../../tests/unit/patchouli/application/test_topic_management_service.py)及[真实话题访问链路](../../tests/integration/patchouli/test_topic_access_chain.py)。用 [`open_topic_services`](../../tests/helpers/topics.py) 走通第 4 节，核对两次读取之间出现追加、换出和改名时的结果，以及批中一段失败、越域、缺失、读取不改变池顺序等边界。
- [装配测试](../../tests/unit/patchouli/runtime/)覆盖实际挂载的六项话题能力。同步[访问边界测试的局部绑定](../../tests/integration/workspace/test_application_access_boundary.py)，清理[系统验收夹具](../../tests/e2e/system/conftest.py)里对旧局部列表的引用。用[交互重发场景](../../tests/integration/patchouli/test_workspace_interaction_retry.py)复查首次归属和接收结果。

```bash
pytest -q tests/unit/patchouli/topics tests/unit/patchouli/services/test_topics.py tests/unit/patchouli/runtime tests/unit/patchouli/application/test_topic_management_service.py tests/unit/patchouli/test_patchouli_system.py
pytest -q tests/integration/patchouli/test_topic_access_chain.py tests/integration/patchouli/test_bus_route_arguments.py tests/integration/patchouli/test_workspace_interaction_retry.py
pytest -q tests/unit/gateway/test_context_provider.py tests/unit/server/routers/test_topics.py tests/integration/workspace/test_application_access_boundary.py tests/integration/system/test_import_bus_submission.py
uv run --no-sync mypy --warn-unused-ignores src scripts/typecheck_bus_routes.py
```

提交 `3b8a953e` 有两项既有检查缺口。全量类型检查在 [Workspace 话题句柄读取](../../src/hivememory/workspace/capability/backing.py)报告缺少 `recent_limit` 和返回类型仍为 `TopicData` 两处错误。`pytest --collect-only tests/e2e/system` 因夹具导入已移除的 `InteractionSubmissionQueue` 而失败。实施前后单列基线差异，局部读取与应用服务迁移不得新增错误，不借此恢复交互队列或扩大前台权限。

整体撤销本阶段提交即可恢复原局部路由、使魔和应用服务。已验收的存储能力保留，原文与话题归属无需回滚。

### 阶段三，物理话题库的管理下沉到存储层

**交付结果。** 外部行为不变，第 2 节六条局部路由的名称、签名、返回值和错误语义都不变。`TopicRuntime` 只负责准入、调度、话题状态与启停。目录规则、旧版日志检查、打开已有库与首次建库、首次建库失败后的重开、枚举与逐库关闭集中到 `TopicStores`（第 5.1 节）。

**改动边界。** 在 `memory_library/topics/` 新增 `TopicStores`，从运行时迁入 `workspace_directory_name`、目录识别与核对、`_open` 中的打开与建库、`_list_workspaces`、旧版日志检查与逐库关闭。运行时只保留话题状态还没有库时向存储层要库的一处判断。`TopicState` 只删去 `close`。不改 `TopicStore` 的名称和单库读写，不改操作签名，不改使魔、命名、应用服务和路由，也不为 `TopicStore` 增加“尚未建库”的状态。[回放工具](../../src/hivememory_lab/replay/topics.py)直接使用单库和话题状态，不受影响。

**验收与回退。**

- **存储层。** 为 `TopicStores` 新增以模块命名的单元测试，作为目录规则、打开与首次建库、建库失败后按已有目录打开、旧版日志、枚举和逐库关闭的权威测试。枚举覆盖已打开与未打开的库混合、残缺目录、改名目录和只查询过的归属。这些用例从[运行时测试](../../tests/unit/patchouli/topics/test_runtime.py)迁入，运行时不再保留同一组矩阵。
- **运行时。** [运行时测试](../../tests/unit/patchouli/topics/test_runtime.py)保留名额、取消与关闭，以及首次建库失败后重试的代表用例，确认还没有库的状态会交给存储层重开。枚举只保留与其他操作共用名额一项。[话题状态测试](../../tests/unit/patchouli/topics/test_state.py)随 `close` 的删除调整夹具。
- **结构。** 交付时用 `rg` 确认 `src/hivememory/patchouli/topics/` 中不再出现目录名、原始记录文件名与目录锁。
- **回退。** 物理格式不变。撤销本阶段提交即可退回阶段二，本阶段写入的原文、索引与近期顺序照常打开。

```bash
pytest -q tests/unit/memory_library/topics tests/integration/memory_library/topics tests/integration/hivememory_lab/replay/test_topics.py
pytest -q tests/unit/patchouli/topics tests/unit/patchouli/services/test_topics.py tests/unit/patchouli/runtime
pytest -q tests/integration/patchouli/test_topic_access_chain.py tests/integration/patchouli/test_workspace_interaction_retry.py tests/integration/workspace/test_application_access_boundary.py tests/unit/architecture
uv run --no-sync mypy --warn-unused-ignores src scripts/typecheck_bus_routes.py
```

另跑一次 CI 等价的快速集，失败项与阶段二记录的基线逐项对照。

## 7. 整体验收与收尾

组合后重跑三个阶段的检查。用同一隔离库验证前台候选、选中话题近期上下文、重启后发现池外 A、从末端发现变化和 A14 到来后精确回读 A9～A13。再重启，重发 A13 仍只得到首次归属。增加无关历史时，池内读取量只随候选和末轮材料变化，日常增量只检查起点之后的索引。

通过[晋升门禁](../DOCUMENTATION.md#27-开发分支设计稿晋升门禁)后，在 [Patchouli](../patchouli/README.md) 说明六项局部能力、应用服务的组合读取和运行时的职责，在[记忆存储层](../patchouli/memory-library.md)说明 `TopicStores` 怎样管理按 Workspace 分开的物理话题库（目录规则、打开与首次建库、枚举与关闭），以及概况、游标与偏移索引。[首次建库失败的 Todo](../todo/topic-store-atomic-first-build.md) 的代码入口改指存储层。复查公开契约及帮助文档保持有效。按 [Plans 规则](./README.md#离开本目录)更新依赖、索引和路线图，登记收尾并移除本计划。

## 8. 实施与收尾记录

起始提交为 `dev/memory-redesign` 上的 `bd3fc5b4`。

- **阶段一**：已实现并验证，owner 已验收（提交 `43138eb1`）。`TopicOverview` 移入核心话题模型；`TopicStore` 增加首条建立记录的归属读取、最后追加的一轮与某一轮之后的增量概况，新建和重建的索引带偏移索引。阶段命令 84 项通过；全量 mypy 只有起始提交已有的两处 `backing.py` 错误；临时改坏起点边界、末端与增量排序，新测试均变红。
- **阶段二**：已实现并验证，owner 已验收（提交 `d8779777`）。话题运行时每次重新检查根目录列出话题库；局部话题路由收束为六项，撤下局部 `topic.list_active` 与 `topic.get_recent_interactions`；应用服务由概况与按位置回读组装两项公开读取，签名不变。本阶段的三组测试共 135 项通过；快速集 3838 项通过，失败的 9 项都是预检索相关用例，在阶段一提交上同样失败；全量 mypy 仍只有两处基线错误。系统验收夹具仍因导入已移除的交互队列无法收集，本阶段只删去它对旧局部列表的引用，并按 ruff 调整那行导入的位置。临时改坏末轮回读范围、已打开库的复用与池内顺序，新测试均变红。
- **阶段三**：已实现并验证，等待 owner 验收。新增 `TopicStores`，运行时的目录规则、旧版日志检查、打开与首次建库、建库失败后的重开、枚举与逐库关闭全部迁入；运行时只在话题状态还没有库时向它要库，`TopicState` 删去 `close`。三组测试共 245 项通过；快速集 3841 项通过，失败的 9 项与阶段二记录的基线相同；全量 mypy 仍只有两处基线错误；`patchouli/topics` 的源码中不再出现目录名、原始记录文件名与目录锁。临时改坏运行时重新要库的条件、未建库时的目录判断与关闭时的单库失败处理，新测试均变红。
