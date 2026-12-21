---
title: TopicSnapshot 的解构与消费者适配
status: active
owner: patchouli
scope: topic-snapshot-decomposition
depends_on: []
updates:
  - docs/architecture/data-model.md
  - docs/architecture/short-term-memory.md
  - docs/patchouli/README.md
  - docs/contracts/routes-and-events.md
  - docs/contracts/subsystem-contracts.md
  - docs/gateway/analysis.md
  - docs/gateway/workflow.md
  - docs/frontend/management-views.md
  - docs/help/history-import.md
  - docs/help/setup.md
  - docs/ROADMAP.md
code_paths:
  - src/hivememory/core/models/topic.py
  - src/hivememory/patchouli/application/topic_management_service.py
  - src/hivememory/patchouli/contracts/public_routes.py
  - src/hivememory/patchouli/contracts/topic_management.py
  - src/hivememory/patchouli/runtime/bridge.py
  - src/hivememory/patchouli/services/short_term.py
  - src/hivememory/gateway/context.py
  - src/hivememory/gateway/workflow/topology.py
  - src/hivememory/engines/gateway/topic_router.py
  - src/hivememory/workspace/capability/root/topic.py
  - src/hivememory/server/routers/topics.py
  - src/hivememory/server/models/topic.py
  - frontend/src/services/topicApi.ts
  - frontend/src/stores/topic/topicStore.ts
  - frontend/src/components/memory/TopicPool.tsx
  - src/hivememory_lab/eval/history_import.py
related_contracts:
  - docs/architecture/data-model.md
  - docs/contracts/routes-and-events.md
  - docs/contracts/subsystem-contracts.md
  - docs/gateway/analysis.md
related_ideas:
  - docs/ideas/memory-read-side.md
last_reviewed: 2026-12-21
---

# TopicSnapshot 的解构与消费者适配

## 1. 列出话题池时，要读多少进展

话题 A 已收到 14 轮交互，写成的 3 条进展覆盖至第 13 轮。Gateway 准备路由候选时只需第 3 条。话题池列表要显示“3 条进展”，点开 A 才需要看三条全文和第 14 轮的节选。第 14 轮即使已排队，在第 4 条写成前仍算未整理。

目前 [Gateway](../../src/hivememory/gateway/context.py) 和 [Workspace 管理入口](../../src/hivememory/workspace/capability/root/topic.py)共用 [`patchouli.public.topic.list_active`](../contracts/routes-and-events.md#24-patchouli-tasks--profiles--topics--readiness)。[话题应用服务](../../src/hivememory/patchouli/application/topic_management_service.py)已按池中顺序取回概况和末轮，但 [`TopicSnapshot`](../../src/hivememory/core/models/topic.py) 仍沿用旧 `TopicData` 的整份进展记录、未整理轮次和沉淀状态等字段，开发线上这些字段留空。

直接填回整份记录，每次路由都要读完池中所有话题的进展。只往 `progress_record` 填入末条，[话题池](../../frontend/src/components/memory/TopicPool.tsx)和 [Lab](../../src/hivememory_lab/eval/history_import.py) 又会按数组长度把 3 条算成 1 条。[短期库](../patchouli/memory-library.md#11-短期进展条目)已经支持按编号读回进展，可以让列表只取末条，详情独立取回指定话题的完整记录。

## 2. 话题与进展各自保存，组合结果按需派生

**能从已有事实确定性派生、没有独立生命周期的数据，只在读取时计算。** 话题系统保存元信息与原始交互，短期库保存当时写成的进展。条数、已覆盖位置、未整理轮数与节选随请求取得，不回写话题，不额外建表或维护跨请求缓存。交互追加和进展写成时，双方都无须通知对方更新概况。

两个结果复用 [`TopicOverview`](../../src/hivememory/core/models/topic.py)。它已经包含话题身份、归属、标题、摘要、建立时间、命名状态、交互轮数与末轮接收时间。列表项和详情各自持有本次取得的概况，彼此没有继承或包含关系。返回后结果不可变，再次读取时重新组装。

### 2.1 活跃话题列表项

`TopicListItem` 替代 `TopicSnapshot`。它由 Gateway 的路由引擎直接使用，类型放在 Core。列表沿用话题池次序与 `include_empty` 筛选规则。每个话题至多取末轮交互和末条进展。

```python
@dataclass(frozen=True)
class TopicListItem:
    overview: TopicOverview
    last_turn_excerpt: TopicTurnExcerpt | None
    progress_count: int | None
    latest_progress: str | None
```

进展从 1 连续编号。取末条的 `entry_number` 作为条数，取 `text` 作为末条完整正文，由 Gateway 与前端各自节选。末轮节选独立于进展覆盖情况，即使全部交互都已整理，路由仍能看到最新一轮。

### 2.2 单个话题详情

`TopicDetail` 是管理读取的结果，定义在 [Patchouli 的话题契约](../../src/hivememory/patchouli/contracts/topic_management.py)中。凭话题标识即可独立取得，不要求先列出话题池。

```python
@dataclass(frozen=True)
class TopicDetail:
    overview: TopicOverview
    last_turn: TopicLastTurn | None
    model_used: str | None
    progress_entries: tuple[ProgressEntry, ...] | None
    unrecorded_turns: tuple[TopicTurnExcerpt, ...] | None
```

直接使用短期库的 `ProgressEntry`。第 3 条的编号为 3，覆盖第 9～13 轮，依据和写成时间都在条目中。已覆盖位置取末条的 `last_position`，没有条目时为 0。`unrecorded_turn_count` 是只读派生属性，用交互轮数减去已覆盖位置。它与实际展开的节选数可以不同。

| 读取时短期记忆的状态 | 列表的条数与末条正文 | 详情的进展 | 未整理轮数与节选 |
|---|---|---|---|
| 短期停用或开库失败 | `None`、`None` | `None` | 两者均为 `None` |
| 库可读，尚无进展 | 0、`None` | `()` | 全部轮次，最近至多 3 轮 |
| A 有 3 条，覆盖到第 13 轮 | 3、第 3 条正文 | 第 1～3 条 | 1 轮，第 14 轮 |
| 第 4 条写成，覆盖到第 14 轮 | 4、第 4 条正文 | 第 1～4 条 | 0 轮，`()` |

不再单设短期概况。未整理只说明已有进展的覆盖范围。没有写作者、正在排队或暂停加工时都按已写成的记录计算，不推断将来何时写成。两种模型都不携带累计 token、未沉淀标志或队列状态。

## 3. Patchouli 怎样组装一次读取

按[公开结果的组装原则](../patchouli/README.md#公开结果由谁组装)，`TopicManagementService` 在获准的 Workspace 内经局部总线取材。复用话题与短期记忆的现有能力，不增加面向 Gateway、页面或 Lab 的使魔方法、运行时状态或局部路由。

1. **先确定话题范围。** 列表用 `topic.list_overviews("pool")`，详情用 `"by_id"`。核对归属后，以这次概况为准固定成员、次序、标题和交互末轮 `T`。按 ID 读取允许普通换出的话题，不刷新访问、不换入、不触发加工。
2. **只取需要的进展。** 列表对每个列出的话题调用 [`short_term.read_entries`](../../src/hivememory/patchouli/services/short_term.py)，传 `first_entry=-1`。详情只对指定话题省略两端，按编号取得完整进展。两者都不查询已安排位置。
3. **按固定位置回读交互。** 列表沿用一次批量回读各非空话题末轮的做法。详情取第 `T` 轮和未整理范围内最近至多 3 轮，重叠只取一次。没有进展资料或已经全部覆盖时仍取末轮。空话题不取交互，`last_turn`、`last_turn_excerpt` 与 `model_used` 均为 `None`，短期库可读时未整理轮数为 0、节选为 `()`。
4. **分别表达末轮。** 节选取用户消息与[最后一条助手消息](../../src/hivememory/core/models/interaction.py)，沿用 `topic_excerpt`。详情的 `last_turn` 保留用户消息与 `turn_reply_text` 拼接的全部助手正文，模型名来自该轮，未知时为 `None`。缺少用户消息时用户侧为空，保留该轮。即使末轮也在未整理节选中，两种表达各自保留。

### 3.1 并发追加与读取失败

列表与详情是两次独立观察。列表看到 3 条，打开详情时第 4 条已经写成，详情就显示 4 条。一次请求内不因后来换出、改名或追加交互改变已经取得的概况。进展可以晚于概况写成，前提是它覆盖的轮次未超出 `T`。末条越过 `T` 有两种来源：一次请求内，概况取得之后新的一轮到达并写成进展；或者短期库与话题时间线分别从备份恢复，进展覆盖到时间线上没有的轮次（[短期记忆](../architecture/short-term-memory.md#7-保存与重启)第 7 节）。两种情况都只把该话题的进展部分标为未知并记录诊断，不能拼入未来轮次、截断一条进展或把负数改成 0。前一种在下一次请求重新取材时消失，后一种持续到数据修复。

- 短期停用或未能开库时，按第 2 节交付话题自身的资料。只识别短期读取的 `short_term_disabled` 和 `short_term_storage_unavailable` 两种拒绝。没有写作者仍可读。
- 话题或进展实际读取失败、关闭中拒绝、授权失败、取消和契约错误沿既有路径传播。不能把故障解释成空话题池、零条进展或已整理完毕。Gateway 保留[既有的可恢复错误处理](../gateway/analysis.md#2-两阶段话题上下文)。

## 4. 公开契约与消费者一起切换

### 4.1 两个独立的读取入口

在 [Patchouli 公开契约](../../src/hivememory/patchouli/contracts/public_routes.py)声明类型，经[公开桥接](../../src/hivememory/patchouli/runtime/bridge.py)绑定应用服务。保留 `patchouli.public.topic.get_data` 供查询分析取 `TopicRecentInteractions`，保留 `read_history` 供 Agent 阅读 `TopicReading`，两条链路不经过管理详情。

| Patchouli 公开路由 | 参数与结果 | 管理端 HTTP 入口 |
|---|---|---|
| `patchouli.public.topic.list_active` | 保留 `identity_scope`、`include_empty=False`，返回 `tuple[TopicListItem, ...]` | `GET /api/v1/topics`，保留外层 `topics` 数组 |
| `patchouli.public.topic.get_detail` | `identity_scope`、`topic_id`，返回 `TopicDetail` | `GET /api/v1/topics/{topic_id}`，返回单个对象 |

[管理请求](../../src/hivememory/server/routers/topics.py)分别经 [Workspace root API](../../src/hivememory/workspace/capability/root/topic.py) 在入口授权一次，取得 scope 后经全局总线调用。Patchouli 对不存在和不属于该 Workspace 的目标统一报告 `ResourceNotFoundError`，HTTP 返回 404。保留入口授权错误。详情可读不赋予指定路由、结算或丢弃的权限。

[HTTP 响应](../../src/hivememory/server/models/topic.py)只投影允许交付的字段，不序列化整个 `overview`、Workspace 身份或内部路由节选。两端沿用 `topic_id`、`topic_title`、`topic_summary`、`block_count`（交互轮数）和 `last_update`（末轮接收时间，空话题用建立时间）。

- 列表增加 `progress_count` 与 `latest_progress`。详情独有 `last_turn`、`model_used`、`progress_entries`、`unrecorded_turn_count` 与 `unrecorded_turns`。不可用与空集合分别编码为 `null` 与 `[]`。
- 进展传递原编号、正文、写成时间、起止位置、首末交互标识和末事件序号。直接使用 `first_position`、`last_position`，撤掉按相邻条目差值反推覆盖范围的转换。

这是一次[契约变更](../contracts/subsystem-contracts.md#9-兼容与变更)。列表撤下原有详情字段与无来源的统计字段，调用方同步迁移，不再用 `progress_record` 表达局部内容。移除旧 `TopicSnapshot`、导出和 `TopicData.to_topic_snapshot()` 投影。[旧日志回读](../../src/hivememory_lab/legacy/topic_log.py)与未接入的生成代码仍使用旧 `TopicProgressEntry`，保留其原有数据语义。

### 4.2 路由与管理页

- [Gateway](../../src/hivememory/gateway/context.py) 校验不可变列表项序列。候选校验、指定话题与上一话题的匹配从 `overview.topic` 取得标识。[路由引擎](../../src/hivememory/engines/gateway/topic_router.py)沿用原有顺序、标题、摘要和末轮节选，自行节选 `latest_progress`，不请求详情。
- [会话标题](../../frontend/src/hooks/useTopicTitles.ts)、[话题选择器](../../frontend/src/components/chat/TopicPicker.tsx)和列表只用列表项。卡片用条数显示进展，用末条正文作[副标题](../../frontend/src/utils/topicPool.ts)，缺少时用话题摘要。
- [管理页](../../frontend/src/components/memory/TopicPool.tsx)在选中话题或刷新时只读当前选中项的详情。按编号展示进展和原文范围，区分未整理总轮数与展开的节选数。删除根据停顿阈值承诺“稍后会写进展”的文案，不因进展可读就认定加工可用。列表与详情都不再提供累计 token 与未沉淀标志，卡片与信息栏的 token 数和按沉淀阈值估算的“约 N 分钟后沉淀”一并删除。
- [前端状态](../../frontend/src/stores/topic/topicStore.ts)分开管理列表与当前详情的载入和错误。选择或 Workspace 改变后清除旧详情，同一选择只接收最近一次请求的结果。详情失败保留列表，列表刷新后沿用现有选中规则，不能把迟到的详情套在其他话题上。

### 4.3 Lab 保存观察当时的结果

[历史导入](../../src/hivememory_lab/eval/history_import.py)需要重现当时的观察。后续运行无法从当前状态还原哪个话题何时在池中，这份[实验记录](../help/history-import.md#7-结果)由 Lab 自己保存。

- `turns.jsonl` 直接用列表中的 `progress_count` 写每轮统计，沿用既有输出键。遍历话题的 [Lab 实例](../../src/hivememory_lab/instance.py)仍只取标识。
- `topics.jsonl` 保留最后一次看到的列表资料和当时的全部进展，沿用导出字段 `progress_record`，其中的条目改用短期库的形态：原编号、正文、写成时间、起止位置、首末交互标识与末事件序号。进展写成后不变、编号连续，所以导入结束时对条数大于 0 的话题各读一次详情，保留前 N 条（N 为最后一次在列表中看到的条数），就与当时看到的一致，导入过程中不逐轮读详情。标题和轮数仍取自列表。条数为 0 时写 `[]`，未知时写 `null`。若无法取得已观察到的完整前缀，明确报告该次导出失败，不能将缺失部分当作空记录。
- 换出后只更新 `resident`，保留上次的条数和 `last_seen_after`。导入结束时读到的详情只用来补齐这些条数内的正文，此后写成的条目不进入导出。已有导出文件仍可查看，查看页只用其中的标题，无须改写。

## 5. 分阶段实施与验收

按[阶段验收规则](./README.md#分阶段实施与验收)逐阶段验证、提交并等待验收。先增加独立可用的详情，再同时收缩列表与迁移其余消费者。两阶段都不改话题时间线与短期库的格式，按逆序撤销对应提交即可回退，已有进展与 Lab 历史文件原样保留。

### 第一阶段　按 ID 查看单个话题

打通 `TopicDetail`、应用服务、公开路由、root 授权、HTTP 及管理页详情。列表暂时保留原契约，Gateway 和 Lab 照常工作。只访问详情即可核对第 2 节的所有覆盖状态。

- [应用服务](../../tests/unit/patchouli/application/test_topic_management_service.py)验证末轮的两种表达、没有用户消息、空话题、未整理超过 3 轮、短期不可用与读取失败。[真实话题链路](../../tests/integration/patchouli/test_topic_access_chain.py)核对换出后按 ID 读取不改变池与次序，概况取得后的新交互不混入结果。
- 验证进展越过 `T`。话题时间线只有 14 轮，短期库中预置的末条覆盖到第 15 轮时，详情仍展示第 14 轮，进展和未整理部分均为未知且有诊断。用预置数据代替在两次读取之间插入写作，结果确定，请求内并发写成的情形走同一分支。
- [root 授权](../../tests/integration/workspace/test_root_api_authorization.py)与 [HTTP](../../tests/unit/server/routers/test_topics.py)核对未授权时不触达下游、跨 Workspace 隔离和响应字段。[前端](../../frontend/tests/topic-pool.test.mjs)验证切换与刷新时的迟到响应、出错与空记录。

### 第二阶段　切换列表与其余消费者

同一阶段切换 `list_active` 的类型、[公共契约测试](../../tests/unit/system/contracts/test_public_routes.py)、Gateway、HTTP 列表、前端与 Lab，清理旧投影及其测试。回退本阶段后第一阶段的独立详情仍可用。

- 以多条进展和多轮交互验证列表只读末条与末轮，整份历史留给详情。[Gateway](../../tests/unit/gateway/test_context_provider.py) 与[路由渲染](../../tests/unit/engines/gateway/test_topic_router.py)验证新类型、候选顺序、空话题策略和提示词节选。用列表请求验证前端标题与副标题不依赖详情。
- 用 Lab 的导入与查看路径验证换出与旧导出回读。最后一次在池中看到 A 时有 3 条进展，第 4 条在 A 换出之后写成，导入结束读详情时已有 4 条，导出仍只保留前 3 条全文，A 标为不再驻留。

**整体验收复用第 1 节的话题 A。** 列表与详情在第 4 条写成前后分别显示 3 条和 4 条，未整理轮数从 1 变为 0。此前取得的列表项保持不变，下一次路由看到第 4 条。无写作者重启仍能读取，停用短期记忆后话题本身仍可列出和查看。核对跨边界测试、总线路由静态检查、前端测试与构建后，按实际结果更新 `updates` 所列文档。

本次不改变话题池换入换出、路由算法、进展生成与存储、中期记忆装配或 Agent 的原文阅读。面向 Agent 的组合交付、工具句柄、预算和续读仍在[记忆读取链路](../ideas/memory-read-side.md#36-这次交付之后读者能请求什么)中讨论。

## 6. 实施与收尾记录

从 `a6bd9751` 开始实施，代码与开发线 `2a92ebc2` 相同。PR 快速集在起点有 9 项已知失败，都依赖任务进程的预检索，开发线不装配预检索。

### 阶段一：按 ID 查看单个话题

已实现并验证，owner 已验收。

- **交付。** `TopicDetail` 定义在 Patchouli 的话题契约中，未整理轮数是它的派生属性。`TopicManagementService.get_topic_detail` 先取概况，再经 `short_term.read_entries` 取全部进展，最后一次回读第 `T` 轮与进展没有覆盖的最近至多 3 轮；短期停用或开库失败时进展三项为空值，末条越过 `T` 时同样不交付进展并以 `progress_beyond_timeline` 记下诊断，其余短期拒绝与故障照常传出。公开路由 `patchouli.public.topic.get_detail` 经桥接绑定，root API 的 `get_topic_detail` 在入口授权一次，HTTP 增加 `GET /api/v1/topics/{topic_id}`，不存在或越域时 404。管理页选中话题或刷新列表时只读当前选中项的详情，进展按编号与原文范围列出；末轮、模型与进展改取详情，标题与片段数仍取列表；还没有写成进展时只说明现状，删除了按停顿阈值预告写下一条的文案。列表契约、Gateway 与 Lab 不变。
- **验证。** ruff、black、全量 mypy（含总线路由检查）通过；PR 快速集 3966 项通过，9 项失败与起点相同。前端 eslint、构建与全部 102 项测试通过。应用服务测试核对第 2 节表中的五种状态（停用与开库失败分别验证）、末轮的两种表达、没有用户消息与模型、空话题、预置越界进展时不交付进展并有诊断、读取失败与关闭中拒绝照常传出、不存在与越域不读进展和原文。真实话题链路以真实短期库核对：换出池外的话题按 ID 读取不改变池与次序，进展取自短期库，读取期间收到的新一轮不混入。root 授权矩阵加入详情；HTTP 测试核对字段投影、`null` 与 `[]` 的区分及 404。前端测试核对详情映射、按编号的渲染、正在读取与读取失败、切换后迟到的详情被丢弃、同一话题刷新时保留旧详情、详情失败保留列表。变异检查：去掉越界核对、把所有短期拒绝当作没有进展、只回读末轮、去掉迟到响应的丢弃，各会让相应测试失败。e2e 未运行。
- **实施中确定的做法。** 末轮与节选的构造抽成列表与详情共用的两个函数，列表的结果不变。前端没有切换 Workspace 的入口，详情只随选中项与列表刷新重读；详情的类型命名为 `TopicDetailData`，避开已有的详情组件名。片段数、token 与自动沉淀的估算仍取列表，留到第二阶段随列表契约一起处理。

### 阶段二：切换列表与其余消费者

从 `50bf4999` 开始，已实现并验证，等待 owner 验收。

- **交付。** Core 的 `TopicListItem` 替代 `TopicSnapshot`，`list_active` 改为交付列表项：应用服务仍一次回读各非空话题的末轮，再经 `short_term.read_entries` 以 `first_entry=-1` 逐个话题取末条，条数取末条的编号。越过概况末轮的核对由列表与详情共用。Gateway 的候选、指定话题与上一话题的匹配改从 `overview.topic` 取标识，路由引擎自行节选 `latest_progress`。root API 与 `GET /api/v1/topics` 只交付话题资料、`progress_count` 与 `latest_progress`，撤下末轮、模型、累计 token、未沉淀标志与整份进展。删除 `TopicSnapshot`、`TopicData.to_topic_snapshot()` 及其节选函数和旧的进展响应模型。前端列表项改为条数与末条，卡片据此标出条数与副标题，删除 token 数与自动沉淀的估算。Lab 的每轮话题池统计取 `progress_count`，`topics.jsonl` 在导入结束时为有进展的话题各读一次详情，按最后看到的条数保留前缀。
- **验证。** ruff、black、全量 mypy（含总线路由检查）通过；PR 快速集 3970 项通过，9 项失败与起点相同。前端 eslint、构建与全部 97 项测试通过。应用服务测试核对列表只取每个话题的末条、条数取编号、短期停用与末条越界时为空值；Gateway、路由渲染、HTTP、root 授权与前端测试改用列表项；Lab 测试核对换出后只保留最后看到的前 3 条、没有进展与拿不到时的写法、已补齐与旧版本的行不再读详情、读不到前缀时整次导出失败。整体验收在真实话题链路与短期库上进行：第 4 条写成前后列表为 3 条与 4 条、详情未整理从 1 轮到 0 轮，话题路由的提示词读到第 4 条，不配置写作者重启后照样读到，停用短期记忆时话题照常列出与查看、进展为空值。列表改读全部进展、条数改按读到的条目计数、列表跳过越界核对、导出不截前缀，各会让相应测试失败。e2e 未运行。
- **实施中确定的做法。** 列表项不再是快照，Gateway 中的 `topic_snapshots`（候选话题、路由输入与路由引擎的参数）随之改名为 `topics`。测试共用 `make_topic_list_item` 构造列表项。整体验收中的进展直接写进短期库，写作本身由短期记忆的测试覆盖。管理页页首与空状态中介绍沉淀的文案不依赖列表字段，留待沉淀重新接入时处理。旧版本导出的话题行没有条数，导出时保持原样。
