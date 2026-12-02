---
title: 历史会话记录导入：让原始记录进入话题
status: planned
owner: system
scope: history-transcript-import-into-topics-for-routing-evaluation
code_paths:
  - integrations/hivememory/connector/core/sync.py
  - integrations/hivememory/connector/core/transcript.py
  - integrations/hivememory/connector/core/client.py
  - integrations/hivememory/connector/claude_code/reader.py
  - integrations/hivememory/connector/codex/reader.py
  - src/hivememory/patchouli/services/perception.py
  - frontend/src/stores/runs/groupRuns.ts
  - scripts/trial_instance.py
  - scripts/replay/routing.py
  - scripts/replay/routing_page.py
  - src/hivememory/system/services/import_bus/models.py
related_docs:
  - docs/system/import-bus.md
  - docs/gateway/analysis.md
  - docs/architecture/short-term-memory.md
  - docs/ideas/external-actor-registration-and-runtime-access.md
updates:
  - docs/contracts/routes-and-events.md
  - docs/components/observability.md
  - docs/architecture/short-term-memory.md
  - docs/frontend/run-view.md
  - docs/system/import-bus.md
  - docs/help/history-import.md
  - docs/help/README.md
last_reviewed: 2026-12-01
---

# 历史会话记录导入：让原始记录进入话题

## 1. 背景和问题

- **话题路由需要一条建立结果、评测结果的路线**。路由的质量要持续改进：拿一段真实的使用历史，让路由从空的话题池开始跑一遍，看每一轮落进哪个话题、话题怎样增长。
- **现在承担这件事的是[话题路由回放](../../scripts/replay/routing.py)，它的会话结构是拼出来的**：
  - 它不读原始会话记录，而是读导出的话题交互记录，再按“同一话题、写入时间相差不到 10 秒”去运行时事件里对上导入事件，才知道一轮属于哪个外部会话；对不上的轮次丢掉。
  - 回放只调用路由，不命名、不写进展记录，所以结果不能与生产直接对比；而路由读到的候选，正是命名与进展记录写出来的。
- **原始会话记录本身就带着会话结构**：哪个会话、轮次的先后、用户消息与全部事件都在里面。连接器的读取器已经能把它们解析成轮次，日常导入就是这样做的。
- **插件接入之前开始的会话从未导入**：连接器第一次登记一份会话记录时，接入之前开始的会话从末尾登记，不回填（[连接器的同步](../../integrations/hivememory/connector/core/sync.py)）。历史导入的设计约束见[外部 Actor 的接入登记与运行时访问](../ideas/external-actor-registration-and-runtime-access.md)第 3.9 节。

## 2. 目标与原则

- **目标**：把一批原始会话记录按发生的先后导入一个全新的实例，让这些轮次进入话题。导入只要做到信息进入话题：看路由的结果，顺带看进展记录，不产生中期记忆。
- **话题机制全部由生产代码执行**：路由、命名、进展记录与折叠都照生产运行；导入器只负责读记录、排顺序、逐轮提交，不模拟任何话题机制。要试另一种路由做法，就在分支上改生产代码，再导入一遍。
- **可以重复**：同一批记录可以反复导入新的实例，不同代码版本的结果可以对比。

## 3. 组成与数据流

```text
原始会话记录（一个目录）
  → 读取器解析成轮次（会话、轮次、开始时间、用户消息、事件、结局）
  → 全部会话的轮次按开始时间排成一列
  → 逐轮经 Import Bus 提交到试验实例，等这一轮应用完成、它引起的话题维护做完
  → 每轮记下落点、路由怎样确定与当时的话题池；导入结束后导出全部话题
  → 查看页面
```

## 4. 组成部分

### 4.1 读取原始记录

**设计**：

- 用连接器现有的读取器解析会话记录，规则与日常导入相同：子 Agent 的会话记录跳过，轮次的切分、结局与能力调用的归一化都不变。
- 每一轮带上它的开始时间，即开启这一轮的那个条目的时间戳。这个时间只供导入器排序，不进入导入请求。
- 输入是一个目录：可以是 harness 自己存放会话记录的目录，也可以是冻结的副本。
- 先支持 Claude Code 与 Codex，它们的读取器是 Python，和导入器同一种语言。

**现状**：读取器给出的轮次有会话标识、轮次标识、用户消息、事件与结局（[会话记录的轮次](../../integrations/hivememory/connector/core/transcript.py)）。时间只有整份会话记录的开始时间。两种会话记录的每个条目都带时间戳，开启一轮的条目也一样：Claude Code 是用户消息的条目，Codex 是 `task_started`。

**差距**：轮次没有时间。

### 4.2 排序与提交

**设计**：

- 全部会话的轮次按开始时间排成一列，逐轮提交。只有提交的先后按全局时间，一轮的请求与连接器日常提交的相同：用户消息、按同样截法截取的最近几轮、事件与结局；Agent 是这一轮所属 harness 的缺省 Agent（`claude_code`、`codex`）。
- 每提交一轮，等这一轮应用完成，再等它引起的话题维护（命名、按积量写的进展记录、折叠）做完，然后提交下一轮。这样下一轮路由读到的候选，与生产中隔了几分钟再来的下一轮读到的接近；不等的话，几周的使用在几十分钟里依次到达，路由读到的常常是还没有命名的“新建话题”。
- 等待的做法：提交返回之后，等过一次话题扫描，再等这段时间里开始的维护都有了结局，结局从试验实例的运行时事件读出；等待设上限，超过上限时记下这一轮，继续下一轮。
- 导入的轮次按收到的时刻计时：话题池中的先后不受影响，因为按导入的顺序就是按发生的顺序；停下才触发的规则在试验实例中关闭（第 4.3 节），进展记录只有按积量写的那些。
- 同一轮再次提交时，Import Bus 按交互标识查重，不会写两次，所以中断之后可以对同一个实例从头再跑。
- 导入器是 `scripts/import_history.py`，直接复用连接器的读取器、请求构造与提交客户端。

**现状**：

- 连接器按单份会话记录同步：一份之内按顺序提交，份与份之间互不等待。
- 请求由连接器构造，提交客户端返回这一轮落进的话题（[提交客户端](../../integrations/hivememory/connector/core/client.py)）。
- 一轮应用时同步开始的维护只有折叠与命名；写进展记录（按停下或按积量）由每 30 秒一次的话题扫描开始（[感知](../../src/hivememory/patchouli/services/perception.py)）。
- 三种维护只在写下或失败时发出运行时事件（`topic.folded`、`topic.progress_recorded`、`topic.named`），开始时不发；关闭时被取消的维护什么事件也不发。实例外面看不出一件维护是否还在进行。

**差距**：

- 没有跨会话记录按时间排序提交的入口。
- 维护开始时没有信号。设计：三种维护开始时也发出同一类事件，`status` 为 `started`；写下或失败时照旧发出结局。运行时事件在这里只用来控制导入的节奏，不决定任何业务结果。前端运行页不单独显示开始事件，只在结局时显示一行，与现在相同。

### 4.3 目标实例

**设计**：

- 导入一个新建的[试验实例](../../scripts/trial_instance.py)：数据根、端口与 Qdrant 都与日常实例、开发实例隔离，每次从空库开始。
- 试验实例建立时可以选择用于历史导入，这时配置覆盖另外写四项：
  - 关闭记忆提取（`patchouli.generation.extractor.enabled: false`）：沉淀时不产生中期记忆；
  - 停下才触发的两个时限（`patchouli.perception.progress_record_after_seconds` 与 `settle_after_seconds`）调到导入期间不会到达：进展记录只按积量写，结果不随导入的快慢变化；按积量的沉淀照常发生，提取关闭时它不产生记忆；
  - 话题扫描的间隔（`scheduler.tasks.perception_scan_interval_seconds`）缩短到 1 秒，导入器每轮不必等 30 秒；
  - 导入来源允许 `claude_code` 与 `codex` 两个 Agent。
- Gateway 与其余配置沿用主配置：话题池的容量、会话上下文的轮数、路由与命名的模型都与日常相同。

**现状**：

- 试验实例的导入来源只允许一个 Agent；配置覆盖只写语言、日志、模型缓存、生成模型、存储端口与结算方式。运行时事件写在数据根的 `logs/runtime-events.jsonl`。
- 关闭记忆提取后，一次性生成以空实现运行，馆长也不装配，沉淀不产生记忆（[馆长的装配](../../src/hivememory/engines/generation/librarian.py)）。

**差距**：试验实例的规格只能写一个 Agent；没有历史导入的配置覆盖。

### 4.4 结果

**设计**：

- 导入器为每一轮记一行结果：
  - 这一轮属于哪个会话、哪个 Agent、开始时间、用户消息与回复（截法与交给路由的最近几轮相同）；
  - 落进的话题（提交的返回值），以及是不是导入器第一次见到这个话题；
  - 路由怎样确定：模型选出、兜底及其原因、用户消息为空时的规则。提交是逐轮进行的，从提交到等待结束这段时间里的运行时事件只属于这一轮，不需要按时间去对；
  - 这一轮之后的话题池：每个话题的标识、标题、摘要与进展记录的条数，经试验实例的话题列表读出。
- 导入结束后导出全部话题，包括进展记录的全文。
- 查看页面是一个独立的网页：按时间线逐轮看每一轮落进哪个话题、当时的话题池与会话上下文，以及每个话题怎样增长。页面沿用[回放页面](../../scripts/replay/routing_page.py)的模板，由导入脚本的 `view` 写出。
- 回放脚本 `routing.py` 整个删除：`timeline` 与 `trajectory` 由导入取代，`view` 搬进导入脚本。

**现状**：`view` 读的是回放轨迹，轨迹由 `trajectory` 在拼出的会话结构上产生。

## 5. 非目标

- 中期记忆的生成，以及从历史批量提炼记忆。
- 导入日常实例或开发实例。
- 产品层面的历史导入：预览、进度，以及在桌面端发起。
- 改进路由本身。用导入的结果评测路由，是另行进行的工作。
- pi 与 dsh 的会话记录：它们的读取器是 Node，另行接入。
- 导入的一轮带上原始时间、让停下才触发的规则按当时发生：要改 Import Bus 的公开契约（[Import Bus 模型](../../src/hivememory/system/services/import_bus/models.py)的一轮没有时间字段）与 Patchouli 的话题计时，记在[全链路原始资料保存](../ideas/PatchouliPageFoldingRawEvidenceDesign.md)第 5.4 节。

## 6. 阻塞问题

没有。

## 7. 当前状态和缺口

按代码核对于 2026-12-01（`master` 的 `428fc991`）。

| 组成 | 现状 | 缺口 |
|:---|:---|:---|
| 读取原始记录 | 轮次有会话、轮次标识、用户消息、事件与结局；只有整份记录的开始时间；条目都带时间戳 | 每一轮的开始时间 |
| 排序与提交 | 连接器按单份记录同步；提交返回落进的话题；Import Bus 按交互标识查重 | 跨记录按时间排序提交的入口 |
| 维护的信号 | 折叠与命名在应用时开始，写进展记录在话题扫描中开始；三种维护只在写下或失败时发事件 | 开始时的事件 |
| 试验实例 | 隔离的数据根与端口，事件写进数据根的日志目录；导入来源只允许一个 Agent | 多个 Agent；历史导入的配置覆盖 |
| 结果 | 回放从话题交互记录与运行时事件拼出会话结构 | 从提交的返回与这一轮的事件直接记下 |

## 8. 受影响的系统、契约和数据

- **连接器**：会话记录的轮次多一个开始时间，只在连接器内部，只供历史导入排序；导入请求不变，日常导入的行为不变。
- **Patchouli 感知**：三种话题维护开始时发出事件。运行时事件 `topic.folded`、`topic.progress_recorded`、`topic.named` 的 `status` 多一个取值 `started`，是公开事件契约的变更。
- **前端运行页**：不单独显示开始事件。
- **试验实例**：规格中的 Agent 改为多个；建立时可以选择历史导入的配置覆盖。`halumem_eval.py` 改为取规格中的唯一 Agent。
- **脚本**：新增 `scripts/import_history.py`；删除 `scripts/replay/routing.py`；`routing_page.py` 改为画导入的结果。
- **数据**：试验实例的数据根、导入结果与话题导出都在运行目录中，不碰日常实例与开发实例。
- **不变的契约**：Import Bus 的导入请求与响应、MCP 的轮次信息。

## 9. 兼容与迁移

- **运行时事件**：读这三种事件的地方，原来可以假定它们只在结局时出现。前端运行页按第 4.2 节不显示开始事件；仓库中其他读事件的脚本逐一检查，凡是按事件类型计数的，改为只数结局。
- **试验实例的规格**：已有运行目录的 `instance.json` 只写了一个 `agent_id`。改为多个之后，读到旧的规格时以明确的错误拒绝，提示重新建立；已有的 HaluMem 运行目录只读结果，不需要再启动。
- **连接器**：轮次多出的开始时间不进入导入请求，已安装的插件不需要重新安装。
- **删除回放脚本**：引用 `scripts/replay/routing.py` 的文档在收尾时一并改写。

## 10. 实施阶段

各阶段在同一个 PR 中依次提交，每个阶段可以单独审查。

1. **读取器给出每一轮的开始时间**
   - 改动：`connector/core/transcript.py` 的轮次加开始时间；Claude Code 与 Codex 的读取器从开启这一轮的条目取时间戳。
   - 审查：只动读取器，导入请求与日常同步不变；两个读取器的现有测试补上时间。
2. **话题维护开始时发出事件**
   - 改动：感知开始一件维护时发出同一类事件，`status` 为 `started`；前端运行页不显示开始事件。
   - 审查：后端只动开始维护的一处；前端只动事件分组。
3. **试验实例支持历史导入**
   - 改动：`trial_instance.py` 的规格允许多个 Agent，旧规格以明确错误拒绝；`create` 增加历史导入的选项，写第 4.3 节的四项覆盖；`halumem_eval.py` 跟着取唯一的 Agent。
   - 审查：建立一个用于历史导入的实例，检查写出的配置覆盖与接入登记。
4. **导入器**
   - 改动：新增 `scripts/import_history.py`：
     - `count`：不导入，列出每个 harness、每个会话的轮数与时间范围，用来先估规模；
     - `run`：建立或沿用一个试验实例，按第 4.2 节逐轮导入并等待，写出每轮的结果，结束时导出全部话题。
   - 审查：在一小份样本上运行（见第 11 节的验收）。
5. **查看页面，删除回放脚本**
   - 改动：导入脚本的 `view` 写出查看页面，`routing_page.py` 改为画导入的结果；删除 `scripts/replay/routing.py`；新增帮助文档。
   - 审查：用第 4 阶段的样本结果写出页面并打开检查。

## 11. 测试和验收标准

需要守住的不变量与归属层：

- **读取器**：每一轮的开始时间是开启这一轮的条目的时间戳。归属连接器的两个读取器测试文件（`tests/unit/connectors/`）。
- **维护事件**：每件维护开始时先发 `started`，写下或失败时再发结局，结局照旧；关闭时被取消的维护只有 `started`。归属感知层现有的维护测试。
- **运行页**：开始事件不单独显示，结局的显示与现在相同。归属前端运行页的事件分组测试。
- **导入器与试验实例**：它们是工具脚本，与 `trial_instance.py`、`halumem_eval.py` 一样不进入后端测试集，以下面的验收运行检查。

验收运行：选两三份时间上交错的会话记录，几十轮，导入一个新建的、用于历史导入的试验实例：

- `count` 列出的轮数与时间范围与样本一致；
- 提交的顺序与开始时间一致，不同会话的轮次交错；
- 每一轮提交之前，前一轮开始的维护都有了结局，对照试验实例的运行时事件；
- 中期记忆库为空；
- 对同一个实例再运行一次 `run`，不产生重复的交互；
- `view` 写出的页面能逐轮看到落点、话题池与话题的增长。

全量导入，以及据此评测路由，不在验收之内。

验证命令：

```bash
pytest tests/unit/connectors tests/unit/patchouli tests/integration/patchouli -q -m "not real_infra"
pytest tests/unit tests/integration -m "not live_llm and not e2e and not slow and not real_infra" -n auto
ruff check . && black --check .
uv run --no-sync mypy --warn-unused-ignores src scripts/typecheck_bus_routes.py
cd frontend && npm run lint && npm test && npm run build
python scripts/status_map.py check
```

## 12. 风险

- **成本与时长**：全量导入的轮数还不知道。每轮一次路由；每个新话题一次命名；按积量的进展记录与折叠摘要各有一次模型调用；每轮还要等一次话题扫描。先用 `count` 估规模。
- **等待依赖事件文件**：事件关闭或文件不在预期的位置时，导入器每轮都会等到上限。导入器开始前检查事件文件可读，并在第一轮确认能读到这一轮的事件，读不到就停下报错。
- **原始格式**：读取器与日常导入共用，会话记录的格式变化时两边同时受影响，修读取器即可。
- **与生产的差别**：停下才写的进展记录与沉淀不会发生；路由读到的候选只在维护做完之后才与生产接近，等待超过上限的轮次在结果中标出。
- **隐私**：历史内容交给主配置中路由与话题写作的模型，与日常使用相同的提供商。

## 13. 完成时必须更新的当前文档

- [路由与事件契约](../contracts/routes-and-events.md)、[可观测性](../components/observability.md)、[短期记忆](../architecture/short-term-memory.md)第 10.4 节：三种话题维护的 `started` 事件。
- [运行页](../frontend/run-view.md)：开始事件不单独显示。
- [Import Bus](../system/import-bus.md)：读取器为每一轮给出开始时间，只供历史导入排序。
- 新增帮助文档 `docs/help/history-import.md`，并加进[帮助索引](../help/README.md)：怎样建立用于历史导入的试验实例、估规模、导入与查看结果。
