---
title: 历史会话记录导入：让原始记录进入话题
status: active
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
  - scripts/import_history.py
  - scripts/replay/routing_page.py
  - scripts/halumem_eval.py
  - src/hivememory/system/services/import_bus/models.py
  - src/hivememory/config/app.py
  - src/hivememory/infrastructure/llm/litellm_service.py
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
  - docs/system/configuration.md
  - docs/help/configuration.md
last_reviewed: 2026-12-02
---

# 历史会话记录导入：让原始记录进入话题

## 1. 背景和问题

- **话题路由需要一条建立结果、评测结果的路线**。路由的质量要持续改进：拿一段真实的使用历史，让路由从空的话题池开始跑一遍，看每一轮落进哪个话题、话题怎样增长。
- **原来承担这件事的是话题路由回放（`scripts/replay/routing.py`，本计划实施时删除），它的会话结构是拼出来的**：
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
- 维护开始时没有信号。设计：三种维护开始时也发出同一类事件，`status` 为 `started`；写下或失败时照旧发出结局，没有写下东西时只有开始事件。运行时事件在这里只用来控制导入的节奏，不决定任何业务结果。前端运行页不单独显示开始事件，只在结局时显示一行，与现在相同。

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
- **配置的来源**（第 6 阶段）：进程只按 HiveMemory 自己的规则读 `.env`，litellm 不再把它找到的 `.env` 写进进程环境；环境变量的 14 个旧名字不再映射到配置树，出现时拒绝加载。这是配置契约的变更。
- **不变的契约**：Import Bus 的导入请求与响应、MCP 的轮次信息。

## 9. 兼容与迁移

- **运行时事件**：读这三种事件的地方，原来可以假定它们只在结局时出现。前端运行页按第 4.2 节不显示开始事件；仓库中其他读事件的脚本逐一检查，凡是按事件类型计数的，改为只数结局。
- **试验实例的规格**：已有运行目录的 `instance.json` 只写了一个 `agent_id`。改为多个之后，读到旧的规格时以明确的错误拒绝，提示重新建立；已有的 HaluMem 运行目录只读结果，不需要再启动。
- **连接器**：轮次多出的开始时间不进入导入请求，已安装的插件不需要重新安装。
- **删除回放脚本**：引用 `scripts/replay/routing.py` 的文档在收尾时一并改写。
- **环境变量的旧名字**：进程环境或 `.env` 中还写着旧名字的部署，升级后启动失败，错误列出每个旧名字与它的正式名字，改名或删除之后再启动。本机的两份 `.env`（开发 checkout 与日常实例的数据根）在实施时已删去这些行。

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
6. **配置只由 HiveMemory 决定**
   - 问题：litellm 在缺省的 DEV 模式下导入时，从自己的安装目录往上找 `.env`，写进进程环境。venv 在开发 checkout 里，找到的就是 checkout 的 `.env`。其中的旧名字 `HIVEMEMORY__QDRANT__HOST/PORT` 经兼容映射盖过数据根的配置，试验实例因此把 REST 端口指向日常实例的 Qdrant。导入 litellm 的脚本把这份环境传给它启动的后端，也会这样泄漏。
   - 改动：
     - `litellm_service.py` 是 HiveMemory 唯一导入 litellm 的地方。导入之前，若没有设置 `LITELLM_MODE`，设为 `PRODUCTION`。HiveMemory 自己按工作目录读 `.env`，不导出到进程环境。
     - `halumem_eval.py` 改为经这个模块导入 litellm。
     - 删除环境变量旧名字的兼容映射，共 14 个：`HIVEMEMORY__QDRANT__*` 10 个，`HIVEMEMORY__LLM__GATEWAY__*` 与 `HIVEMEMORY__LLM__LIBRARIAN__*` 的 `TEMPERATURE`、`MAX_TOKENS` 4 个。
     - 进程环境或 `.env` 中出现这些名字时拒绝加载，错误指出正式名字（候选默认）。
     - `configs/.env.example` 删去 Qdrant 的地址与端口，密钥改用正式名字。
     - 试验实例按白名单构造后端的环境：只继承运行 Python 与找到用户目录所需的系统变量，另加数据根与显式传入的提供商凭据。
   - 审查：
     - 导入器与 `halumem_eval.py` 的进程导入之后，环境里没有 `.env` 的项；
     - 试验实例的后端日志写出它自己的 Qdrant 端口；
     - 写着旧名字的 `.env` 让配置加载失败。

## 11. 测试和验收标准

需要守住的不变量与归属层：

- **读取器**：每一轮的开始时间是开启这一轮的条目的时间戳。归属连接器的两个读取器测试文件（`tests/unit/connectors/`）。
- **维护事件**：每件维护开始时先发 `started`，写下或失败时再发结局，结局照旧。没有写下东西的维护只有 `started`，例如关闭时被取消，或维护期间话题离开了话题池。归属感知层现有的维护测试。
- **运行页**：开始事件不单独显示，结局的显示与现在相同。归属前端运行页的事件分组测试。
- **导入器与试验实例**：它们是工具脚本，与 `trial_instance.py`、`halumem_eval.py` 一样不进入后端测试集，以下面的验收运行检查。
- **环境变量的旧名字**：写在 `.env` 中的旧名字让配置加载失败，错误指出正式名字。归属配置加载的现有测试，取代原来测兼容映射的那一条。

验收运行：选两三份时间上交错的会话记录，几十轮，导入一个新建的、用于历史导入的试验实例：

- 导入之前，以导入器自己的进程启动一次实例，后端日志写出的 Qdrant 是试验实例自己的端口；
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
- [配置](../system/configuration.md)第 2 节与[配置帮助](../help/configuration.md)第 2 节：来源列表中的旧环境变量别名，以及讲兼容别名的那句，改为旧名字出现时拒绝加载；配置第 6 节检查清单中“旧 alias 的含义”一项随之改写；`.env` 只由 HiveMemory 按工作目录读取，litellm 不读。

## 14. 实施与收尾记录

实施于分支 `docs/history-transcript-import-plan`，改动留在工作区，等 owner 审查 diff 后再提交。

### 14.1 各阶段的改动

1. **读取器**：
   - 会话记录的轮次加开始时间，取开启这一轮的条目的 `timestamp`。
   - 时间解析收进 `connector/core/transcript.py` 的 `entry_time`，两个读取器共用；Claude Code 读取器原来的 `_parse_timestamp` 删除。
   - 两个读取器的现有测试补上时间。
2. **维护事件**：
   - 感知开始一件维护时，同步发出 `status: started` 的同类事件。三种维护的事件类型与失败原因码收成一张表，开始、写下与失败共用。
   - 前端运行页的事件分组跳过 `topic.*` 的开始事件。
   - 感知层现有的维护测试与运行页的分组测试按新契约改写。
   - 感知的类说明与 `_start_maintenance` 的说明写明：没有写下东西的维护只有开始事件，例如关闭时被取消，或维护期间话题离开了话题池。没写下就不发结局是既定语义，免得发出无意义的事件。导入器的说明一并改为一致的说法。
3. **试验实例**：
   - 规格的 `agent_id` 改为 `agent_ids`，另加 `history_import`；读到只有 `agent_id` 的旧规格时以错误拒绝，提示重新建立。
   - `create --history-import` 写第 4.3 节的四项覆盖，Agent 固定为 `claude_code` 与 `codex`，同时给出 `--agent-id` 时拒绝。
   - `InstanceEndpoints` 去掉 `agent_id`；`halumem_eval.py` 要求规格中只有一个 Agent，并以它导入。
4. **导入器**：新增 `scripts/import_history.py` 的 `count` 与 `run`。复制轮次的取舍按开始最早的会话记录，开始时间相同时按条目的会话标识，见第 14.2 节。
5. **查看与回放脚本**：
   - 导入脚本的 `view` 写出查看页面；`routing_page.py` 改为画导入的结果：只有一条轨迹，话题池取每轮之后从试验实例读到的话题列表。
   - 删除 `scripts/replay/routing.py`。
   - 新增帮助文档 `docs/help/history-import.md`。
6. **配置只由 HiveMemory 决定**：这是实施中发现的问题，经 owner 同意扩进本 PR，经过见第 14.2 节第一条。
   - `litellm_service.py` 在 `import litellm` 之前 `os.environ.setdefault("LITELLM_MODE", "PRODUCTION")`，旁边一句注释写明理由。`halumem_eval.py` 去掉自己的 `import litellm`，改为从这个模块导入。
   - `config/app.py` 删去 `LEGACY_ENV_ALIASES`、`legacy_env_alias_settings_source`，以及只为它服务的 `_set_nested_value`。换成 `_RETIRED_ENV_NAMES`（14 个旧名字与正式名字）和 `_reject_retired_env_names`：它放在原来那个来源的位置，出现旧名字时以 `ValueError` 拒绝，错误逐个列出正式名字（候选默认）。`_reject_secrets` 的提示改用 `HIVEMEMORY__PATCHOULI__STORAGE__API_KEY`。
   - `configs/.env.example` 删去 Qdrant 的地址与端口两行，密钥改用正式名字。
   - 测试：`test_config.py` 改用正式名字；测兼容映射的那一条改写为拒绝的测试，在临时目录的 `.env` 中写一个旧名字，断言加载失败且错误指出正式名字。
   - `trial_instance.py` 的后端与 Qdrant 按同一份白名单 `INHERITED_ENV` 构造环境，名字不分大小写比较：
     - 系统变量：`PATH`、`SYSTEMROOT`、`TEMP`、`TMP`、`USERPROFILE`、`APPDATA`、`LOCALAPPDATA`、`HOME`、`TMPDIR`；
     - 代理与证书：`HTTP_PROXY`、`HTTPS_PROXY`、`NO_PROXY`、`ALL_PROXY`（小写形式也继承）、`SSL_CERT_FILE`、`SSL_CERT_DIR`、`REQUESTS_CA_BUNDLE`；
     - 后端另加数据根与 `_provider_env()` 的提供商凭据，Qdrant 另加它自己的四项 `QDRANT__*` 设置。
     - 不分大小写比较，是因为 Windows 的变量名不分大小写：逐个查小写名字会把同一个变量传两次。
     - 在本机，两个进程都能就绪。GPU 相关的变量不需要：嵌入与重排模型由 fastembed 经 ONNX Runtime 的 CPU 包运行，可用的执行方式只有 CPU 与 Azure，没有 torch，代码也不选设备。帮助文档写明试验后端在 CPU 上运行。
   - `configs/.env.example` 中注释掉的 `HIVEMEMORY__SHARED__LLM__GATEWAY__MODEL_ID` 与 `__LIBRARIAN__MODEL_ID` 改为 `HIVEMEMORY__GATEWAY__LLM__MODEL_ID` 与 `HIVEMEMORY__PATCHOULI__LLM__MODEL_ID`，说明改为模型写在 `config.yaml` 的这两段。旧写法取消注释时会让加载失败。
   - 删去之前的补丁：试验后端环境中的 `LITELLM_MODE` 与对继承环境的剥离。端口核对没有加过。

### 14.2 与计划不一致、计划没有写到的地方

- **试验实例连到了日常实例 Qdrant 的 REST 端口（第 6 阶段由此而来）**：
  - 现象：试验实例的后端日志写出 `host=localhost port=6333 grpc_port=16334`，gRPC 端口仍是试验实例的。
  - 原因：litellm 在缺省的 `LITELLM_MODE=DEV` 下导入时调用 `load_dotenv()`，从 litellm 所在目录往上找 `.env`。venv 在开发 checkout 里，所以找到 checkout 的 `.env`，把其中的 `HIVEMEMORY__QDRANT__HOST/PORT`（localhost/6333）写进进程环境。环境变量经兼容映射盖过数据根的配置覆盖。
  - 写进来的途径有两条：
    - 后端自己导入 litellm；
    - 启动后端的脚本进程（导入器经 `replay.common`，`halumem_eval.py` 直接）先导入了 litellm，后端又继承了它的环境。
  - 经过：
    - 第一次发现时，后端在导入之前就核对了，没有导入。
    - 第一个修复只在试验后端的环境中设 `LITELLM_MODE=PRODUCTION`。它挡不住第二条途径，而修复后的核对用的是 `serve`，它的进程不导入 litellm，所以核对通过。
    - 随后的 63 轮导入经 `run` 启动，REST 仍指向 6333，导完才发现。那一次的试验实例不再用作验收。
    - owner 决定不再打补丁，改做第 6 阶段的三项。
  - 影响：
    - 读 qdrant-client 1.19.1 的源码判断（未经日志核实）：项目用到的 Qdrant 方法在 `prefer_grpc=True` 时都走 gRPC，落在试验实例自己的 Qdrant。经 REST 发到 6333 的只有构造客户端时的版本兼容检查，即一次 `GET /`，是只读的。
    - 之前的试验实例（含 HaluMem 评测）也是这样。
    - 日常 Qdrant 的日志在 INFO 级别不记访问，无法核对。
  - 实施中曾在 `trial_instance.py` 加过一段剥离继承环境中 `HIVEMEMORY__*` 的代码，后来以“没有来源”为由删去。这个理由是错的，来源就是启动后端的脚本进程。白名单取代了它。
  - 本机的两份 `.env`（开发 checkout 与日常实例的数据根）各有三行旧名字。拒绝旧名字之后，checkout 里的配置测试因此无法运行，由 owner 删去这些行；`API_KEY` 都是空值，删除之后取默认值 `127.0.0.1:6333`。
- **Import Bus 的查重只在一个后端进程之内**：第 4.2 节说“中断之后可以对同一个实例从头再跑”。实际上每次 `run` 都重新启动实例，查重失效，从头再跑会重复提交。所以导入器按结果文件续跑：结果中已有的轮次跳过。Ctrl+C 中断等待时这一轮照样写下结果；提交返回之后、写下结果之前被强行结束的那一轮，再次运行时会重复一次。
- **没有写下的维护只有开始事件**：除了关闭时取消，维护期间话题离开话题池、折叠在拿到话题之后复查发现不必折叠时，也不发结局。等待在话题退役（`topic.settled` 带 `retired`）时不再等它的维护，其余情形靠等待上限。
- **等待的写法**：第 4.2 节写“等过一次话题扫描，再等这段时间里开始的维护都有了结局”。实现为“没有未结束的维护之后，再安静地等两次扫描（3 秒）”。这样也能接住维护结束之后、下一次扫描才开始的进展记录：话题正被维护占着时，扫描跳过它。
- **结局**（候选默认）：历史中没有 hook 的结束记录。会话记录写明的结局照用（Codex）；有中断标记的记为 `cancelled`；助手正常收尾的记为 `completed`，代替 Claude Code 的 `Stop`；其余记为 `cancelled`。末尾没有收尾、文件 30 分钟内还有写入的一轮不导入。因 API 错误结束的 Claude Code 轮次因此可能记成 `completed`。
- **Claude Code 复制的轮次**：
  - 恢复会话时，Claude Code 把之前的条目复制进新的会话记录，`uuid` 与 `timestamp` 不变。不处理的话，同一轮会以两个会话各导入一次，交互标识不同，不会被查重。
  - 读了本机全部会话记录：有 291 个轮次标识出现在不止一份会话记录里，每一份中的开始时间都相同。复制的条目带的 `sessionId` 有两种：
    - 较新的版本改写为新会话的 `sessionId`，新会话记录的第一条在原会话的最后一条之后；
    - 较早的版本（10 月的会话记录）保留原会话的 `sessionId`，并把复制的条目放在新会话记录的开头，两份会话记录的开始时间因此相同。
  - 规则：同一来源、同一轮次标识只导入一次，取它最早出现的那份会话记录中的，即开始最早的那份；开始时间也相同时，取条目的 `sessionId` 就是这份会话记录的那份。
  - 原来按路径字符串取舍时，有 73 个复制的轮次留下的是 `sessionId` 指向别的会话记录的那份。按现在的规则，本机全部 Claude Code 会话记录读出的 1873 轮，留下的那份都是条目的 `sessionId` 与文件名一致的；复制的轮次 350 轮。
- **子 Agent 会话记录的识别**：日常连接器靠 hook 中的 `agent_id` 跳过子 Agent，导入器只能从文件本身判断：Claude Code 是 `subagents` 目录下的会话记录，Codex 是会话元数据的 `source` 写明 `subagent` 的。
- **之前几轮的来源**：取同一份会话记录中的，与连接器同步一份会话记录时相同，不跨文件合并同一会话。Codex 同一线程的续写文件（一个会话两份文件）的第一轮因此没有之前几轮。
- **话题的导出**：话题列表只列池中的话题，退役话题的日志在沉淀完成之后删除。所以 `topics.jsonl` 是每个话题最后一次读到的样子，退役话题是它退役之前的样子。
- **计划没写的输出**：`runs.jsonl` 每次 `run` 记一行代码版本与输入。
- **帮助文档以 `draft` 写成，没有加进帮助索引**：Help 属于事实文档，文档治理规范第 2.7 节要求最终收尾时才晋升。收尾时改为 `current` 并加进索引。
- **第 9 节“其他读事件的脚本逐一检查”**：
  - `halumem_eval.py` 只数 Gateway 与生成任务的事件；
  - `runtime_event_timeline.py` 打印全部事件并带上 `status`，不按类型计数；
  - 两者都不需要改。
- **导入之前的端口核对**：没有要导入的轮次时，`run` 建立实例之后直接返回，不启动，所以 `run --limit 0` 看不到后端日志。验收时用一段一次性的脚本，在导入器自己的进程里导入 `import_history` 并调用 `started_instance`，启动一次就停，不导入。白名单之后，后端的环境不再随启动它的进程变化，所以帮助文档写的是用 `trial_instance.py serve` 核对。

### 14.3 验证

都在 owner 删去两份 `.env` 的旧名字之后运行，都在第 6 阶段之后：

| 命令 | 结果 |
|:---|:---|
| `pytest tests/unit/system tests/unit/server tests/unit/config tests/unit/infrastructure tests/unit/connectors tests/unit/patchouli tests/integration/patchouli -q -m "not real_infra" -n auto` | 1289 passed，1 skipped |
| `pytest tests/unit tests/integration -m "not live_llm and not e2e and not slow and not real_infra" -n auto` | 3670 passed，1 skipped |
| `ruff check .`、`black --check .` | 通过 |
| `uv run --no-sync mypy --warn-unused-ignores src scripts/typecheck_bus_routes.py` | Success，468 个文件 |
| `cd frontend && npm run lint && npm test && npm run build` | lint 通过；95 个测试全部通过；构建通过。测试时 Vite 报 `Port 24678 is already in use`，是本机已有的 Vite 占着 HMR 端口，不影响结果 |
| `python scripts/status_map.py check`、`git diff --check` | 通过 |

另外：

- 对导入器、`replay.common` 与 `halumem_eval.py` 各在新进程中导入一次，之后环境里都没有 `HIVEMEMORY__QDRANT__*`，`LITELLM_MODE` 为 `PRODUCTION`。
- owner 删行之前，在 checkout 里运行配置的测试，有 20 个失败或报错，原因都是 `.env` 的旧名字。换到没有 `.env` 的目录运行，同样的 23 个测试全部通过。
- 没有运行 `real_infra`、`live_llm`、`e2e` 与 `slow`。

统一 review 之后又修了几处，改完重新运行：

- 改动：维护说明的措辞、白名单补上代理与证书并用于 Qdrant、复制轮次的取舍、`.env.example` 的模型示例。review 指出的“维护没写下东西就不发结局”是既定语义，代码不改。
- Patchouli、system 与架构的定向测试：834 passed。
- 快速全集：3670 passed，1 skipped。
- ruff、black、mypy：都通过。
- 用新的白名单启动 `sample/run2`：Qdrant 的 `readyz` 返回 200，后端就绪，日志写出 `host=127.0.0.1 port=16333 grpc_port=16334`，之后停掉。没有重新导入。
- `.env.example` 中两个模型示例取消注释后，配置能加载，取到的 `model_id` 正确。
- 复制轮次的新规则：用 `read_history` 读本机全部 Claude Code 会话记录核对过，见第 14.2 节。

### 14.4 验收

样本：一份 Claude Code 会话记录（30 轮）与一个 Codex 会话的两份会话记录（33 轮），时间从 11-21 20:11 到 11-22 12:16，放在 `.hivememory/lab/history-import/sample/transcripts`。运行目录 `sample/run2` 是第 6 阶段之后新建的；之前那个 REST 指向 6333 的运行目录 `sample/run` 不用作验收。模型取主配置（DeepSeek）。

| 验收项 | 结果 |
|:---|:---|
| 导入之前以导入器的进程启动一次，Qdrant 是试验实例自己的端口 | 通过。两次启动的后端日志都写出 `host=127.0.0.1 port=16333 grpc_port=16334`：一次是导入之前的核对，见第 14.2 节最后一条；一次是导入 |
| `count` 的轮数与时间范围与样本一致 | 通过。Claude Code 1 份、30 轮，20:11 至 09:03；Codex 2 份、1 个会话、33 轮，20:20 至 12:16；合计 63 轮。结果中 63 行，轮次的 `key` 互不相同 |
| 提交的顺序与开始时间一致，不同会话交错 | 通过。开始时间单调不减，两个来源之间切换 23 次 |
| 每一轮提交之前，前一轮开始的维护都有了结局 | 通过。对照运行时事件，63 次提交前都没有未结束的维护。命名 2 次开始、2 次写下；进展记录 12 次开始、11 次写下、1 次失败（模型输出不是合法 JSON，话题保持原样）；折叠 3 次开始、3 次写下。63 轮的等待都是 `settled`，最长 74.0 秒 |
| 中期记忆库为空 | 通过。`GET /api/v1/memories` 的 total 为 0，试验 Qdrant 的 `hivememory_main` 有 0 个点。按积量的沉淀发生了 7 次，各产生一个生成任务，提取都是 0 条 |
| 再运行一次 `run` 不产生重复的交互 | 通过。输出“已导入 63 轮，这次导入 0 轮”，没有启动实例。之后读到两个话题的工作视图块数仍是 13 与 11，与最后一行结果相同 |
| `view` 的页面能逐轮看到落点、话题池与增长 | 通过。在浏览器中打开，控制台没有错误。看了第 1 轮与第 63 轮：话题池、落进哪个话题、路由方式、等待、上下文与时间线都正确 |

验收中发现并修正：结果的话题池把话题列表的 `block_count` 记成了 `turns`，页面也写成“交互 N 轮”。`block_count` 是工作视图的块数，折叠之后少于话题收到的轮数。字段已改名为 `block_count`，页面写成“工作视图 N 块”，与“导入中收到 N 轮”并列。`run2/turns.jsonl` 中已写下的这个字段用一段一次性脚本就地改名，改名前的文件备份在会话的临时目录。

只记录、不评测：45 轮由模型选出，18 轮走空消息规则，没有兜底；只建了 2 个话题，两个来源各一个，标题都有。

### 14.5 收尾时要做的

- 按第 13 节晋升事实文档：
  - 路由与事件契约、可观测性、短期记忆第 10.4 节；
  - 运行页；
  - Import Bus；
  - 配置第 2、6 节与配置帮助第 2 节；
  - 帮助文档 `history-import.md` 改为 `current`，加进帮助索引。
- `docs/ideas/experiment-field.md` 第 60 行仍链接已删除的 `scripts/replay/routing.py`，改为指向导入脚本。
- 核对 [HaluMem 评测帮助](../help/halumem-evaluation.md)第 3 节：试验实例现在允许多个 Agent，有历史导入的选项，旧规格会被拒绝。
- 删除本计划，实施记录写进收尾提交的说明。
