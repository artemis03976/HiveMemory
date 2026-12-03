---
title: 把历史会话记录导入试验实例的话题
status: current
owner: project
scope: history-transcript-import-script
code_paths:
  - scripts/import_history.py
  - scripts/trial_instance.py
  - scripts/replay/routing_page.py
  - integrations/hivememory/connector/
related_contracts:
  - docs/system/import-bus.md
last_reviewed: 2026-12-03
---

# 把历史会话记录导入试验实例的话题

本文说明怎样把本机 Claude Code 与 Codex 的历史会话记录，按发生的先后导入一个隔离的试验实例，再逐轮查看每一轮落进了哪个话题、话题池怎样变化、话题的进展记录写成了什么样。读完能回答：

- 导入前怎样估计规模；
- 导入怎样进行，为什么每一轮都要等；
- 结果写在哪里，怎样查看；
- 导入与生产有哪些不同。

这是开发者用的工具，脚本在 `scripts/` 下，不属于产品。导入只让原始记录进入话题，不产生中期记忆，也不碰日常实例与开发实例。

## 1. 要解决的问题

话题路由（Gateway 为每一轮选出它属于哪个话题）在生产中是一轮一轮进行的：一轮到来时，池中的话题大多已经命名、写过进展记录，路由读到的候选是这些话题的标题与摘要。想看几周的使用在路由下会分成怎样的话题，需要让这些轮次按当时的先后再经过一次路由。

直接把各份会话记录依次推进去不行：

- 不同会话的轮次在时间上交错，分开推进，话题池中的先后就不是当时的先后；
- 几周的轮次在几十分钟里依次到达，前一轮引起的命名与进展记录还没写完，下一轮就来了，路由读到的常常是还没有命名的“新建话题”。

所以导入器把全部轮次按开始时间排成一列，逐轮提交；每提交一轮，等它引起的话题维护都做完，再提交下一轮。

## 2. 一个例子

两份会话记录：Claude Code 的一份从 11 月 21 日 20:11 开始，30 轮；Codex 的一份从 20:20 开始，33 轮。

1. 导入器读出 63 轮，按开始时间排好：前几轮是 Claude Code 的，20:20 起两边交错。
2. 第一轮提交给试验实例。试验实例为它新建一个话题，并开始为这个话题命名。导入器读试验实例的运行时事件，看到命名开始；等到命名写下，再安静地等过两次话题扫描，确认没有新的维护开始。
3. 第二轮提交。路由读到的候选话题已经有了名字与摘要，与生产中隔了几分钟再来的下一轮读到的接近。
4. 积够了内容的话题，话题扫描为它写一条进展记录；导入器同样等它写完。
5. 每一轮之后，导入器读一次话题池，连同这一轮落进哪个话题、路由怎样确定，记成一行结果。全部导入后，用 `view` 写出一个网页逐轮查看。

## 3. 基本概念

- **试验实例**：一个只在一次运行目录下存在的 HiveMemory 实例，数据根、端口与 Qdrant 存储都与日常实例、开发实例隔离，每次从空库开始。它由 `trial_instance.py` 建立与启停，HaluMem 评测用的也是它（[在 HaluMem 上评测记忆生成](./halumem-evaluation.md)第 3 节）。
- **用于历史导入的试验实例**：建立时选了历史导入的试验实例。它的配置覆盖另外关闭记忆提取，把停下才触发的写进展记录与沉淀的时限调到导入期间不会到达，并把话题扫描缩短到每秒一次；导入来源允许 Claude Code 与 Codex 两个缺省 Agent。语言、路由与命名的模型、话题池容量等其余配置与主配置相同。
- **话题维护**：话题收到交互后，Patchouli 在后台为它做的两件事：命名、按积量写进展记录。每件维护开始时发出一个运行时事件，写下或失败时再发出同一类事件，导入器据此知道维护是否还在进行。折叠只在一次性生成沉淀时进行，记忆提取关闭的试验实例不折叠。
- **运行目录**：一次导入的全部内容所在的目录：试验实例的数据根、每轮的结果、话题导出与查看页面。放在被 git 忽略的 `.hivememory/` 下。

## 4. 前置条件

与 HaluMem 评测相同（[在 HaluMem 上评测记忆生成](./halumem-evaluation.md)第 1 节）：开发 checkout 的 Python 环境、`data/model_cache` 中的嵌入与重排模型、`.hivememory/dev.env` 中的 `QDRANT_BIN`，以及主配置中路由与话题写作模型的凭证。试验后端的嵌入与重排模型由 fastembed 在 CPU 上运行（ONNX Runtime 的 CPU 执行），不使用 GPU，也不需要 CUDA 相关的环境变量。

会话记录可以直接读 harness 自己的目录（Claude Code 的 `~/.claude/projects`，Codex 的 `~/.codex/sessions`），也可以先复制一份冻结的副本。正在进行的会话也能读：末尾还没有收尾的一轮不导入。

## 5. 估计规模

```powershell
python scripts/import_history.py count --claude-code $HOME\.claude\projects --codex $HOME\.codex\sessions
```

`count` 不导入，每个会话一行列出来源、会话标识、轮数、第一轮与最后一轮的开始时间（本地时间），最后按来源汇总会话记录的份数、跳过的子 Agent 会话记录、复制的轮次与仍在进行的轮次。

每一轮有一次路由的模型调用，每个新话题一次命名，按积量的进展记录各有一次；按量的沉淀照常发生，但记忆提取关闭，不调用模型，也不折叠。每一轮还至少要等几秒。几十轮的样本十几分钟能导完，上千轮要几个小时，先用 `count` 看规模再决定导入多少。

## 6. 导入

```powershell
python scripts/import_history.py run .hivememory/lab/history-import/<名字> --claude-code <目录> --codex <目录>
```

- 运行目录里还没有试验实例时，`run` 建立一个用于历史导入的试验实例，语言、生成与话题写作的模型取主配置；已经有了就沿用，不是用于历史导入的实例会被拒绝。
- `run` 自己启动与停止试验实例。试验实例的后端与 Qdrant 只继承运行进程所需的系统变量，以及代理与证书设置。配置只来自数据根，后端另外只从开发 checkout 的 `.env` 取提供商凭据，所以不会连到别的实例的存储。想在导入之前亲眼核对，先用 `--limit 0` 建立实例（没有要导入的轮次时它不启动），再用 `python scripts/trial_instance.py serve <运行目录>` 启动一次，在 `<运行目录>/instance/logs/backend.log` 中找 `Initializing Qdrant client` 一行，端口应是试验实例自己的（缺省 16333），然后 `stop`。
- 导入到 `--user` 给出的用户（缺省 `owner`）的默认 Workspace。
- `--limit` 限制这次最多导入几轮；`--wait-seconds` 是每轮等待话题维护的上限（缺省 300 秒）。

每一轮怎样提交与等待：

1. 请求与连接器日常提交的相同：用户消息、同一份会话记录中之前最近几轮的节选、事件与结局，Agent 是这一轮所属 harness 的缺省 Agent。
2. 提交要等这一轮在试验实例中应用完成才返回；返回时已经知道它落进了哪个话题。
3. 之后等到没有未结束的话题维护，并且之后至少过了两次话题扫描：扫描刚要开始的进展记录也不会漏掉。维护所在的话题离开话题池时不再等它，因为离开之后它什么也写不下。
4. 超过等待上限时，这一轮记下仍未结束的维护，接着导入下一轮。
5. 读一次话题池，写下这一轮的结果。

中断（Ctrl+C）之后再运行同样的命令，会跳过结果中已有的轮次接着导入。不能指望 Import Bus 的查重：它只在一个后端进程之内有效，而每次 `run` 都重新启动实例。提交已经返回、结果还没写下时被强行结束的那一轮，再次运行时会重复提交一次；Ctrl+C 中断等待时这一轮照样写下结果，不会重复。

## 7. 结果

运行目录中：

| 文件 | 内容 |
|:---|:---|
| `turns.jsonl` | 每轮一行，按提交的顺序：所属会话与 Agent、开始时间、用户消息与回复的节选、作为上下文的之前几轮、提交的结局、落进的话题与是否新建、路由怎样确定、等待的结果，以及之后的话题池 |
| `topics.jsonl` | 导入期间见过的全部话题，每个话题最后一次读到的样子，含进展记录的全文；最后一次读话题池时是否还在池中 |
| `runs.jsonl` | 每次 `run` 一行：代码版本、输入目录、已经导入与这次要导入的轮数 |
| `instance/` | 试验实例的数据根，日志与运行时事件在 `instance/logs/` |

路由怎样确定分三种：模型选出；兜底（话题路由这一步没有得到可用的结果，Gateway 保守降级，结果中带兜底原因）；用户消息为空时的规则（续接上一轮的话题，不调用模型）。

## 8. 查看

```powershell
python scripts/import_history.py view .hivememory/lab/history-import/<名字>
```

写出 `<运行目录>/view.html`（`--out` 换位置），直接用浏览器打开，不联网、不需要服务：

- 上方切换轮次，方向键也可以；
- 左边是这一轮之后的话题池，每个话题的标题、摘要、导入中收到的轮数、话题收到的块数（话题全部的轮数，包括导入之外收到的）、进展记录条数，以及收到的轮次来自哪些会话；
- 右边是这一轮：落进哪个话题、路由怎样确定、等待了多久，用户消息与回复，以及交给路由的之前几轮各自落在哪里；
- 下方每个话题一行，点是落进它的轮次，颜色表示会话，横线从建立画到离开话题池。

## 9. 与生产的差别

- **轮次的时间**：导入的轮次按收到的时刻计时，不是原始时间。话题池中的先后不受影响，因为导入的顺序就是发生的顺序；停下才触发的进展记录与沉淀在导入中不会发生，进展记录只有按积量写的那些。
- **结局**：生产中的结局有一部分来自 harness 的 hook，历史中没有这些记录。导入器照用会话记录写明的结局（Codex），其次有中断标记的记为取消，助手正常收尾的记为完成，其余记为取消。因 API 错误结束的 Claude Code 轮次因此可能记成完成。
- **复制的轮次**：Claude Code 恢复会话时把之前的条目复制进新的会话记录，轮次标识与时间不变。同一来源、同一轮次标识只导入一次，取它最早出现的那份会话记录中的，即开始最早的那份。较早版本的 Claude Code 把复制的条目放在新会话记录的开头，两份的开始时间相同；这时取条目的会话标识就是这份会话记录的那份，也就是原来的会话。
- **等待超过上限的轮次**：它之后的几轮读到的候选可能还没有写完维护，结果中标为 `timed_out`。
- **离开话题池的话题**：话题退役之后读不到，导出的是它退役之前最后读到的样子。

## 10. 排查

| 现象 | 原因与处理 |
|:---|:---|
| “读不到试验实例的运行时事件” | 试验实例的事件文件不在 `instance/logs/runtime-events.jsonl`；检查数据根的 `configs/config.local.yaml` 中的 `logging.event_file_path` |
| “第一轮提交之后没有读到它的导入事件” | 事件文件存在但没有写入，每一轮都会等到上限；检查后端日志 |
| “提交停下” | 试验实例连续不可用，或导入来源的凭据不对；看后端日志，修好之后再运行同样的命令接着导入 |
| “不是用于历史导入的试验实例” | 运行目录是别的用途建立的；换一个运行目录 |
| “旧规格（只有一个 agent_id）” | 运行目录由旧版本的脚本建立；换一个运行目录重新导入 |
| 端口、数据根路径、模型缓存与 Qdrant 的问题 | 同 [在 HaluMem 上评测记忆生成](./halumem-evaluation.md)第 6 节 |

## 11. 参考

| 概念 | 位置 |
|:---|:---|
| 导入器（`count`、`run`、`view`） | [`scripts/import_history.py`](../../scripts/import_history.py) |
| 试验实例与历史导入的配置覆盖（`create --history-import`） | [`scripts/trial_instance.py`](../../scripts/trial_instance.py) |
| 查看页面的模板 | [`scripts/replay/routing_page.py`](../../scripts/replay/routing_page.py) |
| 读取器与请求构造 | [`integrations/hivememory/connector/`](../../integrations/hivememory/connector/) |

历史导入的配置覆盖：`patchouli.generation.extractor.enabled: false`、`patchouli.perception.progress_record_after_seconds` 与 `settle_after_seconds` 为十年、`scheduler.tasks.perception_scan_interval_seconds: 1.0`，导入来源的 `allowed_agent_ids` 为 `claude_code` 与 `codex`。等待读的事件是 `topic.named` 与 `topic.progress_recorded`（`status` 为 `started`、`completed` 或 `failed`），退役看 `topic.settled` 的 `data.retired`。
