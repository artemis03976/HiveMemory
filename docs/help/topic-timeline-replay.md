---
title: 回查话题时间线
status: current
owner: project
scope: topic-timeline-replay-tool
code_paths:
  - scripts/replay/topics.py
  - src/hivememory_lab/replay/topics.py
  - src/hivememory/memory_library/topics/
  - src/hivememory/patchouli/services/topics.py
  - src/hivememory/patchouli/topics/runtime.py
related_docs:
  - docs/patchouli/memory-library.md
  - docs/patchouli/README.md
last_reviewed: 2026-12-22
---

# 回查话题时间线

本文说明怎样用回放工具在一个隔离目录中建立话题、按给定归属回放已经封口的交互，并在重启或重建索引之后按原来的范围读回；以及怎样只给出路由选择，在一次运行中观察每一轮的归属与话题池。读完能回答：

- 输入要整理成什么样；
- 每个命令做什么、输出什么；
- 同一轮在什么时候首次确认归属，话题池会有什么不同；
- 出错之后怎样续上；
- 回放目录与线上实例有什么关系。

这是开发者用的工具，入口是 `scripts/replay/topics.py`，实现在 `src/hivememory_lab/` 包中，不属于产品。它不启动后端、不调用模型，也不读取日常实例或开发实例的配置与数据。话题时间线怎样保存、怎样在写入中断或索引损坏之后恢复，见 [MemoryLibrary 与存储层](../patchouli/memory-library.md#16-话题时间线独立保存的交互原文)第 1.6 节。

## 1. 准备

在开发 checkout 的 Python 环境中，从仓库根目录运行。每次运行都要显式给出三项：

| 参数 | 含义 |
|:---|:---|
| `--dir` | 回放目录，一个 Workspace 一个；首次建库时必须尚不存在。放在被 git 忽略的 `.hivememory/` 下 |
| `--owner` | Workspace 所有者的用户 ID |
| `--workspace` | Workspace ID |

之后每次打开同一个目录，都要给出同样的所有者与 Workspace，不符时拒绝打开。同一个目录同一时间只能由一次运行打开，另一次运行还没有结束时报忙。

## 2. 一次回查

以一个话题、两轮交互为例。先记下目录：

```powershell
$timeline = ".hivememory/lab/topic-timeline/demo"
```

**建立话题**。首次建库加 `--init`：

```powershell
python scripts/replay/topics.py --dir $timeline --owner u1 --workspace w1 create deploy --init --request "帮我比较两套部署方案"
```

输出建立的话题，标题是“新建话题”，摘要是这句请求。之后再建立其他话题时去掉 `--init`。首次建库的那次运行失败而记录可能已经写成时，同样去掉 `--init`，用同一个标识再建立一次：初始请求相同就返回已有的话题，不会重复建立。

**准备输入**。每行一个 JSON 对象，恰好有两个键：`topic_id` 是指定的话题，`interaction` 是一轮封口交互。位置与接收时间由时间线确定，不能写进输入。下面两行可以直接保存为 `timeline-demo.jsonl` 使用。第二轮来自另一个会话，由子 Agent 交回的报告引发，没有用户消息，结束时间未知：

```json
{"topic_id": "deploy", "interaction": {"interaction_id": "cc-0001", "session_id": "session-a", "identity": {"user_id": "u1", "agent_id": "claude-code"}, "model_used": "claude-opus", "started_at": 1765800000.0, "completed_at": 1765800042.5, "outcome": "completed", "turn_events": [{"kind": "user_message", "sequence": 0, "content": "比较两套部署方案"}, {"kind": "tool_call", "sequence": 1, "content": "", "response_index": 1, "action_id": "t1", "tool_name": "Read", "tool_args": {"path": "deploy.md"}, "status": "success", "result": "方案甲：单机；方案乙：容器"}, {"kind": "assistant_message", "sequence": 2, "content": "建议先用方案甲。", "response_index": 1}]}}
{"topic_id": "deploy", "interaction": {"interaction_id": "cc-0002", "session_id": "session-b", "identity": {"user_id": "u1", "agent_id": "claude-code"}, "started_at": 1765803600.0, "outcome": "completed", "turn_events": [{"kind": "subagent_message", "sequence": 1, "content": "子 Agent 的调研报告"}, {"kind": "assistant_message", "sequence": 2, "content": "报告支持方案甲。"}]}}
```

交互的各个字段：

- `interaction_id` 与 `session_id` 不能为空，重交同一轮时沿用原来的交互标识；
- `identity` 是参与这一轮的执行者；
- `outcome` 取 `completed`、`cancelled` 或 `failed`；
- `turn_events` 至少一条，序号非负且严格递增，可以不从 0 开始，也可以不以用户消息开头；事件的字段与提交给 HiveMemory 的一轮相同；
- `model_used`、`started_at`、`completed_at` 与 `used_attachments` 可以省略，省略时分别是空串、未知、未知与没有附件。

**回放**：

```powershell
python scripts/replay/topics.py --dir $timeline --owner u1 --workspace w1 replay timeline-demo.jsonl
```

每确认一轮输出一行：

```json
{"line": 1, "interaction_id": "cc-0001", "topic_id": "deploy", "position": 1, "received_at": 1797377526.5382853}
{"line": 2, "interaction_id": "cc-0002", "topic_id": "deploy", "position": 2, "received_at": 1797377526.5485291}
```

再运行一次同样的回放，输出完全相同：两轮都按交互标识认出，不再追加，接收时间仍是第一次的。

**查看与读回**。命令前缀与上面相同：

| 命令 | 输出 |
|:---|:---|
| `list` | 按建立顺序列出全部话题，包括空话题，每个带轮数与末轮的首次接收时间 |
| `show deploy` | 一个话题的同样信息 |
| `lookup cc-0002` | 这一轮所在的话题、位置与首次接收时间，不输出正文 |
| `read deploy --first 2 --last 2` | 话题中第 2 轮的完整记录，包括交互正文；省略首位置时从第 1 轮起，省略末位置时到末轮为止 |

**更新标题与摘要**。给出上次看到的一组值和新的一组值：

```powershell
python scripts/replay/topics.py --dir $timeline --owner u1 --workspace w1 update deploy --seen-title 新建话题 --seen-summary 帮我比较两套部署方案 --title 部署方案比较 --summary "单机与容器两套方案的取舍"
```

上次看到的值已经不是当前值时报告冲突，不写入；当前值已经等于新值时直接成功。更新不改变话题的建立时间与任何一轮交互。

**重建索引**：

```powershell
python scripts/replay/topics.py --dir $timeline --owner u1 --workspace w1 rebuild
```

从原始记录重建索引，输出话题数、交互数与已索引的字节数，例如 `{"topics": 1, "interactions": 2, "indexed_bytes": 2305}`。索引文件丢失、损坏、与原始记录对不上，或由索引版本不同的工具建立时，普通的打开会自动重建，不需要先运行它；移动或替换过目录中的文件之后，运行一次。重建同时清空近期话题表（第 3 节），之后的 `runtime` 从空池开始。

## 3. 运行时回放

`replay` 由维护者给定每一轮的话题。`runtime` 换一种问法：只给出路由选择，由线上的话题使魔确认每一轮属于哪个话题，同时观察近期的话题池怎样变化（机制见 [Patchouli](../patchouli/README.md#34-话题时间线上的交互归属与话题池)第 3.4 节）。一次命令单独装配一座只含话题库的书库、一份话题运行时与话题使魔，打开目录中已经建好的话题库，按文件顺序逐行交出操作，等到一行的结果再交下一行，结束或中途出错时关闭话题库、释放目录：

```powershell
python scripts/replay/topics.py --dir $timeline --owner u1 --workspace w1 runtime --capacity 5 ops.jsonl
```

`--capacity` 必须给出，是话题池的容量。归属登记只在这一次运行内；话题池在每次访问之后写进目录的近期话题表，再运行时从那里读回，只留仍然存在的话题，至多容量个。已经收下的轮次仍由时间线回答。输入每行一条操作：

| `op` | 字段 | 输出的话题 |
|:---|:---|:---|
| `determine` | `interaction_id`、`target`（已有话题的标识或 `NEW_TOPIC`），可选 `initial_request` | 确认的话题；同一轮再次确定，沿用第一次的结果 |
| `query` | `interaction_id` | 已经确认的话题，未知时为 `null`；只查询，不算访问 |
| `receive` | `interaction`（一轮封口交互，字段同第 2 节），这一轮还没有确认时带 `target` | 实际收下这一轮的话题 |

`initial_request` 只在新建话题时作初始摘要；`receive` 首次确认并新建话题时，取这一轮第一条用户消息。每条成功的操作输出一行：行号、操作、交互标识、话题标识与操作之后的话题池（`pool`，从最久未访问到最近访问），`receive` 另带位置与首次接收时间，两者在写成之后按交互标识回查。输入不能指定位置、接收时间或池的顺序，多出的键报告错误。

**同一轮，两种首次确认的时机**。准备两个目录，各建立 A～F 六个空话题：

```powershell
foreach ($group in "group1", "group2") {
    $dir = ".hivememory/lab/topic-timeline/$group"
    python scripts/replay/topics.py --dir $dir --owner u1 --workspace w1 create A --init
    foreach ($topic in "B", "C", "D", "E", "F") {
        python scripts/replay/topics.py --dir $dir --owner u1 --workspace w1 create $topic
    }
}
```

`group1.jsonl` 在轮内先确认 I 属于 A，B～F 再各确认一轮推动话题池；然后查询、写回、再查询、重交，最后另一轮 I2 确认接续 A：

```json
{"op": "determine", "interaction_id": "I", "target": "A"}
{"op": "determine", "interaction_id": "IB", "target": "B"}
{"op": "determine", "interaction_id": "IC", "target": "C"}
{"op": "determine", "interaction_id": "ID", "target": "D"}
{"op": "determine", "interaction_id": "IE", "target": "E"}
{"op": "determine", "interaction_id": "IF", "target": "F"}
{"op": "query", "interaction_id": "I"}
{"op": "receive", "target": "A", "interaction": {"interaction_id": "I", "session_id": "s1", "identity": {"user_id": "u1", "agent_id": "runner"}, "outcome": "completed", "turn_events": [{"kind": "user_message", "sequence": 0, "content": "重跑两组评测"}, {"kind": "assistant_message", "sequence": 1, "content": "两组均已通过"}]}}
{"op": "query", "interaction_id": "I"}
{"op": "receive", "target": "A", "interaction": {"interaction_id": "I", "session_id": "s1", "identity": {"user_id": "u1", "agent_id": "runner"}, "outcome": "completed", "turn_events": [{"kind": "user_message", "sequence": 0, "content": "重跑两组评测"}, {"kind": "assistant_message", "sequence": 1, "content": "两组均已通过"}]}}
{"op": "determine", "interaction_id": "I2", "target": "A"}
```

`group2.jsonl` 去掉第一行与最后一行：系统直到写回时才第一次为 I 确认归属。各运行一次：

```powershell
foreach ($group in "group1", "group2") {
    python scripts/replay/topics.py --dir ".hivememory/lab/topic-timeline/$group" --owner u1 --workspace w1 runtime --capacity 5 "$group.jsonl"
}
```

两组的原文与写回顺序相同，话题池不同：

| 观察点 | group1：轮内已经确认 | group2：轮末首次确认 |
|:---|:---|:---|
| F 确认之后的池 | B、C、D、E、F | B、C、D、E、F |
| 写回前查询 I | A | `null` |
| 写回 I | A 的第 1 轮，池仍是 B～F | A 的第 1 轮，池变为 C、D、E、F、A |
| 再次查询与重交 | 查询得到 A；重交返回首次的位置与接收时间，池不变 | 同左 |
| I2 确认接续 A | 池变为 C、D、E、F、A | 不执行 |

第一组里 A 在写回前已经被换出，这一轮照样交回 A，写回不把 A 换回来；第二组的写回是对 A 的第一次访问，A 在此刻换入、B 被换出。最后用 `read A` 与 `list` 核对：两个目录的 A 都只有 I 一轮，B～F 仍然为空。

## 4. 出错时

失败时在标准错误中写明原因，以非零状态退出，标准输出只包含已经确认的结果。原因是错误码与 `details`，或者字段路径与违反的规则，不含交互正文与附件令牌。

- **回放在出错的一行停止**，报告行号与这一行能取得的标识，例如 `line 2 topic_id=deploy interaction_id=cc-0002: ...`，此前已经确认的轮次保留。修正输入后从头再回放整个文件即可：已经收下的轮次按交互标识核对，不另设回放进度。
- **同一交互标识、内容不同**：报告 `workspace.topic.conflict`，`reason` 为 `interaction_differs`，并带首次所在的话题。只补上原先未知的时间或模型也算内容不同，时间线不借重交修订已经收下的一轮。
- **指定的话题不存在**：报告 `workspace.resource.not_found`。回放不会隐式建立话题，先用 `create` 建立。
- **读取范围超出 1 到当前轮数，或首位置大于末位置**：报告这个范围与话题现有的位置，不缩短范围。
- **运行时回放同样在出错的一行停止**，报告行号与这一行能取得的 `op`、`interaction_id` 与 `target`，例如 `line 3 op=determine interaction_id=I3 target=Z: workspace.resource.not_found ...`，不带初始请求。确认归属失败不改变话题池。`receive` 已经写成、随后回查位置或读取话题池才失败时，这一行也按出错报告，写成的原文保留，再次运行时核对为重交。修正之后再运行整个文件：已经收下的轮次按交互标识核对，确认从头开始，话题池从上次运行留下的样子接着变化，输出的池因此可能与一次跑通时不同；要从空池开始，先运行 `rebuild`。
- **打开时发现原始记录中有坏行**：报告 `storage.read_failed`，`reason` 为 `invalid_record`，`offset` 是坏行在原始记录文件中的字节位置。文件保持原样，需要人工检查这一行。只有文件末尾没有换行的半行会在打开时自动清除。

## 5. 与线上实例的关系

回放目录与线上实例的话题互不可见：线上实例的话题系统用同样格式的时间线，保存在自己数据根的话题目录中，回放目录不在其中；回放写下的话题不会出现在线上的话题池中，也不会生成记忆。`runtime` 与线上用同一套书库、话题使魔与话题运行时，操作与话题库的开闭同样在话题线程上执行，区别只在装配：它使用命令给出的这一份库，不按 Workspace 另分目录，也不装配写作者，因此不为新话题命名。工具不解析各个 harness 的原始会话记录，输入需要事先整理成上面的格式；把会话记录导入试验实例、经过真实话题路由的做法见[把历史会话记录导入试验实例的话题](./history-import.md)。

## 6. 参考

- 入口：`scripts/replay/topics.py`；实现：`src/hivememory_lab/replay/topics.py`
- 话题时间线存储：`src/hivememory/memory_library/topics/`
- 话题使魔与话题运行时：`TopicFamiliar`（`src/hivememory/patchouli/services/topics.py`）、`TopicRuntime`（`src/hivememory/patchouli/topics/runtime.py`）
- 测试：[回放工具](../../tests/integration/hivememory_lab/replay/test_topics.py)
