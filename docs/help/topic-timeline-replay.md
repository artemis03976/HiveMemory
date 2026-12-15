---
title: 回查话题时间线
status: current
owner: project
scope: topic-timeline-replay-tool
code_paths:
  - scripts/replay/topics.py
  - src/hivememory_lab/replay/topics.py
  - src/hivememory/memory_library/topics/
related_docs:
  - docs/patchouli/memory-library.md
last_reviewed: 2026-12-15
---

# 回查话题时间线

本文说明怎样用回放工具在一个隔离目录中建立话题、按给定归属回放已经封口的交互，并在重启或重建索引之后按原来的范围读回。读完能回答：

- 输入要整理成什么样；
- 每个命令做什么、输出什么；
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

从原始记录重建索引，输出话题数、交互数与已索引的字节数，例如 `{"topics": 1, "interactions": 2, "indexed_bytes": 2305}`。索引文件丢失、损坏或与原始记录对不上时，普通的打开会自动重建，不需要先运行它；移动或替换过目录中的文件之后，运行一次。

## 3. 出错时

失败时在标准错误中写明原因，以非零状态退出，标准输出只包含已经确认的结果。原因是错误码与 `details`，或者字段路径与违反的规则，不含交互正文与附件令牌。

- **回放在出错的一行停止**，报告行号与这一行能取得的标识，例如 `line 2 topic_id=deploy interaction_id=cc-0002: ...`，此前已经确认的轮次保留。修正输入后从头再回放整个文件即可：已经收下的轮次按交互标识核对，不另设回放进度。
- **同一交互标识、内容不同**：报告 `workspace.topic.conflict`，`reason` 为 `interaction_differs`，并带首次所在的话题。只补上原先未知的时间或模型也算内容不同，时间线不借重交修订已经收下的一轮。
- **指定的话题不存在**：报告 `workspace.resource.not_found`。回放不会隐式建立话题，先用 `create` 建立。
- **读取范围超出 1 到当前轮数，或首位置大于末位置**：报告这个范围与话题现有的位置，不缩短范围。
- **打开时发现原始记录中有坏行**：报告 `storage.read_failed`，`reason` 为 `invalid_record`，`offset` 是坏行在原始记录文件中的字节位置。文件保持原样，需要人工检查这一行。只有文件末尾没有换行的半行会在打开时自动清除。

## 4. 与线上实例的关系

回放目录与线上实例的话题互不可见：线上的感知、检索与维护仍使用短期存储，回放写下的话题不会出现在话题池中，也不会生成记忆。工具不解析各个 harness 的原始会话记录，输入需要事先整理成上面的格式；把会话记录导入试验实例、经过真实话题路由的做法见[把历史会话记录导入试验实例的话题](./history-import.md)。

## 5. 参考

- 入口：`scripts/replay/topics.py`；实现：`src/hivememory_lab/replay/topics.py`
- 话题时间线存储：`src/hivememory/memory_library/topics/`
- 测试：[回放工具](../../tests/integration/hivememory_lab/replay/test_topics.py)
