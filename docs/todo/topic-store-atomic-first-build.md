---
title: 话题库首次建库失败后留下打不开的目录
status: todo
owner: patchouli
scope: topic-store-first-build-leaves-unopenable-directory
code_paths:
  - src/hivememory/memory_library/topics/directory.py
  - src/hivememory/memory_library/topics/file_storage.py
  - src/hivememory/memory_library/topics/records.py
  - src/hivememory/patchouli/services/perception.py
related_docs:
  - docs/patchouli/README.md
  - docs/patchouli/memory-library.md
  - docs/help/topic-timeline-replay.md
last_reviewed: 2026-12-22
---

# 话题库首次建库失败后留下打不开的目录

## 问题与证据

一个 Workspace 第一次新开话题时，话题时间线存储先建目录，再取得目录锁、建原始记录文件、写下首条建立记录并同步落盘，最后建立索引（`TopicDirectory.create`）。首条建立记录写完之前任何一步失败，目录都会留下，而这个目录永远打不开：打开时先核对首条建立记录的 Workspace 归属，记录缺失或没有写完就拒绝打开，也不凭目录名初始化空库（[MemoryLibrary 与存储层](../patchouli/memory-library.md#16-话题时间线独立保存的交互原文)第 1.6 节）。存储原本的设想是“换一个新目录重试”，但文件存储为一个 Workspace 只用一个由完整归属推出的固定目录名，没有新目录可换。

2026-12-17 在分支 `refactor/patchouli-internal-systems` 上，以真实的话题运行时与交互提交服务复现（注入一次失败）：

| 首次建库在哪一步失败 | 留在目录中的文件 | 之后的每次访问 |
|---|---|---|
| 首条记录写到一半失败，没有写成 | `records.jsonl`（0 字节）、`store.lock` | `StorageReadError`（`first_record_incomplete`），导入以可重试的 `topic_storage_unavailable` 拒绝 |
| 首条记录已写下、同步落盘失败 | `records.jsonl`（一条完整记录）、`store.lock` | 按已有目录打开，照常接着用 |

同一进程内按已有目录打开由同一分支的修复完成；修复之前，进程内的重试会因目录已经存在抛出 `ValueError`，以 HTTP 500 返回，连接器 3 次之后放弃这一轮。进程在建目录与首条记录落盘之间被杀，留下的是第一行的情况。

## 影响范围

- 只在每个 Workspace 第一次写入话题时可能发生，触发条件是磁盘满、权限或文件被占用、进程被杀等；
- 一旦发生，这个 Workspace 的全部话题读写都失败：导入一直以 503 重试、游标不前进，任务进程的交互提交失败，话题列表与归属查询报告存储故障；
- 影响不止这一个 Workspace：感知的周期检查每次先列出建立过话题的 Workspace，而列出时任一目录核对不了归属就整次失败。只要留下一个这样的目录，所有 Workspace 的话题都不再自动写进展，每个检查周期记一条 `perception_workspaces_unavailable`，直到目录被删除。目录名与首条记录推出的归属不符（`directory_name_mismatch`）同样会让列出失败，这种目录不在本事项的触发条件之内，修好首次建库也不会消除它；
- 恢复只能由维护者手工删除这个目录。目录中没有完整的首条建立记录，删除不会丢失已经写成的内容；
- 开发者用的回放工具以 `create --init` 首次建库，同样会留下这样的目录，需要换一个回放目录（[回查话题时间线](../help/topic-timeline-replay.md)）。

可能的处理（未决定）：

- 首次建库先写进同级的临时目录，首条建立记录落盘、关闭之后再改名为正式目录：正式目录只要存在，就一定有完整的首条记录。需要决定残留的临时目录是否在下次建库时自动删除；这会改变“首条记录写完之前失败时保留现场”的现有失败语义，由 owner 决定；
- 打开时发现目录中没有完整的首条建立记录，就把它视为没有建过库、删除后重建：改动最少，但要先证明这样的目录里不可能有别的进程正在写；
- 维持人工处理，只在帮助文档中写明怎样识别并删除这样的目录。

## 完成条件

- 首次建库在任一步骤失败之后，这个 Workspace 在同一进程内与重启之后都能直接重试成功，不需要人工处理；
- 已经写成的首条建立记录不会被删除或覆盖，同一轮重试新开不会多建话题；
- 存储层按建目录、取得目录锁、建原始记录文件、写首条记录、同步落盘与建立索引各补一项失败注入的测试；
- 同步更新 MemoryLibrary 的“打开与恢复”“按 Workspace 存放”、Patchouli 第 3.4 节的限制条款与回放帮助。

## 追踪

- 现状与限制：[Patchouli](../patchouli/README.md#34-话题时间线上的交互归属与话题池)第 3.4 节“限制”；
- 首次建库与按已有目录打开：`TopicDirectory.create`、`TopicDirectory.open`（`src/hivememory/memory_library/topics/directory.py`），由 `FileTopicStorage` 决定用哪一个；列出 Workspace：`FileTopicStorage.list_workspaces`（`src/hivememory/memory_library/topics/file_storage.py`）；感知的周期检查：`PerceptionFamiliar.scan`（`src/hivememory/patchouli/services/perception.py`）。
