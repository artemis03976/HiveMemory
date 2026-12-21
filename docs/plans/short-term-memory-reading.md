---
title: 短期记忆的读取
status: draft
owner: patchouli
scope: short-term-memory-reading
depends_on: []
code_paths:
  - src/hivememory/core/models/topic.py
  - src/hivememory/memory_library/short_term/store.py
  - src/hivememory/memory_library/short_term/sqlite_storage.py
  - src/hivememory/patchouli/services/short_term.py
  - src/hivememory/patchouli/contracts/local_routes.py
  - src/hivememory/patchouli/runtime/core.py
  - src/hivememory/patchouli/runtime/route_bindings.py
  - src/hivememory/patchouli/system.py
  - tests/unit/memory_library/short_term/test_store.py
  - tests/unit/patchouli/services/test_short_term.py
related_contracts:
  - docs/architecture/short-term-memory.md
  - docs/patchouli/memory-library.md
  - docs/contracts/routes-and-events.md
related_ideas:
  - docs/ideas/short-term-memory-and-context-compaction.md
last_reviewed: 2026-12-21
---

# 短期记忆的读取

## 1. 同一份进展，怎样只取需要的几条

评测话题 A 已收到 14 轮交互，短期库里有 3 条进展。第 2 条记下两组实验怎样分组，第 3 条记下发现旧缓存的经过，覆盖第 9～13 轮。第 14 轮的写作任务还在排队。

核对缓存问题时，可以只取第 3 条，也可以连同第 2 条一起读。若要跟进最新变化，每次只取末条即可。第 4 条写成之前只有 3 条可读，写成后再按编号读第 3 条，拿到的仍是当时的记录。

**一个 Workspace 内，每个话题的进展组成一条只追加的有序序列。调用方指定编号或连续范围，短期记忆按顺序返回完整条目。** 与[按位置读取话题交互](../patchouli/README.md#35-读取话题概况增量与按位置回读)一样，怎样选择和使用材料由调用方决定。

## 2. 短期库已有条目，哪些地方还读不到

[短期库](../../src/hivememory/memory_library/short_term/store.py)能按编号取一条，也能列出一个话题的全部进展。[短期使魔](../../src/hivememory/patchouli/services/short_term.py)写下一条时会读前文。短期记忆目前只通过[局部总线](../../src/hivememory/patchouli/contracts/local_routes.py)提供查询已安排位置和提交生成任务两项能力，其他调用方还无法按范围读进展。

[Patchouli 运行时](../../src/hivememory/patchouli/runtime/core.py)在没有写作者时仍能打开短期库，却没有装配短期使魔。现有[路由绑定](../../src/hivememory/patchouli/runtime/route_bindings.py)按可写性决定是否接纳请求。要在没有写作者的实例上查阅已有进展，读取需要单独判断库是否可用。

## 3. 一条局部路由读单条与片段

由 `ShortTermFamiliar` 提供 `short_term.read_entries(topic_id, *, belong_to, first=None, last=None)`。每次限定一个 Workspace 和一个话题，统一返回按编号递增的 `tuple[ProgressEntry, ...]`。首末相同就只取一条。

沿用从 1 开始的条目编号，首末都包含。省略 `first` 从第一条开始，省略 `last` 读到本次可见的末条。负数从末条向前数，`-1` 指最后一条。以 A 的第 4 条写成前后为例。

| 想读什么 | 范围参数 | 写成前的编号 | 写成后的编号 |
|---|---|---|---|
| 第 3 条 | `first=3, last=3` | 3 | 3 |
| 第 2～3 条 | `first=2, last=3` | 2、3 | 2、3 |
| 前两条 | `last=2` | 1、2 | 1、2 |
| 最近一条 | `first=-1` | 3 | 4 |
| 最近三条 | `first=-3` | 1、2、3 | 2、3、4 |
| 全部进展 | 省略两端 | 1、2、3 | 1、2、3、4 |

- **读取用条目编号，核对依据用交互位置。** 第 3 条的 `entry_number` 是 3，`first_position` 和 `last_position` 是 9 和 13。读片段也保留[原条目](../../src/hivememory/core/models/topic.py)的编号、正文、写成时间和原文坐标。无需先读第 2 条来推算第 3 条从哪一轮开始。
- **一次读取只认一个末端。** 相对位置在这次读取内确定。即使同时追加，第 4 条写成前后的“最近三条”也只会得到表中两种结果之一。要重复读取同一段，用上次返回的绝对编号。
- **边界约定（候选）。** 任一端传 0 时拒绝请求。其余范围与已有条目取交集，只有两条时读最近三条就返回两条。尚无进展、指定单条不存在或区间为空时返回空元组，不拿相邻条目替代。

[存储端口与 Store](../../src/hivememory/memory_library/short_term/store.py)的 `list_entries` 增加可选首末编号，省略时保留写作所需的全量读取。范围语义与存储介质无关。[SQLite 实现](../../src/hivememory/memory_library/short_term/sqlite_storage.py)只加载选中条目的正文。写入结果不明时仍用 `get_entry` 按原编号核对。

`last_positions` 给出已写成进展覆盖的末轮，`get_scheduled_until` 还计入待办。例子中这两个值分别是 13 和 14，都不能用作进展条数。

## 4. 读已有进展只要求库可读

[启动时](../../src/hivememory/patchouli/system.py)按开库结果[绑定读取能力](../../src/hivememory/patchouli/runtime/route_bindings.py)。库已打开时，即使没有写作者，短期使魔也能提供读取。可写性仍须单独检查写作者，不能因使魔已装配就允许接纳任务或启动消费者。关闭感知扫描、某话题暂停加工都不妨碍读取。

短期停用、开库失败和读取故障保留各自的错误，调用方能区分不可用与确实没有条目。读取不查队列、不等写作、不加载交互原文。话题普通换出后仍可按原编号取回进展，读取不刷新访问、不换入话题、不触发加工。

## 5. 怎样验证

**以 Patchouli 局部总线能独立读回进展为验收终点。** 本次不改变进展的生成与保存、话题读取、公开路由或对外展示。

1. 在同一 Workspace 按表中各范围读取，核对第 3 条单读、随片段读和重启后读到的正文与依据一致。另一 Workspace 使用相同话题标识时互不可见。
2. 带已有进展、不配置写作者启动，经局部路由读回原条目，写入仍被拒绝。分别验证库为空、停用、开库失败和读取失败。可写时核对写作接续与写入结果确认的既有行为。
3. 第 4 条排队时读末条仍得到第 3 条，写成后得到第 4 条。与追加并发读取最近三条，只能得到第 1～3 条或第 2～4 条。核对只取末条时存储层没有加载前文。
4. 将 A 换出后按编号读取，核对话题池成员和次序不变，未触发加工或原文回读。

## 阻塞问题

没有。
