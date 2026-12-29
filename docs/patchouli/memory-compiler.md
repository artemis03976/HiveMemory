---
title: 记忆材料编译
status: current
owner: patchouli
scope: memory-views-and-progress-material
code_paths:
  - src/hivememory/engines/memory_compiler/
  - src/hivememory/config/memory_compiler.py
related_docs:
  - docs/patchouli/generation.md
  - docs/architecture/decisions/0012-memory-assets-and-consumption-views.md
last_reviewed: 2026-12-29
---

# 记忆材料编译

同一份资料有不同的读法。给向量索引用的文字强调标题和摘要，给执行者读的结果需要正文。写进展时还要把旧进展和刚发生的事分开，避免把已有知识当成本轮的新发现。

编译只处理调用方已经取得的资料。选材、授权、排序、请求模型和持久化由调用方负责。改变一种表达不改写来源，见[记忆资产与消费视图](../architecture/decisions/0012-memory-assets-and-consumption-views.md)。

## 进展材料

例如，进展已经写到第 10 轮，下一项覆盖第 11～13 轮。即使第 14 轮已经到达，短期使魔仍只交给编译器两组材料。

- **背景**按编号逐条列出已有进展的正文。没有进展时返回空串，由使魔选择提示词中的占位说明。
- **本段原文**按时间线位置逐轮呈现。轮号沿用原位置，取消和失败写在轮首。消息保留实际的事件顺序，缺少用户消息时不补造请求。

| 事件 | 交给写作者的内容 | 取舍 |
|---|---|---|
| 用户、助手、子 Agent 消息与思考 | 消息全文，思考去掉首尾空白，略过空白思考 | 保留子 Agent 实际交回的消息，不推测其内部过程 |
| 记忆读取、检索与运行 | 读取目标、检索查询或运行目标与已知结局 | 不重复整理已有记忆的正文 |
| 记忆写入、修订、委托及无法解析的指令 | 略过指令本身 | 例如委托的实际回复由子 Agent 消息表达 |
| 外部工具，即使与记忆操作同名 | 完整参数和已记录的结果，区分无结果记录、空结果与报错 | 单条结果超过 800 字符时保留首尾各 400 字符，省略标记另计，保住末尾报错 |

这里直接把两组有序记录编译成两段文本，不经过下文的记忆单元。节选只影响生成材料，不改变原文或感知计量。没有整段预算，超出模型窗口时由[生成控制器处理失败](./generation.md#失败重试与暂停)。

## 单项视图

通用编译入口先把正式记忆、在途写入、引用解析结果、结算结果或 Agent 图纸转换成内部表示，再按用途生成文本。内部表示分别保留身份、内容和状态。例如，读取一个已经重定向的别名时，需要把请求的别名和正式别名一起交付。调用方可以从结果的元数据得知状态，无需再解析文案。

| 目标 | 表达方式 |
|---|---|
| `PROMPT_FULL`、`PROMPT_INDEX` | 带正文的提示词片段，或只用于定位的紧凑索引 |
| `READ_RESULT` | 正式记忆交付全文，在途、重定向、丢弃和失败交付状态及指引。未命中由调用方报告 |
| `SHARED_CONTEXT` | 给子 Agent 使用的一项资料 |
| `DENSE_EMBEDDING`、`SPARSE_EMBEDDING` | [中期索引](./memory-library.md#派生索引与对账)使用的两种文本。前者列出标题、类型、标签和摘要，后者重复标题与标签后附摘要 |
| `AGENT_PROFILE_MENU` | 图纸的标识、标题与简介，供任务进程列出可用 Agent |

单项目标收到恰好一个来源时交回一个结果，其余数量按输入顺序交回列表。公开编译入口拒绝把内部表示或已有产物当成新来源。`RUNNABLE_TOOL` 只保留名字，调用会失败。

## 多项资料怎样组合

检索上下文把多条资料排列在同一节中。预检索上下文可以带头尾说明，工具回复可以关闭这段引导。子 Agent 的共享上下文使用独立的包装。两种组合都返回一个包含分节信息的结果。读取时则由调用方逐项组合。执行端保留这些编译入口，并不表示 Patchouli 已挂载检索或记忆读取路由。

检索上下文按输入顺序装入资料，下一项放不下就停止。预算只影响这里的展示。三种策略的计量口径有差异。

### Full

逐项编译带正文的视图。正文有单项长度上限，整体上限按文本字符数比较，即使配置名为 `max_tokens`。

### Cascade

前若干项优先尝试带正文的视图，放不下时再试索引，后续项只尝试索引。按估算的 token 数扣减预算。

### Compact

默认只编译索引，按估算的 token 数扣减预算。它适合先交代有哪些资料，再由执行者按需请求全文。

## 语言与时间

标签、空值和状态指引使用单次编译指定的语言或系统默认语言。指引写出下一步可以做的操作，协议语法由执行端提供。格式选项可以写入元数据，各目标仍各自决定实际排版。

prompt 渲染中的“N 天前”相对时间由 `utils.time_formatter.TimeFormatter` 承担，它只是展示组件：`dt` 与显式 `reference` 必须是 UTC-aware datetime（naive 值抛错，不做时区猜测），未来时间与不足一小时统一显示为“最近”。需要确定性输出的调用方（MemoryCompiler、测试）应显式传入同一 `reference`；渲染使用的字段由调用方给出（当前为 `meta.updated_at` 内容时间），formatter 不自行在 lifecycle 时间字段中选择。

## 参考

- [进展材料编译](../../src/hivememory/engines/memory_compiler/progress.py)与[混合事件测试](../../tests/unit/engines/memory_compiler/test_progress.py)。
- [通用入口](../../src/hivememory/engines/memory_compiler/compiler.py)、[内部表示](../../src/hivememory/engines/memory_compiler/ir.py)、[单项处理](../../src/hivememory/engines/memory_compiler/handlers/)、[组合策略](../../src/hivememory/engines/memory_compiler/envelopes.py)与[编译测试](../../tests/unit/engines/memory_compiler/)。
- [策略配置](../../src/hivememory/config/memory_compiler.py)、[任务进程](../../src/hivememory/workspace/process/allocation.py)、[子 Agent 共享上下文](../../src/hivememory/alice/orchestration/call/context.py)、[中期检索索引](../../src/hivememory/memory_library/mid_term/index.py)。
