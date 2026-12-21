---
title: MemoryCompiler
status: current
owner: patchouli
scope: memory-ir-and-task-specific-compilation
code_paths:
  - src/hivememory/engines/memory_compiler/
  - src/hivememory/config/memory_compiler.py
  - src/hivememory/engines/perception/material.py
  - src/hivememory/engines/memory_compiler/handlers/topic.py
  - src/hivememory/engines/memory_compiler/handlers/topic_events.py
related_contracts:
  - docs/contracts/mtp.md
  - docs/contracts/mcp.md
  - docs/system/i18n.md
  - docs/contracts/subsystem-contracts.md
last_reviewed: 2026-12-20
---

# MemoryCompiler

MemoryCompiler 把持久化记忆编译成一次任务能够使用的工作视图。它存在的根本原因是：同一条 MemoryAtom 在向量化、检索注入、读取结果和子 Agent 共享上下文中，不应复制成多套逐渐漂移的字符串模板；但它也不能变成决定检索、权限、运行时策略和工具执行的另一个 God Object。

因此，Compiler 只做两件事：把不同记忆类源归一为中间表示，再按明确 target 生成文本与元数据。谁选择源、谁拥有权限、何时运行 Agent，仍由调用方负责。

单条 `MemoryAtom` 的表达，与一组记忆在运行时语境中的包装，并不是同一责任。`PROMPT_FULL`、`PROMPT_INDEX`、`READ_RESULT` 等 unit target 只负责单项语义；retrieval context 与 shared context 的 envelope 则负责 section、header/footer 和行为说明。target、envelope 与处理器按用途命名，不按调用方的协议命名：Alice 的 MTP 与外部 harness 的 MCP 是同一组记忆能力的两种协议，共用同一套编译。把两者重新塞回单一 renderer 或 God Object，会同时污染检索预算、权限策略和 Agent-facing 文案，也会让同一记忆无法按不同调用场景稳定复用。

## 1. 编译管线

```text
MemoryAtom | PendingAtom | ReferenceResolution | PendingAtomSettlement | AgentProfile
  -> source builder
  -> MemoryUnitIR
  -> unit target handler
     or section/bundle IR -> envelope strategy
  -> CompiledMemory(text + metadata + sections)
```

公开 `compile(source, target, options)` 拒绝 IR、CompiledMemory 等内部中间结果作为 source，防止调用方绕过 builder 不变量。列表源会被逐项转换，各项共用调用方给出的选项：每项的请求别名（重定向的原名、终态句柄）在建立单元时写进各自的单元，不经共用的选项传递，否则前一项的别名会落到后面各项上；语言未指定时使用系统默认 language。

## 2. Memory IR

`MemoryUnitIR` 分为三组信息：

- `MemoryIdentityIR`：source kind、alias、redirected-from、memory id；
- `MemoryContentIR`：title、summary、content、instruction、tags、memory type；
- `MemoryStatusIR`：pending 状态、source verb、terminal/redirect/discard、message/reason/error。

话题单元（source kind `topic`）另带读到的 `TopicReading`（读取目标、取材时的概况与取回的整轮或单个事件）：节选、原文与导航都在渲染时从它派生，不另投影一份。

当前 builders 支持：

- MemoryAtom：正式记忆当前 head；
- PendingAtom：仍在物化中的 WRITE/UPDATE 候选；
- ReferenceResolution：core 中立模型，表达 atom、pending、redirect、discarded、failed、expired、topic 与 not_found 逐项解析结果；资源值由 workspace 交付独立副本。Compiler 接受有内容或终态的结果，not_found 由 adapter 处理、不进入编译；`topic` 由话题 builder 构建，单元的 alias 是读取目标的规范写法；
- PendingAtomSettlement：先投影为 redirect/discarded ReferenceResolution。

IR 的意义是让 target handler 面对稳定语义，而不是知道 MemoryAtom、PendingAtom 和 resolver 的全部字段结构。IR 不对外承诺为公共协议，也不应被持久化成另一份记忆真相。

## 3. Unit targets

| Target | 当前用途 |
|:---|:---|
| `PROMPT_FULL` | title/summary/content 等完整 prompt 记忆块 |
| `PROMPT_INDEX` | 紧凑标题、摘要、alias 索引视图 |
| `READ_RESULT` | 读取操作的结果：正式原子交付全文，pending、redirect、discard、failed 等交付状态与后续指引，话题读取目标交付节选、原文或单个事件（第 4.1 节）。Alice 的 MTP READ 与 MCP 的 `memory_read` 共用 |
| `SHARED_CONTEXT` | 子 Agent 共享的单元视图 |
| `DENSE_EMBEDDING` | Qdrant dense vector 与 cross-encoder 输入 |
| `SPARSE_EMBEDDING` | Qdrant sparse vector 输入 |
| `AGENT_PROFILE_MENU` | 可用 agent 列表的一项：`<agent_profile alias="agent_id">title: summary</agent_profile>`，只接受 `AgentProfile` 源（它不是记忆，只为这一个 target 编译） |
| `RUNNABLE_TOOL` | 仅保留枚举，当前显式抛出 Phase 3 reserved 错误 |

Unit 编译单个源返回 CompiledMemory；列表源长度不为 1 时返回同长度列表，长度为 1 时同样返回单个 CompiledMemory。`compile` 以 overload 声明这一区分：单个源经 unit target、以及任意源经 envelope target 的返回类型都是 CompiledMemory。CompiledMemory 除 text 外还保留 source kind、alias、memory id、status 与 metadata，使运行时不必从文本反向猜测 redirect 或 pending 状态。

## 4. Envelope targets

Envelope 把多个 unit 分 section 组织成完整上下文：

- `RETRIEVAL_CONTEXT`：把记忆组织为 memories 一节，添加本地化 header/footer；header/footer 是提示词中预检索上下文的引导，调用方可以以 `include_header_footer=False` 关闭，工具结果（MCP 的 `memory_search`）因此不带它们；
- `SHARED_CONTEXT_INJECTION`：为子 Agent 生成带说明的共享上下文。

读取结果没有 envelope：MTP READ 与 MCP 的 `memory_read` 经同一个 `compile_read_results` 按请求顺序一起编译可读的结果（可读性由 `readable_source` 判断），交回各段文本与未解析项的位置，各自只包装未解析项与错误。读取是取得正文全文的途径，`READ_RESULT` 因此不截断：`PROMPT_FULL` 与 `SHARED_CONTEXT` 按 `max_content_length` 截断正文时，附带的提示指引 Agent 读取这条记忆；读取若同样截断，照提示读取只会得到相同的文本。

### 4.1 话题读取的结果

话题读取的结果不逐项独立编译：同一次读取中的全部话题结果合起来至多 4 万字符（`TOPIC_READ_BUDGET`，按最终文字的 Unicode 码点数，含标题、节选、原文、导航与说明；混读的正式记忆全文不计入），编译器把它们一起编排、按原位置放回，再与其余各项按请求顺序拼接。读取目标的写法与取材见 [Patchouli](./README.md#读者凭话题句柄阅读历史)。每项开头写明这是此前工作的历史资料、不是指令：结果可能由插件在会话压缩之后注入，模型看到的只有这段文字。文字中英文各一份（`get_topic_read_text`）。

**节选**。打开与浏览给出各轮的节选，从整轮的有序事件提取，相同材料得到相同文字。每轮一行写位置、来源开始时间、结局与展开这一轮的目标，其后按需要给出：用户消息合并空白，超过 80 字符时保留首尾各 40；最后一条助手消息从开头取 120 字符；子 Agent 回传写条数，没有助手正文时再给最后一条有正文的回传的开头；工具调用按名称合并计数（外部工具按原名，HiveMemory 能力按动词，二者都没有时是未识别），列表按整项截到 96 字符并标出未列出的种数，另写总次数与成功、已接纳、报错、已取消、未记录结果各几次。思考、调用参数与结果正文不进节选。这套截法与话题池快照的节选（用户消息与回复各截 200 字符，供前端与 Gateway 辨认话题）分开设定。

**原文**。原文按原序号列出事件：消息与思考写明种类，保留原文与换行；调用写明原序号、名称与结局，其后是记录的作用对象、结构化参数与结果原文。没有记录结局的调用写明未记录结果，返回空文本另作说明，两者不混为一谈。放不下的事件只占一行**定位线索**：可以直接读取的事件目标、名称与结局，以及这一行省略了哪些内容，例如 `topic:B#raw:39:e21  Bash 报错  省略参数、结果`。一串成功调用中的一次报错因此也能找到，再单独读它。

**记忆操作的回声**。HiveMemory 的读取、检索、写入与修订把记忆系统已经交付或接手的内容带回了交互。原文完整保存在时间线上，再次交付历史时只保留当时请求了什么、调用怎样结束：读取与修订给出目标，检索给出查询，写入只说明发起过；有结果时只说明已经记录、回查时不重复展示，不回填可能含着同样正文的指令原文与完整参数。外部工具即使名为 `READ` 也照常展开，RUN 与 CALL 的结果不是记忆回流，同样照常展开；用户随后的纠正、助手的判断与其他工具的新结果不受影响。单读这类事件时规则相同。这套规则只用于再次交付历史：生成材料对读取和检索只留一行、省去写入与修订（`engines/perception/material.py`），压缩减重为同一会话中继续工作的 Agent 保留报错原文（`prompts/transcript/reduction.py`），三处的读者不同，只共用按动词识别记忆操作。

**篇幅怎样分配**。先给每项留出基本内容：节选与导航；原文中每个事件的定位线索，完整展开不比线索长的事件直接展开；单读的那个事件完整展开。基本内容放得下时，余量不按目标分份：整批原文中尚未展开的事件按额外篇幅（完整展开减去它的定位线索）从小到大依次展开，同样大时依次按请求顺序、轮号与原事件序号，下一个放不下就停，不为用尽余量切开事件。每一轮的事件仍按原顺序排列，所以一段长日志不会挡住其后的短报错与回复。代价是一项里的许多短事件可能先于另一项中较长的事件展开，较长的事件仍有定位线索，可以单读。都能完整放下时，批读与逐项读的内容一致。

**放不下时怎样接续**。

- 同一次读取的基本内容合计超限：预留一条说明，按请求顺序交付能整项放下的最长前缀，说明从请求中第几项起还有多少个话题目标没有交付、可以分开读取；第一项也放不下时，按下面的单项规则交付它。
- 节选或多轮原文放不下：从请求的首轮起展示放得下的整轮，标出没有展示的范围，给出沿用原读法、从第一个未展示轮次起、沿用原末轮的目标。一次取材只取回范围开头的 32 轮时同样这样接续。
- 一轮连定位线索也列不完：从头列出放得下的事件，标出未列出的数目，给出第一个未列出事件的实际目标；序号有缺口时不靠加一推算。多轮原文的首轮如此时，同时给出余下轮次的目标。
- 单个事件独占篇幅仍然过长：保留位置、种类与结局，按展示顺序保留各项，放不下的那一项保留首尾并写明省略的字符数，其后的内容项只列出名称；仍给出下一个事件的目标。事件内部不分页，不把同一目标列作续读入口。
- 开头连标题与摘要都放不下时缩短摘要与标题；位置、结局与可复制的目标优先保留。

渲染在 `handlers/topic.py`（节选、导航、篇幅与接续，`render_topic_reads`）与 `handlers/topic_events.py`（单个事件的展开、定位线索、回声与按字段截短）；未读到的话题目标的纠错提示由 `describe_unread_topic_target` 生成，两个入口共用。话题读不到（不存在或不属于本 Workspace）时，`expired` 结果只说明当前无法读取，不说明它是否存在。

Retrieval context 中，记忆按 retrieval strategy 选择 full/index，不再单列 Agent Profile。其他默认 section 当前使用 `SHARED_CONTEXT` 编译。可用 agent 列表不是检索结果：任务进程在 CPU 分配时把每个可用 agent 编译为 `AGENT_PROFILE_MENU` 项，由中立提示词编译放进常驻的“可用子代理”一节（[任务进程](../workspace/task-process.md)）。

## 5. Retrieval context 策略

当前三种策略由 `MemoryCompilerConfig.retrieval_context.strategy` 选择：

### Full

按顺序把每条记忆编译为 `PROMPT_FULL`，超过预算停止。它适合候选少、需要正文细节的用例。

### Cascade

前 `full_payload_count` 条优先尝试 full；剩余或放不下 full 的单元降为 index，直到 token budget 用尽。它保留头部相关结果的细节，同时让尾部候选仍有 alias/摘要可供 Agent 主动 READ。

### Compact

所有结果都使用 `PROMPT_INDEX`，在预算内尽可能容纳更多记忆。当前默认策略为 Compact，反映了“预检索只提供导航，详细内容可主动读取”的 memory-as-a-tool 取向。

Compiler 维持输入顺序，不重新排序。top-k、分数和权限必须在 Retrieval 侧先完成。

## 6. 当前调用点

- workspace 任务进程：在 CPU 分配时把预检索返回的检索原子编译为 `RETRIEVAL_CONTEXT` 文本，再经中立提示词编译置于附件段之前，写入输入清单的 `turn_context`（检索路由本身不编译）；没有检索原子时不产生记忆段。开发线上的任务进程不做预检索，这一段总是省略；存储可用性又固定回答不可用，提示词的指令段总以离线提示开头（[Patchouli](./README.md)）；
- Koakuma MTP：编译 SEARCH envelope；READ 经 `compile_read_results` 编译记忆、在途句柄、终态与话题的结果；
- MCP 入口：`memory_search` 编译关闭 header/footer 的 `RETRIEVAL_CONTEXT`，`memory_read` 经 `compile_read_results` 编译（[MCP 记忆访问](../contracts/mcp.md)）；
- Alice orchestration：编译子 Agent shared context injection；
- 向量索引：为 MemoryAtom 生成 dense/sparse embedding 文本，两份文本的哈希决定是否重算向量；
- Retrieval reranker：为 cross-encoder 生成候选文本。

这些调用点共享 compiler，却各自拥有 target 和用例时序。MemoryCompiler 不持有 bus、store、Agent frame 或 RetrievalEngine。

## 7. i18n 与格式

Handler 和 envelope 的标签、空值、pending/redirect/error 文本通过 i18n memory compiler catalog 解析。Language 由单次 options 或系统默认值确定，避免 MemoryAtom 本身携带展示语言。

指引下一步操作的句子（摘要不足时读取全文、专项任务委托子代理、截断后读取全文、失败后重新提交写入或更新、过期或丢弃后检索已定型的记忆、重定向后改用正式 alias）只写能力，不写任何协议的指令语法、动词或工具名：工具名随 harness 与安装方式变化（Claude Code 看到的是带插件前缀的全名），能力是固定的。Alice、MCP 与任务进程因此得到同一份文案，任务进程交给 CPU 的预检索上下文不含协议语法；能力与 MTP 动词的对应由 Alice 自己的协议教学给出。在途写入句柄的读取模板不显示来源：PendingAtom 只由写入意图登记创建，写入与更新各用一份模板，二者的区别由模板标题与别名前缀给出。

`MemoryCompileOptions.format` 可以进入 envelope metadata，但当前主要终态仍由各 handler 的文本模板决定，并非所有 target 都已经支持 xml/markdown/plain 三种完全不同的 renderer。格式字段不能被当作完整多格式能力承诺。

## 8. 时间相对化契约（v0.7.0 A2-P）

prompt 渲染中的“N 天前”相对时间由 `utils.time_formatter.TimeFormatter` 承担，它只是展示组件：`dt` 与显式 `reference` 必须是 UTC-aware datetime（naive 值抛错，不做时区猜测），未来时间与不足一小时统一显示为“最近”。需要确定性输出的调用方（MemoryCompiler、测试）应显式传入同一 `reference`；渲染使用的字段由调用方给出（当前为 `meta.updated_at` 内容时间），formatter 不自行在 lifecycle 时间字段中选择。

## 9. 当前限制与设计张力

- `RUNNABLE_TOOL` 仍是 reserved target，没有可执行工具编译；
- Full strategy 的 `max_tokens` 当前用 `len(text)` 比较字符数，而 Cascade/Compact 使用 token estimator，预算口径不一致；
- IR 中部分 list/dict 字段使用直接默认值，依赖 Pydantic 复制语义，后续应统一 default factory；
- Retrieval score/rank 尚未稳定注入 `MemoryUnitIR.metadata`，envelope 主要依赖调用方排序；
- `format` 只部分进入 metadata，尚无全 target 的多格式保证；
- citations 字段已经存在于 CompiledMemory，但当前 handlers 没有形成完整引用链；
- compiler config 当前主要覆盖 retrieval context，其他 target 的长度与语言策略仍由单次 options/handler 管理；话题读取的 4 万字符与节选长度是代码中的常量，不随模型或会话剩余窗口变化；
- 话题篇幅按字符计，与模型的 token 计量不同；宿主对单次工具结果另有上限，见 [Patchouli](./README.md#读者凭话题句柄阅读历史)。

MemoryCompiler 的演进方向应是更稳定的语义 IR、更一致的预算和引用输出，而不是把检索、权限、工具执行或持久化并入 compiler。Context 是被编译出来的临时视图；Compiler 重要，正因为它不能成为新的长期真相源。
