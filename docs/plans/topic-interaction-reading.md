---
title: 话题原始交互的阅读
status: active
owner: patchouli
scope: topic-interaction-reading
depends_on: []
updates:
  - docs/PROJECT.md
  - docs/architecture/overview.md
  - docs/architecture/short-term-memory.md
  - docs/patchouli/README.md
  - docs/patchouli/memory-compiler.md
  - docs/workspace/capability.md
  - docs/workspace/read-view-and-write-intents.md
  - docs/contracts/routes-and-events.md
  - docs/contracts/subsystem-contracts.md
  - docs/contracts/mcp.md
  - docs/contracts/mtp.md
  - docs/help/setup.md
  - docs/help/claude-code-plugin.md
  - docs/help/codex-plugin.md
  - docs/help/pi-plugin.md
  - docs/help/deepseek-harness-plugin.md
code_paths:
  - src/hivememory/core/models/topic.py
  - src/hivememory/core/models/interaction.py
  - src/hivememory/core/models/reference.py
  - src/hivememory/core/mtp/parser.py
  - src/hivememory/patchouli/application/topic_management_service.py
  - src/hivememory/patchouli/contracts/local_routes.py
  - src/hivememory/patchouli/contracts/public_routes.py
  - src/hivememory/patchouli/runtime/bridge.py
  - src/hivememory/workspace/capability/actor/memory.py
  - src/hivememory/workspace/capability/backing.py
  - src/hivememory/workspace/resolution/backing.py
  - src/hivememory/workspace/resolution/memory.py
  - src/hivememory/engines/memory_compiler/compiler.py
  - src/hivememory/engines/memory_compiler/ir.py
  - src/hivememory/engines/memory_compiler/models.py
  - src/hivememory/engines/memory_compiler/builders/topic.py
  - src/hivememory/engines/memory_compiler/handlers/topic.py
  - src/hivememory/mcp_server/server.py
  - src/hivememory/agent_runtime/mtp/verbs/read.py
  - src/hivememory/agent_runtime/mtp/verbs/run.py
  - src/hivememory/alice/orchestration/call/context.py
  - src/hivememory/prompts/compilation.py
  - src/hivememory/prompts/mtp.py
  - src/hivememory/i18n/prompts.py
  - src/hivememory/i18n/mcp.py
  - src/hivememory/i18n/memory_compiler.py
  - src/hivememory/i18n/mtp_runtime.py
  - integrations/hivememory/skill-languages/
related_contracts:
  - docs/patchouli/README.md
  - docs/patchouli/memory-compiler.md
  - docs/contracts/mcp.md
  - docs/contracts/mtp.md
  - docs/workspace/read-view-and-write-intents.md
last_reviewed: 2026-12-20
---

# 话题原始交互的阅读

**只给 Agent 一个获准阅读的话题句柄，即使三层记忆和检索都关闭，它也能自行浏览历史，找到一轮交互，核对当时的原话和工具结果。**

## 1. 中断前拿到测试结果了吗

Agent 在新会话接手评测 A。话题有 28 轮，最近三轮都没说清楚测试的结局。它只知道话题标识，不知道该看哪一轮。假设第 24 轮只有一次工具调用，没有用户消息和助手回复。工具执行成功，返回的报告却说 B 组测试失败，随后这一轮被取消。只看最近几轮或问答节选都会漏掉这份依据。

2026-12-20 核对开发线代码（`ca19fbfc`）。[话题系统](../patchouli/README.md#35-读取话题概况增量与按位置回读)能查概况、按位置回读整轮原文。[选中话题的公开读取](../../src/hivememory/patchouli/application/topic_management_service.py)只取最近若干轮。[Workspace](../../src/hivememory/workspace/capability/backing.py) 调用时缺少必填的 `recent_limit`，还期待拿到完整的 `TopicData`，实际返回的是 `TopicRecentInteractions` 或空值。两处不匹配都能由 mypy 检出。[MCP 集成测试](../../tests/integration/system/test_mcp_memory_access.py)用替身实现了旧签名，测不到这个断点。[话题句柄的渲染](../../src/hivememory/engines/memory_compiler/handlers/topic.py)还要从进展条目推算原文范围。即使补上最近轮数，Agent 仍无法指定要查的历史位置。

用上述样本在临时话题库中回读，第 24 轮的最终回复节选为空。按位置读第 23～25 轮能取得原事件及其结果，追加第 29 轮、换出再重启也不改变这段材料。这个对照只验证了 Patchouli 内部按范围取材，前台还缺少从句柄走到这段原文的途径。

**找到轮次后，仍可能看不到关键事件。** 取[日常实例中同一话题的 45 轮交互](../ideas/tool-results-in-memory-processing.md#41-通用执行工具留下了哪些行为线索候选)作为话题 B 的回放样本。第 39 轮有 236 个事件，179 次工具调用中只有一次报错。序号 21 的 Bash 调用只返回了 137 个字符。把这一轮单独按[旧的进展原文展示方式](../../src/hivememory/engines/memory_compiler/handlers/topic.py)渲染，保留首尾共 40,000 字符，恰好会略去这次调用。读者需要能在长轮次中看见报错的位置，单独取回这次调用与结果。

## 2. 打开话题、浏览历史与阅读原文

沿用 [MCP 的 `memory_read`](../contracts/mcp.md#31-读话题句柄) 和 [MTP 的 READ](../contracts/mtp.md)。只知道话题的 Agent 可以先打开话题，从最近几轮向前浏览，找到要核实的位置再展开。已经知道轮号时可以直接读原文。

### 2.1 三个行为怎样取材

Patchouli 应用服务组合[已有的话题局部读取能力](../patchouli/README.md#35-读取话题概况增量与按位置回读)。话题系统保持现有六条局部路由，无须为三个行为分别增加读取方法。

| 读者要做什么 | 从话题系统取什么 | 交给读者什么 |
|---|---|---|
| 打开话题，辨认手上的工作 | 用 `topic.list_overviews` 按标识查概况，以当时的末轮为终点，用 `topic.read_interactions` 取最近 3 轮，不足 3 轮时取全部 | 具体话题句柄、标题、摘要、已接收轮数和最近几轮的节选 |
| 浏览历史，判断该展开哪里 | 从概况取得末轮位置，用 `topic.read_interactions` 取指定范围的整轮交互 | 按原轮号排列的节选，每轮附上展开该轮的目标，前后有历史时给出相邻范围 |
| 阅读原文，核对当时的依据 | 用 `topic.read_interactions` 取指定单轮或连续多轮。精确到事件时只取所在的一轮，按原序号选出该事件，保留下一事件的实际序号供续读 | 按原事件顺序展开可交付内容，保留轮号、事件序号和调用与结果的对应关系。单读事件沿用整轮的回声处理规则 |

打开空话题时只交付概况，说明尚未收到交互。只确认归属、还没交回的这一轮不计入历史。浏览和阅读都按话题内从 1 起的绝对位置取材，首末轮均包含。即使打开话题后又收到第 29 轮，指定第 23～25 轮仍取相同的材料。

**取材规模与交付篇幅分别控制。** [局部范围读取](../../src/hivememory/patchouli/services/topics.py)一次会取回所给范围的全部交互。Patchouli 先按概况核对整个请求，再对每个指定范围从首轮起最多取 32 轮。这个上限让一次常用的相邻浏览只需读一段，也避免为显示开头加载数千轮。它只约束应用服务一次取多少，读者仍可指定任意合法范围。整轮是最小取材单位，单轮本身的大小不受此限。

例如读 `topic:A#raw:1-2000`，只有 1,999 轮时整项越界。已有 2,000 轮时先取 1～32 轮，若篇幅只够展示前 9 轮，下一目标是 `topic:A#raw:10-2000`。即使仍有篇幅，展示完第 32 轮也给出 `topic:A#raw:33-2000`。续读始终从**读者实际看到的末轮**接续，保留请求的原末轮。原范围尚未读完时，浏览的“更晚”位置只放这个续读目标，避免给出两个重叠的方向。

### 2.2 交互节选让读者找到值得展开的轮次

打开话题与浏览历史共用同一套节选规则。每轮都给出可以直接复制的原文读取目标。读者看到“请进行拆分工作”时，可以通过助手末条辨认拆的是哪份计划。遇到第 24 轮这样的交互，即使没有问答，也要能看出哪一轮值得展开核对。

```text
第 24 轮 · 来源时间未知 · 本轮已取消    topic:A#raw:24
工具  evaluate×1
共 1 次调用，记录为成功 1 次
```

[日常样本](../ideas/tool-results-in-memory-processing.md#21-提前写与多写)的 1,566 轮中，224 轮标为取消，其中 217 轮仍有助手正文。用户和助手正文都为空的 4 轮中，2 轮有工具调用，另外 2 轮只留下子 Agent 回传。按结局或问答是否齐全过滤都会漏掉线索。

从[时间线上的整轮交互](../../src/hivememory/core/models/topic.py)和[有序事件](../../src/hivememory/core/models/interaction.py)直接提取。相同材料与规则产生相同节选，不调用模型、不另存目录。工作发生了哪些变化由[短期进展](../ideas/short-term-memory-and-context-compaction.md#31-进展条目与未整理的部分)归纳。这套节选与[话题池快照](../../src/hivememory/core/models/topic.py)的节选分开设定：后者把用户消息与回复各截 200 字符，供前端和 Gateway 辨认话题，不随本计划改变。

| 节选内容 | 提取规则 |
|---|---|
| 位置、时间与结局 | 每轮保留原轮号、来源开始时间和交互结局。来源时间缺失时标明未知，不用接收时间代填。正常结束、取消和失败只描述这一轮怎样结束 |
| 用户消息 | 短消息保留全文，长消息取首尾，兼顾开头的背景和末尾的要求。没有用户正文时省去该行，不推断唤醒原因 |
| 助手消息 | 取最后一条助手消息的开头，标作“助手末条”。它可能只是中途播报，之后仍可能发生工具调用。没有正文时省去该行 |
| 子 Agent 回传 | 有回传时单独标出条数。没有助手正文时，给出最后一条有正文的回传节选，标作“子 Agent 回传”，不并入用户消息或助手回复 |
| 工具调用 | 只列名称和统计。保留总次数、按名称合并的次数及整轮各类调用结局的次数。没有调用时省去该项 |

**每个工具调用事件只计一次。** 外部工具按原名、HiveMemory 能力按动词分别统计，例如外部工具 `READ` 与 `能力 READ` 分列。二者都没有时计入“未识别”。按首次出现的顺序列出，重复调用只增加次数。成功、已接纳、报错、已取消和未记录结果分别计数，零项可省略。已返回空文本的调用仍有结局，未记录结果的调用无法据此判断是否完成。

节选不展示调用目标、参数、命令、操作说明和结果正文，不解析 Shell，也不从工具名推断任务成败。思考正文不进入节选。若没有可摘录的问答，仍展示轮号、时间、结局和已有的活动线索。

**节选长度。** 消息先合并连续空白。用户正文超过 80 字符时保留首尾各 40 字符，助手或子 Agent 正文取前 120 字符，截断处另加省略号。工具列表用 `名称×次数` 逐项排列，以顿号分隔，先按 96 字符整项截断，另标未列出的种数。总数和结局统计覆盖全部调用。[一轮调用 142 次 Bash 的样本](../ideas/tool-results-in-memory-processing.md#41-通用执行工具留下了哪些行为线索候选)能列全 8 种工具。工具种类多或名称长时，读者仍需展开原文核对省略项。

### 2.3 从整轮原文定位到单个事件

每次交付都标明这是历史资料，把原文与系统给出的阅读提示分开。读整轮时先给出轮号、来源开始时间和整轮结局，再按原序号展开事件。消息按用户、助手、子 Agent 回传或来源记录的思考分别标明，保留原文和换行，不补写缺失内容。调用的参数按记录的结构展示，结果保留原文。历史里的指令和句柄只是引文，不执行，也不当成系统给出的导航。

第 24 轮能完整交付时，读者直接从序号 7 的调用与返回原文看出工具执行成功，报告却说 B 组测试失败。工具结局、测试结论和整轮中断各有依据。已经读全的事件无须再提示展开。

**整轮超长时，先让读者看见每个事件的位置。** 未展开的事件用一行列出可直接读取的目标、事件类型和省略的字段。目标中已有话题、轮号和原事件序号，无须另列一遍。工具调用还要保留名称和记录的结局。话题 B 第 39 轮的报错即使没有展开，读者也能在一串成功调用中找到它。

```text
topic:B#raw:39:e21  Bash 报错  省略参数和结果
```

读 `topic:B#raw:39:e21` 时，Patchouli 从第 39 轮按 [`TurnEvent.sequence`](../../src/hivememory/core/models/interaction.py) 选出序号 21 的事件，再交给表达层。一次工具调用和它的返回同属一个事件。对 Bash 等外部工具，一起展示实际记录的名称、参数、结局与结果原文。没有记录结果时明确标出，不能写成结果为空。其他事件的正文不占用本次交付的篇幅。这个读法不改变整轮存储，也不需要单独的事件索引。

#### 回看记忆操作时保留什么

**原始交互完整保存，只在再次交付历史时过滤[记忆操作的回声](../ideas/memory-operation-echo.md)。** 假设话题 C 第 24 轮读过第 10 轮。读者回查第 24 轮时，可以知道当时查了什么、调用怎样结束、读完后 Agent 有什么新发现。第 10 轮的返回正文不随第 24 轮再次展开。单读第 24 轮的这次调用也一样。

```text
第 24 轮 · 事件 7 · 能力 READ · 成功
当时读取的目标  topic:C#raw:10
已记录返回结果，回查历史时不重复展示记忆正文
```

两个入口按 [`TurnEvent.verb`](../../src/hivememory/core/models/interaction.py) 识别记忆操作。打开和浏览仍按第 2.2 节统计每次调用。整轮、多轮与单事件原文共用以下规则，每项都保留原序号、动词和实际记录的结局。

| 历史中的操作 | 可交付的行为线索 | 回查时省去的内容 |
|---|---|---|
| `READ` | 当时请求的目标，保留顺序 | 全部返回正文，涵盖任意资源、混合批读和嵌套的话题原文 |
| `SEARCH` | 当时的查询 | 返回的检索结果 |
| `WRITE` | 发起了主动写入 | 写入正文和返回内容 |
| `UPDATE` | 当时请求修订的目标 | 修订指令、提交的正文和返回内容 |

只从 `targets` 和 `SEARCH` 的 `tool_args.query` 提取表中允许展示的线索，不回填可能含有相同正文的 MTP 指令原文或完整参数。`ACK` 只说明请求已接纳。结果缺失、返回空文本和有结果但因回声省去正文分别说明。普通外部工具即使名为 `READ` 也不按记忆操作处理。`RUN`、`CALL` 和无法识别的调用按实际记录展开，缺失名称或结局时标明未知，不从自由文本猜测记忆操作。用户的纠正、Agent 随后写下的判断和其他工具产生的新证据照常保留。

这套规则只用于再次交付历史。[生成材料](../../src/hivememory/engines/perception/material.py)对读取和检索只留一行，省去写入与修订。[压缩减重](../../src/hivememory/prompts/transcript/reduction.py)服务于同一会话中继续工作的 Agent，保留报错原文供它恢复。三处的读者不同，只共用按动词识别记忆操作，各自决定展示什么，不互相复用渲染。

历史目标只说明当时请求了什么。回查不重新执行操作，不把旧的 `topic:current` 换成本轮话题。读者另行读取具体目标时重新授权，取得的是该次请求可见的内容，不承诺复现当时的返回值。

### 2.4 话题句柄与可见性

**话题池只表达近期注意范围，普通换出不影响历史阅读。** `topic:<id>` 始终指向同一条话题时间线。其他会话把 A 挤出话题池后，读者仍可用原句柄查看概况、浏览和展开原文。A 在池外收到的新交互也能读到，先前记下的轮号仍指向原来的交互。

句柄只用于定位。每次读取都要通过 `memory.read` 授权，交付前核对 Workspace 归属与可见性。读具体句柄不路由、不刷新访问、不换入话题、不触发加工。只有支持当轮信息的 MCP 请求读 `topic:current` 时，才在授权后按已有规则为本轮确定话题，再按真实句柄读取。工具说明和前台提示要能让 Agent 知道可以读话题，不连带宣告中期检索或写入可用。

### 2.5 从句柄指定读法、轮次与事件

**系统给出资源句柄，读者选择怎样读、读到哪里。** 以 `topic:A#raw:23-25` 为例，`topic:A` 是系统签发的话题句柄，后半段是这次请求的读法和范围。读者可以直接复制目标，也可以在已知句柄上自行指定范围，无须为每段原文再领取句柄。示例中的 A、B 代指系统实际交付的话题标识。

| 读取目标 | 含义 |
|---|---|
| `topic:A` | 打开话题，读概况与最近 3 轮的节选 |
| `topic:A#browse:21-25` | 浏览第 21～25 轮的节选 |
| `topic:A#raw:24` | 展开第 24 轮的原文 |
| `topic:A#raw:23-25` | 展开第 23～25 轮的原文 |
| `topic:A#raw:24:e7` | 只读第 24 轮里原序号为 7 的事件 |

读法只有 `browse` 和 `raw`。两者的轮次都写一个正整数或首末两个正整数，首轮不大于末轮。只有 `raw` 使用单个轮号时才能追加 `:e<序号>`。事件序号是原记录中的非负整数，可以从 0 或其他值开始，也可以有缺口。即使第 24 轮只有序号 7 这一个事件，也用 `e7`，不能按列表下标或展示顺序重新编号。

按完整目标解析，保留已有话题标识的写法。关键字区分大小写，数字用十进制 ASCII 数字，不带符号和多余的前导零，目标内部不插空格。相等的首末轮合法，生成目标时写成单轮。识别到 `topic:` 前缀后只走话题解析，非法后缀、数字无法解析或不支持的旧写法都不回退到记忆别名。

工具说明、结果中的示例和两个入口的解析规则使用同一套写法。遇到 `#turn:24`、`#browse:24:e7`、`#raw:23-25:e7` 或倒置范围，指出出错的目标和正确写法。指定的轮次或事件不存在时，说明未找到该位置，不改读相邻事件、整轮或概况。

未读到的原因只判定一次。解析函数失败时给出写法错误或旧进展引用。解析成功、读取视图却按未命中交付，就是位置不存在。两个入口对未解析的话题目标调用编译器包中与 [`readable_source`](../../src/hivememory/engines/memory_compiler/compiler.py) 并列的同一个函数取得提示文本，只负责包装，不各写一份判断。`topic:current` 未解析时沿用第 3.3 节的提示。

`topic:current` 只用于打开当前话题，不能附加后缀。随后用返回的具体句柄指定轮次与事件。旧的 `topic:A#3` 指第 3 条进展。本次不提供进展读取，遇到旧目标时明确提示只能用具体话题句柄重新打开历史，不猜测这条进展覆盖的范围，也不把 3 当作轮号。

[MCP](../../src/hivememory/mcp_server/server.py) 与 [MTP READ](../../src/hivememory/agent_runtime/mtp/verbs/read.py) 都按字符串列表提交读取目标。[MTP 解析器](../../src/hivememory/core/mtp/parser.py)能拆出上表中的目标，[话题句柄解析](../../src/hivememory/core/models/topic.py)还不识别这两种后缀。

把读法和范围写在每一项中，既能直接复制交付结果中的目标，也能让同一次读取中的各项使用不同范围。若给整次请求一组公共参数，就无法分别指定。逐项传入结构化的句柄、读法和起止位置便于约束字段类型，但要同时调整两个入口、[操作请求](../../src/hivememory/workspace/contracts/operations.py)和[连接器对读取目标的识别](../../integrations/hivememory/connector/core/memory_tools.py)。

### 2.6 只给一个话题句柄，读者怎样继续读

前台只需告知“此前的评测记录保存在话题 `topic:A` 中，需要回顾时可以读取该话题”。入口说明负责教 Agent 怎样发起读取。MTP 用 `⟪ READ | topic:A | ⟫`，MCP 用 `memory_read` 的 `{"aliases":["topic:A"]}`。两者交付同样的历史资料。系统生成的阅读提示只给出可复制的目标，不嵌入任一协议的调用指令。

**打开话题。** 先交付概况和最近 3 轮的节选。以下示例省去摘要和各轮的节选正文。

```text
历史资料 · 评测 A · topic:A · 共 28 轮 · 第 26～28 轮节选
第 26 轮    topic:A#raw:26
第 27 轮    topic:A#raw:27
第 28 轮    topic:A#raw:28
更早  topic:A#browse:21-25
```

**浏览相邻轮次。** 读 `topic:A#browse:21-25` 后，第 24 轮的节选如第 2.2 节所示。这次结果带有“更早 `topic:A#browse:16-20`”和“更晚 `topic:A#browse:26-28`”。两端都从实际展示范围紧邻的一轮起，最多各取 5 轮，到首轮或当时的末轮为止。没有相邻轮次的方向不显示。每段始终从早到晚排列。3 轮和 5 轮只决定打开时展示多少、提示中建议翻多少，不限制读者自行指定的范围。系统无须保存阅读游标。

**按需要展开或停下。** 读者看到评测调用后，复制 `topic:A#raw:24` 就能核实报告。若还想了解准备工作，此时两个目标都已可见，可以合并成 `⟪ READ | [topic:A#raw:24, topic:A#browse:16-20] | ⟫`。[批量读取只能合并已知目标](../ideas/memory-read-side.md#36-这次交付之后读者能请求什么)。已经从别处拿到位置的读者可以直接读那一轮或那个事件。

打开 `topic:B` 看到第 43～45 轮，读 `topic:B#browse:38-42` 发现第 39 轮有一次报错。展开 `topic:B#raw:39` 后才知道报错发生在事件 21。短结果可能已经完整展开，此时可以停下。如果只看到定位提示，沿 `topic:B#raw:39:e21` 就能核对那 137 个字符，无须重读其余 235 个事件。

### 2.7 一次读取的篇幅怎样分配

**同一次 READ 中的所有话题结果共享 40,000 字符。** 按交付语言下最终话题文本的 Unicode 码点数计算，包括标题、位置、正文、分隔、导航和省略提示。一个列表里有多个话题或同一话题的多个目标，都只算一份预算。混合读取时，[正式记忆原子的全文交付](../patchouli/memory-compiler.md#3-unit-targets)保持原样，不占用这份预算。协议包装与错误提示由入口负责。

按事件正文、调用目标、参数和结果的字符数估算，[近期 86 轮交互](../ideas/tool-results-in-memory-processing.md#41-通用执行工具留下了哪些行为线索候选)中有 49 轮原始材料超过这个长度，其中 41 轮的每个事件单独都能放下。这说明单读事件能解决样本中多数超长轮次的回查问题。实际交付还要计入展示格式。首版上限不随生成模型或会话剩余窗口变化，也不沿用感知的 token 计量或生成时对单次工具结果的截断上限。

[MTP](../../src/hivememory/agent_runtime/mtp/verbs/read.py) 和 [MCP](../../src/hivememory/mcp_server/server.py) 目前各自逐项编译再拼接。本计划把整批话题结果的篇幅分配与展示交给两个入口共用的 [MemoryCompiler](../../src/hivememory/engines/memory_compiler/compiler.py)。编译器只使用已经授权并取到的材料，入口按原请求顺序组合各项结果，保留重复项与各自的错误提示。

**先确定可交付内容，再计算篇幅。** 第 2.3 节省去的记忆正文不参与长度比较或余量分配。下文的完整展开指展示该事件本次允许交付的全部内容。行为线索和省略说明已列全时，该事件就已读完。

1. **先给每个目标留出基本内容。** 打开话题保留概况、最近几轮的节选和导航。浏览保留所选轮次的节选和导航。读整轮保留每个事件的定位线索，若完整事件比提示更短，直接放入原文。明确指定一个事件时优先交付该事件的可读内容。基本内容合计已超限时按第 2.8 节处理。
2. **再用余量展开事件。** 余量不按目标分份，已经交付完整的目标不再参与。整批原文目标中尚未展开的事件按第 2.8 节的次序依次展开，下一个放不下时停止，不为耗尽余量切开事件。一项里的许多短事件可能先于另一项中较长的事件展开，较长的事件仍保留定位线索，可以单读。

例如同时读 `[topic:B#raw:39, topic:B#raw:40]`。用完整 UUID 和第 2.3 节的紧凑写法估算，两轮的事件定位线索分别约占 16,800 和 3,650 字符。先保留两轮的线索和必要提示，剩余篇幅按两轮全部事件的额外篇幅从小到大展开。若第二项换成一段已经完整交付的浏览节选，余量只用于第 39 轮的事件。

### 2.8 超长交互怎样展开与续读

**按完整展开所需的额外字符数选择事件，按原顺序展示。** 一个事件的额外篇幅是它完整展示的长度减去原本那行定位提示的长度。整批原文目标中的事件共用一个次序：额外篇幅小的先展开，同样大时依次按请求顺序、轮号、原事件序号选择。每项最后仍按时间线排列，未展开的事件就地保留提示。这样一段长日志不会挡住后面的短消息和工具结果。规则偏向短事件，长事件保留独立读取的入口，不根据内容或所属目标猜测哪一条更重要。

**续读目标必须能让读者取得本次没有看到的材料。** 分配篇幅时预留说明和续读目标的位置，明确区分预算截断、回声省略、原记录缺失和读取失败。只因回声省去的正文不提供展开或重试入口，仍可沿原序号继续读后面的事件。

| 哪些内容放不下 | 如何继续 |
|---|---|
| 同一批里各项的基本内容合计超限 | 只看话题项，预留一条说明后，按请求顺序交付基本内容能放下的最长前缀。说明从请求中第几项起还有多少个话题目标未交付。第一项也放不下时，按下列单项目标的规则处理它。只有单独读取能多取得内容时才提示拆开读。其他类型的结果照常交付 |
| 单个多轮目标的节选或事件线索仍然过多 | 从请求首轮起展示能容纳的连续轮次，标出实际范围和剩余范围，给出沿用原读法、从首个未展示轮次开始的目标。首轮自身过长时先处理这一轮 |
| 单独一轮连定位线索也列不完 | 从头按原顺序列出能容纳的事件，标出未列出的事件数，给出第一个未列出事件的读取目标。单读事件时给出同一轮中下一条可读事件的实际目标，遇到序号缺口不靠加一推算，到本轮末尾停止 |
| 单个事件独占预算仍然过长 | 保留原位置、类型和已有的调用结局。为说明和下一事件预留位置，按展示顺序保留字段，超长字段在剩余额度内保留首尾，标出截断字段与后面未展示的字段。事件内部暂不分页，不把同一目标列作续读入口。下一事件只能用于查看后续交互 |

几种超限可以同时发生。例如读第 39～45 轮，首轮只能列出前半段事件时，同时给出第 39 轮中第一个未列出的事件和 `topic:B#raw:40-45`。两者分别接续本轮和余下轮次。极长标题、摘要或工具名也计入预算，必要时缩短并标出省略，位置、结局和可复制的目标优先保留。

## 3. 从一次 READ 到话题原文

### 3.1 谁决定读什么

以同读第 24 轮和第 16～20 轮节选为例，两个协议入口都只提交一次 [`ResolveReferencesRequest`](../../src/hivememory/workspace/contracts/operations.py)。同批请求中两项可以读不同范围，无须把整段历史交给执行者挑选。

1. **Workspace 授权并解析引用。** [actor API](../../src/hivememory/workspace/capability/actor/memory.py) 在入口授权一次。只有 MCP 提供了回调且列表含精确的 `topic:current` 时，才调用一次回调，替换本批所有当前话题引用。[读取视图](../../src/hivememory/workspace/resolution/memory.py)逐项分派，保留顺序和重复项。话题不进入写入意图登记、原子缓存或检索，不记命中和引用。非话题项沿用原有解析和引用规则。
2. **Patchouli 取回指定的证据。** [话题应用服务](../../src/hivememory/patchouli/application/topic_management_service.py)从授权范围取得 Workspace，经局部总线以 `by_id` 取概况，核对话题标识和归属，再用 [`read_topic_interactions`](../../src/hivememory/patchouli/contracts/local_routes.py) 读取第 2.1 节的范围。每项以它取得的概况为准，保留当时的标题、摘要和末轮。后来的追加、换出、改名不改变这次取材。各项之间不锁表，也不承诺整批处于同一时刻。
3. **MemoryCompiler 组织读者能看到的内容。** 逐项解析结束后，[MTP](../../src/hivememory/agent_runtime/mtp/verbs/read.py) 与 [MCP](../../src/hivememory/mcp_server/server.py) 把有内容的结果按原序交给同一个编译入口。编译器不访问总线，不读存储。两个协议各自处理警告、未解析项与错误包装，不再独立截断或分配篇幅。

### 3.2 哪些契约一起修改

**前台历史阅读只增加一条 Patchouli 公开路由。** [Gateway](../../src/hivememory/gateway/context.py) 继续用 `TOPIC_GET_DATA` 取最近若干轮作为路由背景，保留其参数、返回类型与降级行为。前台需要知道当时共有多少轮、实际取到哪一段，以及下一条事件的位置。把这些需求放在同一条历史读取路由中，三个读法共用。话题使魔、局部路由、话题池、时间线和索引均不扩展。

| 契约 | 需要表达的事实 |
|---|---|
| [Core 的话题模型](../../src/hivememory/core/models/topic.py) | `TopicReadTarget` 由统一的解析与格式化函数读写，包含具体话题标识、读法（打开、浏览、原文）、可选首末轮及原事件序号。打开没有范围，单轮用相同首末轮表达。解析失败时给出固定原因（写法错误或旧进展引用）。只有通过语法校验的具体目标才能交给 Patchouli |
| [公开路由](../../src/hivememory/patchouli/contracts/public_routes.py)与[绑定](../../src/hivememory/patchouli/runtime/bridge.py) | `TOPIC_READ_HISTORY` 对应 `patchouli.public.topic.read_history`，签名为 `(*, identity_scope: IdentityScope, target: TopicReadTarget) -> TopicReading \| None`。应用服务按一项目标取材。同步路由清单、[读取端口](../../src/hivememory/workspace/resolution/backing.py)和[总线适配器](../../src/hivememory/workspace/capability/backing.py)，去掉 Workspace 对旧签名的调用 |
| `TopicReading` | 与 `TopicReadTarget` 同在 Core 的话题模型中，保留请求目标和 [`TopicOverview`](../../src/hivememory/core/models/topic.py)。读多轮或整轮时携带实际取回的 `TopicInteraction` 序列，原位置即实际范围。单读事件时只带选出的 `TurnEvent` 和下一事件序号（若有），不构造只剩一条事件的假交互。空话题可以打开，只有打开允许材料为空。浏览与原文的材料为空即可见话题中指定的位置不存在，此时保留概况，由读取视图按未命中处理 |
| [`ReferenceResolution`](../../src/hivememory/core/models/reference.py) 与[话题编译单元](../../src/hivememory/engines/memory_compiler/ir.py) | 沿用 `kind="topic"`，两处的 `topic` 都承载同一份 `TopicReading`，移除读取链路中的 `TopicData` 与 `topic_entry`。RUN 解析话题目标时只以 `kind="topic"` 表明目标是话题，不带材料（第 3.4 节），只有 READ 的话题结果交给编译器。由[话题 builder](../../src/hivememory/engines/memory_compiler/builders/topic.py)按实际话题和请求范围生成规范目标，不带工作 actor、授权范围或存储对象 |

**整批只算一次预算。** 在现有 [`READ_RESULT` 编译路径](../../src/hivememory/engines/memory_compiler/compiler.py)中，列表输入先按原位置建立单元，集中处理其中的话题单元，再按原位置放回。只剩一个可交付结果时沿用单项编译行为，走同一套篇幅规则。保留每项各自的请求别名、重定向和在途句柄：请求别名在建立单元时写入各自的单元，不经整批共用的编译选项传递，免得前一项的别名落到后面各项。两个入口共用可读性判断、编译与按序拼接。话题阅读不再使用生成用的 `transcript_config`，它在编译选项中只有旧的进展原文渲染一个使用方，随之删除。不增加跨层 IR、检索策略或第二套文本拼装逻辑。

### 3.3 未命中、故障与取消

| 发生了什么 | 本次 READ 如何结束 |
|---|---|
| 未获 `memory.read` 授权 | 整次拒绝，不确定当前话题，也不查任何目标 |
| 话题不存在或不属于本 Workspace | 公开路由统一返回 `None`，沿用话题的 `expired` 结果，只说明当前无法读取。不能声称已换出、已沉淀或已删除，不能透露是否存在 |
| 目标写错、旧进展引用、轮次越界或事件缺失 | 该项按 `not_found` 处理。语法和旧引用在取材前识别，位置只在确认可见后判断。按请求项号提示正确写法或缺失位置，不用别的原文补齐 |
| 没有当轮信息 | MCP 中的 `topic:current` 未解析并提示需要连接器补充，其他项照常。MTP 不确定话题，提示改用已知的具体句柄。当前话题的确定过程本身失败时整次失败 |
| 总线或存储不可用、超时、读出的范围有缺口 | 整次按原有技术错误路径失败。已核对合法的范围必须连续完整，不能当作空历史或恰好读到了结尾。混读中期记忆时若中期读取报错也遵循此规则。只读话题不依赖中期健康检查 |

部分未解析时保留成功项，MTP 通过 warning、MCP 在结果末尾说明。全部未解析时保留 MTP 的 `mtp.read.alias_not_found` 和 MCP 的 `workspace.resource.not_found`，MCP 缺当轮信息时仍优先 `request.turn_required`。话题的纠错提示由第 2.5 节的同一个函数生成，在各协议本次返回中给出，只含请求项号、固定原因和用法，不将异常正文、其他 Workspace 的信息或原文写入错误和日志。

取消沿调用链传播，停止后按现有读取视图和话题运行时的关闭规则拒绝新读。读取不留游标，不重试，不回滚已经确定的当前话题。直接读取可以用同一位置重新发起。并发追加不会挪动原位置，重新打开话题则可能看到更新的概况。

### 3.4 兼容与使用提示

- 沿用 `memory_read(aliases, turn)`、MTP READ 和现有操作请求。连接器仍只为读 `topic:current` 补充本轮信息。已发出的具体句柄可直接打开新时间线中同一话题，旧进展引用按第 2.5 节提示。无需迁移数据、改配置或启用短期记忆。旧日志导入、话题退役与丢弃均不在本次范围内。
- [RUN](../../src/hivememory/agent_runtime/mtp/verbs/run.py) 与 UPDATE 也会经过引用解析。actor API 在各自授权之后、进入读取视图之前识别 `topic:` 前缀，不读话题。RUN 得到不带材料的 `kind="topic"`，仍由 MTP 报话题不能运行。UPDATE 沿用基础不存在的错误。只获这两项许可的调用方因此得不到历史，也不会为一次被拒的请求取回整段原文。[CALL 的共享引用](../../src/hivememory/alice/orchestration/call/context.py)在提交读取前跳过话题目标，按未找到记日志，不取材，也不把话题原文注入子线程。
- [MTP 教学](../../src/hivememory/prompts/mtp.py)只在允许 READ 时说明可用的具体目标。[存储离线提示](../../src/hivememory/prompts/compilation.py)区分话题原文与依赖中期库的能力，保持原有存储健康结果。同步 [MCP 说明](../../src/hivememory/i18n/mcp.py)和[连接器中英文使用说明](../../integrations/hivememory/skill-languages/)，明确 `topic:current` 的适用条件。保留压缩后只交付指针的做法，不向 Agent 额外推送话题或正文。

## 4. 整体验收

1. **从一个句柄找到依据。** 关闭短期记忆，不装配中期、长期与检索。经真实操作入口只给出 A 的句柄与第 1 节的问题，不透露工具名和轮号。核对打开时的 3 轮与单独浏览相同轮次的节选一致。沿提示向前浏览，发现第 24 轮，展开后能区分工具、测试与整轮各自的结局。直接读第 23～25 轮或第 24 轮的事件 7 也能核对同一依据。记录每个目标首次可见的时刻、读了几次、是否误把节选当成全文。
2. **翻到历史两端。** 从末轮向前翻到首轮，检查相邻范围不重叠、不漏轮，反向浏览能回到末轮。空话题、只有 1～3 轮和最后一段不足 5 轮时，不给出越界或空的目标。
3. **从长轮次找回短结果。** 用话题 B 的分布构造脱敏样本，让整轮超出交付预算，事件 21 单独可以放下。仅凭节选发现报错，在整轮中找到事件 21。无论该事件是否已经展开，单读都能逐字核对参数和 137 字符的结果，不带回其他事件的正文。另用长日志后跟数条短消息的样本，核对先展开额外开销小的事件、相同开销按原位置选择，最终展示顺序不变。
4. **核对节选和原文的差别。** 对照只有子 Agent 回传、末条播报后取消、重复调用夹有一次罕见调用的轮次。检查角色和轮号，名称省略时总数仍与各类结局计数之和一致。只改变普通外部工具的参数或结果正文，节选应保持相同，细读能核对差异。把已返回的空文本改为未记录结果，节选统计应随之变化。
5. **在两个入口复用目标。** 将结果中的读取目标原样送入 MCP 和 MTP，核对在同一语言下话题文本一致。用序号只有 0 和 7 的一轮验证 `e0`、`e7` 能精确命中，`e1` 未命中。检查未知读法、倒置范围、跨轮指定事件与越界均不会改读其他内容。
6. **换出与重启后重读。** 第 29 轮确认归属 A 后，让其他会话把 A 换出。原句柄仍能读第 23～25 轮。第 29 轮交回后重启，再读概况能看到第 29 轮，原范围与事件 7 的材料不变。每次读取前后，池中成员与顺序保持不变。
7. **核对访问和取材边界。** 无权与跨 Workspace 请求不泄露内容或话题是否存在，读取失败时不伪装成空历史。用静态检查核对 Workspace 与 Patchouli 公开读取契约，用真实话题库验证从句柄到原文的调用链。按第 2.1 节核对 2,000 轮的越界、分段和续读，指定事件时只取所在的一轮。旧进展引用不能取得同号原文。核对有无回调、重复的当前话题、拒绝与取消对交互归属的影响。只获 RUN 或 UPDATE 许可时无法借目标解析读到话题，CALL 不把话题交给子线程。
8. **核算整批交付。** 所请求的节选和原文都能完整放下时，批读与逐项读内容一致，顺序与重复项不变。合读第 39、40 轮时，两轮的事件都能定位，连同导航和省略提示不超过 40,000 字符。把一项换成短节选，核对另一项能使用余量。另验混读正式记忆不截断其正文，生成时的工具结果上限不改变读到的原文。
9. **沿省略位置继续读。** 分别让整批、多轮、单轮的定位线索超限，核对每次续读都得到新材料。首个未列出的事件后若序号有缺口，沿实际后继能读到最后一个事件。单个事件独占预算仍过长时，核对截断字段与省略提示，不给出指向自身的续读目标。
10. **回看记忆操作。** 用同一轮中的四种记忆操作、同名外部工具和后续纠正对照。核对时间线仍能逐字读回原始事件，MCP 与 MTP 的整轮、批读和单事件交付均符合第 2.3 节。让两份样本只在历史 READ 的非空结果上有差别，其中一份超过 40,000 字符，其他事件的展开与导航应保持不变。不重新派发旧请求，不提示重读已过滤的正文，外部工具结果与纠正仍能核对。

## 5. 分阶段实施与验收

同一个 PR 分三次交付。每阶段只开放已经贯通两个入口的读法，同时修改对应的类型、总线绑定、调用方、提示与测试。每阶段独立提交并等待验收，下一阶段从上一次验收点开始。各阶段没有持久化改动，回退只需撤销该阶段提交，已经接收的历史全部保留。

| 阶段 | 可单独验收的结果与改动边界 | 验证与回退 |
|---|---|---|
| 一、打开与浏览 | 贯通第 3 节的公开路由、读取视图与编译，接通具体句柄、MCP 当前话题和 `#browse`。能连续向前翻到 A 的第 24 轮，看到取消与工具成功。批读从第一阶段就有整批上限和超限说明。暂不签发原文目标，旧进展入口给出说明 | 验第 2、6 项，第 7 项中与指定事件无关的部分，以及第 4 项的节选，全量 mypy 通过。至少一次从真正的操作入口经生产总线绑定到临时话题库，核对空话题、池外读取与授权。回退后回到开发线只能内部按范围取材的状态 |
| 二、整轮与事件 | 接通 `#raw:24`、`#raw:24:e7`，节选带单轮目标。完成回声过滤、事件定位、单个事件的截断，以及第 2.7、2.8 节的整批分配与续读。暂不接受跨轮原文范围 | 验第 8 项，以及第 1、3、4、5、9、10 项中单轮与事件的行为，核对 B 的短报错和 C 的回声。回退保留浏览和全部节选 |
| 三、多轮原文 | 接通 `#raw:23-25`，多轮原文沿用整批分配，超限时按第 2.8 节从首个未展示轮次续读。核对两种语言、两个入口的示例与结果 | 验第 9 项的多轮续读和多轮范围，再在组合后的系统上完成第 4 节全体验收。回退保留单轮、事件和整批分配 |

**验证入口。** 按[测试归属规则](../governance/testing/test-design-standards.md#41-归属层)在已有测试中更新旧契约。旧签名的替身在 MCP 集成测试与 `tests/helpers/operations.py` 的读取端口替身中，阶段一一并改写。Core 验目标往返，Patchouli 验按概况取材和资源隔离，Workspace 验授权、分派与引用副作用，编译器验节选、回声、预算和导航。协议测试只验入口差异和一条代表性完整路径。用脱敏样本复现分布，不提交日常实例数据。正式原子混读在已有的可读原子测试环境核对，开发线的独立验收不需要中期库或真实模型。

第 1 项用真实操作入口逐次跟随已展示的目标，记录到达证据的路径。这个验收能证明只给句柄时读者有足够的线索继续读。具体模型是否主动选择阅读，需要另做使用观察，不能由协议测试推出。

```bash
python -m mypy --warn-unused-ignores src scripts/typecheck_bus_routes.py
python -m pytest -q tests/unit/core/models/test_topic.py tests/unit/core/mtp/test_parser.py tests/unit/patchouli/application/test_topic_management_service.py tests/integration/patchouli/test_topic_access_chain.py
python -m pytest -q tests/unit/workspace/resolution/test_memory_reader.py tests/unit/workspace/capability/actor/test_memory.py tests/integration/workspace/test_operation_requests.py tests/integration/workspace/test_reference_citations.py
python -m pytest -q tests/unit/engines/memory_compiler tests/unit/agent_runtime/mtp tests/unit/mcp_server tests/unit/prompts tests/unit/connectors
python -m pytest -q tests/integration/mtp/test_read_chain.py tests/integration/mtp/test_run_chain.py tests/integration/system/test_mcp_memory_access.py tests/unit/architecture
```

## 6. 范围、风险与收尾

本次只解决[已知话题内的原文阅读](../ideas/topic-system.md#63-从话题概况到一轮原文候选)，最小可指定的范围是一个事件。回声处理只作用于历史阅读的交付，不改交互接收、原文存储、感知计量、进展写作或中期生成。不做话题发现、词法或语义检索、进展目录、跨层选材或检索使魔重构。不改变话题归属和生命周期，不开放手动退役或丢弃的话题。

**仍有的限制。** 单读事件仍需加载所在整轮。32 轮限制每项目标的取材范围，40,000 字符只限制话题文本，两者都不能保证整批内存占用或模型上下文一定够用。宿主对单次工具结果另有上限：[Claude Code](https://code.claude.com/docs/en/mcp#mcp-output-limits-and-warnings) 对没有声明单独上限的 MCP 工具，文本结果超过 50,000 字符或默认的 25,000 token 时存成文件，对话中只留文件路径。混读的正式记忆全文不计入话题预算，批读可能越过前者，以中文为主的话题文本也可能接近后者，读者这时要再读一次文件。其他宿主的上限未核对。单个事件内部的分页后置，超长结果可能无法完全核对。只有通用命令、没有结构化动词的回流，可能仍含重复材料。验收时把资料未保存、取材失败、按规则省略与读者没有找到分开记录。

**最终收尾。** 按 [文档晋升门禁](../DOCUMENTATION.md#27-开发分支设计稿晋升门禁)处理 `updates`。在 Patchouli 的话题读取机制中说明从概况到原文的完整读法，编译文档说明预算与回声。短期文档分清进展和原文，Workspace 与契约文档只写各自的权限、接口和失败语义。修正项目概览、离线说明与插件示例中关于话题不可读或必定返回进展的描述。复核近期工作，移除已完成计划与索引项，登记归档索引。

## 7. 实施与收尾记录

从 `24d467af` 开始实施，代码与开发线 `ca19fbfc` 相同，全量 mypy 只报第 1 节所说的两处错误。

### 阶段一：打开与浏览

已实现并验证，owner 已验收。

- **交付。** 具体句柄、MCP 的 `topic:current` 与 `#browse` 贯通两个入口。Workspace 经 `TOPIC_READ_HISTORY` 读取，不再调用旧签名，全量 mypy 无错误。编译器渲染概况、节选与导航，同一次读取的话题结果共用 40,000 字符，放不下时按第 2.8 节前两行处理。RUN 与 UPDATE 在读取视图之前识别话题目标，CALL 在提交读取前跳过。旧进展句柄、写法错误与不在话题中的轮次给出纠错提示。话题读不到时只说明当前无法读取。离线提示、MCP 与 MTP 的说明、连接器 skill 同步改为打开与浏览。
- **验证。** ruff、black、全量 mypy 与架构测试通过。PR 快速集（unit 与 integration，排除 live_llm、e2e、slow、real_infra）3897 项通过。9 项失败与起点相同，都依赖任务进程的预检索，开发线不装配预检索。代表性链路从真实操作入口经读取视图、全局总线到 Patchouli 话题服务与临时话题库，核对了池外话题的打开与浏览、空话题、跨 Workspace 按已过期交付、不在话题中的轮次未命中、话题不记引用、读取不改变话题池。e2e 未运行。
- **实施中确定的做法。** MCP 全部未解析时，话题目标的纠错提示以错误的 `issues` 交回，含请求中的位置、类别 `topic_target` 与提示，错误码仍是 `workspace.resource.not_found`；部分未解析时提示附在未解析列表之后。MTP 中未解析的 `topic:current` 提示改用具体句柄，MCP 保留缺少轮次信息的说明。“读出的范围有缺口”不另作检查：局部读取路由对越界与缺失整次失败、不交回部分结果，按概况核对过的范围只会完整读出。
- **留到阶段二。** 极长标题与摘要的缩短与单个事件的截断一并实现。阶段一中单项超出篇幅时，从首轮起按整轮截短并给出续读目标。

### 阶段二：整轮与事件

从 `ab3faf06` 开始，已实现并验证，等待 owner 验收。

- **交付。** `#raw:<轮号>` 与 `#raw:<轮号>:e<事件序号>` 贯通两个入口，节选的每一轮带单轮目标。Patchouli 读整轮只取这一轮；单读事件取所在的一轮，按原序号选出事件与实际的下一个序号。编译器按第 2.3 节展开事件并处理回声，整轮中放不下的事件只给定位线索。基本内容放得下时，余量按额外篇幅从小到大展开整批中的事件。放不下时依次按第 2.8 节处理：按请求顺序交付前缀，整轮从头列出能放下的事件并给出第一个未列出事件的目标，单个事件按字段截短，开头仍放不下时缩短摘要与标题。跨轮原文范围仍按写法错误提示。
- **验证。** ruff、black、全量 mypy 与架构测试通过。PR 快速集 3923 项通过，9 项失败与起点相同。编译器测试覆盖：长日志只给定位线索、其后的短报错与回复照常展开；整批先展开额外篇幅小的事件，同样大时按请求顺序；序号有缺口时给出实际的下一个事件；单个事件超长时保留结局与结果首尾；四种记忆操作、同名外部工具与 RUN 的回声处理；放得下时批读与逐项读一致。把分配次序改成按请求顺序时，相应测试会失败。代表性链路在真实话题库上读整轮、单读事件与缺失的事件。e2e 未运行。
- **实施中确定的做法。** 事件展开写作“事件 <序号> · <种类与名称> · <结局>”，参数是记录的结构化参数，结果保留原文。没有记录结局时写在这一行，返回空文本单独说明。记忆操作有结果时只说明已记录、回查时不重复展示。定位线索写作“<目标>  <名称> <结局>  省略<各项>”。单读事件时，只要同一轮还有后续事件就给出它的目标。整轮原文不给前后轮的导航，读者可以直接写相邻的单轮目标。
