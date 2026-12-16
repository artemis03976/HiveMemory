---
title: 话题系统：交互归属管理与话题池
status: planned
owner: patchouli
scope: topic-assignment-and-pool
code_paths:
  - src/hivememory/memory_library/topics/store.py
  - src/hivememory/memory_library/topics/index.py
  - src/hivememory/patchouli/services/
  - src/hivememory/patchouli/services/perception.py
  - src/hivememory/patchouli/services/topic_working_set.py
  - src/hivememory/patchouli/services/topic_lifecycle.py
  - src/hivememory/workspace/process/threads.py
  - src/hivememory/workspace/process/runner.py
  - src/hivememory/workspace/capability/root/topic.py
  - src/hivememory/workspace/capability/root/passive_routing.py
  - src/hivememory/system/services/import_bus/ingestor.py
  - src/hivememory_lab/replay/topics.py
  - scripts/replay/topics.py
updates:
  - docs/patchouli/README.md
  - docs/patchouli/memory-library.md
  - docs/help/topic-timeline-replay.md
last_reviewed: 2026-12-15
---

# 话题系统：交互归属管理与话题池

## 1. 一轮工作还在进行，话题已经换出

会话甲在 10:00 开始一轮评测。Agent 调用 WRITE 时已经确定这一轮属于话题 A。随后用户在会话乙先后处理了 B～F，五个位置的话题池换出了 A。到 12:00，甲才交回评测结果。

**这轮结果应当追加到 A，池中仍是 B～F。** 如果用户又发起一轮，确认继续评测，A 才重新换入。即使短期记忆和中期生成都没有运行，话题系统也应当独立完成这件事。

同样的评测换到外部 harness，假设轮内没有写入、更新或读当前话题，系统到 12:00 才第一次知道这轮交互。若此时确认接续 A，A 就在此刻进入话题池，换出 B。两次的原文和写回时刻相同，差别只在于**什么时候首次确认了这轮交互的归属**。

本次交付 Patchouli 内独立运行的话题管理能力，以及能复现上述差别的本地回放入口。给定路由选择，维护者能观察每一轮的归属、当前注意范围和实际写成的历史。范围限定在一次运行、一个已打开的 Workspace 话题库内。

## 2. 现状与缺口

按 2026-12-15 的 `527fe24e` 核对。

[独立时间线](../patchouli/memory-library.md#16-话题时间线独立保存的交互原文)已经能在给定话题后接收整轮，凭交互标识查回原文和位置。困难在于整轮交付之前，几个调用方已经需要同一个归属。

- [Controller 的主线程与子线程](../../src/hivememory/workspace/process/threads.py)共用进程里的派发话题。[Import Bus](../../src/hivememory/system/services/import_bus/ingestor.py)另记轮内已确定的话题。查询同一轮的归属时，调用方还要分辨该查轮内登记还是[已收下的交互](../../src/hivememory/workspace/capability/root/passive_routing.py)。
- [为一轮确定话题](../../src/hivememory/workspace/capability/root/topic.py)时已经有交互标识，但确认或建立话题时没有把它交给 Patchouli。[感知](../../src/hivememory/patchouli/services/perception.py)在提前确认和整轮写回时都会刷新访问，目标已经离池时又可能找不到它。
- [驻留记录](../../src/hivememory/patchouli/services/topic_working_set.py)还承担进展失败和在途沉淀的跟踪。[池满腾位](../../src/hivememory/patchouli/services/topic_lifecycle.py)可能要等生成队列接纳沉淀，无法单独换出 A 并继续接收它的结果。
- [时间线回放](../../src/hivememory_lab/replay/topics.py)每行给出目标话题和完整交互，无法表达“先确认 A，插入五件其他工作，两小时后才交回这一轮”。分开运行几次命令也无法观察同一份运行时状态。

## 3. 运行时由谁管理什么

### 3.1 入口、话题与时间线

[同一轮只确定一次归属](../ideas/topic-system.md#41-同一轮只确定一次归属)。Controller 沿用 `process_id` 作为 `interaction_id`，主线程与 CALL 子线程共用这个标识。Import Bus 按[外部交互身份](../system/import-bus.md#43-交互标识与串行)推导标识。话题系统只接收已经认出的交互身份，既不签发新的轮次标识，也不靠会话、正文或时间猜测是否同一轮。

| 归属 | 负责的判断 | 本次改动 |
|---|---|---|
| [Gateway](../gateway/analysis.md#3-topic-router只做选择) 与入口 | 如何识别交互、选择目标、授权和派发 | 保持线上行为。回放直接给出一次选择，即已有话题标识或 `NEW_TOPIC` |
| Patchouli | 确认具体话题、回答归属、维护近期访问、按确认结果交付整轮 | 在 `src/hivememory/patchouli/services/topic_runtime.py` 实现一个 `TopicRuntime`，由回放入口直接使用 |
| [TopicStore](../../src/hivememory/memory_library/topics/store.py) | 话题是否存在、哪一轮已写成、原文是否相同、实际位置和接收时间 | 增加只取归属的读取方法，沿用既有创建、追加与回读契约 |
| [Lab 回放](../../src/hivememory_lab/replay/topics.py) | 读取场景、提供选择、展示结果 | 增加一次运行内交错操作的子命令。所有归属判断和池顺序由 Patchouli 给出 |

一个运行实例绑定一个已经校验归属的 Store。调用方先用完整的 `WorkspaceIdentity` 打开隔离目录，每个打开的 Store 只配一个运行实例，运行结束后由打开方关闭 Store。操作没有切换 Workspace 的参数，交互里的参与者与来源会话不能选择库或授予访问权。拿另一 Workspace 的身份打开目录应被拒绝。仅知道某个交互标识，也不能从本库查到其他库中的归属。

### 3.2 内存中只留两类业务信息

- **尚未交付的归属**用字典记录 `interaction_id → topic_id`。轮次已确认而正文尚未写成时，主线程、子线程和后续交付都能取得同一个话题。成功追加后由时间线回答，运行时移除这条登记。话题换出不碰这份登记。
- **近期注意范围**只存 `topic_id`。沿用现有话题池的 `OrderedDict`，只用键表达成员和访问次序。最久未访问的在前，最近访问的在后。对外返回不可变的标识元组。标题、摘要与轮数按需从 Store 读取。原文、进展、任务、失败位置和占用凭证都不进池。

实例开始时两者均为空。库中已有的话题可以直接按标识确认，已有交互也可以直接查询。启动不遍历历史，也不用最后接收时间猜测池顺序。设池容量为 K、已确认但尚未交付的轮数为 P，正常运行只需保留 K 个以内的近期话题和 P 份登记。一个话题可以有多轮尚未写回，彼此独立。

### 3.3 操作约定

以下是 Patchouli 内部操作。回放工具只负责把输入交给它们，线上不新增公共路由。

| 操作 | 输入 | 结果与副作用 |
|---|---|---|
| `topic_of_interaction` | 交互标识 | 具体话题标识或 `None`。纯查询，不发起确定 |
| `determine` | 交互标识、给定的路由选择、初始请求 | 返回具体话题标识。只有首次确认成功才登记并刷新池 |
| `receive` | 已封口的 `Interaction`，首次确定时另给路由选择 | 返回 Store 确认的 `TopicInteraction`。交互标识和初始请求只取自这份正文 |
| `release` | 明确不再交付的交互标识 | 解除本轮的临时登记。重复解除无副作用 |
| `recent_topic_ids` | 无 | 按从最久到最近的顺序返回池中标识，不刷新访问 |

## 4. 一轮交互怎样走完

### 4.1 先查已有归属，再使用路由选择

1. 先查本实例中已确认、尚未交付的登记。没有登记时，查本 Workspace 已收下的交互。任一处有结果就沿用，即使本次给出的选择不同，或本次要求新开。不得提前建立多余的空话题。
2. 两处均无结果时，纯查询返回未知。需要确定归属的操作必须给出选择。仅有交互标识、没有选择时不能猜一个目标。读失败应报错，不能当作未知继续建话题。
3. 给出已有话题时，按 `get_topic` 确认它在当前库内，池内、池外和空话题同样处理。不存在就报告目标缺失，不自动新开。给出 `NEW_TOPIC` 时，由运行时分配一个 UUID，调用 `create_topic` 并沿用 [Topic 的初始标题与摘要](../../src/hivememory/core/models/topic.py)。没有用户请求时初始请求可为空。路由只表明要新开时，还没有访问具体话题。
4. 取得具体话题后，同步登记归属并更新话题池，再将结果交给调用方。此时不增加轮数，不预留位置，也不产生供记忆加工的交互。确定失败时不发布归属，不提前换出池中任何话题。

**查询只回答归属。** 现有 `lookup` 会读取并解码整轮以返回正文。给 TopicStore 增加 `topic_of_interaction(interaction_id)`，经现有的索引读取与错误处理入口，从[交互索引行](../../src/hivememory/memory_library/topics/index.py)只取 `topic_id`。正常命中不读取交互正文。它沿用 Store 对可用索引的信任边界，不能替代提交时的正文核对。仍需实际位置、接收时间和原文时使用既有 `lookup`。Patchouli 不直接访问索引。

### 4.2 每轮只有一次访问

容量按 Workspace 独立计算，默认沿用[现有上限](../../configs/config.yaml) 5，构造时允许给定正整数供回放验证。采用最近最少使用（LRU）替换。每轮首次成功确认时，已在池中的话题移到末尾，池外话题追加到末尾，超出容量就移出最前的一项。顺序本身足以判断先后，无须访问时间戳。

空话题从首次确认起占一个位置。话题还有交互正在执行也可以换出。**换出只改变近期候选范围**，不等模型、队列或占用释放，不删除话题，不触发或取消记忆加工。后台任务、命名、查原文、查归属、同一轮的后续操作都不改变顺序。对已换出话题，另一轮首次确认接续它才会把它换回。

### 4.3 写回与解除登记

首次交付可以把确认和追加放在同一次 `receive` 中。轮内已经确认过时可以省去选择。始终按第 4.1 节得到的目标调用 `TopicStore.append`，包括已知写成的重交。由 Store 完整比较正文，确认实际话题、位置和首次接收时间。相同标识且内容一致就返回原结果，内容不同报告冲突。不能因为能查到归属就直接确认交付成功。

| 发生的事 | 本轮登记怎样处理 | 池与时间线怎样变化 |
|---|---|---|
| 确认成功，尚未交付 | 保留，供轮内操作与最终提交共用 | 刷新一次访问，原文未增加 |
| 成功追加或确认同一轮已经写成 | 收到 Store 成功结果后解除，之后从时间线取得归属 | 首次写成时才分配位置。写回和重交都不再刷新访问 |
| 已确认，交付被拒或追加失败 | 保留原归属，重试仍交给原话题 | 不撤销此前的访问，不因重试换入 |
| 调用方明确结束本轮且不会再交付 | 调用 `release`。没有这项信号就继续保留 | 不删除空话题、不从池中移除、不撤销主动写入，不制造一轮空交互 |

解除只适用于调用方已确认本轮不会再有交付或重试的情况。某个等待者取消、一个子线程结束、话题换出或暂时断连都不足以作出这个判断。已交付的历史不受解除影响。不能确认外部轮次是否还会回流时，登记保留至本次运行结束，不设超时和容量驱逐。

## 5. 并发和失败边界

[独立时间线](../patchouli/memory-library.md#16-话题时间线独立保存的交互原文)只在打开 Store 的线程上使用。运行实例也由同一线程持有，操作同步执行。路由选择在调用前就绪，从检查已有归属到确认并更新池之间没有 `await`，从追加成功到解除登记也没有交出控制权的步骤。两个调用方同时为同一轮请求建立话题，先成功的一次确定归属，随后进入的请求直接取得同一结果。先到的请求确定失败，后续请求可重新尝试。验证的是同一轮只产生一次成功确认，模型调用次数不在本次约定内。

两个会话并行推进同一话题时，若甲的 I₁ 先确认，乙的 I₂ 先交回，则 I₂ 排在 I₁ 前面。同一会话内仍由入口保证[交付顺序](../ideas/topic-system.md#24-每条时间线各自向前)。轮内执行期间不持有话题锁。回放不复用线上 `TopicWorkingSet` 的 lease，也不增加异步等待队列、跨线程锁或额外的占用状态。

失败沿用[存储层的确认规则](../../src/hivememory/memory_library/topics/store.py)。运行时需要处理的是失败前已经做成了哪一件事。

| 失败点 | 结果与再次调用 |
|---|---|
| 首次确认缺少选择、标识为空、容量非法、交互校验失败 | 在发生业务变更前拒绝。首次确认指向不存在的话题时沿用 `ResourceNotFoundError`，不改池 |
| 建立新话题失败 | 不确认访问。若 `record_may_be_written` 为真，仅为重试保留这次交互拟建的话题标识。对同一轮再次请求新开时，用原标识和原请求调用 `create_topic` 核对。核对前归属查询仍为未知，改投另一目标则报告冲突，不再分配标识 |
| 确认后追加失败或结果不明 | 即使确认与追加在同一调用内，也保留已确认归属。以原交互重交，由 Store 核对是否写成。未得到成功结果前不报告位置，不再次访问 |
| 同标识正文冲突 | 原样交回 `TopicConflictError`，保留原轮，不能按新选择另写一份 |
| 读取或核对失败 | 保留原有有效登记，传播结构化错误。不把不可读取解释成“尚未交付”或“应该新开” |

建立结果不明时保留的标识只用于核对这一次失败的操作，核对成功或明确放弃后释放。明确未写成的建立失败不需要保留。回放命令遇错停下，未确认操作的重试在同一实例内验证。已确认的结果不因后续输出或展示失败而回滚。

## 6. 在一次运行中验证

### 6.1 回放入口

扩展[本地话题回放工具](../help/topic-timeline-replay.md)，新增 `runtime` 子命令。维护者沿用 `create --init` 和 `create` 准备隔离库。在一次命令中打开一个 Store，构造一个运行实例，按文件顺序处理所有操作。原有 `replay` 仍直接回放已给定归属的封口交互。

```powershell
python scripts/replay/topics.py --dir $timeline --owner u1 --workspace w1 runtime $inputFile
```

输入是逐行的 JSON，每行包含 `op` 和对应操作的参数。话题标识由实验给定，只有 `NEW_TOPIC` 要求运行时新建。下面的字段属于 Lab 输入，不进入原始记录格式。

| `op` | 输入字段 | 观察结果 |
|---|---|---|
| `determine` | `interaction_id`、`target`、可选的 `initial_request` | 确认具体话题，重复请求沿用已有结果 |
| `query` | `interaction_id` | 已知话题或 `null` |
| `receive` | 完整的 `interaction`，首次确认时需带 `target` | 实际话题、位置和首次接收时间 |
| `release` | `interaction_id` | 解除临时登记后可查询的归属 |

初始请求只用于建立话题。轮内由 `determine` 提供 `initial_request`，轮末首次确认则从 `interaction` 的起始用户消息取得，没有请求时用空串。按操作校验允许的字段，拒绝调用方指定时间线位置、接收时间或池顺序。

每条成功输出一行，包含行号、操作、交互标识、话题标识和操作后的 `pool` 标识列表。只有 `receive` 附带位置和接收时间。沿用原工具的错误报告方式，出错时显示行号、可取得的标识和错误原因，非零退出。输出和错误信息不带正文、初始请求或附件令牌。

### 6.2 同样的交互，两种访问时机

准备两份独立的隔离目录，都只有 A～F 六个已建立的空话题，初始池为空。下面是第一组输入，B～F 各自确认一轮即可推动池顺序，不需要先让它们交付正文。

```jsonl
{"op":"determine","interaction_id":"I","target":"A"}
{"op":"determine","interaction_id":"IB","target":"B"}
{"op":"determine","interaction_id":"IC","target":"C"}
{"op":"determine","interaction_id":"ID","target":"D"}
{"op":"determine","interaction_id":"IE","target":"E"}
{"op":"determine","interaction_id":"IF","target":"F"}
{"op":"query","interaction_id":"I"}
{"op":"receive","target":"A","interaction":{"interaction_id":"I","session_id":"s1","identity":{"user_id":"u1","agent_id":"runner"},"outcome":"completed","turn_events":[{"kind":"user_message","sequence":0,"content":"重跑两组评测"},{"kind":"assistant_message","sequence":1,"content":"两组均已通过"}]}}
{"op":"query","interaction_id":"I"}
```

第二组只删去第一行。两份输入各自再追加一次上面的 `receive` 行，核对重交。只在第一份输入末尾再加一行 `{"op":"determine","interaction_id":"I2","target":"A"}`，验证新一轮换回 A。每组从头到尾只运行一次 `runtime` 命令，两次运行使用各自的目录，避免第一次写成的交互影响第二次的首次确认。

| 观察点 | 第一组，轮内已确认 | 第二组，轮末首次确认 |
|---|---|---|
| F 确认后 | B、C、D、E、F | B、C、D、E、F |
| 写回前查 I | A，池不变 | 未知，池不变 |
| I 写回后 | A 第 1 轮，池仍为 B、C、D、E、F | A 第 1 轮，池变为 C、D、E、F、A |
| 再查与重交 | 查询返回 A，重交沿用本组首次位置与接收时间，池不变 | 同样沿用本组结果，池不变 |
| 新一轮 I2 确认接续 A | 池变为 C、D、E、F、A，A 仍只有一轮原文 | 不执行此操作 |

运行结束后，用原有 `read` 核对两组 A 都只有同一份原文，B～F 仍为空。整套操作不启动后端、短期维护或生成队列，不需要模型、凭据或日常数据。

## 7. 兼容性、范围与风险

- **保持数据兼容。** 使用现有 `Topic`、`Interaction`、`TopicInteraction` 和同一份 TopicStore。不开新文件格式，不改记录、索引结构或校验规则，无存量迁移。已有命令的参数、输出与错误约定不变。归属登记和池只在本次运行内使用，不设计持久化和跨重启恢复。
- **保持线上边界。** 不切换现有的 Controller、Import Bus、MCP、Gateway、短期存储或 Patchouli 装配。没有新增或修改 HTTP、公共路由、事件、权限、业务配置与前台句柄。现有线上退役和提交失败语义继续由原测试守护。本次的运行实例不承担定时扫描、丢弃话题、命名、进展或沉淀。
- **保持单向关系。** 外部会话无须维护话题标识。如何识别上一轮、从历史补入候选、判断接续或在路由失败时降级，留给路由策略。具体入口何时发起确定、执行器怎样封口、轮内事件如何提前到达，都不在本次范围。
- **运行风险。** 永不交付且没有结束信号的轮次会占用内存。只保留标识，验证连续完成大量轮次后，待交付数量随未完成轮数变化。不要用池容量清理登记。同步 Store 的文件操作可能阻塞调用线程，本次只在独立回放中使用。归属轻量查询与其他索引读取受同一[索引可信范围](../patchouli/memory-library.md#16-话题时间线独立保存的交互原文)约束，不能用它证明正文一致。

## 8. 实施与验收

### 8.1 同一个 PR 的实施阶段

| 阶段 | 交付内容与独立审查依据 |
|---|---|
| 1. 按标识查归属 | 在 Store 的既有读取入口中增加仅返回话题标识的查询。对照 `lookup` 核实已写成与未知的结果，正常查询不加载正文 |
| 2. 确认与换入换出 | 在 Patchouli 实现第 3～5 节的运行实例。用真实时间线验证确认、查询、接收、解除及失败重试，比较池顺序和实际归属 |
| 3. 本地回放 | 在 Lab 接入同一实例，完成第 6 节的输入输出与错误处理，用两份独立目录复现差异，检查既有命令与线上行为 |
| 4. 收尾 | 核对测试、回放结果和改动边界，完成代码审查后再更新当前事实文档 |

### 8.2 验收依据

遵循[测试归属与去重规则](../governance/testing/test-design-standards.md#4-测试归属去重与演进)。在作出判断的最低层验证，已有覆盖继续使用，不为本计划另建一套重复回放。

- **存储层。** 扩展[时间线测试](../../tests/unit/memory_library/topics/test_store.py)与[真实文件读写验证](../../tests/integration/memory_library/topics/test_store.py)。归属查询与已确认的记录相符，未知与读取失败可区分。正常查询大交互或未知标识均不读取原文，既有完整回读与重交冲突校验不减弱。
- **Patchouli。** 在 `tests/unit/patchouli/services/` 验证同一轮并发取用只建立一个话题、失败后可重试、同一轮带不同选择仍沿用原结果。用一次额外换出检验纯查询、重复确定和重交不会改变 LRU。验证容量为一、空话题占位、多个 Workspace 独立和明确解除的边界。用公开查询和池顺序断言结果。
- **交接。** 在 `tests/integration/patchouli/` 组合独立运行实例与真实 Store，覆盖两轮交错写回、目标已换出、查不到目标、建立或追加结果不明后重试。核对新建失败不提前换出旧话题，重试不多建空话题。轮内已确认后省去目标或再次要求新开，都要交回原话题，重交不能重复追加或吞掉正文冲突。用受控故障和明确的任务交接点，不用固定等待时间。
- **Lab 与回归。** 扩展[回放入口测试](../../tests/integration/hivememory_lab/replay/test_topics.py)，用第 6 节的两组输入比较可见输出。另核对非法输入在出错行停止、此前结果仍可回读、诊断不泄露材料。保留原有[进程内并发写入](../../tests/integration/workspace/test_process_intents.py)、[外部交付](../../tests/unit/system/services/import_bus/test_ingestor.py)与[线上话题生命周期](../../tests/integration/patchouli/test_topic_lifecycle.py)的回归覆盖。

实施后执行下列定向检查，并实际完成第 6 节的两组回放。

```powershell
python -m pytest -q tests/unit/memory_library/topics tests/integration/memory_library/topics
python -m pytest -q tests/unit/patchouli/services tests/integration/patchouli -k topic
python -m pytest -q tests/integration/hivememory_lab/replay tests/unit/system/services/import_bus/test_ingestor.py tests/integration/workspace/test_process_intents.py
python -m pytest -q tests/unit/architecture/test_package_layers.py tests/unit/architecture/test_resource_identity_boundaries.py
python scripts/replay/topics.py runtime --help
python scripts/status_map.py check
git diff --check
```

### 8.3 收尾文档

按[文档晋升门禁](../DOCUMENTATION.md)完成验证与审查后，在 [Patchouli](../patchouli/README.md) 说明独立运行实例的职责、访问与解除边界，在[存储层](../patchouli/memory-library.md#16-话题时间线独立保存的交互原文)补充仅查归属与完整回读的区别，在[本地回放帮助](../help/topic-timeline-replay.md)给出可复现命令和两组结果。明确区分隔离验证与线上现状。按[计划收尾规则](./README.md#离开本目录)处理计划和索引，在[近期工作](../ROADMAP.md#近期工作)根据实测结果复核线上接入的范围。
