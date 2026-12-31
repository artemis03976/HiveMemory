---
title: Patchouli Memory Generation
status: current
owner: patchouli
scope: short-term-progress-generation
code_paths:
  - src/hivememory/patchouli/control/progress.py
  - src/hivememory/patchouli/services/short_term.py
  - src/hivememory/engines/generation/
  - src/hivememory/engines/memory_compiler/progress.py
  - src/hivememory/infrastructure/llm/base.py
  - src/hivememory/i18n/prompts.py
related_contracts:
  - docs/contracts/routes-and-events.md
  - docs/contracts/subsystem-contracts.md
related_docs:
  - docs/patchouli/perception.md
  - docs/patchouli/memory-compiler.md
  - docs/patchouli/memory-library.md
last_reviewed: 2026-12-31
---

# 生成短期进展

一条进展说明一个话题在连续几轮里做到了哪里。短期使魔可以按范围直接写一条，自行装配的调用方（例如 [Lab 的回放](../help/lab-replay.md)）就这样逐项请求、每项等它写成。自动加工时，[感知](./perception.md#周期检查)把同一话题新结束的一组范围交给进展生成控制器，控制器负责接纳、排队、重试和暂停。两种用法最终由同一个使魔取材和写回，区别在于谁决定何时执行。

同一话题内，第二条要读第一条的结果，不能越过失败的前一条；前一批还在写时，新交来的一批排在后面。不同话题可以轮流执行，所以一个话题等重试时，另一个仍能前进。范围交出之后由短期负责：感知不再记着它们，短期回答自己已经接手到哪一轮。组合条件见 [Patchouli](./README.md#配置决定装配哪些业务)。

## 一个例子

沿用[感知的例子](./perception.md#一个例子)：话题 A 的进展已经写到第 8 轮，停顿阈值 1,800 秒，第 9～14 轮陆续到来。表中的秒数是话题收到原文与感知观察所用的时钟；周期检查每隔一段时间进行一次，这里只列出关键的几次。

| 时刻 | 这次检查交出的任务 | 接纳、执行与实际写成 | 已安排至 | 已写至 |
|:---|:---|:---|---:|---:|
| 3,900 | 9～10、11～13 | 整批接纳。领取第一项时取 A 截至第 8 轮的进展与第 9～10 轮原文，调用模型 | 13 | 8 |
| 4,020（第 14 轮到来） | 无 | 第 14 轮还在积累，留在感知的尾段里 | 13 | 8 |
| 4,200 | — | 第一项写成，直接领取第二项：取截至第 10 轮的进展与第 11～13 轮原文 | 13 | 10 |
| 5,820 | 无 | 第 14 轮之后恰好停了 1,800 秒，还不到期 | 13 | 10 |
| 5,821 | 14 | 接纳，排在仍在写的 11～13 后面 | 14 | 10 |
| 第二项写成 | — | 直接领取第三项：取截至第 13 轮的进展与第 14 轮原文，不必再等一次检查 | 14 | 13 → 14 |

同一轮原文在两种时刻被读取：检查时读来计量，执行时按任务的范围读来写作。任务可能排很久，所以只带坐标。感知只交出新结束的段，同一段不会交来两次，写作者在领取时各取一次材料。

若第二项写作期间停机：模型交回、写成之后才闭馆，重启后从第 13 轮之后检查；若它没有写成，重启后从第 10 轮之后重新规划。

## 基本概念

- **进展生成任务**：一个话题首尾都包含的一段整轮，带归属、话题与首末位置，不带原文、已有进展或执行状态。
- **一批**：一次检查中同一话题新结束的全部任务，按位置排列。
- **接纳**：控制器把一批排到这个话题已有任务的后面，放进这一次运行的工作队列。等待、正在写、等着重试与暂停的任务都留在队列里，后接纳的任务等在它们后面。
- **已安排位置**：短期已经连续接手到哪一轮，见下文。
- **消费者**：每次开馆一个的后台任务，从队列逐项领取任务交给短期使魔，按结果决定交还、重试还是暂停。
- **生成材料**：交给模型的两段文本，已有进展的正文，与这段整轮的节选。
- **馆长**（Librarian）：Patchouli 共用的单步生成。它只接收渲染好的消息、请求参数、输出结构与时限，调用一次模型，把回复解析成输出结构，不认识话题、队列或任何库。

## 接纳与执行顺序

控制器把整批排到这个 Workspace、这个话题已有任务的后面，正常返回即已接纳，消费者没有运行时拒绝。它不判断这一批是否与已有的任务重复或相接：自动加工的批次只由周期检查交来，检查按已安排位置交接，前后两批自然首尾相接；写作时进展库还会再核对接续。接纳只表示已经排队，进度由进展库记录。

队列按话题保序、在话题之间轮转（[进程内工作队列](../components/runtime-and-bus.md#3-进程内工作队列)）：同一话题的下一项要等上一项交还，一项写成就交还，下一项不必等下一次检查。只有一个消费者，所以其他话题要等当前这一次尝试结束，但不等某个话题的重试间隔。队列不设容量上限，历史很长的话题也能整批放进去，代价是积压时要容纳全部范围。

### 已安排位置

感知交出范围之后不再记着它们，第一次检查或状态丢失之后，要从短期知道该从哪一轮之后补读。已安排位置回答这个问题：一个话题在队列里还有任务时，取最后一项的末轮，不论它在等待、正在写、等着重试还是已经暂停；队列里没有任务时，就是进展库写到的位置，还没有进展的话题为 0。两者都不另存，队列本来记着任务，进展库本来记着末条。

例子中一批接纳 9～10、11～13 之后，两项先后停在模型里，（已安排，已写）依次是 (8, 8)、(13, 8)、(13, 10)，写完是 (13, 13)。

只有没有排队任务的话题才合查一次进展库，全部都有任务时不查库。没有装配接纳与执行时没有队列，已安排就是已写，规划不需要写作者或控制器也能单独使用。停机之后队列清空，已安排回到实际写成的位置。

## 一项怎样写成

1. **领取之后才取材。** 第一项写成之前就为第 11～13 轮准备好整份请求，会漏掉第 9～10 轮刚写成的那条。所以每次都在领取时读当时已有的全部进展作背景，还没有进展时由提示词写占位说明。
2. **先核对从哪里接上。** 已有进展写到第 8 轮，交来的却是第 11～13 轮，模型就缺了第 9～10 轮的背景。这时以“没有接上”的冲突拒绝，不读原文，也不调用模型。
3. **只读任务首末之间的整轮。** 经局部总线向话题使魔读这一段；排队期间到来的第 14 轮不会混进来。同一份原文既用来编译材料，也交给追加，由进展库从中确定首末位置与依据。
4. **编译生成材料。** [材料编译](./memory-compiler.md#进展材料)分别生成旧进展和本段原文两段文本。两段都来自这次取材，不额外读库。
5. **调用一次模型。** 提示词用已有的中英文模板，要求区分用户的决定、助手的提议与已经执行的事实，只交回一段正文。馆长在时限内调用一次模型，不做提供商重试：什么时候再试由控制器决定。请求参数由配置的模型选择解析而来，要求 JSON 输出，并清掉工具：单步写作只要正文，不能同时请求工具调用。回复解析不了、结构不符或正文去掉首尾空白后为空，都按回复不合格失败，不给默认正文；解析器不写调试日志，因为校验错误的文本会带出回复里的字段。
6. **追加一条。** 模型调用期间，同一末端可能已经被别人接上。追加时进展库在写事务里按此刻的末条再核对一次，接不上就拒绝，不重复写入。写成之后直接交回这一条，不回读、不更新进度表，也不通知感知推进游标：下一次检查自然看到新的位置。

## 失败、重试与暂停

| 失败 | 处置 |
|:---|:---|
| 超时、提供商失败、回复不合格、读取原文或进展失败 | 写入之前的暂时失败。第一次失败后等 30 秒再试，第二次后等 300 秒，第三次失败暂停这个话题 |
| 上下文超窗 | 同一份材料再试也必然超窗，直接暂停。它是提供商失败的一种，先于后者判断 |
| 没有接上、写入结果不明，以及其他失败 | 暂停。写入失败不保证没有生效，不当作可以直接重试的读取失败 |
| 写作的依赖被单独取消 | 暂停这个话题，消费者继续处理其他话题 |
| 消费者自己被取消 | 取消照常传出，正在写的一项不算写完 |

重试领到的仍是原来的范围，重新取材、重新生成，不重跑感知，也不在等待期间缓存原文，模型调用可能因此多次计费。**暂停持续到这一次运行结束**：这一项留在队首，同一话题的后项与之后接纳的任务都等在它后面，可能一直积压到本次运行结束；其他话题照常写。没有撤下单项或跳过缺口的入口，原因没有消除时，重启之后仍可能在同一处失败。

重试记 warning，暂停记 error，都带原因、处置、第几次尝试、Workspace、话题、首末位置与异常类名。暂停时，领域错误另记错误码，意外错误保留堆栈位置。两者都不记录异常正文与原因链，因为其中可能带出模型的回复；日志也不记录模型消息、原文或凭证。超窗与重试用尽是两种不同的原因。

## 停止与重启

控制器拒绝新批次，放弃尚未领取的工作，包括等待重试或已暂停的项。已领取的一项可以写完，所以[门面停机](./README.md#启动停止与中断)会等消费者退出后再闭馆。

队列、尝试次数和暂停状态都不写盘。重新开馆之后感知没有上次观测，按已安排位置补读；队列已经清空，已安排就是进展库实际写到的位置，未写的范围按当时的原文与观测重新确定。所以停机前写成的那一项不会重写，没有写成的会重新规划。

## 修改时要保留的行为

- 自动加工的批次只由不重入的周期检查交来，控制器不判断范围是否重复，靠的是检查按已安排位置交接。已安排位置信任队尾的任务，进展只由消费者写成时才准确；手动组合单条写作时，调用方自己等待它完成，不与自动加工同时写同一话题。
- 任务只携带坐标。每次尝试用当时读到的末条判断能否开始，写入时由库再次核对最新位置。模型等待期间不能沿用过期的判断。
- 每次尝试只由馆长生成一次，失败不补默认值。超窗会暂停该话题，不自动裁短、拆分或跳过这一段。
- 已有进展全文会随话题不断增长，长调用也会占用唯一消费者。实际文案质量尚未用真实模型评估。

## 参考

| 概念 | 代码中的名字 |
|:---|:---|
| 进展生成任务 | `ProgressTask`；由一次划分组装 `progress_tasks` |
| 控制器：接纳、启停与消费者 | `ProgressGenerationController.accept`、`start`、`stop`；重试间隔 `_RETRY_DELAYS` |
| 已安排位置 | `ProgressGenerationController.scheduled_until`，读队尾 `WorkQueue.peek_last`；没有控制器时由 `ShortTermFamiliar.last_positions` 回答 |
| 写一条进展 | `ShortTermFamiliar.write_progress`，输出结构 `ProgressOutput` |
| 接续核对 | `check_progress_start`，进展库的 `ShortTermMemoryStore.append_entry` 也用它 |
| 生成材料 | `compile_progress_material` |
| 提示词 | `get_progress_record_prompt_text` |
| 馆长 | `Librarian.generate` |
| 局部路由 | 写作 `patchouli.local.short_term.write_progress`；接纳 `patchouli.local.progress.accept`；已安排位置 `patchouli.local.short_term.get_scheduled_until`；已写位置 `patchouli.local.short_term.last_positions`；按编号读出条目 `patchouli.local.short_term.list_entries`（`ShortTermFamiliar.list_entries`，沿用进展库的区间读取） |
| 生成时限与模型选择 | [System 配置](../system/configuration.md#patchouli) |
| 日志 | 重试 `进展写作失败，稍后重试`（warning），暂停 `进展写作失败，暂停这个话题到本次运行结束`（error），`reason` 取 `transient`、`context_window_exceeded`、`retries_exhausted`、`cancelled` 或 `failed` |

代码：[`control/progress.py`](../../src/hivememory/patchouli/control/progress.py)、[`services/short_term.py`](../../src/hivememory/patchouli/services/short_term.py)、[`engines/generation/`](../../src/hivememory/engines/generation/)、[`memory_compiler/progress.py`](../../src/hivememory/engines/memory_compiler/progress.py)、[`runtime.py`](../../src/hivememory/patchouli/runtime.py)、[`system.py`](../../src/hivememory/patchouli/system.py)。测试：生成材料见 [`test_progress.py`](../../tests/unit/engines/memory_compiler/test_progress.py)；接纳与同一话题的追加、轮转、重试、暂停与已安排位置见 [`control/test_progress.py`](../../tests/unit/patchouli/control/test_progress.py)；经真实两库与局部路由的单条写作见 [`test_short_term.py`](../../tests/integration/patchouli/test_short_term.py)；周期检查、写到第 14 轮、已安排与已写位置、停机与重启见 [`test_perception.py`](../../tests/integration/patchouli/test_perception.py)；装配、登记与启停见 [`test_system.py`](../../tests/unit/patchouli/test_system.py)；宿主的写作与重新装配后的续写见 [`test_patchouli_generation.py`](../../tests/integration/system/test_patchouli_generation.py)。
