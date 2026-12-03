---
title: 短期记忆：折叠只为一次性生成服务
status: planned
owner: patchouli
scope: fold-moves-into-one-shot-settlement-active-write-reads-progress-record
code_paths:
  - src/hivememory/patchouli/services/perception.py
  - src/hivememory/patchouli/services/memory_generation.py
  - src/hivememory/patchouli/control/memory_generation/coordinator.py
  - src/hivememory/patchouli/control/memory_generation/queue.py
  - src/hivememory/patchouli/contracts/local_routes.py
  - src/hivememory/patchouli/runtime/core.py
  - src/hivememory/engines/generation/engine.py
  - src/hivememory/engines/perception/fold_summary.py
  - src/hivememory/engines/perception/topic_writer.py
  - src/hivememory/engines/perception/models.py
  - src/hivememory/prompts/transcript/generation.py
  - src/hivememory/i18n/prompts.py
  - src/hivememory/config/patchouli.py
  - configs/config.yaml
  - scripts/import_history.py
depends_on: []
updates:
  - docs/architecture/short-term-memory.md
  - docs/patchouli/generation.md
  - docs/patchouli/perception.md
  - docs/patchouli/README.md
  - docs/system/configuration.md
  - docs/system/import-bus.md
  - docs/help/history-import.md
  - docs/contracts/routes-and-events.md
  - docs/contracts/subsystem-contracts.md
  - docs/frontend/run-view.md
  - docs/ROADMAP.md
last_reviewed: 2026-12-02
---

# 短期记忆：折叠只为一次性生成服务

## 1. 背景和问题

**折叠**是话题的材料变长时，把较早的轮次压成摘要的手段；读材料的模型在被折叠的部分只看得到摘要，原文不删（[短期记忆](../architecture/short-term-memory.md#44-折叠)第 4.4 节）。话题里最后一次折叠之后的原文，加上各次折叠的摘要，叫话题的**工作视图**。

折叠原本有三个读者，都读工作视图：沉淀时的一次性生成、主动写入（WRITE / UPDATE）的记忆生成、写进展记录。此后短期记忆的其余部分都不再需要它：

- 写进展记录按量触发，上一条之后每积 32,768 token 就写一条，要整理的原文本身已被限住；折叠切掉的是工作视图最前面、通常早已整理过的轮次，只有单轮很大时写进展记录才读到折叠摘要。
- 馆长沉淀按进展记录组成的目录读原文，不读工作视图。
- 话题路由、话题池与读回从来不读折叠摘要。

真正需要折叠的只剩一次性生成。它每次沉淀只调用一次模型，读话题的全部材料，必须有东西限住长度。限长只有三种做法：摘要、按位置切分材料、工具按需读取。按位置切分会让生成只读某个位置之后的材料，而沉淀总是交出话题的全部交互；工具按需读取就是馆长。所以一次性生成作为更快、更便宜的沉淀方式保留时，折叠作为它的限长手段保留。

但折叠现在挂在话题的生命周期上，与沉淀方式无关：

- 每写入一轮，工作视图超过阈值就开始一次折叠。日常实例以馆长沉淀，当前 5 个话题的 147 轮里仍有 6 条折叠记录，读它们的只剩主动写入；关闭了记忆提取的历史导入实例，导入 100 轮折叠了 14 次，没有任何读者。
- 折叠在等摘要的整个期间（至多 60 秒）占着话题，同一话题的下一轮排队等它。
- 单轮很大时，保留的最近几轮本身就超过阈值，之后每来一轮就再折一次。
- 加载配置时校验“写进展记录的量 < 沉淀的量 ≤ 折叠阈值”，用意是让折叠时还没整理、还没沉淀的部分少一些：它默认折叠留在这条路上，只减小它的损害。

## 2. 目标与原则

- **折叠只是一次性生成的限长手段**：只在一次性生成为一次沉淀准备材料时发生。短期记忆的其余部分（接收交互、写进展记录、命名、主动写入、馆长、话题路由与读回）不读折叠摘要，也不触发折叠。折叠不再是话题的一种维护。
- **有读者才折叠**：是否折叠由有没有一次性生成要读这份材料决定，不由话题的长度决定。馆长沉淀、记忆提取关闭时，话题不折叠。
- **其余不变**：一次性生成的提取、查重与合并保持现状；馆长与按目录读取不变；折叠摘要的写法与话题日志的格式不变。

## 3. 组成与数据流

| 读材料的一方 | 读什么 |
|:---|:---|
| 一次性生成 | 沉淀任务执行时，冻结材料的工作视图超过阈值就先折叠，再读折叠后的工作视图（第 4 节） |
| 主动写入 | 话题的进展记录，加上最近几轮的原文（第 5 节） |
| 写进展记录 | 已有的进展记录，加上上一条覆盖到的位置之后的全部原文（第 6 节） |
| 馆长 | 进展记录组成的目录加未整理的原文，按需读回一条（不变） |
| 话题路由、话题池、读回 | 标题、摘要与进展记录（不变） |

话题的维护只剩写进展记录与命名，两者都不占用话题（第 7 节）。

## 4. 一次性生成在沉淀时折叠

**设计**：

- **折叠在一次性生成的沉淀任务里进行**：任务在生成队列中执行、准备材料的那一步折叠，不在感知的沉淀步骤里。沉淀有四个入口：话题扫描、池满时为新话题腾位置、手动沉淀并退役、重启后重新沉淀退役的话题。其中腾位置发生在另一个话题写入一轮的过程中，受应用时限（30 秒）约束，MCP 写入为这一轮确定话题时也会走到它；话题扫描逐个等每个话题的沉淀完成。写一次折叠摘要至多 60 秒，放在沉淀步骤里，这些路径都要等一次模型调用；放进生成任务，交互、写入与扫描都不等它。
- **怎样折**：沉淀照旧冻结话题的全部交互与已有的折叠记录。任务执行时，由冻结的交互与折叠记录推出工作视图；它超过折叠阈值，就把除最近几轮之外的轮次折叠：为这一次被折叠的轮次写摘要，写法不变（标题、模型写的五栏、代码从原文取出的部分；模型写不成时只留标题与代码取出的部分，折叠照常进行），然后以折叠后的工作视图生成。
- **同一话题依次执行**：同一话题的沉淀在生成队列中按话题依次执行，同一话题不会同时有两次折叠；感知不再折叠，话题上的折叠记录只由这里写。
- **写回话题**（候选）：话题仍在话题池时，把这次的折叠记录追加到话题的日志，以后的沉淀接着往后折，不重复摘要已经折过的轮次。写回经 Patchouli 的本地路由交给感知，与沉淀完成、本话题生成的记忆记回话题是同一种做法；感知追加时校验被折叠的轮次仍是工作视图的开头，交互只往后追加，沉淀之后新到的交互不影响这一点。话题已经退役时，这就是它最后一次沉淀，折叠只用于这一次，不写回。写回在折叠写成之后、提取之前进行，与这次生成的结局无关；写回失败只记日志，这次生成照常以折叠后的工作视图进行。
- **观测**（候选）：写回时由感知发出 `topic.folded`，写下为 `completed`、写回失败为 `failed`，名字、发布方与字段不变。折叠不再是话题的维护，不再发开始事件（`started`）。
- **提取器关闭时不折叠**：一次性生成以空的提取器运行，不读材料。
- **馆长不折叠**；馆长提示词中关于折叠摘要不可引用的那一句随之删去，它的材料里从来没有折叠摘要。
- **来源记录不变**：来源记录在生成之前捕获，冻结沉淀时的全部交互与已有的折叠记录；这一次在任务里写下的折叠不进入它，原文已经完整在内。

**现状与差距**（2026-12-02 按代码核对）：

- 折叠由感知在写入一轮之后开始（`PerceptionFamiliar._start_fold_if_needed`），是话题的一种维护，执行期间以 `acquire_waiting` 占着话题的 lease；折叠摘要的写作者装配在感知中（`patchouli/runtime/core.py`）。
- 一次性生成的生成上下文在沉淀被接纳时构造（`MemoryGenerationCoordinator.submit_settlement`，用冻结材料的工作视图与折叠摘要），这一步在感知的沉淀步骤里、持有 lease 时执行。生成请求中是构造好的上下文；冻结的交互与折叠记录作为来源记录的输入（`interaction_input`）随任务保存，执行时可用。
- 任务执行入口是 `MemoryGenerationFamiliar.execute`：先捕获来源记录，再调用生成引擎。
- 生成一侧记回话题已有两条本地路由（`topic.record_settled`、`topic.record_generated_memories`），写回折叠照此新增一条；现在只有感知写折叠记录（`ShortTermMemoryStore.append_fold`，追加时校验前缀）。
- 同一话题的沉淀依次执行已经成立：生成队列的沉淀以话题为排序键（`ordering_key`）。

## 5. 主动写入读话题的进展记录

**设计**：

- 主动写入生成时的背景是话题的进展记录，加上最近几轮的原文；轮数照旧（`active_recent_blocks`，默认 5）。进展记录回答话题进行到哪一步，正是写入那一刻需要的背景；它只往后追加，每一条指回原文。
- 候选：进展记录在材料中作为一节放在最近几轮之前，各条按顺序、原样给出。这一节没有段标签，写入与更新的提示词写明它不可引用，与现在折叠摘要一节的规则相同。
- 话题还没有进展记录时只有最近几轮；话题不存在时照旧按空材料生成。

**现状与差距**：

- 现在是话题的折叠摘要加最近若干个 block（`MemoryGenerationCoordinator.submit_active`）；折叠摘要在生成材料中渲染为 `[Folded Earlier Turns]` 一节（`GenerationTranscriptBuilder`）。
- 生成请求已有进展记录字段（`GenerationRequest.progress_record`），现在只在馆长沉淀时填写；主动写入的引擎路径不读它。

## 6. 写进展记录读原文

**设计**：写一条进展记录时，输入是已有的进展记录与上一条覆盖到的位置之后的全部原文，不再有折叠摘要一节。按量触发限住了这部分的长度；单轮很大时折叠本来也限不住它，因为折叠总保留最近几轮。

**现状与差距**：原文从上一条覆盖到的位置与折叠位置中较后的那个开始，之前的部分给覆盖它们的折叠摘要（`TopicWriter.write_progress_entry` 的 `folded_summaries`）；写进展记录的提示词有“已折叠轮次的摘要”一节（中英文各一份）。

## 7. 话题的维护与配置

**设计**：

- 话题的维护只剩写进展记录与命名，两者都不占用话题；同一话题的交互不再等折叠。一轮写进话题之后，话题还没有命名就开始命名，不再因为先开始了折叠而推迟到下一轮。
- 加载配置时不再校验三个阈值的大小关系：它要减小的“折叠时还没整理、还没沉淀的部分”，在折叠离开话题的生命周期之后不存在。两个按量阈值仍各自要求大于 0。
- 候选：折叠阈值与保留轮数的配置键不改名、不移动，含义改为一次性生成的材料上限，用户已有的配置照常生效。
- 折叠摘要与话题写作者（进展记录与命名）仍由同一个写法设置决定；选馆长时要求用模型写的校验保留，它保护的是进展记录。
- 历史导入等待的话题维护只剩命名与写进展记录。

**现状与差距**：接收一轮之后先看折叠、再看命名；维护任务表有折叠一项；`MemoryPerceptionConfig` 在加载时校验三个阈值的大小关系，经设置页保存时校验失败返回 400；`scripts/import_history.py` 等待的维护事件包括 `topic.folded`，说明文字写的是三种维护。

## 8. 非目标

- 不改一次性生成的提取、查重与合并，不改馆长与按目录读取。
- 不改折叠摘要的写法与话题日志的格式；旧日志中的折叠记录照常读回，工作视图的派生不变。
- 不回答主动写入那一刻能否追平这一轮还没导入的部分。
- 不处理单轮超过上限时在一轮之内折叠。
- 不在一次性生成之外引入新的材料限长手段。

## 9. 受影响的系统、契约和数据

- **只动 Patchouli**：感知、记忆生成的协调与执行、生成材料的渲染、提示词与配置校验；Gateway、Workspace、Alice、System 不变。HTTP、MCP 与 Import Bus 的契约不变。
- **Patchouli 本地路由**：新增一条写回折叠的路由，由感知处理；它是 Patchouli 内部的路由，不进入跨子系统契约。
- **运行时事件**：`topic.folded` 的名字、发布方（感知）与字段不变，只在一次性生成写回折叠时发出，不再有开始事件；`topic.progress_recorded` 与 `topic.named` 不变。
- **配置**：键不变；去掉三个阈值的大小关系校验，以前会被拒绝的配置从此可以加载；折叠阈值与保留轮数只影响一次性生成。
- **数据**：话题日志的记录种类与格式不变，折叠记录照旧是 `fold`；生成任务载荷的字段不变（主动写入用已有的进展记录字段），载荷版本不变。
- **前端**：运行页本来不显示开始事件，按事件类型显示话题运行，不需要改动。
- **脚本**：`scripts/import_history.py` 等待的维护与说明文字。

## 10. 兼容与迁移

- **沉淀任务**：关闭时沉淀任务不保存（以 `shutdown_discarded` 取消），重启后由话题扫描与退役话题的重新沉淀按新规则重做，不涉及已保存的任务。
- **已保存的主动写入任务**：升级之前保存的 WRITE / UPDATE 任务，请求里是当时构造的上下文（折叠摘要加最近几轮），读回后照原样执行，不改写；新任务按新材料构造。
- **已有的折叠记录**：照常读回。一次性生成接着它们往后折；馆长、主动写入与写进展记录不再读它们。
- **降级**：新版本写下的折叠记录与旧版本格式相同，旧版本照常读回。
- **配置**：不需要迁移。

## 11. 实施阶段

四个阶段在同一个 PR 中依次提交，每个阶段结束时测试全部通过；第五个提交是收尾。

1. **主动写入读进展记录**：
   - 做什么：`submit_active` 不再给折叠摘要，请求带上话题的进展记录；引擎的主动生成在材料中加进展记录一节；写入与更新的提示词（中英文）写明这一节不可引用。
   - 模块：`patchouli/control/memory_generation/coordinator.py`、`engines/generation/engine.py`、`prompts/transcript/generation.py`、`i18n/prompts.py`。
   - 单独审查：协调与材料渲染的单元测试，看主动写入的材料里有进展记录、没有折叠摘要。
2. **写进展记录读原文**：
   - 做什么：感知从上一条覆盖到的位置给全部原文；`TopicWriter.write_progress_entry` 去掉折叠摘要的参数；进展记录提示词去掉“已折叠轮次的摘要”一节（中英文）。
   - 模块：`patchouli/services/perception.py`、`engines/perception/topic_writer.py`、`i18n/prompts.py`。
   - 单独审查：写作者的单元测试与感知的集成测试。
3. **一次性沉淀在任务里折叠**：
   - 做什么：
     - `submit_settlement` 在一次性生成时不在接纳时构造上下文，没有材料的判断改用冻结的材料；
     - `MemoryGenerationFamiliar` 执行一次性沉淀时，由冻结的交互与折叠记录推出工作视图，超过阈值就折叠，经新的本地路由写回仍在池中的话题，再构造上下文、调用引擎；
     - 感知处理写回：话题在池中时追加折叠记录并发出 `topic.folded`，退役或删除时不写；
     - 组合根只在一次性生成且提取器开着时，把折叠摘要的写作者与阈值交给生成一侧；
     - 删去馆长提示词中关于折叠摘要的那一句。
   - 模块：`coordinator.py`、`patchouli/services/memory_generation.py`、`patchouli/contracts/local_routes.py`、`patchouli/services/perception.py`、`patchouli/runtime/core.py`、`i18n/prompts.py`。
   - 单独审查：生成执行与写回的测试；这一阶段结束时，感知仍在每轮之后折叠，两处并存，由第 4 阶段删去前者。
4. **话题的生命周期不再折叠**：
   - 做什么：感知删去写入之后的折叠触发、折叠这一种维护与它的写作者，命名不再为折叠推迟；配置删去三个阈值的大小关系校验，`configs/config.yaml` 的注释随之改写；`scripts/import_history.py` 等待的维护与说明文字只剩命名与写进展记录；删除只守护旧行为的测试。
   - 模块：`patchouli/services/perception.py`、`config/patchouli.py`、`configs/config.yaml`、`scripts/import_history.py`。
   - 单独审查：感知的集成测试与配置的单元测试，以及全量门禁。
5. **收尾**：按第 14 节更新当前文档，删除本计划，归档索引登记一行。

## 12. 测试和验收标准

### 12.1 不变量与归属层

| 不变量 | 归属层 |
|:---|:---|
| 一次性沉淀的冻结工作视图超过阈值时，任务先折叠再生成，生成读的是折叠后的工作视图；不超过时不折叠 | 记忆生成执行的单元测试（`tests/unit/patchouli/services/test_memory_generation.py`） |
| 馆长沉淀与提取器关闭时不折叠 | 组合根装配的单元测试（`tests/unit/patchouli/runtime/test_core.py`） |
| 写回只追加到仍在池中的话题；沉淀之后新到的交互保留，被折叠的轮次不是工作视图的开头时拒绝、话题不变；退役或删除的话题不写 | 感知的集成测试（`tests/integration/patchouli/test_perception.py`） |
| 写回之后的下一次沉淀接着往后折，不重复摘要已经折过的轮次 | 生成流水线的集成测试（`tests/integration/patchouli/test_memory_generation_pipeline.py`），一个代表用例 |
| 主动写入的材料是进展记录加最近几轮，不含折叠摘要 | 协调的单元测试（`tests/unit/patchouli/control/test_memory_generation_coordinator.py`）与材料渲染的单元测试 |
| 写一条进展记录的输入是已有的进展记录与上一条之后的全部原文 | 写作者的单元测试与感知的集成测试 |
| 一轮写进话题之后，还没有命名就开始命名 | 感知的集成测试 |
| 配置不再要求三个阈值的大小关系，按量阈值仍要求大于 0 | 配置的单元测试（`tests/unit/system/test_patchouli_config.py`） |

只守护旧行为的测试（写入之后开始折叠、交互等折叠、写进展记录读折叠摘要、阈值大小关系的校验）在同一阶段删除或改写，不写“不再折叠”式的墓碑测试。测试的写法见[测试设计规范](../governance/testing/test-design-standards.md)。

### 12.2 真实环境验收（候选，不作为合并条件）

在开发实例上以一次性生成沉淀一个超过折叠阈值的话题副本，看折叠发生在沉淀任务里、写回之后话题日志多一条折叠记录，写入新的一轮不等待。

### 12.3 验证命令

```bash
pytest tests/unit/patchouli tests/unit/engines/perception tests/unit/engines/generation tests/unit/system -q -m "not real_infra"
pytest tests/integration/patchouli -q -m "not real_infra"
pytest tests/unit tests/integration -q --tb=short \
  -m "not live_llm and not e2e and not slow and not real_infra" -n auto \
  --cov=hivememory --cov-report=term:skip-covered --cov-fail-under=85
ruff check . && black --check .
uv run --no-sync mypy --warn-unused-ignores src scripts/typecheck_bus_routes.py
python scripts/status_map.py check
git diff --check
```

## 13. 风险

- **一次性沉淀变慢**：一次折叠至多 60 秒，计入沉淀任务的时限（缺省 300 秒）并占着生成队列的一个执行位（缺省 2 个）。话题在两次沉淀之间按量最多积 65,536 token，折叠的输入通常不超过阈值加这一段；从馆长切回一次性生成后的第一次沉淀，或长时间没有沉淀的话题，输入会大得多，模型更可能超时，这一次只剩代码取出的部分。
- **主动写入的背景换了形式**：进展记录是叙述，折叠摘要是五栏加代码取出的路径与原话；对主动写入的质量影响没有量过。话题的进展记录落后时，背景只剩最近几轮。
- **单轮很大**：写进展记录的输入可能超出模型窗口；折叠本来也限不住这种情形，是已有的限制。
- **日常实例的话题**：日常以馆长沉淀，已有的折叠记录升级之后不再有读者，留在日志里，不影响任何行为。

## 14. 完成时必须更新的当前文档

- [短期记忆](../architecture/short-term-memory.md)：
  - 开头的组成、第 3 节“折叠”与“交互记录的推进进度”；
  - 第 4.2 节写入之后的维护、第 4.3 节写进展记录的输入、第 4.4 节折叠（改为一次性生成在沉淀任务里折叠）、第 4.5 节阈值的大小关系、第 4.7 节命名与折叠的先后；
  - 第 8 节“三件事各管各的”、第 9 节折叠的局限与“折叠期间同一话题的交互要等”；
  - 第 10 节的代码名字、配置与观测。
- [记忆生成](../patchouli/generation.md)：沉淀材料与一次性生成的折叠、主动写入的材料、来源记录的捕获；顺带改正载荷版本的说法（现在写的是 1.6，代码是 1.7）。
- [感知](../patchouli/perception.md)：接收一轮之后的流程与感知引擎的职责。
- [Patchouli README](../patchouli/README.md)：感知按触发折叠的说法与已知限制。
- [配置](../system/configuration.md)：主动写入的背景、写法设置与阈值校验。
- [Import Bus](../system/import-bus.md)：话题折叠与导入等待的一段。
- [把历史会话记录导入试验实例的话题](../help/history-import.md)：话题维护的种类与花费。
- [路由与事件](../contracts/routes-and-events.md)：`topic.folded` 只在一次性生成写回时发出、没有开始事件。
- [子系统契约](../contracts/subsystem-contracts.md)：提交队列一节中话题维护的说法。
- [运行页](../frontend/run-view.md)：维护开始事件的种类。
- [ROADMAP](../ROADMAP.md)：短期记忆一节中折叠的读者。
- 同步：短期记忆 Idea 第 2 节、第 6.1 节与第 1.5 节中折叠的读者改为链接；Todo“PerceptionFamiliar 按机制拆分”中折叠一项；Plans 索引与 Archived Plans 索引。

## 阻塞问题

没有。
