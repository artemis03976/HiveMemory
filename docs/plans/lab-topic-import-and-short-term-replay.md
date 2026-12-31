---
title: Lab 话题原文导入与短期记忆回放
status: active
owner: project
scope: lab-topic-import-and-short-term-replay
code_paths:
  - src/hivememory_lab/
  - src/hivememory/patchouli/
  - src/hivememory/memory_library/library.py
  - src/hivememory/memory_library/topics/models.py
related_docs:
  - docs/patchouli/perception.md
  - docs/patchouli/generation.md
  - docs/patchouli/memory-library.md
updates:
  - docs/patchouli/README.md
  - docs/patchouli/perception.md
  - docs/patchouli/generation.md
  - docs/help/README.md
  - docs/ROADMAP.md
last_reviewed: 2026-12-31
---

# Lab 话题原文导入与短期记忆回放

把同一批已有归属的交互导入一次，先看哪些轮次会写成一条进展，再换两种模型分别写。第二天关掉模型和感知，仍能按编号查看两次写出的正文，回到各自依据的原文。**导入、规划、写作与回查分别可用。**

本计划以重建线 `009d9294`（#314）为基线，用一个 PR 交付 `import / read / plan / write / show` 及其所需的独立装配和短期读取能力。旧 Lab 分支已撤销，三个阶段都在当前基线上重新验收。已定的实验边界和[观测方式](#4-观测与独立规划)贯穿各阶段，新增接口的具体写法与命令参数为候选。

## 1. 一份原文怎样走完回放

```text
import → 逐轮设置接收时刻 → TOPIC_RECEIVE → 话题库 → 回执与来源话题映射
read   → TOPIC_GET_INTERACTIONS → 指定话题的一段整轮

plan / write → Lab 确定观测时刻 → TOPIC_GET_TIMELINE_POSITIONS
             → Lab 构造 TimelineObservation（归属、时刻、各题末位）
             → PERCEPTION_PLAN_PROGRESS_TASKS → plan_progress_tasks(observation=本次观测)
                ├─ 短期已安排位置 → 各题补读范围 → 原文 → 感知引擎
                └─ 按话题交回 ProgressPlan(ranges, pending)
             ├─ plan  → 展示这份观测和划分，到此结束
             └─ write → 只把 ranges 组装成任务 → 逐项 SHORT_TERM_WRITE_PROGRESS
                         → 短期使魔取材、写作、追加 → ProgressEntry

show → 按进展编号读回条目 → 需要原文时按条目覆盖的轮次回查
```

**实验边界。** Lab 选择数据、时刻、参数和实验顺序。话题库接收原文、提供末位表，Lab 据此构造观测，感知负责划分，短期负责取材与写回。`plan` 和 `write` 各自观测并请求一次规划，均不推进感知。`write` 等每一条实际写成，续跑依据是该次实验的进展库。

冻结原型 `18154947` 的 `src/hivememory_lab/replay/topics.py` 能回查时间线，却要自己装配话题线程和使魔。`replay/short_term.py` 的 `topics / plan / write` 可以在旧快照上比较划分和文案，却在内存里管理已写进展，自己确定编号、时间和来源。两个工具并未通过同一份话题库交接。

[当前感知](../patchouli/perception.md#一次规划怎样进行)已交付按题划分，短期也能[按范围写一条进展](../patchouli/generation.md#一项怎样写成)。这次把独立实验接到这两项能力上，保持生产的观测比较、感知状态、周期检查和短期队列语义不变。

本次输入已经分好话题。外部会话解析、认证与选题留到恢复真实导入链路时验证。暂不恢复旧 Artifact 全量导出、话题池、中期生成、提示词工作台、自动评分或周期调度仿真。无需启动 HTTP 试验实例、Workspace、Alice、Qdrant 或中期库。

## 2. 一份原文，多次实验

以下命令使用第 6 节的样本，观测到第 5,401 秒时 A 有两段可写。`scripts/replay/` 下的脚本只转交给 `src/hivememory_lab/replay/`。`A` 是样本中的话题标识，`other` 代表清单中的另一个模型。只有 `write` 涉及模型调用。

```powershell
$root = ".hivememory/lab/replay/demo"
python scripts/replay/topics.py import --dir $root --source topics.jsonl
python scripts/replay/topics.py read --dir $root --topic A --first 1 --last 2
python scripts/replay/short_term.py plan --dir $root --at 5401
python scripts/replay/short_term.py write --dir $root --run baseline --at 5401 --stop-tokens 100000
python scripts/replay/short_term.py plan --dir $root --run baseline
python scripts/replay/short_term.py write --dir $root --run candidate --model other --at 5401 --stop-tokens 100000
python scripts/replay/short_term.py show --dir $root --run baseline --topic A
python scripts/replay/short_term.py show --dir $root --run candidate --topic A --entry 2 --with-source
```

```text
demo/
  manifest.json                    来源、实验 Workspace、话题对应关系和时间依据
  topics/                          正式话题库，多个实验顺序共用
  runs/<run>/run.json              本次输入、代码版本、观测时刻、阈值和写作配置
  runs/<run>/progress.db           该次运行的正式短期库
  runs/<run>/usage.jsonl           每次尝试的用量、耗时和结局
```

一份数据集使用一个隔离的 `WorkspaceIdentity`。只在明确指定的实验根内创建库，运行名对应其中一个子目录。首次导入用新目录，续导核对相同来源和归属，读取旧实验先确认清单和所选库存在，避免开馆自动建空库。导入完成后冻结输入，换样本另建目录。话题目录只由话题库占用，报告放在目录之外。对照运行依次开闭同一座话题库，各自从空进展库开始。

### 独立装配与启停

**Lab 可以直接请求自己装配的独立实例的局部总线。** 只请求已挂载的路由，不注册、替换或卸载处理者。总线本身不提供权限隔离。完整宿主内其他子系统仍遵循[跨子系统边界](../architecture/boundaries.md#2-边界原则)。

| 操作 | 话题库 | 短期库 | 感知 | 写作者 |
|---|---|---|---|---|
| `import / read` | 开 | 关 | 关 | 关 |
| `plan` | 开 | 空的临时库，或 `--run` 指定的已有库 | 开 | 关 |
| `write` | 开 | 本次运行的库 | 开 | 开 |
| `show` | 仅 `--with-source` 开 | 指定运行的库 | 关 | 关 |

[独立装配](../patchouli/README.md#配置决定装配哪些业务)已经支持这些组合。各命令都不传 `maintenance`，因此没有周期检查、进展控制器或队列。`plan` 的临时库随预览结束释放。读取清单只核对样本身份和导入完成状态，按上表另行检查所需的库。`show` 不带原文时，即使话题目录不在，也能凭清单定位进展。

**装配还缺哪些入口**

| 当前实现 | 本次候选接法 |
|---|---|
| [PatchouliSystem](../../src/hivememory/patchouli/system.py) 的局部总线只能经私有运行时取得 | 恢复只读属性 `system.local_bus`，返回该实例已有的总线。沿用 `start / stop` 挂卸路由 |
| 话题库支持指定接收时钟，[装配入口](../../src/hivememory/patchouli/runtime.py)尚未传入 | 仅 `import` 指定实验时钟。`PatchouliSystem(clock=...)` 经运行时和[书库](../../src/hivememory/memory_library/library.py)的 `add_topics` 只传给 `TopicStore`，缺省用系统时间 |
| 短期库已有按编号读取，局部路由只有两种位置查询和单条写作 | 随短期库增加[进展条目读取](#按编号回查)，保留已有路由和装配条件 |

```python
@asynccontextmanager
async def running(config, *, clock=time.time, llm=None, resolve=None):
    system = PatchouliSystem(config=config, global_bus=GlobalSystemBus(),
                             clock=clock, llm_service=llm, resolve_model=resolve)
    await system.start()
    try:
        yield system.local_bus
    finally:
        await system.stop()
```

用 [PatchouliConfig](../../src/hivememory/config/patchouli.py) 指定实验目录、开关和阈值。只在 `write` 创建模型服务并用 [model_params](../../src/hivememory_lab/models.py) 解析模型，语言设置与宿主一致。等当前请求退出后再停机，取消照常传播，借入的资源由装配者收尾。

## 3. 导入与时间重现

### 从旧样本交回一轮

第一版直接接原型导出的 `topics.jsonl`。每行一个来源话题，`turns` 已按当时导出的顺序排列。跳过空话题和 `skipped_turns > 0` 的整组并报告数量。旧格式缺失的来源会话和用户用 `replay` 标记，保留真实 Agent、轮次标识、事件与结局。新发现的无效输入报告所在话题与位置，不能删掉一轮后继续压紧编号。

先转换整份样本，确认有可用交互后才登记导入。`turn_id` 用作 `interaction_id`，`created_at` 近似首次接收时间。每轮保留来源话题标识，交付的 [Interaction](../../src/hivememory/core/models/interaction.py) 保留 `agent_id` 与 `outcome`，将 `events` 还原为 `turn_events`。清单先写来源文件名、内容摘要与实验归属。

导入时把同一个接收时钟传给 `running(config, clock=clock)` 和 `import_turns`。它是一个可调用对象，每次取时返回当前的 `clock.current`。`R` 指 [PatchouliLocalRoutes](../../src/hivememory/patchouli/contracts/local_routes.py)。同一来源话题第一次请求 `NEW_TOPIC`，随后使用首次回执中的实际话题。`owner` 是清单中的实验归属，参与者只是原文的一部分。这条路径从公开 API 完成身份核对后的业务入口开始，不构造工作 actor 或 `IdentityScope`，也不验证宿主的授权。

```python
async def import_turns(bus, owner, clock, turns, report):
    ids = {}
    latest = None
    for turn in turns:
        clock.current = turn.received_at
        key = turn.source_topic_id
        receipt = await bus.request(
            R.TOPIC_RECEIVE, belong_to=owner,
            requested_topic_id=ids.get(key, NEW_TOPIC),
            interaction=turn.interaction,
        )
        if key not in ids:
            if receipt.topic_id in ids.values():
                raise ValueError("source topics overlap")
            ids[key] = receipt.topic_id
        elif ids[key] != receipt.topic_id:
            raise ValueError("source topic split")
        at = receipt.received_at
        latest = at if latest is None else max(latest, at)
        report(key, receipt)
    return ids, latest
```

[话题使魔](../../src/hivememory/patchouli/services/topics.py)从首轮取得建题摘要，[话题库](../../src/hivememory/memory_library/topics/store.py)独立生成话题标识，核对既有交互并返回实际位置、首次接收时间与 `appended`。映射只解释样本分组，回执与分组矛盾时停止，不给既有交互重新分配归属。按[会话、交互与话题](../architecture/decisions/0013-sessions-interactions-and-topics.md)，保留话题内交付次序，不能按会话、来源起止时间或回拨的时钟重排。

中途退出后，核对来源摘要和归属，从头重交同一份输入。首次已写成的交互即使再次请求 `NEW_TOPIC`，也会返回原话题。凭回执恢复映射，不作追加前查询、写后回读或另存登记表。内容冲突沿用库的错误，首次追加中断留下的空话题沿用[书库已有语义](../patchouli/memory-library.md#话题原文)。全部成功后才将话题映射和最大接收时刻写入完成清单，冻结输入。

`read` 按清单把来源话题换成实际话题，用同一归属请求 `TOPIC_GET_INTERACTIONS`。`--first` 和 `--last` 是首尾均包含的话题内轮次。

### 接收、观测与写成的时刻

| 时点 | 选择依据 |
|---|---|
| 原交互 `started_at / completed_at` | 来源提供的值，旧导出没有时保持未知 |
| 首次 `received_at` | 每轮交付前移动实验时钟，同一次建题和追加取时都返回 `clock.current`。重交返回首次记录 |
| `observed_at` | Lab 在读取末位表前确定，直接写入本次观测，所有话题共用 |
| 新进展 `written_at` | 短期库保留实际写入时钟。模型耗时、超时和生产重试均不随历史时间快进 |

不指定已有运行时，`plan / write` 默认在所选样本全部接收后的时刻观测，取各次回执 `received_at` 的最大值。`--at` 可给出更晚的 Unix 秒。默认阈值取生产配置，`--after-seconds` 和 `--after-tokens` 可指定对照值，沿用生产配置校验。预览或接续已有运行时沿用该次记录的观测时刻和阈值。`observed_at` 影响停顿判断，不能按时间截取已经导入的原文。要观测一个前缀，只导入该前缀。要重现原型逐话题在末轮观测的实验，按话题分别取样、独立运行。共同运行时，早停的话题可以在其他话题继续期间触发。

样本结束不强制写尾段。引擎的 `force_through` 表示明确截止，文件结束或指定更晚的 `observed_at` 都不触发这项请求。

## 4. 观测与独立规划

**Lab 自己构造观测。** 只装话题库就能通过[话题路由](../../src/hivememory/patchouli/contracts/local_routes.py)取得当前归属下各非空时间线的末位，观测时刻由[读者决定](../patchouli/perception.md#两次观测怎样比较)。`plan` 和 `write` 各自按第 3 节确定 `observed_at`，取一次只读末位表，用原表构造 [TimelineObservation](../../src/hivememory/memory_library/topics/models.py)，保留停用话题的 `None`。

```python
from hivememory.memory_library.topics.models import TimelineObservation

positions = await bus.request(R.TOPIC_GET_TIMELINE_POSITIONS, belong_to=sample.owner)
observation = TimelineObservation(sample.owner, observed_at, positions)
plans = await bus.request(R.PERCEPTION_PLAN_PROGRESS_TASKS, observation=observation)
```

生产 `scan` 仍由[感知使魔](../../src/hivememory/patchouli/services/perception.py)按自己的时钟观测。两条路径共用 `plan_progress_tasks`，它按传入的观测时刻判断停顿，返回以话题标识为键的 `dict[str, ProgressPlan]`。每份划分只含 `ranges` 和 `pending`。取得划分不改变感知状态，也不代表短期已接手。

### 第一次从哪一轮读起

每次命令新开实例，感知没有上次采用的观测。它通过 `SHORT_TERM_GET_SCHEDULED_UNTIL` 查可读话题的[已安排位置](../patchouli/generation.md#已安排位置)。Lab 没有队列，这条路由由短期使魔直接回答**已写位置**。空库为 0，已有运行从各题已写末轮的下一轮补读，读到本次观测的末位。已写位置等于末位就不读原文。若任一题的已写位置越过末位，整个 Workspace 的规划报错，本次不会进入逐项写作。Lab 无需先查一次进度，也不保存另一份位置或尾段。

`plan` 按清单列出每个来源话题、实际话题、观测末位、每段首末轮、积量和原因，以及残余的范围、积量与末轮接收时刻。未写积量只将本次各段和残余相加。只有残余时也显示。位置表里值为 `None` 表示停用，清单中的话题缺失应报告差异。没有划分时标明本次无结果，不能仅凭空结果断言写完。

### 同一份原文为何会得到不同结果

A 的三轮分别在第 0、300、3,600 秒收到，积量均未到阈值，停顿阈值 1,800 秒。下面各行的时间线末位都是 3。

| 观测方式 | 观测时刻（秒） | 本次读取 | 结束的段 | 残余 |
|---|---:|---|---|---|
| 空库独立预览 | 3,600 | 1～3 | 1～2 | 3 |
| 空库独立预览 | 5,400 | 1～3 | 1～2 | 3 |
| 空库独立预览或新运行写作 | 5,401 | 1～3 | 1～2、3 | 无 |
| 在 5,401 秒的运行中已写到 2，重开续写 | 5,401 | 3 | 3 | 无 |
| 对照实验在 3,600 秒已采用观测，留有尾段 3 | 5,401 | 无 | 3 | 无 |

最后一行属于[连续观察](../patchouli/perception.md#推进)。在独立实例里每次记录结果后才调用 `advance_progress(observation, plans)`，只有 `PendingProgress` 参与下一次划分。即便没有新增原文，停顿超过阈值也能使残余结束。这样的观察可以在没有写作者时进行，下一次不再交出 1～2 也不说明它已写成。单次 `plan` 和逐项 `write` 都不采用这种推进方式。

## 5. 写作和结果读取

### 从同一份划分取得任务

`write` 不消费上次预览的报告。它按第 4 节在自己的运行库上重新规划一次。为使同一用量停止线下的实验可比较，候选做法是按清单里的来源话题顺序处理，不依赖索引查询的返回顺序。同一话题的下一段要用到前段写成的进展，前段失败就停止该题，其他话题仍可写。达到停止线则结束整次实验。

[生产检查](../../src/hivememory/patchouli/services/perception.py)现在直接用各段坐标构造任务。候选做法是把这段转换移到 [Patchouli 的任务契约](../../src/hivememory/patchouli/contracts/progress_tasks.py)，由生产和 Lab 共用。保留生产同题整批接纳与逐项执行。Lab 直接请求单条写作，不调用 `scan` 或 `PROGRESS_ACCEPT`，不设后台重试或暂停表。

```python
def progress_tasks(belong_to, topic_id, plan):
    return tuple(
        ProgressTask(belong_to, topic_id, span.first_position, span.last_position)
        for span in plan.ranges
    )
```

生产 `scan` 只替换构造任务元组的那一行。仍按题提交非空批次，统计接纳批数，一个 Workspace 的各题全部交接后才推进。下面是 Lab 在同一次开馆内拿到 `plans` 后的处理。

```python
async def write_plans(bus, sample, observation, plans, usage_path, stop_tokens):
    spent = reported_tokens(usage_path)
    for topic_id in sample.topic_ids.values():
        if topic_id not in plans:
            continue
        for task in progress_tasks(observation.belong_to, topic_id, plans[topic_id]):
            if spent >= stop_tokens:
                return
            tally = ModelUsageTally()
            outcome = "interrupted"
            started = time.monotonic()
            try:
                with tally_model_usage(tally):
                    entry = await bus.request(R.SHORT_TERM_WRITE_PROGRESS, task=task)
            except (DomainError, ModelProviderError, TimeoutError, JSONParseError) as error:
                outcome = type(error).__name__
                break
            else:
                outcome = "written"
            finally:
                usage = tally.as_event_data()
                spent += sum(v["total_tokens"] for v in usage.values())
                record_attempt(usage_path, task, outcome, usage, time.monotonic() - started)
            report_entry(entry)
```

[短期使魔](../../src/hivememory/patchouli/services/short_term.py)在每次写作开始时读取已有进展，检查范围接续，再按任务的固定范围取原文。第二段因此能看到第一段的正文。模型返回后，短期库在写事务内再核对一次接续。Lab 直接使用返回的条目，不紧接着回读。

### 用量和续跑

每次尝试在 `usage.jsonl` 写一行，关联话题、范围、结局、用量和耗时。失败记错误类别，不记异常正文。复用[模型服务的用量统计](../../src/hivememory/infrastructure/llm/base.py)，包括模型已返回、后续解析或写回失败的用量。未报告记未知。记录从请求到返回的写作耗时，包含取材与写回。停止线按提供商已报告的 token 总量在下一项前判断，当前一项可能越线，不保证账单上限。取消和非预期错误继续向外传播。只有实际返回的条目算成功，超窗原样失败，不截短、不跳段。

新运行从空进展库开始，在第一项写作前将数据集、[代码版本](../../src/hivememory_lab/common.py)、观测时刻、阈值、语言、模型选择和写作时限记入 `run.json`。模型解析回调保留[实际模型与默认参数](../../src/hivememory/system/model_registry.py)中的非敏感字段，如模型名、温度、`top_p`、输出上限和推理强度，排除凭据。续写前核对条件。允许提高停止线，改变输入或生成条件则另开运行。

重新打开时按短期库的实际末位接续。即使写入结果不明，尝试记录也不能作为“已经写成”或“必然没写成”的依据。内容、编号和来源只以正式进展为准。

### 按编号回查

`show` 根据清单将来源话题映射到实际话题。候选局部路由 `SHORT_TERM_LIST_ENTRIES` 随短期库挂卸，经 `ShortTermFamiliar.list_entries` 调用[短期库已有的区间读取](../../src/hivememory/memory_library/short_term/store.py)，写作读取背景也复用这项能力。保留 `SHORT_TERM_LAST_POSITIONS` 和 `SHORT_TERM_GET_SCHEDULED_UNTIL` 各自的处理者。

```python
# show 按清单解析所选话题。number 为 None 时列出全部，指定编号则只查该条。
owner, topic_id = sample.owner, sample.topic_ids[source_topic_id]
entries = await bus.request(
    R.SHORT_TERM_LIST_ENTRIES, belong_to=owner, topic_id=topic_id,
    first_entry=number, last_entry=number,
)
for entry in entries:
    report_entry(entry)
    if with_source:
        rows = await bus.request(
            R.TOPIC_GET_INTERACTIONS, belong_to=owner, topic_id=topic_id,
            first_position=entry.first_position, last_position=entry.last_position,
        )
        if (
            rows[0].interaction.interaction_id != entry.from_interaction_id
            or rows[-1].interaction.interaction_id != entry.to_interaction_id
            or rows[-1].interaction.turn_events[-1].sequence != entry.to_event_seq
        ):
            raise ValueError("progress source mismatch")
        report_source(rows)
```

只看进展时不开话题库。`--with-source` 用条目的首末轮取材，核对首末交互标识和末事件序号。条目编号与原文轮次分开。编号未命中沿用库的空结果，缺库、路由未挂载或原文读取失败分别报告。Lab 不解析库文件，不持有 Store，不另存一份正文供下次加工。

## 6. 在现有实现上核对回放

**已在 `009d9294` 核对的行为。** 在临时话题库导入第 4 节的 A 和第 300 秒收到一轮的 B。按第 4 节代码自行构造观测，预览和逐项写作均未调用感知使魔的观测或推进方法。第 3,600、5,400、5,401 秒的预览与表中一致，两个话题的已写位置都保持为 0。

再用[感知集成测试](../../tests/integration/patchouli/test_perception.py)的模型替身，在两座独立进展库对照逐项请求与真实周期加工。两边观测时刻均为第 5,401 秒，逐项请求直接传入该时刻，周期加工由测试夹具固定取时。

| 逐项请求 | A 的划分 | B 的划分 | 写成位置（A，B） |
|---|---|---|---|
| 首次，令 A 的第二项失败 | 1～2、3 | 1 | 2，1 |
| 重开后续写 | 3 | 无 | 3，1 |
| 再次重开 | 无 | 无 | 3，1 |

A 的第 3 轮取材时已看到 1～2 的进展。与周期加工相比，三次成功写作的用户提示词相同，重开后条目序号、范围、正文和来源相同。

另一次用第 5 节的写作循环，每次模型回复报告 7 个 token，A 的第二项首次返回空白正文。三次尝试共计 21，A 写到 2，B 写到 1。以 21 为停止线重开，没有新调用。提高到 28 后只补写 A 的第 3 轮，只开短期库按编号 2 读回的正是这一轮。

以上试算由测试装配取得局部总线，临时脚本记录用量，读回直接使用短期库。Lab 命令、装配入口和短期条目读取路由仍待实现。

## 7. 分阶段实施与验收

各阶段按[阶段验收规则](./README.md#分阶段实施与验收)独立验证、自审、提交并报告，等 owner 验收后再继续。用可分发的小样本和临时库，报告给出实际主调用链和下列运行记录。按[测试归属](../governance/testing/test-design-standards.md#41-归属层)定向验证，样本转换与运行条件在 Lab 验证，装配、路由和读写经过真实组件。

### 第一阶段　导入原文，重开后按轮回查

交付独立实例的局部总线访问、仅传给话题库的接收时钟、样本转换、清单与 `import / read`。只开话题库。清单中的归属与映射供后两阶段直接使用。

- 用旧格式样本核对空组、不完整组的跳过数。无可用交互或轮次无效时，在登记导入前报告原因。另将转换后的 A、B、A 三轮交错交付，在第二轮后中断，从头重交。
- 并列展示首次与重交的来源标识、实际话题、位置、接收时间和 `appended`。前两轮沿用原回执的位置和时间，最后一轮落在 A 的第 2 位。完成后重开，按来源话题读回原文，核对映射、最大接收时刻与冻结后的重复导入拒绝。
- 结合[话题交付](../../tests/integration/patchouli/test_topics.py)和[装配启停](../../tests/unit/patchouli/test_system.py)核对内容冲突、两个实验目录互不串库、停机后路由撤下和目录可重开。

### 第二阶段　无模型预览划分

交付空进展库上的 `plan`。从第一阶段的清单取得归属和默认观测时刻。Lab 自行构造观测，调用现有规划路由，保留[生产感知](../../tests/integration/patchouli/test_perception.py)的观测、推进和交接方式。`--run` 随第三阶段的运行记录交付。

按第 4 节的三个时刻预览，记录每次取得的一份末位表、传入规划的观测、实际补读区间、结束段的积量与原因、残余。A 的末位始终是 3，只有超过停顿阈值时第 3 轮才单独结束。同一时刻再预览结果相同，未解析模型、未创建正式运行或写入进展。核对停用、清单话题缺失与读取失败各自的输出。

### 第三阶段　写成进展，续跑并按编号回查

交付 `write / show` 和 `plan --run`。本阶段一起接通划分到任务的转换、运行条件与用量记录、[单条写作](../../tests/integration/patchouli/test_short_term.py)和短期条目读取的契约、绑定、处理者与调用方。条目读取随短期库启停。

- **续跑。** 通过命令重现第 6 节的失败与停止线。并列报告任务范围、每次尝试的用量、实际写成位置。A 的第二项失败后重开，`plan --run` 不解析模型，沿用记录的观测时刻和阈值，A 只补读第 3 轮，B 不读原文。核对已写越界时整次规划失败，同一模型标识解析出的生成参数改变时拒绝混写。
- **回查。** 换模型另开运行，从空库写作。关闭模型和感知，在话题目录不可用时凭清单与各自进展库读回两份正文。恢复话题目录，再用 `--with-source` 核对 A 的第 2 条指向第 3 轮、首末交互标识和末事件序号。分清条目未命中、所需库缺失与来源不符。
- **与生产对照。** 相同原文、时刻和生成条件下，从两座空进展库分别运行 `write` 和真实周期加工。用[模型替身](../../tests/helpers/llm.py)按材料回复，按题对齐 Lab 逐项写作与生产整批接纳的任务，核对顺序、次数、模型消息、非敏感参数、正文和来源。跨题顺序与写成时间可以不同。生产侧通过 `SHORT_TERM_LAST_POSITIONS` 限时等到 A、B 分别写到 3、1，重开再核对条目，并回归[宿主接续](../../tests/integration/system/test_patchouli_generation.py)。

### 回退与收尾

回退时按实施逆序撤下对应代码与测试。撤下第三阶段时一并恢复生产原有的任务组装，保留空库预览。撤下第二阶段仍可导入和回查原文。撤下第一阶段恢复原装配入口。各阶段都保留实验目录、清单和已写条目，不改日常库格式。

组合验收时按第 2 节跑通命令，运行[快速测试集](../governance/testing/test-design-standards.md#35-运行集合)、覆盖率与 [CI 静态检查](../../.github/workflows/ci.yml)。真实模型质量与费用另需服务、凭据和费用授权。按[晋升规则](../DOCUMENTATION.md#28-收尾时的文档更新)更新独立装配、观测与任务交付、条目读取说明，补充 Lab 操作帮助和入口，清理计划与入链。

## 8. 实施与收尾记录

### 第一阶段　导入原文，重开后按轮回查

起始于计划提交 `0a3d28d9`，实施于 `522c28ab`，已验收。

- **交付。** `PatchouliSystem.local_bus` 返回运行时已有的局部总线。`PatchouliSystem(clock=...)` 经运行时与 `MemoryLibrary.add_topics(clock=...)` 只交给 `TopicStore`，缺省用系统时间。Lab 的 `replay/sample.py` 转换旧样本，`replay/experiment.py` 管理实验目录、清单、实验时钟与 `running`，`replay/topics.py` 提供 `import_turns` 与 `import / read`，入口是 `scripts/replay/topics.py`。
- **与示例的差异。** `running` 本阶段只接收时钟，模型服务与解析随第三阶段加入。跨话题的交付顺序取候选做法：话题内保持导出顺序，话题之间按接收时刻归并，同一时刻样本中靠前的话题先交。转换另外拒绝重复的来源话题和交付轮次中重复的 `turn_id`，否则同题内的重复一轮会以首次回执静默合并。`read` 不给 `--last` 时读到末位表中的末位，`--first` 缺省为 1。实验归属在首次导入时生成为 `replay` 用户下的 `replay-<uuid4>`。
- **测试的跟随。** 感知集成用例原先替换 `TopicStore` 注入测试时钟，`add_topics` 显式传入时钟后改为装配时传入。各测试改用 `local_bus` 取局部总线。
- **验证。** 用 A 两轮（0、3,600 秒）、B 一轮（300 秒）、一个空话题和一个不完整话题的小样本，经命令导入临时目录。第二个回执后中断，清单未完成。从头重交时 a1、b1 沿用首次的话题、位置与接收时刻，`appended` 为假，a2 落在 A 的第 2 位。完成后清单记下两题对应与最大接收时刻 3,600，重复导入被拒，另开实例按来源话题读回原文。转换、续导来源不符、非空目录、内容冲突、两个实验目录互不串库、清单未完成、来源话题缺失与话题目录缺失由 Lab 单元与集成用例覆盖。装配传入的时钟决定建题与首次接收时刻，由话题集成用例覆盖。
- **回退。** 撤下本阶段恢复原装配入口，测试改回取运行时的局部总线和替换 `TopicStore` 注入时钟，删除 Lab 回放包与入口。话题库文件格式不变，实验目录与清单可以直接删除。

### 第二阶段　无模型预览划分

起始于第一阶段的验收，实施于 `758413bc`，已验收。

- **交付。** `scripts/replay/short_term.py plan` 由 `replay/short_term.py` 实现。`observe_and_plan` 按第 4 节的代码取一次末位表，构造 `TimelineObservation`，请求一次 `PERCEPTION_PLAN_PROGRESS_TASKS`。预览装配话题库、感知和临时目录里的空进展库，不装配写作，也不请求周期检查。临时库在停机后随目录删除。观测时刻缺省取清单的最大接收时刻，`--at` 不得更早。阈值取生产配置（不含个人覆盖）的感知段，`--after-seconds / --after-tokens` 替换后按 `PerceptionConfig` 校验。生产感知与短期没有改动。
- **与示例的差异。** 输出先列一行观测（时刻、阈值与末位表），再按清单的来源话题顺序每题一行，`status` 分为 `planned / no_result / disabled / missing`。补读区间取结束段与残余合起来的首末轮，二者恰好覆盖这次读到的整轮。`no_result` 在空库预览中不会出现，留给第三阶段的 `--run`。两条命令共用的输出与失败报告移到 `replay/cli.py`，实验目录的装配合并为 `Experiment.config(progress_db=, perception=)`。
- **验证。** 用第 4 节的 A（0、300、3,600 秒）和 B（300 秒），按停顿阈值 1,800 秒经命令预览。缺省时刻 3,600 与第 5,400 秒都是 A 读 1～3、1～2 结束、残余 3。第 5,401 秒 1～2 与 3 先后结束。B 三次都是第 1 轮因停顿结束。记录话题库的读取，每次实际只读 A 1～3 与 B 1～1。同一时刻再预览结果相同，实验目录没有新文件，临时库没有残留。停用、缺失与读取失败分别输出 `disabled`、`missing` 行与 `storage.read_failed`。状态分类、补读区间、未写积量与观测时刻由 Lab 单元用例覆盖，三个时刻、重复预览、三种异常与生产阈值由 Lab 集成用例覆盖。
- **回退。** 撤下本阶段删除 `plan` 命令与 `replay/cli.py`，`topics.py` 恢复自带的输出与 `topics_config`。导入的实验目录与清单不受影响。

### 第三阶段　写成进展，续跑并按编号回查

起始于第二阶段的验收，等待 owner 验收。

- **交付。** 任务契约新增 `progress_tasks(belong_to, topic_id, plan)`，生产 `scan` 只替换构造任务元组的一行，Lab 的 `write` 共用它。局部路由 `SHORT_TERM_LIST_ENTRIES` 经 `ShortTermFamiliar.list_entries` 调用短期库已有的区间读取，随短期库挂卸。Lab 的 `write / show` 与 `plan --run` 在 `replay/short_term.py`。`running` 按第 2 节接收模型服务与解析，`Experiment.config` 可以不开话题库，也可以开启单条写作。
- **运行条件。** 新运行先用解析回调解析一次模型，把数据集、代码版本、观测时刻、阈值、语言、模型选择、解析出的非敏感参数与写作时限写进 `run.json`，然后开馆。交给 Patchouli 的解析只返回这一次的结果。再次运行沿用记录，命令给出的时刻、阈值或模型与记录不同，或同一模型解析出的参数改变时拒绝，不开始任何一项。代码版本只记录、不核对，每行尝试记录另带当时的代码版本。停止线不记录，可以提高。语言在运行期间按记录设置，结束后恢复。
- **与示例的差异。** `write` 先输出与 `plan` 相同的观测与划分，再每次尝试一行，最后一行是累计用量与是否到了停止线。尝试记录另带来源话题与代码版本；没有报告用量时 `total_tokens` 为空，计作 0。`show` 不带原文时只开进展库，带原文时把读回的整轮放进条目的 `source`；编号没有命中时不输出。`plan --run` 不接收模型参数。
- **验证。** 用替身模型经命令重现第 6 节：首次 A 的 1～2 写成、第 3 轮得到空白正文（`JSONParseError`）、B 写成，三次各 7 个 token，共 21。`plan --run` 沿用第 5,401 秒，A 只补读第 3 轮，B 无结果。以 21 为停止线没有调用，提高到 28 只补写 A 的第 3 轮。改 `--at` 或同一模型解析出不同温度时拒绝。换模型另开运行从空库写成。移走话题目录后两次运行都能按编号读回正文，放回后 `--with-source` 读回第 3 轮并核对两端。编号未命中无输出，运行不存在报告缺库，伪造的条目报告来源不符，已写越界时规划与写作都以 `progress_timeline_mismatch` 失败。与真实周期加工对照，两座空进展库按题得到相同的模型消息、参数、正文与来源。这些行为由 Lab 集成用例覆盖，宿主接续回归照常通过。
- **回退。** 撤下本阶段删除 `write / show`、`plan --run` 与条目读取路由，生产 `scan` 恢复自行组装任务，保留空库预览。运行目录可以直接删除，日常库格式不变。

## 阻塞问题

没有。
