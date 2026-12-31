---
title: Lab 话题原文导入与短期记忆回放
status: draft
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
last_reviewed: 2026-12-31
---

# Lab 话题原文导入与短期记忆回放

把同一批已有归属的交互导入一次，先看哪些轮次会写成一条进展，再换两种模型分别写。第二天关掉模型和感知，仍能按编号查看两次写出的正文，回到各自依据的原文。**导入、规划、写作与回查分别可用。**

本稿以重建线 `009d9294`（#314）为基线。旧 Lab 分支曾验收独立实例的时钟、局部总线访问和导入回查，撤销后这些改动没有留在重建线。沿用当时确定的实验边界，已定的观测方式见[第 4 节](#4-观测与独立规划)。其余新增接口、命令和代码为候选。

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

拟恢复的命令如下。`scripts/replay/` 下的脚本只转交给 `src/hivememory_lab/replay/`。`A` 是样本中的话题标识，`other` 代表清单中的另一个模型。只有 `write` 涉及模型调用。

```powershell
$root = ".hivememory/lab/replay/demo"
python scripts/replay/topics.py import --dir $root --source topics.jsonl
python scripts/replay/topics.py read --dir $root --topic A --first 1 --last 2
python scripts/replay/short_term.py plan --dir $root
python scripts/replay/short_term.py write --dir $root --run baseline --stop-tokens 100000
python scripts/replay/short_term.py plan --dir $root --run baseline
python scripts/replay/short_term.py write --dir $root --run candidate --model other --stop-tokens 100000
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

[独立装配](../patchouli/README.md#配置决定装配哪些业务)已经支持这些组合。各命令都不传 `maintenance`，因此没有周期检查、进展控制器或队列。`plan` 的临时库随预览结束释放。`show` 不带原文时，即使话题目录不在，也能凭清单定位进展。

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
        report(receipt)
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

`run.json` 记录数据集、[代码版本](../../src/hivememory_lab/common.py)、观测时刻、阈值、语言、模型选择和写作时限。模型解析回调保留[实际模型与默认参数](../../src/hivememory/system/model_registry.py)中的非敏感字段，如模型名、温度、`top_p`、输出上限和推理强度，排除凭据。新运行从空进展库开始，续写前核对条件。允许提高停止线，改变输入或生成条件则另开运行。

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
        report_source(rows)
```

只看进展时不开话题库。`--with-source` 用条目的首末轮取材，核对首末交互标识和末事件序号。条目编号与原文轮次分开。编号未命中沿用库的空结果，缺库、路由未挂载或原文读取失败分别报告。Lab 不解析库文件，不持有 Store，不另存一份正文供下次加工。

## 6. 如何核对回放

**已在 `009d9294` 核对的行为。** 在临时话题库导入第 4 节的 A 和第 300 秒收到一轮的 B。按第 4 节代码自行构造观测，预览和逐项写作均未调用感知使魔的观测或推进方法。第 3,600、5,400、5,401 秒的预览与表中一致，两个话题的已写位置都保持为 0。

再用[感知集成测试](../../tests/integration/patchouli/test_perception.py)的模型替身，在两座独立进展库对照逐项请求与真实周期加工。两边观测时刻均为第 5,401 秒，逐项请求直接传入该时刻，周期加工由测试夹具固定取时。

| 逐项请求 | A 的划分 | B 的划分 | 写成位置（A，B） |
|---|---|---|---|
| 首次，令 A 的第二项失败 | 1～2、3 | 1 | 2，1 |
| 重开后续写 | 3 | 无 | 3，1 |
| 再次重开 | 无 | 无 | 3，1 |

A 的第 3 轮取材时已看到 1～2 的进展。与周期加工相比，三次成功写作的用户提示词相同，重开后条目序号、范围、正文和来源相同。本次由测试装配取得局部总线，读回使用短期库。Lab 命令、装配入口和短期条目读取路由仍待实现。

**恢复工具后要核对的差异。**

- 导入与回查。用可分发的小样本验证空组、不完整组和坏轮次。交错交付 A、B、A，中途重启并重交，核对映射、位置、首次接收时间与内容冲突。停机后局部路由撤下，目录可重开。
- 无模型预览。重放第 4 节的时刻，核对每次只取一份末位表，规划收到的时刻和末位与 Lab 的观测一致。记录实际读取区间、段与残余。确认预览不建正式运行、不写进展。停用和已有运行的进度越界要可辨认。
- 写作与续跑。经 `write` 重现上表。验证解析失败仍记录已报告的用量，提高停止线续跑不漏算。换模型另开运行，再关闭模型和感知分别读回两份正文，按需回查原文。
- 与生产对照。用[模型替身](../../tests/helpers/llm.py)按材料给出回复。按来源话题配对，逐项比较范围、次数、模型消息、非敏感参数和写成的条目。不同话题之间的先后和实际写成时刻可以不同。生产侧用 `SHORT_TERM_LAST_POSITIONS` 限时等待写成，接纳批数和停机都不能证明写成。

## 阻塞问题

没有。
