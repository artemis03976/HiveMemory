---
title: Runtime Mechanisms — Bus, Scheduler and Work Queue
status: current
owner: components
scope: global-bus-maintenance-scheduler-work-queue-serial-gate-and-cancellation
code_paths:
  - src/hivememory/components/bus/
  - src/hivememory/components/scheduler/
  - src/hivememory/components/work_queue/
  - src/hivememory/components/events/operations.py
  - src/hivememory/components/serial_gate.py
  - src/hivememory/components/cancellation.py
related_contracts:
  - docs/contracts/routes-and-events.md
  - docs/contracts/error-model.md
  - docs/architecture/boundaries.md
related_docs:
  - docs/components/README.md
  - docs/system/composition.md
  - docs/system/import-bus.md
  - docs/workspace/README.md
  - docs/patchouli/generation.md
  - docs/governance/reliability/durability-and-recovery.md
  - docs/archive/plans/v0.6.1-local-work-queue-runtime.md
last_reviewed: 2026-12-31
---

# 运行时机制：总线、调度器与 Work Queue

共享运行时设施解决的是“如何让多个所有者交接”，不是“把所有行为放进一个中央控制器”。它们的机制实现位于 `components` 包（依赖层级在各子系统之下，只依赖 core）。GlobalSystemBus 负责跨子系统 public route，GlobalMaintenanceScheduler 负责系统级维护 tick，RuntimeEventSink 负责观测旁路（语义见[运行时事件与可观测性](./observability.md)），它们的实例由 System 组合根创建并管理启停；工作队列让持有者把已接纳的进程内工作交给自己的消费者，实例由持有者创建。前台 chat 用例的阶段与停止控制不属于本包，见第 4 节。

这些组件共享进程和 event loop，但不共享业务状态。把它们混成一个大总线会让观测、维护和业务 RPC 互相影响，也会让任何订阅者都看起来像新的状态所有者。公开操作的 route 参数可以携带不可变的 `IdentityScope`，由资源 owner 在入口拆为归属与发起者；交互记录与后台 payload 只保存这些独立字段。GlobalSystemBus、scheduler、registry 和 EventBus 本身仍是进程级共享底座，工作队列按工作的种类建立，它们都不按 Workspace 建立命名域。

## 1. GlobalSystemBus

`GlobalSystemBus` 继承纯异步 `AsyncSystemBus`，由 `HiveMemorySystem` 唯一持有，跨子系统只注册公开能力。

### RPC

route 的名称与签名由提供方 `contracts` 一起声明；`core/contracts/route.py` 只提供依赖中立的 `Route[P, R]` 与 `@route(name)`。`Route` 是 `str` 子类，运行时与原字符串相等、可哈希，注册表、日志和路由列表继续使用字符串语义。装饰器把异步签名声明替换为路由对象，不保存声明函数，也不执行其函数体。

```python
def register[**P, R](route: Route[P, R], handler: Callable[P, Awaitable[R]]) -> None: ...
async def request[**P, R](route: Route[P, R], *args: P.args, **kwargs: P.kwargs) -> R: ...
```

mypy 在注册处检查 handler，在调用处检查参数名称、数量、类型和返回类型。异构绑定表通过 `RouteBinding.of(route, handler)` 逐项检查，之后才擦除类型保存；总线只在取回 handler 的结果时恢复返回类型。返回类型参数保持不变，避免把不匹配的 handler 返回类型扩宽为共同父类后放行。Patchouli 的同步查询在本地绑定处适配为异步 handler，保留直接调用接口。

- `register(route, handler)`：一个 route 对应一个 handler，重复注册覆盖并记录 warning；
- `unregister(route)`：移除 handler，不存在时 no-op；
- `request(route, *args, **kwargs)`：调用并等待结果，未注册 route 抛 `KeyError`；调用 handler 前先做参数检查，不符时抛 `RouteArgumentError`（`TypeError` 的子类）；
- `list_unresolved_routes()`：列出 handler 类型标注无法在运行时解析、只按签名检查参数的 route；
- 当前实现兼容 awaitable 和立即返回值，但新 handler 应保持 async 形态。

### 参数检查

总线以 `handler(*args, **kwargs)` 直接调用。类型化 route 负责静态约束；动态调用或未参与 mypy 的测试替身仍可能传错参数，尤其是按位置把 `IdentityScope` 当作 `WorkspaceIdentity`。运行时检查器（`components/bus/arguments.py`）在 `register` 时解析一次 handler 的签名与类型标注，在每次 `request` 时：

- 按签名绑定参数，名称或数量不符时以 `RouteArgumentError` 拒绝，错误信息带 route 名；
- 对标注为具体类的参数做 `isinstance` 检查，包括 `X | None` 与类的联合；`float` 按数值塔接受 `int`；泛型只检查容器本身，例如 `list[X]` 只检查 `list`。

检查只校验、不转换：参数原样交给 handler，不复制容器，也不把字典转换成模型。`Any`、TypeVar、Protocol、`Literal` 与 `Callable` 等无法用 `isinstance` 表达的标注不做类型检查；mock、`functools.partial` 等非函数 handler 原样放行。标注引用了只在 `TYPE_CHECKING` 下导入的名称时，注册照常完成并记录 warning，该 route 降级为只检查签名，并出现在 `list_unresolved_routes()` 中；handler 模块应在运行时导入参数标注用到的类型。

检查对所有 `AsyncSystemBus` 子类生效，包括各子系统的本地总线。静态 API 的 `register` / `request` 只接受类型化 route；运行时仍兼容按字符串注册和调用的测试替身，且按替身 handler 的签名检查。检查不注入 route 声明中的默认值，实际默认值仍由 handler 决定。Pub/Sub 的订阅者不做参数检查。

CI 的 typecheck job 使用锁定版本的 uv 与 setup action，以 `uv sync --frozen --extra dev` 安装 `uv.lock` 中的依赖，再运行 `uv run --no-sync mypy --warn-unused-ignores src scripts/typecheck_bus_routes.py`。mypy 只覆盖源码与专用类型回归样例，不覆盖测试套件。样例中的误用以精确错误码标记；若某种误用不再报错，`unused-ignore` 使门禁失败；正例用 `assert_type` 验证推断结果。相关运行时验证见 `tests/unit/components/bus/test_typed_routes.py`。

### Pub/Sub

- 一个事件可以有多个 async subscriber；
- 无订阅者时静默 no-op；
- 单个 subscriber 异常被记录并隔离，不传播给 publisher；
- `unsubscribe` 只移除指定 callback。

RPC 用于需要确定交接结果的检索、话题准备、交互提交和管理操作；Pub/Sub 只用于通知。总线不提供持久化、跨进程传输、自动重试、版本协商或 exactly-once。

Workspace 不会改变 route 的全局注册语义。身份声明经认证得到工作 actor，授权点在每次操作时组装 scope，再作为公开 route 参数传递；总线只负责交接，不解析、缓存或授权 Workspace。

## 2. GlobalMaintenanceScheduler

`GlobalMaintenanceScheduler` 继承纯 `asyncio` 的 `AsyncMaintenanceScheduler`。它由 System 装配，运行在当前主 event loop，不创建线程或隐藏 event loop。

统一调度来自一次具体的运行时教训：旧链路曾由线程式 `BackgroundScheduler` 触发，再经 SystemBus 调用 `asyncio.run()` / `create_task()`。任务可能被挂到临时 event loop，而 `asyncio.run()` 返回时该 loop 随即关闭，后台协程的完成、异常和 shutdown 都失去可靠所有者。当前方案统一的是运行时钟、event loop 与启停生命周期，不是把 Patchouli 的话题扫描、gardening 或 GC 合并成同一种业务语义。

因此 scheduler 由 System 持有并提供基础设施，Patchouli 等业务所有者只注册 callback。旧设计中“由 Patchouli 持有系统调度器”的阶段性安排已经被纠正：Patchouli 拥有维护行为，System 拥有全局调度生命周期。

每个任务由 `MaintenanceTaskSpec` 描述：

```text
owner + name       -> 全局 task_key
interval_seconds   -> 下一次 tick 间隔
enabled            -> 是否调度
non_reentrant      -> 是否禁止重入
skip_if_running    -> 运行中是否跳过本轮
jitter_seconds     -> 可选启动抖动
```

当前任务状态包含 next run、开始/结束时间、运行次数、失败次数、跳过次数、最近错误和当前 asyncio task。任务 callback 必须是 async；scheduler 只负责到点触发和生命周期，不理解 perception、gardening 或 GC 的业务规则。

### 2.1 调度与重入

调度器每个 tick 检查已注册任务。默认非重入；上一轮尚未结束且 `skip_if_running` 时，本轮增加 `skip_count` 并推迟下一次执行，不积压无限任务。注册相同 `task_key` 会覆盖旧 callback 并记录 warning，因此 owner/name 必须由业务所有者稳定命名。

当前 System 通过同一调度器承载：

- Patchouli 注册的维护任务（话题扫描 `perception_scan`（写进展记录与沉淀）、memory gardening 与 model idle unload）；
- 其他已经实现的 subsystem maintenance callbacks。

System 自身不注册维护任务：Import Bus 一次请求导入一轮完整记录，不在服务端累积待封口的轮次，因此没有需要定时冲刷的缓冲。

这是一套运行时底座，不代表所有维护业务已经统一成一个算法。

### 2.2 运行结果与事件

callback 以返回值表明这一周期是否做了事。返回假值（None 或空容器）表示没有做事，调度器只更新运行次数与结束时间，不发事件；其余返回值随 `maintenance.task.completed` 的 `data.result` 发出；抛出异常时发出 `maintenance.task.failed` 并记录带堆栈的日志。被跳过的周期不发事件，调度器也不发开始事件。

理由是高频任务的空转：话题空闲扫描默认每 30 秒、模型卸载检查默认每 60 秒运行一次，绝大多数周期什么也不做；如果每次都发事件，进程内的事件缓冲会被心跳占满，真正的状态转换很快被挤出。Patchouli 的三个任务据此返回本周期的结果：话题扫描返回结算的话题 ID，模型卸载检查返回卸载的模型名，生命周期整理返回归档数与耗时（默认每天一次，总会发出）。

### 2.3 启停与 drain

`start()` 必须在运行中的 event loop 内调用，重复启动只记录 warning。`stop()` 先停止调度 loop，再在 shutdown wait 窗口内等待正在运行的 task；超时后取消 loop 和仍未结束的任务。scheduler 的 stop 只负责调度资源，不负责撤销任务已经产生的业务副作用。

## 3. 进程内工作队列

[`WorkQueue`](../../src/hivememory/components/work_queue/queue.py) 让持有它的一方把已经接纳的进程内工作交给自己的消费者。本节回答：工作怎样排队，谁在什么时候能取到哪一项，出错、撤下或停机时这一项留在哪里，以及哪些决定不归队列。它取代了 v0.6.1 落地的 Local Work Queue Runtime（多 lane、编解码、工作记录与存储端口），旧设计见[归档计划](../archive/plans/v0.6.1-local-work-queue-runtime.md)。目前的使用方是 Patchouli 的进展生成控制器：每次开馆一份队列，按话题整批接纳感知交出的任务，由一个消费者逐项写成进展，失败后按自己的规则选择延迟重试或暂停这个话题（[记忆生成](../patchouli/generation.md)）。

### 3.1 要解决的问题

记忆加工有两种在后台逐项执行的工作，它们对顺序的要求不同。进展写作要求同一话题的各段依次写成：前一段没写成，后一段不能越过，否则后一段读不到刚写成的进展；不同话题互不等待。正式记忆的沉淀同样要求同一话题按序执行，但前一次沉淀还没完成时，后一次也要能排进来；主动写入与更新即使属于这个话题，也可以和沉淀并行。

两种用法能共用一个队列，是因为队列只做调度：还占多少容量，哪一项现在可取，何时再试。是否接纳一批，哪些工作必须先后执行，启动几个消费者，失败后重试还是暂停，以及取消与结算，都由持有队列的一方决定。队列不注册处理者，不创建执行任务，不保存执行结果，也不按 Workspace 分区：持有者用资源归属与话题组成键，队列只比较两个键是否相同。

### 3.2 一个例子

话题 A 有两段要写，A1 在前、A2 在后；话题 B 有一段 B1。A1 与 A2 以 A 为键整批提交，B1 以 B 为键提交。

- 只有一个消费者时，依次取到 A1、B1、A2：A1 交还后，A 排到 B 之后。
- 有两个消费者时，它们同时取到 A1 与 B1。A2 要等 A1 交还，在此之前不占用任何消费者。
- A1 的写作遇到确认没有生效的短暂故障，消费者选择 30 秒后重试。A1 留在 A 的队首，B1 照常交付；到期后，等待中的消费者自动取得 A1，这是它的第二次领取。
- A1 说不清是否已经写成，消费者暂停 A。A2 不再可取，B 照常轮转，直到队列关闭。

### 3.3 基本概念

- **项**：提交的一个值。值在提交时已经稳定，队列原样交给消费者，不复制，也不编码。
- **键**：说明哪些项有先后关系。同键各项按提交顺序排成一列，不同键互不等待。不给键的单项自成一列。
- **领取与交还**：消费者取得一项可执行的工作，处理完离开领取范围即交还。这一项在交还之前一直留在队首，交还时决定它的去向。
- **在途**：一个键还有没移除的项，包括已领取、延迟与暂停的项。容量与等空都按在途的项计。
- **队尾**：一个键最后提交、还没移除的一项，可能正被领取、延迟或暂停。

### 3.4 提交

一批工作整批排到一个键的队尾，要么全部接纳，要么一项也不接纳：队列已经关闭，或剩余容量放不下整批时，以明确的错误拒绝，不留下半批或占位。空批同样拒绝，因为空列会让这个键一直在途，又没有首项可取。不设容量时没有上限，免得历史导入的一大批永远放不进去。

这个键已有在途的项时，提交照样追加，排在它们后面。队列不判断前后两批是否重复或相接，这由持有者保证：进展的接纳方只收周期检查按已安排位置交来的批次，所以前一批还在写时新的一批可以直接排上。把“在途就拒绝”做进队列，前项没写完时后来结束的段就无法接纳。

持有者可以读取一个键的队尾，据此回答这个键已经排到哪里；进展的控制器取队尾任务的末轮作为已安排位置。读取队尾只看不改，没有项的键没有队尾。

提交、读取队尾、撤下、交还与关闭都是同步的。同一事件循环内，检查、登记与唤醒之间不让出事件循环，持有者读取队尾与提交之间不会有别的提交插进来。

### 3.5 领取与交还

领取时按键轮流查看各列的首项：已领取、已暂停或重试时刻未到的首项跳过，同键后项不会越过它。取到的项记下这是第几次领取，从 1 开始。没有可取的项时，领取者等待新的提交、交还、撤下或最近一次重试到期，不为每个延迟项另起协程。交还之后，这个键排到轮转的末尾，一个键接连有工作也不会挡住其他键。

一次领取只有三种去向：

| 消费者的选择 | 结果 |
|:---|:---|
| 什么都不选，正常交还 | 移除这一项。队列不据此判断业务成功：已经处理完的失败也正常交还 |
| 延迟重试 | 保留原项，到指定的单调时刻之后才能再次领取，同键后项继续等它 |
| 暂停 | 保留原项，这个键不再交付，直到这一项被撤下或队列关闭；其他键照常轮转 |

异常（包括取消）逃出领取范围时按暂停处理，异常照常传出。消费者没有正常交还，就说不清这一项是否已经生效；放行后项，A2 就可能越过一个不知道有没有写成的 A1。

### 3.6 撤下与等空

撤下按值查找首个相等且尚未领取的项，延迟与暂停的项也能撤下。撤下即移除并让出容量，之后不会再交付；撤下的若是首项，同键后项随即可取，所以撤下也会唤醒等待的领取者。已领取的项撤不下，仍由领取它的消费者交还。撤下失败只说明没有撤下，不说明工作是否完成。按值查找要求调用方能把要撤的项与其他项区分开，例如传入唯一的任务标识。

等空一直等到队内没有在途的项。它不停止接纳；暂停的项在关闭之前一直占位，所以有暂停项时等空不会结束。取消一次等空不影响队内的工作。

### 3.7 关闭

关闭拒绝新的提交，停止领取，丢弃全部未领取的项（包括延迟与暂停的项），并唤醒空等的领取者，它们得到“没有工作”。已领取的项照常交还，交还时直接移除，不再延迟或暂停。重复关闭没有额外效果。关闭之后，等空仍会等已领取的项交还。

停机时先等空还是直接关闭，看持有者会不会留下暂停的项：会留下时等空不会结束，只能直接关闭，未领取的工作随之丢弃；不会留下时可以先等空，让已接纳的工作全部交还，再关闭。队列构造之后即可使用，没有启动步骤；重新开始使用新的队列。

### 3.8 必须守住的规则

- 检查、登记与唤醒之间不让出事件循环；拒绝时不留下半批。
- 已领取的项留在队首，交还之前同键后项不可取；异常逃出领取范围时按暂停处理，不放行后项。
- 容量与等空按在途的项计，已领取、延迟与暂停的项都占位。
- 队列只保存调度状态：不保存执行结果，不创建执行任务，也不导入 Patchouli 或其他子系统。执行结局与任务登记由持有者只保存一份。
- 键只用于比较，不作授权或分区的依据；`workspace_id` 等观测标签不作键。

[队列测试](../../tests/unit/components/work_queue/test_queue.py)覆盖这些规则；任何一条被破坏，对应的用例都会失败。

### 3.9 已知限制

- 只承诺单进程、单事件循环内的交接，不持久化：进程退出后在途的工作全部丢失。需要跨重启的工作由登记它的一方保存，见[持久化治理](../governance/reliability/durability-and-recovery.md)。
- 撤下按值逐项查找，代价随在途项数增长；值相等的几项只撤下第一项。
- 队列不提供“是否已经关闭”的查询，也不发布运行时事件。

### 3.10 参考

| 概念 | 代码 |
|:---|:---|
| 队列 | `WorkQueue[T]`，构造参数 `capacity`（缺省不设上限）与可注入的单调时钟 `clock` |
| 提交 | `submit(item, key=None)`、`submit_many(items, key)`；拒绝为 `WorkQueueCapacityError`、`WorkQueueClosedError`，空批为 `ValueError` |
| 读取队尾 | `peek_last(key)`，这个键没有项时为 `None` |
| 领取与交还 | `async with queue.take() as work`；`work.item`、`work.attempt`、`work.retry_after(seconds)`、`work.hold()`；队列关闭时 `work` 为 `None` |
| 撤下、等空与关闭 | `withdraw(item)`、`join()`、`close()` |

### 3.11 Workspace 与共享运行时

`WorkspaceAssetStore` 不属于工作队列；它是 workspace 的进程级唯一 working set（`workspace.assets`），由 System 装配。`WorkspaceAssetRef` 只在当前 Store 生命周期内可反查，带有 asset binding 的 settlement/generation payload 通过 `belong_to` 和 ref 遵守窄化 Asset port 交接约定。System 在 Scheduler、Import Bus、Alice、Patchouli 和 Gateway 完成停止后，最后清空 AssetStore；该 Store 不调用 Patchouli 的等待控制器。写入意图登记、引用读取和主/子帧使用的 Profile 派生缓存均属于 workspace；组合根在 Patchouli drain 后关闭 `WorkspaceReadView`、撤销结算/失效订阅并清空派生缓存。Alice 不持有资源读取缓存。这些资源状态都不属于工作队列。

同理，`RuntimeEvent.workspace_id` 只是可选观测标签，不参与 EventBus 路由、订阅、sequence、授权、幂等键或缓存分组。

## 4. 前台运行控制不属于本包

chat run 的阶段、停止原因与可中断阶段 task 由 workspace 任务进程编排的 `ProcessTable`（`workspace/process/table.py`）持有，它是用例级控制状态，不是通用运行时机制。其结构、取消传播与不承诺的范围统一维护在[任务进程](../workspace/task-process.md)。本包只提供它所依赖的通用机制：总线 RPC、取消收尾辅助（第 7 节），以及观测旁路。

## 5. KeyedSerialGate

[`KeyedSerialGate`](../../src/hivememory/components/serial_gate.py) 是按可哈希 key 串行化异步操作的公共机制。`hold(key)` 负责互斥、取消/异常退出时释放和最后一人离开后的条目回收；`active_keys()` 返回当前持有者或等待者涉及的 key 快照，供调用方执行自己的收尾流程。它不保存幂等结果或业务状态。

实例由需要协调的服务在初始化时创建并复用，key 的构造和持锁范围由业务所有者决定。附件上传应用服务使用 `(WorkspaceIdentity, client_operation_id)`，Import Bus 使用 `ImportConversationKey`（认证通过的 user 与 Agent、外部来源与外部会话标识）；两者持有独立实例，同一 key 在不同实例之间也不会互斥。公共实现只在同一 event loop 内使用，不支持同 key 重入或跨线程协调；登记、回收与快照读取不含 `await`，不另加线程锁。

`active_keys()` 只是调用时的快照，不会阻止后续操作进入。停止接纳和 shutdown 顺序继续由调用方负责，不能把空快照当作系统已经停止的证明。Import Bus 的关闭不依赖该快照：它先标记停止接收，门外等待的请求取得门后即以可重试错误拒绝，再按自己的在途计数等待每个会话正在处理的那一个导入结束。

## 6. RuntimeOperationObserver

`RuntimeOperationObserver` 为一个具体 subsystem operation 发布 `started/completed/failed` 三类 RuntimeEvent，并记录耗时、状态和摘要。它只封装观测，不驱动业务流程、重试或 fallback。

因此业务代码应先决定结果，再让 observer 记录结果；不能通过“是否成功 emit completed”来决定事务是否提交，也不能让 observer 捕获异常后替调用方吞掉原异常。

## 7. 取消收尾辅助

[`cancellation.py`](../../src/hivememory/components/cancellation.py) 提供 `join_shielded(task)`：等待任务完成，期间屏蔽调用方的取消（可以反复收到），任务结束后再传播取消；调用方被取消时取走任务的异常，任务的错误由任务自身记录；任务自己被取消时立即传播。它区分任务自己的取消与调用方在等待期间收到的取消，且不留下无人等待的后台任务。任务进程等待交互提交、写入等待进程这一轮的话题确定、actor API 等待写入意图派发时使用，使调用方取消不中断已经开始的提交或话题建立。

## 8. 调度、队列与总线的边界

```text
应用服务（chat 编排 / Import Bus / 能力层） -> GlobalSystemBus RPC -> subsystem owner
Subsystem maintenance task -> GlobalMaintenanceScheduler callback
Accepted local work -> 持有者的 WorkQueue -> 持有者的消费者
Any operation -> RuntimeEventSink (best-effort observation)
Chat cancel -> ProcessTable（任务进程表，workspace.process，不属于本包） -> current phase task
```

禁止：

- 在 local bus 或 GlobalSystemBus 上模拟 scheduler；
- 用 scheduler、Pub/Sub 或 RuntimeEvent 代替需要顺序、容量与交还语义的工作队列；
- 在业务组件内创建 BackgroundScheduler、额外 event loop 或 `asyncio.run()` 回跳主链；
- 用 Pub/Sub 替代需要确定结果的 RPC；
- 用 RuntimeEvent 触发业务重试或交互提交；
- 让 scheduler 直接修改 Patchouli、Gateway 或 Alice 的内部状态。

## 9. 设计矛盾检查

评审新 runtime 组件时，检查：

1. 它是在连接已有所有者，还是悄悄建立了第二个权威状态？
2. 任务是否可以用一次 async callback 表达，还是正在把业务 DAG 塞进 scheduler？
3. 任务超时、取消或 sink 失败时，谁对业务终态负责？
4. 这个通知是否真的不需要返回值？如果需要，为什么不是 RPC？
5. 重入策略是跳过、合并还是排队，是否与任务的实际幂等性一致？
6. stop 是否仅停止调度，还是误承诺可以回滚已执行的业务副作用？
7. 队列是否只保存调度状态，执行结局与任务登记是否只在持有者一处，而不是队列、controller 与事件各自维护一份？

## 10. 验证入口

- `tests/unit/components/bus/test_async_bus.py`
- `tests/unit/components/bus/test_route_arguments.py`
- `tests/integration/patchouli/test_bus_route_arguments.py`
- `tests/unit/components/scheduler/test_async_scheduler.py`
- `tests/unit/components/work_queue/test_queue.py`
- `tests/unit/components/events/test_operations.py`
- `tests/unit/components/test_serial_gate.py`
- `tests/unit/components/test_cancellation.py`
- `tests/unit/workspace/process/test_chat_run_control_contract.py`
