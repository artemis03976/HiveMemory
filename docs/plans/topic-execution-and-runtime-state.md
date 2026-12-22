---
title: 话题系统的业务执行与运行状态分离
status: active
owner: patchouli
scope: topic-execution-and-runtime-state
depends_on: []
updates:
  - docs/patchouli/README.md
  - docs/help/topic-timeline-replay.md
  - docs/architecture/overview.md
  - docs/architecture/short-term-memory.md
  - docs/components/observability.md
code_paths:
  - src/hivememory/patchouli/runtime/core.py
  - src/hivememory/patchouli/services/topics.py
  - src/hivememory/patchouli/topics/runtime.py
  - src/hivememory/memory_library/topics/stores.py
  - src/hivememory_lab/replay/topics.py
last_reviewed: 2026-12-21
---

# 话题系统的业务执行与运行状态分离

## 1. 同一轮写回，为什么话题池会不同

[运行时回放](../help/topic-timeline-replay.md#3-运行时回放)在两个独立的库里各建立 A 到 F 六个空话题，池容量为五。两组都依次访问 B 到 F，然后把同一轮 I 交给 A。写回前，只有第一组提前为 I 确认过 A。

| 观察点 | 轮内已确认 | 写回时首次确认 |
|:---|:---|:---|
| F 确认后查询 I | A，虽然 A 已被换出 | 未知 |
| 写回 I，按最久到最近访问列池 | B、C、D、E、F | C、D、E、F、A |
| 原样重交 I | A 仍只有第 1 轮，首次接收时间和池顺序不变 | 同左 |

[Lab 回放](../../tests/integration/hivememory_lab/replay/test_topics.py)已经能观察到这个差别。困难在于，维护者想核对“什么时候算访问”，需要从[话题使魔](../../src/hivememory/patchouli/services/topics.py)跟到 `TopicState`。后者同时持有库和建库入口、保存待写回归属与池成员、决定怎么确认和接收。连命名写回也要通过 `state.store` 取库。直接把这些方法搬进运行时，业务判断依然分散。

## 2. 谁决定行为，谁维护状态

沿用 [Patchouli 的最小架构与组件职责](../ideas/patchouli-minimal-architecture.md)。维护者要改变“什么算访问”时，只看使魔的业务判断就能找到答案。要改变“访问后如何淘汰”时，只需查看运行时维护池的逻辑。

- **TopicFamiliar** 定义确认、接收和查询的完整操作，解释执行结果，决定建题事件和命名。业务上要合在一起做的动作，由使魔在同一个同步操作内排好顺序。
- **TopicRuntime** 管理专用线程、在途操作、命名任务与库的生命周期。按完整 Workspace 身份维护待写回登记和有序的池成员，负责池的恢复、访问与 LRU 换出。取消 `TopicState` 的独立业务职责。若保留按 Workspace 分组的私有数据，只含登记和池成员，不持有库或建库方法，也不作为线程交接的参数。
- **话题存储** 由 [TopicStores](../../src/hivememory/memory_library/topics/stores.py) 管理线上各 Workspace 的库，由 [TopicStore](../../src/hivememory/memory_library/topics/store.py) 保存事实、分配位置与首次接收时间、核对重交。运行时持有库管理对象，无须再为每个 Workspace 缓存一份库引用。

保留[六条局部路由及其类型](../../src/hivememory/patchouli/runtime/route_bindings.py)、公开请求和结果、[事件与错误语义](../patchouli/README.md#34-话题时间线上的交互归属与话题池)。只调整话题内部和必要的依赖注入，不重做 Core 模型、API 层、顶层装配或存储格式，不迁移旧数据，不改变路由选择、记忆加工与读取交付策略。

## 3. 一次交接内完成一个操作

### 3.1 确认与接收

使魔的异步入口把绑定好 Workspace 归属与业务输入的同步操作交给运行时，工作 actor 和 `IdentityScope` 留在授权边界。只有在话题线程执行这段操作时才能访问对应库、待写回登记和池。一次接收可以包含首次确认，直接复用同一段同步逻辑，不再交接一次，也不在中间等待其他任务。操作只交回结果，库和可变状态留在话题线程。

1. 按交互标识先查待写回登记，再查时间线。已有归属就沿用，即使新目标不同、原话题已换出，也不重新访问。读取故障照常报告。
2. 首次确认必须有目标。已有目标须存在。新开沿用由交互标识确定话题标识的规则，提前确认用给出的初始请求，直接接收取首条用户消息，缺失时为空。无库时只在首次新开时随首条建题记录建库。建库结果不明时，下次按已有目录核对，不能覆盖。
3. 首次确认成功后登记归属并访问一次，允许空话题。确认失败不登记、不改池。近期表写失败只告警，重开时保留仍存在的最近成员，数量以池容量为限。近期表读取失败从空池开始。待写回登记不落盘，换出不清除登记。
4. 接收继续调用时间线追加或核对重交。确认写成才清除登记，失败或结果不明时保留登记。同一标识内容不同仍报告冲突。重启后已写成的归属由时间线回答。

### 3.2 查询与命名

纯查询不建库、不刷新池。归属查询也能看到尚未写回的登记，增量查询只看已追加的交互。[概况和范围读取](../patchouli/README.md#35-读取话题概况增量与按位置回读)保留原有顺序、空库和错误语义。概况与游标在同一次线程操作中取得。多段原文或计量也只交接一次，任一段非法就整次失败。

确认与接收的结果由使魔在事件循环处理。实际建题才发 `topic.created`，实际新增且有写作者时才尝试命名。[Patchouli 装配](../../src/hivememory/patchouli/runtime/core.py)把共享写作者交给话题使魔。使魔定义命名工作，运行时按 Workspace 和话题去重并持有任务，不反向持有使魔。

命名先在线程上核对未命名、非空并取得原有标题、摘要和最初几轮材料，沿用现有取材上限。模型调用在话题线程外进行，不占线程名额。写回时再交给线程，按读到的标题与摘要核对，期间被修改或输出相同就放弃。失败不影响交互写成，后续新增可再试。保留 `topic.named` 的观测语义，换出不取消命名。

### 3.3 拒绝、取消与关闭

保留[有界交接与取消保护](../architecture/decisions/0002-unique-identities-and-minimal-concurrency.md)。满额或停止接收时立即拒绝外部交接。交出后调用方超时或离开只结束等待，线程操作结束才归还名额，确认和接收的结果仍有人处理。公开提交入口继续区分未交出与交出后未能确认写成。

关闭时先拒绝外部操作，等已接纳的确认和接收处理完结果。此后不再发起命名，取消并等待在途命名结束。命名停止前仍接纳其内部读写，沿用相同的名额限制。最后等已交出的存储操作完成，在原线程关闭库、释放目录锁并退出线程。

## 4. Lab 直接使用线上使魔

[回放工具](../../src/hivememory_lab/replay/topics.py)的 `runtime` 子命令单独装配一份话题运行时与使魔，沿用给定的池容量，不装配写作者，不启动后端或三层记忆。一次命令只启停一次，按文件顺序逐行等待结果。其他子命令继续直接操作单库。

差异留在开库处。运行时在话题线程上调用注入的开库工厂，线上仍使用按 Workspace 分库的 `TopicStores`。Lab 只在工具内适配给定的单库，直接打开 `--dir` 并核对指定归属，不能再拼一层目录、隐式建库或切换 Workspace。`runtime` 分派在原来统一开库之前，避免主线程先持锁或跨线程传递连接。正常结束、开库失败和中途报错均释放已取得的资源。

| 操作 | 共用入口与结果 |
|:---|:---|
| `determine`、`query` | 分别调用使魔的 `prepare_topic`、`topic_of_interaction`，未知归属输出 `null` |
| `receive` | 调用 `receive_interaction`，写成后在同一话题线程对同一库按标识 `lookup`，输出实际话题、位置和首次接收时间 |
| 每条操作后的 `pool` | 经使魔读取池概况，将最近优先的结果反转成原有的最久到最近顺序 |

不为 Lab 暴露私有状态或扩充提交结果。保留输入校验、逐行输出和首个错误处停止的行为。若写成后的回查失败，本行不输出成功，不撤回写入。报告行号和可取得的标识，错误不带原文，修正后可从头重交。

## 5. 分阶段实施与验收

### 第一阶段　回放与线上使用同一入口

先调整开库依赖和 Lab 的 `runtime` 路径，线上使魔内部仍用原有话题状态实现。此时 Lab 已经不再直接构造或访问 `TopicState`，下一阶段可用同一条命令对照改动前后的结果。

- [Lab 集成测试](../../tests/integration/hivememory_lab/replay/test_topics.py)在真实临时单库上跑第 1 节两组操作。核对逐行结果、池顺序、重交和失败行定位。出错退出后能立即重开原目录读到此前的记录，不能另建分库。
- [运行时测试](../../tests/unit/patchouli/topics/test_runtime.py)核对开库失败的释放与正常关闭。[话题访问链](../../tests/integration/patchouli/test_topic_access_chain.py)用线上装配核对不同 Workspace 隔离，未建库的查询不产生文件。

### 第二阶段　收回业务判断，分离运行状态

按第 2、3 节一起调整使魔、运行时、命名、装配及其调用方。移除对旧状态接口的依赖，保留第 1 阶段的命令和输出。自审时沿确认、接收与命名各走一遍，能直接指出使魔在哪里判断、运行时在哪里保证顺序、库在哪里核对重交。

- 将原状态测试 `test_state.py` 按判断归属迁入[使魔](../../tests/unit/patchouli/services/test_topics.py)和运行时的现有测试。使魔验证两种确认时机、目标变化、首次建题与追加结果不明后的重试、查询与事件。运行时验证池恢复与淘汰、满额拒绝、取消和关闭。用真实库验证落点，不读私有字典。
- [命名测试](../../tests/unit/patchouli/topics/test_naming.py)用可控写作者验证模型等待期间仍能读写、同一话题不会同时命名、过期结果不覆盖新值。[提交链路](../../src/hivememory/patchouli/application/interaction_submission_service.py)区分交接被拒与等待到期。已接纳的提交在调用方离开后仍写成并处理结果，原样重交不重复建题或命名，关闭后没有遗留任务或目录锁。

两阶段均保持线上服务与回放可用，磁盘格式不变。各阶段独立验证、提交并等待验收，按逆序撤销对应阶段的代码提交即可回退，保留已经写成的资料。

整份 PR 再跑第 1 节的回放与线上入口，核对各自重交前后的首次位置和时间，不比较两个独立库的绝对时刻。通过 [Import Bus 提交](../../tests/integration/system/test_import_bus_submission.py)、[话题历史阅读](../../tests/integration/workspace/test_topic_history_navigation.py)和[短期写作](../../tests/integration/patchouli/test_short_term_writing.py)验证现有消费者仍能提交和回读，跨层不重复下层用例矩阵。

收尾时按 `updates` 修订职责、代码入口和回放说明，核对观测事件来源，清理 Idea 中已解决的候选与失效链接，按 [Plans 规则](./README.md#离开本目录)处理计划、索引和路线图。

## 6. 实施与收尾记录

从 `0dbf319f` 开始实施，代码与开发线 `5bbea3f2` 相同。PR 快速集在起点有 9 项已知失败，都依赖任务进程的预检索，开发线不装配预检索。

### 第一阶段：回放与线上使用同一入口

已实现并验证，owner 已验收。

- **交付。** `TopicRuntime` 不再接收话题根目录与时钟，改为接收开库方法 `open_stores`，启动时在话题线程上调用一次。Patchouli 装配给出按 Workspace 分库的 `TopicStores`。运行时对话题库管理的要求写成 `TopicStoreManager` 协议（取库、首次建库、列出、关闭）。Lab 的 `runtime` 单独装配话题运行时与话题使魔，工具内的 `_GivenLibrary` 只打开 `--dir` 并核对归属。确认、查询与接收都调用使魔，接收写成后在话题线程上向同一份库按标识回查，话题池取自使魔的池概况。使魔、命名与 `TopicState` 的归属规则没有改动，其他子命令仍直接操作单库。
- **验证。** ruff、black、全量 mypy（含总线路由检查）通过。PR 快速集 3974 项通过，9 项失败与起点是同一批。改动前后用同一份脚本跑第 1 节两组时序、原样重跑、三种出错行、空输入、容量为 0、归属不符、输入缺失与目录缺失，去掉时间后输出、错误与退出状态完全相同。新增测试核对启动在打开途中被取消时库照样关闭、开库失败时话题线程退出、写成后回查失败的一行不输出成功且重交得到首次位置与时间、`runtime` 不建库也不另分目录、只读没有话题的 Workspace 不留下话题库。变异检查 7 处，各会让相应测试失败。e2e 未运行。
- **实施中确定的做法。** 启动失败或等待被取消时，关闭排在打开之后仍在话题线程上执行，因为开库方法现在可能已经占住目录。话题池容量的校验从 `TopicState` 移到运行时的构造，容量非法时 `runtime` 仍在读输入之前报告，不会误报成某一行出错。
- **中间状态与回退。** 线上服务与回放均可用，磁盘格式不变。`TopicState` 仍持有库与归属规则，留给第二阶段。撤销本阶段的提交即可回退，已经写成的资料不受影响。回放帮助与 Patchouli 文档仍描述上一个基线，按 `updates` 在收尾时修订。

### 第二阶段：收回业务判断，分离运行状态

已实现并验证，等待 owner 验收。

- **交付。** 删除 `TopicState`、`ReceivedInteraction` 与 `TopicNaming`。[话题使魔](../../src/hivememory/patchouli/services/topics.py)定义确认、接收、查询与命名的完整操作，写作者由 Patchouli 装配交给它。[话题运行时](../../src/hivememory/patchouli/topics/runtime.py)的 `run`、`run_detached` 与 `run_internal` 改为接收已经绑定 Workspace 与输入的同步操作，不再递交状态对象。待写回登记与话题池由运行时按 Workspace 维护，操作在话题线程上经 `stores`、`pending_topic`、`add_pending`、`remove_pending`、`recent_topic_ids`、`visit_topic` 使用它们。六条局部路由、公开请求与结果、事件、错误和磁盘格式没有改变，Lab 只随 `run` 的签名改了回查的一行。
- **沿三条路径自审。** 确认：使魔的 `_determine` 判断沿用、目标是否存在与是否建题，运行时的 `visit_topic` 负责淘汰与落盘。接收：使魔的 `_receive` 在同一次交接内确认、追加、移除登记，话题库的 `append` 核对重交。命名：使魔的 `_received` 决定是否开始，`_name_topic` 定义取材、调用模型与写回，运行时的 `start_naming` 去重并持有任务，话题库按读到的标题与摘要核对写回。
- **验证。** ruff、black、全量 mypy（含总线路由检查）通过。PR 快速集 3974 项通过，9 项失败与起点是同一批。第一阶段的回放对照用同一份脚本重跑，去掉时间与输出目录名后，输出、错误与退出状态和第一阶段之前完全相同。原状态测试按判断归属迁入使魔与运行时的测试。新增用例核对提交等待到期与交接被拒的区别、同一话题不同时命名、写出的名字与原值相同时不写、关闭还在等已接纳的接收时命名照常写回。变异检查 22 处，首轮 3 处没有测试失败，收紧断言后各会让相应测试失败。e2e 未运行，它的 `conftest.py` 仍导入 #292 已删除的 `jsonl_storage`，在起点就不能收集。
- **实施中确定的做法。** 命名并入使魔，不另设类，`topic.named` 的 `component` 仍为 `topic_naming`。使魔的接收操作直接交回公开的 `InteractionSubmitResult`，不再另设带位置的中间结果。空的交互标识在交接之前拒绝。话题池改为第一次用到时才读回，归属查询与原文读取不再触发它。
- **中间状态与回退。** 线上服务与回放均可用。撤销本阶段的提交即可回到第一阶段，已经写成的资料不受影响。`updates` 所列文档与 Idea 仍描述原来的分工，并引用已删除的文件，在收尾时修订。
