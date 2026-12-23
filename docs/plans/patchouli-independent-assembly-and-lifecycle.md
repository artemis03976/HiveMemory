---
title: Patchouli 的独立装配与基础生命周期
status: active
owner: patchouli
scope: patchouli-independent-assembly-and-lifecycle
code_paths:
  - src/hivememory/patchouli/__init__.py
  - src/hivememory/patchouli/system.py
  - src/hivememory/patchouli/runtime.py
  - src/hivememory/memory_library/library.py
  - src/hivememory/patchouli/contracts/public_routes.py
  - src/hivememory/system/assembler.py
  - src/hivememory/system/system.py
  - src/hivememory/system/application/readiness_service.py
  - src/hivememory/workspace/read_view.py
  - src/hivememory/workspace/intents/registry.py
  - src/hivememory/server/app.py
  - src/hivememory/server/deps.py
related_docs:
  - docs/ideas/patchouli-minimal-architecture.md
  - docs/system/composition.md
  - docs/todo/system-startup-failure-cleanup.md
updates:
  - docs/patchouli/README.md
  - docs/patchouli/memory-library.md
  - docs/system/composition.md
  - docs/system/configuration.md
  - docs/system/application-services.md
  - docs/workspace/read-view-and-write-intents.md
  - docs/contracts/subsystem-contracts.md
  - docs/contracts/routes-and-events.md
  - docs/ROADMAP.md
  - AGENTS.md
last_reviewed: 2026-12-23
---

# Patchouli 的独立装配与基础生命周期

## 1. 为什么从空装配开始

不选任何业务，能否单独构造一份 Patchouli，启动它、检查健康状态再关闭它？把同样的配置交给 HiveMemory，能否走同一条装配路径，无须为 Patchouli 准备生成模型、记忆数据目录或 Qdrant？即使以后不接入任何记忆业务，这两种运行方式也应能独立验证[最小架构](../ideas/patchouli-minimal-architecture.md)。

目前 [`PatchouliSystem`](../../src/hivememory/patchouli/system.py) 接收任意关键字参数并丢弃，启停直接返回。它能让宿主完成装配，却无法检验宿主还为它准备了什么、谁接管了资源，以及一次失败后能否干净地退出。

**本次交付一份能独立运行的空 Patchouli，以及能接入它并安全退出的宿主。** 独立程序和 HiveMemory 都通过同一个入口开馆、查询模型状态、闭馆。即使启动中断，下一次装配也能找回原先有效的写入意图。没有任何记忆业务时，服务可以结束模型等待。

## 2. 宿主在装配和启停时遇到的问题

以下现象在 `e2ed4d23` 上以临时数据目录和生产组合根核对。写入意图使用合成数据。启动取消、调度器启动后抛错、Alice 停止后抛错和插件初始化失败均为注入故障。

| 时机 | 观察到的缺口 |
|:---|:---|
| 构造宿主 | [组合根](../../src/hivememory/system/assembler.py)先读回写入意图，再解析模型。[读回登记](../../src/hivememory/workspace/intents/registry.py)会删除原文件。仅将空 Patchouli 的生成模型设成清单外的名称，装配就因 `ModelNotFoundError` 中止。改正配置后重新构造，上一条未过期的登记已经找不到 |
| 启动途中 | [顶层门面](../../src/hivememory/system/system.py)只在全部启动成功后设置 `_started`。Alice 启动期间取消，或调度器已开始运行后抛错，额外调用一次 `stop()` 仍留下 Gateway 的公开路由 |
| System 已启动，Server 尚未接单 | [服务入口](../../src/hivememory/server/app.py)写入插件文件失败后，调度器与 Gateway 路由仍在，[单例](../../src/hivememory/server/deps.py)也仍可取得 |
| 宿主询问空实例 | 预设 Profile 写入、模型预热与[就绪检查](../../src/hivememory/system/application/readiness_service.py)仍会请求没有处理者的路由。预设写入异常被入口记录，模型检查也无法给出有效结果 |
| 停止途中 | Alice 已停止但报告错误时，后续步骤被跳过，Gateway 路由仍然挂载，读取视图和附件存储没有关闭，登记尚未写回 |

## 3. 阶段一　宿主在装配和启停中断时交还资源

### 3.1 写入意图在装配的最后交接

写入意图仍由 Workspace 的[读取视图](../../src/hivememory/workspace/read_view.py)持有。组合根先构造这份视图，注入需要它的组件。构造期间不启动子系统，也不产生结算。等 `HiveMemorySystem` 构造完成，才读回登记、订阅失效与结算事件，最后把系统交给调用方。调用方拿到系统时，即使还没调用 `start()`，结算也能找到上次保存的句柄。

交接前失败，原文件保持原样。交接中断，装配方撤销已建立的订阅。若读回时已取走原文件，须将完整的有效登记写回，不能用只恢复了一部分的视图覆盖它。沿用[登记的读回与保存语义](../../src/hivememory/workspace/intents/registry.py)，包括保留期、坏文件隔离和写盘失败诊断。保全承诺针对介质可正常读写时的受控退出，不改变文件格式或进程崩溃后的恢复策略。

### 3.2 已进入启动的组件都要收尾

本阶段一并处理 [HiveMemorySystem 启动失败时的收尾](../todo/system-startup-failure-cleanup.md#完成条件)。保持 Gateway → Patchouli → Alice → 调度器的启动顺序。进入一步之前就由宿主承担停止责任，成功返回才计入 `completed_steps`。四步全部完成后才发布 `SYSTEM_READY`。

例如 Alice 启动中途抛错，`SYSTEM_START_FAILED` 的成功步骤只有 Gateway 和 Patchouli，失败位置是 `alice.start`。宿主要在异常传出前依次停止 Alice、Patchouli 和 Gateway，再释放剩余共享资源。调度器尚未进入启动，不调用它的停止方法，也不报告它已停止。若调度器已经运行才抛错，它就要最先停。启动被取消走相同的收尾路径，向调用方传回原取消，无须调用方补一次停止。

启动回退与正常停止共用[同一套依赖顺序](../system/composition.md#3-停止顺序)。宿主先关闭认证入口，停下已进入启动的调度器，等待在途导入和任务进程结束，再清理会话、逆序停止已进入启动的子系统。读取视图在 Patchouli 停止期间仍接收结算，随后退订、保存登记。附件工作集最后清理。从未启动也要归还装配时取得的资源。重复启动运行中的实例、重复停止都不重复取得或释放资源，已关闭的宿主须重新装配。

**一步失败后，继续做其余可以安全完成的清理。** 任务进程已结束，Alice 关闭 CPU 后报错，仍能停止 Patchouli 和 Gateway，保存登记并清理附件。若在途工作还没退出，或 Patchouli 停止失败、仍可能结算或使用附件，就保留它依赖的资源，报告未完成的清理。不能通过清空工作集来掩盖未释放的租借。

在途导入或任务进程没有结束，或者 Patchouli 没有停下时，停止流程到此为止，保留其后的资源并报告未完成的清理。其余步骤出错时，继续执行后面的步骤。

正常停止出错按[现有事件契约](../contracts/routes-and-events.md)报告 `SYSTEM_STOP_FAILED`，保留第一个失败步骤、异常类型和实际完成的步骤，不发布成功的 `SYSTEM_STOPPED`。做完其余可以安全完成的清理后，`stop()` 向调用方抛出第一个错误。启动失败或取消又遇到清理错误时，原始异常或取消优先，另行记录清理失败的位置。生命周期事件只用于观测。

### 3.3 验收与回退

- 在 [System 启停测试](../../tests/unit/system/test_hivememory_system.py)核对失败步骤、取消、二次清理错误和重复启停。在[关闭顺序测试](../../tests/unit/system/test_lifecycle.py)保留在途工作先结束、停机结算能写回的保证。
- 用临时目录和生产组合根扩展[登记交接测试](../../tests/integration/system/test_workspace_intent_subscription.py)。预存有效句柄，在接管前、读回后订阅中途、启动中断和停止报错时核对下一次装配仍能找回它。接管前的故障选用后续仍会执行的构造步骤，避免依赖即将移除的模型解析。
- 在真实宿主上复现 Alice 启动失败、取消和调度器开始运行后抛错。检查 Gateway 路由、调度器、订阅和共享资源的实际状态。用[附件集成测试](../../tests/integration/system/test_workspace_asset_runtime.py)守住消费者尚未退出时仍能取用附件的边界。原先假定首错之后一律中断的断言随契约调整。

本阶段保留现有 Patchouli 空壳和 Server 启动流程，单独验收宿主。回退本阶段提交即可恢复原启停行为，登记无需转换，原有中断风险也会恢复。

## 4. 阶段二　空 Patchouli 独立运行并接入完整宿主

### 4.1 两种宿主使用同一个入口

**独立调用方以 `hivememory.patchouli.system.PatchouliSystem` 为入口。** 构造函数只声明 `PatchouliConfig` 和借用的 `GlobalSystemBus` 两项依赖。调用方直接管理实例的启停，负责自己提供的设施，无须导入 System 层或构造 Gateway、Alice、Workspace。

```python
from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.config.patchouli import PatchouliConfig
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.patchouli.system import PatchouliSystem


async def inspect_patchouli() -> None:
    bus = GlobalSystemBus()
    patchouli = PatchouliSystem(config=PatchouliConfig(), global_bus=bus)
    await patchouli.start()
    try:
        print(await patchouli.health())
        print(await bus.request(PatchouliRoutes.MODELS_READY))
    finally:
        await patchouli.stop()
```

完整宿主的[组合根](../../src/hivememory/system/assembler.py)传入自己的配置段和全局总线，启停归 `HiveMemorySystem`。其他子系统仍只导入[公开契约](../../src/hivememory/patchouli/contracts/)，[包的 `__init__`](../../src/hivememory/patchouli/__init__.py) 不再导入门面。业务调用仍走公开路由，既有授权边界不变。

**组合根不再为 Patchouli 预先解析模型。** 保留配置段的校验，移除为 Patchouli 生成和传递 `librarian_params` 的路径。配置里留有 `patchouli.llm` 或存储地址，不会因此启用任何能力。Gateway 的模型解析、Alice 的模型选择与宿主为它们提供的共享服务保持原样。

调度器、事件发布者、模型服务与附件读取等设施，在重建相应业务时再作为可选依赖引入。选中的能力缺少所需依赖时显式失败。例如可参照 Alice 借用宿主的模型解析能力，等装配到需要生成的组件时再解析。宿主无须掌握 Patchouli 的业务清单。

### 4.2 空书库也走正式的启停路径

| 组件 | 本阶段承担的职责 |
|:---|:---|
| `PatchouliSystem` | 实现[子系统契约](../../src/hivememory/core/contracts/subsystem.py)，将内部装配交给 `PatchouliRuntime`，协调开闭馆、挂载和撤销自己的公开路由，回答健康与模型状态 |
| `PatchouliRuntime` | 构造并持有局部总线和书库。局部总线当前没有业务处理者 |
| `MemoryLibrary` | 在 `memory_library` 层统一管理 Store 的开闭。本次没有 Store，开闭馆不接触目录、文件或外部服务 |

**Store 的端口与开闭约定留到第一个 Store 重建时确定。** 本次书库不声明任何 Store 类型，开馆和闭馆是门面启停路径上的两步，当前没有要做的事。本阶段只检验先后关系：先开馆再开放入口，先撤入口再闭馆，启动中断时闭馆也会执行。

启动先开馆，成功后开放入口。停止先撤入口，再闭馆。启动途中异常或取消，门面在传回原错误或取消前撤销本次已挂载的路由，释放已取得的资源。宿主再次停止它也要安全。运行中重复启动不重复挂载，关闭不清空借用的总线。空实例不启动线程、不登记周期工作，也无需为零业务另建一套实现。

### 4.3 模型就绪由门面回答

空实例运行期间，`health()` 以 `status="empty"` 表达没有业务，`models_ready=True` 表达没有模型需要等待。健康检查和[四条公开路由](../../src/hivememory/patchouli/contracts/public_routes.py)遵循同一个判断。门面直接挂载这些管理入口，无须为它们引入业务使魔。

| 路由 | 空实例的结果 |
|:---|:---|
| `WARMUP_MODELS`、`PREFETCH_MODELS` | 直接完成，返回 `None`，不产生加载任务 |
| `MODELS_READY` | `True` |
| `MODELS_FAILED` | `[]` |

启动前和停止后没有可调用的模型路由。宿主不得将路由缺失、模型装配或加载失败解释成没有启用模型。其余公开契约暂不挂载，不伪造存储可用、写入成功或空查询结果。

### 4.4 验收与回退

- 在 Patchouli 层通过正式入口构造独立实例，经真实总线调用四条路由。中途挂载失败或取消，检查已挂载入口全部撤销、书库已收尾、同一总线上的其他路由仍能工作。核对单独导入契约的进程不会加载门面。
- 在[组合根测试](../../tests/unit/system/test_assembler.py)中保留其他组件的模型约束，改写依赖旧参数的断言。以清单外的 Patchouli 模型名启动完整宿主，核对健康结果与[就绪服务](../../src/hivememory/system/application/readiness_service.py)一致。独立与完整装配都无需记忆目录、模型下载或 Qdrant。
- 用阶段一的 Alice 启动故障再验一次，此时 Gateway 与 Patchouli 的真实路由都应撤销。测试不代为挂载被验收的处理者。

此时完整宿主能直接查询模型状态，Server 仍有旧的预设写入调用，留到阶段三移除。回退本阶段提交恢复空壳和旧注入方式，保留阶段一的失败收尾。空书库没有数据需要迁移。

## 5. 阶段三　Server 接入空实例并负责交接后的收尾

### 5.1 结束模型等待，跳过尚未装配的业务

**就绪保留模型就绪的含义。** [服务入口](../../src/hivememory/server/app.py)沿用后台预热和 `SystemReadinessService`。空实例的 `/health/ready` 返回 HTTP 200 和 `{"status": "ready", "models_ready": true}`。[桌面端](../../desktop/src/services.js)可以结束模型等待，不能据此推断可用的记忆操作。保留模型仍在加载与加载失败时的两种 503 响应，不把业务清单加入 HTTP 契约。

**宿主不再发起预设写入。** 移除 Server 的预设初始化和 `HiveMemorySystem.seed_preset_agent_profiles()`。不请求 `AGENT_PROFILE_SEED_PRESETS`，启动时不创建、修改或删除首次部署标记，保留既有配置与数据。Profile 重建时由该能力决定何时写入预设并留下标记，宿主无须查询 Profile 是否已经装配。

### 5.2 接手实例就开始承担清理责任

[`init_system()`](../../src/hivememory/server/deps.py) 返回后，Server 就持有实例。保护范围从调用 `system.start()` 之前开始，覆盖插件初始化、WebSocket 日志广播、后台任务、对外服务和退出。即便尚未进入 `yield` 就失败或取消，也要完成以下收尾。

1. 等待本次创建的预热和桌面插件更新任务结束，必要时取消并等待退出。处理任务异常，确认它们不再使用系统。
2. 停止已接手的 System。若 System 已在启动失败时自行收尾，重复停止无害。即使停止抛错，也要解除单例引用，后续 `get_system()` 不能再取得旧实例。
3. 释放本次取得的日志广播连接、处理器和引用。保留 MCP 会话管理器包围 System 生命周期的顺序。一处清理失败不跳过其他安全步骤，原始失败或取消仍传给入口调用方。

System 启动成功后插件写入失败，属于 Server 初始化失败。System 已经发出的 `SYSTEM_READY` 仍然有效，入口不能开始接单，也不补发子系统启动失败事件。插件安装、WebSocket 消息和桌面凭据的业务逻辑保持原样。

### 5.3 验收与回退

- 在[入口生命周期测试](../../tests/unit/server/routers/test_app_lifespan.py)覆盖启动取消、插件写入失败、后台任务已创建后退出和停机报错。核对单例不可取得、本次任务已结束、日志处理器不累积。保留正常退出与桌面凭据行为。移除依赖旧预设方法和调用顺序的测试。
- 用正式组合根、真实总线和就绪服务验证一次 HTTP 就绪结果。检查空数据根未生成预设标记，已有标记保持不变，启动期间没有请求缺失的预设路由。加载中与失败的区别由[就绪服务测试](../../tests/unit/system/application/test_readiness_service.py)守护。

本阶段结束后服务可完成启动，记忆业务仍未接通。回退本阶段提交只恢复原先的 Server 交接和预设调用，保留前两阶段的宿主收尾、独立入口与模型路由。预设数据和标记无需恢复。

## 6. 整份 PR 的验收与边界

三个阶段按[阶段验收规则](./README.md#分阶段实施与验收)分别提交并等待验收。最后用同一份空配置核对独立实例与服务宿主。独立实例能完成第 4 节的调用并归还总线。完整宿主在临时目录里带着一条有效登记启动，分别验证正常退出和插件初始化失败退出。两次退出后均不遗留本次挂载的路由、订阅、任务或单例，重新装配都能取回原句柄。外部服务和实际用户目录不参与验证。

本次不恢复 Profile、话题、三级记忆、生成队列或其余旧业务路由，不在 System 层另设独立入口，不定义最低业务集合，也不定义 Store 的端口与开闭约定。不设计通用生命周期框架、全层开关或旧数据迁移。Lab 的业务选择与时钟调度、桌面端拉起外部服务的方式和进程崩溃恢复均不在范围内。

最终收尾时核对[启动失败 Todo 的完成条件](../todo/system-startup-failure-cleanup.md#完成条件)，按[文档晋升门禁](../DOCUMENTATION.md#27-开发分支设计稿晋升门禁)处理 `updates` 所列机制、计划与 Todo 的索引和入链。只晋升实际验收通过的行为。

## 7. 实施与收尾记录

从 `e33b75d1` 开始，在 `refactor/patchouli-independent-assembly-and-lifecycle` 分支上实施。

### 阶段一（owner 于 2026-12-23 验收）

写入意图的读回与订阅移到 `SystemAssembler.assemble()` 的最后。读回先算出要保留的全部句柄再一次放入，交接中断时由读取视图的关闭撤销订阅并写回。`HiveMemorySystem` 记下仍须执行的停止步骤，启动失败、取消与正常停止共用同一份有序步骤。导入、任务进程与 Patchouli 三步没有完成时停在原地，其余步骤出错后继续。

实施时确定的细节：

- 启动被取消也发布 `SYSTEM_START_FAILED`，`error_class` 为 `CancelledError`，否则观测流里只有开始、没有结局。
- 停止事件的 `steps` 只列这一次要执行的步骤。从未启动时不含调度器与三个子系统，重复停止时为空。
- 停止报错后再次调用 `stop()`，只执行还没有完成的步骤，包括上次失败的那一步。
- 停止途中已有步骤报错、随后又被取消时，传出的是取消，`SYSTEM_STOP_FAILED` 仍记第一个失败的步骤。

验证：新增与改写的用例在 `e33b75d1` 的源码上失败，在本阶段实现上通过。生产组合根上核对了装配失败、订阅中途失败、Alice 启动失败与停止报错四种情况，下一次装配都能读回原句柄。Alice 启动失败、启动取消与调度器运行后抛错之后，总线上没有路由与订阅，没有遗留任务，共享资源均已关闭。

[系统组合](../system/composition.md)与[事件契约](../contracts/routes-and-events.md)中的停止步骤、启动失败收尾和 `steps` 的含义，留到整份计划收尾时更新。

### 阶段二（已实现并验证，等待 owner 验收）

`PatchouliSystem` 只接收配置段和借用的全局总线，内部装配在 `PatchouliRuntime`，空书库位于 `memory_library` 层。组合根不再解析 `patchouli.llm`，也不再向 Patchouli 传入调度器、事件发布者、附件读取与模型服务。包的 `__init__` 不再导入门面。

实施时确定的细节：

- 门面在注册之前先记下路由。总线先登记处理者再解析它的签名，解析出错时路由已经留在总线上，先记下才能一并撤销。
- 停止只撤销本次挂载的路由，启动中断后的收尾直接调用同一个 `stop()`。
- 挂载路由是同步的，途中没有可以取消的位置，取消只会落在开馆这一步，验收也在这里取消。
- 门面持有配置段但没有读取方，等第一项能力装配时使用。
- `health()` 的 `models_ready` 在启动前和停止后也为 `True`，表示没有模型要等待。是否在运行由宿主的 `status` 表达，公开路由此时不存在。

验证：独立实例经真实总线调用了四条路由。挂载中途失败与开馆途中取消之后，总线上只剩其他使用方的路由，仍可调用。完整宿主配置清单外的模型名和连不上的存储地址也能启动，健康结果与就绪服务一致。清单外的 Gateway 模型名仍使装配失败。阶段一的三种启动中断都在 Gateway 与 Patchouli 的真实路由挂载之后发生，收尾后总线为空。新增与改写的用例在阶段一的源码上失败，逐个植入的 11 处缺陷均被发现。

`AGENTS.md` 与 `docs/patchouli/` 等文档对空壳、`memory_library` 和模型参数的描述，留到整份计划收尾时更新。
