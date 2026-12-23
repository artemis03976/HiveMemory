---
title: Patchouli 的独立装配与基础生命周期
status: draft
owner: patchouli
scope: patchouli-independent-assembly-and-lifecycle
code_paths:
  - src/hivememory/patchouli/__init__.py
  - src/hivememory/patchouli/system.py
  - src/hivememory/system/assembler.py
  - src/hivememory/system/system.py
  - src/hivememory/system/application/readiness_service.py
  - src/hivememory/workspace/read_view.py
  - src/hivememory/server/app.py
  - src/hivememory/server/deps.py
related_docs:
  - docs/ideas/patchouli-minimal-architecture.md
  - docs/system/composition.md
  - docs/todo/system-startup-failure-cleanup.md
last_reviewed: 2026-12-23
---

# Patchouli 的独立装配与基础生命周期

## 1. 为什么从空装配开始

不选任何业务，能否单独构造一份 Patchouli，启动它、检查健康状态再关闭它？把同样的配置交给 HiveMemory，能否走同一条装配路径，无须为 Patchouli 准备生成模型、记忆数据目录或 Qdrant？即使以后不接入任何记忆业务，这两种运行方式也应能独立验证[最小架构](../ideas/patchouli-minimal-architecture.md)。

目前 [`PatchouliSystem`](../../src/hivememory/patchouli/system.py) 接收任意关键字参数并丢弃，启停直接返回。它能让宿主完成装配，却无法检验宿主还为它准备了什么、谁接管了资源，以及一次失败后能否干净地退出。

## 2. 宿主在装配和启停时遇到的问题

以下现象在 `e2ed4d23` 上以临时数据目录和生产组合根核对。写入意图使用合成数据。启动取消、调度器启动后抛错、Alice 停止后抛错和插件初始化失败均为注入故障。

| 时机 | 观察到的缺口 |
|:---|:---|
| 构造宿主 | [组合根](../../src/hivememory/system/assembler.py)先读回写入意图，再解析模型。[读回登记](../../src/hivememory/workspace/intents/registry.py)会删除原文件。仅将空 Patchouli 的生成模型设成清单外的名称，装配就因 `ModelNotFoundError` 中止。改正配置后重新构造，上一条未过期的登记已经找不到 |
| 启动途中 | [顶层门面](../../src/hivememory/system/system.py)只在全部启动成功后设置 `_started`。Alice 启动期间取消，或调度器已开始运行后抛错，额外调用一次 `stop()` 仍留下 Gateway 的公开路由 |
| System 已启动，Server 尚未接单 | [服务入口](../../src/hivememory/server/app.py)写入插件文件失败后，调度器与 Gateway 路由仍在，[单例](../../src/hivememory/server/deps.py)也仍可取得 |
| 宿主询问空实例 | 预设 Profile 写入、模型预热与[就绪检查](../../src/hivememory/system/application/readiness_service.py)仍会请求没有处理者的路由。预设写入异常被入口记录，模型检查也无法给出有效结果 |
| 停止途中 | Alice 已停止但报告错误时，后续步骤被跳过，Gateway 路由仍然挂载，读取视图和附件存储没有关闭，登记尚未写回 |

## 3. 要得到的结果

### 3.1 宿主在失败后交还资源

本次一并处理 [HiveMemorySystem 启动失败时的收尾](../todo/system-startup-failure-cleanup.md#完成条件)。例如 Alice 启动中途失败，宿主要在异常传出前依次停止 Alice、Patchouli 和 Gateway。启动失败事件只记 Gateway、Patchouli 已经启动成功，并指明失败发生在 Alice。未进入启动的调度器不记为已停止，实例不发布就绪事件。取消时同样要收尾，无须调用方补一次停止。

即使宿主未能交给调用方，下一次正常装配仍应能读到此前有效的写入意图。空装配省去生成模型解析后，清单外的模型将不再触发故障。验证登记保全时要另选一个仍会执行的装配步骤注入故障。

**候选做法**是把登记的接管和订阅放在宿主构造完成、向调用方返回之前，接管途中失败也由装配方收尾。保留[启动前就能接收结算](../../tests/integration/system/test_workspace_intent_subscription.py)的保证。正常停机先停止接单，等在途导入与任务进程结束，再停子系统。读取视图在 Patchouli 停止期间仍接收结算，随后解除订阅、保存登记，最后清理附件存储。

启动回退与正常停止遵守同一套依赖顺序。某一步清理出错，仍继续其余可安全执行的步骤，保留原始异常或取消，并报告清理失败的位置。不得在仍有使用者时提前关库。未启动就停止和重复停止仍应安全，已关闭的宿主要重新装配后才能启动。

### 3.2 空 Patchouli 使用正式装配

`PatchouliSystem` 明确声明所需依赖，协调启停、公开路由和健康检查。`PatchouliRuntime` 持有局部总线并组织内部装配。`MemoryLibrary` 没有任何 Store 时也能开馆、闭馆。独立运行无须先构造 Gateway、Alice、Workspace 或完整宿主。只导入[公开契约](../../src/hivememory/patchouli/contracts/)不应连带加载子系统实现。

完整宿主仍可为其他子系统准备共享设施。空 Patchouli 不额外解析模型、访问存储、启动线程或登记后台工作。启动中断时，Patchouli 门面要能自行释放已取得的资源，独立运行也有这项保证。关闭时只撤销自己挂载的入口和任务，借用的资源仍可由其他使用者继续使用。

### 3.3 宿主知道空实例可以做什么

空实例启动后，健康检查能辨认它未装配业务。预热与就绪查询能正常结束。没有 Profile 时不请求写入预设，也不创建首次部署完成标记。没有装配的业务不返回伪造的写入成功或空查询结果。

**候选范围**包括 Server 接手 System 到开始接收请求这一段。若插件初始化失败或启动被取消，入口仍要停止已启动的实例，解除单例引用并释放自己已取得的资源。系统内部只处理自己的启停，插件和 WebSocket 的业务逻辑保持原样。

## 4. 怎样判断这一阶段可以单独交付

以下是同一个 PR 内的候选验收划分。各项都能在没有话题与三级记忆的情况下观察结果。

| 验证对象 | 要看到的结果 |
|:---|:---|
| 宿主的装配、启动与停止 | 临时目录中预存一条有效登记，分别在构造、启动和停止中途制造失败。重新装配能找回原句柄。核对真实路由、调度器、订阅和资源关闭状态，保留[启动事件](../../tests/unit/system/test_hivememory_system.py)和[在途工作收尾](../../tests/unit/system/test_lifecycle.py)的保证 |
| 独立装配与完整宿主 | 同一份空配置走两种入口，都能启停。仅改变未使用的 Patchouli 模型选择不影响宿主。独立实例不接触真实数据和外部服务，停止后借用的总线仍可服务其他调用方 |
| 入口与空实例的协作 | 通过生产装配和真实总线核对预设、预热与就绪，测试不代为注册缺失的处理者。在[服务入口的生命周期测试](../../tests/unit/server/routers/test_app_lifespan.py)中单独验证初始化中断后不遗留系统实例和运行中的任务 |

本次不恢复 Profile、话题、三级记忆、生成队列或其余旧业务路由，不设计通用生命周期框架、全层开关或旧数据迁移。Lab 工具、桌面端拉起外部服务的方式和进程崩溃恢复均不在范围内。

## 5. 阻塞问题

### patchouli-assembly-entry：独立调用方从哪里取得 Patchouli

完整宿主和独立使用方共用一份内部装配。需要确定由谁提供可长期依赖的入口，以及谁负责提供和释放外围设施。

- **候选 A（建议）** 以 `PatchouliSystem` 为独立入口，外部只提供配置段和明确借用的设施，门面交给 `PatchouliRuntime` 完成内部装配。独立调用方可直接管理子系统的启停，无须导入完整 System。调用方负责释放自己提供的总线等资源。
- **候选 B** 由 System 层提供只装配 Patchouli 的入口，沿用相同的内部装配，统一提供和回收所需设施。调用方接触的装配细节较少，但独立运行也要依赖 System 层，且需明确谁持有这份宿主资源。

这个选择只确定子系统的外部边界。实验能选择哪些业务、怎样驱动时钟与调度，留到有实际使用方时再定。

### empty-patchouli-readiness：没有模型也没有业务时，宿主何时可以结束等待

[`/health/ready`](../../src/hivememory/server/app.py) 报告推理模型状态，[桌面端](../../desktop/src/services.js)看到 `models_ready` 就结束等待。没有模型可加载时一直返回预热中，会让桌面端误判下载停滞。直接报告就绪又容易让调用方误解为记忆业务已经可用。

- **候选 A（建议）** 保留模型就绪的含义。没有启用推理模型时预热无需执行，模型检查通过，子系统健康状态单独表明没有业务。桌面端可以结束模型等待，不能据此推断可用的记忆操作。
- **候选 B** 要求宿主至少具备指定业务才允许进入。需要定义最低业务集合，明确表达缺少能力的状态，并让入口和桌面端识别它。空实例仍可独立运行，但完整宿主的可用标准和客户端契约会随之改变。
