---
title: MemoryLibrary 的按需装配与 Profile 接入
status: active
owner: patchouli
scope: memory-library-assembly
depends_on: []
updates:
  - docs/patchouli/memory-library.md
  - docs/patchouli/README.md
  - docs/patchouli/lifecycle.md
  - docs/patchouli/retrieval.md
  - docs/system/configuration.md
code_paths:
  - src/hivememory/config/patchouli.py
  - src/hivememory/memory_library/library.py
  - src/hivememory/memory_library/mid_term/
  - src/hivememory/memory_library/agent_profiles.py
  - src/hivememory/patchouli/runtime/core.py
  - src/hivememory/patchouli/runtime/route_bindings.py
  - src/hivememory/patchouli/system.py
last_reviewed: 2026-12-22
---

# MemoryLibrary 的按需装配与 Profile 接入

## 1. 不启用中期记忆时，谁来管理 Profile

在没有 Qdrant 的实例上启动 Patchouli，管理员仍能修改一个 Agent 的 Profile，下一轮按别名解析就能读到改动。这项能力已经可用，代价是[开发线的装配](../../src/hivememory/patchouli/runtime/core.py)绕开书库，直接创建了 `AgentProfileStore`。话题和短期也各自开库。恢复原来的[书库装配](../../src/hivememory/memory_library/library.py)又会要求提供中期记录系统和向量索引，开馆时先等 Qdrant 就绪。

本次交付让书库能够从零个 Store 起步。**空书库可以正常开闭，开发线只向书库装配 Profile，就能通过原来的管理与解析入口使用它。** 两种情况下都不接触中期数据。单独打开书库也不会使 Agent 获得新的记忆能力。

这是[最小架构](../ideas/patchouli-minimal-architecture.md#23-谁选择存储介质谁管理存储资源)中存储边界的一次独立验证。空装配验证到书库为止。现行产品仍装配 Profile 和话题，短期记忆沿用已有开关。话题与短期库的开闭暂留各自运行时，不改变物理分库、专用线程或生成队列。中期、Artifact 和记忆生成保持隔离，不增设配置、能力查询、暂停机制或新路由。

## 2. 按需装配一份书库

| 位置 | 负责的决定 |
|:---|:---|
| `PatchouliRuntime` | 按所选能力提供对应的配置和共享依赖，构造一份书库，把具体 Store 交给使用方 |
| `build_memory_library()` | 在 `memory_library` 包内选择具体介质，构造 Storage 并注入 Store。只给 Profile 目录就只构造 Profile，什么都不给就得到空书库 |
| `MemoryLibrary` | 持有选中的 Store，协调开闭并汇总已有的健康检查。没有存储时无须目录、客户端或占位实现 |
| Store 与 Storage | Store 定义持久化语义，管理自有 Storage 的初始化与释放。Storage 负责文件、连接和事务。借用的共享资源仍由原所有者释放 |

装配只建立依赖，开馆才取得需要常驻的资源。构造书库时可以显式提供已有的 Store，能否开闭不取决于调用了哪个构造入口。未选中的存储不检查路径、不创建客户端、不读取旧资料。显式要求装配某项能力却缺少必要依赖，装配时报告错误。只在装配处核实必需的 Store，业务执行者接收确定的依赖，无须逐次检查整座书库。

沿用显式注入。各 Store 按自身需要参与开闭，不要求所有实现提供空的生命周期方法。书库不再保存一份与 Store 重复的底层资源清单。

## 3. 从书库移出中期专属操作

### 3.1 休眠、复活和删除都在同一份中期库中完成

[中期 Store](../../src/hivememory/memory_library/mid_term/store.py)已能独立完成这些操作。移除书库上的 `archive`、`revive`、`is_archived`、`delete` 和 `reconcile_index` 转发。只调整保留代码取得依赖的方式，不启动相应业务。

- [检索](../../src/hivememory/patchouli/services/retrieval.py)、[生成](../../src/hivememory/patchouli/services/memory_generation.py)、[生命周期](../../src/hivememory/patchouli/services/lifecycle.py)和[垃圾回收](../../src/hivememory/engines/lifecycle/garbage_collector.py)直接取得所需的中期 Store。原先在书库中把归属和标识合为 `WorkspaceMemoryKey` 的工作交给调用入口。保留后台对账的失败语义。
- [中期路由绑定](../../src/hivememory/patchouli/runtime/route_bindings.py)中的删除仍按原签名交给同一份中期 Store。保留记录事务、索引同步、变更通知与错误传播。开发线不挂载这组路由。

### 3.2 旧数据的保护留在中期存储内

撤去 `LibraryStorage` 及其导出。中期存储在自己的包内协调开闭，具体介质依赖在装配时接好。只有显式装配中期库的路径才执行原有顺序。

1. 等共享 Qdrant 就绪，再打开记录系统。不能把离线当成没有存量。
2. 按原标记完成[一次性迁移](../../src/hivememory/memory_library/mid_term/migration.py)，然后检查索引模型。颠倒顺序可能提前清空仍保存着完整记忆的旧集合。
3. 全量对账仍留在开馆之外。关闭时释放自有记录连接，不关闭借用的 Qdrant 客户端。

不改变迁移算法、索引策略、磁盘格式或启动开关。已有显式装配路径按原语义保留，不能从中期初始化分支再给同一个 Patchouli 创建第二座书库。开发线不调用这条路径，也不为开馆启动嵌入、重排或中期维护任务。

## 4. 开馆、使用与闭馆

### 4.1 用同一份 Profile 验证实际接入

开发线在构造 [Patchouli](../../src/hivememory/patchouli/system.py) 时只把 `patchouli.agent_profiles.root_dir` 交给书库装配。即使[配置](../../src/hivememory/config/patchouli.py)中 `artifacts.enabled` 默认开启，也不能顺带执行旧的中期与 Artifact 装配。

[管理服务](../../src/hivememory/patchouli/application/agent_profile_management_service.py)和局部 `GET_AGENT_PROFILE` 的[解析逻辑](../../src/hivememory/patchouli/services/agent_profiles.py)使用书库提供的同一份 [`AgentProfileStore`](../../src/hivememory/memory_library/agent_profiles.py)。保持全局目录下每个 Agent 一份 Markdown 的布局，校正配置说明中按 Workspace 分目录的旧说法。保留现有总线入口、管理与执行权限、别名解析和错误。Profile 仍按次读文件，手工改动下一次解析即生效。开闭馆不创建预设、不改写或删除文件。

`PatchouliSystem` 先开馆，再沿用话题、短期、路由和周期任务的启动顺序。正常停止时沿用既有收尾顺序，在使用方退出和入口卸载后闭馆。启动失败或取消走同一条收尾路径。等待已经开始的资源获取结束，释放实际取得的资源，保留原异常或取消。重复收尾安全，某一步失败仍执行剩余步骤，正常停止时报告首个错误。

### 4.2 书库健康与记忆能力可用分别判断

[健康报告](../../src/hivememory/memory_library/models.py)只根据必需组件的故障判定整体健康。空书库和仅有 Profile 的书库没有失败的必需组件，均可健康。沿用 Profile 按读取结果报告文件错误的做法，不为健康检查扫描目录。显式装配中期时仍汇总记录系统、向量索引和可选 Artifact 的既有状态。

开发线的 `RUNTIME_STORAGE_HEALTH` 经公开 `patchouli.public.storage.available` 回答的是供[提示词](../../src/hivememory/prompts/compilation.py)使用的记忆可用性。中期能力仍然隔离，继续返回 `False`，即使书库健康、Profile 可读或短期正在写进展。保留离线提示与现有就绪判断，不向外暴露书库内部结构。

## 5. 分阶段实施与验收

按[阶段验收规则](./README.md#分阶段实施与验收)逐段验证、提交，等待 owner 明确验收。每段都包含受影响的调用方、测试与夹具。三段均无需迁移开发实例的数据，撤销本段提交即可回到上一验收点，已写入的资料原样保留。

### 第一阶段　让中期业务直接使用中期 Store

完成第 3.1 节。让原有中期业务只依赖各自用到的 Store，无须为了休眠或复活一条记忆再提供 Profile。书库开闭暂留原处，开发线的装配与挂载范围不变。

用[中期存储测试](../../tests/unit/memory_library/mid_term/)守护休眠后退出检索、复活后重新可见、删除与变更通知。[生命周期集成测试](../../tests/integration/test_lifecycle.py)经垃圾回收验证低活跃记忆在同一份记录系统内休眠。同步适配检索、生成和[路由绑定](../../tests/unit/patchouli/runtime/test_route_bindings.py)的现有覆盖，核对 Workspace 归属和删除结果。

### 第二阶段　让空书库与显式装配的书库分别开闭

完成第 2、3.2 节和书库内部的健康汇总。验证空装配与仅给 Profile 目录两种用法。此时开发线仍由原入口提供 Profile，可以独立验收书库，再切换使用方。

- [书库测试](../../tests/unit/memory_library/test_memory_library.py)用临时目录核对空书库能开闭、仅 Profile 时能读写并重开。两者都无需中期参数，既有中期文件与旧归档不变，不产生中期文件或外部访问。覆盖健康结果和可选组件故障。
- 将原来验证迁移先于模型检查的场景随职责移到[中期存储测试](../../tests/unit/memory_library/mid_term/)。使用临时 SQLite 和受控的外部依赖，验证存量仍可查、索引未被误建。让开库在取得连接后失败或被取消，验证资源可释放、原错误仍可见、下次能重新打开。沿用[迁移测试](../../tests/unit/memory_library/mid_term/test_migration.py)核对源数据保护。

### 第三阶段　开发线由书库提供 Profile

完成第 4 节。删除运行时单独创建 Profile 的路径。书库参加真实启停，话题、短期和隔离的中期能力保持各自原有行为。

- [管理服务](../../tests/unit/patchouli/application/test_agent_profile_management_service.py)和[解析测试](../../tests/unit/patchouli/services/test_profile_resolution.py)分别守护文件操作与别名、停用、缺失、非法配置等结果。扩展[系统启停测试](../../tests/unit/patchouli/test_patchouli_system.py)，经真实总线创建或更新 Profile，再按别名读取，直接改文件后再次解析，重启仍能读到改动。同时核对公开可用性为假，离线提示沿用[提示词测试](../../tests/unit/prompts/test_system_prompt.py)。
- 在正常停止、启动被取消、路由挂载失败和清理出错时核对入口卸载、资源释放及错误传播。保留话题重交、短期停用与开库失败时话题仍可工作的既有覆盖。

### 整体验收

以没有中期服务的真实 Patchouli 装配串起 Profile 修改、话题提交、停止、重启与原样重交。确认 Profile 可见、原文只追加一次、离线提示的依据不变，Artifact 目录、中期记录、旧归档和待生成工作文件均未触碰。对照实施起点核对包分层、总线路由类型及 PR 快速测试结果。收尾时按 `updates` 区分书库已接管的 Profile、仍独立开闭的话题与短期库，以及仅保留实现的中期路径。

## 6. 实施与收尾记录

实施起点为 `dev/memory-redesign` 的 `04d05559`。

### 第一阶段　已验收（`1c42c0d7`）

检索、生成、生命周期、垃圾回收和删除绑定直接使用同一份 `MidTermMemoryStore`。书库开闭与开发线挂载范围不变，无设计偏差。

- 定向测试 264 项通过。另用临时 SQLite 与内存索引经局部总线验证创建、读取、休眠后不可见、复活与删除，未创建 Profile 目录。包分层、路由类型、Ruff 和 Black 检查通过。
- 离线快速集从起点的 3974 项通过增至 3976 项通过，覆盖率为 94.92%。两次失败的都是同样的 9 项 Workspace 测试，原因是测试仍预期执行预检索。另有 1 项 POSIX 权限测试在 Windows 跳过。
- 系统 E2E 夹具在起点与本阶段均因导入已移除的 `short_term.jsonl_storage` 无法收集。本阶段只适配其中的中期依赖。

### 第二阶段　已实现并验证，等待 owner 验收

空书库与只给 Profile 目录的书库都能开闭，健康检查不扫描 Profile。移除 `LibraryStorage` 后，书库只协调所选 Store。显式装配中期库时，`MidTermMemoryStore` 等待共享 Qdrant 就绪，打开记录系统，先迁移再检查索引模型。开库失败或取消会释放连接，重开仍沿用迁移标记。

开发线继续直接提供 Profile，未启用中期记忆和 Artifact。没有迁移开发实例的数据，撤销本阶段提交即可回到第一阶段。无设计偏差。

- 定向测试 304 项通过，覆盖空装配、Profile 重开、可选组件故障、存量保护、重复取消、失败后重开、Patchouli 启停和包分层。
- 另在空临时目录核对文件与网络访问。空书库未创建文件，Profile 重开和健康检查未扫描目录，按标识读取时只打开对应的 Markdown 文件。
- 离线快速集 3985 项通过，覆盖率 95.05%。失败项与第一阶段相同，仍为 9 项预期执行预检索的 Workspace 测试。Windows 跳过 1 项 POSIX 权限测试。路由类型、Ruff、Black 和文档状态检查通过。
