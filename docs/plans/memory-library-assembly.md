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
  - src/hivememory/memory_library/__init__.py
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

**先让一座空书库能开馆和闭馆，再只装入一个 `AgentProfileStore`。** 开发线通过同一座书库提供 Profile 管理和按别名解析。两种装配都不需要中期配置、数据或服务。正常开馆不探测、转换或改写旧资料。

这是[最小架构](../ideas/patchouli-minimal-architecture.md#23-谁选择存储介质谁管理存储资源)中存储边界的一次独立验证。空装配验证到书库为止。现行产品仍装配 Profile 和话题，短期记忆沿用已有开关。话题与短期库的开闭暂留各自运行时，不改变物理分库、专用线程或生成队列。中期、Artifact 和记忆生成保持隔离，不增设配置、能力查询、暂停机制或新路由。

## 2. 从空书库装入第一个 Store

| 位置 | 负责的决定 |
|:---|:---|
| `PatchouliRuntime` | 决定装配哪些能力。开发线只向书库装配函数传入 Profile 目录，确认取得所需的 Store 后交给使用方 |
| `build_memory_library()` | 在 `memory_library` 包内选择和构造具体存储。省略目录时返回空书库，传入 `agent_profiles_dir` 时创建一个 `AgentProfileStore` 并注入 |
| `MemoryLibrary` | 保留普通类和显式 `__init__`，只接收可选的 `agent_profiles`。持有装入的 Store，协调开闭、汇总已有的健康检查 |
| `AgentProfileStore` | 沿用[逐文件读写](../../src/hivememory/memory_library/agent_profiles.py)的实现。构造时只保存目录，操作时才访问文件，无常驻连接 |

### 2.1 第二阶段的书库实现

下面给出 [library.py](../../src/hivememory/memory_library/library.py) 的完整装配范围。类只接收已构造的 Store，目录只传给装配函数。两个入口共用一套开闭语义。

```python
import logging
from pathlib import Path

from hivememory.memory_library.agent_profiles import AgentProfileStore
from hivememory.memory_library.models import StorageHealthReport

logger = logging.getLogger(__name__)


class MemoryLibrary:
    """持有已装配的 Store，统一管理开闭与健康检查。"""

    def __init__(self, *, agent_profiles: AgentProfileStore | None = None) -> None:
        self.agent_profiles = agent_profiles
        logger.info("MemoryLibrary 初始化完成")

    async def open(self) -> None:
        """文件式 Profile 在实际读写时访问目录，开馆无须预读。"""
        return None

    async def close(self) -> None:
        """空书库和文件式 Profile 都没有常驻连接需要释放。"""
        return None

    async def check_storage_health(self) -> StorageHealthReport:
        return StorageHealthReport(components=())


def build_memory_library(*, agent_profiles_dir: Path | None = None) -> MemoryLibrary:
    if agent_profiles_dir is None:
        return MemoryLibrary()
    return MemoryLibrary(agent_profiles=AgentProfileStore(agent_profiles_dir))
```

这就是本阶段的开闭实现。保留异步入口，不增加开馆标志、资源注册表、Profile 的空生命周期方法或文件适配器。对于已有独立 Storage 的库，仍由装配函数选择介质并注入 Store，Store 管理自有资源，借用的共享资源由原所有者释放。本次不为尚未接入的库预留参数、字段或开闭分支。

### 2.2 在空目录里验证两种装配

在[书库测试](../../tests/unit/memory_library/test_memory_library.py)中用空的临时目录运行 `await check_library(tmp_path)`。前半段验证开馆不会创建文件，后半段换用新的 Store 从磁盘读回。

```python
from hivememory.core.models import AgentProfile


async def check_library(tmp_path: Path) -> None:
    for empty in (MemoryLibrary(), build_memory_library()):
        await empty.open()
        assert empty.agent_profiles is None
        assert (await empty.check_storage_health()).healthy
        await empty.close()
    assert not list(tmp_path.iterdir())

    root = tmp_path / "agents"
    library = build_memory_library(agent_profiles_dir=root)
    await library.open()
    try:
        assert (await library.check_storage_health()).components == ()
        assert not root.exists()
        assert library.agent_profiles is not None
        library.agent_profiles.save(AgentProfile(agent_id="scribe", persona="记录结论"))
    finally:
        await library.close()

    store = AgentProfileStore(root)
    reopened = MemoryLibrary(agent_profiles=store)
    await reopened.open()
    try:
        assert reopened.agent_profiles is store
        saved = store.get("scribe")
        assert saved is not None and saved.profile.persona == "记录结论"
    finally:
        await reopened.close()
```

## 3. 从书库移出中期专属操作

### 3.1 休眠、复活和删除都在同一份中期库中完成

[中期 Store](../../src/hivememory/memory_library/mid_term/store.py)已能独立完成这些操作。移除书库上的 `archive`、`revive`、`is_archived`、`delete` 和 `reconcile_index` 转发。只调整保留代码取得依赖的方式，不启动相应业务。

- [检索](../../src/hivememory/patchouli/services/retrieval.py)、[生成](../../src/hivememory/patchouli/services/memory_generation.py)、[生命周期](../../src/hivememory/patchouli/services/lifecycle.py)和[垃圾回收](../../src/hivememory/engines/lifecycle/garbage_collector.py)直接取得所需的中期 Store。原先在书库中把归属和标识合为 `WorkspaceMemoryKey` 的工作交给调用入口。保留后台对账的失败语义。
- [中期路由绑定](../../src/hivememory/patchouli/runtime/route_bindings.py)中的删除仍按原签名交给同一份中期 Store。保留记录事务、索引同步、变更通知与错误传播。开发线不挂载这组路由。

### 3.2 解除旧装配对书库的要求

第一阶段让中期业务可以直接取得 Store，但旧书库仍强制装配中期库，[运行时](../../src/hivememory/patchouli/runtime/core.py)中保留的引擎、使魔与删除绑定仍从书库取中期或 Artifact 存储。只把构造参数改为可选，会把这个要求推迟到每个使用点。

- 移除 `LibraryStorage` 及其[包导出](../../src/hivememory/memory_library/__init__.py)，撤去书库中整套中期和 Artifact 装配、健康检查与开闭路径。旧的 `_init_infrastructure` 不再构造或覆盖书库。
- 保留隔离中的 Store、引擎和业务实现。仍需单独使用的装配函数、删除绑定与测试夹具直接接收所需的具体 Store，不再访问 `memory_library.mid_term` 或 `memory_library.artifact_store`。不在运行时另建一套中期装配，不为了保持旧调用方式再造一座书库。
- 只调整依赖这些旧入口的代码与测试，保留无关注释、日志和行为。旧开馆顺序的说明随对应逻辑移除。话题与短期库的所有权留在原处。

以[隔离的中期路由绑定](../../src/hivememory/patchouli/runtime/route_bindings.py)和[删除测试](../../tests/unit/patchouli/runtime/test_route_bindings.py)为例，测试已通过 `open_mid_term` 持有一份真实的 Store。沿用这份实例，保持 `MEMORY_DELETE` 的业务签名和归属检查不变。以下只列出删除绑定涉及的改动。

```diff
-def build_memory_route_bindings(runtime: PatchouliRuntime) -> tuple[RouteBinding, ...]:
+def build_memory_route_bindings(
+    runtime: PatchouliRuntime, *, mid_term: MidTermMemoryStore
+) -> tuple[RouteBinding, ...]:

-        RouteBinding.of(PatchouliLocalRoutes.MEMORY_DELETE, runtime.memory_library.mid_term.delete),
+        RouteBinding.of(PatchouliLocalRoutes.MEMORY_DELETE, mid_term.delete),

-        runtime.memory_library.mid_term = stack.store
-        delete = dict(build_memory_route_bindings(runtime))[PatchouliLocalRoutes.MEMORY_DELETE]
+        bindings = build_memory_route_bindings(runtime, mid_term=stack.store)
+        delete = dict(bindings)[PatchouliLocalRoutes.MEMORY_DELETE]
```

在绑定模块的 `TYPE_CHECKING` 中导入 `MidTermMemoryStore`。`test_route_bindings.py` 中核对路由覆盖范围的用例也要传入中期 Store 替身。开发线仍只挂载 `build_patchouli_route_bindings`，不调用上面的绑定函数。

保留的检索、生成、生命周期构造函数和 `_register_services` 直接使用传入的 `mid_term`，Artifact 构造函数只接收它所需的 Store。隔离路径如需判断中期健康，使用 `await mid_term.check_health()` 的结果，保留必需组件的故障报告。

### 3.3 正常开馆不承担历史迁移

旧开馆会从 Qdrant 的完整记忆和冷归档导入 SQLite，再改写原集合。**这项转换只由 Lab 离线处理。** 书库、运行时和中期 Store 都不检查旧归档目录或 `legacy_migration_done`，不调用迁移，也不为首次启动写入迁移标记。移除生产侧专供迁移的入口和 `import_legacy` 存储契约。不改已有数据库或配置文件，不清除已有标记。

保留中期库针对当前格式的读写、索引模型检查和对账能力。缺少模型登记时，`prepare_index()` 可能重建集合，不能将它单独留在开馆流程中。本次不打开中期记录系统，不创建或重建向量集合，也不实现 Lab 工具。没有旧数据、没有迁移工具的环境同样可以完成本计划。

## 4. 开馆、使用与闭馆

### 4.1 用同一份 Profile 验证实际接入

第三阶段从 `hivememory.memory_library` 导入 `build_memory_library`，在 [PatchouliRuntime.__init__](../../src/hivememory/patchouli/runtime/core.py) 中替换原来直接创建 `AgentProfileStore` 的一行。即使[配置](../../src/hivememory/config/patchouli.py)中 `artifacts.enabled` 默认开启，也只传 Profile 目录。

```python
self.memory_library = build_memory_library(
    agent_profiles_dir=Path(patchouli_config.agent_profiles.root_dir),
)
profiles = self.memory_library.agent_profiles
if profiles is None:
    raise RuntimeError("Patchouli 已启用 Profile 管理与解析，书库缺少 AgentProfileStore")
self.agent_profiles = profiles
```

空书库本身合法。这里检查一次，因为开发线已选定 Profile 能力。`runtime.agent_profiles` 沿用既有名称，指向书库交出的同一对象。两个消费点保持原样，无须各自检查空值或重新构造 Store。

| 消费点 | 实际使用的依赖 |
|:---|:---|
| [PatchouliSystem 构造管理服务](../../src/hivememory/patchouli/system.py) | `AgentProfileManagementService(store=self.runtime.agent_profiles, bus=self.runtime.local_bus)` |
| [局部 GET_AGENT_PROFILE 处理函数](../../src/hivememory/patchouli/runtime/route_bindings.py) | `resolve_agent_profile(runtime.agent_profiles, agent_alias)` |

[管理服务](../../src/hivememory/patchouli/application/agent_profile_management_service.py)和[解析逻辑](../../src/hivememory/patchouli/services/agent_profiles.py)保留现有总线入口、管理与执行权限、别名解析和错误。保持全局目录下每个 Agent 一份 Markdown 的布局，校正配置说明中按 Workspace 分目录的旧说法。Profile 仍按次读文件，手工改动下一次解析即生效。开闭馆不创建预设、不改写或删除文件。

在 `PatchouliSystem.start()` 现有的 `try` 内先开馆，在 `_shut_down()` 的 `steps` 末尾登记闭馆。前者立即等待，后者传入方法，由既有收尾循环按序调用。

```diff
         try:
+            await self.runtime.memory_library.open()
             await self.runtime.topic_runtime.start()

             ("bridge", self._bridge.unmount),
             ("local_routes", self.runtime.unmount_local_routes),
+            ("memory_library", self.runtime.memory_library.close),
         )
```

沿用话题、短期、路由和周期任务的启动顺序。启动失败或取消仍走既有的 `stop()`，释放实际取得的资源，保留原异常或取消。重复收尾安全，某一步失败仍执行剩余步骤，正常停止时报告首个错误。开闭各有一个调用点，不再经过旧的 `ensure_storage_ready()` 和 `close_storage()` 转发。

### 4.2 书库健康与记忆能力可用分别判断

[健康报告](../../src/hivememory/memory_library/models.py)只汇总已装配且有检查项的存储。空书库和仅有 Profile 的书库都返回 `components=()`，按既有规则 `healthy` 为真。Profile 的文件错误在实际读写时报告。健康检查不遍历目录，也不为未装配的 Artifact 填一条占位结果。

开发线的 `RUNTIME_STORAGE_HEALTH` 经公开 `patchouli.public.storage.available` 回答的是供[提示词](../../src/hivememory/prompts/compilation.py)使用的记忆可用性。中期能力仍然隔离，继续返回 `False`，即使书库健康、Profile 可读或短期正在写进展。保留离线提示与现有就绪判断，不向外暴露书库内部结构。

## 5. 分阶段实施与验收

按[阶段验收规则](./README.md#分阶段实施与验收)逐段验证、提交，等待 owner 明确验收。每段都包含受影响的调用方、测试与夹具。三段均无需迁移开发实例的数据，撤销本段提交即可回到上一验收点，已写入的资料原样保留。

### 第一阶段　让中期业务直接使用中期 Store

完成第 3.1 节。让原有中期业务只依赖各自用到的 Store，无须为了休眠或复活一条记忆再提供 Profile。书库开闭暂留原处，开发线的装配与挂载范围不变。

用[中期存储测试](../../tests/unit/memory_library/mid_term/)守护休眠后退出检索、复活后重新可见、删除与变更通知。[生命周期集成测试](../../tests/integration/test_lifecycle.py)经垃圾回收验证低活跃记忆在同一份记录系统内休眠。同步适配检索、生成和[路由绑定](../../tests/unit/patchouli/runtime/test_route_bindings.py)的现有覆盖，核对 Workspace 归属和删除结果。

### 第二阶段　独立验证空书库和仅装入 Profile 的书库

完成第 2、3.2、3.3 节及第 4.2 节的书库健康报告。开发线仍由原入口提供 Profile，不启动新书库。此时可以单独验收书库的构造、开闭及与旧装配的分离。撤销本阶段只恢复旧装配代码，第一阶段的业务依赖不变。

- 按第 2.2 节验证空书库和仅装入 Profile 的书库，再核对重复开闭安全，按原目录重新装配也能读回。
- 在临时目录放入无法解码的旧归档和中期文件。验证两种书库的构造、开闭和健康检查，以及装入 Profile 后的读写都不访问这些文件，不创建中期或 Artifact 数据，不连接 Qdrant。验收不依赖迁移成功或迁移标记。
- 按新契约调整[运行时测试](../../tests/unit/patchouli/runtime/test_core.py)、路由绑定、[路径隔离夹具](../../tests/conftest.py)和受影响的存储测试。撤下自动迁移与旧开馆顺序的断言。用现行格式的记录与受控索引复核第一阶段的业务行为和索引对账，确认开发线仍未挂载中期路由。

### 第三阶段　开发线由书库提供 Profile

完成第 4 节的实际接入。书库参加真实启停，话题、短期和隔离的中期能力保持各自原有行为。撤销本阶段即可恢复由运行时直接构造 Profile 存储，文件位置和内容不变。

- [管理服务](../../tests/unit/patchouli/application/test_agent_profile_management_service.py)和[解析测试](../../tests/unit/patchouli/services/test_profile_resolution.py)分别守护文件操作与别名、停用、缺失、非法配置等结果。离线提示沿用[提示词测试](../../tests/unit/prompts/test_system_prompt.py)。
- 在正常停止、启动被取消、路由挂载失败和清理出错时核对入口卸载、资源释放及错误传播。保留话题重交、短期停用与开库失败时话题仍可工作的既有覆盖。

在[系统启停测试](../../tests/unit/patchouli/test_patchouli_system.py)中用 `_system(tmp_path, bus)` 构造实例，启动后调用 `await check_profiles(system, bus)`。两个 Store 指向同一目录也能读回文件，因此先确认运行时和书库持有同一个对象，再经公开路由核对行为。

```python
async def check_profiles(system: PatchouliSystem, bus: GlobalSystemBus) -> None:
    library = system.runtime.memory_library
    assert library.agent_profiles is not None
    assert system.runtime.agent_profiles is library.agent_profiles
    assert (await library.check_storage_health()).healthy
    assert await bus.request(PatchouliRoutes.STORAGE_AVAILABLE) is False

    await bus.request(PatchouliRoutes.AGENT_PROFILE_CREATE, "scribe", {"persona": "记录结论"})
    profile = await bus.request(PatchouliRoutes.GET_AGENT_PROFILE, "scribe")
    assert profile.persona == "记录结论"
```

随后直接修改临时目录中 `agents/scribe.md` 的正文，保留文件头。再次按别名解析，停止后用同一目录重启再解析，两次均应读到新正文。重启时不再执行创建请求。

### 整体验收

以没有中期服务的真实 Patchouli 装配串起 Profile 修改、话题提交、停止、重启与原样重交。确认 Profile 可见、原文只追加一次、离线提示的依据不变，Artifact 目录、中期记录、旧归档和待生成工作文件均未触碰。对照实施起点核对包分层、总线路由类型及 PR 快速测试结果。收尾时按 `updates` 区分书库已接管的 Profile、仍独立开闭的话题与短期库，以及仅保留实现的中期路径，撤下首次开馆自动迁移的说明。

## 6. 实施与收尾记录

实施起点为 `dev/memory-redesign` 的 `04d05559`。

### 第一阶段　已验收（`1c42c0d7`）

检索、生成、生命周期、垃圾回收和删除绑定直接使用同一份 `MidTermMemoryStore`。书库开闭与开发线挂载范围不变，无设计偏差。

- 定向测试 264 项通过。另用临时 SQLite 与内存索引经局部总线验证创建、读取、休眠后不可见、复活与删除，未创建 Profile 目录。包分层、路由类型、Ruff 和 Black 检查通过。
- 离线快速集从起点的 3974 项通过增至 3976 项通过，覆盖率为 94.92%。两次失败的都是同样的 9 项 Workspace 测试，原因是测试仍预期执行预检索。另有 1 项 POSIX 权限测试在 Windows 跳过。
- 系统 E2E 夹具在起点与本阶段均因导入已移除的 `short_term.jsonl_storage` 无法收集。本阶段只适配其中的中期依赖。

### 第二阶段　按修订稿重新实施，已验收（`11d84e47`）

`c603f521` 撤销了 `c811730b`，回退提交的文件树与 `1c42c0d7` 相同。回退后书库、Profile、中期业务、Patchouli 启停与分层等 312 项定向测试通过。这些结果只验证回退基线。

书库只接收可选的 `AgentProfileStore`。已撤去 `LibraryStorage`、中期和 Artifact 的书库装配、启动迁移与 `import_legacy`。隔离的引擎、使魔和路由直接使用传入的 Store。开发线仍由运行时直接提供 Profile，未启用中期记忆。没有改动实例数据或配置文件，也未实施 Lab 工具。撤销 `11d84e47` 即可恢复到回退基线。

- 516 项定向测试通过。空书库与仅装入 Profile 的书库支持重复开闭，健康报告的组件均为空。另用临时目录核对开闭和健康检查没有文件或网络访问，两种入口均能读回已保存的 Profile，旧记录与归档保持原样。
- 用临时 SQLite、内存索引和文件式 Artifact 单独验证中期局部路由的创建、读取、对账、休眠、复活、删除与故障报告。包分层、路由类型、Ruff 和 Black 检查通过。
- 离线快速集 3964 项通过，覆盖率 94.98%。撤下自动迁移及旧书库测试、改写健康检查后，较第一阶段净少 12 项。仍有相同的 9 项 Workspace 预检索测试失败，Windows 跳过 1 项 POSIX 权限测试。系统 E2E 仍因缺少 `short_term.jsonl_storage` 无法收集。

### 第三阶段　已验收（`7d8d3501`）

运行时只把 Profile 目录交给书库，管理与别名解析共用书库提供的 `AgentProfileStore`。系统先开馆，再启动话题运行时，卸下公共入口与局部路由后闭馆。话题与短期库仍独立开闭，中期记忆保持隔离。无设计偏差。撤销本阶段提交即可恢复第二阶段的装配，Profile 文件无需转换。

- 555 项定向测试通过，覆盖 Profile 管理与解析、开馆失败、启动取消、路由挂载失败、清理故障、重启重交、离线提示和包分层。路由类型、Ruff 和 Black 检查通过。
- 在临时目录用真实 Patchouli 和全局总线创建、更新并手改 Profile，下一次解析及重启后都读到新正文。原样重交后话题仍只有一轮。书库健康，公开记忆可用性为假。SQLite 只用于话题索引及其重建文件，未访问中期记录、旧归档、Artifact 或待生成工作文件。
- 离线快速集 3966 项通过，覆盖率 94.99%。失败的 9 项 Workspace 预检索测试与第二阶段相同，Windows 跳过 1 项 POSIX 权限测试。系统 E2E 仍因缺少 `short_term.jsonl_storage` 无法收集。

### 整体验收

三个阶段均经 owner 验收。组合后的系统复跑了上面的重启与重交场景、555 项定向测试和静态检查。文件与网络访问记录只见话题库使用 SQLite，未访问受保护的旧资料、Artifact 或生成工作文件，也没有网络连接。

从 `04d05559` 导出隔离副本，与 `7d8d3501` 分别核对包分层、总线路由类型与离线快速集。分层与类型检查均通过，离线快速集通过数从 3974 变为 3966，覆盖率从 94.91% 变为 94.99%。9 项失败的用例名与错误、1 项跳过的用例与原因逐项一致。两端系统 E2E 均在同一处缺少旧短期模块。没有发现本次改动引入的回归。旧中期资料的离线转换独立保留为草稿。
