---
title: Agent Profile 的独立装配与管理
status: active
owner: patchouli
scope: agent-profile-independent-assembly-and-management
code_paths:
  - configs/config.yaml
  - src/hivememory/config/patchouli.py
  - src/hivememory/components/bus/async_bus.py
  - src/hivememory/patchouli/system.py
  - src/hivememory/patchouli/runtime.py
  - src/hivememory/patchouli/contracts/public_routes.py
  - src/hivememory/patchouli/contracts/errors.py
  - src/hivememory/memory_library/library.py
  - src/hivememory/core/models/agent.py
  - src/hivememory/workspace/capability/root/agent_profiles.py
  - src/hivememory/workspace/resolution/profile.py
  - src/hivememory/system/assembler.py
  - src/hivememory/system/system.py
  - src/hivememory/server/app.py
related_docs:
  - docs/ideas/patchouli-minimal-architecture.md
  - docs/workspace/identity-and-authorization.md
updates:
  - docs/patchouli/README.md
  - docs/patchouli/memory-library.md
  - docs/patchouli/generation.md
  - docs/patchouli/retrieval.md
  - docs/contracts/routes-and-events.md
  - docs/contracts/subsystem-contracts.md
  - docs/contracts/error-model.md
  - docs/workspace/capability.md
  - docs/system/composition.md
  - docs/system/configuration.md
  - docs/system/application-services.md
  - docs/help/configuration.md
  - docs/help/desktop-client.md
  - docs/frontend/desktop-client.md
  - docs/PROJECT.md
  - docs/ROADMAP.md
last_reviewed: 2026-12-23
---

# Agent Profile 的独立装配与管理

## 1. 用一份图纸检验第一项业务

管理者创建一份 `reviewer` 图纸。重启后，执行者按别名取得这份图纸。管理者随后停用它，管理列表里仍能看到并编辑它，执行端再次解析时却必须明确拒绝。两边读取同一份资料，各自得到符合用途的结果。

目前 [Patchouli 的空装配](../patchouli/README.md#当前实现空装配)已经能独立启停。[管理入口](../../src/hivememory/workspace/capability/root/agent_profiles.py)和[读取视图](../../src/hivememory/workspace/resolution/profile.py)仍在，但它们请求的[公开路由](../../src/hivememory/patchouli/contracts/public_routes.py)没有处理者，书库也没有 Store。[空实例测试](../../tests/unit/patchouli/test_system.py)验证了借用总线与开馆中断的收尾，还没有在挂载业务路由之后验证过这些约束。

Profile 按次读写文件，无须话题、三级记忆或模型服务。用它验证[最小架构](../ideas/patchouli-minimal-architecture.md#3-一项业务能力怎样加入)能否增减一项完整业务。只装配 Profile 时，独立程序与完整宿主都能完成上述操作。去掉这项能力再装配，系统回到空书库，不访问 Profile 目录、不挂载相关路由，已有文件留在原处。

## 2. 同一份资料怎样供管理和执行使用

Profile 全局共用。管理请求经 Workspace root API 授权，执行者的解析和 CALL 沿用各自的[授权与准入规则](../workspace/identity-and-authorization.md)。创建图纸不会赋予 Agent 进入任何 Workspace 或执行操作的权限。

管理与解析都走同一条路径。公开 API 按现有签名接收请求，通过类型化的局部路由交给同一个 `AgentProfileFamiliar`。使魔只持有 `AgentProfileStore`，无需领域运行时、引擎或缓存。公开 API 不持有使魔或存储。两级路由都能在运行时解析参数类型。全局路由不增加 `IdentityScope` 或 Workspace 参数。

| 公开路由 | 使魔执行的业务与调用方取得的结果 |
|:---|:---|
| `AGENT_PROFILE_CREATE` | 用给定的 ID 和字段构造完整图纸，遗漏的字段沿用 `AgentProfile` 默认值。新建成功返回 `StoredAgentProfile`，重名以 `AgentProfileExistsError` 拒绝 |
| `AGENT_PROFILE_UPDATE` | 先读原图纸，只合并请求给出的字段，校验完整结果后替换，返回 `StoredAgentProfile`。ID 不可改，缺失抛 `ResourceNotFoundError`，损坏时不以默认值补写 |
| `AGENT_PROFILE_LIST` | 交出按 ID 排序的全部有效自定义图纸及保存时间，含停用的图纸 |
| `AGENT_PROFILE_DELETE` | 按 ID 删除自定义图纸，返回是否实际删除。保留 [HTTP 入口](../../src/hivememory/server/routers/agents.py)对未删除的处理 |
| `GET_AGENT_PROFILE` | 解析执行用的 `AgentProfile`，不交付保存时间。别名缺省、为空白或指定 `default`、`omni_doll` 时，每次返回内置图纸的独立副本，无须查库 |

**图纸有效与允许执行是两个判断。** 自定义图纸缺失时，解析抛 `ResourceNotFoundError`。读到损坏或停用的图纸时，使魔抛 [`ProfileResolutionError`](../../src/hivememory/patchouli/contracts/errors.py)，携带对应别名和 `invalid_config` 或 `profile_disabled`。三种情况都不回退到内置图纸。停用后仍可管理，改回启用后下次解析立即生效。

## 3. 配置怎样决定装配

**是否装配由业务配置段里的开关决定。** [`PatchouliConfig`](../../src/hivememory/config/patchouli.py) 的 Profile 配置段显式给出 `enabled`，默认关闭，改动后重启生效。关闭时不访问 Profile 目录，不挂载相关路由，目录设置照常保留，再次打开仍使用原目录。这个开关针对整项业务，单份图纸的 `AgentProfile.enabled` 只决定它能否用于执行。

**存储设置集中在书库自己的配置里。** `PatchouliConfig` 内嵌一份 `MemoryLibraryConfig`。每个库在其中有一个小节，只写它的位置和介质参数，不放开关。Profile 的小节给出图纸目录。宿主和独立调用方仍然只交给 Patchouli 一个配置段。

```yaml
patchouli:
  agent_profiles:
    enabled: false
  memory_library:
    agent_profiles:
      root_dir: ".hivememory/agent_profiles"
```

采用上面的配置键和默认值。相对目录从工作目录（数据根）解析。缺省配置仍能得到空装配，随仓库提供的配置也保持关闭。沿用现有配置加载入口，不增加旧键别名，不搬动文件。已有图纸可直接指定原目录。现有的 `patchouli.storage` 和 `patchouli.llm` 保持原状。

### 3.1 按业务逐项装配

[宿主](../../src/hivememory/system/assembler.py)和独立程序都用 `PatchouliSystem(config, global_bus)`。门面把自己的配置段交给 [`PatchouliRuntime`](../../src/hivememory/patchouli/runtime.py)，运行时先把完整的 `MemoryLibraryConfig` 交给空书库，再逐项装配启用的业务。**开关只在该业务的装配处判断一次。** 填好目录本身不会让书库创建 Store。

以 Profile 为例，以下示意装配顺序，省略路由绑定细节。

```python
class PatchouliRuntime:
    def __init__(self, config: PatchouliConfig) -> None:
        self.local_bus = AsyncSystemBus()
        self.memory_library = MemoryLibrary(config.memory_library)

        if config.agent_profiles.enabled:
            store = self.memory_library.add_agent_profiles()
            self.agent_profiles = AgentProfileFamiliar(store)
            # 绑定使魔的局部路由，准备公开 API 及其路由，交给门面挂载。
```

[`MemoryLibrary.add_agent_profiles()`](../../src/hivememory/memory_library/library.py) 从书库自己的配置取出 `agent_profiles.root_dir`，构造 `FileAgentProfileStorage` 并经端口注入 `AgentProfileStore`。书库持有并直接返回这个 Store，运行时将它交给使魔。关闭整项能力时跳过整个分支，不创建占位组件。书库、使魔和请求处理路径都无须再检查业务开关。

### 3.2 装配结束后固定本次实例的组成

- **同一份书库只装配一次同一种 Store。** 重复添加是装配错误，书库用已有的 Store 字段检查并拒绝，不能替换使魔已经取得的实例。每项业务只声明自己直接拥有的存储。其他业务需要 Profile 时经局部总线请求，未装配时明确失败。
- **构造阶段只建立依赖。** 不访问磁盘、打开连接、启动线程或在借用的全局总线上挂载路由。构造中途失败可以直接放弃本次实例，不留下需要调用方收尾的外部资源。
- **添加 Store 的调用只出现在 `PatchouliRuntime` 构造期间。** 同一实例重新启停仍使用原有组件。改变选择须重新构造运行时，闭馆也不允许增删 Store。

通过装配入口和依赖传递限制谁能添加 Store。本次不引入独立的装配状态机、通用注册表、按需懒创建或运行时装卸机制。

## 4. 怎样保存一份图纸

假设管理者手改 `reviewer.md` 时写坏了 frontmatter。列出图纸仍应看到其他有效记录，按 ID 读它要报告损坏，新建同名图纸却必须被拒绝。**记录占用着 ID，即使内容已经无法解析。** 更换存储介质后，这三项行为也要保持一致。

### 4.1 Store 定义持久化语义

`AgentProfileStore` 向使魔提供五个操作。新建与替换都接收完整的[图纸模型](../../src/hivememory/core/models/agent.py)。局部修改的合并、内置别名的解析与执行资格判断都留在使魔。下面两段示例展示整份计划完成时的接口，省略读写方法体和项目内导入。

```python
class AgentProfileStore:
    def __init__(self, storage: AgentProfileStoragePort) -> None:
        self._storage = storage

    def get(self, agent_id: str) -> StoredAgentProfile | None: ...
    def list(self) -> list[StoredAgentProfile]: ...
    def create(self, profile: AgentProfile) -> StoredAgentProfile: ...
    def replace(self, profile: AgentProfile) -> StoredAgentProfile: ...
    def delete(self, agent_id: str) -> bool: ...
```

- `get` 只在记录缺失时返回 `None`。单份资料损坏抛 `InvalidAgentProfileError`。停用不影响读取。
- `list` 枚举 ID，按 ID 排序并逐项读取。记录已经消失则跳过，遇到 `InvalidAgentProfileError` 则记录标识与原因码后跳过，不记录正文。其他读取故障向上传播。
- `create` 保证新建不覆盖，`replace` 保证只替换已有记录。Store 将端口报告的占用或缺失分别转成 `AgentProfileExistsError`、`ResourceNotFoundError`。使魔不先查 `exists` 再调用无条件保存。
- `delete` 根据合法的自定义 ID 删除，无须先解析内容。找不到返回 `False`，确实删掉才返回 `True`。读写故障不能解释成缺失。

### 4.2 Store 声明端口，Storage 实现端口

`AgentProfileStoragePort` 与 Store 一起定义在 `memory_library` 内。Store 只依赖这份契约，不读取配置、不选择介质。书库负责选择具体实现。端口传递 ID、完整图纸和保存结果，不传路径、Markdown 或 YAML 对象。

```python
from abc import ABC, abstractmethod


class AgentProfileStoragePort(ABC):
    @abstractmethod
    def list_ids(self) -> tuple[str, ...]: ...

    @abstractmethod
    def read(self, agent_id: str) -> StoredAgentProfile | None: ...

    @abstractmethod
    def insert(self, profile: AgentProfile) -> StoredAgentProfile | None: ...

    @abstractmethod
    def replace(self, profile: AgentProfile) -> StoredAgentProfile | None: ...

    @abstractmethod
    def delete(self, agent_id: str) -> bool: ...
```

`list_ids` 枚举已占用的 ID，无须排序或预先解析内容。`read` 只在没有记录时返回 `None`。两种写入都在介质侧检查各自的前提，成功时交回实际保存的图纸与保存时间。`insert` 返回 `None` 只表示该 ID 已占用，`replace` 返回 `None` 只表示原记录已不存在，两种情况均未写入。删除按实际结果返回布尔值。

### 4.3 文件如何读写

**文件实现 `FileAgentProfileStorage(AgentProfileStoragePort)` 负责格式和介质操作。** 每份自定义图纸保存成 `<root_dir>/<agent_id>.md`。ID 取自文件名，正文为 `persona`，frontmatter 只允许 `title`、`summary`、`model`、`temperature`、`top_p` 和 `enabled`。`saved_at` 取文件修改时间（UTC）。每次读盘，手改或修复的内容下次读取即生效。

提交字段与文件解码后的字段共用一套严格校验。自定义 ID 必须匹配 `[a-z0-9_-]{1,60}`，排除 `default`、`omni_doll` 和保留的 `system`。使魔按此规则拒绝用保留名管理图纸，存储侧在构造路径前核对标识。缺少 ID 的图纸不能保存。未知字段、将 `temperature` 写成字符串等不合格输入按[已有错误契约](../../src/hivememory/core/errors/resources.py)抛 `InvalidAgentProfileError`。frontmatter 不得覆盖文件名或正文。

**格式不符的 ID 按缺失处理，保留名文件按不合格处理。** 格式不符的 ID 不对应任何图纸，存储侧不为它构造路径，`read` 返回 `None`，`delete` 返回 `False`。按这样的别名解析因此抛 `ResourceNotFoundError`，删除则报告未删除。手工放入的保留名文件（例如 `default.md`）属于资料不合格，原因码为 `invalid_agent_id`，列举时记录后跳过。

**新建不覆盖与只替换已有，都在一次同步调用内核对并写入。** 写入前确认序列化结果能按同一规则读回。`insert` 先核对目标不存在，`replace` 先核对目标存在，前提不成立就不写。核对与写入之间不让出事件循环。写入使用同目录临时文件原子替换，替换失败保留原文件并清理临时文件。现有 [`write_atomically`](../../src/hivememory/config/files.py) 会替换目标，新建时须先核对再调用。不使用文件系统级的独占创建。核对之后由其他进程或编辑器写入的同名文件可能被覆盖，属于[第 5 节](#5-何时能访问何时需要开闭)不承诺的情形。

单个文件的编码、格式或字段损坏按资料不合格处理，保留原文件供手动修复。目录或介质读写故障分别报告 [`StorageReadError` 或 `StorageWriteError`](../../src/hivememory/core/errors/storage.py)，保留原始原因。写入后无法确认结果也按写入失败报告，不自动重写。

## 5. 何时能访问，何时需要开闭

**书库统一开闭，具体存储只管理实际取得的资源。** [`MemoryLibrary`](../../src/hivememory/memory_library/library.py) 仍有异步 `open()` 和 `close()`。Profile 每次操作自行打开并释放文件，Store、Port 和文件实现都不增加空的开闭方法、`opened` 标志或逐次启停检查。将来确有常驻资源的库由书库协调其 Store 开闭，Store 经自己的端口管理 Storage。本次不建立通用生命周期协议。

空书库和只装配 Profile 的书库开闭时都不扫描、创建或探测目录。目录尚不存在时，`list()` 返回空列表，`get()` 返回 `None`，`delete()` 返回 `False`，首次新建按需建目录。配置的位置是普通文件或访问权限不足时，在实际访问时报告存储故障。开馆成功不保证每份图纸都可读。

[门面](../../src/hivememory/patchouli/system.py)负责业务可以被调用的时段。

1. **启动。** 先开馆，再挂载本实例选中的公开路由。`PatchouliRoutes.ALL` 是契约清单，不用来批量挂载。[总线](../../src/hivememory/components/bus/async_bus.py)注册同名路由会覆盖处理者，挂载前需检查本批名称，已占用则启动失败并保留原处理者。运行中重复启动无效果。
2. **正常停止。** 先撤下本实例挂载的入口，保留局部依赖直到已接纳的访问结束，再闭馆。未启动、重复停止和同一实例再次启动均安全。门面不关闭借用的总线。
3. **启动失败或取消。** 即使只挂上部分路由，也要撤销本次挂载并闭馆。保留原始失败或取消，清理再失败时单独记录。宿主随后再次停止不得影响其他使用方。

沿用[单进程、低频操作的约束](../architecture/decisions/0002-unique-identities-and-minimal-concurrency.md)。两级路由是异步入口，Profile 的本地文件操作同步完成。从接到请求到最后一次使用库，中途没有让出事件循环的等待点，同一循环内的停机或另一次修改无法插入。无需增加队列、后台线程或在途计数。大目录枚举会占用事件循环，本次不承诺多进程写入或与外部编辑器同时修改时的冲突合并。

健康检查只报告装配与运行状态。空装配仍为 `empty`，选中 Profile 时区分运行中与未运行，不访问目录，不声称模型已就绪。

## 6. 交付边界与分阶段验收

一份 PR 只接通第 2 节的五条公开路由。两阶段都经正式装配和真实总线验证，测试不代为注册 Profile 处理者。各阶段独立验证、提交并等 owner 验收，按[测试归属规则](../governance/testing/test-design-standards.md#4-测试归属去重与演进)把规则的完整用例放在作出判断的层。

### 6.1 第一阶段，独立创建与解析

接入配置、逐项装配、书库、存储端口与文件实现、使魔和两级路由。先实现 Store 的 `get`、`create` 和端口的 `read`、`insert`，只开放 `AGENT_PROFILE_CREATE`、`GET_AGENT_PROFILE`。列举、修改与删除留到第二阶段，不预留空实现。

同时解除 [Server](../../src/hivememory/server/app.py) 启动时经 [HiveMemorySystem](../../src/hivememory/system/system.py) 发起的预设写入。移除启动调用、对应的 Server 辅助函数和 `HiveMemorySystem.seed_preset_agent_profiles`，连同只验证这个方法的测试。不挂载 `AGENT_PROFILE_SEED_PRESETS`。启动时不再生成或修改预设文件，也不写入首次部署标记，数据根里已有的预设文件和标记保持原样。保留已有契约声明、配置键 `system.preset_agent_profiles_marker` 和[删除记忆数据](../../src/hivememory/server/__main__.py)时对标记的清理，预设分发另议。

- **文件与使魔。** 用临时目录验证首次新建、严格校验、时间戳、同名保护和手改后读回。损坏的同名文件仍逐字保留。用使魔验证内置副本及缺失、损坏、停用三种解析结果。
- **装配与启停。** 扩展[独立入口测试](../../tests/unit/patchouli/test_system.py)。验证构造与启停不触盘、拒绝重复添加、开馆后才挂载、停止后路由消失、同实例可重启。覆盖路由重名、挂载中断与开馆取消，借用总线上原有处理者仍可调用。
- **实际使用。** 独立实例创建 `reviewer`，停止后保留目录设置，关掉业务重新装配。此时不访问目录，连内置解析也按路由未注册失败。再次启用并构造新实例，按别名读回原图纸。核对[宿主空装配](../../tests/unit/system/test_assembler.py)和 [Server 启停](../../tests/unit/server/routers/test_app_lifespan.py)，同步调整预设步骤的断言，保留中断收尾覆盖。

撤销本阶段提交可回到空装配。图纸文件留在原目录，不需回迁。

### 6.2 第二阶段，补齐管理并核对宿主

补齐 Store 与端口的其余方法，接通 `AGENT_PROFILE_UPDATE`、`AGENT_PROFILE_LIST`、`AGENT_PROFILE_DELETE`。

- **文件与使魔。** 验证列举排序、单份损坏隔离、目录故障传播、局部修改保留其余字段、不可改 ID、替换失败原件不变、缺失不补建及删除结果。
- **宿主。** 用正式组合根启动仅启用 Profile 的 Patchouli。经 Workspace root API 创建并修改图纸，经现有读取视图取得修改结果。停用后管理列表仍可见，执行解析明确拒绝。重新启用后可解析，删除并重新装配后仍报告缺失。授权留在原入口，沿用现有 CALL 授权测试。

撤销本阶段提交恢复阶段一的创建与解析能力，文件格式不变。回退代码不会撤销已完成的用户修改或删除，验收只使用临时数据。

### 6.3 整份 PR 的验收

独立程序和完整宿主使用同一套生产装配完成第 1 节的场景。关闭 Profile 后恢复空装配，启用时恰好开放五条路由。两级处理者的参数标注可解析，宿主启动中断后没有残留路由。核对[包分层](../../tests/unit/architecture/test_package_layers.py)、授权边界与[宿主中断收尾](../../tests/integration/system/test_startup_interruption.py)。全程无需为 Patchouli 提供模型、Qdrant、话题或三级记忆。

保留现有模型字段，[统一模型选择](../todo/agent-profile-model-selection.md)另行处理。不接入模型预热、话题、记忆生成与检索，不以真实对话、桌面端可用或 Lab 恢复为验收条件。其他能力的开关与依赖、正式发布时的默认启用策略另行确定。

## 7. 实施与收尾记录

从 `c0de8f79` 开始，在 `feat/agent-profile-independent-assembly-and-management` 分支上实施。

### 阶段一（owner 于 2026-12-23 验收）

启用 Profile 后，独立实例与完整宿主都能经公开路由创建图纸，并按别名解析。默认关闭，此时仍是空装配。Server 启动时不再写入预设，已有的预设文件与标记保持原样。列举、修改与删除在本阶段没有挂载，请求它们以路由未注册失败。

实施时确定的细节：

- 使魔在 `patchouli/services`，公开 API 在 `patchouli/application`，局部路由声明在 `patchouli/contracts/local_routes.py`。运行时不保留使魔的字段，它由局部总线上的处理者持有。
- 门面用总线已有的 `list_routes()` 检查占用，用 `RouteBinding` 携带待挂载的路由，总线没有改动。每条路由先记下再注册，注册途中出错也会撤下。
- 装配了业务的实例未运行时，健康状态为 `stopped`，运行中为 `ok`。
- `InvalidAgentProfileError` 的 `unreadable` 只表示文件不是 UTF-8 文本。打不开或读不出文件属于存储故障。
- YAML 中写法像日期却不成立的值（如 `2001-99-99`）按 `invalid_frontmatter` 处理。正文含无法编码为 UTF-8 的字符时拒绝保存。图纸目录的位置是普通文件时报告存储故障，Windows 只报告找不到路径，因此单独核对。
- 正文的 CRLF 保存为 LF。`create` 返回按保存内容读回的图纸，与随后解析的结果一致。
- 移除预设写入后，Server 从系统启动完成到开始接单之间没有等待点，`test_app_lifespan.py` 中在该处取消的用例随之删除，其余中断用例保留。

验证：离线快速集单元 2156 项、集成 447 项通过，1 项跳过，ruff、black、mypy 与版本检查通过。在源码副本中逐个植入的 30 处缺陷均被发现。在临时数据根以桌面模式运行真实进程，启用时创建返回 201，重名 409，保留名 422，目录中只有新建的文件。关闭时已有图纸与标记不变，两次都以退出码 0 结束。宿主启动中断时启用 Profile 的情形留到阶段二与整份 PR 的验收。

### 阶段二（已实现并验证，等待 owner 验收）

补齐列举、修改与删除。启用 Profile 时恰好开放第 2 节的五条公开路由，独立实例与完整宿主都能完成第 1 节的场景。

实施时确定的细节：

- 新建与替换在文件实现中共用一段写入流程，只有“目标应当存在与否”的前提不同。
- 用 `default`、`omni_doll` 或 `system` 修改、删除时，以 `invalid_agent_id` 拒绝，HTTP 返回 422。格式不符的 ID 仍按缺失处理，返回 404。手工放入的保留名文件只能手动移除。
- Windows 文件名不区分大小写，按 `reviewer` 会读到手工放入的 `Reviewer.md`。列举时同样把它算作 `reviewer`，管理与执行看到的是同一批图纸。
- 不能做标识的文件名在列举时略过，不记日志。损坏的文件与保留名文件记录标识和原因码。
- 修改没有给出任何字段时照常替换，保存时间随之更新。

验证：离线快速集单元 2174 项、集成 449 项通过，1 项跳过，ruff、black、mypy 与版本检查通过。宿主用例经正式组合根、认证网关与 root API 管理图纸，再从读取视图取得结果。启动中断的三种情形改为启用 Profile，中断前公开路由已挂载，收尾后总线为空。在源码副本中逐个植入的 30 处缺陷均被发现，包括在读取与替换之间让出事件循环。真实进程上经 HTTP 核对了新建、修改、停用、列举与删除，以及各自的拒绝结果。关闭 Profile 时开放的路由数为 0，已有文件不变。

各事实文档对空装配、预设写入与配置键的描述，留到整份计划收尾时更新。
