---
title: Workspace
status: current
owner: workspace
scope: workspace-subsystem-positioning-boundaries-and-document-index
code_paths:
  - src/hivememory/workspace/
  - src/hivememory/core/models/identity.py
  - src/hivememory/core/models/workspace.py
  - src/hivememory/core/access.py
  - src/hivememory/system/assembler.py
  - src/hivememory/system/system.py
related_contracts:
  - docs/contracts/subsystem-contracts.md
  - docs/contracts/routes-and-events.md
  - docs/contracts/mtp.md
  - docs/contracts/error-model.md
related_ideas:
  - docs/ideas/ae2-hivememory-architecture-analogy.md
  - docs/ideas/fifth-generation-architecture.md
related_docs:
  - docs/architecture/overview.md
  - docs/architecture/boundaries.md
  - docs/architecture/data-model.md
  - docs/system/composition.md
  - docs/components/runtime-and-bus.md
last_reviewed: 2026-12-26
---

# Workspace

Workspace 是资源归属和访问的边界。`workspace` 包负责准入、操作授权和任务进程，也提供会话、读取视图与附件工作集。它由 System 装配，与 Gateway、Patchouli 和 Alice 同层。

## 1. 资源归属与系统分工

**话题、记忆和来源资料属于各自的 Workspace，管理这些资源的系统属于 Patchouli。** 两个 Agent 先后在同一 Workspace 里讨论一项实验。换人接手不改变话题的归属，话题系统仍负责把交互写到正确的位置。另一 Workspace 即使共用这套系统，也不能凭话题标识读到原文。

用户拥有 Workspace，Agent 以使用者身份进入。Agent 图纸按实例全局管理，和话题共用书库也不会因此归入某个 Workspace。会话和附件则既属于相应的 Workspace，也由 `workspace` 包中的服务管理。

资源归属的取舍见 [ADR-0006](../architecture/decisions/0006-resource-ownership-and-workspace.md)，Agent 与工作身份的区别见 [ADR-0007](../architecture/decisions/0007-agent-and-actor-identity.md)。

## 2. 在总体架构中的位置

同一进程中的 Workspace 共用总线、调度器和子系统实例。使用者发起操作时，Workspace 检查操作权限。业务系统交付资源时，再核对资源归属与可见性。一次操作的 `IdentityScope` 不会随记录或后台任务长期保存。见 [ADR-0008](../architecture/decisions/0008-resource-access-and-authorization.md)。

任务进程为主线程读取图纸时，按系统身份授权。Agent 发起 CALL 时，按调用方的工作身份授权。两条路径共用 Workspace 的图纸读取器，最终由 Patchouli 解析图纸。

```mermaid
flowchart LR
    TASK["任务进程准备主线程"] --> ROOT["系统阶段授权"]
    CALL["Alice 发起 CALL"] --> ENTRY["Workspace 操作入口"]
    ENTRY --> ACTOR["按调用方授权"]
    ROOT --> PROFILES["Workspace 图纸读取器"]
    ACTOR --> PROFILES
    PROFILES --> BUS["全局总线"]
    BUS --> PA["Patchouli 图纸系统"]
```

读取图纸后，仍需检查被调用方能否进入该 Workspace。不同调用方怎样共用能力，见 [ADR-0009](../architecture/decisions/0009-workspace-capabilities-and-resource-operations.md)。[Patchouli 当前实现](../patchouli/README.md#当前实现)还支持独立接收交互，宿主尚未接通整轮交付和正式记忆后端。

## 3. 职责与非职责

workspace 负责：

- **认证入口与访问检查**：两阶段认证的编排与 Workspace 准入、逐次的操作授权（[认证与访问登记](./authentication.md)、[身份与授权](./identity-and-authorization.md)）；
- **能力层**：只供保留 `system` 的 root API 与只经操作入口供 actor 使用的 actor API；操作入口服务执行线程的线程提交与 MCP 入口的请求级提交（[能力层](./capability.md)）；
- **任务进程**：唯一注册入口、进程表与 chat 任务进程的四阶段编排，含 CPU 分配与交互记录封口（[任务进程](./task-process.md)），以及 Actor 阶段内的执行线程（[执行线程](./execution-threads.md)）；
- **会话资源**：ConversationSession 与 CPU 中立的压缩检查点（[会话资源](./sessions.md)）；
- **读取视图与写入意图**：完整原子的派生缓存、Profile 读取、引用解析、写入意图登记（[读取视图与写入意图](./read-view-and-write-intents.md)）；
- **WorkspaceAsset**：进程内资产 working set、上传与解析交接（[WorkspaceAsset](./assets.md)）。

workspace 不负责：

- 话题、记忆和来源资料的存储与加工。这些业务系统属于 Patchouli，读写时仍要核对资源归属。
- 调用来源的接入登记与 Principal authentication：属于 System，经 `core.access.PrincipalAuthenticator` 端口注入；
- Agent loop、MTP 解释与 CALL 编排：属于 Alice，workspace 只经 CPU 端口调用执行者；
- 入口分析：Gateway 只产生 `GatewayDecision`；
- 外部交互回流由 System 的 [Import Bus](../system/import-bus.md) 负责，无须创建 Workspace 任务进程。

## 4. 包结构与依赖规则

| 位置 | 内容 |
|:---|:---|
| `authentication.py`、`authorization.py`、`registry.py` | 认证网关与 `WorkspaceAuthenticator`、无状态的 `WorkspaceOperationAuthorizer`、Workspace Actor 访问注册表 |
| `capability/root/`、`capability/actor/`、`capability/operations.py`、`capability/backing.py` | root API、actor API、操作入口 `WorkspaceOperationEntry`、两个 API 面共享的读取 backing |
| `process/`、`thread_ports.py` | 注册入口与进程表、进程状态容器、执行器、CPU 分配、线程表与线程管理、交付与事件投影；能力层使用的线程端口 |
| `contracts/` | 其他子系统可导入的唯一入口：CPU 输入与结果、CPU 端口、线程描述、线程句柄与执行线程、操作请求、入口与提交函数协议、会话与写入意图的错误 |
| `sessions/` | 会话服务 |
| `read_view.py`、`cache/`、`resolution/`、`intents/` | 读取视图、派生缓存与失效代次、记忆与 Profile 读取器、写入意图登记 |
| `assets/` | WorkspaceAssetStore、解析交接与上传接收 |

`contracts` 子包是其他 L3 子系统可以导入的唯一入口（分层规则只允许 L3 子系统之间导入对方的 `contracts`），只依赖 `core` 与本包公共契约，由 `tests/unit/architecture/test_workspace_boundaries.py` 守护。workspace 中 `process` 以外的模块不得导入 `process`：root API 的请求不建进程，能力层与共享设施必须在没有进程时同样可用，因此不能依赖进程；能力层需要的线程解析经组合根注入的线程端口完成。

## 5. 生命周期

### 5.1 启动

System 的启动顺序为 `Gateway -> Patchouli -> Alice -> Scheduler`；Import Bus 没有启动步骤，也不向调度器登记维护任务。workspace 没有单独的启动步骤：认证网关、能力层、读取视图、会话服务、进程表与 WorkspaceAssetStore 都在装配阶段创建，不按 Workspace 复制或启动，可用性由 System 生命周期承载。

### 5.2 停止

停止顺序的逐步列表只由 [System 组合根](../system/composition.md#3-停止顺序)维护；本节说明其中与 workspace 相关的约束。

认证网关关闭后不再接纳新请求。任务进程收尾时释放会话和附件租借，进程停止后才清空会话。组合根随后停止 Alice、Patchouli 和 Gateway，再关闭 Workspace 读取视图、清空附件工作集。清空读取视图不删除书库中的资料。

## 6. 当前设计文档

- [身份与授权](./identity-and-authorization.md)：身份坐标、四阶段访问模型、身份数据的形态与流向、操作授权、资源归属与后台交接、拒绝语义；
- [认证与访问登记](./authentication.md)：两类访问登记、两阶段认证、工作 actor 的角色与持有位置、子工作 actor 的准入、系统自身的 principal、认证网关与装配；
- [能力层](./capability.md)：三个调用面、actor 操作目录、root API、两种读取视角、操作入口与引用记录；
- [任务进程](./task-process.md)：唯一注册入口、进程表与句柄、执行流与输出通道、四阶段骨架、CPU 分配、封口、交付、取消与关闭；
- [执行线程](./execution-threads.md)：线程表与线程句柄、唯一的存活判定、主线程与 CALL 子线程的派生与结束；
- [会话资源](./sessions.md)：ConversationSession、历史所有权与压缩检查点；
- [读取视图与写入意图](./read-view-and-write-intents.md)：派生缓存的键控与失效、写入意图的所有权、引用解析与结算；
- [WorkspaceAsset](./assets.md)：AssetStore 的所有权、两级状态、TopicAssetBinding 交接与关闭。

跨子系统契约：CPU 端口、操作请求与线程句柄见[子系统公共契约](../contracts/subsystem-contracts.md)第 4 节；Chat SSE 与会话管理见[公开路由与事件](../contracts/routes-and-events.md)第 6 节；访问与线程结束错误见[错误模型](../contracts/error-model.md)第 4.4 节。附件从上传到编译的完整链路见[Chat 附件链路](../system/attachments.md)。

## 7. 当前边界与限制

- W0 只支持默认 `main_workspace` 的公开入口和内部 `isolation_workspace` 测试 seam，不提供用户可见的 Workspace 创建、切换、Mount、Bridge、Grant 或跨 Workspace sharing；
- 会话、进程表、读取缓存和附件工作集随进程结束而清空。写入意图登记有独立的保存与恢复机制，见[读取视图与写入意图](./read-view-and-write-intents.md)。
- 核对资源归属用 `WorkspaceIdentity`。队列、调度器和事件总线仍按进程共享，观测标签不参与授权或分区。

各主题的具体限制见对应文档的“已知限制”一节。

## 8. 代码与测试入口

- 组合根：[`SystemAssembler`](../../src/hivememory/system/assembler.py)、[`HiveMemorySystem`](../../src/hivememory/system/system.py)；
- 身份模型：[`identity.py`](../../src/hivememory/core/models/identity.py)、[`workspace.py`](../../src/hivememory/core/models/workspace.py)、[`core/access.py`](../../src/hivememory/core/access.py)；
- 包结构守护：[`test_workspace_boundaries.py`](../../tests/unit/architecture/test_workspace_boundaries.py)、[`test_package_layers.py`](../../tests/unit/architecture/test_package_layers.py)、[`test_access_boundaries.py`](../../tests/unit/architecture/test_access_boundaries.py)。

各主题的代码与测试入口见对应文档。相关入口：[总体架构](../architecture/overview.md)、[系统边界与所有权](../architecture/boundaries.md)、[数据模型与可变性边界](../architecture/data-model.md)、[System 组合根与生命周期](../system/composition.md)和[Workspace 文档收口历史审计](../archive/plans/documentation-migration-finalization-audit.md)（历史记录）。
