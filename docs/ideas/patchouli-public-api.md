---
title: Patchouli 公开接口候选设计
status: idea
horizon: candidate
owner: patchouli
scope: patchouli-public-api
code_paths:
  - src/hivememory/patchouli/contracts/public_routes.py
  - src/hivememory/patchouli/application/topics.py
  - src/hivememory/patchouli/system.py
  - src/hivememory/gateway/context.py
  - src/hivememory/workspace/resolution/backing.py
  - src/hivememory/workspace/capability/actor/memory.py
related_docs:
  - docs/ideas/patchouli-minimal-architecture.md
  - docs/ideas/topic-system.md
  - docs/ideas/memory-three-tier-architecture.md
  - docs/ideas/memory-read-side.md
  - docs/ideas/short-term-memory-and-context-compaction.md
  - docs/ideas/PatchouliPageFoldingRawEvidenceDesign.md
  - docs/architecture/decisions/0004-memory-library-custody-criteria-and-independence-contract.md
last_reviewed: 2026-12-26
---

# Patchouli 公开接口候选设计

一次评测执行了两小时。开始时，主线程与 CALL 子线程就要知道它属于话题 A。执行中，Agent 可以查旧记录、主动保存一个发现。交回原文时，另一个会话可能已经向 A 写了几轮，A 甚至已经离开近期候选。几个月后，读者还想知道某条评测规则为什么改过，当时的工具究竟返回了什么。

哪些事实需要跨越 Patchouli 的边界，哪些选择应该留给内部实现？这里从同一批调用方推演一套公开接口，再尝试移除或替换组件，检查话题、原始资料、三级记忆与宿主能否独立演进。

> **讨论范围。** 以重建分支 `c9cefd41` 为核对点。[当前实现](../patchouli/README.md#当前实现)和[公开路由源码](../../src/hivememory/patchouli/contracts/public_routes.py)提供五条 Profile 路由与一条整轮接收路由，按配置挂载。下文新增的签名、返回形状、调用顺序和装配组合均为候选，尚未经过联合实现验证，也不改变[交互归属计划](../plans/interaction-topic-assignment.md)的验收范围。前端管理接口只列出与组件边界有关的部分。

**阅读入口**　[调用方](#1-调用方与边界) · [路由总表](#2-候选公开路由总览) · [Gateway](#3-gateway-怎样取得话题背景) · [交互归属](#4-controller-与-plugin-怎样交付同一轮交互) · [材料身份](#5-从读者的问题推导材料身份) · [直读](#6-确定性读取) · [检索](#7-检索与继续展开) · [追溯](#8-从记忆版本回到证据) · [主动写入](#9-主动写入与更新) · [反馈与通知](#10-访问记录与反向通知) · [内部加工](#11-感知与三级记忆的内部协作) · [旧路由对照](#12-与旧公开路由的对照) · [架构检验](#13-怎样检验架构独立性) · [ADR 候选](#14-哪些判断值得进入-adr) · [开放问题](#15-仍需一起判断的问题)

## 1. 调用方与边界

| 业务使用者 | 需要从 Patchouli 得到什么 | 可以交给 Patchouli 什么 |
|---|---|---|
| Gateway | 近期话题、指定话题背景、历史交互归属 | 已获授权的查询范围与已知标识 |
| Workspace 任务进程 | 执行用的 Agent Profile、本轮实际话题、交互接收结果 | 交互标识、话题选择、封口原文 |
| Workspace 读取视图 | 正式记忆、历史版本、话题原文、进展、检索结果 | 已知坐标、查询和过滤条件 |
| Workspace 写入意图系统 | 写入接纳结果、后续结算结果 | WRITE、UPDATE 意图及关联标识 |
| Import Bus | 外部交互的已有归属、实际接收结果 | 来源方认出的同一轮与封口原文 |
| Alice、外部 Agent | 记忆、工作进展、原文、来源证据 | 主动检索、读取、写入与更新请求 |
| System | 子系统健康状态与需要的业务能力是否可用 | 生命周期控制与共享设施 |
| Lab | 生产实现产生的原始资料、记忆和可观察结果 | 回放交互、实验输入和可控的运行条件 |

**业务使用者与直接调用方要分别看。** Alice、外部 Agent 和 Import Bus 通过各自的宿主入口使用这些能力。跨子系统业务请求经全局总线调用提供方的公开契约。下图省略了操作入口、总线和授权的内部步骤。

```mermaid
flowchart LR
    Alice[Alice] --> Actor[Workspace actor API]
    MCP[外部 Agent / MCP] --> Actor
    Import[Import Bus] --> Root[Workspace root API]
    Process[任务进程] --> Root
    Process --> Actor
    Actor --> View[Workspace 读取视图]
    Gateway[Gateway 上下文提供方] --> Public
    Root --> Public
    Actor --> Public
    View --> Public
    subgraph Patchouli
        Public[Public API] --> Topic[话题与原始交互]
        Public --> Read[读取与检索]
        Public --> Write[记忆写入]
        Public --> Profile[Agent Profile]
    end
```

- **Workspace** 负责准入和逐次授权。系统交互操作走 root，预检索和执行中的记忆操作走 actor 权限。工作 actor、进程表和线程句柄留在 Workspace。Profile 提供执行配置，不能授予操作权限。
- **Gateway** 判断话题接续关系，分析查询和检索需求。它可在工作出现新线索时建议再查，但实际检索仍走获准的操作入口。见 [Gateway 的记忆需求发现](./gateway-memory-demand-discovery.md)。
- **Patchouli** 核对操作身份，在公共边界将本次 `IdentityScope` 拆成所需的归属与发起者，按资源策略检查可见性。交互里的参与者用于记录谁参与了工作，授权依据来自本次操作。内部通过局部总线向各领域取材，公开 API 可以按用途组合结果。
- **System 与 Lab** 经 [PatchouliSystem](../../src/hivememory/patchouli/system.py) 使用同一份生产装配。独立实例可以只选择所需能力，甚至空装配。宿主无需取得使魔、Runtime、Store 或局部总线。Lab 可以替换输入、模型和时钟，复用生产业务流程。

依据见 [ADR-0004 的管护判据与独立工作契约](../architecture/decisions/0004-memory-library-custody-criteria-and-independence-contract.md)、[最小架构与组件职责](./patchouli-minimal-architecture.md)、[身份与授权](../workspace/identity-and-authorization.md)和 [Lab 使用生产实现的设想](../plans/lab-tools-on-production-implementation.md)。

## 2. 候选公开路由总览

下表按调用方需要的结果分组。标为“沿用”的三项在当前公开契约中有对应签名。提前进入后的写回等新增语义仍属候选。表中十五项用来检验边界，数量与分组都可以调整。

| 领域 | 路由 | 返回结果 | 直接使用方 | 取舍 |
|---|---|---|---|---|
| Profile | `GET_AGENT_PROFILE` | `AgentProfile` | Workspace | 沿用 |
| Profile | `AGENT_PROFILE_LIST` | `list[StoredAgentProfile]` | Workspace | 沿用 |
| 话题发现 | `TOPIC_RECENT` | 近期话题概况 | Gateway | 候选 |
| 话题发现 | `TOPIC_DESCRIBE` | 指定话题概况 | Gateway、Workspace | 候选 |
| 交互归属 | `TOPIC_LOOKUP` | `str \| None` | Workspace root、Gateway | 候选 |
| 交互归属 | `TOPIC_ENTER` | 具体 `topic_id` | Workspace root | 候选 |
| 交互归属 | `TOPIC_RECEIVE` | `InteractionReceipt` | Workspace root | 沿用签名 |
| 交互归属 | `TOPIC_ABANDON` | `None` | Workspace root | 候选 |
| 原始资料 | `TOPIC_READ` | 指定范围的原始交互 | Workspace | 候选 |
| 短期记忆 | `PROGRESS_READ` | 工作进展与覆盖范围 | Workspace | 候选 |
| 记忆读取 | `MEMORY_READ` | 指定记忆或历史版本 | Workspace | 候选 |
| 记忆检索 | `MEMORY_SEARCH` | 可继续展开的候选材料 | Workspace | 候选 |
| 来源追踪 | `MEMORY_VERSIONS_CITING` | 引用指定材料的记忆版本 | Workspace | 待验证独立需求 |
| 主动写入 | `MEMORY_INTENT_SUBMIT` | 写入意图接纳结果 | Workspace actor | 候选 |
| 使用反馈 | `MEMORY_RECORD_ACCESS` | `None` | Workspace actor | 候选 |

已有 `AGENT_PROFILE_CREATE`、`AGENT_PROFILE_UPDATE`、`AGENT_PROFILE_DELETE` 三条管理路由继续保留。另有[反向通知](#10-访问记录与反向通知)、[外部加工请求](#11-感知与三级记忆的内部协作)和未来可能独立提供的 Artifact 读取能力。

代码块沿用项目的 [`@route` 类型化声明](../../src/hivememory/core/contracts/route.py)。分段出现的 `PatchouliRoutes` 展示同一个类的不同部分。示例省略导入、无关参数和部分错误处理，未展开的类型只标明预期结果。每个 `scope` 都限于当次授权操作。不同操作的示例即使同名也不跨次复用授权。

## 3. Gateway 怎样取得话题背景

### 3.1 先核对消费代码

[GatewayContextProvider](../../src/hivememory/gateway/context.py) 保留了两阶段上下文接口。

```python
class GatewayContextProvider(Protocol):
    async def prepare_candidate_topics(
        self, *, identity_scope: IdentityScope,
    ) -> CandidateTopics: ...

    async def prepare_routed_topic(
        self, *, identity_scope: IdentityScope, topic_id: str,
    ) -> TopicData | None: ...
```

旧 [TopicData](../../src/hivememory/core/models/topic.py) 能带出全部历史交互、折叠、进展、沉淀位置、生成过的记忆和附件绑定。核对两处渲染代码后，可以把对外需求缩到更小的范围。

| 使用处 | 实际取得的材料 |
|---|---|
| [TopicRouter](../../src/hivememory/engines/gateway/topic_router.py) 比较多个话题 | 标识、标题、摘要、最近一条进展的节选、最后一轮节选 |
| [QueryUnderstanding](../../src/hivememory/engines/gateway/query_understanding.py) 分析选中话题 | 标识、标题、摘要、最近一条进展、按配置限定的最近几轮 |

两处主要差别是候选数量和历史展开长度。标题可能随工作变化，短期进展也可能落后，辨认话题时仍需要近期原文。见[话题命名与漂移](./topic-naming-and-drift.md)。

### 3.2 近期候选与指定话题概况（候选）

```python
@dataclass(frozen=True)
class TopicBrief:
    topic_id: str
    title: str
    summary: str
    interaction_count: int
    recent_turns: tuple[TurnExcerpt, ...]
    latest_progress: ProgressExcerpt | None


class PatchouliRoutes:
    @route("patchouli.public.topic.recent")
    async def TOPIC_RECENT(
        *, identity_scope: IdentityScope, limit: int,
    ) -> tuple[TopicBrief, ...]: ...

    @route("patchouli.public.topic.describe")
    async def TOPIC_DESCRIBE(
        *, identity_scope: IdentityScope, topic_id: str, recent_turns: int,
    ) -> TopicBrief | None: ...
```

`TOPIC_RECENT` 取近期注意范围内的话题。`TOPIC_DESCRIBE` 已经知道要找谁，可以读取池外话题。两种读取都不刷新访问时间，也不把话题换回池中。

```python
recent = await bus.request(
    PatchouliRoutes.TOPIC_RECENT,
    identity_scope=scope,
    limit=5,
)

previous = None
if previous_topic_id and previous_topic_id not in {t.topic_id for t in recent}:
    previous = await bus.request(
        PatchouliRoutes.TOPIC_DESCRIBE,
        identity_scope=scope,
        topic_id=previous_topic_id,
        recent_turns=1,
    )

candidates = select_candidates(
    recent=recent,
    previous=previous,
    designated_topic_id=designated_topic_id,
)
```

会话一侧认出上一轮，只有交互标识时可以通过 `TOPIC_LOOKUP` 核对归属。Gateway 决定上一轮的话题与用户指定的话题如何参与比较。若允许用户指定池外话题，还要调整 [Gateway 目前只接受候选内指定话题的判断](../../src/hivememory/gateway/workflow/topology.py)。知道旧话题归属并不意味着新一轮也要接续它。

选中以后先复用已有概况。只有查询分析需要更多材料时才继续读。

```python
context = await bus.request(
    PatchouliRoutes.TOPIC_DESCRIBE,
    identity_scope=scope,
    topic_id=selected_topic_id,
    recent_turns=4,
)
```

**组合发生在公开 API。** 话题提供标题、摘要、轮数与原文节选，短期记忆可补充最近进展。`TopicStore` 无需存储 `TopicBrief`，话题使魔也无需依赖短期使魔。关闭短期后，Gateway 仍能凭原文和元信息判断。关闭注意范围管理后，仍可凭话题标识直读。

如果两个请求经常一起发生，可以比较批量读取与分别读取的代价。概况中的 `latest_progress=None` 只表示这份概况没有提供进展。需要确认是否写过进展时，要区分没有记录与能力不可用。未装配近期候选能力也不能用空列表冒充查询成功。

## 4. Controller 与 Plugin 怎样交付同一轮交互

[话题系统](./topic-system.md)把认出同一轮、选择接续关系、保管归属分给入口、Gateway 和 Patchouli。[外部会话与话题投影](./external-session-and-topic-projection.md)允许同一话题跨多个会话延续。会话仍然保留各自的前台顺序。

### 4.1 进入与写回（候选）

```python
class PatchouliRoutes:
    @route("patchouli.public.topic.lookup")
    async def TOPIC_LOOKUP(
        *, identity_scope: IdentityScope, interaction_id: str,
    ) -> str | None: ...

    @route("patchouli.public.topic.enter")
    async def TOPIC_ENTER(
        *,
        identity_scope: IdentityScope,
        interaction_id: str,
        requested_topic_id: str,
        user_message: str | None = None,
    ) -> str: ...

    @route("patchouli.public.topic.receive")
    async def TOPIC_RECEIVE(
        *,
        identity_scope: IdentityScope,
        requested_topic_id: str,
        interaction: Interaction,
    ) -> InteractionReceipt: ...

    @route("patchouli.public.topic.abandon")
    async def TOPIC_ABANDON(
        *, identity_scope: IdentityScope, interaction_id: str,
    ) -> None: ...
```

| 操作 | 能否建题 | 对归属的作用 | 能否追加原文 | 对待写回状态的作用 |
|---|---|---|---|---|
| `LOOKUP` | 否 | 查询同一轮已有归属 | 否 | 无 |
| `ENTER` | 可以 | 确认或沿用 | 否 | 记住尚未写回的归属 |
| `RECEIVE` | 可以 | 确认或沿用 | 可以 | 写成后释放 |
| `ABANDON` | 否 | 结束这一轮的临时归属 | 否 | 明确放弃时释放 |

目标可以是已有话题标识或 `NEW_TOPIC`。用户消息可为建题提供初始描述。后台续作有时没有用户消息，能否续接已有话题与能否新开需要分别判断，不能补造请求。进入时不预占轮号，也不交付半轮原文。

### 4.2 Controller 在执行前进入

任务获准执行、Gateway 已给出选择后，Workspace 用 `process_id` 识别这一轮。下列代码位于系统操作的授权边界内。

```python
topic_id = await bus.request(
    PatchouliRoutes.TOPIC_ENTER,
    identity_scope=scope,
    interaction_id=process_id,
    requested_topic_id=decision.target_topic_id,
    user_message=user_message,
)
```

A 现在可以是空话题。Workspace 让主线程与 CALL 子线程沿用实际归属。即使本轮没有主动写入，工作也可以接在 A 上。命令、被拒绝的请求和进入前就失败的准备工作不留下新话题。

有输出时，来源方按实际结局封口。系统提交操作取得自己的授权，提交 [Interaction](../../src/hivememory/core/models/interaction.py)。标识、来源会话、实际参与者、事件、结局及来源提供的时间都随封口内容交付。接入宿主时需要核对现有封口载荷是否足以构造它。

```python
receipt = await bus.request(
    PatchouliRoutes.TOPIC_RECEIVE,
    identity_scope=scope,
    requested_topic_id=topic_id,
    interaction=interaction,
)
```

沿用[现有回执](../../src/hivememory/patchouli/contracts/interaction_submission.py)的含义。

```python
@dataclass(frozen=True)
class InteractionReceipt:
    interaction_id: str
    topic_id: str
    position: int
    received_at: float
    appended: bool
```

例如甲先进入 A，乙随后直接交回整轮，先写成 A 的第 1 轮。甲写回时即使 A 已离池、本次带着另一个格式合法的目标 B，也应写成 A 的第 2 轮。首次成功进入才计一次访问，写回与重交不再刷新。首次位置和接收时间由实际追加确定。

Workspace 按回执里的实际话题写会话。接收不等话题命名、进展、感知或记忆生成。写回没有成功时不能宣称已应用。用户停止后已有部分输出仍可按结局封口。明确没有输出、不再交付且没有在途写回时，宿主才需要通知放弃。

```python
await bus.request(
    PatchouliRoutes.TOPIC_ABANDON,
    identity_scope=scope,
    interaction_id=process_id,
)
```

该候选只释放本轮的临时归属，保留空话题和已接纳的写入。暂时断线、回执迟到或结果不明都不能直接当作放弃。宿主无需触碰 `TopicRuntime`。

### 4.3 Plugin 可能在整轮回流时才出现

[Import Bus](../system/import-bus.md) 根据来源、参与者、外部会话与外部轮次认出同一轮。若已知选择且手里已有封口原文，可直接调用 `TOPIC_RECEIVE`，无须补演 `ENTER`。若 MCP 曾经在轮内写入，或连接器可能正在重交，Workspace root API 可以先查归属，省去重复的 Gateway 分析。

```python
topic_id = await bus.request(
    PatchouliRoutes.TOPIC_LOOKUP,
    identity_scope=scope,
    interaction_id=interaction.interaction_id,
)

if topic_id is None:
    decision = await route_passive_interaction(...)
    topic_id = decision.target_topic_id

receipt = await bus.request(
    PatchouliRoutes.TOPIC_RECEIVE,
    identity_scope=scope,
    requested_topic_id=topic_id,
    interaction=interaction,
)
```

- **查到归属仍要核对交付内容。** A 可能只有待写回归属。已经写成时，相同标识与内容返回首次回执并置 `appended=False`，同标识不同内容报冲突。不能只凭查到 A 就确认导入成功。
- **只有确无归属才重新选题。** 越权或暂时无法核实时分别报错，不泄露其他 Workspace 的归属。写成后丢失回执，可以沿用标识与内容重交。尚未写成时，临时归属只保留在本次运行内，重启后再次要求新开可能留下原空话题并建立另一话题。
- **有选择时直接交付。** `LOOKUP` 的独立用途是决定是否还要调用 Gateway。它不构成 `ENTER` 或 `RECEIVE` 的固定前置步骤。最终操作仍需自己保证归属、唯一性与内容一致性。若已经取得写成记录，应复用记录核对内容并生成回执，避免在同一次业务判断中层层重读。内部可选读取与严格续接校验的分工要从实际调用处检查。

[交互归属计划](../plans/interaction-topic-assignment.md)把提前进入、查询与放弃放在话题内部验证。公开这些能力时，需要和宿主一起判断两处变化。Controller 是否由首次写入或收尾建题改为执行前确定话题？Import Bus 是否用归属查询和内容核对取代原先的进度判断？当前没有额外要求调用方观察提交队列的依据，内部即使改为排队，也可以继续由 `TOPIC_RECEIVE` 等到写成并返回回执。

## 5. 从读者的问题推导材料身份

[三级记忆架构](./memory-three-tier-architecture.md)按用途区分工作进展、跨工作复用的知识和跨周期延续的认识。原始交互由话题组织，三层记忆都关闭时也有独立的查证价值。一个读者未必知道答案在哪一层。

| 读者的问题 | 最直接的材料 |
|---|---|
| 上次评测做到哪里了？ | 短期进展 |
| 之后有没有继续做？ | 尚未整理的原始交互 |
| 当时具体执行了什么命令？ | 某轮的工具事件 |
| 为什么生产发布前必须人工确认？ | 引入这条规则的中期决定版本 |
| 当时是谁提出这个要求的？ | 该版本引用的原始交互 |
| 用户通常怎样权衡实验成本和可信度？ | 长期偏好或方法论 |
| 这次是否属于例外？ | 当前条件、历史案例和原始证据 |
| 只记得有一次缓存冲突，在哪里？ | 跨来源检索 |

读者可以先**查找**候选，知道坐标后**直读**，再沿版本和引用**追溯**。三种动作按问题反复组合。每一层都可以成为阅读终点。短期进展足以回答工作停在哪里，判断实验是否真的通过还要看工具结果。

### 5.1 材料引用（候选）

```python
@dataclass(frozen=True)
class InteractionRef:
    topic_id: str
    position: int
    interaction_id: str


@dataclass(frozen=True)
class EventRef:
    interaction: InteractionRef
    sequence: int


@dataclass(frozen=True)
class ProgressRef:
    topic_id: str
    progress_id: str


@dataclass(frozen=True)
class MemoryVersionRef:
    memory_id: UUID
    version: int
```

依次可以定位到 A 的第 24 轮、这一轮的第 7 个事件、A 的某条进展和记忆 M 的第 2 版。事件序号取自来源，不能用数组下标代替。交互身份指认同一轮，位置用于在话题内导航。引用的持有者还要取得本次读取的权限。

这里先分别表达不同材料的坐标，避免一个带大量可选字段的通用引用。进展是否需要独立标识、长期记忆能否沿用版本化 UUID、哪些坐标必须同时携带，均需要用实际读写实现检验。读者不应依赖数据库路径、内部索引和生成模型才能重新找到依据。

## 6. 确定性读取

### 6.1 原始交互（候选）

```python
@dataclass(frozen=True)
class InteractionRecord:
    ref: InteractionRef
    received_at: float
    interaction: Interaction


@dataclass(frozen=True)
class TopicHistory:
    topic_id: str
    last_position: int
    interactions: tuple[InteractionRecord, ...]


class PatchouliRoutes:
    @route("patchouli.public.topic.read")
    async def TOPIC_READ(
        *,
        identity_scope: IdentityScope,
        topic_id: str,
        start: int,
        end: int,
    ) -> TopicHistory: ...
```

假设 A 已经收到 28 轮，概况只展示最近 3 轮。读者向前翻到第 21～25 轮，再核对第 24 轮的事件 7。示例中区间包含两端，已知目标存在且允许读取。

```python
history = await bus.request(
    PatchouliRoutes.TOPIC_READ,
    identity_scope=scope,
    topic_id=topic_id,
    start=21,
    end=25,
)

turn = next(
    item for item in history.interactions
    if item.ref.position == 24
)
event = next(
    event for event in turn.interaction.turn_events
    if event.sequence == 7
)
```

[话题系统的浏览例子](./topic-system.md#63-从话题概况到一轮原文候选)中，这一轮被取消，工具执行成功，返回内容表明 B 组测试失败。三个结论各有依据。只截取问答会漏掉整轮工作。单轮特别大时，可以比较先给浏览节选、按轮展开、按事件区间读取的成本。节选应能说明还有什么未展开。

[原始资料保存](./PatchouliPageFoldingRawEvidenceDesign.md)与展示权限需要分别判断。示例的 `Interaction` 表达整轮原文需求，实际交付要核对事件可见性。尤其不能借回读记忆操作的历史回声绕开原有权限。附件引用只能说明当时使用过哪些附件。若以后要核对报告的特定页或试验输出，需先明确能取得的是位置、片段还是保全的快照，再考虑独立的 Artifact 读取能力。重新获取的文件不能冒充当时的依据。

### 6.2 短期进展与尚未整理的原文（候选）

```python
@dataclass(frozen=True)
class ProgressEntry:
    ref: ProgressRef
    text: str
    start_position: int
    end_position: int
    created_at: float


@dataclass(frozen=True)
class ProgressHistory:
    topic_id: str
    covered_through: int
    entries: tuple[ProgressEntry, ...]


class PatchouliRoutes:
    @route("patchouli.public.progress.read")
    async def PROGRESS_READ(
        *,
        identity_scope: IdentityScope,
        topic_id: str,
        limit: int | None = None,
    ) -> ProgressHistory: ...
```

假设话题末轮为 28，已有进展只覆盖到第 24 轮。接手的 Agent 可以先看最近五条进展，再看尚未整理的四轮。以下示例在一次获准的组合读取中使用已取得的 `brief`。

```python
progress = await bus.request(
    PatchouliRoutes.PROGRESS_READ,
    identity_scope=scope,
    topic_id=topic_id,
    limit=5,
)

if progress.covered_through < brief.interaction_count:
    tail = await bus.request(
        PatchouliRoutes.TOPIC_READ,
        identity_scope=scope,
        topic_id=topic_id,
        start=progress.covered_through + 1,
        end=brief.interaction_count,
    )
```

第 29 轮后来到达，不改变这次已经指定的第 25～28 轮。`covered_through` 描述短期进展覆盖了哪些原文，`limit` 控制本次拿到多少条进展。两者都不证明读者已经看完全部材料。

停用写作者后，已有进展仍能读取。短期系统整体缺席时，读者仍能沿话题读原文。进展落后不阻塞读取，话题库也无须记录短期加工位置。若多个读者都需要同一种组合，可再比较独立调用与 `TOPIC_CONTEXT` 组合接口，后者由公开 API 取材。

[短期记忆与上下文压缩](./short-term-memory-and-context-compaction.md)还区分了交付时机。Plugin 可以按指针主动拉取，Controller 可以在接续工作或压缩后按需补充材料。前台会话检查点与后台进展的覆盖范围各自推进，压缩不会隐式触发沉淀。

### 6.3 正式记忆与历史版本（候选）

```python
@dataclass(frozen=True)
class ByAlias:
    alias: str


@dataclass(frozen=True)
class ById:
    memory_id: UUID


MemoryTarget = ByAlias | ById | MemoryVersionRef


@dataclass(frozen=True)
class MemoryDocument:
    ref: MemoryVersionRef
    title: str
    content: str
    applicability: str | None
    evidence: tuple[EvidenceRef, ...]


class PatchouliRoutes:
    @route("patchouli.public.memory.read")
    async def MEMORY_READ(
        *,
        identity_scope: IdentityScope,
        targets: tuple[MemoryTarget, ...],
    ) -> tuple[MemoryDocument | None, ...]: ...
```

`EvidenceRef` 的候选形状见[第 8 节](#8-从记忆版本回到证据)。别名与 UUID 可以取当前可见版本，明确给出版本时按该版本核对。返回项按输入位置对齐，保留顺序和重复项。

```python
documents = await bus.request(
    PatchouliRoutes.MEMORY_READ,
    identity_scope=scope,
    targets=(
        ByAlias("deployment_policy"),
        MemoryVersionRef(memory_id, version=2),
    ),
)
current_policy, historical_policy = documents
```

普通 actor 读取把不存在和不可见表达为相同的缺失结果，存储不可用要明确报错。Workspace 仍负责临时写入句柄、重定向、别名解析与缓存。只有需要取得正式材料的部分才交给 Patchouli。

**共享读取形状会不会过早约束长期记忆？** 中期当前有 [MemoryAtom 模型](../../src/hivememory/core/models/memory.py)，长期记忆可能表达跨周期方法、偏好、适用条件与例外。可以比较共享 `MemoryDocument` 和按材料类型返回不同读取结果的做法。共享读取形状不要求共用存储模型。将来若无法完整表达长期内容，应回头调整这份候选。

[CanonicalReadBackend](../../src/hivememory/workspace/resolution/backing.py) 的 UUID 点读、别名批读、语义检索目前都围绕完整 `MemoryAtom` 声明。[Workspace 读取视图](../workspace/read-view-and-write-intents.md)还涉及权限、别名、缓存和失效。上述字段只示意读者想看到的内容，尚不足以直接替换完整原子。需要一起核对冷读与缓存命中如何执行同样的访问策略。

## 7. 检索与继续展开

如果检索只能返回 `list[MemoryAtom]`，短期进展、原始交互与未来的长期认识就很难作为独立结果出现。候选方向是让命中说明找到了哪份材料，并给出值得读者继续展开的内容。

```python
SearchTarget = InteractionRef | ProgressRef | MemoryVersionRef


@dataclass(frozen=True)
class SearchHit:
    target: SearchTarget
    title: str
    excerpt: str


@dataclass(frozen=True)
class SearchResult:
    hits: tuple[SearchHit, ...]


class PatchouliRoutes:
    @route("patchouli.public.memory.search")
    async def MEMORY_SEARCH(
        request: RetrievalRequest,
    ) -> SearchResult: ...
```

沿用 [RetrievalRequest](../../src/hivememory/core/protocol/models.py) 中由 Workspace 授权后组装的身份、查询、关键词与过滤条件。预检索、Alice 主动 SEARCH 和 MCP 搜索都可以经 [actor 读取入口](../../src/hivememory/workspace/capability/actor/memory.py) 使用这一能力。查询不必事先知道话题，也不应为了检索而建立话题。

```python
result = await bus.request(
    PatchouliRoutes.MEMORY_SEARCH,
    RetrievalRequest(
        identity_scope=scope,
        semantic_query="上次为什么决定关闭评测缓存？",
        keywords=["评测", "缓存", "冲突"],
    ),
)
```

| 假设命中 | 节选 |
|---|---|
| 中期记忆 M-17 第 3 版 | 两组实验共用了相同的缓存键，交叉评测必须隔离缓存。 |
| 话题 A 的进展 P-6 | 初步结果异常，正在核对缓存命中情况。 |
| 话题 B 第 24 轮 | 工具输出表明两组实验实际使用了相同路径。 |

有时摘要已经足够。需要查证时，读者可以按命中材料的身份继续展开。下列分支说明各自应当能去哪里，调用方仍须为新的读取操作取得授权。

```python
for hit in result.hits:
    match hit.target:
        case MemoryVersionRef():
            ...  # 按版本读取正文与引用
        case ProgressRef():
            ...  # 找到进展条目，再展开覆盖的原文
        case InteractionRef():
            ...  # 按位置读取原文及相邻轮次
```

这里有两处需要拿实际调用验证。`PROGRESS_READ(topic_id, limit)` 只展示了从近期目录读取，若命中很早的 `ProgressRef`，还要看怎样准确取得那一条。`SearchResult.hits` 只展示了结果，缺少某一来源时也需要让读者知道实际检索范围，避免把未搜索误读为没有命中。

[读取链路的内外循环](./memory-read-side.md)允许读者在已有材料上继续追问，执行中得到新结果后也能重新发起查询。检索可以按关键词查原文、沿话题导航或查找跨工作的知识。即使话题分错，仍有机会跨话题找到原话。已知坐标的直读无需经过相似度排序。

以下实现选择保持开放。

- 各来源是否需要向量检索，单次是否需要查遍所有层，以及如何重排。不同模型、来源和查询长度的分数不能预设为可直接比较，见[查询长度与分数阈值](./query-length-and-score-thresholds.md)。
- 已经读到且获准交付的正文能否随命中返回，避免为满足两段式接口再次点读。调用方是否仍需完整原子来预热缓存，也要一并验证。
- 各用途怎样选择和渲染材料。可以探索由 MemoryCompiler 按用途组织文本，同时保留来源和限制。检索无需固定为某一种提示词格式或某条馆长代查流程。

## 8. 从记忆版本回到证据

以[读取链路中的部署决定](./memory-read-side.md#41-两条读法共用一份证据)为例。

| 版本 | 决定 | 该版引用能解释的问题 |
|---|---|---|
| v1 | 测试与生产都允许自动发布 | 最初允许哪些环境自动发布 |
| v2 | 生产发布需要人工确认 | 为什么生产环境增加了限制 |
| v3 | 生产发布需要指定负责人确认 | 应该由谁确认 |

问“为什么需要人工确认”时，仅看 v3 的出处可能找不到引入规则的依据。读者要能找到 v2，再沿引用核对当时的事件。决定今天是否还有效，则要另看现行版本。版本级引用说明生成这一版时用过哪些材料，不能自动证明正文每一句都有依据。

```python
@dataclass(frozen=True)
class EventRangeRef:
    interaction: InteractionRef
    start_sequence: int
    end_sequence: int


EvidenceRef = EventRangeRef | MemoryVersionRef
```

```mermaid
flowchart TD
    L[长期认识 L v2] --> M1[中期决定 M1 v2]
    L --> M2[中期复盘 M2 v4]
    M1 --> E1[话题 A 第 3 轮事件 2 至 5]
    M2 --> E2[话题 B 第 17 轮事件 6 至 9]
    M2 --> E3[话题 C 第 8 轮事件 1 至 3]
    P1[短期进展 P1] -.覆盖.-> E1
    P2[短期进展 P2] -.覆盖.-> E2
```

长期认识可以引用不同工作中产生的多个中期版本，中期版本可以直接引用原始事件。进展可以帮助定位当时的状态。关闭短期写作后，中期与证据之间仍能保持联系。处理过的范围、写作时可参考的范围、最终实际引用的片段需要分别解释。

反过来，读者也可能想知道“一次评测的这段结果，后来被哪些版本引用过”。候选查询如下。

```python
class PatchouliRoutes:
    @route("patchouli.public.memory.versions_citing")
    async def MEMORY_VERSIONS_CITING(
        *,
        identity_scope: IdentityScope,
        source: EventRangeRef | MemoryVersionRef,
    ) -> tuple[MemoryVersionRef, ...]: ...
```

是否值得单列此路由，要看查证需求和取得反向关系的成本。已知事件范围时可以比较直接查询与可重建反向索引。看到结论的权限不能代替读取来源的权限，反查结果本身也要过滤。对获准核查但没有保全的资料，应说明缺口。

| 联系 | 支持的判断 | 仍缺少的依据 |
|---|---|---|
| 一次工作新建或修订了一条记忆 | 哪项工作改变了哪一版 | 哪几段材料支撑结论 |
| 某版记忆引用了原始交互的一段 | 去哪里核对这版的依据 | 这条规则今天是否仍成立 |
| 一次工作检索或打开了一条记忆 | 当时接触过哪些材料 | 是否采纳、是否改进了结果 |

用一个 `related_memories` 字段概括三者，会丢失上表中的差异。

## 9. 主动写入与更新

外部 Agent 最容易说清想保留什么、为什么要保留，以及要怎样修订已有内容。可以继续使用 [WriteFocus 和 UpdateFocus](../../src/hivememory/core/models/pending.py) 表达意图。

```python
write = WriteFocus(
    content="评测不同模型时必须隔离结果缓存",
    reason="两次实验出现了缓存串用",
    title="评测缓存隔离",
)

update = UpdateFocus(
    base_uuid=str(memory_id),
    base_alias="evaluation_cache",
    base_version=2,
    instruction="补充仅在缓存键未包含模型版本时需要人工隔离",
)
```

### 9.1 一个接纳入口（候选）

```python
class PatchouliRoutes:
    @route("patchouli.public.memory_intent.submit")
    async def MEMORY_INTENT_SUBMIT(
        *,
        identity_scope: IdentityScope,
        intent_id: str,
        pending_alias: str,
        topic_id: str,
        focus: WriteFocus | UpdateFocus,
    ) -> IntentReceipt: ...
```

`topic_id` 暂取 Workspace 已确认的派发话题，Agent 不能在请求中任意指定。是否还应传入 `interaction_id`，取决于是否需要定位到这次写入发生的轮次、如何关联还没有封口的交互。`intent_id` 与 `pending_alias` 用于关联结算结果。可变的 `PendingAtom` 和登记表留在 Workspace。

以 WRITE 成功路径为例。下列授权与登记调用只示意次序。

```python
scope = authorize_write(...)
topic_id = await determine_dispatch_topic(...)
pending = intent_registry.register_write(..., focus=write)

receipt = await bus.request(
    PatchouliRoutes.MEMORY_INTENT_SUBMIT,
    identity_scope=scope,
    intent_id=pending.intent_id,
    pending_alias=pending.pending_alias,
    topic_id=topic_id,
    focus=write,
)
```

WRITE 与 UPDATE 分别授权。UPDATE 先按基础记忆策略确认可读，再取得派发话题。线程提交由线程表取得本轮话题，请求级写入在授权后调用确定话题的回调，由 Import Bus 通过 root API 处理。普通检索和读取不为此新建话题。

**ACK 只证明 Workspace 已登记，Patchouli 生成队列已接纳。** 正式记忆是否写成看后续结算。执行结束、取消、断连不能撤回已接纳的写入。详见[读取视图与写入意图](../workspace/read-view-and-write-intents.md)。

主动 Agent 不需要决定目标层次。暂不引入 `WRITE_SHORT_TERM`、`WRITE_MID_TERM`、`WRITE_LONG_TERM`、`PROMOTE_TO_LONG_TERM` 或 `CONSOLIDATE_MEMORY` 等指令。由 Patchouli 根据现有材料决定新建、修订、合并、拒绝和后续演化。这样可以分别探索[类型体系](./memory-type-system.md)、[置信度](./memory-confidence.md)、[记忆维护](./memory-maintenance.md)与[主动和被动写入的汇合](../plans/memory-flow-write-path.md)。

### 9.2 首轮主动写入后，整轮没有交回

| 时间 | 发生的事 |
|---|---|
| 10:00 | Agent 所在的这一轮进入空话题 A |
| 10:05 | Agent 完成一次实验 |
| 10:06 | Agent 提交 WRITE |
| 10:07 | Patchouli 接纳写入意图 |
| 10:10 | 任务被关闭，整轮没有交付 |

A 可以仍然是空话题，已接纳的写入继续处理。写入者有意图中的内容和已经交付的背景，无法声称看过这一轮尚未交付的实验事件。后续被动加工仍可独立核对实际收到的原文，主动写入也不能替它推进处理位置。

若写作必须在 10:06 取得本轮实验输出，可以比较三种做法。由写入方附上必要条件或快照，按写入时点交付已完成的相关事件，或者允许按需读取已交给后台的轮内事件。它们涉及不同的证据保全与访问成本。见[长 Turn 与轮内交接](./long-running-agent-intra-turn-context-folding.md)。首版提前进入与整轮接收可以先保留各自语义，无须预设流式协议。

## 10. 访问记录与反向通知

### 10.1 缓存命中时谁知道材料交付给了 Agent

假设 Agent A 读取一条正式记忆，Workspace 直接从缓存交付。Patchouli 没有收到 `MEMORY_READ`。如果只在该路由内统计引用，同一批实际阅读会因缓存命中率不同而产生不同的记录。

候选做法是由知道交付结果的 Workspace actor API 单独报告访问。旧检索命中和引用记录路由可以尝试共用一个入口，保留两种语义。

```python
class PatchouliRoutes:
    @route("patchouli.public.memory.record_access")
    async def MEMORY_RECORD_ACCESS(
        *,
        identity_scope: IdentityScope,
        memory_ids: tuple[UUID, ...],
        kind: Literal["retrieval_hit", "reference_read"],
    ) -> None: ...


await bus.request(
    PatchouliRoutes.MEMORY_RECORD_ACCESS,
    identity_scope=scope,
    memory_ids=delivered_ids,
    kind="reference_read",
)
```

| 实际行为 | 对正式记忆的记录 |
|---|---|
| 预检索、Alice SEARCH 或 MCP 搜索交付正式记忆 | `retrieval_hit` |
| READ 交付正式记忆或实际可读的重定向目标，包括缓存命中 | `reference_read` |
| RUN 解析记忆目标 | 无 |
| UPDATE 核对基础记忆 | 无 |
| 回查话题原文 | 无 |
| 回读尚未物化的意图 | 无 |

沿用 [Workspace 能力层对读取副作用的分工](../workspace/capability.md#7-引用读取的副作用)推演。READ 在同次请求内按正式 UUID 去重，SEARCH 由 Patchouli 对交付批次去重。命中随每次检索记录，不等整轮有输出，之后停止或失败也不撤回。普通统计失败记录日志，不改变已交付结果，取消继续传播。

命中、打开、采纳和任务结果分别需要证据。仅靠阅读次数无法证明读者接受了结论，也无法证明某种排序改善了任务。访问如何影响维护与衰减，留给[生命力演化](./VitalityScoringLongTermEvolutionIdeas.md)独立研究。

### 10.2 正式记忆变更与写入意图结算

Patchouli 还需要向库外发布两类通知。下列类型表示候选载荷，事件名称、是否按结局拆分仍可调整。

```python
@dataclass(frozen=True)
class MemoryChanged:
    belong_to: WorkspaceIdentity
    memory_id: UUID
    operation: str


@dataclass(frozen=True)
class IntentSettled:
    intent_id: str
    pending_alias: str
    belong_to: WorkspaceIdentity
    result: SettlementResult
```

- **正式记忆变化。** Workspace 据此失效原子及旧别名、推进读取代次。通知携带资源引用，不能让 Patchouli 持有缓存或直接执行回填。
- **意图完成结算。** 结果需要区分物化、合并、失败和取消。Workspace 按标识更新句柄与重定向，向读者解释之后能读到什么。需要对照旧的分项事件，检查合并发生在初次结算之后时如何表达。

需要返回值、错误传播和完成确认的调用使用 RPC。上面两类通知允许 Patchouli 在没有订阅者时仍然完成提交、保留正式事实并产生结算结果。观测用 `RuntimeEvent` 不能替代业务确认。此处沿用 [ADR-0004](../architecture/decisions/0004-memory-library-custody-criteria-and-independence-contract.md) 对库内外管护权的划分。

## 11. 感知与三级记忆的内部协作

### 11.1 哪些工作可以留在 Patchouli 内部

在一次被动交付和一次主动写入中，外部请求可以分别止于 `TOPIC_RECEIVE` 和 `MEMORY_INTENT_SUBMIT`。其余工作由 Patchouli 管理。下图表达取材与业务依赖的候选方向，不预先规定队列、并发模型和同步顺序。

```mermaid
flowchart TD
    R[TOPIC_RECEIVE] --> T[原始交互]
    T --> P[感知发现新增材料]
    P --> S[短期进展写作]
    P --> M[中期沉淀]
    W[MEMORY_INTENT_SUBMIT] --> M
    T -.原始证据.-> S
    T -.原始证据.-> M
    S -.可用的历史进展.-> M
    M --> L[跨工作与跨周期的长期提炼]
    M --> G[记忆维护]
    L --> G
```

例如感知周期性拉取新增交互，自行追踪需要处理的话题。话题已经离池也可能继续收到交互。材料积量、时间停顿与外部请求可以触发划批。话题只报告原文变化，每个加工方自己解释还有哪些工作未完成。

```python
changes = await local_bus.request(
    TopicLocalRoutes.CHANGES_AFTER,
    cursor=cursor,
)

for change in changes:
    batches = perception.evaluate(change)
    for batch in batches:
        await dispatch(batch)
```

短期写作已经覆盖前 8 轮时，可以从自己的库取得已有进展，再通过局部总线读取第 9～13 轮。若需核对上文也可读第 8 轮。以下均为内部调用示意。

```python
history = await local_bus.request(
    TopicLocalRoutes.READ_RANGE,
    topic_id=topic_id,
    start=9,
    end=13,
)
```

中期准备处理到第 28 轮，短期只覆盖到第 24 轮时，可以比较等待进展与直接使用末尾四轮原文两种取材方式。

```python
progress = await read_existing_progress(
    topic_id=topic_id,
    through=28,
)
raw_tail = await read_interactions(
    topic_id=topic_id,
    start=25,
    end=28,
)
```

这里倾向于允许中期直接使用原文，只在具体任务明确依赖正在写的进展时才等待。这与[有序沉淀草稿](../plans/ordered-short-to-mid-term-settlement.md)的进展全覆盖前提存在分歧，需要验证后再决定。公开路由无需预设两层必须同步。

跨周期的长期提炼可以结合不同话题、不同工作的中期材料。阶段结束或长期未用可能触发复盘，一直活跃、在多个语境反复印证的认识也可能值得提炼。中期休眠、话题离池和形成长期认识有不同判据。内部可以独立更换感知、生成、维护策略，不要求宿主调用各级加工步骤。

### 11.2 外部请求处理尾段（可选）

Lab 回放结束、用户主动要求整理、尚未达到普通触发条件的尾段，是可能存在的外部需求。

```python
class PatchouliRoutes:
    @route("patchouli.public.memory.request_processing")
    async def MEMORY_REQUEST_PROCESSING(
        *,
        identity_scope: IdentityScope,
        topic_id: str,
        through_position: int,
    ) -> ProcessingReceipt: ...
```

请求可以表达“请把 A 已收到的前 28 轮纳入本次加工考虑”。是否值得写进展、形成知识或提炼长期认识仍由 Patchouli 判断。需要区分请求已接纳与加工已完成，还要核对谁能提出请求、谁需要等待结果。暂不把它列入十五条主干。

正常离池只改变近期注意范围，不能顺带触发结算或删除。用户主动丢弃、删除及资料保留策略另外判断。

## 12. 与旧公开路由的对照

下表用拆除前的职责检查候选接口有没有遗漏调用方。历史签名可用 `git show c9cefd41^:src/hivememory/patchouli/contracts/public_routes.py` 查阅，已挂载的能力以[当前装配](../../src/hivememory/patchouli/runtime.py)为准。

| 旧入口 | 候选处理 | 需要保护的能力或避免的依赖 |
|---|---|---|
| `TOPIC_LIST_ACTIVE` | `TOPIC_RECENT` | 取得近期候选，池外材料仍可独立寻址 |
| `TOPIC_GET_DATA` | 概况、历史、进展各自读取 | Gateway 无需了解完整话题运行模型 |
| `TOPIC_OF_INTERACTION` | `TOPIC_LOOKUP` | 查待写回和已写成两种归属，不能代替交付回执 |
| `PREPARE_TOPIC` | `TOPIC_ENTER` | 显式识别同一轮，建题与池满处置解耦 |
| `TOPIC_RECEIVE` | 保留签名 | 一次交付即可得到实际写成结果 |
| `INTERACTION_SUBMIT`、`INTERACTION_STATUS`、`INTERACTION_WAIT` | 暂不恢复 | 由接收回执回答是否写成，避免要求调用方了解队列 |
| `MEMORY_READ`、`MEMORY_RETRIEVE_BY_ALIASES` | 尝试合并为批量 `MEMORY_READ` | 一并核对点读、别名与版本的返回和权限语义 |
| `MEMORY_RETRIEVE` | `MEMORY_SEARCH` | 保留多来源命中和继续展开的能力 |
| `MEMORY_INTENT_SUBMIT` | 保留职责，整理输入 | 分开登记、接纳与正式提交 |
| `RECORD_MEMORY_CITATION`、`RECORD_RETRIEVAL_HITS` | 尝试合并为 `MEMORY_RECORD_ACCESS` | 共享调用方向，保留两种行为类别 |
| `SETTLE_AND_RETIRE_TOPIC` | 拆开原有绑定 | 注意范围、加工和保留策略独立 |
| `WARMUP_MODELS`、`PREFETCH_MODELS`、`MODELS_READY`、`MODELS_FAILED` | 优先由装配与生命周期管理 | 业务调用方无需掌握内部模型清单 |
| `STORAGE_AVAILABLE` | 按所需能力判断 | 区分子系统启动、模型就绪与具体业务可用性 |
| Profile 解析、列表与现有增删改 | 沿用五条已实现路由 | 管理与执行读取共用同一份 Profile |
| 记忆、生成任务、话题管理及其他前端操作 | 暂缓展开 | 核心协作不依赖完整的管理界面 |

## 13. 怎样检验架构独立性

签名能写出来，只说明能表达一组请求。还要改变装配、移除依赖和替换实现，观察同一调用方是否被迫改变。以下是候选检验，尚无整套实现通过这些检验的结论。

### 13.1 组件移除

| 移除的组件 | 仍应能够观察到的行为 |
|---|---|
| Gateway | 直接给定选择时，Patchouli 可以独立进入话题与接收交互 |
| 话题池 | 指定话题仍能读取、续接和写回 |
| 短期写作者 | 已有进展可读，原始交互继续接收 |
| 整个短期记忆系统 | 话题历史仍能读，中期可以按原文取材 |
| 中期生成器 | 原始交互与已有记忆仍能读 |
| 长期记忆系统 | 短期、中期及原文能力继续工作 |
| 检索引擎 | 按已知坐标直接读取材料 |
| Workspace 缓存 | 通过正式记忆冷读交付允许读取的材料 |
| Workspace 整体 | Patchouli 在独立装配下执行已选业务、提交与结算，不等待库外确认 |
| 全部生成模型 | 已有原文、进展与记忆仍可确定性读取 |

反方向也要检查。Patchouli 业务全部关闭时，宿主仍能装配其他子系统。未装配、初始化失败、没有记录和无权查看需要按各自的边界表达。对普通读者不能借差异泄露不可见资源。能力缺席时也不能伪造成功或空命中。

### 13.2 组件替换

| 改变一个条件 | 观察哪些调用是否被迫变化 |
|---|---|
| 用其他注意范围策略替换 LRU | 指定话题回查、已确认归属和写回是否受影响 |
| 用其他算法替换单次模型写进展 | 是否要改 `TOPIC_ENTER` 或话题库 |
| 把中期原子换成另一种版本化知识模型 | 直读、缓存、权限和来源核对分别要改多少 |
| 用可修订的跨周期规则表达长期认识 | 是否要改所有主动写入方，能否继续表达例外和依据 |
| 用词法检索替换向量检索，或增加原文检索 | 搜索结果能否继续寻址，已知材料能否直接展开 |
| 更换 SQLite 索引或调整物理分库 | 业务方对归属、顺序、范围与授权的理解是否变化 |
| 替换周期扫描的触发机制 | 同样的材料、规则与观察条件下，划批依据能否解释，交互接收是否受影响 |

例如，换短期写作者却要修改 `TOPIC_ENTER`，说明有一项写作依赖已经越过归属边界。增加长期记忆导致所有 Agent 都要重写主动保存请求，说明分层决策可能泄露给了执行者。发现这种影响时，应能指出具体是哪个参数、结果或时序假设迫使双方一起改变。

### 13.3 同一个读取请求，不同的内部装配

```python
result = await search("上次评测为什么需要隔离缓存？")
```

| 装配 | 想比较的收益 |
|---|---|
| A　仅原始交互检索 | 能否找回当时的原话和工具结果 |
| B　原始交互与话题导航 | 沿工作展开能否找齐分散的前提与改口 |
| C　话题与短期进展 | 阅读量是否减少，进展落后时能否补读 |
| D　话题与中期知识 | 不依赖短期写作时，方法和条件能否跨工作复用 |
| E　话题与三级记忆 | 长期认识能否改善跨工作决策，是否误用旧偏好或忽略当前例外 |

使用同一批获准材料、相同的到达顺序、提问时机和可比的阅读预算。各装配可以返回不同内容，但都要让读者看清查过什么、结果来自哪里、怎样继续核对。分别观察找回关键证据、阅读成本、行动变化以及多层组合造成的误导。若改变了读取机会或执行模型，需要单独比较，避免把额外一次查证的收益归到某一层。

## 14. 哪些判断值得进入 ADR

[ADR-0004](../architecture/decisions/0004-memory-library-custody-criteria-and-independence-contract.md) 已经给出管护权与库内外独立性的依据。[标识与引用](../governance/data-model/identifiers.md)和[并发保护](../governance/reliability/idempotency-and-retry.md#并发保护)分别说明如何识别同一对象、何时需要协调写入。以下是从本组接口提出的进一步候选，尚未成为已接受的架构决定。

| 可讨论的判断 | 保护的自由 | 可以暴露问题的反例 |
|---|---|---|
| 话题与记忆加工独立 | 话题组织原始材料，各加工系统掌握自己的进度，公开 API 按需组合 | 关闭短期写作以后无法接收交互，或 Gateway 必须读取沉淀位置 |
| 确定性读取独立于检索与生成 | 读者知道材料坐标时，可直接查证已有记录 | 停掉嵌入模型就打不开历史版本 |
| 交互接收、意图接纳、记忆物化各有完成语义 | 一份回执只回答该次操作能确认的事实 | WRITE ACK 被当作记忆已经入库，或整轮未交回导致已接纳写入被撤销 |
| 记忆版本与原始依据可以独立追溯 | 进展覆盖、版本引用、工作产出和访问记录各有含义 | 修订到 v3 后无法核对 v2 的原因，或用阅读次数推断采纳 |

ADR 适合记录所有权、依赖方向、理由、反例与难以撤回的取舍。接口草案保留调用代码、候选签名、数据形状和替代路径。实施计划再说明实际改动、调用链、验证与回退。

路由命名、两个读取方法能否合并、使魔的方法清单、是否统一 DTO、物理存储、队列与调度、长期记忆具体表示仍可通过实现比较。仅凭这份草案不冻结这些细节，也不要求为每个候选立即添加生产类型。

## 15. 仍需一起判断的问题

1. **材料的公共身份。** 原始事件、进展、正式记忆版本、长期认识与独立保全的资料怎样定位和互相引用？用“从 v2 查原话”和“从一次实验反查引用版本”两个方向检查坐标是否足够。
2. **读取结果的公共表达。** 检索能否同时返回原文、进展、中期知识与长期认识，又不迫使 Workspace 了解各层存储？从缓存命中、正式原子的读取权限、检索到很久以前的进展和跨层查证这几种情况检查返回类型，核对什么时候可以复用已取得的正文。
3. **三种提交行为的独立性。** 交互写回、主动写入与被动加工能否在另一方延迟、失败或缺席时仍兑现各自承诺？用相同交互重交、空话题上的主动写入和第 28 轮仍缺四轮进展三个例子对照。

这三项需要在同一份设计里互相检验。例如一轮原文今天能够写成，几个月后却无法从某版决定回到当时的事件，说明只验证话题写入还不足以判断边界是否合适。反过来，若查询、引用和提交的约定允许多种内部实现共存，就可以分别深入各领域，同时保留更换实现的余地。
