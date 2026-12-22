"""PatchouliLocalRoutes 的类型化路由契约。"""

# route 声明在类体中生成常量，不是实例方法。
# ruff: noqa: N802, N805

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, overload

from hivememory.core.contracts.route import route

# 查话题概况的范围：话题池中的话题、按标识指定的话题、本库全部话题、某一轮之后收到交互的话题。
type TopicOverviewSelection = Literal["pool", "by_ids", "all", "changed"]

# 按位置读取的视图：整轮原文，或只取各轮的计量（位置、首次接收时间与估算 token 数）。
type TopicInteractionView = Literal["full", "measure"]

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
    from typing import Any
    from uuid import UUID

    from hivememory.components.bus.async_bus import AsyncSystemBus
    from hivememory.core.models import (
        ActorIdentity,
        AgentProfile,
        Interaction,
        InteractionMeasure,
        LogicalBlock,
        MemoryAccessPolicy,
        MemoryAtom,
        MemoryType,
        ProgressEntry,
        ProgressTask,
        TopicData,
        TopicFold,
        TopicInteraction,
        TopicOverview,
        WorkspaceIdentity,
    )
    from hivememory.core.models.pending import PendingAtomMaterializeTask
    from hivememory.engines.perception.models import TopicSettleMaterial
    from hivememory.engines.retrieval.models import RetrievalQuery
    from hivememory.patchouli.contracts.interaction_submission import InteractionSubmitResult
    from hivememory.patchouli.contracts.memory_management import MemoryListPage
    from hivememory.patchouli.contracts.memory_tasks import (
        MemoryGenerationAdmission,
        MemoryGenerationTask,
    )
    from hivememory.patchouli.contracts.topic_management import (
        TopicDeleteResult,
        TopicSettleResult,
    )
    from hivememory.patchouli.control.memory_generation.models import (
        MemoryGenerationResult,
        MemoryGenerationTaskSpec,
    )


class PatchouliLocalRoutes:
    """PatchouliBus 内部路由名。

    局部路由描述可组合的 Patchouli 原语；对外的用例由公开路由组合它们。
    """

    @route("memory.create")
    async def MEMORY_CREATE(
        belong_to: WorkspaceIdentity,
        *,
        from_actor: ActorIdentity,
        memory_type: MemoryType,
        title: str,
        summary: str = "",
        content: str = "",
        tags: list[str] | None = None,
        alias: str | None = None,
        access_policy: MemoryAccessPolicy | None = None,
    ) -> MemoryAtom:
        """以外部提交的材料创建记忆原子并持久化，原子的身份与时间在此确定，策略缺省为 PUBLIC。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("memory.list")
    async def MEMORY_LIST(
        *,
        belong_to: WorkspaceIdentity,
        from_actor: ActorIdentity,
        query: str | None = None,
        filters: dict[str, Any] | None = None,
        exclude_types: list[str] | None = None,
        limit: int = 20,
        cursor: str | None = None,
        enforce_actor_visibility: bool = True,
    ) -> MemoryListPage:
        """根据查询和过滤条件列出一页中期记忆原子。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("memory.get")
    async def MEMORY_GET(
        memory_id: UUID | str,
        *,
        belong_to: WorkspaceIdentity,
        from_actor: ActorIdentity,
        enforce_actor_visibility: bool = True,
    ) -> MemoryAtom | None:
        """根据记忆 ID 读取中期记忆原子。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("memory.update")
    async def MEMORY_UPDATE(
        memory_id: UUID,
        *,
        belong_to: WorkspaceIdentity,
        title: str | None = None,
        summary: str | None = None,
        content: str | None = None,
        alias: str | None = None,
        tags: list[str] | None = None,
        access_policy: MemoryAccessPolicy | None = None,
    ) -> MemoryAtom | None:
        """对外部手动的记忆编辑进行持久化处理；``access_policy`` 为 ``None`` 时不修改策略。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("memory.delete")
    async def MEMORY_DELETE(belong_to: WorkspaceIdentity, memory_id: UUID) -> bool:
        """删除中期记忆（供公共路由绑定）。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("memory.retrieve")
    async def MEMORY_RETRIEVE(query: RetrievalQuery) -> list[MemoryAtom]:
        """异步总线入口：只执行检索与活跃度刷新。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("memory.retrieve_by_aliases")
    async def MEMORY_RETRIEVE_BY_ALIASES(
        aliases: list[str], belong_to: WorkspaceIdentity, *, from_actor: ActorIdentity
    ) -> list[MemoryAtom]:
        """精确别名检索的异步总线入口。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("memory.record_hit")
    async def MEMORY_RECORD_HIT(
        memory_id: UUID | str, *, belong_to: WorkspaceIdentity, source: str = "system"
    ) -> Any:
        """记录一次命中事件。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("memory.record_citation")
    async def MEMORY_RECORD_CITATION(
        memory_id: UUID | str, *, belong_to: WorkspaceIdentity, source: str = "system"
    ) -> Any:
        """记录一次引用事件。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("memory.record_feedback")
    async def MEMORY_RECORD_FEEDBACK(
        memory_id: UUID | str, *, belong_to: WorkspaceIdentity, positive: bool, source: str = "user"
    ) -> Any:
        """记录用户反馈事件。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("memory.revive")
    async def MEMORY_REVIVE(memory_id: UUID | str, *, belong_to: WorkspaceIdentity) -> None:
        """将指定 Workspace 的中期记忆从休眠转为活跃。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("lifecycle.refresh_memory_vitality")
    async def REFRESH_MEMORY_VITALITY(
        memories: Iterable[MemoryAtom], persist: bool = False
    ) -> list[tuple[UUID, float]]:
        """批量刷新记忆生命力。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("lifecycle.run_gardening_once")
    async def LIFECYCLE_RUN_GARDENING_ONCE() -> dict[str, Any]:
        """执行一次生命周期垃圾回收，供全局调度器调用。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("generation.submit_settlement")
    async def GENERATION_SUBMIT_SETTLEMENT(
        material: TopicSettleMaterial,
    ) -> MemoryGenerationTask | None:
        """将话题的沉淀材料转为 SETTLE 任务，统一以归属对应的 system 为发起者。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("generation.submit_active")
    async def GENERATION_SUBMIT_ACTIVE(
        task: PendingAtomMaterializeTask, topic_id: str, *, belong_to: WorkspaceIdentity
    ) -> MemoryGenerationAdmission:
        """将一个 WRITE/UPDATE 意图转为主动生成任务，返回它的接纳结果。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("generation.execute_spec")
    async def GENERATION_EXECUTE_SPEC(
        spec: MemoryGenerationTaskSpec,
        *,
        on_commit_started: Callable[[], None],
    ) -> list[MemoryGenerationResult]:
        """执行统一生成任务规范，只返回结果不发布事件。

        开始写入记忆之前同步调用 ``on_commit_started``；此后的写入不被取消打断。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("memory_task.submit_generation")
    async def MEMORY_TASK_SUBMIT_GENERATION(
        spec: MemoryGenerationTaskSpec,
    ) -> MemoryGenerationTask:
        """提交一个不可变工作定义，并返回其接纳快照。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("memory_task.admit_generation")
    async def MEMORY_TASK_ADMIT_GENERATION(
        spec: MemoryGenerationTaskSpec,
    ) -> MemoryGenerationAdmission:
        """接纳一项生成任务，返回区分接纳、拒绝与结果未知的接纳结果。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("memory_task.list")
    async def MEMORY_TASK_LIST() -> list[MemoryGenerationTask]:
        """列出控制器当前仍保留的任务快照。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("memory_task.get")
    async def MEMORY_TASK_GET(task_id: str) -> MemoryGenerationTask | None:
        """按任务标识查询当前只读领域快照。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("memory_task.cancel")
    async def MEMORY_TASK_CANCEL(task_id: str, *, reason: str = "user_requested") -> bool:
        """请求取消指定任务，并发布被接纳的取消请求快照。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("memory_task.wait")
    async def MEMORY_TASK_WAIT(
        task_id: str, timeout: float | None = None
    ) -> MemoryGenerationTask | None:
        """等待指定任务并返回最新快照；不存在时返回 ``None``。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("memory_task.wait_many")
    async def MEMORY_TASK_WAIT_MANY(
        task_ids: list[str], timeout: float | None = None
    ) -> list[MemoryGenerationTask | None]:
        """在共享超时窗口内按请求顺序返回任务最新快照。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("memory_task.wait_all")
    async def MEMORY_TASK_WAIT_ALL(
        timeout: float | None = None,
    ) -> list[MemoryGenerationTask]:
        """等待调用时所有尚未进入领域终态的记忆生成任务。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("memory.get_agent_profile")
    async def GET_AGENT_PROFILE(agent_alias: str | None) -> AgentProfile:
        """Profile 解析的唯一实现：内置 Profile、按 agent_id 读取文件与三种失败原因。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("topic.receive_interaction")
    async def TOPIC_RECEIVE_INTERACTION(
        interaction: Interaction,
        target_topic_id: str | None,
        *,
        belong_to: WorkspaceIdentity,
    ) -> InteractionSubmitResult:
        """把一轮交互交给话题，返回实际所在的话题与这次是否新增。

        这一轮已有归属时沿用，否则按 ``target_topic_id`` 首次确认；时间线按交互标识追加或核对重交。
        调用方停止等待不撤回已经交出的接收。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("topic.prepare")
    async def TOPIC_PREPARE(
        interaction_id: str,
        target_topic_id: str,
        user_message: str,
        belong_to: WorkspaceIdentity,
    ) -> str:
        """为一轮确认话题，返回真实 topic_id；这一轮已有归属时沿用，不再按选择确认。

        ``user_message`` 是这一轮的用户消息，建新话题时作为它的初始请求。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("topic.get")
    async def TOPIC_GET(topic_id: str, *, belong_to: WorkspaceIdentity) -> TopicData | None:
        """读取短期话题上下文（纯读，无访问追踪副作用）。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("topic.list_workspaces")
    async def TOPIC_LIST_WORKSPACES() -> tuple[WorkspaceIdentity, ...]:
        """本实例已经建过话题库的 Workspace；任一话题库核对不了归属时整次失败，不交出残缺的清单。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("topic.list_overviews")
    async def TOPIC_LIST_OVERVIEWS(
        selection: TopicOverviewSelection,
        *,
        belong_to: WorkspaceIdentity,
        topic_ids: tuple[str, ...] | None = None,
        after_interaction_id: str | None = None,
    ) -> tuple[tuple[TopicOverview, ...], str | None]:
        """按范围查目标 Workspace 的话题概况，交回概况与游标；纯读，不改变话题池。

        ``pool`` 按最近访问在前给出池中的话题，含空话题；``by_ids`` 按 ``topic_ids`` 的顺序给出
        指定的话题，池外也可查，不存在的跳过，重复的各给一份，空元组得到空结果；``all`` 按建立顺序
        给出全部话题。这三种都是当前概况。``changed`` 给出 ``after_interaction_id`` 之后收到交互的
        话题的当前概况，按各话题最后一次追加的先后，起点为空时从第一轮算起，起点不是本库收下的交互时
        ``ResourceNotFoundError``。游标是同一次读取时本库最后追加的一轮的交互标识，只由 ``all`` 与
        ``changed`` 给出。``topic_ids`` 只属于 ``by_ids`` 且必须给出，``after_interaction_id`` 只属于
        ``changed``，不符时 ``ValueError``。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("topic.read_interactions")
    async def TOPIC_READ_INTERACTIONS(
        ranges: tuple[tuple[str, int, int], ...],
        *,
        belong_to: WorkspaceIdentity,
        view: TopicInteractionView = "full",
    ) -> tuple[TopicInteraction, ...] | tuple[InteractionMeasure, ...]:
        """按 ``(topic_id, 首位置, 末位置)`` 读取各段，按段的顺序、段内位置递增交回。

        ``full`` 交回整轮原文，``measure`` 只交回各轮的计量、不读原文；两种视图的范围规则相同。位置从
        1 起、两端都含；没有段、倒序、零起点或越过当前末轮时 ``ValueError``，话题不存在时
        ``ResourceNotFoundError``。任一段失败都不交回部分结果，也不截短或追到最新。调用方经
        ``read_topic_interactions`` 请求，按视图得到确定的返回类型。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("topic.get_generated_memories")
    async def TOPIC_GET_GENERATED_MEMORIES(
        topic_id: str, *, belong_to: WorkspaceIdentity
    ) -> frozenset[str] | None:
        """读取本话题生成的记忆；退役话题的日志删除之前同样交出，话题不存在时为空值。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("topic.of_interaction")
    async def TOPIC_OF_INTERACTION(
        interaction_id: str, *, belong_to: WorkspaceIdentity
    ) -> str | None:
        """这一轮已经确认或已经写成的话题标识；找不到时为空值。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("topic.record_generated_memories")
    async def TOPIC_RECORD_GENERATED_MEMORIES(
        topic_id: str,
        *,
        belong_to: WorkspaceIdentity,
        generated: frozenset[str],
        absorbed_into: Mapping[str, str],
    ) -> None:
        """把一次生成执行后本话题新生成的记忆与合并改指记到话题上；退役话题的日志删除之前照样记。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("topic.fold")
    async def TOPIC_FOLD(
        topic_id: str,
        *,
        belong_to: WorkspaceIdentity,
        interactions: tuple[LogicalBlock, ...],
        folds: tuple[TopicFold, ...],
    ) -> tuple[TopicFold, ...]:
        """为一次性沉淀折叠，返回这次生成要用的全部折叠记录。

        ``interactions`` 与 ``folds`` 是沉淀冻结的交互与折叠记录；话题的日志还在时（含退役话题）
        以话题当前的折叠记录代替冻结的那份，同一话题前面的沉淀折过的轮次不再折。最后一次折叠之后
        的原文超过折叠阈值时，为除保留的最近几轮之外的轮次写摘要，追加到话题的日志，返回的记录带上
        这一次；话题已经删除或磁盘写不下时不写，写回失败不抛出。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("topic.record_settled")
    async def TOPIC_RECORD_SETTLED(
        topic_id: str, *, belong_to: WorkspaceIdentity, settled_until: int
    ) -> None:
        """一次沉淀到达终态，在话题的日志中记下它覆盖到第几轮；话题已被删除时不记。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("topic.settle_and_retire")
    async def TOPIC_SETTLE_AND_RETIRE(
        belong_to: WorkspaceIdentity, topic_id: str
    ) -> TopicSettleResult:
        """手动沉淀并退役指定话题。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("topic.delete")
    async def TOPIC_DELETE(belong_to: WorkspaceIdentity, topic_id: str) -> TopicDeleteResult:
        """删除话题的日志与内存中的状态，不沉淀；正被占用时报 ``removed=False``。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("short_term.read_entries")
    async def SHORT_TERM_READ_ENTRIES(
        topic_id: str,
        *,
        belong_to: WorkspaceIdentity,
        first_entry: int | None = None,
        last_entry: int | None = None,
    ) -> tuple[ProgressEntry, ...]:
        """按编号递增读回话题第 ``first_entry``～``last_entry`` 条已写成的进展，首末都包含。

        编号从 1 起；省略首端从第一条开始，省略末端读到末条；负数从这次读取看到的末条向前数，``-1`` 是
        末条。超出已有编号的部分落空，尚无进展时为空，任一端为 0 时 ``ValueError``。只读短期库，不取
        原文、不触发加工，没有写作者时照常可读；短期停用、库没有打开或正在关闭时
        ``ResourceUnavailableError``。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("short_term.get_scheduled_until")
    async def SHORT_TERM_GET_SCHEDULED_UNTIL(
        topic_ids: tuple[str, ...], *, belong_to: WorkspaceIdentity
    ) -> dict[str, int]:
        """各话题已经连续安排到的位置：有待办时取末项的末轮，否则取短期库末条的末轮，都没有时为 0。

        结果只用来划批，能否接续由接纳时的核对决定。短期记忆不可用或正在关闭时以
        ``ResourceUnavailableError`` 拒绝。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("short_term.submit_progress_tasks")
    async def SHORT_TERM_SUBMIT_PROGRESS_TASKS(tasks: tuple[ProgressTask, ...]) -> None:
        """整批接纳同一话题首尾相接的一批进展任务，要么全部登记，要么一项都不登记。

        批的形状不对时 ``ValueError``；首项不从已安排位置的下一轮开始时 ``TopicConflictError``
        （``progress_not_contiguous``），带回已安排位置；短期记忆不可用、正在关闭或这个话题已经暂停
        （``progress_paused``）时 ``ResourceUnavailableError``。成功返回即表示本次运行中短期记忆已经承担
        整批任务，写成与否由短期记忆逐项完成。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("runtime.models.warmup")
    async def RUNTIME_MODELS_WARMUP() -> None:
        """后台预热所有推理模型 (Embedding + Reranker)"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("runtime.models.prefetch")
    async def RUNTIME_MODELS_PREFETCH() -> None:
        """在后台开始加载尚未加载的推理模型并立即返回"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("runtime.models.ready")
    async def RUNTIME_MODELS_READY() -> bool:
        """检查推理模型是否就绪：每个启用的模型至少成功加载过一次，且当前不处于加载失败状态"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("runtime.models.failed")
    async def RUNTIME_MODELS_FAILED() -> list[str]:
        """列出最近一次加载失败的推理模型名；重新开始加载后不再列出"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("runtime.storage_health")
    async def RUNTIME_STORAGE_HEALTH() -> bool:
        """存储层健康检查"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    ALL = (
        MEMORY_CREATE,
        MEMORY_LIST,
        MEMORY_GET,
        MEMORY_UPDATE,
        MEMORY_DELETE,
        MEMORY_RETRIEVE,
        MEMORY_RETRIEVE_BY_ALIASES,
        MEMORY_RECORD_HIT,
        MEMORY_RECORD_CITATION,
        MEMORY_RECORD_FEEDBACK,
        MEMORY_REVIVE,
        REFRESH_MEMORY_VITALITY,
        LIFECYCLE_RUN_GARDENING_ONCE,
        GENERATION_SUBMIT_SETTLEMENT,
        GENERATION_SUBMIT_ACTIVE,
        GENERATION_EXECUTE_SPEC,
        MEMORY_TASK_SUBMIT_GENERATION,
        MEMORY_TASK_ADMIT_GENERATION,
        MEMORY_TASK_LIST,
        MEMORY_TASK_GET,
        MEMORY_TASK_CANCEL,
        MEMORY_TASK_WAIT,
        MEMORY_TASK_WAIT_MANY,
        MEMORY_TASK_WAIT_ALL,
        GET_AGENT_PROFILE,
        TOPIC_RECEIVE_INTERACTION,
        TOPIC_PREPARE,
        TOPIC_GET,
        TOPIC_LIST_WORKSPACES,
        TOPIC_LIST_OVERVIEWS,
        TOPIC_READ_INTERACTIONS,
        TOPIC_GET_GENERATED_MEMORIES,
        TOPIC_OF_INTERACTION,
        TOPIC_RECORD_GENERATED_MEMORIES,
        TOPIC_FOLD,
        TOPIC_RECORD_SETTLED,
        TOPIC_SETTLE_AND_RETIRE,
        TOPIC_DELETE,
        SHORT_TERM_READ_ENTRIES,
        SHORT_TERM_GET_SCHEDULED_UNTIL,
        SHORT_TERM_SUBMIT_PROGRESS_TASKS,
        RUNTIME_MODELS_WARMUP,
        RUNTIME_MODELS_PREFETCH,
        RUNTIME_MODELS_READY,
        RUNTIME_MODELS_FAILED,
        RUNTIME_STORAGE_HEALTH,
    )


@overload
async def read_topic_interactions(
    bus: AsyncSystemBus,
    ranges: tuple[tuple[str, int, int], ...],
    *,
    belong_to: WorkspaceIdentity,
    view: Literal["full"] = ...,
) -> tuple[TopicInteraction, ...]: ...
@overload
async def read_topic_interactions(
    bus: AsyncSystemBus,
    ranges: tuple[tuple[str, int, int], ...],
    *,
    belong_to: WorkspaceIdentity,
    view: Literal["measure"],
) -> tuple[InteractionMeasure, ...]: ...
async def read_topic_interactions(
    bus: AsyncSystemBus,
    ranges: tuple[tuple[str, int, int], ...],
    *,
    belong_to: WorkspaceIdentity,
    view: TopicInteractionView = "full",
) -> tuple[TopicInteraction, ...] | tuple[InteractionMeasure, ...]:
    """经局部总线请求 ``topic.read_interactions``，按 ``view`` 的字面量给出确定的返回类型。

    路由声明只能有一个返回类型，只好写成两种视图的并集。这个函数只转发请求，存在的理由是用重载把
    “原文视图得到整轮、计量视图得到计量”交给静态检查：读错视图的字段在检查时就报错，直接请求路由
    得到的并集也会在读任一侧独有的字段时报错。调用方都经它读取。结果与视图相符由处理函数遵守路由
    契约保证，这里不另作运行时检查。
    """
    return await bus.request(
        PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS, ranges, belong_to=belong_to, view=view
    )
