"""PatchouliRoutes 的类型化路由契约。"""

# route 声明在类体中生成常量，不是实例方法。
# ruff: noqa: N802, N805

from __future__ import annotations

from typing import TYPE_CHECKING

from hivememory.core.contracts.route import route

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Any
    from uuid import UUID

    from hivememory.core.models import (
        AgentProfile,
        IdentityScope,
        Interaction,
        MemoryAtom,
        StoredAgentProfile,
        TopicListItem,
        TopicReading,
        TopicReadTarget,
        TopicRecentInteractions,
    )
    from hivememory.core.protocol.models import RetrievalRequest
    from hivememory.patchouli.contracts.interaction_submission import (
        InteractionOrigin,
        InteractionSubmitResult,
    )
    from hivememory.patchouli.contracts.memory_intent import (
        MemoryIntent,
        MemoryIntentSubmissionResult,
    )
    from hivememory.patchouli.contracts.memory_management import (
        MemoryCreation,
        MemoryEdit,
        MemoryListPage,
    )
    from hivememory.patchouli.contracts.memory_tasks import MemoryGenerationTask
    from hivememory.patchouli.contracts.topic_management import (
        TopicDeleteResult,
        TopicDetail,
        TopicSettleResult,
    )


class PatchouliRoutes:
    """由 Patchouli 提供的全局 RPC 名称与签名。"""

    @route("patchouli.public.memory.create")
    async def MEMORY_CREATE(identity_scope: IdentityScope, creation: MemoryCreation) -> MemoryAtom:
        """以调用方提交的材料创建属于目标 Workspace 的记忆，返回持久化后的原子。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.memory.list")
    async def MEMORY_LIST(
        *,
        identity_scope: IdentityScope,
        query: str | None = None,
        filters: dict[str, str] | None = None,
        limit: int = 20,
        exclude_types: list[str] | None = None,
        cursor: str | None = None,
        refresh_vitality: bool = True,
    ) -> MemoryListPage:
        """按管理读取视角列出目标 Workspace 的一页记忆；``cursor`` 取上一页的游标。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.memory.get")
    async def MEMORY_GET(
        memory_id: UUID | str, *, identity_scope: IdentityScope, refresh_vitality: bool = True
    ) -> MemoryAtom | None:
        """读取单条记忆，并按请求刷新生命力。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.memory.update")
    async def MEMORY_UPDATE(
        memory_id: UUID | str, *, identity_scope: IdentityScope, edit: MemoryEdit
    ) -> MemoryAtom | None:
        """以调用方提交的部分编辑修改目标归属下的记忆；记忆不存在时返回 None。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.memory.delete")
    async def MEMORY_DELETE(memory_id: UUID | str, *, identity_scope: IdentityScope) -> bool:
        """删除目标 Workspace 的指定记忆。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.memory.record_feedback")
    async def MEMORY_RECORD_FEEDBACK(
        memory_id: UUID | str, *, identity_scope: IdentityScope, positive: bool, source: str
    ) -> Any:
        """记录目标记忆的正向或负向反馈。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.memory_task.list")
    async def MEMORY_TASK_LIST(*, identity_scope: IdentityScope) -> list[MemoryGenerationTask]:
        """列出目标 Workspace 的记忆生成任务快照。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.memory_task.get")
    async def MEMORY_TASK_GET(
        task_id: str, *, identity_scope: IdentityScope
    ) -> MemoryGenerationTask:
        """读取本 Workspace 的任务；不存在与越域统一抛出 ``ResourceNotFoundError``。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.memory_task.cancel")
    async def MEMORY_TASK_CANCEL(task_id: str, *, identity_scope: IdentityScope) -> bool:
        """请求取消目标 Workspace 的记忆生成任务。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    # Agent Profile 是全局的，不属于任何 Workspace：以下路由不接收 scope，调用方在
    # 调用之前完成授权，agent 能在哪个 Workspace 工作由访问登记决定。

    @route("patchouli.public.agent_profile.create")
    async def AGENT_PROFILE_CREATE(agent_id: str, fields: Mapping[str, Any]) -> StoredAgentProfile:
        """新建 Agent Profile；同名 Profile 已存在时拒绝，不覆盖。

        ``fields`` 是 title、summary、persona、model、temperature、top_p 与 enabled 中
        给出的部分，其余取默认值；不合格时以 ``InvalidAgentProfileError`` 拒绝。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.agent_profile.update")
    async def AGENT_PROFILE_UPDATE(agent_id: str, changes: Mapping[str, Any]) -> StoredAgentProfile:
        """修改已有 Profile 中给出的字段，agent_id 不变；不存在时抛出 ``ResourceNotFoundError``。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.agent_profile.delete")
    async def AGENT_PROFILE_DELETE(agent_id: str) -> bool:
        """删除 Profile，返回是否确有 Profile 被删除。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.agent_profile.seed_presets")
    async def AGENT_PROFILE_SEED_PRESETS() -> list[str]:
        """初次部署时写入尚不存在的预设 Profile，返回写入的 agent_id；不经授权。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.agent_profile.list")
    async def AGENT_PROFILE_LIST() -> list[StoredAgentProfile]:
        """按 agent_id 排序列出全部合格的 Profile，含停用的。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.topic.list_active")
    async def TOPIC_LIST_ACTIVE(
        *, identity_scope: IdentityScope, include_empty: bool = False
    ) -> tuple[TopicListItem, ...]:
        """列出目标 Workspace 话题池中的话题，最近访问的在前；每个话题只读末轮与末条进展，交付概况、
        末轮节选、进展条数与末条正文。短期记忆停用或短期库没有打开时条数与末条为空值。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.topic.get_detail")
    async def TOPIC_GET_DETAIL(*, identity_scope: IdentityScope, topic_id: str) -> TopicDetail:
        """按标识读取单个话题的详情：概况、末轮与所用的模型、短期记忆写成的全部进展，以及进展还没有
        覆盖的最近至多 3 轮的节选。

        话题池外的话题同样可读；不存在或不属于 scope 的 Workspace 时 ``ResourceNotFoundError``。短期
        记忆停用或短期库没有打开时进展为空值，话题自身的资料照常交付。不算访问，不换入话题，不触发
        加工。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.topic.get_data")
    async def TOPIC_GET_DATA(
        *, identity_scope: IdentityScope, topic_id: str, recent_limit: int
    ) -> TopicRecentInteractions | None:
        """无副作用读取选中话题的元信息与最近至多 ``recent_limit`` 轮交互；话题不在时为空值。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.topic.read_history")
    async def TOPIC_READ_HISTORY(
        *, identity_scope: IdentityScope, target: TopicReadTarget
    ) -> TopicReading | None:
        """按读取目标无副作用地取一个话题的历史：概况，以及打开时的最近几轮、浏览或读原文时指定的
        各轮，或单读的一个事件与下一个事件的序号。

        话题池外的话题同样可读；不存在或不属于 scope 的 Workspace 时为空值，不透露是否存在。一次至多
        取回所指定范围开头的若干轮；指定的轮次或事件不在话题中时交回概况、不带材料。不算访问，不换入
        话题，不触发加工。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.topic.of_interaction")
    async def TOPIC_OF_INTERACTION(
        *, identity_scope: IdentityScope, interaction_id: str
    ) -> str | None:
        """这一轮已经确认或已经写成的话题标识；归属未知时为空值。

        时间线记着每一轮的交互标识，进程重启之后同样查得到；只确认过、还没写成的归属只在进程内。
        查到话题不代表整轮已经写成。纯查询：不路由、不建题、不算访问。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.memory.retrieve")
    async def MEMORY_RETRIEVE(request: RetrievalRequest) -> list[MemoryAtom]:
        """语义检索 backing（能力层授权 ``memory.search``），返回完整原子列表。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.memory.retrieve_by_aliases")
    async def MEMORY_RETRIEVE_BY_ALIASES(
        aliases: list[str], identity_scope: IdentityScope
    ) -> list[MemoryAtom]:
        """alias 批量读取 backing，按 READ/RUN/UPDATE 本次授权 scope 返回，只含实际可读的完整原子。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.get_agent_profile")
    async def GET_AGENT_PROFILE(agent_alias: str | None) -> AgentProfile:
        """解析可以执行的 Profile：内置 omni_doll，或已启用的 Profile 文件。

        缺失时抛出 ``ResourceNotFoundError``；文件不合格或已停用时抛出
        ``ProfileResolutionError``，不回退到内置 Profile。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.memory.read")
    async def MEMORY_READ(
        memory_id: UUID | str, *, identity_scope: IdentityScope, refresh_vitality: bool = True
    ) -> MemoryAtom | None:
        """Actor-visible 的 canonical UUID 点读 backing，读取视图按本次授权 scope 交付。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.interaction.submit")
    async def INTERACTION_SUBMIT(
        *,
        identity_scope: IdentityScope,
        interaction: Interaction,
        target_topic_id: str | None,
        origin: InteractionOrigin,
        timeout_seconds: float | None = None,
    ) -> InteractionSubmitResult:
        """把一轮封口交互交给话题线程并等待它写成，返回实际所在的话题与这次是否新增。

        ``identity_scope`` 只提供归属，参与者与交互标识取自交互本身。这一轮已有归属时沿用，否则按
        ``target_topic_id``（已有话题或 ``NEW_TOPIC``）首次确认。时间线按交互标识核对：原样重交
        返回原结果，内容不同报告 ``TopicConflictError``。没有交给话题线程时以
        ``InteractionAdmissionUnavailableError`` 拒绝，交出后等待到期或存储没能确认写成时以
        ``InteractionApplyUnavailableError`` 交回，都可用同一标识与同一交互重发。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.memory_intent.submit")
    async def MEMORY_INTENT_SUBMIT(
        *, intent: MemoryIntent, identity_scope: IdentityScope
    ) -> MemoryIntentSubmissionResult:
        """提交记忆意图；结果由 Patchouli 生成链决定并经任务观察 API 查询。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.topic.prepare")
    async def PREPARE_TOPIC(
        *,
        identity_scope: IdentityScope,
        interaction_id: str,
        target_topic_id: str,
        user_message: str,
    ) -> str:
        """为一轮确认话题，返回真实话题标识；这一轮已有归属时沿用，不再按选择确认。

        已有话题必须存在，换出不影响确认；``NEW_TOPIC`` 时建立由交互标识推出的话题，
        ``user_message`` 作为它的初始请求。只有首次确认算一次话题池访问。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.topic.settle_and_retire")
    async def SETTLE_AND_RETIRE_TOPIC(
        *, identity_scope: IdentityScope, topic_id: str
    ) -> TopicSettleResult:
        """通过本地总线沉淀并退役话题（生命周期变更授权在能力层），返回稳定业务结果。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.topic.delete")
    async def DELETE_TOPIC(*, identity_scope: IdentityScope, topic_id: str) -> TopicDeleteResult:
        """通过本地总线删除话题（生命周期变更授权在能力层），不沉淀。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.record_memory_citation")
    async def RECORD_MEMORY_CITATION(
        memory_id: str | UUID, *, identity_scope: IdentityScope, source: str = "mtp"
    ) -> Any:
        """记录一次记忆引用事件。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.memory.record_retrieval_hits")
    async def RECORD_RETRIEVAL_HITS(
        memory_ids: Sequence[str | UUID], *, identity_scope: IdentityScope, source: str
    ) -> None:
        """为一批检索到的记忆逐条记录命中，尽力而为，单条失败只记日志。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.storage.available")
    async def STORAGE_AVAILABLE() -> bool:
        """读取存储是否可用，供提示词的离线提示。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.models.warmup")
    async def WARMUP_MODELS() -> None:
        """预热 Patchouli 使用的模型。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.models.prefetch")
    async def PREFETCH_MODELS() -> None:
        """在后台开始加载尚未加载的推理模型并立即返回，只保证加载已经开始；已加载或正在加载的模型不受影响。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.models.ready")
    async def MODELS_READY() -> bool:
        """读取推理模型是否就绪：每个启用的模型至少成功加载过一次，且当前不处于加载失败状态；空闲卸载不改变就绪。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.models.failed")
    async def MODELS_FAILED() -> list[str]:
        """列出最近一次加载失败的推理模型名，供就绪检查区分“仍在加载”与“加载失败”；重新开始加载后不再列出。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    ALL = (
        MEMORY_CREATE,
        MEMORY_LIST,
        MEMORY_GET,
        MEMORY_UPDATE,
        MEMORY_DELETE,
        MEMORY_RECORD_FEEDBACK,
        MEMORY_TASK_LIST,
        MEMORY_TASK_GET,
        MEMORY_TASK_CANCEL,
        AGENT_PROFILE_CREATE,
        AGENT_PROFILE_UPDATE,
        AGENT_PROFILE_DELETE,
        AGENT_PROFILE_LIST,
        AGENT_PROFILE_SEED_PRESETS,
        TOPIC_LIST_ACTIVE,
        TOPIC_GET_DETAIL,
        TOPIC_GET_DATA,
        TOPIC_READ_HISTORY,
        TOPIC_OF_INTERACTION,
        MEMORY_RETRIEVE,
        MEMORY_RETRIEVE_BY_ALIASES,
        GET_AGENT_PROFILE,
        MEMORY_READ,
        INTERACTION_SUBMIT,
        MEMORY_INTENT_SUBMIT,
        PREPARE_TOPIC,
        SETTLE_AND_RETIRE_TOPIC,
        DELETE_TOPIC,
        RECORD_MEMORY_CITATION,
        RECORD_RETRIEVAL_HITS,
        STORAGE_AVAILABLE,
        WARMUP_MODELS,
        PREFETCH_MODELS,
        MODELS_READY,
        MODELS_FAILED,
    )


__all__ = ["PatchouliRoutes"]
