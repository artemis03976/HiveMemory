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
        ActorIdentity,
        AgentProfile,
        IdentityScope,
        Interaction,
        MemoryAtom,
        StoredAgentProfile,
        TopicData,
        TopicSnapshot,
    )
    from hivememory.core.protocol.models import InteractionPayload, RetrievalRequest
    from hivememory.patchouli.contracts.interaction_submission import (
        InteractionOrigin,
        InteractionReceipt,
        InteractionStatus,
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
        """修改已有 Profile 中给出的字段，agent_id 不变；不存在时抛出 ``ResourceNotFoundError``。

        内置与保留的名字、已损坏的文件和不合格的结果以 ``InvalidAgentProfileError`` 拒绝。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.agent_profile.delete")
    async def AGENT_PROFILE_DELETE(agent_id: str) -> bool:
        """删除 Profile，返回是否确有 Profile 被删除；损坏的文件同样可以删除。

        内置与保留的名字以 ``InvalidAgentProfileError`` 拒绝。
        """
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
    ) -> tuple[TopicSnapshot, ...]:
        """列出目标 Workspace 的活跃话题快照。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.topic.get_data")
    async def TOPIC_GET_DATA(*, identity_scope: IdentityScope, topic_id: str) -> TopicData | None:
        """无副作用读取调用方可见的完整话题数据。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.topic.of_interaction")
    async def TOPIC_OF_INTERACTION(
        *, identity_scope: IdentityScope, interaction_id: str
    ) -> str | None:
        """收下这一轮交互的话题标识；只认目标 Workspace 中日志还在的话题，找不到时为空值。

        话题日志记着每一轮的交互标识，进程重启之后同样查得到。外部会话的下一轮据此续接上一轮
        所在的话题。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.topic.receive")
    async def TOPIC_RECEIVE(
        *, identity_scope: IdentityScope, requested_topic_id: str, interaction: Interaction
    ) -> InteractionReceipt:
        """把一轮已封口的交互写进话题时间线，写成之后才返回；只接受 Workspace 的 ``system`` 操作。

        ``requested_topic_id`` 是已有话题的标识，或以 ``NEW_TOPIC`` 新开话题；目标不存在时抛出
        ``ResourceNotFoundError``，不改为新开。已经写成的一轮按 ``interaction_id`` 认出：内容
        相同就返回首次的结果，不看这次的目标；内容不同时抛出 ``TopicConflictError``。交互或话题
        属于另一个 Workspace 时抛出 ``WorkspaceMismatchError``。

        存储错误（``storage.*``）表示结果不明或暂时无法核对，以相同的标识和内容重交即可。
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
        participant: ActorIdentity,
        payload: InteractionPayload,
        requested_topic_id: str = "NEW_TOPIC",
        interaction_id: str | None = None,
        origin: InteractionOrigin = "workspace_port",
        timeout_seconds: float | None = None,
    ) -> InteractionSubmitResult:
        """提交一份已发生的交互载荷并等待它应用，返回结局；队列按 interaction_id 幂等接纳。

        ``identity_scope`` 只提供归属，``participant`` 是交互中的 Agent，记为
        交互的发起者。目标为 ``NEW_TOPIC`` 时话题在应用时建立，这一轮的用户消息
        作为它的摘要。时限为空时等到终态，到时限仍未应用完成时结局为
        ``pending``；队列容量已满或已停止以 ``InteractionAdmissionUnavailableError``
        拒绝，可用同一标识重试。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.interaction.status")
    async def INTERACTION_STATUS(
        *, identity_scope: IdentityScope, interaction_id: str
    ) -> InteractionStatus | None:
        """查询交互在提交队列中的进度；未被接纳时返回 ``None``。

        同名交互属于其他 Workspace 时报冲突；成功时给出实际所在的话题。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.public.interaction.wait")
    async def INTERACTION_WAIT(
        *, identity_scope: IdentityScope, interaction_id: str, timeout_seconds: float | None
    ) -> InteractionStatus | None:
        """等待已接纳的交互应用到终态或时限，返回此时的进度；未被接纳时返回 ``None``。

        超时时进度仍为 ``pending``，时限为空时等到终态；归属校验与状态查询相同。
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
        target_topic_id: str,
        user_message: str,
    ) -> str:
        """确认或建立一轮的目标话题（建新话题时池满，先让最久没用的话题退役），返回真实话题标识。

        已有话题确认存在并刷新驻留；``NEW_TOPIC`` 时建立话题，``user_message`` 是这一轮的
        用户消息，作为新话题的摘要。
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
        TOPIC_GET_DATA,
        TOPIC_OF_INTERACTION,
        TOPIC_RECEIVE,
        MEMORY_RETRIEVE,
        MEMORY_RETRIEVE_BY_ALIASES,
        GET_AGENT_PROFILE,
        MEMORY_READ,
        INTERACTION_SUBMIT,
        INTERACTION_STATUS,
        INTERACTION_WAIT,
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
