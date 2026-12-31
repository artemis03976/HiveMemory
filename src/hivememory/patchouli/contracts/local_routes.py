"""PatchouliLocalRoutes 的类型化路由契约。"""

# route 声明在类体中生成常量，不是实例方法。
# ruff: noqa: N802, N805

from __future__ import annotations

from typing import TYPE_CHECKING

from hivememory.core.contracts.route import route

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Any

    from hivememory.core.models import (
        AgentProfile,
        Interaction,
        StoredAgentProfile,
        WorkspaceIdentity,
    )
    from hivememory.engines.perception import ProgressPlan
    from hivememory.memory_library.short_term.models import ProgressEntry
    from hivememory.memory_library.topics.models import TimelineObservation, TopicInteraction
    from hivememory.patchouli.contracts.interaction_submission import InteractionReceipt
    from hivememory.patchouli.contracts.progress_tasks import ProgressTask


class PatchouliLocalRoutes:
    """仅供 Patchouli 局部总线挂载与调用的路由，处理者是各业务的使魔。"""

    @route("patchouli.local.agent_profile.create")
    async def AGENT_PROFILE_CREATE(agent_id: str, fields: Mapping[str, Any]) -> StoredAgentProfile:
        """用给出的字段新建图纸；字段不合格或标识已被占用时拒绝。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.local.agent_profile.update")
    async def AGENT_PROFILE_UPDATE(agent_id: str, changes: Mapping[str, Any]) -> StoredAgentProfile:
        """修改已有图纸中给出的字段；图纸不存在、已损坏或结果不合格时拒绝。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.local.agent_profile.list")
    async def AGENT_PROFILE_LIST() -> list[StoredAgentProfile]:
        """按标识排序列出全部合格的图纸，含停用的。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.local.agent_profile.delete")
    async def AGENT_PROFILE_DELETE(agent_id: str) -> bool:
        """删除图纸，返回是否确有图纸被删除。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.local.agent_profile.resolve")
    async def AGENT_PROFILE_RESOLVE(agent_alias: str | None) -> AgentProfile:
        """按别名取得可以执行的图纸；缺失、损坏或已停用时拒绝。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.local.topic.receive")
    async def TOPIC_RECEIVE(
        *, belong_to: WorkspaceIdentity, requested_topic_id: str, interaction: Interaction
    ) -> InteractionReceipt:
        """把一轮交互写进指定的话题或新开的话题；已经写成的一轮返回首次的结果。

        已经确定过话题、尚未写成的一轮写进原来的话题，不看这次的指定。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.local.topic.list_workspaces")
    async def TOPIC_LIST_WORKSPACES() -> tuple[WorkspaceIdentity, ...]:
        """有非空时间线的全部归属，每个归属一次；有停用话题的归属照样列出。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.local.topic.get_timeline_positions")
    async def TOPIC_GET_TIMELINE_POSITIONS(
        *, belong_to: WorkspaceIdentity
    ) -> Mapping[str, int | None]:
        """这一归属下各非空时间线此刻的末位，以话题标识作键；停用的话题末位为 ``None``。

        每次交出一份新的只读位置表，之后写成的轮次不改变它；建空话题、登记归属与原样重交都不占位置。
        读者自行记下观测时刻并保存观测，比较两次观测得到各话题新增的区间。只读索引。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.local.topic.get_interactions")
    async def TOPIC_GET_INTERACTIONS(
        *, belong_to: WorkspaceIdentity, topic_id: str, first_position: int, last_position: int
    ) -> tuple[TopicInteraction, ...]:
        """一个话题中首末之间（都包含）的连续整轮；末位超出时间线或原文不完整时拒绝。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.local.short_term.last_positions")
    async def SHORT_TERM_LAST_POSITIONS(
        *, belong_to: WorkspaceIdentity, topic_ids: tuple[str, ...]
    ) -> dict[str, int]:
        """各话题的进展已经覆盖到的位置，还没有进展的话题为 0。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.local.short_term.list_entries")
    async def SHORT_TERM_LIST_ENTRIES(
        *,
        belong_to: WorkspaceIdentity,
        topic_id: str,
        first_entry: int | None,
        last_entry: int | None,
    ) -> tuple[ProgressEntry, ...]:
        """一个话题按编号闭区间依次的进展条目，为 ``None`` 的一端不设限。

        负数从末条向前数，``-1`` 是末条；超出已有编号的部分落空，没有这样的条目时为空。任一端为 0 时
        以 ``ValueError`` 拒绝。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.local.short_term.get_scheduled_until")
    async def SHORT_TERM_GET_SCHEDULED_UNTIL(
        *, belong_to: WorkspaceIdentity, topic_ids: tuple[str, ...]
    ) -> dict[str, int]:
        """各话题的已安排位置，即短期已经连续承担到的轮次；还没有进展也没有任务的话题为 0。

        排队、正在写、等待重试或暂停的任务都算已安排，取这个话题最后一项的末轮；没有这样的任务时就是
        进展已经写到的位置。没有进展的接纳与执行时，已安排与已写相同。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.local.short_term.write_progress")
    async def SHORT_TERM_WRITE_PROGRESS(*, task: ProgressTask) -> ProgressEntry:
        """把任务的一段整轮写成话题的下一条进展，返回写成的条目。

        不从已有进展的末轮之后接上时以 ``TopicConflictError``（``progress_not_contiguous``）拒绝，
        不读原文也不调用模型；模型调用或解析失败时不写入，原样传出错误。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.local.perception.plan_progress_tasks")
    async def PERCEPTION_PLAN_PROGRESS_TASKS(
        *, observation: TimelineObservation
    ) -> dict[str, ProgressPlan]:
        """按这次观测划分各题：有原文要读或有旧残余的话题各给出这次结束的段与留下的尾段。

        只划分，不推进感知保存的观测与残余，不组装任务，也不接纳或写进展；同一状态下重复调用得到
        同样的划分。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.local.progress.accept")
    async def PROGRESS_ACCEPT(*, tasks: tuple[ProgressTask, ...]) -> None:
        """整批接纳同一话题、已按位置排列的一组任务，排在这个话题已有的任务后面，逐项写成进展。

        正常返回即已接纳；消费者没有运行时以 ``WorkQueueClosedError`` 拒绝。不判断范围是否与已有的
        任务重复。接纳不代表写成，实际写到哪里以进展库为准。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。


__all__ = ["PatchouliLocalRoutes"]
