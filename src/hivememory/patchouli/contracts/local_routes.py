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
    from hivememory.patchouli.contracts.interaction_submission import InteractionReceipt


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


__all__ = ["PatchouliLocalRoutes"]
