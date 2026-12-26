"""PatchouliRoutes 的类型化路由契约。"""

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
        IdentityScope,
        Interaction,
        StoredAgentProfile,
    )
    from hivememory.patchouli.contracts.interaction_submission import (
        InteractionReceipt,
    )


class PatchouliRoutes:
    """由 Patchouli 提供的全局 RPC 名称与签名。"""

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

    @route("patchouli.public.agent_profile.list")
    async def AGENT_PROFILE_LIST() -> list[StoredAgentProfile]:
        """按 agent_id 排序列出全部合格的 Profile，含停用的。"""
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

    @route("patchouli.public.get_agent_profile")
    async def GET_AGENT_PROFILE(agent_alias: str | None) -> AgentProfile:
        """解析可以执行的 Profile：内置 omni_doll，或已启用的 Profile 文件。

        缺失时抛出 ``ResourceNotFoundError``；文件不合格或已停用时抛出
        ``ProfileResolutionError``，不回退到内置 Profile。
        """
        raise NotImplementedError  # 仅声明签名，不执行此函数。


__all__ = ["PatchouliRoutes"]
