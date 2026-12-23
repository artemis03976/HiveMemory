"""PatchouliLocalRoutes 的类型化路由契约。"""

# route 声明在类体中生成常量，不是实例方法。
# ruff: noqa: N802, N805

from __future__ import annotations

from typing import TYPE_CHECKING

from hivememory.core.contracts.route import route

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Any

    from hivememory.core.models import AgentProfile, StoredAgentProfile


class PatchouliLocalRoutes:
    """仅供 Patchouli 局部总线挂载与调用的路由，处理者是各业务的使魔。"""

    @route("patchouli.local.agent_profile.create")
    async def AGENT_PROFILE_CREATE(agent_id: str, fields: Mapping[str, Any]) -> StoredAgentProfile:
        """用给出的字段新建图纸；字段不合格或标识已被占用时拒绝。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。

    @route("patchouli.local.agent_profile.resolve")
    async def AGENT_PROFILE_RESOLVE(agent_alias: str | None) -> AgentProfile:
        """按别名取得可以执行的图纸；缺失、损坏或已停用时拒绝。"""
        raise NotImplementedError  # 仅声明签名，不执行此函数。


__all__ = ["PatchouliLocalRoutes"]
