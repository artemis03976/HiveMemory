"""Agent Profile 的解析：内置 Profile、按 agent_id 读取文件与三种失败原因。

Profile 不是记忆，解析只读 Profile 存储，不依赖中期记忆。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from hivememory.core.errors import InvalidAgentProfileError, ResourceNotFoundError
from hivememory.core.models import OMNI_DOLL_PROFILE, AgentProfile
from hivememory.patchouli.contracts.errors import ProfileResolutionError

if TYPE_CHECKING:
    from hivememory.memory_library.agent_profiles import AgentProfileStore


def resolve_agent_profile(store: AgentProfileStore, agent_alias: str | None) -> AgentProfile:
    """Profile 解析的唯一实现。

    只有未指定 agent_id 或明确选择内置 ``default`` / ``omni_doll`` 时才返回 Omni-Doll。其余 agent_id
    读取 AgentProfileStore（全局，不按 Workspace 区分）：没有文件时抛出 ``ResourceNotFoundError``，
    文件不合格（``invalid_config``）或已停用（``profile_disabled``）时抛出
    ``ProfileResolutionError``，都不降级为内置 Profile。每次都直接读文件，文件的改动在下一次解析时
    生效。
    """
    normalized_alias = agent_alias.strip() if agent_alias else ""
    if not normalized_alias or normalized_alias in ("default", "omni_doll"):
        return OMNI_DOLL_PROFILE.model_copy(deep=True)

    try:
        stored = store.get(normalized_alias)
    except InvalidAgentProfileError as exc:
        raise ProfileResolutionError(agent_alias=normalized_alias, reason="invalid_config") from exc
    if stored is None:
        raise ResourceNotFoundError(
            details={"resource": "agent_profile", "agent_alias": normalized_alias}
        )
    if not stored.profile.enabled:
        raise ProfileResolutionError(agent_alias=normalized_alias, reason="profile_disabled")
    return stored.profile


__all__ = ["resolve_agent_profile"]
