"""AgentProfileFamiliar：图纸的创建与解析。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hivememory.core.errors import InvalidAgentProfileError, ResourceNotFoundError
from hivememory.core.models import OMNI_DOLL_PROFILE, AgentProfile, StoredAgentProfile
from hivememory.memory_library.agent_profiles.store import (
    BUILTIN_AGENT_IDS,
    AgentProfileStore,
    profile_from_fields,
)
from hivememory.patchouli.contracts.errors import ProfileResolutionError


class AgentProfileFamiliar:
    """管理图纸，并判断一份图纸能否用于执行。

    图纸有效与允许执行是两个判断：停用的图纸照常保存与管理，只在解析时被拒绝。
    """

    def __init__(self, store: AgentProfileStore) -> None:
        self._store = store

    async def create(self, agent_id: str, fields: Mapping[str, Any]) -> StoredAgentProfile:
        """用给出的字段新建图纸，遗漏的取默认值；标识已被占用时拒绝，不覆盖。"""
        submitted = dict(fields)
        persona = submitted.pop("persona", "")
        return self._store.create(profile_from_fields(agent_id, submitted, persona=persona))

    async def resolve(self, agent_alias: str | None) -> AgentProfile:
        """取得可以执行的图纸；没有指定别名或指定内置别名时，返回内置图纸的独立副本。

        自定义图纸缺失时抛出 ``ResourceNotFoundError``，损坏或已停用时抛出
        ``ProfileResolutionError``，都不回退到内置图纸。
        """
        alias = agent_alias.strip() if agent_alias else ""
        if not alias or alias in BUILTIN_AGENT_IDS:
            return OMNI_DOLL_PROFILE.model_copy(deep=True)
        try:
            stored = self._store.get(alias)
        except InvalidAgentProfileError as exc:
            raise ProfileResolutionError(agent_alias=alias, reason="invalid_config") from exc
        if stored is None:
            raise ResourceNotFoundError(details={"resource": "agent_profile", "agent_alias": alias})
        if not stored.profile.enabled:
            raise ProfileResolutionError(agent_alias=alias, reason="profile_disabled")
        return stored.profile


__all__ = ["AgentProfileFamiliar"]
