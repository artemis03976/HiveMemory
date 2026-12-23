"""AgentProfileFamiliar：图纸的管理与解析。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hivememory.core.errors import InvalidAgentProfileError, ResourceNotFoundError
from hivememory.core.models import OMNI_DOLL_PROFILE, AgentProfile, StoredAgentProfile
from hivememory.memory_library.agent_profiles.store import (
    BUILTIN_AGENT_IDS,
    RESERVED_AGENT_IDS,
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
        return self._store.create(_profile_from_submission(agent_id, fields))

    async def update(self, agent_id: str, changes: Mapping[str, Any]) -> StoredAgentProfile:
        """只改给出的字段，其余沿用原图纸；标识不可改。

        图纸不存在时抛出 ``ResourceNotFoundError``。原图纸已经损坏时抛出
        ``InvalidAgentProfileError``，不以默认值补写。读取、合并与替换之间没有等待点，同一
        事件循环中的另一次修改不会插进来而丢失。
        """
        _reject_reserved_id(agent_id)
        stored = self._store.get(agent_id)
        if stored is None:
            raise ResourceNotFoundError(details={"resource": "agent_profile", "agent_id": agent_id})
        current = stored.profile.model_dump(exclude={"agent_id"})
        return self._store.replace(_profile_from_submission(agent_id, {**current, **changes}))

    async def list(self) -> list[StoredAgentProfile]:
        """按标识排序列出全部合格的自定义图纸，含停用的；内置图纸不在其中。"""
        return self._store.list()

    async def delete(self, agent_id: str) -> bool:
        """删除自定义图纸，损坏的同样可以删除；返回是否确有图纸被删除。"""
        _reject_reserved_id(agent_id)
        return self._store.delete(agent_id)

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


def _profile_from_submission(agent_id: str, fields: Mapping[str, Any]) -> AgentProfile:
    submitted = dict(fields)
    persona = submitted.pop("persona", "")
    return profile_from_fields(agent_id, submitted, persona=persona)


def _reject_reserved_id(agent_id: str) -> None:
    """内置图纸与保留的名字不能管理，不当作没有这份图纸。"""
    if agent_id in RESERVED_AGENT_IDS:
        raise InvalidAgentProfileError(details={"reason": "invalid_agent_id", "agent_id": agent_id})


__all__ = ["AgentProfileFamiliar"]
