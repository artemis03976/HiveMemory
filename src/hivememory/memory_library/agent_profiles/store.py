"""AgentProfileStore：自定义图纸的持久化语义，以及它依赖的存储端口。

图纸全局共用，不属于任何 Workspace，也不是记忆原子。记录占用着 agent_id，即使内容已经无法
解析：按标识读取时报告损坏，新建同名图纸时拒绝。
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from hivememory.core.constants import SYSTEM_AGENT_ID
from hivememory.core.errors import AgentProfileExistsError, InvalidAgentProfileError
from hivememory.core.models import AgentProfile, StoredAgentProfile

# 只用小写字母、数字、下划线与连字符：文件名大小写不敏感时，两个 agent_id 也不会指向同一个文件。
AGENT_ID_PATTERN = re.compile(r"[a-z0-9_-]{1,60}")
# 指向内置图纸的名字，不对应任何保存的记录。
BUILTIN_AGENT_IDS = frozenset({"default", "omni_doll"})
_RESERVED_AGENT_IDS = BUILTIN_AGENT_IDS | {SYSTEM_AGENT_ID}
_FIELDS = frozenset({"title", "summary", "model", "temperature", "top_p", "enabled"})


def profile_from_fields(
    agent_id: str, fields: Mapping[Any, Any], *, persona: object
) -> AgentProfile:
    """校验并构造自定义图纸；调用方提交的字段与保存的内容读回时都经过这里。

    人设单独给出，``fields`` 是其余字段，遗漏的取模型默认值。取值不做类型转换，写成字符串的
    ``temperature`` 同样不合格。不合格时抛出 ``InvalidAgentProfileError``。
    """
    if AGENT_ID_PATTERN.fullmatch(agent_id) is None or agent_id in _RESERVED_AGENT_IDS:
        raise InvalidAgentProfileError(details={"reason": "invalid_agent_id", "agent_id": agent_id})
    # 手写的键不一定是字符串，转成文本才能一起排序。
    unknown = sorted(str(name) for name in fields.keys() - _FIELDS)
    if unknown:
        raise InvalidAgentProfileError(
            details={"reason": "unknown_field", "agent_id": agent_id, "fields": unknown}
        )
    try:
        return AgentProfile.model_validate(
            {**fields, "agent_id": agent_id, "persona": persona}, strict=True
        )
    except ValidationError as exc:
        field = ".".join(str(part) for part in exc.errors()[0]["loc"])
        raise InvalidAgentProfileError(
            details={"reason": "invalid_value", "agent_id": agent_id, "field": field}
        ) from exc


class AgentProfileStoragePort(ABC):
    """在具体介质上读写图纸；只传递标识、完整图纸与保存结果，不暴露路径或文件格式。"""

    @abstractmethod
    def read(self, agent_id: str) -> StoredAgentProfile | None:
        """只在没有记录时返回 ``None``；内容不合格时抛出 ``InvalidAgentProfileError``。"""

    @abstractmethod
    def insert(self, profile: AgentProfile) -> StoredAgentProfile | None:
        """写入新记录，返回实际保存的图纸与保存时间；``None`` 表示标识已被占用，没有写入。"""


class AgentProfileStore:
    """自定义图纸的库；每次都读介质，不缓存。"""

    def __init__(self, storage: AgentProfileStoragePort) -> None:
        self._storage = storage

    def get(self, agent_id: str) -> StoredAgentProfile | None:
        """读取一份图纸，停用的照常返回；没有记录时返回 ``None``，损坏时抛出 ``InvalidAgentProfileError``。"""
        return self._storage.read(agent_id)

    def create(self, profile: AgentProfile) -> StoredAgentProfile:
        """新建一份图纸；标识已被占用时以 ``AgentProfileExistsError`` 拒绝，不覆盖。"""
        stored = self._storage.insert(profile)
        if stored is None:
            raise AgentProfileExistsError(details={"agent_id": profile.agent_id})
        return stored


__all__ = [
    "AGENT_ID_PATTERN",
    "BUILTIN_AGENT_IDS",
    "AgentProfileStoragePort",
    "AgentProfileStore",
    "profile_from_fields",
]
