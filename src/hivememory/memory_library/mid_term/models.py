"""中期库接收的元数据变更。"""

from __future__ import annotations

from copy import deepcopy
from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

from hivememory.core.models import MemoryAccessPolicy, MetaData, VerificationStatus
from hivememory.core.models.memory import (
    AccessCount,
    ConfidenceScore,
    EventVitalityBoost,
    LifecycleTime,
    VitalityScore,
)


class MetadataChanges(BaseModel):
    """一次元数据更新要替换的字段：读取策略与生命周期的七个动态字段。

    只有调用方明确给出的字段才替换，省略的保持原值；给出的值是完整的替换值，不与原值累加。
    至少给出一项。只有 ``last_accessed_at`` 可以清空，其余字段给出 ``None`` 时拒绝。字段的取值
    约束与记忆的生命周期状态相同，不合规的请求在构造时就失败，不进入存储。
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    access_policy: MemoryAccessPolicy | None = None
    access_count: AccessCount | None = None
    last_accessed_at: LifecycleTime | None = None
    event_vitality_boost: EventVitalityBoost | None = None
    vitality_score: VitalityScore | None = None
    confidence_score: ConfidenceScore | None = None
    verification_status: VerificationStatus | None = None
    decay_anchor_at: LifecycleTime | None = None

    @model_validator(mode="after")
    def _check_replacements(self) -> Self:
        supplied = self.model_fields_set
        if not supplied:
            raise ValueError("empty metadata update")
        for name in supplied - {"last_accessed_at"}:
            if getattr(self, name) is None:
                raise ValueError(f"{name} cannot be cleared")
        return self

    def apply_to(self, meta: MetaData) -> None:
        """把给出的字段赋到 ``meta`` 上；赋值时状态模型再校验一次。"""
        for name in self.model_fields_set:
            value = getattr(self, name)
            if name == "access_policy":
                # 外层冻结，嵌套的策略仍可变：写下的策略与调用方的对象分开。
                meta.access_policy = deepcopy(value)
            else:
                setattr(meta.lifecycle, name, value)


__all__ = ["MetadataChanges"]
