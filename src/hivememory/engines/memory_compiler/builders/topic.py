"""话题读取目标的结果 → MemoryUnitIR 构建器。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from hivememory.core.models import format_topic_target
from hivememory.engines.memory_compiler.ir import (
    MemoryContentIR,
    MemoryIdentityIR,
    MemoryStatusIR,
    MemoryUnitIR,
)

if TYPE_CHECKING:
    from hivememory.core.models.reference import ReferenceResolution


def build_topic_ir(resolution: ReferenceResolution) -> MemoryUnitIR:
    """单元的 alias 是读取目标的规范写法，与渲染中给出的目标一致。"""
    reading = resolution.topic
    if resolution.kind != "topic" or reading is None:
        raise ValueError(f"build_topic_ir only handles 'topic', got '{resolution.kind}'.")
    return MemoryUnitIR(
        identity=MemoryIdentityIR(source_kind="topic", alias=format_topic_target(reading.target)),
        content=MemoryContentIR(title=reading.overview.topic.topic_title),
        status=MemoryStatusIR(),
        topic=reading,
    )
