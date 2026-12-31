"""感知的算法：按原文计量一轮交互，按停顿与积量划分要写成进展的范围。

本包不持有运行时状态，也不导入 ``hivememory.patchouli``；上一次留下的尾段由调用方保存并交回。
"""

from hivememory.engines.perception.memory_perception_engine import (
    MemoryPerceptionEngine,
    estimate_turn_tokens,
)
from hivememory.engines.perception.models import (
    PendingProgress,
    ProgressPlan,
    ProgressRange,
    ProgressRangeReason,
)

__all__ = [
    "MemoryPerceptionEngine",
    "PendingProgress",
    "ProgressPlan",
    "ProgressRange",
    "ProgressRangeReason",
    "estimate_turn_tokens",
]
