"""
HiveMemory - 帕秋莉感知引擎 (Perception Engine / MMU 算法层)

职责:
    短期记忆的算法：交互的摄入与一次性沉淀的折叠、按积量与停顿划分进展范围、一轮交互材料的渲染、
    折叠摘要与话题的写作者，以及沉淀材料与触发原因模型。本包不持有运行时状态，也不导入
    ``hivememory.patchouli.*``。

核心组件:
    - MemoryPerceptionEngine: 摄入、折叠与进展范围的划分
    - TriggerReason / TopicSettleMaterial: 沉淀的触发原因与交给生成的材料
    - ProgressRange: 划出的一段进展范围与它止住的原因
    - FoldSummaryWriter: 折叠摘要的写作者
    - TopicWriter: 以模型写进展记录的一条，以及为话题命名
"""

from hivememory.engines.perception.fold_summary import (
    FoldSummaryWriter,
    LLMFoldSummaryWriter,
    RuleFoldSummaryWriter,
    create_fold_summary_writer,
)
from hivememory.engines.perception.memory_perception_engine import (
    MemoryPerceptionEngine,
)
from hivememory.engines.perception.models import (
    LogicalBlock,
    ProgressRange,
    TopicSettleMaterial,
    TriggerReason,
)
from hivememory.engines.perception.topic_writer import TopicWriter

__all__ = [
    # 感知引擎（摄入、折叠与进展范围）
    "MemoryPerceptionEngine",
    # 数据模型
    "LogicalBlock",
    "ProgressRange",
    "TriggerReason",
    "TopicSettleMaterial",
    # 折叠摘要的写作者
    "FoldSummaryWriter",
    "RuleFoldSummaryWriter",
    "LLMFoldSummaryWriter",
    "create_fold_summary_writer",
    # 写进展记录与命名
    "TopicWriter",
]
