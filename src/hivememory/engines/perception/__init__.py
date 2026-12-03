"""
HiveMemory - 帕秋莉感知引擎 (Perception Engine / MMU 算法层)

职责:
    提供短期记忆的摄入（block 构造、token 估算）与一次性沉淀的折叠（判断阈值、选出轮次、写摘要），
    一轮交互材料的解析与渲染（记忆生成视图、折叠摘要、进展记录与 token 统计共用），
    折叠摘要的写作者、写进展记录与命名的话题写作者，以及沉淀材料与触发原因模型。

    话题路由、占用（lease）、沉淀、退役、删除与话题扫描由
    ``PerceptionFamiliar``（Patchouli 服务层）编排；本包不持有
    Store / Journal / Queue，也不导入 ``hivememory.patchouli.*``，保持
    patchouli -> engines 的单向依赖，可被其他 runtime 复用。

核心组件:
    - MemoryPerceptionEngine: 摄入与折叠引擎；一次性沉淀要折叠时持有折叠摘要的写作者
    - TriggerReason / TopicSettleMaterial: 沉淀的触发原因与交给生成的材料
    - FoldSummaryWriter: 折叠摘要的写作者
    - TopicWriter: 以模型写进展记录的一条（旧进展记录与还没整理的交互），以及为话题命名
      （话题最先几轮的用户消息与回复）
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
    TopicSettleMaterial,
    TriggerReason,
)
from hivememory.engines.perception.topic_writer import TopicWriter

__all__ = [
    # 感知引擎（摄入与折叠）
    "MemoryPerceptionEngine",
    # 数据模型
    "LogicalBlock",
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
