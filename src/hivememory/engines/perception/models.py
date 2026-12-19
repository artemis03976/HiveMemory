"""感知层数据模型：沉淀的触发原因、判断该不该往前推的规则，与交给生成层的沉淀材料。"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from hivememory.core.models import (
    LogicalBlock,
    TopicAssetBinding,
    TopicData,
    TopicFold,
    TopicProgressEntry,
    WorkspaceIdentity,
)

# ============ 枚举定义 ============


class TriggerReason(str, Enum):
    """话题沉淀的触发原因：只作沉淀材料的 provenance 标签，不驱动分支。

    字符串值是任务、事件与话题日志中退役记录的一部分，不随名字改变。
    """

    IDLE_TIMEOUT = "idle_timeout"  # 话题停下超过 settle_after_seconds（值沿用旧名）
    # 还没沉淀的交互超过 settle_after_tokens：只沉淀，话题留在池中
    VOLUME_THRESHOLD = "volume_threshold"
    LRU_EVICTION = "lru_eviction"  # 话题池满时最久没用的话题被挤出：先沉淀再退役
    MANUAL_SETTLE = "manual_settle"  # 用户手动沉淀并退役话题


def advance_reason(
    topic: TopicData,
    position: int,
    idle_seconds: float,
    *,
    after_seconds: float,
    after_tokens: int,
) -> TriggerReason | None:
    """写进展记录与沉淀共用的规则：第 ``position`` 轮之后有交互，并且话题停下超过
    ``after_seconds``（按驻留记录的访问时间）或这些交互积了超过 ``after_tokens``，就该往前推。

    停下够久时返回 ``IDLE_TIMEOUT``（同时积够了也一样），只是积够了时返回 ``VOLUME_THRESHOLD``，
    不该推时返回 ``None``。两个维度推进的是同一个位置，同一段不会因另一个维度再生成一次。各轮的
    token 按写入时的估算相加，已经折叠的轮次也算。
    """
    if position >= topic.interaction_count:
        return None
    if idle_seconds > after_seconds:
        return TriggerReason.IDLE_TIMEOUT
    if sum(block.total_tokens for block in topic.interactions[position:]) > after_tokens:
        return TriggerReason.VOLUME_THRESHOLD
    return None


# ============ 沉淀材料 (Perception -> Generation) ============


class TopicSettleMaterial(BaseModel):
    """
    沉淀时感知层交给生成层的材料：冻结话题的全部交互、折叠记录与进展记录。

    生成材料在生成队列执行任务时才由它们推出；字段转换统一由 :meth:`from_topic_data` 完成。
    """

    topic_id: str = Field(..., description="话题 ID")
    belong_to: WorkspaceIdentity
    topic_title: str = Field(default="", description="话题标题")
    topic_summary: str = Field(default="", description="话题展示摘要")

    interactions: tuple[LogicalBlock, ...] = Field(
        default_factory=tuple,
        description="话题接收到的全部交互，按接收顺序",
    )
    folds: tuple[TopicFold, ...] = Field(
        default_factory=tuple,
        description="话题的全部折叠记录，按折叠顺序",
    )
    # 各条与交互记录一致由 TopicData 的校验保证，这里不再校验。
    progress_record: tuple[TopicProgressEntry, ...] = Field(
        default_factory=tuple,
        description="冻结材料时话题的进展记录，按写下的顺序",
    )

    # codec 与重试必须原样保留这些 ref，不从话题最近的附件重新推导。
    asset_bindings: tuple[TopicAssetBinding, ...] = Field(
        default_factory=tuple,
        description="冻结材料时话题实际使用的附件关系",
    )

    # 执行时再并入话题当时的记录。
    topic_generated_memory_ids: frozenset[str] = Field(
        default_factory=frozenset,
        description="冻结材料时本话题生成的记忆，沉淀的生成请求带着它",
    )

    reason: TriggerReason = Field(
        default=TriggerReason.IDLE_TIMEOUT, description="话题沉淀的触发原因"
    )
    retires_topic: bool = Field(
        description=(
            "这次沉淀之后话题是否随即退役（离开话题池）；话题停下后的沉淀为假，话题之后"
            "还会接收交互、再次沉淀"
        )
    )

    # 材料跨越生成队列的接纳边界：禁止重新赋值，集合字段用 tuple，冻结后不能原地 append。
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True, extra="forbid")

    @classmethod
    def from_topic_data(
        cls,
        topic_data: TopicData,
        *,
        belong_to: WorkspaceIdentity,
        reason: TriggerReason,
        retires_topic: bool,
        settled_until: int,
    ) -> TopicSettleMaterial | None:
        """从冻结的 TopicData 构造沉淀材料；``settled_until`` 之后没有新交互时返回 None。

        ``settled_until`` 由调用方给出已完成与在途沉淀中较远的那个（在途的只记在进程内），只决定
        有没有材料、不切分材料。字段映射与没有材料的判断集中在此，调用方不得重复拼装。
        """
        # 冻结全部交互，不只是新增的部分，也不按用户消息筛选（“继续”这类消息背后可能是整轮实现）：
        # 生成在完整材料上判断，复述此前沉淀出的记忆的草稿由生成侧按本话题生成的记忆处理。
        if topic_data.interaction_count <= settled_until:
            return None

        return cls(
            topic_id=topic_data.topic_id,
            belong_to=belong_to,
            topic_title=topic_data.topic_title,
            topic_summary=topic_data.topic_summary,
            interactions=topic_data.interactions,
            folds=topic_data.folds,
            progress_record=topic_data.progress_record,
            asset_bindings=topic_data.bindings,
            topic_generated_memory_ids=topic_data.topic_generated_memory_ids,
            reason=reason,
            retires_topic=retires_topic,
        )


__all__ = [
    "TriggerReason",
    "TopicSettleMaterial",
    "advance_reason",
]
