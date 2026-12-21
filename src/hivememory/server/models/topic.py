"""Topic HTTP 请求/响应模型。"""

from __future__ import annotations

from pydantic import BaseModel, Field

from hivememory.core.models import (
    ProgressEntry,
    TopicLastTurn,
    TopicListItem,
    TopicTurnExcerpt,
)
from hivememory.patchouli.contracts.topic_management import (
    TopicDeleteResult,
    TopicDetail,
    TopicSettleResult,
)


class TopicLastTurnResponse(BaseModel):
    """活跃 Topic 最后一轮对话的 HTTP 表示。"""

    user: str = ""
    assistant: str = ""

    @classmethod
    def from_domain(cls, last_turn: TopicLastTurn | None) -> TopicLastTurnResponse | None:
        """从领域快照投影最后一轮对话。"""

        if last_turn is None:
            return None
        return cls(user=last_turn.user, assistant=last_turn.assistant)


class TopicTurnExcerptResponse(BaseModel):
    """一轮交互节选的 HTTP 表示。"""

    turn_number: int = Field(description="这一轮在话题中的轮次号（从 1 数起）")
    user: str = Field(default="", description="用户消息的节选")
    assistant: str = Field(default="", description="回复的节选")

    @classmethod
    def from_domain(cls, excerpt: TopicTurnExcerpt) -> TopicTurnExcerptResponse:
        return cls(turn_number=excerpt.turn_number, user=excerpt.user, assistant=excerpt.assistant)


class ActiveTopicResponse(BaseModel):
    """话题池列表中一项的 HTTP 表示：话题本身的资料，以及短期记忆写成的进展条数与末条正文。

    进展条数与末条正文拿不到时（短期记忆停用、短期库没有打开或进展越过了话题的末轮）为 ``null``，
    还没有进展时条数为 0。完整的进展、末轮与所用模型由单个话题的详情交付。
    """

    topic_id: str
    topic_title: str
    topic_summary: str = ""
    block_count: int = Field(description="话题收到的交互轮数")
    last_update: float = Field(description="末轮首次收到的 Unix 时间戳（秒）；空话题取建立时间")
    progress_count: int | None = Field(
        description="短期记忆写成的进展条数；还没有写成时为 0，拿不到时为 null"
    )
    latest_progress: str | None = Field(
        description="末条进展的完整正文；还没有写成或拿不到时为 null"
    )

    @classmethod
    def from_domain(cls, item: TopicListItem) -> ActiveTopicResponse:
        """只投影允许交付的字段：不带 Workspace 归属与给路由用的末轮节选。"""

        topic = item.overview.topic
        return cls(
            topic_id=topic.topic_id,
            topic_title=topic.topic_title,
            topic_summary=topic.topic_summary,
            block_count=item.overview.interaction_count,
            last_update=item.overview.last_received_at or topic.created_at,
            progress_count=item.progress_count,
            latest_progress=item.latest_progress,
        )


class ProgressEntryResponse(BaseModel):
    """短期记忆写成的一条进展的 HTTP 表示：原编号、正文、写成时间与它覆盖的原文范围及依据。"""

    entry_number: int = Field(description="这一条的编号，同一话题从 1 起连续")
    text: str = Field(description="这一条的正文")
    written_at: float = Field(description="写成这一条的 Unix 时间戳（秒）")
    first_position: int = Field(description="覆盖的第一轮在话题中的位置（从 1 数起）")
    last_position: int = Field(description="覆盖的最后一轮在话题中的位置（从 1 数起）")
    from_interaction_id: str = Field(description="覆盖的第一轮的交互标识")
    to_interaction_id: str = Field(description="覆盖的最后一轮的交互标识")
    to_event_seq: int = Field(description="覆盖的最后一轮中最后一个事件的原始序号")

    @classmethod
    def from_domain(cls, entry: ProgressEntry) -> ProgressEntryResponse:
        return cls(
            entry_number=entry.entry_number,
            text=entry.text,
            written_at=entry.written_at,
            first_position=entry.first_position,
            last_position=entry.last_position,
            from_interaction_id=entry.from_interaction_id,
            to_interaction_id=entry.to_interaction_id,
            to_event_seq=entry.to_event_seq,
        )


class TopicDetailResponse(BaseModel):
    """单个话题详情的 HTTP 表示。

    进展、未整理轮数与节选拿不到时（短期记忆停用、短期库没有打开或进展越过了话题的末轮）为
    ``null``，与没有进展的空列表、0 轮区分开。
    """

    topic_id: str
    topic_title: str
    topic_summary: str = ""
    block_count: int = Field(description="话题收到的交互轮数")
    last_update: float = Field(description="末轮首次收到的 Unix 时间戳（秒）；空话题取建立时间")
    last_turn: TopicLastTurnResponse | None = Field(
        description="末轮的用户消息与按顺序拼接的全部助手正文；空话题为 null"
    )
    model_used: str | None = Field(description="末轮所用的模型；未知或空话题为 null")
    progress_entries: list[ProgressEntryResponse] | None = Field(
        description="短期记忆写成的全部进展，按编号；还没有写成一条时为空列表，拿不到时为 null"
    )
    unrecorded_turn_count: int | None = Field(
        description="进展还没有覆盖的交互轮数；拿不到进展时为 null"
    )
    unrecorded_turns: list[TopicTurnExcerptResponse] | None = Field(
        description=(
            "进展还没有覆盖的交互中最近至多 3 轮的节选，按轮次先后；用户消息与最后一条助手消息各截到"
            " 200 个字符；拿不到进展时为 null"
        )
    )

    @classmethod
    def from_domain(cls, detail: TopicDetail) -> TopicDetailResponse:
        """只投影允许交付的字段，不带 Workspace 归属。"""

        topic = detail.overview.topic
        return cls(
            topic_id=topic.topic_id,
            topic_title=topic.topic_title,
            topic_summary=topic.topic_summary,
            block_count=detail.overview.interaction_count,
            last_update=detail.overview.last_received_at or topic.created_at,
            last_turn=TopicLastTurnResponse.from_domain(detail.last_turn),
            model_used=detail.model_used,
            progress_entries=(
                None
                if detail.progress_entries is None
                else [ProgressEntryResponse.from_domain(entry) for entry in detail.progress_entries]
            ),
            unrecorded_turn_count=detail.unrecorded_turn_count,
            unrecorded_turns=(
                None
                if detail.unrecorded_turns is None
                else [
                    TopicTurnExcerptResponse.from_domain(turn) for turn in detail.unrecorded_turns
                ]
            ),
        )


class ActiveTopicListResponse(BaseModel):
    """活跃 Topic 列表响应。"""

    topics: list[ActiveTopicResponse]


class TopicSettleResponse(BaseModel):
    """Topic settle HTTP 响应。"""

    topic_id: str
    generation_task_id: str | None = None
    generation_submitted: bool

    @classmethod
    def from_domain(cls, result: TopicSettleResult) -> TopicSettleResponse:
        """从沉淀并退役的业务结果构造 HTTP 投影。"""

        return cls(
            topic_id=result.topic_id,
            generation_task_id=result.generation_task_id,
            generation_submitted=result.generation_submitted,
        )


class TopicDeleteResponse(BaseModel):
    """删除话题的 HTTP 响应。"""

    topic_id: str
    removed: bool

    @classmethod
    def from_domain(cls, result: TopicDeleteResult) -> TopicDeleteResponse:
        """从删除话题的业务结果构造 HTTP 投影。"""

        return cls(topic_id=result.topic_id, removed=result.removed)


__all__ = [
    "ActiveTopicListResponse",
    "ActiveTopicResponse",
    "ProgressEntryResponse",
    "TopicDeleteResponse",
    "TopicDetailResponse",
    "TopicLastTurnResponse",
    "TopicSettleResponse",
    "TopicTurnExcerptResponse",
]
