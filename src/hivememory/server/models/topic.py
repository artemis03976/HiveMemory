"""Topic HTTP 请求/响应模型。"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, Field

from hivememory.core.models import (
    ProgressEntry,
    TopicLastTurn,
    TopicProgressEntry,
    TopicSnapshot,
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


class TopicProgressEntryResponse(BaseModel):
    """进展记录一条的 HTTP 表示。"""

    text: str = Field(description="这一条的正文")
    from_turn_id: str = Field(
        description="指回原文的区间：覆盖的第一轮的轮次标识，区间从这一轮的用户消息（序号 0）开始"
    )
    to_turn_id: str = Field(description="指回原文的区间：覆盖的最后一轮的轮次标识")
    to_event_seq: int = Field(description="指回原文的区间：最后一轮中最后一个事件的序号")
    covered_until: int = Field(description="这一条覆盖到话题的第几轮（从 1 数起）")
    turn_count: int = Field(description="这一条覆盖的轮数")
    written_at: float = Field(description="写下这一条的 Unix 时间戳（秒）")

    @classmethod
    def from_record(cls, record: Sequence[TopicProgressEntry]) -> list[TopicProgressEntryResponse]:
        """投影整份进展记录；每一条覆盖的轮数是它与上一条的覆盖位置之差。"""

        entries: list[TopicProgressEntryResponse] = []
        start = 0
        for entry in record:
            entries.append(
                cls(
                    text=entry.text,
                    from_turn_id=entry.from_turn_id,
                    to_turn_id=entry.to_turn_id,
                    to_event_seq=entry.to_event_seq,
                    covered_until=entry.covered_until,
                    turn_count=entry.covered_until - start,
                    written_at=entry.written_at,
                )
            )
            start = entry.covered_until
        return entries


class TopicTurnExcerptResponse(BaseModel):
    """一轮交互节选的 HTTP 表示。"""

    turn_number: int = Field(description="这一轮在话题中的轮次号（从 1 数起）")
    user: str = Field(default="", description="用户消息的节选")
    assistant: str = Field(default="", description="回复的节选")

    @classmethod
    def from_domain(cls, excerpt: TopicTurnExcerpt) -> TopicTurnExcerptResponse:
        return cls(turn_number=excerpt.turn_number, user=excerpt.user, assistant=excerpt.assistant)


class ActiveTopicResponse(BaseModel):
    """活跃 Topic 的 HTTP 表示。

    累计 token、未沉淀标志、进展记录与未整理轮次来自记忆加工；没有记忆加工提供它们时为 ``null``，
    表示此刻不可用，不表示零条或已经处理完。
    """

    topic_id: str
    topic_title: str
    topic_summary: str = ""
    last_turn: TopicLastTurnResponse | None = None
    block_count: int = Field(default=0, description="话题收到的交互轮数")
    total_tokens: int | None = Field(
        default=None, description="话题全部交互的 token 估算之和；不可用时为 null"
    )
    model_used: str = Field(
        default="",
        description="最近 run 使用的模型展示名，空字符串表示尚未运行",
    )
    last_update: float = Field(description="话题最近一次写入的 Unix 时间戳（秒）")
    has_unsettled_interactions: bool | None = Field(
        description=(
            "话题是否有还没有沉淀为长期记忆的交互；没有时话题停下也不会再触发沉淀；不可用时为 null"
        )
    )
    progress_record: list[TopicProgressEntryResponse] | None = Field(
        description="话题的进展记录，按写下的顺序；还没有写过一条时为空列表，不可用时为 null"
    )
    unrecorded_turn_count: int | None = Field(
        description="进展记录还没有覆盖到的交互轮数；不可用时为 null"
    )
    unrecorded_turns: list[TopicTurnExcerptResponse] | None = Field(
        description=(
            "还没有整理的交互中最近至多 3 轮的节选，按轮次先后；用户消息与回复各截到 200 个字符；"
            "不可用时为 null"
        )
    )

    @classmethod
    def from_domain(cls, snapshot: TopicSnapshot) -> ActiveTopicResponse:
        """从不包含 Workspace 归属信息的安全字段构造 HTTP 投影。"""

        return cls(
            topic_id=snapshot.topic_id,
            topic_title=snapshot.topic_title,
            topic_summary=snapshot.topic_summary,
            last_turn=TopicLastTurnResponse.from_domain(snapshot.last_turn),
            block_count=snapshot.block_count,
            total_tokens=snapshot.total_tokens,
            model_used=snapshot.model_used,
            last_update=snapshot.last_update,
            has_unsettled_interactions=snapshot.has_unsettled_interactions,
            progress_record=(
                None
                if snapshot.progress_record is None
                else TopicProgressEntryResponse.from_record(snapshot.progress_record)
            ),
            unrecorded_turn_count=snapshot.unrecorded_turn_count,
            unrecorded_turns=(
                None
                if snapshot.unrecorded_turns is None
                else [
                    TopicTurnExcerptResponse.from_domain(turn) for turn in snapshot.unrecorded_turns
                ]
            ),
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
    "TopicDeleteResponse",
    "TopicLastTurnResponse",
    "TopicProgressEntryResponse",
    "TopicSettleResponse",
    "TopicTurnExcerptResponse",
]
