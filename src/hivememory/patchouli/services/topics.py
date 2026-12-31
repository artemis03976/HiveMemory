"""TopicFamiliar：为一轮交互确定话题，把封口的一轮写进它的话题，并为读者交付时间线的末位、增长与原文。"""

from __future__ import annotations

from collections.abc import Mapping

from hivememory.core.errors import ResourceNotFoundError
from hivememory.core.models import Interaction, WorkspaceIdentity
from hivememory.memory_library.topics.models import TopicInteraction, is_topic_id
from hivememory.memory_library.topics.store import TopicStore
from hivememory.patchouli.contracts.interaction_submission import NEW_TOPIC, InteractionReceipt

# 新话题的摘要取用户请求开头的这么多字符。
_SUMMARY_MAX_CHARS = 500


class TopicFamiliar:
    """把调用方已经作出的话题选择交给话题库，不判断一轮交互应该续接还是新开。

    已经写成或登记过的一轮沿用原来的话题，这由话题库判断；这里只核对选择的写法、取新话题的摘要。
    各个方法从头到尾都没有等待点：同一轮的两次并发请求依次执行，后一次看到的是前一次的结果。
    """

    def __init__(self, store: TopicStore | None) -> None:
        # 没有装配话题库时为空，这时不挂载这里的任何入口。
        self._optional_store = store

    @property
    def _store(self) -> TopicStore:
        assert self._optional_store is not None
        return self._optional_store

    def determine_topic(
        self,
        *,
        belong_to: WorkspaceIdentity,
        requested_topic_id: str,
        interaction_id: str,
        summary: str = "",
    ) -> str:
        """在原文到达之前确定这一轮的话题，返回实际话题；``summary`` 是新开时用的请求节选。"""
        _validate_target(requested_topic_id)
        return self._store.register_interaction(
            belong_to, interaction_id, requested_topic_id, summary[:_SUMMARY_MAX_CHARS]
        )

    async def receive(
        self, *, belong_to: WorkspaceIdentity, requested_topic_id: str, interaction: Interaction
    ) -> InteractionReceipt:
        """写成之后才返回回执；已经写成的一轮核对内容后返回首次的结果。

        目标既不是规范的话题标识也不是 ``NEW_TOPIC`` 时，不可能有这个话题：与目标不存在一样以
        ``ResourceNotFoundError`` 拒绝，重交也不例外。
        """
        _validate_target(requested_topic_id)
        summary = (
            _initial_request(interaction)[:_SUMMARY_MAX_CHARS]
            if requested_topic_id == NEW_TOPIC
            else ""
        )
        record, appended = self._store.append_interaction(
            belong_to, interaction, requested_topic_id, summary
        )
        return InteractionReceipt(
            interaction_id=record.interaction.interaction_id,
            topic_id=record.topic_id,
            position=record.position,
            received_at=record.received_at,
            appended=appended,
        )

    async def list_workspaces(self) -> tuple[WorkspaceIdentity, ...]:
        """有非空时间线的全部归属；只读索引。"""
        return self._store.list_workspaces()

    async def get_timeline_positions(
        self, *, belong_to: WorkspaceIdentity
    ) -> Mapping[str, int | None]:
        """这一归属下各非空时间线此刻的末位，停用的话题为 ``None``；只读索引。"""
        return self._store.timeline_positions(belong_to)

    async def scan_timelines(
        self, *, belong_to: WorkspaceIdentity, after: int | None = None
    ) -> tuple[int, dict[str, int | None]]:
        """时间线增长过的话题与末位，连同下一次扫描的游标；只读索引。"""
        return self._store.scan_timelines(belong_to, after=after)

    async def get_interactions(
        self,
        *,
        belong_to: WorkspaceIdentity,
        topic_id: str,
        first_position: int,
        last_position: int,
    ) -> tuple[TopicInteraction, ...]:
        """一个话题中首末之间（都包含）的连续整轮。"""
        return self._store.get_interactions(belong_to, topic_id, first_position, last_position)


def _validate_target(target: str) -> None:
    if target != NEW_TOPIC and not is_topic_id(target):
        raise ResourceNotFoundError(details={"resource": "topic", "topic_id": target})


def _initial_request(interaction: Interaction) -> str:
    """这一轮的第一条用户消息；由后台唤醒等开头、没有用户消息时为空，不补造。"""
    for event in interaction.turn_events:
        if event.kind == "user_message":
            return event.content
    return ""


__all__ = ["TopicFamiliar"]
