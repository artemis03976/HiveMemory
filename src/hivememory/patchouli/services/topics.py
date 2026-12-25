"""TopicFamiliar：把一轮交互写进它的话题，需要时先新开话题。"""

from __future__ import annotations

from hivememory.core.errors import ResourceNotFoundError
from hivememory.core.models import Interaction, WorkspaceIdentity
from hivememory.memory_library.topics.models import is_topic_id
from hivememory.memory_library.topics.store import TopicStore
from hivememory.patchouli.contracts.interaction_submission import NEW_TOPIC, InteractionReceipt

# 新话题的摘要取用户请求开头的这么多字符。
_SUMMARY_MAX_CHARS = 500


class TopicFamiliar:
    """执行调用方已经作出的话题选择，不判断一轮交互应该续接还是新开。

    ``receive`` 从头到尾没有等待点：同一轮的两次并发交付依次执行，后一次看到的是前一次写成的
    结果。
    """

    def __init__(self, store: TopicStore) -> None:
        self._store = store

    async def receive(
        self, *, belong_to: WorkspaceIdentity, requested_topic_id: str, interaction: Interaction
    ) -> InteractionReceipt:
        """写成之后才返回回执；已经写成的一轮核对内容后返回首次的结果。

        目标既不是规范的话题标识也不是 ``NEW_TOPIC`` 时，不可能有这个话题：与目标不存在一样以
        ``ResourceNotFoundError`` 拒绝，重交也不例外。
        """
        if requested_topic_id == NEW_TOPIC:
            record, appended = self._store.append_to_new_topic(
                belong_to, interaction, summary=_initial_request(interaction)[:_SUMMARY_MAX_CHARS]
            )
        elif is_topic_id(requested_topic_id):
            record, appended = self._store.append(belong_to, requested_topic_id, interaction)
        else:
            raise ResourceNotFoundError(
                details={"resource": "topic", "topic_id": requested_topic_id}
            )
        return InteractionReceipt(
            interaction_id=record.interaction.interaction_id,
            topic_id=record.topic_id,
            position=record.position,
            received_at=record.received_at,
            appended=appended,
        )


def _initial_request(interaction: Interaction) -> str:
    """这一轮的第一条用户消息；由后台唤醒等开头、没有用户消息时为空，不补造。"""
    for event in interaction.turn_events:
        if event.kind == "user_message":
            return event.content
    return ""


__all__ = ["TopicFamiliar"]
