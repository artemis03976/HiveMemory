"""TopicFamiliar：把一轮交互写进它的话题，需要时先新开话题。"""

from __future__ import annotations

import time
from uuid import UUID, uuid5

from hivememory.core.errors import ResourceNotFoundError
from hivememory.core.models import Interaction, WorkspaceIdentity
from hivememory.memory_library.topics.models import Topic, is_topic_id
from hivememory.memory_library.topics.store import TopicStore
from hivememory.patchouli.contracts.interaction_submission import NEW_TOPIC, InteractionReceipt

# 新话题的标识由这一轮的交互标识派生，摘要是用户请求开头的这么多字符。建题之后、写成第一轮之前
# 中断时，重试靠它们认出并沿用同一个空话题：改动任何一个，都会让这样的重试另建话题或报告冲突。
_NEW_TOPIC_NAMESPACE = UUID("6f1d6c1e-3c57-4f0b-9d55-0b7a4f3e2c91")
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
        topic_id = requested_topic_id
        if requested_topic_id == NEW_TOPIC:
            topic_id = self._topic_for_new(belong_to, interaction)
        elif not is_topic_id(requested_topic_id):
            raise ResourceNotFoundError(
                details={"resource": "topic", "topic_id": requested_topic_id}
            )
        record, appended = self._store.append(belong_to, topic_id, interaction)
        return InteractionReceipt(
            interaction_id=record.interaction.interaction_id,
            topic_id=record.topic_id,
            position=record.position,
            received_at=record.received_at,
            appended=appended,
        )

    def _topic_for_new(self, belong_to: WorkspaceIdentity, interaction: Interaction) -> str:
        """要求新开时这一轮所在的话题：先确认没有写成过，再建立，避免重交多出一个空话题。"""
        received = self._store.lookup(belong_to, interaction.interaction_id)
        if received is not None:
            return received.topic_id
        topic = self._store.create(
            Topic(
                topic_id=str(uuid5(_NEW_TOPIC_NAMESPACE, interaction.interaction_id)),
                workspace_identity=belong_to,
                created_at=time.time(),
                topic_summary=_initial_request(interaction)[:_SUMMARY_MAX_CHARS],
            )
        )
        return topic.topic_id


def _initial_request(interaction: Interaction) -> str:
    """这一轮的第一条用户消息；由后台唤醒等开头、没有用户消息时为空，不补造。"""
    for event in interaction.turn_events:
        if event.kind == "user_message":
            return event.content
    return ""


__all__ = ["TopicFamiliar"]
