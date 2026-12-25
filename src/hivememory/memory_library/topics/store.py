"""TopicStore：话题与交互原文的持久化语义，以及它依赖的存储端口。

所有 Workspace 共用一份话题库。``topic_id`` 与 ``interaction_id`` 全局唯一，归属记在话题上，
交互经它所在的话题继承归属；内容在交付、比较或追加之前都先核对归属。

每个操作都在一次同步调用内完成。查重、分配位置与写入之间不会插入同一事件循环中的另一次写入，
因此不需要锁。
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from uuid import UUID, uuid5

from hivememory.core.errors import (
    ResourceNotFoundError,
    TopicConflictError,
    WorkspaceMismatchError,
)
from hivememory.core.models import Interaction, WorkspaceIdentity
from hivememory.memory_library.topics.models import Topic, TopicInteraction

# 新开话题的标识由交互标识派生。建立话题之后、写成第一轮之前中断时，重试靠它落在同一个话题上；
# 改动这个命名空间，这样的重试就会另建一个话题。
_NEW_TOPIC_NAMESPACE = UUID("6f1d6c1e-3c57-4f0b-9d55-0b7a4f3e2c91")


class TopicStoragePort(ABC):
    """在具体介质上存取话题与时间线；按全局标识定位，不暴露路径、偏移或数据库对象。

    只有确认记录不存在时才返回空结果。读不出、无法核对或内容不合格时抛出 ``StorageReadError``，
    写入未能确认时抛出 ``StorageWriteError``；结果不明的写入在下一次调用时先核对清楚，再回答。
    没有打开时抛出 ``StorageOfflineError``。
    """

    @abstractmethod
    def open(self) -> None:
        """取得介质的独占访问并完成必要的恢复；失败时不留下已经取得的资源。"""

    @abstractmethod
    def close(self) -> None:
        """释放全部资源；没有打开或已经关闭时直接返回。"""

    @abstractmethod
    def read_topic(self, topic_id: str) -> Topic | None:
        """取得话题的建立信息，不读取交互。"""

    @abstractmethod
    def insert_topic(self, topic: Topic) -> bool:
        """写入新话题；标识已被占用时返回 ``False``，不写入。"""

    @abstractmethod
    def read_interaction(self, interaction_id: str) -> TopicInteraction | None:
        """在全库中按交互标识取得完整的一轮。"""

    @abstractmethod
    def last_position(self, topic_id: str) -> int:
        """已建立话题的末位，空话题为 0。"""

    @abstractmethod
    def insert_interaction(self, record: TopicInteraction) -> None:
        """追加到已建立话题的下一位置；标识已被占用或位置不相接是调用方的错误，以 ``ValueError`` 拒绝。"""


class TopicStore:
    """话题的建立、交互的唯一归属与话题内的追加顺序。"""

    def __init__(
        self, storage: TopicStoragePort, *, clock: Callable[[], float] = time.time
    ) -> None:
        self._storage = storage
        self._clock = clock

    def open(self) -> None:
        self._storage.open()

    def close(self) -> None:
        self._storage.close()

    def create(self, topic: Topic) -> Topic:
        """建立话题，返回实际保存的话题。

        重复建立时核对归属与初始标题、摘要：一致就返回原话题，建立时间沿用首次的；归属不符时
        抛出 ``WorkspaceMismatchError``，标题或摘要不同时抛出 ``TopicConflictError``，都不覆盖。
        """
        if self._storage.insert_topic(topic):
            return topic
        existing = self._storage.read_topic(topic.topic_id)
        assert existing is not None, "标识已被占用的话题必须能够读回"
        _require_owner(existing, topic.workspace_identity)
        if (existing.topic_title, existing.topic_summary) != (
            topic.topic_title,
            topic.topic_summary,
        ):
            raise TopicConflictError(
                details={"reason": "initial_metadata_differs", "topic_id": topic.topic_id}
            )
        return existing

    def get(self, workspace: WorkspaceIdentity, topic_id: str) -> Topic | None:
        """取得一个话题；不存在或不属于这个 Workspace 时返回 ``None``。"""
        topic = self._storage.read_topic(topic_id)
        if topic is None or topic.workspace_identity != workspace:
            return None
        return topic

    def lookup(self, workspace: WorkspaceIdentity, interaction_id: str) -> TopicInteraction | None:
        """按交互标识取得首次写成的一轮；从未收下时返回 ``None``。

        已经被另一个 Workspace 收下时抛出 ``WorkspaceMismatchError``，不当作从未收下。
        """
        record = self._storage.read_interaction(interaction_id)
        if record is not None:
            topic = self._storage.read_topic(record.topic_id)
            assert topic is not None, "收下交互的话题必须已经建立"
            _require_owner(topic, workspace)
        return record

    def append(
        self, workspace: WorkspaceIdentity, topic_id: str, interaction: Interaction
    ) -> tuple[TopicInteraction, bool]:
        """把一轮交互追加到指定话题的末尾，返回时间线上的记录，以及这次是否新增。

        已经收下的一轮按交互标识认出，不看这次指定的话题：封口内容相同时返回首次的记录与
        ``False``，不同时抛出 ``TopicConflictError``。首次接收才要求指定的话题存在且归属相符；
        不会顺带建立话题。
        """
        received = self._received(workspace, interaction)
        if received is not None:
            return received, False
        topic = self._storage.read_topic(topic_id)
        if topic is None:
            raise ResourceNotFoundError(details={"resource": "topic", "topic_id": topic_id})
        _require_owner(topic, workspace)
        return self._place(topic_id, interaction), True

    def append_to_new_topic(
        self, workspace: WorkspaceIdentity, interaction: Interaction, *, summary: str
    ) -> tuple[TopicInteraction, bool]:
        """为一轮交互新开话题并把它写成第一轮，返回值同 ``append``。

        已经收下的一轮不再建立话题，核对内容之后返回首次的记录。新话题的标识由交互标识派生：
        上一次只做到建立话题时，这次沿用那个话题连同它的建立时间与摘要，不比较 ``summary``。
        """
        received = self._received(workspace, interaction)
        if received is not None:
            return received, False
        topic_id = str(uuid5(_NEW_TOPIC_NAMESPACE, interaction.interaction_id))
        opened = self._storage.insert_topic(
            Topic(
                topic_id=topic_id,
                workspace_identity=workspace,
                created_at=self._clock(),
                topic_summary=summary,
            )
        )
        if not opened:
            existing = self._storage.read_topic(topic_id)
            assert existing is not None, "标识已被占用的话题必须能够读回"
            _require_owner(existing, workspace)
        return self._place(topic_id, interaction), True

    def _received(
        self, workspace: WorkspaceIdentity, interaction: Interaction
    ) -> TopicInteraction | None:
        """这一轮已经收下时返回首次的记录；封口内容与它不同时抛出 ``TopicConflictError``。"""
        received = self.lookup(workspace, interaction.interaction_id)
        if received is not None and received.interaction != interaction:
            raise TopicConflictError(
                details={
                    "reason": "interaction_differs",
                    "interaction_id": interaction.interaction_id,
                }
            )
        return received

    def _place(self, topic_id: str, interaction: Interaction) -> TopicInteraction:
        """把首次收下的一轮写到话题的下一个位置。"""
        record = TopicInteraction(
            topic_id=topic_id,
            position=self._storage.last_position(topic_id) + 1,
            received_at=self._clock(),
            interaction=interaction,
        )
        self._storage.insert_interaction(record)
        return record


def _require_owner(topic: Topic, workspace: WorkspaceIdentity) -> None:
    """错误中不带话题标识：请求方可能只给了交互标识，不应由此得知它在另一个 Workspace 的位置。"""
    if topic.workspace_identity != workspace:
        raise WorkspaceMismatchError(details={"resource": "topic"})


__all__ = ["TopicStoragePort", "TopicStore"]
