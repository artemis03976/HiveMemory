"""话题库：话题时间线的存储端口与 Store。

话题先于第一轮交互独立建立，随后按给定归属追加已经封口的整轮交互。一份 ``TopicStore`` 服务全部
Workspace，每次操作都由调用方给出完整的 Workspace 归属；物理上怎样分开保存只由存储端口的实现决定。

业务上的保证都由 Store 作出，不依赖存储介质，也不依赖调用方先查重或计算位置：每轮交互只收下一次、只归入
一个话题、位置一经确定不再变化；重交按交互标识找到已经保存的一轮，内容相同时返回原来的归属、位置与首次
接收时间，内容不同时报告冲突。存储端口只兑现读写：按标识与范围取回，写下已经确定的内容，并报告失败的一步。

存储可能绑定打开它的线程，因此打开、读写与关闭都在同一个线程上依次进行；从查归属到写入之间不会插入另一次
操作，也由使用方以此保证。
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence

from hivememory.core.errors import ResourceNotFoundError, TopicConflictError
from hivememory.core.models import (
    Interaction,
    InteractionMeasure,
    Topic,
    TopicInteraction,
    TopicOverview,
    WorkspaceIdentity,
)

# 近期话题表读写失败时错误 ``details["stage"]`` 的取值，用来与原文或索引的故障区分。
RECENT_TOPICS_STAGE = "recent_topics"


class TopicStoragePort(ABC):
    """话题库的存储端口：按完整的 Workspace 归属存取话题、交互与近期话题。

    读取失败以 ``StorageReadError`` 报告，不当作没有内容；写入未能确认成功时以 ``StorageWriteError``
    报告，``details`` 写明失败的一步（``stage``）与记录是否可能已经写成（``record_may_be_written``）。
    结果不明之后的下一次读写先恢复到与已写成的记录一致，再回答。没有建立过话题的 Workspace 读到的是
    空结果，不留下任何文件。
    """

    @abstractmethod
    def open(self) -> None:
        """打开存储并检查能否使用；构造时不访问磁盘。"""

    @abstractmethod
    def close(self) -> None:
        """释放全部已经打开的资源；没有打开时直接返回，可以重复调用。"""

    @abstractmethod
    def list_workspaces(self) -> tuple[WorkspaceIdentity, ...]:
        """建立过话题的 Workspace；任何一个核对不了归属时整次失败，不交出缺了它的清单。"""

    # ========== 话题 ==========

    @abstractmethod
    def get_created_topic(self, workspace: WorkspaceIdentity, topic_id: str) -> Topic | None:
        """话题建立时的样子，不含之后的元信息更新；话题不存在时为 ``None``。"""

    @abstractmethod
    def get_topics(
        self, workspace: WorkspaceIdentity, topic_ids: Sequence[str]
    ) -> tuple[TopicOverview, ...]:
        """按 ``topic_ids`` 的顺序给出话题的当前概况，跳过不存在的，保留重复项。"""

    @abstractmethod
    def list_topics(
        self, workspace: WorkspaceIdentity
    ) -> tuple[tuple[TopicOverview, ...], str | None]:
        """按建立顺序给出全部话题的概况，连同同一次读取时最后追加的交互标识。"""

    @abstractmethod
    def list_topics_changed_after(
        self, workspace: WorkspaceIdentity, interaction_id: str | None
    ) -> tuple[tuple[TopicOverview, ...], str | None]:
        """这一轮之后收到新交互的话题，按各话题最后一次追加的先后，连同同一次读取时最后追加的交互标识。

        ``interaction_id`` 是已经收下的交互，为 ``None`` 时从第一轮算起。先后按写成的顺序，不按接收时间。
        """

    @abstractmethod
    def write_topic(self, topic: Topic) -> None:
        """写下一个新话题；它的 Workspace 还没有建立过话题时，随它建立这个 Workspace 的存储。"""

    @abstractmethod
    def write_metadata(
        self, workspace: WorkspaceIdentity, topic_id: str, *, topic_title: str, topic_summary: str
    ) -> None:
        """成组写下已有话题的新标题与新摘要，此后话题算已命名；不影响交互的先后与位置。"""

    # ========== 时间线 ==========

    @abstractmethod
    def get_interaction(
        self, workspace: WorkspaceIdentity, interaction_id: str
    ) -> TopicInteraction | None:
        """按交互标识取回收下的一轮，含原文；没有收下时为 ``None``。"""

    @abstractmethod
    def topic_of_interaction(self, workspace: WorkspaceIdentity, interaction_id: str) -> str | None:
        """按交互标识只取它所在的话题，不读原文；没有收下时为 ``None``。"""

    @abstractmethod
    def read_interactions(
        self, workspace: WorkspaceIdentity, topic_id: str, first: int, last: int
    ) -> tuple[TopicInteraction, ...]:
        """按位置递增取回已有的第 ``first``～``last`` 轮（闭区间）；缺少其中任何一轮都算读取失败。"""

    @abstractmethod
    def read_measures(
        self, workspace: WorkspaceIdentity, topic_id: str, first: int, last: int
    ) -> tuple[InteractionMeasure, ...]:
        """按位置递增给出已有的第 ``first``～``last`` 轮的计量（闭区间），不读原文。"""

    @abstractmethod
    def write_interaction(self, workspace: WorkspaceIdentity, placed: TopicInteraction) -> None:
        """写下已经确定归属、位置与接收时间的一轮；原文落盘之后才算写成，全部完成才返回。"""

    # ========== 近期话题 ==========

    @abstractmethod
    def recent_topic_ids(self, workspace: WorkspaceIdentity) -> tuple[str, ...]:
        """近期话题表中的话题标识，按写入时的顺序；不核对它们是否还在。

        只有这张表本身读不出时，错误的 ``stage`` 才是 ``RECENT_TOPICS_STAGE``；打不开存储、核对不了归属
        或恢复不了索引，都照原样报告。
        """

    @abstractmethod
    def save_recent_topic_ids(self, workspace: WorkspaceIdentity, topic_ids: Sequence[str]) -> None:
        """整体替换已有 Workspace 的近期话题表；没有写成时以 ``StorageWriteError`` 报告，原文不受影响。"""


class TopicStore:
    """话题的建立与更新、交互的唯一归属与位置，以及时间线的查询；规则见模块说明。

    存储的失败原样传出。写入结果不明时，调用方以原标识或原元信息重试即可核对。
    """

    def __init__(
        self, storage: TopicStoragePort, *, clock: Callable[[], float] = time.time
    ) -> None:
        self._storage = storage
        self._clock = clock

    # ========== 打开与关闭 ==========

    def open(self) -> None:
        """打开存储；此后的读写与关闭都在同一个线程上进行。"""
        self._storage.open()

    def close(self) -> None:
        """释放存储；没有打开或打开失败时也可以调用。"""
        self._storage.close()

    def list_workspaces(self) -> tuple[WorkspaceIdentity, ...]:
        """建立过话题的 Workspace；任何一个核对不了归属时整次失败。"""
        return self._storage.list_workspaces()

    # ========== 话题 ==========

    def create_topic_if_missing(
        self, workspace: WorkspaceIdentity, topic_id: str, initial_request: str
    ) -> bool:
        """话题不存在时建立它，返回这次是否建立；已有的话题直接沿用，不比较初始请求。"""
        if self._storage.get_topics(workspace, (topic_id,)):
            return False
        self._create(workspace, topic_id, initial_request)
        return True

    def create_topic(
        self, workspace: WorkspaceIdentity, topic_id: str, initial_request: str
    ) -> Topic:
        """建立话题；重复建立时核对建立时的初始元信息。

        初始请求得出的标题与摘要和建立时一致就返回当前的话题，不重置建立时间、标题或摘要；不同时报告
        冲突。
        """
        created = self._storage.get_created_topic(workspace, topic_id)
        if created is None:
            return self._create(workspace, topic_id, initial_request)
        retried = Topic.create(
            topic_id, workspace, created_at=created.created_at, initial_request=initial_request
        )
        if retried != created:
            raise TopicConflictError(
                details={"reason": "initial_metadata_differs", "topic_id": topic_id}
            )
        return self._overview(workspace, topic_id).topic

    def get_topics(
        self, workspace: WorkspaceIdentity, topic_ids: Sequence[str]
    ) -> tuple[TopicOverview, ...]:
        """按 ``topic_ids`` 的顺序给出话题的当前概况，不加载交互正文。

        本 Workspace 中没有的标识跳过，重复的标识各给一份；没有标识时为空。
        """
        return self._storage.get_topics(workspace, topic_ids)

    def list_topics(
        self, workspace: WorkspaceIdentity
    ) -> tuple[tuple[TopicOverview, ...], str | None]:
        """按建立顺序列出全部话题，包括空话题，连同此刻的末端：最后追加的交互标识，还没有交互时为空。"""
        return self._storage.list_topics(workspace)

    def list_topics_changed_after(
        self, workspace: WorkspaceIdentity, interaction_id: str | None
    ) -> tuple[tuple[TopicOverview, ...], str | None]:
        """``interaction_id`` 之后收到新交互的话题的当前概况，按各话题最后一次追加的先后，连同此刻的末端。

        先后按交互写成的顺序，不按接收时间。起点为 ``None`` 时从第一轮算起；起点不是本 Workspace 已经收下
        的交互时抛出 ``ResourceNotFoundError``。建立话题、更新元信息与重交都不算新交互。
        """
        if (
            interaction_id is not None
            and self._storage.topic_of_interaction(workspace, interaction_id) is None
        ):
            raise ResourceNotFoundError(
                details={"resource": "interaction", "interaction_id": interaction_id}
            )
        return self._storage.list_topics_changed_after(workspace, interaction_id)

    def update_metadata(
        self,
        workspace: WorkspaceIdentity,
        topic_id: str,
        *,
        seen_title: str,
        seen_summary: str,
        topic_title: str,
        topic_summary: str,
    ) -> Topic:
        """把标题与摘要作为一组更新，返回更新后的话题。

        当前值已经等于新值时直接成功；否则只在当前值仍是调用方上次读到的 ``seen_title`` 与
        ``seen_summary`` 时写入，过期的更新报告冲突，避免旧请求重试时覆盖后来的命名。更新不改变
        话题身份、归属、建立时间或任何交互，也不计作新交互。
        """
        topic = self._overview(workspace, topic_id).topic
        current = (topic.topic_title, topic.topic_summary)
        if current != (topic_title, topic_summary):
            if current != (seen_title, seen_summary):
                raise TopicConflictError(
                    details={"reason": "metadata_changed", "topic_id": topic_id}
                )
            self._storage.write_metadata(
                workspace, topic_id, topic_title=topic_title, topic_summary=topic_summary
            )
        return Topic(
            topic_id=topic_id,
            workspace_identity=workspace,
            created_at=topic.created_at,
            topic_title=topic_title,
            topic_summary=topic_summary,
        )

    # ========== 时间线 ==========

    def append(
        self, workspace: WorkspaceIdentity, topic_id: str, interaction: Interaction
    ) -> tuple[TopicInteraction, bool]:
        """把一轮交互追加到给定话题，返回它实际的归属、位置与首次接收时间，以及这次是否新增。

        先按交互标识核对已经收下的一轮：内容相同时返回原来的结果与 ``False``，不再追加，这次指定的
        话题不参与比较；内容不同时报告冲突。只有首次交付才要求目标话题存在，并分配该话题的下一
        位置，写成后返回 ``True``。追加不会隐式建立话题。
        """
        stored = self._storage.get_interaction(workspace, interaction.interaction_id)
        if stored is not None:
            if stored.interaction != interaction:
                raise TopicConflictError(
                    details={
                        "reason": "interaction_differs",
                        "interaction_id": interaction.interaction_id,
                        "topic_id": stored.topic_id,
                    }
                )
            return stored, False
        placed = TopicInteraction(
            topic_id=topic_id,
            position=self._overview(workspace, topic_id).interaction_count + 1,
            received_at=self._clock(),
            interaction=interaction,
        )
        self._storage.write_interaction(workspace, placed)
        return placed, True

    def lookup(self, workspace: WorkspaceIdentity, interaction_id: str) -> TopicInteraction | None:
        """按交互标识反查它所在的话题、位置与首次接收时间；没有收下时返回 ``None``。"""
        return self._storage.get_interaction(workspace, interaction_id)

    def topic_of_interaction(self, workspace: WorkspaceIdentity, interaction_id: str) -> str | None:
        """按交互标识只取它所在的话题；没有收下时返回 ``None``。

        它不核对原文，不能证明重交的内容与收下的一轮相同，那由 ``append`` 完整比较。需要位置、接收
        时间或正文时用 ``lookup``。
        """
        return self._storage.topic_of_interaction(workspace, interaction_id)

    def read(
        self,
        workspace: WorkspaceIdentity,
        topic_id: str,
        first: int | None = None,
        last: int | None = None,
    ) -> tuple[TopicInteraction, ...]:
        """按位置递增读取话题中 ``first`` 到 ``last`` 的交互（闭区间）。

        省略首位置时从第 1 轮起，省略末位置时到读取开始时的末轮为止；空话题不指定范围时返回零轮。
        范围须满足 ``1 ≤ first ≤ last ≤ 当前轮数``，超界或倒序抛出 ``ValueError``，不把缩短的区间
        当作原范围；话题不存在时抛出 ``ResourceNotFoundError``。
        """
        count = self._overview(workspace, topic_id).interaction_count
        if first is None and last is None and count == 0:
            return ()
        first = 1 if first is None else first
        last = count if last is None else last
        _check_range(first, last, count)
        return self._storage.read_interactions(workspace, topic_id, first, last)

    def read_measures(
        self, workspace: WorkspaceIdentity, topic_id: str, first: int, last: int
    ) -> tuple[InteractionMeasure, ...]:
        """按位置递增给出话题中 ``first`` 到 ``last`` 各轮的计量（闭区间），不读原文。

        范围规则与错误同 ``read``：须满足 ``1 ≤ first ≤ last ≤ 当前轮数``，否则 ``ValueError``；话题
        不存在时 ``ResourceNotFoundError``。
        """
        _check_range(first, last, self._overview(workspace, topic_id).interaction_count)
        return self._storage.read_measures(workspace, topic_id, first, last)

    # ========== 近期话题 ==========

    def recent_topic_ids(self, workspace: WorkspaceIdentity) -> tuple[str, ...]:
        """近期话题表中的话题标识，从最久未访问到最近访问；不核对它们是否还在。

        只有这张表读不出时，错误的 ``stage`` 才是 ``RECENT_TOPICS_STAGE``。
        """
        return self._storage.recent_topic_ids(workspace)

    def save_recent_topic_ids(self, workspace: WorkspaceIdentity, topic_ids: Sequence[str]) -> None:
        """整体替换近期话题表，``topic_ids`` 从最久未访问到最近访问；失败时以 ``StorageWriteError``
        报告，原文不受影响。"""
        self._storage.save_recent_topic_ids(workspace, topic_ids)

    # ========== 内部 ==========

    def _create(self, workspace: WorkspaceIdentity, topic_id: str, initial_request: str) -> Topic:
        topic = Topic.create(
            topic_id, workspace, created_at=self._clock(), initial_request=initial_request
        )
        self._storage.write_topic(topic)
        return topic

    def _overview(self, workspace: WorkspaceIdentity, topic_id: str) -> TopicOverview:
        """一个必须存在的话题的概况；不存在时 ``ResourceNotFoundError``。"""
        found = self._storage.get_topics(workspace, (topic_id,))
        if not found:
            raise ResourceNotFoundError(details={"resource": "topic", "topic_id": topic_id})
        return found[0]


def _check_range(first: int, last: int, count: int) -> None:
    if not 1 <= first <= last <= count:
        raise ValueError(f"range {first}..{last} is outside the topic's positions 1..{count}")


__all__ = ["RECENT_TOPICS_STAGE", "TopicStoragePort", "TopicStore"]
