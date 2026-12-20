"""话题状态：一个 Workspace 的话题库，以及为它的交互确认归属、回答归属与维护话题池（近期的注意范围）。

一份状态属于一个 Workspace，持有按完整 Workspace 打开的 ``TopicStore``，和它一样只在打开 Store 的线程上
同步使用，同一轮的多次请求因此总是依次进入。状态不签发轮次标识，也不靠会话、正文或时间猜测是否同一轮：
入口认出的交互标识就是这一轮的身份。路由选择（已有话题的标识，或 ``NEW_TOPIC``）由调用方事先给出。

一个 Workspace 还没有建立过话题时没有自己的话题库：查询按空回答，确认已有话题报告话题不存在，都不建库。
第一次新开时，确认本身经给定的建库入口建库，首条建立记录就是这一轮新开的话题；建库与建题在同一次确认中
判断，这次确认算新建了话题。

内存中只有两样东西：

- 尚未交付的归属：交互标识到话题标识。一轮确认归属之后、整轮写成之前，同一轮的后续请求与最终交付
  都取得这个话题；成功追加之后改由时间线回答，登记随即移除。话题换出不动这份登记，它也不落盘，进程
  退出即丢失。
- 话题池：只有话题标识，按访问先后排列，最久未访问的在前。每轮首次成功确认归属算一次访问：已在池中
  的移到末尾，池外的追加到末尾，超出容量时移出最前的一个。查询归属、重复确定、写回与重交都不算访问。
  换出只缩小近期候选的范围，不删除话题，也不影响已经确认的归属。每次访问之后把池写进 Store 的近期
  话题表，打开时从那里读回；读不到或写不进只告警，池从空开始或保持内存中的样子。

新话题的标识由交互标识确定性地推出（``new_topic_id``）。同一轮重试新开总是得到同一个话题：上一次
建立的结果不明时，已经写成就沿用，没有写成就重新建立，不需要另记拟建的标识。
"""

from __future__ import annotations

import logging
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from hivememory.core.errors import ResourceNotFoundError, StorageReadError, StorageWriteError
from hivememory.core.models import (
    Interaction,
    InteractionMeasure,
    TopicInteraction,
    TopicOverview,
)
from hivememory.memory_library.topics import TopicStore

logger = logging.getLogger(__name__)

NEW_TOPIC = "NEW_TOPIC"
# 由交互标识推出新话题标识的命名空间。改动它，结果不明之后的重试新开就会多建一个话题。
_NEW_TOPIC_NAMESPACE = uuid.UUID("bed4da0d-f755-46da-b776-89aca9a9eaf6")


def new_topic_id(interaction_id: str) -> str:
    """一轮选择新开时得到的话题标识；同一交互标识总是得到同一个话题。"""
    return str(uuid.uuid5(_NEW_TOPIC_NAMESPACE, interaction_id))


@dataclass(frozen=True)
class ReceivedInteraction:
    """一轮交给话题之后的结果。

    ``placed`` 是时间线确认的归属、位置与首次接收时间；``appended`` 为假表示这一轮此前已经收下，
    这次是原样重交；``topic_created`` 表示这一轮的首次确认在这次建立了话题。
    """

    placed: TopicInteraction
    appended: bool
    topic_created: bool


class TopicState:
    """一个 Workspace 的话题状态：确认与回答交互的归属，维护容量为 ``capacity`` 的话题池。

    ``store`` 是已经打开的话题库。还没有库时为空，同时给出 ``create_store``：以话题标识与初始请求
    建库，写下这个话题的首条建立记录。库的打开与关闭由交给它库的一方负责，话题状态只使用它。
    """

    def __init__(
        self,
        store: TopicStore | None,
        *,
        capacity: int,
        create_store: Callable[[str, str], TopicStore] | None = None,
    ) -> None:
        if capacity < 1:
            raise ValueError("topic pool capacity must be >= 1")
        self._store = store
        self._create_store = create_store
        self._capacity = capacity
        # 已经确认归属、尚未写成的轮次：交互标识 -> 话题标识。
        self._pending: dict[str, str] = {}
        # 话题池只用键表达成员与访问先后，队首最久未访问。
        self._recent: OrderedDict[str, None] = OrderedDict(
            (topic_id, None) for topic_id in self._restore_recent()
        )

    @property
    def store(self) -> TopicStore | None:
        return self._store

    def topic_of_interaction(self, interaction_id: str) -> str | None:
        """这一轮已经确认的话题；归属未知时返回 ``None``。

        先查尚未交付的登记，再查时间线已经收下的交互。纯查询：不路由、不建立话题、不算访问。读取
        失败时抛出存储错误，不当作未知。
        """
        pending = self._pending.get(interaction_id)
        if pending is not None:
            return pending
        if self._store is None:
            return None
        return self._store.topic_of_interaction(interaction_id)

    def recent_topic_ids(self) -> tuple[str, ...]:
        """话题池中的话题，从最久未访问到最近访问；不算访问。"""
        return tuple(self._recent)

    def get_topic(self, topic_id: str) -> TopicOverview | None:
        """一个话题的元信息与轮数；话题不在或还没有库时为空。不算访问。"""
        return None if self._store is None else self._store.get_topic(topic_id)

    def list_topics(self) -> tuple[list[TopicOverview], str | None]:
        """本库全部话题的概况（按建立顺序，含空话题），以及同一次读取时最后追加的一轮的交互标识。

        还没有库时为空。不算访问。
        """
        if self._store is None:
            return [], None
        return self._store.list_topics(), self._store.last_interaction_id()

    def topics_changed_after(
        self, interaction_id: str | None
    ) -> tuple[list[TopicOverview], str | None]:
        """``interaction_id`` 之后收到交互的话题的当前概况，以及同一次读取时最后追加的一轮。

        起点为空时从第一轮算起；起点不是本库已经收下的交互时 ``ResourceNotFoundError``，还没有库
        时同样如此。只确认、还没写成的一轮不在时间线上，不算起点，也不算新交互。不算访问。
        """
        if self._store is None:
            if interaction_id is not None:
                raise ResourceNotFoundError(
                    details={"resource": "interaction", "interaction_id": interaction_id}
                )
            return [], None
        changed = self._store.list_topics_changed_after(interaction_id)
        return changed, self._store.last_interaction_id()

    def read(self, topic_id: str, first: int, last: int) -> list[TopicInteraction]:
        """话题中 ``first`` 到 ``last`` 的交互；话题不在或还没有库时 ``ResourceNotFoundError``。"""
        if self._store is None:
            raise ResourceNotFoundError(details={"resource": "topic", "topic_id": topic_id})
        return self._store.read(topic_id, first, last)

    def read_measures(self, topic_id: str, first: int, last: int) -> list[InteractionMeasure]:
        """话题中 ``first`` 到 ``last`` 各轮的计量，不读原文；话题不在或还没有库时
        ``ResourceNotFoundError``。不算访问。"""
        if self._store is None:
            raise ResourceNotFoundError(details={"resource": "topic", "topic_id": topic_id})
        return self._store.read_measures(topic_id, first, last)

    def determine(
        self, interaction_id: str, target: str, initial_request: str = ""
    ) -> tuple[str, bool]:
        """为一轮确认归属，返回具体的话题标识，以及这次是否建立了话题。

        这一轮已有归属时直接沿用，即使这次的选择不同或要求新开。否则按 ``target`` 确认：已有话题
        必须在本库中，不存在时抛出 ``ResourceNotFoundError``，不自动新开；``NEW_TOPIC`` 取由交互
        标识推出的话题，不存在就以 ``initial_request`` 建立，还没有库时随它建库。确认成功才登记归属
        并算一次访问；失败时不登记、不改池，可以重试。
        """
        if not interaction_id:
            raise ValueError("interaction_id must not be empty")
        known = self.topic_of_interaction(interaction_id)
        if known is not None:
            return known, False
        return self._confirm(interaction_id, target, initial_request)

    def receive(self, interaction: Interaction, target: str | None = None) -> ReceivedInteraction:
        """把一轮封口交互交给它已经确认的话题，返回时间线确认的结果。

        这一轮还没有归属时必须给出 ``target``，按 ``determine`` 的规则首次确认，初始请求取这一轮
        的第一条用户消息。是否已经收下由时间线核对：内容相同时返回原来的结果，不同时抛出
        ``TopicConflictError``。写回与重交都不算访问。追加失败或结果不明时保留已经确认的归属，以
        同一份交互重试即可。
        """
        interaction_id = interaction.interaction_id
        topic_id = self.topic_of_interaction(interaction_id)
        created = False
        if topic_id is None:
            if target is None:
                raise ValueError("the first determination of an interaction needs a target")
            topic_id, created = self._confirm(interaction_id, target, initial_request(interaction))
        # 归属只在库打开之后登记，时间线也只在库中：这一轮有了归属，库就一定已经打开。
        assert self._store is not None
        placed, appended = self._store.append(topic_id, interaction)
        # 收下之后改由时间线回答这一轮的归属；与追加之间没有交出控制权的步骤。
        self._pending.pop(interaction_id, None)
        return ReceivedInteraction(placed=placed, appended=appended, topic_created=created)

    def _confirm(self, interaction_id: str, target: str, initial: str) -> tuple[str, bool]:
        """首次确认归属：确认或建立目标话题，成功之后才登记并算一次访问。"""
        store = self._store
        created = False
        if target == NEW_TOPIC:
            topic_id = new_topic_id(interaction_id)
            if store is None:
                # 还没有库：建库时写下的首条建立记录就是这个话题。没有库的状态总带着建库入口。
                assert self._create_store is not None
                store = self._store = self._create_store(topic_id, initial)
                created = True
            elif store.get_topic(topic_id) is None:
                store.create_topic(topic_id, initial)
                created = True
        else:
            if store is None or store.get_topic(target) is None:
                raise ResourceNotFoundError(details={"resource": "topic", "topic_id": target})
            topic_id = target
        self._pending[interaction_id] = topic_id
        self._visit(store, topic_id)
        return topic_id, created

    def _visit(self, store: TopicStore, topic_id: str) -> None:
        self._recent[topic_id] = None
        self._recent.move_to_end(topic_id)
        if len(self._recent) > self._capacity:
            self._recent.popitem(last=False)
        try:
            store.save_recent_topic_ids(list(self._recent))
        except (StorageReadError, StorageWriteError) as error:
            # 话题池的缓存只帮重启后接着用，写不进不改变这次确认。
            logger.warning(
                "话题池没有写进近期话题表: reason=topic_pool_save_failed, error_class=%s",
                type(error).__name__,
            )

    def _restore_recent(self) -> list[str]:
        """读回近期话题表，只留仍然存在的话题，至多池容量个；读不到或还没有库时从空池开始。"""
        if self._store is None:
            return []
        try:
            saved = self._store.recent_topic_ids()
            existing = [topic_id for topic_id in saved if self._store.get_topic(topic_id)]
        except StorageReadError as error:
            logger.warning(
                "近期话题表读不回，话题池从空开始: reason=topic_pool_restore_failed, "
                "error_class=%s",
                type(error).__name__,
            )
            return []
        return list(dict.fromkeys(existing))[-self._capacity :]


def initial_request(interaction: Interaction) -> str:
    """这一轮的第一条用户消息，作为新话题的初始请求；由后台唤醒等引发、没有用户消息时为空。"""
    return next(
        (event.content for event in interaction.turn_events if event.kind == "user_message"), ""
    )


__all__ = ["NEW_TOPIC", "ReceivedInteraction", "TopicState", "initial_request", "new_topic_id"]
