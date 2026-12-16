"""话题系统自己的运行时：为一轮交互确认归属、回答归属，并维护近期的注意范围（话题池）。

一个运行时绑定一个已经按完整 Workspace 打开的 ``TopicStore``，和它一样只在打开 Store 的线程上同步
使用，同一轮的多次请求因此总是依次进入。运行时不签发轮次标识，也不靠会话、正文或时间猜测是否同一轮：
入口认出的交互标识就是这一轮的身份。路由选择（已有话题的标识，或 ``NEW_TOPIC``）由调用方事先给出。

内存中只有两样东西，进程退出即丢失：

- 尚未交付的归属：交互标识到话题标识。一轮确认归属之后、整轮写成之前，同一轮的后续请求与最终交付
  都取得这个话题；成功追加之后改由时间线回答，登记随即移除。话题换出不动这份登记。
- 话题池：只有话题标识，按访问先后排列，最久未访问的在前。每轮首次成功确认归属算一次访问：已在池中
  的移到末尾，池外的追加到末尾，超出容量时移出最前的一个。查询归属、重复确定、写回与重交都不算访问。
  换出只缩小近期候选的范围，不删除话题，也不影响已经确认的归属。

新话题的标识由交互标识确定性地推出。同一轮重试新开总是得到同一个话题：上一次建立的结果不明时，已经
写成就沿用，没有写成就重新建立，不需要另记拟建的标识。
"""

from __future__ import annotations

import uuid
from collections import OrderedDict

from hivememory.core.errors import ResourceNotFoundError
from hivememory.core.models import Interaction, TopicInteraction
from hivememory.memory_library.topics import TopicStore

_NEW_TOPIC = "NEW_TOPIC"
# 由交互标识推出新话题标识的命名空间。改动它，结果不明之后的重试新开就会多建一个话题。
_NEW_TOPIC_NAMESPACE = uuid.UUID("bed4da0d-f755-46da-b776-89aca9a9eaf6")


class TopicRuntime:
    """一个 Workspace 的话题运行时：确认与回答交互的归属，维护容量为 ``capacity`` 的话题池。"""

    def __init__(self, store: TopicStore, *, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("topic pool capacity must be >= 1")
        self._store = store
        self._capacity = capacity
        # 已经确认归属、尚未写成的轮次：交互标识 -> 话题标识。
        self._pending: dict[str, str] = {}
        # 话题池只用键表达成员与访问先后，队首最久未访问。
        self._recent: OrderedDict[str, None] = OrderedDict()

    def topic_of_interaction(self, interaction_id: str) -> str | None:
        """这一轮已经确认的话题；归属未知时返回 ``None``。

        先查尚未交付的登记，再查时间线已经收下的交互。纯查询：不路由、不建立话题、不算访问。读取
        失败时抛出存储错误，不当作未知。
        """
        pending = self._pending.get(interaction_id)
        if pending is not None:
            return pending
        return self._store.topic_of_interaction(interaction_id)

    def determine(self, interaction_id: str, target: str, initial_request: str = "") -> str:
        """为一轮确认归属，返回具体的话题标识。

        这一轮已有归属时直接沿用，即使这次的选择不同或要求新开。否则按 ``target`` 确认：已有话题
        必须在本库中，不存在时抛出 ``ResourceNotFoundError``，不自动新开；``NEW_TOPIC`` 取由交互
        标识推出的话题，不存在就以 ``initial_request`` 建立。确认成功才登记归属并算一次访问；失败
        时不登记、不改池，可以重试。
        """
        if not interaction_id:
            raise ValueError("interaction_id must not be empty")
        known = self.topic_of_interaction(interaction_id)
        if known is not None:
            return known
        return self._confirm(interaction_id, target, initial_request)

    def receive(self, interaction: Interaction, target: str | None = None) -> TopicInteraction:
        """把一轮封口交互交给它已经确认的话题，返回时间线确认的归属、位置与首次接收时间。

        这一轮还没有归属时必须给出 ``target``，按 ``determine`` 的规则首次确认，初始请求取这一轮
        的第一条用户消息。是否已经收下由时间线核对：内容相同时返回原来的结果，不同时抛出
        ``TopicConflictError``。写回与重交都不算访问。追加失败或结果不明时保留已经确认的归属，以
        同一份交互重试即可。
        """
        interaction_id = interaction.interaction_id
        topic_id = self.topic_of_interaction(interaction_id)
        if topic_id is None:
            if target is None:
                raise ValueError("the first determination of an interaction needs a target")
            topic_id = self._confirm(interaction_id, target, _initial_request(interaction))
        placed = self._store.append(topic_id, interaction)
        # 收下之后改由时间线回答这一轮的归属；与追加之间没有交出控制权的步骤。
        self._pending.pop(interaction_id, None)
        return placed

    def recent_topic_ids(self) -> tuple[str, ...]:
        """话题池中的话题，从最久未访问到最近访问；不算访问。"""
        return tuple(self._recent)

    def _confirm(self, interaction_id: str, target: str, initial_request: str) -> str:
        """首次确认归属：确认或建立目标话题，成功之后才登记并算一次访问。"""
        if target == _NEW_TOPIC:
            topic_id = str(uuid.uuid5(_NEW_TOPIC_NAMESPACE, interaction_id))
            if self._store.get_topic(topic_id) is None:
                self._store.create_topic(topic_id, initial_request)
        else:
            if self._store.get_topic(target) is None:
                raise ResourceNotFoundError(details={"resource": "topic", "topic_id": target})
            topic_id = target
        self._pending[interaction_id] = topic_id
        self._visit(topic_id)
        return topic_id

    def _visit(self, topic_id: str) -> None:
        self._recent[topic_id] = None
        self._recent.move_to_end(topic_id)
        if len(self._recent) > self._capacity:
            self._recent.popitem(last=False)


def _initial_request(interaction: Interaction) -> str:
    """这一轮的第一条用户消息，作为新话题的初始请求；由后台唤醒等引发、没有用户消息时为空。"""
    return next(
        (event.content for event in interaction.turn_events if event.kind == "user_message"), ""
    )


__all__ = ["TopicRuntime"]
