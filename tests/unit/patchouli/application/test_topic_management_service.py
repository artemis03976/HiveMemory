"""TopicManagementService 读取的单元测试：由话题概况与按位置回读组装两项公开读取。

被测对象：Patchouli Topic 公共入口。本层是授权点以下的资源 owner，阶段读取与 root 管理的授权在
workspace 能力层与任务进程阶段完成。local bus 是按局部路由交回预置概况与原文、并记下回读请求的假总线
（边界外协作者），也用来构造真实存储不会返回的越域结果；经真实本地总线与话题使魔的链路见
``tests/integration/patchouli/test_topic_access_chain.py``。
保护的契约：
- 池内快照按概况的顺序给出，默认略去空话题；每项的轮数、模型与末轮节选取自末轮原文，没有用户消息的
  一轮用户一侧为空，空话题的更新时间取建立时间，记忆加工提供的几项为空；
- 池内快照只回读各个非空话题的末轮，并在一次请求中读完；没有要读的末轮时不发回读请求；
- 选中话题的背景读取以概况中的末轮为终点、至多若干轮；空话题或上限不为正时只交回元信息，不回读；
- 话题不在或下游返回越域话题时按不存在交回空值，不回读。
"""

from __future__ import annotations

import asyncio

import pytest

from hivememory.core.models import (
    Topic,
    TopicInteraction,
    TopicOverview,
    TopicRecentInteractions,
    TurnEvent,
)
from hivememory.patchouli.application import TopicManagementService
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from tests.helpers.sessions import make_interaction
from tests.helpers.workspace import make_identity_scope, make_workspace_identity

MAIN = make_workspace_identity(owner_user_id="u1", workspace_id="main_workspace")
_SCOPE = make_identity_scope(user_id="u1", agent_id="a1", workspace_id=MAIN.workspace_id)


def _overview(topic_id: str, count: int, *, workspace=MAIN) -> TopicOverview:
    topic = Topic(
        topic_id=topic_id,
        workspace_identity=workspace,
        created_at=5.0,
        topic_title=f"{topic_id} 的标题",
        topic_summary="",
    )
    return TopicOverview(
        topic=topic,
        interaction_count=count,
        last_received_at=float(count) if count else None,
        named=True,
    )


def _turn(topic_id: str, position: int, **fields) -> TopicInteraction:
    return TopicInteraction(
        topic_id=topic_id,
        position=position,
        received_at=float(position),
        interaction=make_interaction(f"{topic_id}{position}", **fields),
    )


class _TopicBus:
    """按局部路由交回预置的话题概况与原文，并记下每次回读请求的各段（边界外协作者）。"""

    def __init__(self, overviews: tuple[TopicOverview, ...], turns=()) -> None:
        self._overviews = overviews
        self._turns = turns
        self.reads: list[tuple[tuple[str, int, int], ...]] = []

    async def request(self, route, *args, **kwargs):
        if route == PatchouliLocalRoutes.TOPIC_LIST_OVERVIEWS:
            if args[0] == "by_id":
                found = [o for o in self._overviews if o.topic.topic_id == kwargs["topic_id"]]
                return tuple(found), None
            return self._overviews, None
        if route == PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS:
            (ranges,) = args
            self.reads.append(ranges)
            return tuple(
                turn
                for topic_id, first, last in ranges
                for turn in self._turns
                if turn.topic_id == topic_id and first <= turn.position <= last
            )
        raise AssertionError(f"unexpected route {route}")


def _list(bus: _TopicBus, **kwargs):
    return asyncio.run(
        TopicManagementService(bus=bus).list_active_topics(identity_scope=_SCOPE, **kwargs)
    )


def _recent(bus: _TopicBus, topic_id: str, limit: int):
    return asyncio.run(
        TopicManagementService(bus=bus).get_topic_data(
            identity_scope=_SCOPE, topic_id=topic_id, recent_limit=limit
        )
    )


_WAKE = (TurnEvent(kind="assistant_message", sequence=0, content="后台唤醒的回复"),)


def _pool_bus() -> _TopicBus:
    """池中最近访问在前：W 的末轮是没有用户消息的唤醒，E 是空话题，A 有两轮。"""
    return _TopicBus(
        (_overview("W", 1), _overview("E", 0), _overview("A", 2)),
        (
            _turn("W", 1, turn_events=_WAKE),
            _turn("A", 1, user_message="第一件事"),
            _turn("A", 2, user_message="第二件事", reply="做完了", model_used="glm-5"),
        ),
    )


def test_pool_snapshots_carry_the_last_turn_of_each_topic():
    listed = _list(_pool_bus())
    managed = _list(_pool_bus(), include_empty=True)

    assert [s.topic_id for s in listed] == ["W", "A"]
    assert [s.topic_id for s in managed] == ["W", "E", "A"]
    wake, empty, worked = managed
    assert (worked.block_count, worked.model_used, worked.last_update) == (2, "glm-5", 2.0)
    assert (worked.last_turn.user, worked.last_turn.assistant) == ("第二件事", "做完了")
    excerpt = worked.last_turn_excerpt
    assert (excerpt.turn_number, excerpt.user, excerpt.assistant) == (2, "第二件事", "做完了")
    assert (wake.last_turn_excerpt.user, wake.last_turn_excerpt.assistant) == (
        "",
        "后台唤醒的回复",
    )
    assert (empty.block_count, empty.last_turn, empty.last_update) == (0, None, 5.0)
    assert (worked.total_tokens, worked.progress_record, worked.unrecorded_turns) == (
        None,
        None,
        None,
    )
    assert worked.has_unsettled_interactions is None


def test_the_pool_reads_only_last_turns_in_one_request():
    bus = _pool_bus()
    _list(bus, include_empty=True)
    only_empty = _TopicBus((_overview("E", 0),))
    _list(only_empty, include_empty=True)

    assert bus.reads == [(("W", 1, 1), ("A", 2, 2))]
    assert only_empty.reads == []


def test_routed_topic_data_reads_recent_turns_up_to_the_last_one():
    bus = _TopicBus((_overview("A", 4),), tuple(_turn("A", n) for n in range(1, 5)))

    data = _recent(bus, "A", 2)

    assert bus.reads == [(("A", 3, 4),)]
    assert data.topic.topic_id == "A"
    assert [turn.position for turn in data.interactions] == [3, 4]


@pytest.mark.parametrize(("count", "limit"), [(0, 2), (4, 0)], ids=["empty-topic", "zero-limit"])
def test_routed_topic_data_without_turns_to_read_gives_only_the_topic(count, limit):
    bus = _TopicBus((_overview("A", count),))

    data = _recent(bus, "A", limit)

    assert data == TopicRecentInteractions(topic=_overview("A", count).topic)
    assert bus.reads == []


@pytest.mark.parametrize("found", ["missing", "foreign"])
def test_routed_topic_data_of_a_missing_or_foreign_topic_is_none(found):
    """下游返回越域话题时同样按不存在处理，不把下游的异常结果升级为可见性泄漏。"""
    other = make_workspace_identity(owner_user_id="u2", workspace_id="main_workspace")
    overviews = (_overview("A", 4, workspace=other),) if found == "foreign" else ()
    bus = _TopicBus(overviews, tuple(_turn("A", n) for n in range(1, 5)))

    assert _recent(bus, "A", 2) is None
    assert bus.reads == []
