"""TopicManagementService 读取的单元测试：由话题概况与按位置回读组装各项公开读取。

被测对象：Patchouli Topic 公共入口。本层是授权点以下的资源 owner，阶段读取与 root 管理的授权在
workspace 能力层与任务进程阶段完成。local bus 是按局部路由交回预置概况与原文、并记下回读请求的假总线
（边界外协作者），也用来构造真实存储不会返回的越域结果；经真实本地总线与话题使魔的链路见
``tests/integration/patchouli/test_topic_access_chain.py``。
保护的契约：
- 池内快照按概况的顺序给出，默认略去空话题；每项的轮数、模型与末轮节选取自末轮原文，没有用户消息的
  一轮用户一侧为空，空话题的更新时间取建立时间，记忆加工提供的几项为空；
- 池内快照只回读各个非空话题的末轮，并在一次请求中读完；没有要读的末轮时不发回读请求；
- 选中话题的背景读取以概况中的末轮为终点、至多若干轮；空话题或上限不为正时只交回元信息，不回读；
- 按读取目标取历史：打开时取到概况中的末轮为止最近 3 轮，空话题只交回概况；浏览与原文先按概况核对
  整个范围，越界时只交回概况、不回读，合法时从首轮起至多取 32 轮；单读事件只取所在的一轮，按原
  序号选出事件与实际的下一个序号，序号不在这一轮时只交回概况；
- 话题不在或下游返回越域话题时按不存在交回空值，不回读。
"""

from __future__ import annotations

import asyncio

import pytest

from hivememory.core.models import (
    Topic,
    TopicInteraction,
    TopicOverview,
    TopicReadTarget,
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


def _history(bus: _TopicBus, target: TopicReadTarget):
    return asyncio.run(
        TopicManagementService(bus=bus).read_history(identity_scope=_SCOPE, target=target)
    )


def _open(topic_id: str) -> TopicReadTarget:
    return TopicReadTarget(topic_id=topic_id, mode="open")


def _browse(topic_id: str, first: int, last: int) -> TopicReadTarget:
    return TopicReadTarget(topic_id=topic_id, mode="browse", first=first, last=last)


@pytest.mark.parametrize(("count", "positions"), [(5, [3, 4, 5]), (2, [1, 2])])
def test_opening_a_topic_reads_its_latest_three_turns_up_to_the_last_one(count, positions):
    bus = _TopicBus((_overview("A", count),), tuple(_turn("A", n) for n in range(1, count + 1)))

    reading = _history(bus, _open("A"))

    assert reading.overview == _overview("A", count)
    assert [turn.position for turn in reading.interactions] == positions


def test_opening_an_empty_topic_gives_only_its_overview():
    bus = _TopicBus((_overview("A", 0),))

    reading = _history(bus, _open("A"))

    assert (reading.overview, reading.interactions) == (_overview("A", 0), ())
    assert bus.reads == []


def test_browsing_reads_the_given_turns():
    bus = _TopicBus((_overview("A", 28),), tuple(_turn("A", n) for n in range(1, 29)))

    reading = _history(bus, _browse("A", 21, 25))

    assert [turn.position for turn in reading.interactions] == [21, 22, 23, 24, 25]


def test_browsing_past_the_last_turn_reads_no_turns():
    """整个范围按概况核对：末轮超出当时的轮数就只交回概况，不读原文，也不截到末轮。"""
    bus = _TopicBus((_overview("A", 1999),), tuple(_turn("A", n) for n in range(1, 40)))

    reading = _history(bus, _browse("A", 1, 2000))

    assert (reading.overview, reading.interactions) == (_overview("A", 1999), ())
    assert bus.reads == []


def test_browsing_a_long_range_reads_at_most_32_turns_from_its_first_turn():
    bus = _TopicBus((_overview("A", 2000),), tuple(_turn("A", n) for n in range(1, 41)))

    reading = _history(bus, _browse("A", 1, 2000))

    assert [turn.position for turn in reading.interactions] == list(range(1, 33))
    assert reading.target == _browse("A", 1, 2000)


def _raw(topic_id: str, turn: int, event: int | None = None) -> TopicReadTarget:
    return TopicReadTarget(topic_id=topic_id, mode="raw", first=turn, last=turn, event=event)


_GAPPED = (
    TurnEvent(kind="user_message", sequence=0, content="问"),
    TurnEvent(kind="assistant_message", sequence=7, content="第一段"),
    TurnEvent(kind="assistant_message", sequence=9, content="第二段"),
)


def test_reading_a_turn_reads_only_that_turn():
    bus = _TopicBus((_overview("A", 5),), tuple(_turn("A", n) for n in range(1, 6)))

    reading = _history(bus, _raw("A", 3))

    assert [turn.position for turn in reading.interactions] == [3]
    assert bus.reads == [(("A", 3, 3),)]


@pytest.mark.parametrize(
    ("sequence", "following"), [(0, 7), (7, 9), (9, None)], ids=["first", "gap", "last"]
)
def test_reading_an_event_selects_it_by_its_original_sequence(sequence, following):
    """只取事件所在的一轮，按原序号选出事件；下一个事件的序号取实际的后继，不靠加一推算，最后一个
    事件没有后继。"""
    bus = _TopicBus((_overview("A", 2),), (_turn("A", 2, turn_events=_GAPPED),))

    reading = _history(bus, _raw("A", 2, sequence))

    assert reading.event.sequence == sequence
    assert reading.next_event == following
    assert reading.interactions == ()


def test_reading_a_missing_event_gives_only_the_overview():
    bus = _TopicBus((_overview("A", 2),), (_turn("A", 2, turn_events=_GAPPED),))

    reading = _history(bus, _raw("A", 2, 1))

    assert (reading.event, reading.interactions) == (None, ())
    assert not reading.has_material


def test_history_of_a_foreign_topic_is_none():
    """下游返回越域话题时按不存在处理，不读原文，也不透露话题是否存在。"""
    other = make_workspace_identity(owner_user_id="u2", workspace_id="main_workspace")
    bus = _TopicBus(
        (_overview("A", 4, workspace=other),), tuple(_turn("A", n) for n in range(1, 5))
    )

    assert _history(bus, _open("A")) is None
    assert bus.reads == []


@pytest.mark.parametrize("found", ["missing", "foreign"])
def test_routed_topic_data_of_a_missing_or_foreign_topic_is_none(found):
    """下游返回越域话题时同样按不存在处理，不把下游的异常结果升级为可见性泄漏。"""
    other = make_workspace_identity(owner_user_id="u2", workspace_id="main_workspace")
    overviews = (_overview("A", 4, workspace=other),) if found == "foreign" else ()
    bus = _TopicBus(overviews, tuple(_turn("A", n) for n in range(1, 5)))

    assert _recent(bus, "A", 2) is None
    assert bus.reads == []
