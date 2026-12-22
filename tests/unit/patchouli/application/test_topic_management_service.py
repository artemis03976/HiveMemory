"""TopicManagementService 读取的单元测试：由话题概况与按位置回读组装各项公开读取。

被测对象：Patchouli Topic 公共入口。本层是授权点以下的资源 owner，阶段读取与 root 管理的授权在
workspace 能力层与任务进程阶段完成。local bus 是按局部路由交回预置概况与原文、并记下回读请求的假总线
（边界外协作者），也用来构造真实存储不会返回的越域结果；经真实本地总线与话题使魔的链路见
``tests/integration/patchouli/test_topic_access_chain.py``。
保护的契约：
- 池内列表按概况的顺序给出，默认略去空话题；末轮节选取自末轮原文，没有用户消息的一轮用户一侧为空，
  空话题没有末轮节选；进展只经短期记忆取每个话题的末条，条数是末条的编号，没有进展时为 0；短期停用
  或末条越过概况中的末轮时条数与末条为空值；
- 池内列表只回读各个非空话题的末轮，并在一次请求中读完；没有要读的末轮时不发回读请求；
- 选中话题的背景读取以概况中的末轮为终点、至多若干轮；空话题或上限不为正时只交回元信息，不回读；
- 按读取目标取历史：打开时取到概况中的末轮为止最近 3 轮，空话题只交回概况；浏览与原文先按概况核对
  整个范围，越界时只交回概况、不回读，合法时从首轮起至多取 32 轮；单读事件只取所在的一轮，按原
  序号选出事件与实际的下一个序号，序号不在这一轮时只交回概况；
- 话题不在或下游返回越域话题时按不存在交回空值，不回读。
- 按标识读详情：以概况中的轮数为准，经短期记忆取全部进展，一次回读末轮与进展没有覆盖的最近至多 3 轮；
  末轮保留按顺序拼接的全部助手正文，节选只取最后一条助手消息；短期停用或短期库没有打开时进展与未整理
  都为空值，其余短期拒绝与故障照常传出；进展越过概况的末轮时这一次不交付进展并记下诊断；话题不在或
  越域时以不存在报告，不读进展与原文。
"""

from __future__ import annotations

import asyncio
import logging

import pytest

from hivememory.core.errors import (
    ResourceNotFoundError,
    ResourceUnavailableError,
    StorageReadError,
)
from hivememory.core.models import (
    ProgressEntry,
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
    """按局部路由交回预置的话题概况、原文与进展，并记下每次回读请求的各段与读进展的话题及首端（边界外
    协作者）。``progress`` 是读进展时交回的条目或要抛出的错误，也可以按话题标识分别给出；首端为负数时
    只交回从末条往前数的那几条。"""

    def __init__(self, overviews: tuple[TopicOverview, ...], turns=(), *, progress=()) -> None:
        self._overviews = overviews
        self._turns = turns
        self._progress = progress
        self.reads: list[tuple[tuple[str, int, int], ...]] = []
        self.progress_reads: list[str] = []

    async def request(self, route, *args, **kwargs):
        if route == PatchouliLocalRoutes.SHORT_TERM_READ_ENTRIES:
            topic_id, first_entry = args[0], kwargs.get("first_entry")
            self.progress_reads.append((topic_id, first_entry))
            progress = (
                self._progress.get(topic_id, ())
                if isinstance(self._progress, dict)
                else self._progress
            )
            if isinstance(progress, Exception):
                raise progress
            return progress if first_entry is None else progress[first_entry:]
        if route == PatchouliLocalRoutes.TOPIC_LIST_OVERVIEWS:
            if args[0] == "by_ids":
                known = {o.topic.topic_id: o for o in self._overviews}
                return tuple(known[i] for i in kwargs["topic_ids"] if i in known), None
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


def _entry(number: int, first: int, last: int) -> ProgressEntry:
    return ProgressEntry(
        topic_id="A",
        entry_number=number,
        text=f"第 {number} 条进展",
        written_at=float(number),
        first_position=first,
        last_position=last,
        from_interaction_id=f"A{first}",
        to_interaction_id=f"A{last}",
        to_event_seq=1,
    )


def _short_term_refusal(reason: str) -> ResourceUnavailableError:
    return ResourceUnavailableError(details={"resource": "short_term", "reason": reason})


_WAKE = (TurnEvent(kind="assistant_message", sequence=0, content="后台唤醒的回复"),)


def _pool_bus(progress=None) -> _TopicBus:
    """池中最近访问在前：W 的末轮是没有用户消息的唤醒，E 是空话题，A 有两轮、写成过两条进展。"""
    return _TopicBus(
        (_overview("W", 1), _overview("E", 0), _overview("A", 2)),
        (
            _turn("W", 1, turn_events=_WAKE),
            _turn("A", 1, user_message="第一件事"),
            _turn("A", 2, user_message="第二件事", reply="做完了", model_used="glm-5"),
        ),
        progress={"A": (_entry(1, 1, 1), _entry(2, 2, 2))} if progress is None else progress,
    )


def test_pool_items_carry_the_last_turn_excerpt_and_only_the_latest_progress():
    listed = _list(_pool_bus())
    bus = _pool_bus()
    managed = _list(bus, include_empty=True)

    assert [item.overview.topic.topic_id for item in listed] == ["W", "A"]
    assert [item.overview.topic.topic_id for item in managed] == ["W", "E", "A"]
    wake, empty, worked = managed
    excerpt = worked.last_turn_excerpt
    assert (excerpt.turn_number, excerpt.user, excerpt.assistant) == (2, "第二件事", "做完了")
    assert (wake.last_turn_excerpt.user, wake.last_turn_excerpt.assistant) == (
        "",
        "后台唤醒的回复",
    )
    assert (worked.progress_count, worked.latest_progress) == (2, "第 2 条进展")
    assert (wake.progress_count, wake.latest_progress) == (0, None)
    assert (empty.last_turn_excerpt, empty.progress_count) == (None, 0)
    assert bus.progress_reads == [("W", -1), ("E", -1), ("A", -1)]


@pytest.mark.parametrize(
    "progress",
    [
        _short_term_refusal("short_term_disabled"),
        {"A": (_entry(1, 1, 3),)},
    ],
    ids=["short-term-disabled", "beyond-the-last-turn"],
)
def test_pool_progress_is_unknown_without_short_term_or_beyond_the_overview(progress, caplog):
    """A 的概况只到第 2 轮；短期停用时，或末条覆盖到第 3 轮时，A 的条数与末条都为空值。"""
    with caplog.at_level(logging.WARNING):
        *_, worked = _list(_pool_bus(progress))

    assert (worked.progress_count, worked.latest_progress) == (None, None)
    assert worked.last_turn_excerpt.turn_number == 2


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


def _detail(bus: _TopicBus, topic_id: str = "A"):
    return asyncio.run(
        TopicManagementService(bus=bus).get_topic_detail(identity_scope=_SCOPE, topic_id=topic_id)
    )


def _a_with_14_turns(progress) -> _TopicBus:
    return _TopicBus(
        (_overview("A", 14),), tuple(_turn("A", n) for n in range(1, 16)), progress=progress
    )


@pytest.mark.parametrize(
    ("progress", "entries", "unrecorded", "excerpts", "read"),
    [
        (_short_term_refusal("short_term_disabled"), None, None, None, ("A", 14, 14)),
        (_short_term_refusal("short_term_storage_unavailable"), None, None, None, ("A", 14, 14)),
        ((), [], 14, [12, 13, 14], ("A", 12, 14)),
        ((_entry(1, 1, 3), _entry(2, 4, 8), _entry(3, 9, 13)), [1, 2, 3], 1, [14], ("A", 14, 14)),
        ((_entry(1, 1, 3), _entry(2, 4, 14)), [1, 2], 0, [], ("A", 14, 14)),
    ],
    ids=["short-term-disabled", "store-unopenable", "no-progress", "three-entries", "all-covered"],
)
def test_detail_counts_unrecorded_turns_from_the_last_entry_up_to_the_overview(
    progress, entries, unrecorded, excerpts, read
):
    """时间线上已有第 15 轮，概况只到第 14 轮：回读止于第 14 轮，末轮总在其中。"""
    bus = _a_with_14_turns(progress)

    detail = _detail(bus)

    assert detail.overview.interaction_count == 14
    assert (
        None
        if detail.progress_entries is None
        else [entry.entry_number for entry in detail.progress_entries]
    ) == entries
    assert detail.unrecorded_turn_count == unrecorded
    assert (
        None
        if detail.unrecorded_turns is None
        else [turn.turn_number for turn in detail.unrecorded_turns]
    ) == excerpts
    assert bus.reads == [(read,)]
    assert detail.last_turn is not None


def test_the_last_turn_keeps_every_reply_while_its_excerpt_keeps_the_final_one():
    events = (
        TurnEvent(kind="user_message", sequence=0, content="这次改了什么"),
        TurnEvent(kind="assistant_message", sequence=1, content="先看日志"),
        TurnEvent(kind="assistant_message", sequence=3, content="改好了"),
    )
    bus = _TopicBus(
        (_overview("A", 1),),
        (_turn("A", 1, turn_events=events, model_used="glm-5"),),
    )

    detail = _detail(bus)

    assert (detail.last_turn.user, detail.last_turn.assistant) == (
        "这次改了什么",
        "先看日志\n\n改好了",
    )
    assert detail.model_used == "glm-5"
    (excerpt,) = detail.unrecorded_turns
    assert (excerpt.turn_number, excerpt.user, excerpt.assistant) == (1, "这次改了什么", "改好了")


def test_a_last_turn_without_a_user_message_or_model_keeps_the_turn():
    bus = _TopicBus((_overview("W", 1),), (_turn("W", 1, turn_events=_WAKE),))

    detail = _detail(bus, "W")

    assert (detail.last_turn.user, detail.last_turn.assistant) == ("", "后台唤醒的回复")
    assert detail.model_used is None


def test_the_detail_of_an_empty_topic_reads_no_turns():
    bus = _TopicBus((_overview("E", 0),))

    detail = _detail(bus, "E")

    assert (detail.last_turn, detail.model_used) == (None, None)
    assert (detail.progress_entries, detail.unrecorded_turn_count, detail.unrecorded_turns) == (
        (),
        0,
        (),
    )
    assert bus.reads == []


def test_progress_beyond_the_overview_is_withheld_with_a_diagnostic(caplog):
    """短期库与话题时间线分别恢复后，末条覆盖到时间线上没有的第 15 轮：这一次不交付进展，末轮照常。"""
    bus = _a_with_14_turns((_entry(1, 1, 3), _entry(2, 4, 15)))

    with caplog.at_level(logging.WARNING):
        detail = _detail(bus)

    assert (detail.progress_entries, detail.unrecorded_turn_count, detail.unrecorded_turns) == (
        None,
        None,
        None,
    )
    assert detail.last_turn is not None
    assert bus.reads == [(("A", 14, 14),)]
    assert "reason=progress_beyond_timeline" in caplog.text


@pytest.mark.parametrize(
    "failure",
    [StorageReadError(details={"stage": "read"}), _short_term_refusal("shutting_down")],
    ids=["read-failure", "shutting-down"],
)
def test_other_short_term_failures_are_not_taken_for_missing_progress(failure):
    bus = _a_with_14_turns(failure)

    with pytest.raises(type(failure)):
        _detail(bus)


@pytest.mark.parametrize("found", ["missing", "foreign"])
def test_the_detail_of_a_missing_or_foreign_topic_is_not_found(found):
    other = make_workspace_identity(owner_user_id="u2", workspace_id="main_workspace")
    overviews = (_overview("A", 4, workspace=other),) if found == "foreign" else ()
    bus = _TopicBus(overviews, tuple(_turn("A", n) for n in range(1, 5)))

    with pytest.raises(ResourceNotFoundError):
        _detail(bus)

    assert (bus.reads, bus.progress_reads) == ([], [])
