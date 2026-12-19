"""感知使魔的单元测试：检查一个话题，划出进展的范围并整批交给短期记忆。

被测对象：``PerceptionFamiliar``，划批算法是真实的；局部总线是替身，代替短期记忆（已安排位置与接纳）与
话题系统（概况与按位置读原文）。
保护的契约：
- 从已安排位置的下一轮起每页读 20 轮，全部读完才把非空的范围一次交给短期记忆；明确截止只读到截止位置，
  此前的自然边界不变；
- 观察时刻在查询概况之前记下，只与这次概况的末轮配对判断尾段；
- 没有新范围、空话题、已安排到截止位置时不交付；截止位置不成立、越过末轮、话题不存在、已安排位置越过
  末轮与短期记忆的拒绝都原样报告，什么都不交付；
- 同题的检查依次进行，后一个检查从前一个交付之后的位置开始，其他话题不必等待；读页失败或在交付前取消
  时一项都不交付；关闭时取消在等串行门与正在读原文的检查，之后拒绝新的检查。
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from hivememory.config.patchouli import MemoryPerceptionConfig
from hivememory.core.errors import (
    ResourceNotFoundError,
    ResourceUnavailableError,
    TopicConflictError,
)
from hivememory.core.models import TopicInteraction
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.services.perception import PerceptionFamiliar
from tests.helpers.sessions import make_interaction
from tests.helpers.workspace import make_workspace_identity

_WORKSPACE = make_workspace_identity(owner_user_id="u1", workspace_id="ws_a")
# 每轮积量 10、相隔 1 秒：五轮越过 45，自然批次每五轮一段。
_PERCEPTION = MemoryPerceptionConfig(
    progress_record_after_tokens=45, progress_record_after_seconds=1800
)


class _Bus:
    """局部总线的替身：话题 ``turns[topic]`` 轮，第 p 轮在 ``p`` 秒收到、积量 10；记下读取与交付。

    ``hold`` 中的话题第一次读原文时停在对应的 ``release`` 之前，开始时设 ``reading``；``fail`` 中的
    话题读原文以 ``ResourceUnavailableError`` 失败；``rejected`` 时问已安排位置以它拒绝。
    """

    def __init__(
        self,
        turns: dict[str, int],
        *,
        scheduled: dict[str, int] | None = None,
        hold: tuple[str, ...] = (),
        fail: tuple[str, ...] = (),
        rejected: ResourceUnavailableError | None = None,
    ) -> None:
        self.turns = turns
        self.scheduled = dict(scheduled or {})
        self.reading = {topic: asyncio.Event() for topic in hold}
        self.release = {topic: asyncio.Event() for topic in hold}
        self.fail = fail
        self.rejected = rejected
        self.log: list[tuple[Any, ...]] = []
        self.on_overview: list[Any] = []

    @property
    def enqueued(self) -> list[tuple[str, tuple[tuple[int, int], ...]]]:
        return [(topic, ranges) for kind, topic, ranges in self._entries("enqueue")]

    @property
    def reads(self) -> list[tuple[str, int, int]]:
        return [entry[1] for entry in self.log if entry[0] == "read"]

    def _entries(self, kind: str) -> list[tuple[Any, ...]]:
        return [entry for entry in self.log if entry[0] == kind]

    async def request(self, route, *args, **kwargs):
        if route == PatchouliLocalRoutes.SHORT_TERM_GET_SCHEDULED_UNTIL:
            (topic_id,) = args
            self.log.append(("scheduled", topic_id))
            if self.rejected is not None:
                raise self.rejected
            return self.scheduled.get(topic_id, 0)
        if route == PatchouliLocalRoutes.TOPIC_LIST_OVERVIEWS:
            for callback in self.on_overview:
                callback()
            topic_id = kwargs["topic_id"]
            if topic_id not in self.turns:
                return (), None
            return (SimpleNamespace(interaction_count=self.turns[topic_id]),), None
        if route == PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS:
            ((topic_id, first, last),) = args[0]
            self.log.append(("read", (topic_id, first, last)))
            if topic_id in self.release and not self.release[topic_id].is_set():
                self.reading[topic_id].set()
                await self.release[topic_id].wait()
            if topic_id in self.fail:
                raise ResourceUnavailableError(
                    details={"resource": "topic_thread", "reason": "capacity_rejected"}
                )
            return tuple(_turn(topic_id, position) for position in range(first, last + 1))
        if route == PatchouliLocalRoutes.SHORT_TERM_ENQUEUE_PROGRESS:
            topic_id, ranges = args
            self.log.append(("enqueue", topic_id, ranges))
            self.scheduled[topic_id] = ranges[-1][1]
            return None
        raise AssertionError(f"unexpected route {route}")


def _turn(topic_id: str, position: int) -> TopicInteraction:
    return TopicInteraction(
        topic_id=topic_id,
        position=position,
        received_at=float(position),
        interaction=make_interaction(f"{topic_id}-{position}", "a" * 40),
    )


class _Clock:
    """可控的观察时钟。"""

    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def _familiar(bus: _Bus, clock: _Clock | None = None) -> PerceptionFamiliar:
    """观察时刻默认是第 23 轮之后 7 秒，远不到停下的阈值。"""
    return PerceptionFamiliar(bus=bus, perception=_PERCEPTION, clock=clock or _Clock(30.0))


_NATURAL = ((1, 5), (6, 10), (11, 15), (16, 20))


# ========== 划分与交付 ==========


@pytest.mark.parametrize(
    ("force_through", "ranges", "reads"),
    [
        (None, _NATURAL, [("A", 1, 20), ("A", 21, 23)]),
        ("latest", (*_NATURAL, (21, 23)), [("A", 1, 20), ("A", 21, 23)]),
        (12, ((1, 5), (6, 10), (11, 12)), [("A", 1, 12)]),
    ],
    ids=["natural", "latest", "position"],
)
@pytest.mark.asyncio
async def test_check_pages_through_the_unscheduled_turns_and_hands_over_once(
    force_through, ranges, reads
):
    bus = _Bus({"A": 23})

    scheduled = await _familiar(bus).schedule_progress(
        "A", belong_to=_WORKSPACE, force_through=force_through
    )

    assert scheduled == ranges
    assert bus.enqueued == [("A", ranges)]
    assert bus.reads == reads


@pytest.mark.asyncio
async def test_check_starts_after_the_scheduled_position():
    bus = _Bus({"A": 23}, scheduled={"A": 10})

    scheduled = await _familiar(bus).schedule_progress(
        "A", belong_to=_WORKSPACE, force_through="latest"
    )

    assert scheduled == ((11, 15), (16, 20), (21, 23))
    assert bus.reads == [("A", 11, 23)]


@pytest.mark.parametrize(
    ("now", "tail"), [(1823.0, None), (1824.0, (21, 23))], ids=["equal", "longer"]
)
@pytest.mark.asyncio
async def test_tail_is_judged_by_the_time_observed_before_the_overview(now, tail):
    bus = _Bus({"A": 23})
    clock = _Clock(now)
    familiar = _familiar(bus, clock)
    # 查询概况本身花了很久：之后的时刻不能算进停顿。
    bus.on_overview.append(lambda: setattr(clock, "now", now + 10_000))

    scheduled = await familiar.schedule_progress("A", belong_to=_WORKSPACE)

    assert scheduled == _NATURAL + ((tail,) if tail else ())


@pytest.mark.parametrize(
    ("turns", "scheduled", "force_through"),
    [(0, 0, None), (0, 0, "latest"), (23, 12, 10), (3, 0, None)],
    ids=["empty-topic", "empty-topic-latest", "cutoff-already-scheduled", "no-trigger"],
)
@pytest.mark.asyncio
async def test_nothing_new_hands_over_nothing(turns, scheduled, force_through):
    bus = _Bus({"A": turns}, scheduled={"A": scheduled})

    result = await _familiar(bus).schedule_progress(
        "A", belong_to=_WORKSPACE, force_through=force_through
    )

    assert (result, bus.enqueued) == ((), [])


@pytest.mark.parametrize(
    ("topic", "scheduled", "force_through", "error"),
    [
        ("A", 0, 24, ValueError),
        ("missing", 0, None, ResourceNotFoundError),
        ("A", 30, None, TopicConflictError),
    ],
    ids=["cutoff-beyond-the-end", "missing-topic", "scheduled-beyond-the-end"],
)
@pytest.mark.asyncio
async def test_requests_that_cannot_be_planned_hand_over_nothing(
    topic, scheduled, force_through, error
):
    bus = _Bus({"A": 23}, scheduled={topic: scheduled})

    with pytest.raises(error):
        await _familiar(bus).schedule_progress(
            topic, belong_to=_WORKSPACE, force_through=force_through
        )

    assert (bus.reads, bus.enqueued) == ([], [])


@pytest.mark.parametrize("force_through", ["soon", 0])
@pytest.mark.asyncio
async def test_invalid_cutoff_is_rejected_before_asking_anyone(force_through):
    bus = _Bus({"A": 23})

    with pytest.raises(ValueError):
        await _familiar(bus).schedule_progress(
            "A", belong_to=_WORKSPACE, force_through=force_through
        )

    assert bus.log == []


@pytest.mark.asyncio
async def test_short_term_rejection_is_reported_without_reading_the_topic():
    rejection = ResourceUnavailableError(
        details={"resource": "short_term", "reason": "short_term_disabled"}
    )
    bus = _Bus({"A": 23}, rejected=rejection)

    with pytest.raises(ResourceUnavailableError) as raised:
        await _familiar(bus).schedule_progress("A", belong_to=_WORKSPACE)

    assert raised.value is rejection
    assert bus.reads == []


# ========== 同题依次检查、失败与关闭 ==========


@pytest.mark.asyncio
async def test_checks_on_one_topic_take_turns_while_other_topics_go_ahead():
    bus = _Bus({"A": 23, "B": 5}, hold=("A",))
    familiar = _familiar(bus)

    natural = asyncio.create_task(familiar.schedule_progress("A", belong_to=_WORKSPACE))
    await asyncio.wait_for(bus.reading["A"].wait(), timeout=5)
    forced = asyncio.create_task(
        familiar.schedule_progress("A", belong_to=_WORKSPACE, force_through="latest")
    )
    other = await familiar.schedule_progress("B", belong_to=_WORKSPACE)
    asked_while_a_reads = [entry for entry in bus.log if entry[0] == "scheduled"]
    bus.release["A"].set()

    assert (await natural, await forced, other) == (_NATURAL, ((21, 23),), ((1, 5),))
    assert asked_while_a_reads == [("scheduled", "A"), ("scheduled", "B")]
    assert bus.enqueued == [("B", ((1, 5),)), ("A", _NATURAL), ("A", ((21, 23),))]


@pytest.mark.asyncio
async def test_failed_or_cancelled_check_hands_over_nothing():
    failing = _Bus({"A": 23}, fail=("A",))
    with pytest.raises(ResourceUnavailableError):
        await _familiar(failing).schedule_progress("A", belong_to=_WORKSPACE)

    held = _Bus({"A": 23}, hold=("A",))
    checking = asyncio.create_task(_familiar(held).schedule_progress("A", belong_to=_WORKSPACE))
    await asyncio.wait_for(held.reading["A"].wait(), timeout=5)
    checking.cancel()
    with pytest.raises(asyncio.CancelledError):
        await checking

    assert (failing.enqueued, held.enqueued) == ([], [])


@pytest.mark.asyncio
async def test_closing_cancels_waiting_and_reading_checks_and_rejects_new_ones():
    bus = _Bus({"A": 23}, hold=("A",))
    familiar = _familiar(bus)
    reading = asyncio.create_task(familiar.schedule_progress("A", belong_to=_WORKSPACE))
    await asyncio.wait_for(bus.reading["A"].wait(), timeout=5)
    waiting = asyncio.create_task(familiar.schedule_progress("A", belong_to=_WORKSPACE))
    await asyncio.sleep(0)

    await asyncio.wait_for(familiar.close(), timeout=5)

    for check in (reading, waiting):
        with pytest.raises(asyncio.CancelledError):
            await check
    with pytest.raises(ResourceUnavailableError) as rejected:
        await familiar.schedule_progress("A", belong_to=_WORKSPACE)
    assert rejected.value.details == {"resource": "perception", "reason": "shutting_down"}
    assert bus.enqueued == []
