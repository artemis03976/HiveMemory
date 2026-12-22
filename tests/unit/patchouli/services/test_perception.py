"""PerceptionFamiliar 的单元测试：检查一个 Workspace 中的几个话题，以及按库发现新增交互的周期检查。

被测对象：感知使魔与真实的感知引擎，经真实的局部总线请求；话题系统与短期记忆是挂在总线上的替身，
按预置的话题库、已安排位置与逐轮计量作答，并记下收到的查询与交来的批。周期检查在检查过程中被取消的
用例接上真实的短期使魔、短期运行时与临时目录中的短期库（不启动消费者）。阈值为停顿 1,800 秒、积量 1,000。
保护的契约：
- 已安排位置等于末轮时不取计量、不提交，话题不再需要检查；超过末轮时不取计量、不提交，留待下次；
- 只取已安排位置之后到末轮的计量；划出的各段按位置排成一批提交，覆盖到末轮时不再需要检查，还有余段或
  没有划出范围时留待下次；
- 这个话题已经暂停接纳时不再需要检查；被其他原因拒绝时留待下次；
- 一个话题取计量失败不影响其他话题；取不到已安排位置时这次一个话题都不检查；
- 周期检查第一次取一个库的全部概况，之后从上次读取的末端接续；空话题不登记；
- 没有新增交互时仍复查还在等停顿的话题，观察时刻推移到停够时提交这一段，之后不再检查它；
- 取不到话题库清单或一个库的新增交互时保留游标与候选，下次从原来的游标接续；一个库失败不影响其他库；
- 暂停的话题移出候选，收到新的交互后重新登记；
- 检查在取已安排位置、取计量或提交接纳时被取消，短期记忆一项都没有登记，下次检查整批提交一次。
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import Mock

import pytest

from hivememory.config.patchouli import MemoryPerceptionConfig, PerceptionEngineConfig
from hivememory.core.errors import ResourceUnavailableError, StorageReadError, TopicConflictError
from hivememory.core.models import (
    InteractionMeasure,
    ProgressTask,
    Topic,
    TopicOverview,
    WorkspaceIdentity,
)
from hivememory.engines.perception import MemoryPerceptionEngine
from hivememory.memory_library.short_term import ShortTermMemoryStore, SQLiteShortTermStorage
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.runtime.bus import PatchouliBus
from hivememory.patchouli.services.perception import PerceptionFamiliar
from hivememory.patchouli.services.short_term import ShortTermFamiliar
from hivememory.patchouli.short_term.runtime import ShortTermRuntime
from tests.helpers.topics import FakeClock
from tests.helpers.workspace import make_workspace_identity

_WORKSPACE = make_workspace_identity(owner_user_id="u1", workspace_id="ws_a")
_OTHER = make_workspace_identity(owner_user_id="u1", workspace_id="ws_b")

# 第 1、2 轮各 600，第 3、4 轮各 10，相邻两轮隔一分钟：第 1～2 轮积到 1,200 止住，第 3～4 轮等停顿。
_TIMELINE = (
    InteractionMeasure(1, 0.0, 600),
    InteractionMeasure(2, 60.0, 600),
    InteractionMeasure(3, 120.0, 10),
    InteractionMeasure(4, 180.0, 10),
)
_JUST_RECEIVED = 180.0
_LONG_AFTER = 180.0 + 3600


class _Collaborators:
    """挂在局部总线上的话题系统与短期记忆替身。"""

    def __init__(
        self,
        scheduled: dict[str, int] | Exception,
        *,
        unreadable: frozenset[str] = frozenset(),
        rejection: Exception | None = None,
    ) -> None:
        self.bus = PatchouliBus()
        self.reads: list[tuple[str, int, int]] = []
        self.batches: list[tuple[tuple[int, int], ...]] = []
        self._scheduled = scheduled
        self._unreadable = unreadable
        self._rejection = rejection
        self.bus.register(PatchouliLocalRoutes.SHORT_TERM_GET_SCHEDULED_UNTIL, self.scheduled)
        self.bus.register(PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS, self.read)
        self.bus.register(PatchouliLocalRoutes.SHORT_TERM_SUBMIT_PROGRESS_TASKS, self.submit)

    async def scheduled(
        self, topic_ids: tuple[str, ...], *, belong_to: WorkspaceIdentity
    ) -> dict[str, int]:
        if isinstance(self._scheduled, Exception):
            raise self._scheduled
        return {topic_id: self._scheduled[topic_id] for topic_id in topic_ids}

    async def read(
        self, ranges: tuple[tuple[str, int, int], ...], *, belong_to: WorkspaceIdentity, view: str
    ) -> Any:
        assert view == "measure"
        (requested,) = ranges
        self.reads.append(requested)
        topic_id, first, last = requested
        if topic_id in self._unreadable:
            raise StorageReadError(details={"stage": "read"})
        return tuple(m for m in _TIMELINE if first <= m.position <= last)

    async def submit(self, tasks: tuple[ProgressTask, ...]) -> None:
        if self._rejection is not None:
            raise self._rejection
        self.batches.append(tuple((t.first_position, t.last_position) for t in tasks))


def _familiar(collaborators, clock=None) -> PerceptionFamiliar:
    return PerceptionFamiliar(
        bus=collaborators.bus,
        engine=MemoryPerceptionEngine(PerceptionEngineConfig()),
        perception=MemoryPerceptionConfig(
            progress_record_after_seconds=1800, progress_record_after_tokens=1000
        ),
        clock=clock or FakeClock(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scheduled", "observed_at", "rejection", "done", "reads", "batches"),
    [
        (4, _LONG_AFTER, None, True, [], []),
        (5, _LONG_AFTER, None, False, [], []),
        (0, _LONG_AFTER, None, True, [("A", 1, 4)], [((1, 2), (3, 4))]),
        (0, _JUST_RECEIVED, None, False, [("A", 1, 4)], [((1, 2),)]),
        (2, _JUST_RECEIVED, None, False, [("A", 3, 4)], []),
        (
            0,
            _LONG_AFTER,
            ResourceUnavailableError(
                details={"resource": "short_term", "reason": "progress_paused"}
            ),
            True,
            [("A", 1, 4)],
            [],
        ),
        (
            0,
            _LONG_AFTER,
            TopicConflictError(details={"reason": "progress_not_contiguous"}),
            False,
            [("A", 1, 4)],
            [],
        ),
    ],
    ids=[
        "already-scheduled",
        "scheduled-beyond-the-timeline",
        "covered-to-the-end",
        "tail-still-waiting",
        "nothing-closed",
        "paused-topic",
        "rejected-batch",
    ],
)
async def test_a_topic_is_checked_from_its_scheduled_position(
    scheduled, observed_at, rejection, done, reads, batches
):
    collaborators = _Collaborators({"A": scheduled}, rejection=rejection)

    finished = await _familiar(collaborators).check_topics(
        _WORKSPACE, {"A": 4}, observed_at=observed_at
    )

    assert finished == (frozenset({"A"}) if done else frozenset())
    assert collaborators.reads == reads
    assert collaborators.batches == batches


@pytest.mark.asyncio
async def test_a_topic_whose_measures_cannot_be_read_does_not_stop_the_others():
    collaborators = _Collaborators({"A": 0, "B": 0}, unreadable=frozenset({"A"}))

    finished = await _familiar(collaborators).check_topics(
        _WORKSPACE, {"A": 4, "B": 4}, observed_at=_LONG_AFTER
    )

    assert finished == frozenset({"B"})
    assert collaborators.batches == [((1, 2), (3, 4))]


@pytest.mark.asyncio
async def test_without_scheduled_positions_no_topic_is_checked():
    collaborators = _Collaborators(
        ResourceUnavailableError(details={"resource": "short_term", "reason": "shutting_down"})
    )

    finished = await _familiar(collaborators).check_topics(
        _WORKSPACE, {"A": 4}, observed_at=_LONG_AFTER
    )

    assert finished == frozenset()
    assert collaborators.reads == []


# ========== 周期检查 ==========


class _Library:
    """话题库与短期记忆的替身：各库按追加顺序记着交互，交来的整批推进已安排位置，暂停的话题拒绝接纳。"""

    def __init__(self) -> None:
        self.bus = PatchouliBus()
        self.turns: dict[WorkspaceIdentity, list[tuple[str, str, InteractionMeasure]]] = {}
        self.empty_topics: dict[WorkspaceIdentity, list[str]] = {}
        self.scheduled: dict[tuple[WorkspaceIdentity, str], int] = {}
        self.queries: list[tuple[str, str | None]] = []
        self.reads: list[tuple[str, int, int]] = []
        self.batches: list[tuple[str, tuple[tuple[int, int], ...]]] = []
        self.unreachable: set[WorkspaceIdentity | str] = set()
        self.paused: set[str] = set()
        self.bus.register(PatchouliLocalRoutes.TOPIC_LIST_WORKSPACES, self.workspaces)
        self.bus.register(PatchouliLocalRoutes.TOPIC_LIST_OVERVIEWS, self.overviews)
        self.bus.register(PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS, self.read)
        self.bus.register(PatchouliLocalRoutes.SHORT_TERM_GET_SCHEDULED_UNTIL, self.scheduled_until)
        self.bus.register(PatchouliLocalRoutes.SHORT_TERM_SUBMIT_PROGRESS_TASKS, self.submit)

    def append(self, workspace, topic_id: str, received_at: float, tokens: int = 10) -> None:
        turns = self.turns.setdefault(workspace, [])
        position = sum(1 for _, topic, _ in turns if topic == topic_id) + 1
        measure = InteractionMeasure(position, received_at, tokens)
        turns.append((f"{topic_id}-{position}", topic_id, measure))

    async def workspaces(self) -> tuple[WorkspaceIdentity, ...]:
        if "workspaces" in self.unreachable:
            raise StorageReadError(details={"stage": "read"})
        return tuple(self.turns)

    async def overviews(
        self, selection, *, belong_to, topic_ids=None, after_interaction_id=None
    ) -> tuple[tuple[TopicOverview, ...], str | None]:
        self.queries.append((selection, after_interaction_id))
        if belong_to in self.unreachable:
            raise StorageReadError(details={"stage": "read"})
        turns = self.turns[belong_to]
        ids = [interaction_id for interaction_id, _, _ in turns]
        start = 0 if after_interaction_id is None else ids.index(after_interaction_id) + 1
        listed = [topic for _, topic, _ in turns[start:]]
        if selection == "all":
            listed = [*self.empty_topics.get(belong_to, []), *listed]
        overviews = tuple(
            TopicOverview(
                topic=Topic.create(topic, belong_to, created_at=0.0, initial_request=""),
                interaction_count=sum(1 for _, t, _ in turns if t == topic),
                last_received_at=None,
                named=False,
            )
            for topic in dict.fromkeys(listed)
        )
        return overviews, (ids[-1] if ids else None)

    async def read(self, ranges, *, belong_to, view) -> Any:
        (requested,) = ranges
        self.reads.append(requested)
        topic_id, first, last = requested
        return tuple(
            m
            for _, topic, m in self.turns[belong_to]
            if topic == topic_id and first <= m.position <= last
        )

    async def scheduled_until(self, topic_ids, *, belong_to) -> dict[str, int]:
        return {topic: self.scheduled.get((belong_to, topic), 0) for topic in topic_ids}

    async def submit(self, tasks: tuple[ProgressTask, ...]) -> None:
        topic_id = tasks[0].topic_id
        if topic_id in self.paused:
            raise ResourceUnavailableError(
                details={"resource": "short_term", "reason": "progress_paused"}
            )
        self.batches.append((topic_id, tuple((t.first_position, t.last_position) for t in tasks)))
        self.scheduled[(tasks[0].belong_to, topic_id)] = tasks[-1].last_position


@pytest.mark.asyncio
async def test_the_first_scan_reads_the_whole_library_and_later_scans_continue_from_its_end():
    library, clock = _Library(), FakeClock()
    for at in (0.0, 60.0, 120.0, 180.0):
        library.append(_WORKSPACE, "A", at)
    library.empty_topics[_WORKSPACE] = ["E"]
    familiar = _familiar(library, clock)

    clock.now = 4000.0
    first = await familiar.scan()
    library.append(_WORKSPACE, "B", 5000.0)
    library.append(_WORKSPACE, "B", 5060.0)
    clock.now = 9000.0
    second = await familiar.scan()

    assert (first, second) == (["A"], ["B"])
    assert library.queries == [("all", None), ("changed", "A-4")]
    assert library.batches == [("A", ((1, 4),)), ("B", ((1, 2),))]


@pytest.mark.asyncio
async def test_a_waiting_tail_is_checked_again_without_new_turns_until_it_closes():
    library, clock = _Library(), FakeClock()
    library.append(_WORKSPACE, "A", 0.0)
    library.append(_WORKSPACE, "A", 60.0)
    familiar = _familiar(library, clock)

    clock.now = 100.0
    waiting = await familiar.scan()
    clock.now = 2000.0
    closed = await familiar.scan()
    clock.now = 5000.0
    after = await familiar.scan()

    assert (waiting, closed, after) == ([], ["A"], [])
    assert library.reads == [("A", 1, 2), ("A", 1, 2)]
    assert library.batches == [("A", ((1, 2),))]


@pytest.mark.asyncio
async def test_failed_queries_keep_the_cursor_and_the_candidates():
    library, clock = _Library(), FakeClock()
    library.append(_WORKSPACE, "A", 0.0)
    library.append(_WORKSPACE, "A", 60.0)
    familiar = _familiar(library, clock)

    library.unreachable = {"workspaces"}
    nothing = await familiar.scan()
    library.unreachable = set()
    clock.now = 100.0
    await familiar.scan()
    library.append(_WORKSPACE, "A", 200.0)
    library.unreachable = {_WORKSPACE}
    clock.now = 300.0
    skipped = await familiar.scan()
    library.unreachable = set()
    clock.now = 2500.0
    resumed = await familiar.scan()

    assert (nothing, skipped, resumed) == ([], [], ["A"])
    assert library.queries == [("all", None), ("changed", "A-2"), ("changed", "A-2")]
    assert library.reads == [("A", 1, 2), ("A", 1, 3)]


@pytest.mark.asyncio
async def test_one_unreachable_library_does_not_stop_the_others():
    library, clock = _Library(), FakeClock()
    library.append(_OTHER, "B", 0.0)
    library.append(_WORKSPACE, "A", 0.0)
    library.unreachable = {_OTHER}
    clock.now = 4000.0

    settled = await _familiar(library, clock).scan()

    assert settled == ["A"]
    assert library.batches == [("A", ((1, 1),))]


@pytest.mark.asyncio
async def test_a_paused_topic_leaves_the_candidates_until_new_turns_arrive():
    library, clock = _Library(), FakeClock()
    library.append(_WORKSPACE, "A", 0.0)
    library.paused = {"A"}
    familiar = _familiar(library, clock)

    clock.now = 4000.0
    removed = await familiar.scan()
    clock.now = 5000.0
    await familiar.scan()
    library.append(_WORKSPACE, "A", 6000.0)
    clock.now = 9000.0
    await familiar.scan()

    assert removed == ["A"]
    assert library.reads == [("A", 1, 1), ("A", 1, 2)]


class _GatedStore(SQLiteShortTermStorage):
    """第 ``gate`` 次批量查末轮时停在 ``release`` 之前，进入时设 ``held``。"""

    def __init__(self, path, gate: int | None) -> None:
        super().__init__(path)
        self.gate = gate
        self.calls = 0
        self.held = asyncio.Event()
        self.release = asyncio.Event()

    async def last_positions(self, belong_to, topic_ids):
        self.calls += 1
        if self.calls == self.gate:
            self.held.set()
            await self.release.wait()
        return await super().last_positions(belong_to, topic_ids)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("store_gate", "gate_reads"),
    [(1, False), (None, True), (2, False)],
    ids=["reading-the-scheduled-position", "reading-the-measures", "accepting-the-batch"],
)
async def test_a_scan_cancelled_mid_check_leaves_no_half_batch(tmp_path, store_gate, gate_reads):
    """A 的第 1、2 轮各 600、第 3、4 轮各 10，停够之后划出 (1,2) 与 (3,4) 两段。"""
    library, clock = _Library(), FakeClock()
    for at, tokens in ((0.0, 600), (60.0, 600), (120.0, 10), (180.0, 10)):
        library.append(_WORKSPACE, "A", at, tokens)
    storage = _GatedStore(tmp_path / "st.db", store_gate)
    store, runtime = ShortTermMemoryStore(storage), ShortTermRuntime()
    await store.open()
    # 写作者只为满足加工的前提：消费者没有启动，接纳的任务不会被写成。
    short_term = ShortTermFamiliar(
        store=store, runtime=runtime, topic_writer=Mock(), bus=library.bus
    )
    library.bus.register(
        PatchouliLocalRoutes.SHORT_TERM_GET_SCHEDULED_UNTIL, short_term.get_scheduled_until
    )
    library.bus.register(
        PatchouliLocalRoutes.SHORT_TERM_SUBMIT_PROGRESS_TASKS, short_term.submit_progress_tasks
    )
    read_held, read_release = asyncio.Event(), asyncio.Event()
    read = library.read

    async def gated_read(ranges, *, belong_to, view):
        if gate_reads and not read_release.is_set():
            read_held.set()
            await read_release.wait()
        return await read(ranges, belong_to=belong_to, view=view)

    library.bus.register(PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS, gated_read)
    familiar = _familiar(library, clock)
    clock.now = 4000.0
    try:
        scanning = asyncio.create_task(familiar.scan())
        await asyncio.wait_for((read_held if gate_reads else storage.held).wait(), timeout=5)
        scanning.cancel()
        with pytest.raises(asyncio.CancelledError):
            await scanning
        tail_after_cancel = runtime.scheduled_tail(_WORKSPACE, "A")
        storage.release.set()
        read_release.set()
        settled = await familiar.scan()
        tail = runtime.scheduled_tail(_WORKSPACE, "A")
    finally:
        await store.close()

    assert tail_after_cancel is None
    assert settled == ["A"]
    assert tail == 4
