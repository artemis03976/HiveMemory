"""PerceptionFamiliar 的单元测试：检查一个 Workspace 中的几个话题，交回不再需要检查的话题。

被测对象：感知使魔与真实的感知引擎，经真实的局部总线请求；话题系统与短期记忆是挂在总线上的替身，
按预置的已安排位置与逐轮计量作答，并记下交来的批。阈值为停顿 1,800 秒、积量 1,000。
保护的契约：
- 已安排位置等于末轮时不取计量、不提交，话题不再需要检查；超过末轮时不取计量、不提交，留待下次；
- 只取已安排位置之后到末轮的计量；划出的各段按位置排成一批提交，覆盖到末轮时不再需要检查，还有余段或
  没有划出范围时留待下次；
- 这个话题已经暂停接纳时不再需要检查；被其他原因拒绝时留待下次；
- 一个话题取计量失败不影响其他话题；取不到已安排位置时这次一个话题都不检查。
"""

from __future__ import annotations

from typing import Any

import pytest

from hivememory.config.patchouli import MemoryPerceptionConfig, PerceptionEngineConfig
from hivememory.core.errors import ResourceUnavailableError, StorageReadError, TopicConflictError
from hivememory.core.models import InteractionMeasure, ProgressTask, WorkspaceIdentity
from hivememory.engines.perception import MemoryPerceptionEngine
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.runtime.bus import PatchouliBus
from hivememory.patchouli.services.perception import PerceptionFamiliar
from tests.helpers.workspace import make_workspace_identity

_WORKSPACE = make_workspace_identity(owner_user_id="u1", workspace_id="ws_a")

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


def _familiar(collaborators: _Collaborators) -> PerceptionFamiliar:
    return PerceptionFamiliar(
        bus=collaborators.bus,
        engine=MemoryPerceptionEngine(PerceptionEngineConfig()),
        perception=MemoryPerceptionConfig(
            progress_record_after_seconds=1800, progress_record_after_tokens=1000
        ),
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
