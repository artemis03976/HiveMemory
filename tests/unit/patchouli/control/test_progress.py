"""ProgressGenerationController：整批接纳与在途去重，逐项写作的轮转、重试间隔与暂停，已安排位置，
停止与重新启动。

使用真实的局部总线与工作队列；写作与已写位置的处理者是按测试给定结局作答的替身，队列的时钟由测试推进。
"""

from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio

from hivememory.components.bus.async_bus import AsyncSystemBus
from hivememory.components.work_queue import WorkQueueClosedError
from hivememory.core.errors import (
    ModelContextWindowExceededError,
    ModelProviderError,
    StorageReadError,
    StorageWriteError,
)
from hivememory.core.models import WorkspaceIdentity
from hivememory.memory_library.short_term.models import ProgressEntry
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes as R
from hivememory.patchouli.contracts.progress_tasks import ProgressTask
from hivememory.patchouli.control.progress import ProgressGenerationController
from hivememory.utils.json_parser import JSONParseError
from tests.helpers.workspace import make_workspace_identity

pytestmark = pytest.mark.asyncio

HERE = make_workspace_identity()


class _Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


def _task(topic_id: str, first: int, last: int | None = None) -> ProgressTask:
    return ProgressTask(
        belong_to=HERE, topic_id=topic_id, first_position=first, last_position=last or first
    )


class _Written:
    """进展库已写位置的替身：按 ``positions`` 作答，没有给出的话题为 0；记下每次查询的话题。"""

    def __init__(self) -> None:
        self.positions: dict[str, int] = {}
        self.requests: list[tuple[str, ...]] = []

    async def last_positions(
        self, *, belong_to: WorkspaceIdentity, topic_ids: tuple[str, ...]
    ) -> dict[str, int]:
        assert belong_to == HERE
        self.requests.append(topic_ids)
        return {topic_id: self.positions.get(topic_id, 0) for topic_id in topic_ids}


class _Writer:
    """写作的替身：记下每次请求的话题与首位；按 ``script`` 给的结局逐次作答，没有给出时直接写成。

    结局是异常时抛出，是 ``asyncio.Event`` 时等它放行之后写成；``release`` 放行全部，测试中途失败时
    停止不会一直等着停住的一项。
    """

    def __init__(self) -> None:
        self.requests: list[tuple[str, int]] = []
        self._outcomes: defaultdict[tuple[str, int], deque] = defaultdict(deque)
        self._gates: list[asyncio.Event] = []

    def script(
        self, topic_id: str, position: int, *outcomes: BaseException | asyncio.Event
    ) -> None:
        self._outcomes[(topic_id, position)].extend(outcomes)
        self._gates.extend(item for item in outcomes if isinstance(item, asyncio.Event))

    def release(self) -> None:
        for gate in self._gates:
            gate.set()

    def of(self, topic_id: str) -> list[int]:
        return [position for topic, position in self.requests if topic == topic_id]

    async def write(self, *, task: ProgressTask) -> ProgressEntry:
        self.requests.append((task.topic_id, task.first_position))
        outcomes = self._outcomes[(task.topic_id, task.first_position)]
        outcome = outcomes.popleft() if outcomes else None
        if isinstance(outcome, BaseException):
            raise outcome
        if isinstance(outcome, asyncio.Event):
            await outcome.wait()
        return ProgressEntry(
            topic_id=task.topic_id,
            entry_number=task.first_position,
            text="进展",
            written_at=0.0,
            first_position=task.first_position,
            last_position=task.last_position,
            from_interaction_id="from",
            to_interaction_id="to",
            to_event_seq=0,
        )


@pytest.fixture
def clock() -> _Clock:
    return _Clock()


@pytest.fixture
def writer() -> _Writer:
    return _Writer()


@pytest.fixture
def written() -> _Written:
    return _Written()


@pytest.fixture
def bus(writer, written) -> AsyncSystemBus:
    bus = AsyncSystemBus()
    bus.register(R.SHORT_TERM_WRITE_PROGRESS, writer.write)
    bus.register(R.SHORT_TERM_LAST_POSITIONS, written.last_positions)
    return bus


@pytest_asyncio.fixture
async def controller(bus, clock, writer) -> AsyncIterator[ProgressGenerationController]:
    controller = ProgressGenerationController(bus=bus, clock=clock)
    controller.start()
    yield controller
    writer.release()
    await controller.stop()


async def _idle() -> None:
    """让消费者做完眼下能做的事：处理链只有内存操作，没有真实的等待。"""
    for _ in range(50):
        await asyncio.sleep(0)


async def _advance(controller: ProgressGenerationController, clock: _Clock, now: float) -> None:
    """把队列的时钟推进到 ``now``，再交来另一个话题的一项唤醒消费者。"""
    clock.now = now
    assert await controller.accept(tasks=(_task(f"wake-{now}", 1),))
    await _idle()


async def test_a_topic_takes_one_batch_at_a_time(controller, writer):
    """同一话题已有一批没有移除时整组不接纳，另一个话题照常接纳；写完之后同一话题又能接纳。"""
    gate = asyncio.Event()
    writer.script("A", 1, gate)

    assert await controller.accept(tasks=(_task("A", 1), _task("A", 2)))
    await _idle()
    assert not await controller.accept(tasks=(_task("A", 1), _task("A", 2), _task("A", 3)))
    assert await controller.accept(tasks=(_task("B", 1),))
    gate.set()
    await _idle()
    assert await controller.accept(tasks=(_task("A", 3),))
    await _idle()

    assert writer.of("A") == [1, 2, 3]
    assert writer.of("B") == [1]


async def test_a_failing_topic_waits_without_holding_up_others(controller, writer, clock):
    """话题 A 的首项暂时失败时 B 照常写，A 的第二项不越过首项；到了重试时刻首项重新写成，第二项才开始。"""
    writer.script("A", 1, ModelProviderError("busy"))
    gate = asyncio.Event()
    writer.script("B", 1, gate)

    assert await controller.accept(tasks=(_task("A", 1), _task("A", 2)))
    assert await controller.accept(tasks=(_task("B", 1),))
    await _idle()
    assert writer.requests == [("A", 1), ("B", 1)]

    clock.now = 30
    gate.set()
    await _idle()

    assert writer.requests == [("A", 1), ("B", 1), ("A", 1), ("A", 2)]


async def test_a_transient_failure_is_retried_after_30_then_300_seconds_then_held(
    controller, writer, clock
):
    writer.script("A", 1, *(ModelProviderError("busy") for _ in range(3)))
    assert await controller.accept(tasks=(_task("A", 1), _task("A", 2)))
    await _idle()

    attempts = []
    for now in (29.9, 30, 329.9, 330, 10_000):
        await _advance(controller, clock, now)
        attempts.append(len(writer.of("A")))

    assert attempts == [1, 2, 2, 3, 3]
    assert writer.of("A") == [1, 1, 1]
    assert not await controller.accept(tasks=(_task("A", 1),))


@pytest.mark.parametrize(
    ("failure", "attempts"),
    [
        pytest.param(TimeoutError(), 3, id="timeout"),
        pytest.param(ModelProviderError("busy"), 3, id="provider"),
        pytest.param(JSONParseError("bad reply"), 3, id="bad-reply"),
        pytest.param(StorageReadError(), 3, id="storage-read"),
        pytest.param(ModelContextWindowExceededError("too long"), 1, id="context-window"),
        pytest.param(StorageWriteError(), 1, id="write-unconfirmed"),
        pytest.param(asyncio.CancelledError(), 1, id="dependency-cancelled"),
    ],
)
async def test_each_failure_is_retried_or_holds_its_topic(
    controller, writer, clock, failure, attempts
):
    """写入之前的暂时失败重试两次，超窗、写入结果不明与写作被单独取消都只试一次；最终都暂停这个
    话题到停止为止，后项不越过它，新的一批也不追加，其他话题照常写。"""
    writer.script("A", 1, *(failure for _ in range(3)))
    assert await controller.accept(tasks=(_task("A", 1), _task("A", 2)))
    await _idle()

    for now in (30, 330, 10_000):
        await _advance(controller, clock, now)

    assert writer.of("A") == [1] * attempts
    assert not await controller.accept(tasks=(_task("A", 3),))
    assert [topic for topic, _ in writer.requests if topic != "A"] == [
        "wake-30",
        "wake-330",
        "wake-10000",
    ]


async def test_failure_logs_keep_diagnostics_without_exception_contents(controller, writer, caplog):
    """意外错误保留出错位置，领域错误保留错误码，异常正文、底层原因和原始回复都不进入日志。"""
    unexpected = RuntimeError("private-message")
    unexpected.__cause__ = ValueError("private-cause")
    writer.script("A", 1, unexpected)
    writer.script("B", 1, StorageWriteError("private-write", details={"text": "private-entry"}))
    writer.script("C", 1, JSONParseError("private-parse", raw_output="private-reply"))

    for topic in ("A", "B", "C"):
        assert await controller.accept(tasks=(_task(topic, 1),))
    await _idle()

    assert "error_class=RuntimeError" in caplog.text
    assert "test_progress.py" in caplog.text
    assert "error_code=storage.write_failed" in caplog.text
    assert "error_class=JSONParseError" in caplog.text
    assert "private-" not in caplog.text


async def test_scheduled_positions_take_the_queue_tail_before_the_written_progress(
    controller, writer, written
):
    """有任务的话题取最后一项的末轮，暂停、领取中与等待的都算；没有任务的话题合查一次已写位置，
    还没有进展的为 0；全部都有任务时不查已写位置。"""
    written.positions = {"A": 8, "B": 5}
    writer.script("C", 1, ModelContextWindowExceededError("too long"))
    writer.script("A", 9, asyncio.Event())
    assert await controller.accept(tasks=(_task("C", 1),))
    await _idle()
    assert await controller.accept(tasks=(_task("A", 9, 10), _task("A", 11, 13)))
    await _idle()
    # C 暂停在第 1 轮，A 的首项停在写作中，第二项在等它。
    assert writer.requests == [("C", 1), ("A", 9)]

    scheduled = await controller.scheduled_until(belong_to=HERE, topic_ids=("A", "B", "C", "D"))
    both_queued = await controller.scheduled_until(belong_to=HERE, topic_ids=("A", "C"))

    assert scheduled == {"A": 13, "B": 5, "C": 1, "D": 0}
    assert both_queued == {"A": 13, "C": 1}
    assert written.requests == [("B", "D")]


async def test_scheduled_positions_are_the_written_ones_outside_a_run(bus, clock, writer, written):
    """启动之前与停止之后队里没有任务；运行中暂停的任务随停止丢弃，已安排回到已写的位置。"""
    controller = ProgressGenerationController(bus=bus, clock=clock)
    written.positions = {"A": 3}
    before = await controller.scheduled_until(belong_to=HERE, topic_ids=("A",))

    controller.start()
    writer.script("A", 4, ModelContextWindowExceededError("too long"))
    assert await controller.accept(tasks=(_task("A", 4, 6),))
    await _idle()
    held = await controller.scheduled_until(belong_to=HERE, topic_ids=("A",))
    await controller.stop()
    after = await controller.scheduled_until(belong_to=HERE, topic_ids=("A",))

    assert (before, held, after) == ({"A": 3}, {"A": 6}, {"A": 3})


async def test_stopping_finishes_the_taken_task_and_drops_the_rest(controller, writer):
    """停止时立即拒绝接纳；已领取的一项写完才退出，暂停与延迟的任务不挡住退出，没有领取的不再写。"""
    writer.script("A", 1, ModelContextWindowExceededError("too long"))
    writer.script("B", 1, ModelProviderError("busy"))
    gate = asyncio.Event()
    writer.script("C", 1, gate)
    for topic_id in ("A", "B", "C"):
        assert await controller.accept(tasks=(_task(topic_id, 1), _task(topic_id, 2)))
    await _idle()
    assert writer.requests == [("A", 1), ("B", 1), ("C", 1)]

    stopping = asyncio.create_task(controller.stop())
    await _idle()
    assert not stopping.done()
    with pytest.raises(WorkQueueClosedError):
        await controller.accept(tasks=(_task("D", 1),))

    gate.set()
    await asyncio.wait_for(stopping, 1)
    assert writer.requests == [("A", 1), ("B", 1), ("C", 1)]


async def test_a_new_run_starts_from_an_empty_queue(controller, writer):
    """暂停只属于一次运行：停止之后重新启动，同一话题可以再次接纳并写作。"""
    writer.script("A", 1, ModelContextWindowExceededError("too long"))
    assert await controller.accept(tasks=(_task("A", 1),))
    await _idle()
    assert not await controller.accept(tasks=(_task("A", 1),))

    await controller.stop()
    controller.start()
    assert await controller.accept(tasks=(_task("A", 1),))
    await _idle()

    assert writer.of("A") == [1, 1]


async def test_a_cancelled_consumer_keeps_its_task_and_accepts_nothing_more(bus, clock, writer):
    """消费者自己被取消时传播取消，正在写的一项不算写完；之后的接纳以队列关闭拒绝，不再有人写。"""
    controller = ProgressGenerationController(bus=bus, clock=clock)
    before = asyncio.all_tasks()
    controller.start()
    (consumer,) = asyncio.all_tasks() - before
    writer.script("A", 1, asyncio.Event())
    assert await controller.accept(tasks=(_task("A", 1), _task("A", 2)))
    await _idle()

    consumer.cancel()
    await asyncio.gather(consumer, return_exceptions=True)

    assert consumer.cancelled()
    with pytest.raises(WorkQueueClosedError):
        await controller.accept(tasks=(_task("B", 1),))
    assert writer.requests == [("A", 1)]


async def test_nothing_is_accepted_before_the_first_start(writer):
    controller = ProgressGenerationController(bus=AsyncSystemBus())

    with pytest.raises(WorkQueueClosedError):
        await controller.accept(tasks=(_task("A", 1),))
    await controller.stop()
