"""短期运行时的单元测试：按话题排队的任务怎样轮转执行、失败怎样只停住一个话题、关闭时怎样收尾。

被测对象：``ShortTermRuntime``。轮转与失败用记录调用的写作方法驱动；关闭的收尾经 ``ShortTermFamiliar``
的写作驱动，短期库是临时目录中的真实 SQLite，提交与读库处按需加等待点；话题时间线与模型是边界外的替身。
保护的契约：
- 消费者只在库已打开、还没开始关闭时启动一次：库没打开、再启动一次或关闭之后启动都以 ``RuntimeError``
  拒绝，始终只有一个消费者在执行；
- 一个消费者一次执行一项：各话题按就绪先后轮转，每次取一个话题的首项，同一话题按接纳的先后依次写成；
- 可以再试的失败：第一次之后等 30 秒、第二次之后等 5 分钟再试，第三次失败后停止自动尝试；等待期间这个
  话题照常接纳新批次，后项始终不越过首项；新任务提前唤醒消费者，没到期的首项不提前执行；到期时消费者
  不靠新任务也会醒来再试；
- 不能再试的失败与意外的程序错误一次就停止自动尝试，写作中传出、却不是冲着消费者来的取消也一样；停止
  之后首项留下，队尾照样给出已安排位置，这个话题的新批次以 ``progress_paused`` 整批拒绝；其他话题照常
  执行，消费者不因此退出；
- 消费者不在关闭中却结束时记下错误日志，之后接纳与查询队尾都以 ``consumer_stopped`` 拒绝；
- 等待再试时关闭，不等到期；
- 关闭之后接纳与查询队尾都以 ``shutting_down`` 拒绝；
- 消费者正在读库时关闭：留在线程中的那次读取在可用的连接上完成，消费者随后退出，最后才关库；
- 等待模型时关闭，写作放弃，重开后缺口仍在；已经开始提交时关闭，提交照常完成，重开后从它之后接续。
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import threading
import time

import pytest

from hivememory.config.patchouli import GenerationTranscriptConfig
from hivememory.core.errors import ResourceUnavailableError
from hivememory.core.models import (
    ProgressEntry,
    ProgressTask,
    TopicInteraction,
    WorkspaceIdentity,
)
from hivememory.engines.perception import TopicWriter
from hivememory.memory_library.short_term import SQLiteShortTermStorage
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.services.short_term import ShortTermFamiliar
from hivememory.patchouli.short_term import runtime as runtime_module
from hivememory.patchouli.short_term.runtime import ProgressAttemptError, ShortTermRuntime
from tests.helpers.llm import DEFAULT_LLM_PARAMS, CallbackLLMService
from tests.helpers.sessions import make_interaction
from tests.helpers.topics import FakeClock
from tests.helpers.workspace import make_workspace_identity

_WORKSPACE = make_workspace_identity(owner_user_id="u1", workspace_id="ws_a")


class _Timeline:
    """话题时间线的替身：每个话题都有足够多的轮，第 p 轮的交互标识是 ``话题-p``。"""

    async def request(self, route, ranges, *, belong_to: WorkspaceIdentity, view: str):
        assert (route, view) == (PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS, "full")
        return tuple(
            TopicInteraction(
                topic_id=topic_id,
                position=position,
                received_at=float(position),
                interaction=make_interaction(f"{topic_id}-{position}", f"第 {position} 轮", "好"),
            )
            for topic_id, first, last in ranges
            for position in range(first, last + 1)
        )


class _Model:
    """写作者的模型：``hold`` 为真时第一次调用停在 ``release`` 之前，其余调用立即作答。"""

    def __init__(self, *, hold: bool = False) -> None:
        self.waiting = asyncio.Event()
        self.release = asyncio.Event()
        self._hold = hold

    async def complete(self, messages, params) -> str:
        if self._hold and not self.waiting.is_set():
            self.waiting.set()
            await self.release.wait()
        return '{"entry": "整理了这一段"}'


def _writer(model: _Model) -> TopicWriter:
    return TopicWriter(
        CallbackLLMService(complete=model.complete),
        DEFAULT_LLM_PARAMS,
        timeout_seconds=60,
        transcript_config=GenerationTranscriptConfig(),
    )


async def _started(storage, writer: TopicWriter) -> tuple[ShortTermRuntime, ShortTermFamiliar]:
    """开库并以写作使魔写成每一项。"""
    runtime = ShortTermRuntime(storage)
    await runtime.start()
    familiar = ShortTermFamiliar(runtime=runtime, topic_writer=writer, bus=_Timeline())
    runtime.serve(familiar.write_progress_entry)
    return runtime, familiar


def _task(topic_id: str, first: int, last: int, belong_to=_WORKSPACE) -> ProgressTask:
    return ProgressTask(
        belong_to=belong_to, topic_id=topic_id, first_position=first, last_position=last
    )


def _tasks(topic_id: str, count: int) -> list[ProgressTask]:
    """话题的前 ``count`` 项，每项一轮。"""
    return [_task(topic_id, position, position) for position in range(1, count + 1)]


async def _entries(path, belong_to=_WORKSPACE, topic_id="A") -> tuple[ProgressEntry, ...]:
    """重开短期库读回话题的进展。"""
    storage = SQLiteShortTermStorage(path)
    await storage.initialize()
    try:
        return await storage.list_entries(belong_to, topic_id)
    finally:
        await storage.close()


def _seed(through: int) -> ProgressEntry:
    """A 的第 1 条，覆盖第 1 轮到第 ``through`` 轮，依据与时间线替身一致。"""
    return ProgressEntry(
        topic_id="A",
        entry_number=1,
        text="开始评测",
        written_at=1.0,
        first_position=1,
        last_position=through,
        from_interaction_id="A-1",
        to_interaction_id=f"A-{through}",
        to_event_seq=1,
    )


class _Recorder:
    """记下消费者写成每一项的先后；``fail`` 中的项写作失败，写满 ``expected`` 项时置位 ``done``。"""

    def __init__(self, expected: int, fail: frozenset[tuple[str, int]] = frozenset()) -> None:
        self.order: list[tuple[str, int]] = []
        self.done = asyncio.Event()
        self._expected = expected
        self._fail = fail

    async def write(self, task: ProgressTask) -> None:
        self.order.append((task.topic_id, task.first_position))
        if len(self.order) == self._expected:
            self.done.set()
        if (task.topic_id, task.first_position) in self._fail:
            raise TimeoutError


@pytest.mark.asyncio
async def test_the_consumer_starts_once_and_only_on_an_open_store(tmp_path):
    runtime = ShortTermRuntime(SQLiteShortTermStorage(tmp_path / "st.db"))
    recorder, second = _Recorder(expected=1), _Recorder(expected=1)
    with pytest.raises(RuntimeError):
        runtime.serve(recorder.write)
    await runtime.start()
    runtime.serve(recorder.write)
    with pytest.raises(RuntimeError):
        runtime.serve(second.write)
    runtime.accept([_task("A", 1, 1)])
    await asyncio.wait_for(recorder.done.wait(), timeout=5)
    await runtime.close()

    with pytest.raises(RuntimeError):
        runtime.serve(recorder.write)
    assert (recorder.order, second.order) == ([("A", 1)], [])


@pytest.mark.asyncio
async def test_topics_take_turns_and_each_topic_keeps_its_order(tmp_path):
    runtime = ShortTermRuntime(SQLiteShortTermStorage(tmp_path / "st.db"))
    await runtime.start()
    recorder = _Recorder(expected=6)
    runtime.serve(recorder.write)
    try:
        for topic_id, count in (("A", 3), ("B", 1), ("C", 2)):
            runtime.accept(_tasks(topic_id, count))
        await asyncio.wait_for(recorder.done.wait(), timeout=5)
    finally:
        await runtime.close()

    assert recorder.order == [("A", 1), ("B", 1), ("C", 1), ("A", 2), ("C", 2), ("A", 3)]


@pytest.mark.asyncio
async def test_a_failed_task_pauses_its_topic_while_other_topics_go_on(tmp_path):
    runtime = ShortTermRuntime(SQLiteShortTermStorage(tmp_path / "st.db"))
    await runtime.start()
    recorder = _Recorder(expected=2, fail=frozenset({("A", 1)}))
    runtime.serve(recorder.write)
    try:
        runtime.accept(_tasks("A", 2))
        runtime.accept(_tasks("B", 1))
        await asyncio.wait_for(recorder.done.wait(), timeout=5)
        tail = runtime.scheduled_tail(_WORKSPACE, "A")
        with pytest.raises(ResourceUnavailableError) as paused:
            runtime.accept([_task("A", 3, 3)])
    finally:
        await runtime.close()

    assert recorder.order == [("A", 1), ("B", 1)]
    assert tail == 2
    assert paused.value.details == {
        "resource": "short_term",
        "reason": "progress_paused",
        "topic_id": "A",
    }


class _Attempts:
    """记下每次尝试的话题、首轮与可控时钟的读数；``failing`` 中的话题前 ``times`` 次尝试以给出的错误失败。"""

    def __init__(self, clock, failing: dict[str, BaseException], times: int = 99) -> None:
        self.made: list[tuple[str, int, float]] = []
        self._clock = clock
        self._failing = failing
        self._times = times

    async def write(self, task: ProgressTask) -> None:
        self.made.append((task.topic_id, task.first_position, self._clock()))
        error = self._failing.get(task.topic_id)
        if error is not None and len(self.of(task.topic_id)) <= self._times:
            raise error

    def of(self, topic_id: str) -> list[tuple[int, float]]:
        return [(first, at) for topic, first, at in self.made if topic == topic_id]


async def _until(condition) -> None:
    """有界地等条件成立。"""
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_retriable_failures_wait_30_seconds_then_5_minutes_then_stop(tmp_path):
    clock = FakeClock()
    runtime = ShortTermRuntime(SQLiteShortTermStorage(tmp_path / "st.db"), clock=clock)
    await runtime.start()
    attempts = _Attempts(clock, {"A": ProgressAttemptError("generation", retriable=True)})
    runtime.serve(attempts.write)
    try:
        runtime.accept([_task("A", 1, 1)])
        await _until(lambda: len(attempts.of("A")) == 1)
        runtime.accept([_task("A", 2, 2)])
        # 每推进一次时钟就交来 B 的一项，提前唤醒消费者；轮到 A 时 A 排在 B 之前。
        for b, now in enumerate((1029.0, 1030.0, 1329.0, 1330.0, 9999.0), start=1):
            clock.now = now
            runtime.accept([_task("B", b, b)])
            await _until(lambda b=b: (b, now) in attempts.of("B"))
        with pytest.raises(ResourceUnavailableError) as paused:
            runtime.accept([_task("A", 3, 3)])
    finally:
        await runtime.close()

    assert attempts.of("A") == [(1, 1000.0), (1, 1030.0), (1, 1330.0)]
    assert paused.value.details["reason"] == "progress_paused"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        ProgressAttemptError("generation", retriable=False),
        RuntimeError("程序错误"),
        asyncio.CancelledError(),
    ],
    ids=["not-retriable", "unexpected", "leaked-cancellation"],
)
async def test_a_failure_that_cannot_be_retried_stops_at_once(tmp_path, error):
    clock = FakeClock()
    runtime = ShortTermRuntime(SQLiteShortTermStorage(tmp_path / "st.db"), clock=clock)
    await runtime.start()
    attempts = _Attempts(clock, {"A": error})
    runtime.serve(attempts.write)
    try:
        runtime.accept([_task("A", 1, 1)])
        await _until(lambda: len(attempts.of("A")) == 1)
        clock.now += 3600
        runtime.accept([_task("B", 1, 1)])
        await _until(lambda: len(attempts.of("B")) == 1)
        tail = runtime.scheduled_tail(_WORKSPACE, "A")
        with pytest.raises(ResourceUnavailableError) as paused:
            runtime.accept([_task("A", 2, 2)])
    finally:
        await runtime.close()

    assert len(attempts.of("A")) == 1
    assert tail == 1
    assert paused.value.details["reason"] == "progress_paused"


@pytest.mark.asyncio
async def test_a_consumer_that_ends_outside_close_is_reported_and_rejects_new_work(
    tmp_path, caplog
):
    def broken_clock() -> float:
        raise RuntimeError("时钟坏了")

    runtime = ShortTermRuntime(SQLiteShortTermStorage(tmp_path / "st.db"), clock=broken_clock)
    await runtime.start()
    recorder = _Recorder(expected=1)
    try:
        with caplog.at_level(logging.ERROR, logger=runtime_module.__name__):
            runtime.serve(recorder.write)
            await _until(
                lambda: any(
                    "reason=short_term_consumer_stopped" in record.getMessage()
                    for record in caplog.records
                )
            )
        with pytest.raises(ResourceUnavailableError) as accepting:
            runtime.accept([_task("A", 1, 1)])
        with pytest.raises(ResourceUnavailableError) as asking:
            runtime.scheduled_tail(_WORKSPACE, "A")
    finally:
        await runtime.close()

    assert (
        accepting.value.details
        == asking.value.details
        == {"resource": "short_term", "reason": "consumer_stopped"}
    )
    assert recorder.order == []


@pytest.mark.asyncio
async def test_a_due_retry_wakes_the_consumer_without_new_tasks(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime_module, "RETRY_DELAYS", (0.01, 0.01))
    runtime = ShortTermRuntime(SQLiteShortTermStorage(tmp_path / "st.db"))
    await runtime.start()
    attempts = _Attempts(
        time.monotonic, {"A": ProgressAttemptError("generation", retriable=True)}, times=2
    )
    runtime.serve(attempts.write)
    try:
        runtime.accept([_task("A", 1, 1), _task("A", 2, 2)])
        await _until(lambda: [first for first, _ in attempts.of("A")] == [1, 1, 1, 2])
        tail = runtime.scheduled_tail(_WORKSPACE, "A")
    finally:
        await runtime.close()

    assert tail is None


@pytest.mark.asyncio
async def test_closing_does_not_wait_for_a_retry(tmp_path):
    runtime = ShortTermRuntime(SQLiteShortTermStorage(tmp_path / "st.db"))
    await runtime.start()
    attempts = _Attempts(time.monotonic, {"A": ProgressAttemptError("generation", retriable=True)})
    runtime.serve(attempts.write)
    runtime.accept([_task("A", 1, 1)])
    await _until(lambda: len(attempts.of("A")) == 1)

    await asyncio.wait_for(runtime.close(), timeout=2)

    assert len(attempts.of("A")) == 1


@pytest.mark.asyncio
async def test_accepting_and_asking_for_the_tail_after_close_are_rejected(tmp_path):
    runtime = ShortTermRuntime(SQLiteShortTermStorage(tmp_path / "st.db"))
    await runtime.start()
    runtime.serve(_Recorder(expected=1).write)
    await runtime.close()

    with pytest.raises(ResourceUnavailableError) as accepting:
        runtime.accept([_task("A", 1, 1)])
    with pytest.raises(ResourceUnavailableError) as asking:
        runtime.scheduled_tail(_WORKSPACE, "A")

    assert (
        accepting.value.details
        == asking.value.details
        == {
            "resource": "short_term",
            "reason": "shutting_down",
        }
    )


class _GatedConnection(sqlite3.Connection):
    """列出条目的语句在闸门打开之前停住；记下读完与关闭连接的先后。"""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.gated = False
        self.held = threading.Event()
        self.release = threading.Event()
        self.order: list[str] = []

    def execute(self, sql, *args):
        if self.gated and sql.startswith("SELECT topic_id"):
            self.gated = False
            self.held.set()
            self.release.wait(timeout=5)
            cursor = super().execute(sql, *args)
            self.order.append("read")
            return cursor
        return super().execute(sql, *args)

    def close(self) -> None:
        self.order.append("closed")
        super().close()


@pytest.mark.asyncio
async def test_closing_while_the_consumer_reads_waits_for_the_read_and_the_consumer(
    tmp_path, monkeypatch
):
    connections: list[_GatedConnection] = []
    connect = sqlite3.connect

    def gated_connect(*args, **kwargs):
        connection = connect(*args, factory=_GatedConnection, **kwargs)
        connections.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, "connect", gated_connect)
    runtime = ShortTermRuntime(SQLiteShortTermStorage(tmp_path / "st.db"))
    await runtime.start()
    familiar = ShortTermFamiliar(runtime=runtime, topic_writer=_writer(_Model()), bus=_Timeline())
    (connection,) = connections

    async def write(task: ProgressTask) -> None:
        try:
            await familiar.write_progress_entry(task)
        finally:
            connection.order.append("consumer left")

    runtime.serve(write)
    connection.gated = True
    runtime.accept([_task("A", 1, 3)])
    assert await asyncio.to_thread(connection.held.wait, 5)

    closing = asyncio.create_task(runtime.close())
    # 让关闭先取消消费者，再放行停住的读取。
    await asyncio.sleep(0)
    connection.release.set()
    await closing

    assert connection.order == ["read", "consumer left", "closed"]


@pytest.mark.asyncio
async def test_closing_while_waiting_for_the_model_keeps_the_gap(tmp_path):
    path = tmp_path / "st.db"
    storage = SQLiteShortTermStorage(path)
    model = _Model(hold=True)
    runtime, familiar = await _started(storage, _writer(model))
    await storage.append_entry(_WORKSPACE, _seed(8))
    runtime.accept([_task("A", 9, 13)])
    await asyncio.wait_for(model.waiting.wait(), timeout=5)

    await runtime.close()

    assert await _entries(path) == (_seed(8),)


class _GatedCommit(SQLiteShortTermStorage):
    """追加停在 ``release`` 之前，进入时设 ``committing``。"""

    def __init__(self, path) -> None:
        super().__init__(path)
        self.committing = asyncio.Event()
        self.release = asyncio.Event()

    async def append_entry(self, belong_to, entry) -> None:
        self.committing.set()
        await self.release.wait()
        await super().append_entry(belong_to, entry)


@pytest.mark.asyncio
async def test_closing_after_the_commit_started_keeps_the_committed_entry(tmp_path):
    path = tmp_path / "st.db"
    storage = _GatedCommit(path)
    runtime, familiar = await _started(storage, _writer(_Model()))
    await SQLiteShortTermStorage.append_entry(storage, _WORKSPACE, _seed(8))
    runtime.accept([_task("A", 9, 13)])
    await asyncio.wait_for(storage.committing.wait(), timeout=5)

    closing = asyncio.create_task(runtime.close())
    # 让关闭先取消消费者，再放行提交。
    await asyncio.sleep(0)
    storage.release.set()
    await closing

    entries = await _entries(path)
    assert [(entry.first_position, entry.last_position) for entry in entries] == [(1, 8), (9, 13)]

    restarted, familiar = await _started(SQLiteShortTermStorage(path), _writer(_Model()))
    try:
        await familiar.write_progress_entry(_task("A", 14, 15))
    finally:
        await restarted.close()
    continued = (await _entries(path))[-1]
    assert (continued.entry_number, continued.first_position) == (3, 14)
