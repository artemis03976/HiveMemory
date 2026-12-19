"""短期运行时的单元测试：接纳、按话题依次写成、失败后的重试与停止，以及关闭时的收尾。

被测对象：``ShortTermRuntime``。多数用例以替身写成一项、以可控的单调时钟与等待推进时间；关闭的用例经
``ShortTermFamiliar`` 写成一项，短期库是临时目录中的真实 SQLite，话题时间线与模型是边界外的替身。
保护的契约：
- 同一时刻至多写一项，同题按接纳顺序依次写成；首项等待重试时其他话题先写，到期后无需新请求就按原范围
  再试，写成才移除；
- 可以再试的失败第一次之后等 30 秒、第二次之后等 5 分钟，第三次后停止；不可再试的失败与程序错误
  直接停止；停止的首项只由明确重试唤醒，它不重置在等到期的首项；首项停止期间同题拒绝追加；
- 同题的检查依次进行，从已安排的末项之后划分；检查期间末项写成时由短期库确认起点；检查期间首项停止时
  整批拒绝；检查被取消时一项都不接纳；关闭之后拒绝新的请求；
- 关闭不等重试到期；关闭时正在读库的写作在线程中的读取完成后才关库；等待模型时关闭，缺口保留；已经
  开始提交时关闭，提交照常完成，重开后从它之后接续。
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from collections.abc import Awaitable, Callable, Sequence

import pytest

from hivememory.config.patchouli import GenerationTranscriptConfig, MemoryPerceptionConfig
from hivememory.core.errors import ResourceUnavailableError, TopicConflictError
from hivememory.core.models import ProgressEntry, TopicInteraction, WorkspaceIdentity
from hivememory.engines.perception import TopicWriter
from hivememory.memory_library.short_term import SQLiteShortTermStorage
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.services.short_term import ShortTermFamiliar
from hivememory.patchouli.short_term.runtime import (
    ProgressAttemptError,
    ProgressTask,
    ShortTermRuntime,
)
from tests.helpers.llm import DEFAULT_LLM_PARAMS, CallbackLLMService
from tests.helpers.sessions import make_interaction
from tests.helpers.workspace import make_workspace_identity

_WORKSPACE = make_workspace_identity(owner_user_id="u1", workspace_id="ws_a")


class _Timer:
    """可控的单调时钟与等待：等待记下时长，测试推进时间后到期的等待才返回。"""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []
        self._changed = asyncio.Condition()

    def clock(self) -> float:
        return self.now

    async def sleep(self, delay: float) -> None:
        target = self.now + delay
        async with self._changed:
            self.sleeps.append(delay)
            self._changed.notify_all()
            await self._changed.wait_for(lambda: self.now >= target)

    async def advance(self, seconds: float) -> None:
        async with self._changed:
            self.now += seconds
            self._changed.notify_all()

    async def slept(self, count: int) -> None:
        """等到已经开始过 ``count`` 次等待。"""
        async with self._changed:
            await asyncio.wait_for(
                self._changed.wait_for(lambda: len(self.sleeps) >= count), timeout=5
            )


class _Writer:
    """写成一项的替身：按（话题, 首位置）依次取预置的结果，异常就抛出，没有预置时写成。

    记下每次调用与同时在写的项数；``hold`` 中的项停在对应的 ``release`` 之前，开始时设 ``started``。
    """

    def __init__(
        self,
        outcomes: dict[tuple[str, int], list[BaseException | None]] | None = None,
        *,
        hold: Sequence[tuple[str, int]] = (),
        effect: Callable[[ProgressTask], Awaitable[None]] | None = None,
    ) -> None:
        self.outcomes = {key: list(results) for key, results in (outcomes or {}).items()}
        self.started = {key: asyncio.Event() for key in hold}
        self.release = {key: asyncio.Event() for key in hold}
        self.effect = effect
        self.calls: list[tuple[str, int, int]] = []
        self.finished = 0
        self.running = 0
        self.max_running = 0
        self._changed = asyncio.Condition()

    async def write_task(self, task: ProgressTask) -> None:
        key = (task.topic_id, task.first_position)
        self.calls.append((task.topic_id, task.first_position, task.last_position))
        self.running += 1
        self.max_running = max(self.max_running, self.running)
        try:
            if key in self.release and not self.release[key].is_set():
                self.started[key].set()
                await self.release[key].wait()
            results = self.outcomes.get(key)
            outcome = results.pop(0) if results else None
            if outcome is not None:
                raise outcome
            if self.effect is not None:
                await self.effect(task)
        finally:
            self.running -= 1
            async with self._changed:
                self.finished += 1
                self._changed.notify_all()

    async def done(self, count: int) -> None:
        """等到已经结束过 ``count`` 次尝试。"""
        async with self._changed:
            await asyncio.wait_for(
                self._changed.wait_for(lambda: self.finished >= count), timeout=5
            )


def _plan(*ranges: tuple[int, int], seen: list[int | None] | None = None):
    """交回固定范围的划分，并记下它收到的已安排位置。"""

    async def plan(scheduled_until: int | None) -> Sequence[tuple[int, int]]:
        if seen is not None:
            seen.append(scheduled_until)
        return ranges

    return plan


def _retriable() -> ProgressAttemptError:
    return ProgressAttemptError("generation", retriable=True)


async def _runtime(tmp_path, writer: _Writer, timer: _Timer) -> ShortTermRuntime:
    runtime = ShortTermRuntime(
        SQLiteShortTermStorage(tmp_path / "st.db"), clock=timer.clock, sleep=timer.sleep
    )
    await runtime.start()
    runtime.serve(writer.write_task)
    return runtime


def _entry(number: int, first: int, last: int) -> ProgressEntry:
    """A 的一条，依据与时间线替身一致。"""
    return ProgressEntry(
        topic_id="A",
        entry_number=number,
        text=f"第 {number} 条",
        written_at=1.0,
        first_position=first,
        last_position=last,
        from_interaction_id=f"A-{first}",
        to_interaction_id=f"A-{last}",
        to_event_seq=1,
    )


# ========== 依次写成与重试 ==========


@pytest.mark.asyncio
async def test_one_item_at_a_time_and_other_topics_go_while_the_head_waits(tmp_path):
    timer = _Timer()
    writer = _Writer({("A", 9): [_retriable()]})
    runtime = await _runtime(tmp_path, writer, timer)
    try:
        await runtime.accept(_WORKSPACE, "A", _plan((9, 13), (14, 18), (19, 22)))
        await writer.done(1)
        await runtime.accept(_WORKSPACE, "B", _plan((4, 8)))
        await writer.done(2)
        await timer.slept(2)
        waiting_calls = list(writer.calls)

        await timer.advance(30)
        await writer.done(5)
    finally:
        await runtime.close()

    assert waiting_calls == [("A", 9, 13), ("B", 4, 8)]
    assert writer.calls == [("A", 9, 13), ("B", 4, 8), ("A", 9, 13), ("A", 14, 18), ("A", 19, 22)]
    assert writer.max_running == 1


@pytest.mark.parametrize(
    ("failure", "attempts", "sleeps"),
    [
        (_retriable, 3, [30.0, 300.0]),
        (lambda: ProgressAttemptError("generation", retriable=False), 1, []),
        (lambda: RuntimeError("程序错误"), 1, []),
    ],
    ids=["retriable", "not-retriable", "unexpected-error"],
)
@pytest.mark.asyncio
async def test_failed_head_stops_after_its_attempts_until_explicitly_retried(
    tmp_path, failure, attempts, sleeps
):
    timer = _Timer()
    writer = _Writer({("A", 9): [failure() for _ in range(attempts)]})
    runtime = await _runtime(tmp_path, writer, timer)
    try:
        await runtime.accept(_WORKSPACE, "A", _plan((9, 13), (14, 18)))
        for attempt in range(1, attempts):
            await writer.done(attempt)
            await timer.slept(attempt)
            await timer.advance(timer.sleeps[-1])
        await writer.done(attempts)
        with pytest.raises(ResourceUnavailableError) as rejected:
            await runtime.accept(_WORKSPACE, "A", _plan((19, 22)))

        retried = await runtime.retry_failed(_WORKSPACE, "A")
        await writer.done(attempts + 2)
    finally:
        await runtime.close()

    assert timer.sleeps == sleeps
    assert rejected.value.details["reason"] == "progress_retry_required"
    assert retried == ((9, 13),)
    assert writer.calls[attempts:] == [("A", 9, 13), ("A", 14, 18)]


@pytest.mark.asyncio
async def test_explicit_retry_does_not_reset_a_head_waiting_for_its_retry(tmp_path):
    timer = _Timer()
    writer = _Writer({("A", 9): [_retriable(), _retriable()]})
    runtime = await _runtime(tmp_path, writer, timer)
    try:
        await runtime.accept(_WORKSPACE, "A", _plan((9, 13)))
        await writer.done(1)
        await timer.slept(1)
        waiting = await runtime.retry_failed(_WORKSPACE, "A")
        nothing_pending = await runtime.retry_failed(_WORKSPACE, "B")
        await timer.advance(30)
        await writer.done(2)
        await timer.slept(2)
    finally:
        await runtime.close()

    assert (waiting, nothing_pending) == ((), ())
    assert timer.sleeps == [30.0, 300.0]


# ========== 接纳 ==========


@pytest.mark.asyncio
async def test_checks_on_one_topic_take_turns_and_continue_after_the_scheduled_end(tmp_path):
    timer = _Timer()
    writer = _Writer(hold=[("A", 9)])
    runtime = await _runtime(tmp_path, writer, timer)
    entered = asyncio.Event()
    resume = asyncio.Event()
    seen: list[int | None] = []

    async def slow_plan(scheduled_until: int | None) -> Sequence[tuple[int, int]]:
        seen.append(scheduled_until)
        entered.set()
        await resume.wait()
        return ((9, 13),)

    try:
        first = asyncio.create_task(runtime.accept(_WORKSPACE, "A", slow_plan))
        await asyncio.wait_for(entered.wait(), timeout=5)
        second = asyncio.create_task(runtime.accept(_WORKSPACE, "A", _plan((14, 18), seen=seen)))
        other = await runtime.accept(_WORKSPACE, "B", _plan((1, 2), seen=seen))
        seen_while_first_checks = list(seen)
        resume.set()
        accepted = (await first, await second)
        writer.release[("A", 9)].set()
        await writer.done(3)
    finally:
        await runtime.close()

    assert seen_while_first_checks == [None, None]
    assert seen == [None, None, 13]
    assert (accepted, other) == ((((9, 13),), ((14, 18),)), ((1, 2),))


@pytest.mark.parametrize(
    ("written", "accepted"), [(True, True), (False, False)], ids=["confirmed", "not-in-store"]
)
@pytest.mark.asyncio
async def test_scheduled_end_written_during_a_check_is_confirmed_from_the_store(
    tmp_path, written, accepted
):
    timer = _Timer()
    storage = SQLiteShortTermStorage(tmp_path / "st.db")

    async def store_the_entry(task: ProgressTask) -> None:
        if written:
            await storage.append_entry(_WORKSPACE, _entry(2, 9, 13))

    writer = _Writer(hold=[("A", 9)], effect=store_the_entry)
    runtime = ShortTermRuntime(storage, clock=timer.clock, sleep=timer.sleep)
    await runtime.start()
    runtime.serve(writer.write_task)
    await storage.append_entry(_WORKSPACE, _entry(1, 1, 8))
    entered = asyncio.Event()
    resume = asyncio.Event()

    async def slow_plan(scheduled_until: int | None) -> Sequence[tuple[int, int]]:
        entered.set()
        await resume.wait()
        return ((14, 18),)

    try:
        await runtime.accept(_WORKSPACE, "A", _plan((9, 13)))
        await asyncio.wait_for(writer.started[("A", 9)].wait(), timeout=5)
        checking = asyncio.create_task(runtime.accept(_WORKSPACE, "A", slow_plan))
        await asyncio.wait_for(entered.wait(), timeout=5)
        writer.release[("A", 9)].set()
        await writer.done(1)
        resume.set()
        if accepted:
            assert await checking == ((14, 18),)
            await writer.done(2)
        else:
            with pytest.raises(TopicConflictError) as conflict:
                await checking
            assert conflict.value.details["recorded_until"] == 8
    finally:
        await runtime.close()

    assert writer.calls == [("A", 9, 13)] + ([("A", 14, 18)] if accepted else [])


@pytest.mark.asyncio
async def test_head_stopped_during_a_check_rejects_the_whole_batch(tmp_path):
    timer = _Timer()
    writer = _Writer(
        {("A", 9): [ProgressAttemptError("material", retriable=False)]}, hold=[("A", 9)]
    )
    runtime = await _runtime(tmp_path, writer, timer)
    entered = asyncio.Event()
    resume = asyncio.Event()

    async def slow_plan(scheduled_until: int | None) -> Sequence[tuple[int, int]]:
        entered.set()
        await resume.wait()
        return ((14, 18),)

    try:
        await runtime.accept(_WORKSPACE, "A", _plan((9, 13)))
        checking = asyncio.create_task(runtime.accept(_WORKSPACE, "A", slow_plan))
        await asyncio.wait_for(entered.wait(), timeout=5)
        writer.release[("A", 9)].set()
        await writer.done(1)
        resume.set()
        with pytest.raises(ResourceUnavailableError) as rejected:
            await checking
        await runtime.retry_failed(_WORKSPACE, "A")
        await writer.done(2)
    finally:
        await runtime.close()

    assert rejected.value.details["reason"] == "progress_retry_required"
    assert writer.calls == [("A", 9, 13), ("A", 9, 13)]


@pytest.mark.asyncio
async def test_cancelled_check_accepts_nothing(tmp_path):
    timer = _Timer()
    writer = _Writer()
    runtime = await _runtime(tmp_path, writer, timer)
    entered = asyncio.Event()
    seen: list[int | None] = []

    async def stuck_plan(scheduled_until: int | None) -> Sequence[tuple[int, int]]:
        entered.set()
        await asyncio.Event().wait()
        return ((9, 13),)

    try:
        checking = asyncio.create_task(runtime.accept(_WORKSPACE, "A", stuck_plan))
        await asyncio.wait_for(entered.wait(), timeout=5)
        checking.cancel()
        with pytest.raises(asyncio.CancelledError):
            await checking
        accepted = await runtime.accept(_WORKSPACE, "A", _plan(seen=seen))
    finally:
        await runtime.close()

    assert (accepted, seen, writer.calls) == ((), [None], [])


@pytest.mark.asyncio
async def test_requests_after_close_are_rejected(tmp_path):
    runtime = await _runtime(tmp_path, _Writer(), _Timer())
    await runtime.close()

    with pytest.raises(ResourceUnavailableError) as accepting:
        await runtime.accept(_WORKSPACE, "A", _plan((1, 3)))
    with pytest.raises(ResourceUnavailableError) as retrying:
        await runtime.retry_failed(_WORKSPACE, "A")

    assert accepting.value.details == {"resource": "short_term", "reason": "shutting_down"}
    assert retrying.value.details == accepting.value.details


# ========== 关闭 ==========


@pytest.mark.asyncio
async def test_closing_does_not_wait_for_a_retry_to_fall_due(tmp_path):
    timer = _Timer()
    writer = _Writer({("A", 9): [_retriable()]})
    runtime = await _runtime(tmp_path, writer, timer)
    await runtime.accept(_WORKSPACE, "A", _plan((9, 13)))
    await timer.slept(1)

    await asyncio.wait_for(runtime.close(), timeout=5)

    assert writer.calls == [("A", 9, 13)]


class _Timeline:
    """话题时间线的替身：每个话题都有足够多的轮，第 p 轮的交互标识是 ``话题-p``。"""

    async def request(self, route, ranges, *, belong_to: WorkspaceIdentity):
        assert route == PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS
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


async def _started(storage, model: _Model) -> ShortTermRuntime:
    """开库并由真实的写作使魔写成排队的任务。"""
    runtime = ShortTermRuntime(storage)
    await runtime.start()
    familiar = ShortTermFamiliar(
        runtime=runtime,
        store=runtime.store,
        topic_writer=TopicWriter(
            CallbackLLMService(complete=model.complete),
            DEFAULT_LLM_PARAMS,
            timeout_seconds=60,
            transcript_config=GenerationTranscriptConfig(),
        ),
        bus=_Timeline(),
        perception=MemoryPerceptionConfig(),
    )
    runtime.serve(familiar.write_task)
    return runtime


async def _entries(path) -> tuple[ProgressEntry, ...]:
    """重开短期库读回 A 的进展。"""
    storage = SQLiteShortTermStorage(path)
    await storage.initialize()
    try:
        return await storage.list_entries(_WORKSPACE, "A")
    finally:
        await storage.close()


async def _until_written(runtime: ShortTermRuntime, count: int) -> None:
    """轮询短期库，等 A 有 ``count`` 条进展；有上限，不按固定时长推断写成。"""
    async with asyncio.timeout(5):
        while len(await runtime.store.list_entries(_WORKSPACE, "A")) < count:
            await asyncio.sleep(0.01)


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
async def test_closing_while_a_write_is_reading_the_store_waits_for_the_read(tmp_path, monkeypatch):
    connections: list[_GatedConnection] = []
    connect = sqlite3.connect

    def gated_connect(*args, **kwargs):
        connection = connect(*args, factory=_GatedConnection, **kwargs)
        connections.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, "connect", gated_connect)
    runtime = await _started(SQLiteShortTermStorage(tmp_path / "st.db"), _Model())
    (connection,) = connections
    connection.gated = True
    await runtime.accept(_WORKSPACE, "A", _plan((1, 3)))
    assert await asyncio.to_thread(connection.held.wait, 5)

    closing = asyncio.create_task(runtime.close())
    # 让关库先交给线程，再放行停住的读取。
    await asyncio.sleep(0)
    connection.release.set()
    await closing

    assert connection.order == ["read", "closed"]


@pytest.mark.asyncio
async def test_closing_while_waiting_for_the_model_keeps_the_gap(tmp_path):
    path = tmp_path / "st.db"
    storage = SQLiteShortTermStorage(path)
    model = _Model(hold=True)
    runtime = await _started(storage, model)
    await storage.append_entry(_WORKSPACE, _entry(1, 1, 8))
    await runtime.accept(_WORKSPACE, "A", _plan((9, 13)))
    await asyncio.wait_for(model.waiting.wait(), timeout=5)

    await runtime.close()

    assert await _entries(path) == (_entry(1, 1, 8),)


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
    runtime = await _started(storage, _Model())
    await SQLiteShortTermStorage.append_entry(storage, _WORKSPACE, _entry(1, 1, 8))
    await runtime.accept(_WORKSPACE, "A", _plan((9, 13)))
    await asyncio.wait_for(storage.committing.wait(), timeout=5)

    closing = asyncio.create_task(runtime.close())
    # 让关闭先取消写作，再放行提交。
    await asyncio.sleep(0)
    storage.release.set()
    await closing

    entries = await _entries(path)
    assert [(entry.first_position, entry.last_position) for entry in entries] == [(1, 8), (9, 13)]

    restarted = await _started(SQLiteShortTermStorage(path), _Model())
    try:
        await restarted.accept(_WORKSPACE, "A", _plan((14, 15)))
        await _until_written(restarted, 3)
        continued = (await restarted.store.list_entries(_WORKSPACE, "A"))[-1]
    finally:
        await restarted.close()
    assert (continued.entry_number, continued.first_position) == (3, 14)
