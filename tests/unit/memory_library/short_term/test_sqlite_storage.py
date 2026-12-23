"""短期库 SQLite 实现的单元测试：追加时核对已存末条、读库故障，关库与读写的先后和关库途中的故障。

被测对象：``SQLiteShortTermStorage``，使用临时目录中的真实 SQLite 文件；关库时机用在读取语句处停住
的连接，以及在操作开始执行之前扣住它的线程池观察。
保护的契约：
- 追加在同一事务中核对已存末条：首条须从编号 1、位置 1 开始，此后编号须是下一个、范围须紧接末条
  的末轮，否则以冲突拒绝并带回已存末条的末轮位置，已存条目不变；
- 读库故障以 ``StorageReadError`` 报告，不当作没有进展；
- 关库等已经交给线程的读写结束再释放连接，不论它们已经执行到语句还是还没有开始执行：读取照常交回
  结果，调用方已经取消等待的追加照常写下；
- 关库之后才到的读写不再执行；
- 检查点失败时报告这个错误，连接照样释放；释放又出错时仍报告检查点的错误，另一个留在日志里。之后可以
  重复关闭，重开读到原来的条目。
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import threading
from concurrent.futures import Future, ThreadPoolExecutor, wait

import pytest
import pytest_asyncio

from hivememory.core.errors import StorageReadError, TopicConflictError
from hivememory.core.models import ProgressEntry
from hivememory.memory_library.short_term import SQLiteShortTermStorage
from tests.helpers.workspace import make_workspace_identity

_WORKSPACE = make_workspace_identity(owner_user_id="u1", workspace_id="ws_a")


def _entry(entry_number: int, first: int, last: int) -> ProgressEntry:
    return ProgressEntry(
        topic_id="A",
        entry_number=entry_number,
        text=f"第 {entry_number} 条",
        written_at=1.0,
        first_position=first,
        last_position=last,
        from_interaction_id=f"A-{first}",
        to_interaction_id=f"A-{last}",
        to_event_seq=1,
    )


@pytest_asyncio.fixture
async def storage(tmp_path):
    storage = SQLiteShortTermStorage(tmp_path / "short_term.db")
    await storage.initialize()
    yield storage
    await storage.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored", "entry", "recorded_until"),
    [
        ((), _entry(1, 2, 3), 0),
        ((_entry(1, 1, 3),), _entry(3, 4, 6), 3),
        ((_entry(1, 1, 3),), _entry(2, 5, 6), 3),
    ],
    ids=["first-not-from-1", "number-skipped", "range-gap"],
)
async def test_append_that_does_not_follow_the_stored_end_is_a_conflict(
    storage, stored, entry, recorded_until
):
    for existing in stored:
        await storage.append_entry(_WORKSPACE, existing)

    with pytest.raises(TopicConflictError) as raised:
        await storage.append_entry(_WORKSPACE, entry)

    assert raised.value.details == {
        "reason": "progress_not_contiguous",
        "topic_id": "A",
        "recorded_until": recorded_until,
    }
    assert await storage.list_entries(_WORKSPACE, "A") == stored


@pytest.mark.asyncio
async def test_read_failure_is_not_an_empty_catalog(storage, tmp_path):
    await storage.append_entry(_WORKSPACE, _entry(1, 1, 3))
    other = sqlite3.connect(tmp_path / "short_term.db")
    try:
        other.execute("DROP TABLE progress_entries")
        other.commit()
    finally:
        other.close()

    with pytest.raises(StorageReadError):
        await storage.list_entries(_WORKSPACE, "A")


class _GatedConnection(sqlite3.Connection):
    """读取条目的语句在闸门打开之前停住；记下读完与关闭连接的先后。"""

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
async def test_close_waits_for_a_read_already_handed_to_its_thread(tmp_path, monkeypatch):
    connections: list[_GatedConnection] = []
    connect = sqlite3.connect

    def gated_connect(*args, **kwargs):
        connection = connect(*args, factory=_GatedConnection, **kwargs)
        connections.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, "connect", gated_connect)
    storage = SQLiteShortTermStorage(tmp_path / "short_term.db")
    await storage.initialize()
    entry = _entry(1, 1, 3)
    await storage.append_entry(_WORKSPACE, entry)
    (connection,) = connections

    connection.gated = True
    reading = asyncio.create_task(storage.list_entries(_WORKSPACE, "A"))
    assert await asyncio.to_thread(connection.held.wait, 5)
    closing = asyncio.create_task(storage.close())
    # 让关库先交给线程，再放行停住的读取。
    await asyncio.sleep(0)
    connection.release.set()

    assert await reading == (entry,)
    await closing
    assert connection.order == ["read", "closed"]


class _HoldingExecutor(ThreadPoolExecutor):
    """事件循环的线程池：``hold_next`` 为真时，下一个交来的操作在开始执行之前停住，直到 ``release``；
    ``overtaking`` 是此后越过它交来的操作。"""

    def __init__(self) -> None:
        super().__init__(max_workers=4)
        self.hold_next = False
        self.held = asyncio.Event()
        self.release = threading.Event()
        self.overtaking: list[Future] = []

    def submit(self, fn, /, *args, **kwargs):
        if self.hold_next:
            self.hold_next = False
            self.held.set()

            def held_back():
                assert self.release.wait(timeout=5)
                return fn(*args, **kwargs)

            return super().submit(held_back)
        future = super().submit(fn, *args, **kwargs)
        if self.held.is_set():
            self.overtaking.append(future)
        return future


async def _close_behind_a_held(executor: _HoldingExecutor, storage: SQLiteShortTermStorage) -> None:
    """操作交给线程、还没开始执行时发起关库；越过它的操作都做完之后才放行，再等关库结束。"""
    await asyncio.wait_for(executor.held.wait(), timeout=5)
    closing = asyncio.create_task(storage.close())
    # 让出足够多次，关库若能越过被扣住的操作，这时已经交给线程。
    for _ in range(10):
        await asyncio.sleep(0)
    wait(executor.overtaking, timeout=5)
    executor.release.set()
    await closing


@pytest.mark.asyncio
async def test_a_read_handed_over_but_not_started_finishes_before_the_store_closes(storage):
    entry = _entry(1, 1, 3)
    await storage.append_entry(_WORKSPACE, entry)
    executor = _HoldingExecutor()
    asyncio.get_running_loop().set_default_executor(executor)

    executor.hold_next = True
    reading = asyncio.create_task(storage.list_entries(_WORKSPACE, "A"))
    await _close_behind_a_held(executor, storage)

    assert await reading == (entry,)
    with pytest.raises(RuntimeError, match="尚未打开或已经关闭"):
        await storage.list_entries(_WORKSPACE, "A")


@pytest.mark.asyncio
async def test_an_append_whose_caller_left_is_still_stored_before_the_store_closes(storage):
    entry = _entry(1, 1, 3)
    executor = _HoldingExecutor()
    asyncio.get_running_loop().set_default_executor(executor)

    executor.hold_next = True
    appending = asyncio.create_task(storage.append_entry(_WORKSPACE, entry))
    await asyncio.wait_for(executor.held.wait(), timeout=5)
    appending.cancel()
    await _close_behind_a_held(executor, storage)

    with pytest.raises(asyncio.CancelledError):
        await appending
    await storage.initialize()
    assert await storage.list_entries(_WORKSPACE, "A") == (entry,)


class _FailingClose(sqlite3.Connection):
    """检查点失败的连接；``release_error`` 不为空时，释放连接之后再以它失败。"""

    release_error: Exception | None = None

    def execute(self, sql, *args):
        if sql.startswith("PRAGMA wal_checkpoint"):
            raise sqlite3.OperationalError("checkpoint failed")
        return super().execute(sql, *args)

    def close(self) -> None:
        super().close()
        if self.release_error is not None:
            raise self.release_error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "release_error", [None, sqlite3.OperationalError("release failed")], ids=["released", "both"]
)
async def test_a_failed_checkpoint_is_reported_and_the_connection_is_still_released(
    tmp_path, monkeypatch, caplog, release_error
):
    connections: list[_FailingClose] = []
    connect = sqlite3.connect

    def failing_connect(*args, **kwargs):
        connection = connect(*args, factory=_FailingClose, **kwargs)
        connection.release_error = release_error
        connections.append(connection)
        return connection

    path = tmp_path / "short_term.db"
    storage = SQLiteShortTermStorage(path)
    with monkeypatch.context() as patched:
        patched.setattr(sqlite3, "connect", failing_connect)
        await storage.initialize()
    entry = _entry(1, 1, 3)
    await storage.append_entry(_WORKSPACE, entry)

    with caplog.at_level(logging.ERROR), pytest.raises(sqlite3.OperationalError) as reported:
        await storage.close()

    assert str(reported.value) == "checkpoint failed"
    assert ("release failed" in caplog.text) == (release_error is not None)
    (connection,) = connections
    with pytest.raises(sqlite3.ProgrammingError):
        sqlite3.Connection.execute(connection, "SELECT 1")
    await storage.close()

    await storage.initialize()
    try:
        assert await storage.list_entries(_WORKSPACE, "A") == (entry,)
    finally:
        await storage.close()
