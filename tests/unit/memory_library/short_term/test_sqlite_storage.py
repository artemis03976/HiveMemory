"""短期库 SQLite 实现的单元测试：追加时核对已存末条、读库故障与关库时机。

被测对象：``SQLiteShortTermStorage``，使用临时目录中的真实 SQLite 文件；关库时机用在读取语句处停住
的连接观察。
保护的契约：
- 追加在同一事务中核对已存末条：首条须从编号 1、位置 1 开始，此后编号须是下一个、范围须紧接末条
  的末轮，否则以冲突拒绝并带回已存末条的末轮位置，已存条目不变；
- 读库故障以 ``StorageReadError`` 报告，不当作没有进展；
- 关库等已经交给线程的读取结束再释放连接，这次读取照常交回结果。
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading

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
