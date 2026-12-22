"""短期记忆库 Store 的单元测试：开闭与打开标记，按整轮材料写成下一条进展、按编号与范围读回与提交结果核对。

被测对象：``ShortTermMemoryStore``，以临时目录中的真实 ``SQLiteShortTermStorage`` 为协作者；写入
结果不明与关闭失败在端口处注入。
保护的契约：
- 打开成功才记为打开，打不开时报告存储不可用、不改动原文件；关闭之后不再记为打开，关闭失败时也一样；
- 等待打开时被取消，不记为打开，仍等存储打开结束才传出取消；之后关闭照样释放已经建立的连接；
- 条目从 1 起连续编号，范围、首末交互标识与末轮最后一个事件的原始序号取自材料，写成时间取时钟；
  关库重开后各条原样保留，每条独立指向自己的整轮范围，单读、随片段读与全量读到的是同一条；
- 范围首末都包含，负数从这次读取看到的末条向前数，追加之后正数编号仍指向原条目；超出已有编号的
  部分落空，任一端为 0 时以 ``ValueError`` 拒绝；
- 同一话题标识在不同 Workspace 下各有一份进展，负数端只按本 Workspace 的末条换算；一次查各话题
  已写成到的末轮时，尚无进展的话题为 0，另一个 Workspace 的同名话题不算；
- 空白正文、空材料、夹杂其他话题或位置不连续的材料以 ``ValueError`` 拒绝，不写入；
- 材料不从取材时末条的末轮之后开始，或另一个写作者已经接上同一末端时，以冲突拒绝并带回当前覆盖
  位置，已存条目不变；两个写作者竞争同一末端只写成一条；
- 写入结果不明时按原编号回读：没有这一条时报告写入失败，正是这一条时算写成，已是另一条时报告
  冲突。
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading

import pytest
import pytest_asyncio

from hivememory.core.errors import StorageOfflineError, StorageWriteError, TopicConflictError
from hivememory.core.models import ProgressEntry, TopicInteraction, TurnEvent, WorkspaceIdentity
from hivememory.memory_library.short_term import (
    ShortTermMemoryStore,
    ShortTermStoragePort,
    SQLiteShortTermStorage,
)
from tests.helpers.sessions import make_interaction
from tests.helpers.topics import FakeClock
from tests.helpers.workspace import make_workspace_identity

_WORKSPACE = make_workspace_identity(owner_user_id="u1", workspace_id="ws_a")
_OTHER = make_workspace_identity(owner_user_id="u1", workspace_id="ws_b")


def _turns(first: int, last: int, *, topic_id: str = "A") -> tuple[TopicInteraction, ...]:
    """话题 ``topic_id`` 第 ``first``～``last`` 轮，每轮是一问一答。"""
    return tuple(
        TopicInteraction(
            topic_id=topic_id,
            position=position,
            received_at=float(position),
            interaction=make_interaction(f"{topic_id}-{position}", f"第 {position} 轮", "好"),
        )
        for position in range(first, last + 1)
    )


@pytest_asyncio.fixture
async def storage(tmp_path):
    storage = SQLiteShortTermStorage(tmp_path / "short_term.db")
    await storage.initialize()
    yield storage
    await storage.close()


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def store(storage, clock) -> ShortTermMemoryStore:
    return ShortTermMemoryStore(storage, clock=clock)


async def _write_through_8(store: ShortTermMemoryStore) -> ProgressEntry:
    """A 的第 1 条覆盖第 1～3 轮，第 2 条覆盖第 4～8 轮；交回第 2 条。"""
    first = await store.append_entry(
        _WORKSPACE, "A", previous=None, interactions=_turns(1, 3), text="开始评测"
    )
    return await store.append_entry(
        _WORKSPACE, "A", previous=first, interactions=_turns(4, 8), text="两组实验初步显示提升"
    )


async def _write_entries(
    store: ShortTermMemoryStore,
    ranges: list[tuple[int, int]],
    *,
    belong_to: WorkspaceIdentity = _WORKSPACE,
) -> list[ProgressEntry]:
    """依次把各段整轮写成 A 的进展，交回写下的条目。"""
    entries: list[ProgressEntry] = []
    for first, last in ranges:
        entries.append(
            await store.append_entry(
                belong_to,
                "A",
                previous=entries[-1] if entries else None,
                interactions=_turns(first, last),
                text=f"第 {first}～{last} 轮的进展",
            )
        )
    return entries


@pytest.mark.asyncio
async def test_the_store_counts_as_open_only_between_opening_and_closing(tmp_path):
    store = ShortTermMemoryStore(SQLiteShortTermStorage(tmp_path / "short_term.db"))
    seen = [store.opened]
    for step in (store.open, store.close, store.open, store.close, store.close):
        await step()
        seen.append(store.opened)

    assert seen == [False, True, False, True, False, False]


@pytest.mark.asyncio
async def test_a_store_that_cannot_open_stays_closed_and_leaves_the_file_alone(tmp_path):
    path = tmp_path / "short_term.db"
    damaged = b"not a database" * 64
    path.write_bytes(damaged)
    store = ShortTermMemoryStore(SQLiteShortTermStorage(path))

    with pytest.raises(StorageOfflineError):
        await store.open()

    assert not store.opened
    await store.close()
    assert path.read_bytes() == damaged


@pytest.mark.asyncio
async def test_closing_after_a_cancelled_open_releases_the_connection_it_made(
    tmp_path, monkeypatch
):
    connections: list[sqlite3.Connection] = []
    connecting, release = threading.Event(), threading.Event()
    connect = sqlite3.connect

    def connect_slowly(*args, **kwargs):
        connecting.set()
        assert release.wait(timeout=5)
        connections.append(connect(*args, **kwargs))
        return connections[-1]

    monkeypatch.setattr(sqlite3, "connect", connect_slowly)
    store = ShortTermMemoryStore(SQLiteShortTermStorage(tmp_path / "short_term.db"))
    opening = asyncio.create_task(store.open())
    assert await asyncio.to_thread(connecting.wait, 5)
    opening.cancel()
    await asyncio.sleep(0)
    assert not opening.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await opening
    assert not store.opened

    await store.close()

    (connection,) = connections
    with pytest.raises(sqlite3.ProgrammingError):
        connection.execute("SELECT 1")


class _FailingToClose(SQLiteShortTermStorage):
    """释放之后报告失败的存储。"""

    async def close(self) -> None:
        await super().close()
        raise OSError("close failed")


@pytest.mark.asyncio
async def test_a_failed_close_is_reported_and_the_store_no_longer_counts_as_open(tmp_path):
    store = ShortTermMemoryStore(_FailingToClose(tmp_path / "short_term.db"))
    await store.open()

    with pytest.raises(OSError, match="close failed"):
        await store.close()

    assert not store.opened


@pytest.mark.asyncio
async def test_entries_survive_reopen_and_each_points_to_its_own_range(tmp_path, clock):
    path = tmp_path / "short_term.db"
    storage = SQLiteShortTermStorage(path)
    await storage.initialize()
    store = ShortTermMemoryStore(storage, clock=clock)
    second = await _write_through_8(store)
    # 第 13 轮由助手先开口，事件序号从 3 起、间隔不定。
    *earlier, _ = _turns(9, 13)
    thirteenth = TopicInteraction(
        topic_id="A",
        position=13,
        received_at=13.0,
        interaction=make_interaction(
            "A-13",
            turn_events=(
                TurnEvent(kind="assistant_message", sequence=3, content="复测完成"),
                TurnEvent(kind="user_message", sequence=8, content="好"),
            ),
        ),
    )
    clock.advance(60)
    third = await store.append_entry(
        _WORKSPACE,
        "A",
        previous=second,
        interactions=(*earlier, thirteenth),
        text="发现两组实验读了旧缓存，需要重跑",
    )
    await storage.close()

    reopened = SQLiteShortTermStorage(path)
    await reopened.initialize()
    try:
        store = ShortTermMemoryStore(reopened)
        entries = await store.list_entries(_WORKSPACE, "A")
        assert [entry.entry_number for entry in entries] == [1, 2, 3]
        assert await reopened.get_entry(_WORKSPACE, "A", 2) == second
        assert await store.list_entries(_WORKSPACE, "A", first_entry=3, last_entry=3) == (third,)
        assert await store.list_entries(_WORKSPACE, "A", first_entry=2, last_entry=3) == (
            second,
            third,
        )
        assert (
            entries[2]
            == third
            == ProgressEntry(
                topic_id="A",
                entry_number=3,
                text="发现两组实验读了旧缓存，需要重跑",
                written_at=1060.0,
                first_position=9,
                last_position=13,
                from_interaction_id="A-9",
                to_interaction_id="A-13",
                to_event_seq=8,
            )
        )
    finally:
        await reopened.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_entry", "last_entry", "before", "after"),
    [
        (3, 3, [3], [3]),
        (2, -2, [2], [2, 3]),
        (None, 2, [1, 2], [1, 2]),
        (-3, None, [1, 2, 3], [2, 3, 4]),
        (None, None, [1, 2, 3], [1, 2, 3, 4]),
    ],
    ids=["one-entry", "counted-back-last", "from-the-first", "latest-three", "all"],
)
async def test_negative_ends_count_back_from_the_last_entry_each_read_sees(
    store, first_entry, last_entry, before, after
):
    *_, third = await _write_entries(store, [(1, 3), (4, 8), (9, 13)])

    def read():
        return store.list_entries(_WORKSPACE, "A", first_entry=first_entry, last_entry=last_entry)

    read_before = await read()
    await store.append_entry(
        _WORKSPACE, "A", previous=third, interactions=_turns(14, 14), text="第 14 轮的进展"
    )
    read_after = await read()

    assert [entry.entry_number for entry in read_before] == before
    assert [entry.entry_number for entry in read_after] == after


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_entry", "last_entry", "expected"),
    [
        (-3, None, [1, 2]),
        (-3, -3, []),
        (2, 1, []),
    ],
    ids=["cut-at-the-first-entry", "before-the-first-entry", "reversed"],
)
async def test_a_range_beyond_the_existing_entries_is_cut_or_empty(
    store, first_entry, last_entry, expected
):
    await _write_entries(store, [(1, 3), (4, 8)])

    entries = await store.list_entries(
        _WORKSPACE, "A", first_entry=first_entry, last_entry=last_entry
    )

    assert [entry.entry_number for entry in entries] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_entry", "last_entry"), [(0, None), (None, 0)], ids=["first", "last"]
)
async def test_an_end_of_zero_is_rejected(store, first_entry, last_entry):
    await _write_entries(store, [(1, 3)])

    with pytest.raises(ValueError):
        await store.list_entries(_WORKSPACE, "A", first_entry=first_entry, last_entry=last_entry)


@pytest.mark.asyncio
async def test_same_topic_id_in_another_workspace_has_its_own_entries(store):
    own = await store.append_entry(
        _WORKSPACE, "A", previous=None, interactions=_turns(1, 2), text="甲"
    )
    assert await store.list_entries(_OTHER, "A") == ()
    assert await store.list_entries(_OTHER, "A", first_entry=-1) == ()

    other = await _write_entries(store, [(1, 5), (6, 7)], belong_to=_OTHER)

    assert (await store.get_entry(_WORKSPACE, "A", 1)).text == "甲"
    assert await store.list_entries(_WORKSPACE, "A", first_entry=-1) == (own,)
    assert await store.list_entries(_OTHER, "A") == tuple(other)


@pytest.mark.asyncio
async def test_last_positions_come_from_the_last_entry_of_each_topic_in_the_workspace(store):
    await _write_through_8(store)
    await store.append_entry(
        _OTHER, "B", previous=None, interactions=_turns(1, 5, topic_id="B"), text="乙"
    )

    assert await store.last_positions(_WORKSPACE, ["A", "B"]) == {"A": 8, "B": 0}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("interactions", "text"),
    [
        (_turns(1, 3), "  \n"),
        ((), "正文"),
        ((*_turns(1, 2), *_turns(3, 3, topic_id="B")), "正文"),
        ((*_turns(1, 2), *_turns(4, 4)), "正文"),
    ],
    ids=["blank-text", "no-interactions", "other-topic", "positions-not-contiguous"],
)
async def test_invalid_material_is_rejected_without_writing(store, interactions, text):
    with pytest.raises(ValueError):
        await store.append_entry(
            _WORKSPACE, "A", previous=None, interactions=interactions, text=text
        )

    assert await store.list_entries(_WORKSPACE, "A") == ()


@pytest.mark.asyncio
async def test_material_not_following_the_previous_end_is_a_conflict(store):
    second = await _write_through_8(store)

    with pytest.raises(TopicConflictError) as raised:
        await store.append_entry(
            _WORKSPACE, "A", previous=second, interactions=_turns(10, 13), text="跳过了第 9 轮"
        )

    assert raised.value.details["reason"] == "progress_not_contiguous"
    assert raised.value.details["recorded_until"] == 8
    assert [entry.entry_number for entry in await store.list_entries(_WORKSPACE, "A")] == [1, 2]


@pytest.mark.asyncio
async def test_two_writers_from_the_same_end_write_one_entry(store):
    second = await _write_through_8(store)

    results = await asyncio.gather(
        store.append_entry(
            _WORKSPACE, "A", previous=second, interactions=_turns(9, 13), text="写作者甲"
        ),
        store.append_entry(
            _WORKSPACE, "A", previous=second, interactions=_turns(9, 10), text="写作者乙"
        ),
        return_exceptions=True,
    )

    (written,) = [result for result in results if isinstance(result, ProgressEntry)]
    (conflict,) = [result for result in results if isinstance(result, TopicConflictError)]
    assert conflict.details["recorded_until"] == written.last_position
    entries = await store.list_entries(_WORKSPACE, "A")
    assert [entry.entry_number for entry in entries] == [1, 2, 3]
    assert entries[2] == written


class _UnconfirmedWrites(ShortTermStoragePort):
    """真实存储前的一层：追加时按 ``outcome`` 处理后报告写入结果不明。

    ``lost`` 不写；``committed`` 照常写下；``taken`` 先由另一个写作者写下同编号的另一条。
    """

    def __init__(self, storage: ShortTermStoragePort, outcome: str) -> None:
        self._storage = storage
        self._outcome = outcome

    async def initialize(self) -> None:
        await self._storage.initialize()

    async def close(self) -> None:
        await self._storage.close()

    async def list_entries(
        self,
        belong_to: WorkspaceIdentity,
        topic_id: str,
        *,
        first_entry: int | None = None,
        last_entry: int | None = None,
    ):
        return await self._storage.list_entries(
            belong_to, topic_id, first_entry=first_entry, last_entry=last_entry
        )

    async def get_entry(self, belong_to: WorkspaceIdentity, topic_id: str, entry_number: int):
        return await self._storage.get_entry(belong_to, topic_id, entry_number)

    async def last_positions(self, belong_to: WorkspaceIdentity, topic_ids):
        return await self._storage.last_positions(belong_to, topic_ids)

    async def append_entry(self, belong_to: WorkspaceIdentity, entry: ProgressEntry) -> None:
        if self._outcome == "committed":
            await self._storage.append_entry(belong_to, entry)
        if self._outcome == "taken":
            other = entry.model_copy(
                update={"text": "另一个写作者", "last_position": 9, "to_interaction_id": "A-9"}
            )
            await self._storage.append_entry(belong_to, other)
        raise StorageWriteError("commit not confirmed")


async def _append_ninth_to_thirteenth(storage, clock, outcome: str) -> ProgressEntry:
    """在已写到第 8 轮的 A 上，经结果不明的端口追加第 9～13 轮。"""
    second = await _write_through_8(ShortTermMemoryStore(storage, clock=clock))
    store = ShortTermMemoryStore(_UnconfirmedWrites(storage, outcome), clock=clock)
    return await store.append_entry(
        _WORKSPACE, "A", previous=second, interactions=_turns(9, 13), text="需要重跑"
    )


@pytest.mark.asyncio
async def test_unconfirmed_write_that_did_not_land_is_reported_as_a_write_failure(storage, clock):
    with pytest.raises(StorageWriteError):
        await _append_ninth_to_thirteenth(storage, clock, "lost")

    entries = await storage.list_entries(_WORKSPACE, "A")
    assert [(entry.entry_number, entry.last_position) for entry in entries] == [(1, 3), (2, 8)]


@pytest.mark.asyncio
async def test_unconfirmed_write_found_by_its_number_counts_as_written(storage, clock):
    written = await _append_ninth_to_thirteenth(storage, clock, "committed")

    assert (written.entry_number, written.last_position) == (3, 13)
    assert (await storage.list_entries(_WORKSPACE, "A"))[2:] == (written,)


@pytest.mark.asyncio
async def test_unconfirmed_write_whose_number_holds_another_entry_is_a_conflict(storage, clock):
    with pytest.raises(TopicConflictError) as raised:
        await _append_ninth_to_thirteenth(storage, clock, "taken")

    assert raised.value.details["reason"] == "progress_not_contiguous"
    assert raised.value.details["recorded_until"] == 9
    assert (await storage.get_entry(_WORKSPACE, "A", 3)).text == "另一个写作者"
