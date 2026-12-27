"""ShortTermMemoryStore：按话题库交付的整轮追加进展、按编号与范围读回、覆盖位置，以及开闭、冲突与 Workspace 隔离。

使用临时目录中的真实 SQLite；材料由同一临时目录中的真实话题库交付。关闭后重新打开代表重启。
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from hivememory.core.errors import StorageOfflineError, TopicConflictError, WorkspaceMismatchError
from hivememory.core.models import Interaction
from hivememory.memory_library.short_term.store import ShortTermMemoryStore
from hivememory.memory_library.topics.models import TopicInteraction
from hivememory.memory_library.topics.store import TopicStore
from tests.helpers.topics import make_background_interaction, make_interaction
from tests.helpers.workspace import make_workspace_identity

HERE = make_workspace_identity()
ELSEWHERE = make_workspace_identity(workspace_id="other_workspace")


class _Clock:
    now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> _Clock:
    return _Clock()


@pytest.fixture
def db_path(tmp_path) -> Path:
    return tmp_path / "short_term" / "progress.db"


@pytest.fixture
def topics(tmp_path) -> Iterator[TopicStore]:
    store = TopicStore(tmp_path / "topics")
    store.open()
    yield store
    store.close()


@pytest.fixture
def short(db_path, clock) -> Iterator[ShortTermMemoryStore]:
    store = ShortTermMemoryStore(db_path, clock=clock)
    store.open()
    yield store
    store.close()


def _deliver(topics: TopicStore, turns: list[Interaction]) -> tuple[str, list[TopicInteraction]]:
    """在新话题里依次写成这些整轮，返回话题与时间线上的记录。"""
    topic_id = topics.create_topic(HERE).topic_id
    rows = [topics.append_interaction(HERE, turn, topic_id)[0] for turn in turns]
    return topic_id, rows


def _turns(prefix: str, count: int) -> list[Interaction]:
    return [
        make_interaction(f"{prefix}{number}", f"第 {number} 轮") for number in range(1, count + 1)
    ]


# ---- 追加与读回 ----


def test_entries_follow_the_delivered_turns_and_continue_after_reopening(topics, short, clock):
    """编号从 1 连续，范围与首末交互取自材料，末事件取原序号；重开后从覆盖位置之后接着写。"""
    batch = [*_turns("a", 7), make_background_interaction("a8")]
    topic_id, rows = _deliver(topics, batch)

    first = short.append_entry(HERE, topic_id, rows[:4], text="定下评测方案")
    clock.now = 2000.0
    second = short.append_entry(HERE, topic_id, rows[4:], text="补测显存")

    assert (first.entry_number, first.first_position, first.last_position) == (1, 1, 4)
    assert (first.from_interaction_id, first.to_interaction_id) == ("a1", "a4")
    assert first.to_event_seq == 1
    assert (second.entry_number, second.first_position, second.last_position) == (2, 5, 8)
    assert (second.to_interaction_id, second.to_event_seq, second.written_at) == ("a8", 9, 2000.0)

    short.close()
    short.open()
    assert short.list_entries(HERE, topic_id) == (first, second)
    later = [topics.append_interaction(HERE, turn, topic_id)[0] for turn in _turns("b", 5)]
    third = short.append_entry(HERE, topic_id, later, text="发现输入版本不同")
    assert (third.entry_number, third.first_position, third.last_position) == (3, 9, 13)


@pytest.mark.parametrize(
    ("first_entry", "last_entry", "numbers"),
    [
        (None, None, [1, 2, 3]),
        (2, None, [2, 3]),
        (None, 2, [1, 2]),
        (-2, None, [2, 3]),
        (-1, -1, [3]),
        (-5, 1, [1]),
        (2, -2, [2]),
        (3, 1, []),
        (4, None, []),
        (None, -4, []),
    ],
)
def test_ranges_count_from_either_end(topics, short, first_entry, last_entry, numbers):
    """负数从末条向前数；超出已有编号的部分落空，倒置的区间为空。"""
    topic_id, rows = _deliver(topics, _turns("a", 3))
    for row in rows:
        short.append_entry(HERE, topic_id, [row], text=f"第 {row.position} 轮的进展")

    entries = short.list_entries(HERE, topic_id, first_entry=first_entry, last_entry=last_entry)

    assert [entry.entry_number for entry in entries] == numbers


def test_single_entry_is_read_by_number_from_either_end(topics, short):
    topic_id, rows = _deliver(topics, _turns("a", 2))
    first = short.append_entry(HERE, topic_id, rows[:1], text="第一段")
    second = short.append_entry(HERE, topic_id, rows[1:], text="第二段")

    assert short.get_entry(HERE, topic_id, 1) == first
    assert short.get_entry(HERE, topic_id, -1) == second
    assert short.get_entry(HERE, topic_id, 3) is None


@pytest.mark.parametrize(("first_entry", "last_entry"), [(0, None), (None, 0)])
def test_an_end_of_zero_is_rejected(topics, short, first_entry, last_entry):
    topic_id, _ = _deliver(topics, _turns("a", 1))

    with pytest.raises(ValueError):
        short.list_entries(HERE, topic_id, first_entry=first_entry, last_entry=last_entry)


def test_last_positions_cover_each_topic_and_zero_without_progress(topics, short):
    """空话题、只有原文没有进展的话题与不存在的话题都是 0，不能据此判断话题是否存在。"""
    written, rows = _deliver(topics, _turns("a", 8))
    short.append_entry(HERE, written, rows[:4], text="前半")
    short.append_entry(HERE, written, rows[4:], text="后半")
    unprocessed, _ = _deliver(topics, _turns("b", 2))
    empty = topics.create_topic(HERE).topic_id
    missing = "0c000000-0000-4000-8000-000000000003"

    assert short.last_positions(HERE, [written, unprocessed, empty, missing]) == {
        written: 8,
        unprocessed: 0,
        empty: 0,
        missing: 0,
    }
    assert short.list_entries(HERE, empty) == ()
    assert short.get_entry(HERE, empty, 1) is None


def test_asking_about_no_topics_reads_nothing(db_path):
    """空输入不访问数据库：连没有打开的库也直接回答。"""
    assert ShortTermMemoryStore(db_path).last_positions(HERE, []) == {}


# ---- 拒绝与冲突 ----


@pytest.mark.parametrize(
    ("pick", "text"),
    [
        (lambda a, b: [], "空的范围"),
        (lambda a, b: [a[0], b[1]], "夹杂其他话题"),
        (lambda a, b: [a[0], a[1], a[3]], "缺了一轮"),
        (lambda a, b: a[:2], "  "),
    ],
    ids=["empty", "other-topic", "missing-turn", "blank-text"],
)
def test_invalid_material_is_rejected_without_writing(topics, short, pick, text):
    topic_id, rows = _deliver(topics, _turns("a", 4))
    _, other = _deliver(topics, _turns("b", 2))

    with pytest.raises(ValueError):
        short.append_entry(HERE, topic_id, pick(rows, other), text=text)

    assert short.list_entries(HERE, topic_id) == ()


def test_a_stale_batch_is_a_conflict_and_changes_nothing(topics, short):
    """另一位写作者已经接上同一末端时，晚到的一批报告当前覆盖位置，已写成的范围不变。"""
    topic_id, rows = _deliver(topics, _turns("a", 8))
    first = short.append_entry(HERE, topic_id, rows[:4], text="前半")

    with pytest.raises(TopicConflictError) as caught:
        short.append_entry(HERE, topic_id, rows[:4], text="同一段的另一份")

    assert caught.value.details == {"reason": "progress_not_contiguous", "recorded_until": 4}
    assert short.list_entries(HERE, topic_id) == (first,)
    second = short.append_entry(HERE, topic_id, rows[4:], text="后半")
    assert second.entry_number == 2


def test_progress_belongs_to_the_workspace_that_wrote_it(topics, short):
    """另一个 Workspace 读、写同一话题的进展都被拒绝，错误中不带话题或进展。"""
    topic_id, rows = _deliver(topics, _turns("a", 4))
    first = short.append_entry(HERE, topic_id, rows[:2], text="前半")

    refused = [
        lambda: short.get_entry(ELSEWHERE, topic_id, 1),
        lambda: short.list_entries(ELSEWHERE, topic_id),
        lambda: short.list_entries(ELSEWHERE, topic_id, first_entry=-1),
        lambda: short.last_positions(ELSEWHERE, [topic_id]),
        lambda: short.append_entry(ELSEWHERE, topic_id, rows[2:], text="后半"),
    ]
    for operation in refused:
        with pytest.raises(WorkspaceMismatchError) as caught:
            operation()
        assert caught.value.details == {"resource": "progress"}

    assert short.list_entries(HERE, topic_id) == (first,)


# ---- 开闭 ----


def _foreign_database(path: Path) -> None:
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE progress_entries (topic_id TEXT, entry_number INTEGER)")
    connection.commit()
    connection.close()


def _newer_database(path: Path) -> None:
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA user_version = 99")
    connection.close()


@pytest.mark.parametrize(
    "prepare",
    [
        lambda path: path.write_bytes(b"not a database" * 100),
        _foreign_database,
        _newer_database,
    ],
    ids=["not-a-database", "unknown-tables", "other-version"],
)
def test_a_database_it_does_not_recognize_is_not_opened(db_path, prepare):
    """不是数据库、表不是它建的或格式版本不同时都拒绝打开，原文件不变。"""
    db_path.parent.mkdir(parents=True)
    prepare(db_path)
    before = db_path.read_bytes()

    with pytest.raises(StorageOfflineError):
        ShortTermMemoryStore(db_path).open()

    assert db_path.read_bytes() == before


def test_closed_store_answers_nothing(db_path, topics):
    """没有打开与已经关闭时都明确报告，不回答没有进展；可以重复关闭。"""
    topic_id, rows = _deliver(topics, _turns("a", 1))
    store = ShortTermMemoryStore(db_path)

    with pytest.raises(StorageOfflineError):
        store.list_entries(HERE, topic_id)
    store.open()
    store.append_entry(HERE, topic_id, rows, text="一轮")
    store.close()
    store.close()
    with pytest.raises(StorageOfflineError):
        store.append_entry(HERE, topic_id, rows, text="又一轮")
