"""话题时间线存储在真实文件与 SQLite 上的恢复与重建集成测试。

被测对象：``TopicStore`` 与文件存储协调原始记录文件与 SQLite 索引；故障在原始文件的同步与索引的读写处注入。
目录怎样定位与首次建库另有测试。
保护的契约：
- 关闭后重新打开，话题（含空话题）、元信息与时间线不变；
- 原始记录同步失败时不确认成功，索引进度不前移；恢复时完整的记录同步之后补入索引，重交不产生第二条
  记录；
- 原始记录同步成功、索引提交之前中断时，重新打开只补读未索引的尾部，重交返回原来的位置与接收时间；
- 新写、补读未索引的尾部、旧版本索引的升级与全量重建，从同一份原文得到同样的逐轮计量，估算量就是
  这一轮原文的估算；
- 只凭原始记录（删除索引或索引不可读）重建得到相同的话题、元信息、反查、范围原文、从原交互标识
  起的增量与末端，原始文件逐字节不变；等长但来自另一份原始记录的索引不被复用；重建中断时原来的
  索引不被替换；
- 文件末尾没有 LF 的残行被清除；已有完整换行的坏记录报告位置并保留原文，停止恢复；
- 首条建立记录属于另一个 Workspace 时拒绝打开，不改动任何文件；
- 索引与原文不符时停止使用这份索引，重建之后再读；
- 进度行完好而话题行或交互行缺失、多出时（提交被撕开），打开时重建索引，之后的建立、追加与重交不让
  原始记录自相矛盾；
- 正常重开、追加、重交与范围读取从原始文件取用的字节量不随无关的历史增长；只取归属的查询，无论
  命中与否，以及话题概况、增量、末端与按范围取计量都不读原始文件；恢复不了时只取归属的查询报告读取失败，
  不回答“没有收下”；
- 近期话题表读不出时单独标明，与索引恢复不了区分开；它写不进时报告没有写成，时间线照常可读写，两种故障
  过去之后都仍是上一次写成的顺序。
"""

from __future__ import annotations

import shutil
import sqlite3
from contextlib import closing
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from hivememory.core.errors import StorageReadError, StorageWriteError, WorkspaceMismatchError
from hivememory.core.models import (
    InteractionMeasure,
    Topic,
    TurnEvent,
    WorkspaceAssetRef,
    WorkspaceIdentity,
    estimate_turn_tokens,
)
from hivememory.memory_library.topics import SingleTopicStorage, TopicStore
from hivememory.memory_library.topics.directory import INDEX_FILE, RECORDS_FILE
from hivememory.memory_library.topics.index import TopicIndex
from hivememory.memory_library.topics.records import RecordFile, encode_record
from tests.helpers.sessions import make_interaction
from tests.helpers.topics import FakeClock
from tests.helpers.workspace import make_identity_scope

_WORKSPACE = make_identity_scope(user_id="u1", workspace_id="workspace-a").workspace_identity
_OTHER = make_identity_scope(user_id="u2", workspace_id="workspace-b").workspace_identity
_REQUEST = "帮我比较两套部署方案"


class _ReadCounter:
    """统计从原始文件取用的字节：逐行扫描与按位置读取分开计。"""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.scanned = 0
        self.located = 0
        read_at, read_line, iter_lines = (
            RecordFile.read_at,
            RecordFile.read_line,
            RecordFile.iter_lines,
        )

        def counted_read_at(file: RecordFile, offset: int, length: int) -> bytes:
            data = read_at(file, offset, length)
            self.located += len(data)
            return data

        def counted_read_line(file: RecordFile, offset: int) -> bytes:
            data = read_line(file, offset)
            self.located += len(data)
            return data

        def counted_iter_lines(file: RecordFile, start: int):
            for offset, line in iter_lines(file, start):
                self.scanned += len(line)
                yield offset, line

        monkeypatch.setattr(RecordFile, "read_at", counted_read_at)
        monkeypatch.setattr(RecordFile, "read_line", counted_read_line)
        monkeypatch.setattr(RecordFile, "iter_lines", counted_iter_lines)

    def reset(self) -> None:
        self.scanned = self.located = 0


def _rich_interaction(interaction_id: str, session_id: str, **fields: Any):
    """带思考、工具调用（一个有结局、一个没有记录结局）、多行中文与附件引用的一轮。"""
    events = [
        TurnEvent(kind="user_message", sequence=0, content=f"{interaction_id} 的请求\n第二行"),
        TurnEvent(kind="thought", sequence=1, content="先读文档", response_index=1),
        TurnEvent(
            kind="tool_call",
            sequence=2,
            content="",
            response_index=1,
            action_id="a1",
            tool_name="Read",
            tool_args={"path": "部署.md"},
            status="success",
            result="方案甲\n方案乙",
        ),
        TurnEvent(
            kind="tool_call",
            sequence=3,
            content="",
            response_index=1,
            action_id="a2",
            tool_name="Bash",
        ),
        TurnEvent(kind="assistant_message", sequence=5, content="结论", response_index=2),
    ]
    return make_interaction(
        interaction_id,
        session_id=session_id,
        turn_events=events,
        used_attachments=(WorkspaceAssetRef(token=f"tok-{interaction_id}", asset_id="doc"),),
        **fields,
    )


def _open(
    directory: Path,
    workspace: WorkspaceIdentity = _WORKSPACE,
    *,
    clock: FakeClock | None = None,
    **options: bool,
) -> TopicStore:
    """打开给定目录中的话题库；``create`` 时在尚不存在的目录中建库，``rebuild_index`` 时重建索引。"""
    storage = SingleTopicStorage(directory, workspace, **options)
    store = TopicStore(storage, clock=clock or FakeClock())
    store.open()
    return store


def _indexed_bytes(directory: Path) -> int:
    with closing(TopicIndex.open(directory / INDEX_FILE)) as index:
        return index.progress.indexed_offset


def _build(directory: Path, clock: FakeClock, *, with_interactions: bool = True) -> TopicStore:
    """建立 X、Y 两个话题；交错追加 I1～I4，中间夹着 X 的命名结果。"""
    store = _open(directory, clock=clock, create=True)
    store.create_topic(_WORKSPACE, "X", _REQUEST)
    clock.now += 1
    store.create_topic(_WORKSPACE, "Y", "")
    if with_interactions:
        for topic_id, interaction in [
            ("X", _rich_interaction("I1", "甲")),
            ("Y", _rich_interaction("I2", "甲")),
            ("X", _rich_interaction("I3", "乙", started_at=50.0)),
        ]:
            clock.now += 1
            store.append(_WORKSPACE, topic_id, interaction)
        store.update_metadata(
            _WORKSPACE,
            "X",
            seen_title="新建话题",
            seen_summary=_REQUEST,
            topic_title="部署方案比较",
            topic_summary="比较两套方案",
        )
        clock.now += 1
        store.append(_WORKSPACE, "X", _rich_interaction("I4", "甲"))
    return store


def _snapshot(store: TopicStore) -> dict[str, Any]:
    """话题、元信息、反查结果、各话题的全部原文，以及从开头和每一轮收下的交互之后的增量与末端。"""
    overviews, end = store.list_topics(_WORKSPACE)
    ids = ["I1", "I2", "I3", "I4"]
    received = [i for i in ids if store.topic_of_interaction(_WORKSPACE, i) is not None]
    return {
        "topics": overviews,
        "lookups": {i: store.lookup(_WORKSPACE, i) for i in ids},
        "turns": {o.topic.topic_id: store.read(_WORKSPACE, o.topic.topic_id) for o in overviews},
        "changes": {i: store.list_topics_changed_after(_WORKSPACE, i) for i in [None, *received]},
        "end": end,
    }


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def directory(tmp_path) -> Path:
    return tmp_path / "timeline"


def test_reopening_keeps_empty_topics_metadata_and_timelines(directory, clock):
    with closing(_build(directory, clock, with_interactions=False)) as store:
        empty = _snapshot(store)
    with closing(_open(directory, clock=clock)) as store:
        assert _snapshot(store) == empty
        assert [o.interaction_count for o in empty["topics"]] == [0, 0]
        store.update_metadata(
            _WORKSPACE,
            "X",
            seen_title="新建话题",
            seen_summary=_REQUEST,
            topic_title="t",
            topic_summary="s",
        )
        store.append(_WORKSPACE, "X", _rich_interaction("I1", "甲"))
        filled = _snapshot(store)

    with closing(_open(directory, clock=clock)) as store:
        assert _snapshot(store) == filled
        assert store.create_topic(_WORKSPACE, "X", _REQUEST).topic_title == "t"


def test_sync_failure_is_not_confirmed_and_the_record_is_indexed_after_recovery(
    directory, clock, monkeypatch
):
    store = _build(directory, clock)
    indexed = _indexed_bytes(directory)
    clock.now = 500.0
    sync = RecordFile.sync

    def failing_sync(file: RecordFile) -> None:
        raise OSError("injected sync failure")

    monkeypatch.setattr(RecordFile, "sync", failing_sync)
    with pytest.raises(StorageWriteError) as error:
        store.append(_WORKSPACE, "X", _rich_interaction("I5", "丙"))

    assert error.value.details == {"stage": "sync", "record_may_be_written": True}
    assert (directory / RECORDS_FILE).read_bytes().count(b'"interaction_id":"I5"') == 1
    # 同步仍然失败时，恢复不启用补出的记录，下一次读写照样先恢复；只取归属的查询报告读取失败，
    # 不把可能已经写成的一轮当作没有收下。
    with pytest.raises(StorageReadError) as recovery:
        store.append(_WORKSPACE, "X", _rich_interaction("I5", "丙"))
    assert recovery.value.details == {"stage": "recover"}
    with pytest.raises(StorageReadError):
        store.topic_of_interaction(_WORKSPACE, "I5")
    with closing(TopicIndex.open(directory / INDEX_FILE)) as index:
        assert index.progress.indexed_offset == indexed

    monkeypatch.setattr(RecordFile, "sync", sync)
    clock.now = 600.0
    placed, appended = store.append(_WORKSPACE, "X", _rich_interaction("I5", "丙"))

    # 同步失败之前整行已经写下，恢复之后它算已经收下，重交不再新增。
    assert (placed.position, placed.received_at, appended) == (4, 500.0, False)
    assert store.topic_of_interaction(_WORKSPACE, "I5") == "X"
    assert (directory / RECORDS_FILE).read_bytes().count(b'"interaction_id":"I5"') == 1
    assert _indexed_bytes(directory) == (directory / RECORDS_FILE).stat().st_size
    store.close()


def test_interruption_before_the_index_commit_is_caught_up_from_the_tail(
    directory, clock, monkeypatch
):
    store = _build(directory, clock)
    indexed = _indexed_bytes(directory)
    clock.now = 500.0
    set_progress = TopicIndex.set_progress

    def interrupted(index: TopicIndex, progress: Any) -> None:
        raise sqlite3.OperationalError("injected interruption")

    monkeypatch.setattr(TopicIndex, "set_progress", interrupted)
    with pytest.raises(StorageWriteError) as error:
        store.append(_WORKSPACE, "X", _rich_interaction("I5", "丙"))
    monkeypatch.setattr(TopicIndex, "set_progress", set_progress)
    store.close()
    assert error.value.details == {"stage": "index", "record_may_be_written": True}

    reads = _ReadCounter(monkeypatch)
    store = _open(directory, clock=clock)
    size = (directory / RECORDS_FILE).stat().st_size

    assert reads.scanned == size - indexed
    clock.now = 600.0
    placed, appended = store.append(_WORKSPACE, "X", _rich_interaction("I5", "丙"))
    assert (placed.position, placed.received_at, appended) == (4, 500.0, False)
    assert (directory / RECORDS_FILE).stat().st_size == size
    store.close()


@pytest.mark.parametrize("with_interactions", [False, True], ids=["empty-topics", "replayed"])
@pytest.mark.parametrize("damage", ["deleted", "unreadable"])
def test_index_is_rebuilt_from_the_records_alone(directory, clock, with_interactions, damage):
    with closing(_build(directory, clock, with_interactions=with_interactions)) as store:
        before = _snapshot(store)
    records = (directory / RECORDS_FILE).read_bytes()
    if damage == "deleted":
        (directory / INDEX_FILE).unlink()
    else:
        (directory / INDEX_FILE).write_bytes(b"\x00not an index" * 512)

    with closing(_open(directory, clock=clock)) as store:
        assert _snapshot(store) == before
        assert _indexed_bytes(directory) == len(records)

    assert (directory / RECORDS_FILE).read_bytes() == records


def test_explicit_rebuild_gives_the_same_answers(directory, clock):
    with closing(_build(directory, clock)) as store:
        before = _snapshot(store)

    with closing(_open(directory, rebuild_index=True)) as store:
        assert _snapshot(store) == before


def test_same_length_index_of_other_records_is_not_reused(tmp_path, clock):
    """另一份原始记录长度相同、索引进度也落在 LF 之后，但首条记录不同，索引不能复用。"""
    ours, theirs = tmp_path / "ours", tmp_path / "theirs"
    for path, topic_id in ((ours, "X1"), (theirs, "Y1")):
        with closing(_open(path, clock=clock, create=True)) as store:
            store.create_topic(_WORKSPACE, topic_id, _REQUEST)
    shutil.copyfile(theirs / INDEX_FILE, ours / INDEX_FILE)
    assert (ours / RECORDS_FILE).stat().st_size == (theirs / RECORDS_FILE).stat().st_size

    with closing(_open(ours)) as store:
        assert [o.topic.topic_id for o in store.list_topics(_WORKSPACE)[0]] == ["X1"]


def test_interrupted_rebuild_keeps_the_previous_index(directory, clock, monkeypatch):
    with closing(_build(directory, clock)) as store:
        before = _snapshot(store)
    index_bytes = (directory / INDEX_FILE).read_bytes()
    add = TopicIndex.add
    calls = 0

    def interrupted_add(index: TopicIndex, *args: Any) -> None:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise KeyboardInterrupt
        add(index, *args)

    monkeypatch.setattr(TopicIndex, "add", interrupted_add)
    with pytest.raises(KeyboardInterrupt):
        _open(directory, rebuild_index=True)
    monkeypatch.setattr(TopicIndex, "add", add)

    assert (directory / INDEX_FILE).read_bytes() == index_bytes
    assert sorted(path.name for path in directory.iterdir()) == sorted(
        [INDEX_FILE, RECORDS_FILE, "store.lock"]
    )
    with closing(_open(directory, clock=clock)) as store:
        assert _snapshot(store) == before


def _measures(store: TopicStore) -> dict[str, tuple[InteractionMeasure, ...]]:
    """各个非空话题从第 1 轮到末轮的计量。"""
    return {
        o.topic.topic_id: store.read_measures(_WORKSPACE, o.topic.topic_id, 1, o.interaction_count)
        for o in store.list_topics(_WORKSPACE)[0]
        if o.interaction_count
    }


def test_measures_are_the_same_whichever_way_the_turns_were_indexed(directory, clock, monkeypatch):
    """I1～I4 经正常追加写进索引，I5 的索引提交被打断、重新打开时从尾部补读；之后把索引标成旧版本
    再打开（升级时重建），最后显式重建。四种途径给出同样的计量，估算量都来自各轮的原文。"""
    store = _build(directory, clock)
    written = _measures(store)

    def interrupted(index: TopicIndex, progress: Any) -> None:
        raise sqlite3.OperationalError("injected interruption")

    clock.now = 500.0
    with monkeypatch.context() as patch:
        patch.setattr(TopicIndex, "set_progress", interrupted)
        with pytest.raises(StorageWriteError):
            store.append(_WORKSPACE, "X", _rich_interaction("I5", "丙"))
    store.close()

    with closing(_open(directory, clock=clock)) as store:
        caught_up = _measures(store)
        turns = {topic_id: store.read(_WORKSPACE, topic_id) for topic_id in caught_up}
    _execute(directory, "PRAGMA user_version = 2")
    with closing(_open(directory, clock=clock)) as store:
        upgraded = _measures(store)
    with closing(_open(directory, rebuild_index=True)) as store:
        rebuilt = _measures(store)

    assert caught_up["X"][:3] == written["X"]
    assert caught_up["Y"] == written["Y"]
    assert upgraded == rebuilt == caught_up
    assert {
        topic_id: [(m.position, m.received_at, m.estimated_tokens) for m in measures]
        for topic_id, measures in caught_up.items()
    } == {
        topic_id: [
            (t.position, t.received_at, estimate_turn_tokens(t.interaction.turn_events))
            for t in placed
        ]
        for topic_id, placed in turns.items()
    }


def test_partial_last_line_is_cleared(directory, clock):
    with closing(_build(directory, clock)) as store:
        before = _snapshot(store)
    records = (directory / RECORDS_FILE).read_bytes()
    with (directory / RECORDS_FILE).open("ab") as file:
        file.write(b'{"format_version":1,"kind":"interaction","topic_id":"X","posi')

    with closing(_open(directory, clock=clock)) as store:
        assert _snapshot(store) == before
        assert (directory / RECORDS_FILE).read_bytes() == records
        assert store.append(_WORKSPACE, "X", _rich_interaction("I5", "丙"))[0].position == 4


_BROKEN = b'{"format_version":1,"kind":"broken"}\n'
_OTHER_TOPIC = encode_record(Topic.create("Z", _OTHER, created_at=1.0, initial_request=""))


@pytest.mark.parametrize(
    ("at_line", "bad"),
    [(3, _BROKEN), (None, _BROKEN), (None, _OTHER_TOPIC)],
    ids=["middle-rebuild", "tail-catch-up", "topic-of-another-workspace"],
)
def test_complete_bad_line_stops_recovery_and_keeps_the_records(directory, clock, at_line, bad):
    """坏行在文件中部时进度之前的字节变了，从头重建；在索引进度之后时补读尾部，两条路径同样停下。
    能解码、却属于另一个 Workspace 的建立记录同样是坏行。"""
    _build(directory, clock).close()
    lines = (directory / RECORDS_FILE).read_bytes().splitlines(keepends=True)
    at_line = len(lines) if at_line is None else at_line
    damaged = b"".join(lines[:at_line]) + bad + b"".join(lines[at_line:])
    (directory / RECORDS_FILE).write_bytes(damaged)

    with pytest.raises(StorageReadError) as error:
        _open(directory, clock=clock)

    assert error.value.details == {
        "stage": "recover",
        "reason": "invalid_record",
        "offset": len(b"".join(lines[:at_line])),
    }
    assert (directory / RECORDS_FILE).read_bytes() == damaged


def test_records_of_another_workspace_are_not_opened(directory, clock):
    _build(directory, clock).close()
    files = {path.name: path.read_bytes() for path in directory.iterdir()}

    with pytest.raises(WorkspaceMismatchError):
        _open(directory, _OTHER, clock=clock)

    assert {path.name: path.read_bytes() for path in directory.iterdir()} == files


def test_index_that_disagrees_with_the_records_is_rebuilt_before_reading(directory, clock):
    with closing(_build(directory, clock)) as store:
        before = store.read(_WORKSPACE, "X", 2, 3)
        i1 = store.lookup(_WORKSPACE, "I1")
    # I3 的索引行指向 I1 完整的一行：能解码，但交互标识、位置与接收时间都对不上。
    lines = (directory / RECORDS_FILE).read_bytes().splitlines(keepends=True)
    [i1_line] = [line for line in lines if b'"interaction_id":"I1"' in line]
    i1_offset = len(b"".join(lines[: lines.index(i1_line)]))
    with closing(sqlite3.connect(directory / INDEX_FILE)) as connection, connection:
        connection.execute(
            "UPDATE interactions SET record_offset = ?, record_length = ? "
            "WHERE interaction_id = 'I3'",
            (i1_offset, len(i1_line)),
        )

    with closing(_open(directory, clock=clock)) as store:
        assert store.read(_WORKSPACE, "X", 2, 3) == before
        assert store.lookup(_WORKSPACE, "I1") == i1


def _execute(directory: Path, statement: str, parameters: tuple[Any, ...] = ()) -> None:
    with closing(sqlite3.connect(directory / INDEX_FILE)) as connection, connection:
        connection.execute(statement, parameters)


def _without_last_turn_row(directory: Path, clock: FakeClock) -> None:
    _execute(directory, "DELETE FROM interactions WHERE interaction_id = 'I4'")


def _without_topic_row(directory: Path, clock: FakeClock) -> None:
    _execute(directory, "DELETE FROM topics WHERE topic_id = 'Y'")


def _progress_behind_rows(directory: Path, clock: FakeClock) -> None:
    """I5 的行已经提交，进度行却停在 I5 之前。"""
    with closing(sqlite3.connect(directory / INDEX_FILE)) as connection:
        earlier = connection.execute("SELECT * FROM progress").fetchone()
    with closing(_open(directory, clock=clock)) as store:
        store.append(_WORKSPACE, "X", _rich_interaction("I5", "丙"))
    placeholders = ", ".join("?" * len(earlier))
    _execute(directory, f"INSERT OR REPLACE INTO progress VALUES ({placeholders})", earlier)


@pytest.mark.parametrize(
    ("tear", "x_turns"),
    [
        (_without_last_turn_row, ["I1", "I3", "I4"]),
        (_without_topic_row, ["I1", "I3", "I4"]),
        (_progress_behind_rows, ["I1", "I3", "I4", "I5"]),
    ],
    ids=["missing-interaction-row", "missing-topic-row", "rows-ahead-of-progress"],
)
def test_index_rows_torn_from_the_progress_are_rebuilt_before_writing(
    directory, clock, tear, x_turns
):
    """缺行的索引会把写过的话题或交互当作没有写过：重交被写成新的一轮、已有话题被再建立一次、新一轮
    占用已有的位置，原始记录从此无法重建。进度的首行与末尾哈希都对得上时，行数要与进度记下的相符。"""
    _build(directory, clock).close()
    tear(directory, clock)
    records = (directory / RECORDS_FILE).read_bytes()

    with closing(_open(directory, clock=clock)) as store:
        assert [p.interaction.interaction_id for p in store.read(_WORKSPACE, "X")] == x_turns
        store.create_topic(_WORKSPACE, "Y", "")
        store.append(_WORKSPACE, "X", _rich_interaction("I4", "甲"))
        assert (directory / RECORDS_FILE).read_bytes() == records
        placed, _ = store.append(_WORKSPACE, "X", _rich_interaction("I9", "甲"))

    assert placed.position == len(x_turns) + 1
    with closing(_open(directory, rebuild_index=True)) as store:
        assert [p.position for p in store.read(_WORKSPACE, "X")] == list(range(1, len(x_turns) + 2))


def _failing(*_args: Any) -> None:
    raise sqlite3.OperationalError("injected index failure")


def test_an_unreadable_recent_table_is_told_apart_from_a_failed_recovery(
    directory, clock, monkeypatch
):
    with closing(_build(directory, clock)) as store:
        store.save_recent_topic_ids(_WORKSPACE, ("Y", "X"))

        with monkeypatch.context() as broken:
            broken.setattr(TopicIndex, "recent_topic_ids", _failing)
            with pytest.raises(StorageReadError) as table:
                store.recent_topic_ids(_WORKSPACE)
            # 上一次失败之后要先恢复索引；恢复不了时，时间线同样读不出，不能算作只有这张表的故障。
            broken.setattr(TopicIndex, "open", _failing)
            with pytest.raises(StorageReadError) as recovery:
                store.recent_topic_ids(_WORKSPACE)
            # 保存没有别的结果可以交回：恢复不了也只是这张表没有写成。
            with pytest.raises(StorageWriteError) as unsaved:
                store.save_recent_topic_ids(_WORKSPACE, ("X", "Y"))

        assert table.value.details == {"stage": "recent_topics"}
        assert recovery.value.details == {"stage": "recover"}
        assert unsaved.value.details == {"stage": "recent_topics", "record_may_be_written": False}
        assert store.recent_topic_ids(_WORKSPACE) == ("Y", "X")


def test_an_unsaved_recent_table_leaves_the_timeline_and_the_last_saved_order(
    directory, clock, monkeypatch
):
    # 另一连接持有读锁，允许写事务开始，只在提交时产生 SQLITE_BUSY。立即报错，避免等待超时。
    monkeypatch.setattr(sqlite3, "connect", partial(sqlite3.connect, timeout=0))
    with closing(_build(directory, clock)) as store:
        before = _snapshot(store)
        store.save_recent_topic_ids(_WORKSPACE, ("Y", "X"))

        with closing(sqlite3.connect(directory / INDEX_FILE)) as reader:
            reader.execute("BEGIN")
            assert TopicIndex(reader).recent_topic_ids() == ["Y", "X"]
            with pytest.raises(StorageWriteError) as error:
                store.save_recent_topic_ids(_WORKSPACE, ("X", "Y"))

        assert error.value.details == {"stage": "recent_topics", "record_may_be_written": False}
        assert _snapshot(store) == before
        assert store.recent_topic_ids(_WORKSPACE) == ("Y", "X")
        placed, appended = store.append(_WORKSPACE, "X", make_interaction("I5"))
        assert appended
        assert store.lookup(_WORKSPACE, "I5") == placed


def test_bytes_read_do_not_grow_with_unrelated_history(tmp_path, monkeypatch):
    """同一组目标交互，第二份目录在它们之前和之间夹着大量无关轮次。"""
    padding = "无关的长篇讨论" * 1000

    def replay(directory: Path, unrelated_rounds: int) -> Path:
        clock = FakeClock()
        with closing(_open(directory, clock=clock, create=True)) as store:
            store.create_topic(_WORKSPACE, "X", _REQUEST)
            store.create_topic(_WORKSPACE, "noise", "")
            for target in ("I1", "I2", "I3"):
                for n in range(unrelated_rounds):
                    store.append(
                        _WORKSPACE, "noise", make_interaction(f"{target}-noise-{n}", padding)
                    )
                store.append(_WORKSPACE, "X", _rich_interaction(target, "甲"))
        return directory

    small = replay(tmp_path / "small", 0)
    large = replay(tmp_path / "large", 15)
    assert (large / RECORDS_FILE).stat().st_size > 20 * (small / RECORDS_FILE).stat().st_size
    reads = _ReadCounter(monkeypatch)

    def measure(directory: Path) -> dict[str, tuple[int, int]]:
        measured: dict[str, tuple[int, int]] = {}
        reads.reset()
        store = _open(directory)
        measured["reopen"] = (reads.scanned, reads.located)
        for name, operation in [
            ("redeliver", lambda: store.append(_WORKSPACE, "X", _rich_interaction("I2", "甲"))),
            ("range", lambda: store.read(_WORKSPACE, "X", 2, 3)),
            ("attribution", lambda: store.topic_of_interaction(_WORKSPACE, "I2")),
            ("unknown", lambda: store.topic_of_interaction(_WORKSPACE, "never-delivered")),
            ("overviews", lambda: store.list_topics(_WORKSPACE)),
            ("changes", lambda: store.list_topics_changed_after(_WORKSPACE, "I1")),
            ("measures", lambda: store.read_measures(_WORKSPACE, "X", 1, 3)),
            ("append", lambda: store.append(_WORKSPACE, "X", make_interaction("I4"))),
        ]:
            reads.reset()
            operation()
            measured[name] = (reads.scanned, reads.located)
        store.close()
        return measured

    on_small, on_large = measure(small), measure(large)
    first_line = len((large / RECORDS_FILE).read_bytes().split(b"\n", 1)[0]) + 1

    assert on_large["redeliver"] == on_small["redeliver"]
    assert on_large["range"] == on_small["range"]
    assert on_large["attribution"] == on_large["unknown"] == (0, 0)
    assert on_large["overviews"] == on_large["changes"] == (0, 0)
    assert on_large["measures"] == (0, 0)
    assert on_large["reopen"][0] == 0
    assert on_large["reopen"][1] <= first_line + 4096
    assert on_large["append"][0] == 0
    assert on_large["append"][1] <= 4096
