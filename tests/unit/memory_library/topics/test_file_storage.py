"""TopicStore 的文件与索引：原文与索引的往返、写入中断后的恢复，以及原文异常时只停用受影响的话题。

经 MemoryLibrary 开闭，使用临时目录中的真实文件与 SQLite；关闭后重新打开代表进程重启。需要固定
话题标识的样例在开馆之前直接写下话题文件。
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID

import pytest

from hivememory.config.patchouli import MemoryLibraryConfig, TopicStorageConfig
from hivememory.core.errors import (
    ResourceNotFoundError,
    StorageOfflineError,
    StorageReadError,
    StorageWriteError,
    TopicConflictError,
)
from hivememory.memory_library.library import MemoryLibrary
from hivememory.memory_library.topics import store as topic_store
from hivememory.memory_library.topics.models import Topic, TopicInteraction
from hivememory.memory_library.topics.records import encode_record
from hivememory.memory_library.topics.store import TopicStore
from tests.helpers.topics import (
    TOPIC_A,
    TOPIC_B,
    make_background_interaction,
    make_interaction,
    make_topic,
)
from tests.helpers.workspace import make_workspace_identity

pytestmark = pytest.mark.asyncio

HERE = make_workspace_identity()
ELSEWHERE = make_workspace_identity(workspace_id="other_workspace")
TOPIC_C = "0c000000-0000-4000-8000-000000000003"


@pytest.fixture
def root(tmp_path) -> Path:
    """话题目录，首次开馆之前不存在。"""
    return tmp_path / "data" / "topics"


@asynccontextmanager
async def _opened(root: Path) -> AsyncIterator[TopicStore]:
    library = MemoryLibrary(MemoryLibraryConfig(topics=TopicStorageConfig(root_dir=str(root))))
    store = library.add_topics()
    try:
        await library.open()
        yield store
    finally:
        await library.close()


def _seed(root: Path, *topics: Topic) -> None:
    """开馆之前直接写下这些话题的首行。"""
    root.mkdir(parents=True, exist_ok=True)
    for topic in topics:
        _file(root, topic.topic_id).write_bytes(encode_record(topic))


async def _populate(root: Path) -> dict[str, TopicInteraction]:
    """话题 A 有 a1、a2 两轮，话题 B 有 b1 一轮，交错写入；返回首次写成的记录。"""
    _seed(root, make_topic(TOPIC_A, topic_summary="看看报错"), make_topic(TOPIC_B))
    records = {}
    async with _opened(root) as store:
        for topic_id, interaction in [
            (TOPIC_A, make_interaction("a1")),
            (TOPIC_B, make_interaction("b1")),
            (TOPIC_A, make_background_interaction("a2")),
        ]:
            records[interaction.interaction_id], _ = store.append_interaction(
                HERE, interaction, topic_id
            )
    return records


def _file(root: Path, topic_id: str) -> Path:
    return root / f"{topic_id}.jsonl"


def _topic_files(root: Path) -> list[str]:
    return sorted(path.stem for path in root.glob("*.jsonl"))


def _line(topic_id: str, position: int, interaction_id: str) -> bytes:
    return encode_record(
        TopicInteraction(
            topic_id=topic_id,
            position=position,
            received_at=1.0,
            interaction=make_interaction(interaction_id),
        )
    )


def _append_bytes(path: Path, content: bytes) -> None:
    with open(path, "ab") as file:
        file.write(content)


def _replace(path: Path, old: bytes, new: bytes) -> None:
    """等长替换第一处匹配。"""
    content = path.read_bytes()
    assert len(old) == len(new) and old in content
    path.write_bytes(content.replace(old, new, 1))


def _reason(operation) -> str:
    with pytest.raises(StorageReadError) as caught:
        operation()
    return caught.value.details["reason"]


def _assert_disabled(store: TopicStore, topic_id: str, reason: str) -> None:
    """取得、按位置读取、登记与追加都报告同一个原因。"""
    assert _reason(lambda: store.get_topic(HERE, topic_id)) == reason
    assert _reason(lambda: store.get_interactions(HERE, topic_id, 1, 1)) == reason
    assert _reason(lambda: store.register_interaction(HERE, "new", topic_id)) == reason
    turn = make_interaction("new")
    assert _reason(lambda: store.append_interaction(HERE, turn, topic_id)) == reason


# ---- 往返 ----


@pytest.mark.parametrize("summary", ["", "帮我看看这个报错"])
async def test_topic_without_turns_survives_reopening(root, summary):
    async with _opened(root) as store:
        topic = store.create_topic(HERE, summary=summary)

    async with _opened(root) as store:
        assert store.get_topic(HERE, topic.topic_id) == topic


async def test_turns_are_read_back_unchanged_after_reopening(root):
    """包括没有用户消息、事件序号有间隔、来源时间未知并带附件引用的一轮；逐轮按标识读与按位置读一段相同。"""
    records = await _populate(root)

    async with _opened(root) as store:
        assert {key: store.get_interaction(HERE, key) for key in records} == records
        assert store.get_interactions(HERE, TOPIC_A, 1, 2) == (records["a1"], records["a2"])
        following, _ = store.append_interaction(HERE, make_interaction("a3"), TOPIC_A)
    assert following.position == 3


async def test_each_file_is_a_complete_topic_and_restores_the_index(root):
    """单独读一份文件就能得到建立信息与逐轮原文；索引移除后从这些文件恢复。"""
    records = await _populate(root)

    created, *turns = [
        json.loads(line) for line in _file(root, TOPIC_A).read_text("utf-8").splitlines()
    ]
    assert (created["kind"], created["topic_summary"]) == ("created", "看看报错")
    assert created["workspace_identity"]["workspace_id"] == HERE.workspace_id
    assert [(turn["position"], turn["interaction"]["interaction_id"]) for turn in turns] == [
        (1, "a1"),
        (2, "a2"),
    ]
    assert turns[0]["interaction"]["turn_events"][0]["content"] == "问题"

    (root / "index.db").unlink()
    async with _opened(root) as store:
        assert store.get_topic(HERE, TOPIC_A) == make_topic(TOPIC_A, topic_summary="看看报错")
        assert {key: store.get_interaction(HERE, key) for key in records} == records
        assert store.scan_timelines(HERE)[1] == {TOPIC_A: 2, TOPIC_B: 1}
        following, _ = store.append_interaction(HERE, make_interaction("a3"), TOPIC_A)
    assert following.position == 3


async def test_redelivery_and_conflict_leave_the_files_unchanged(root):
    """原文只经同一个追加入口写下：重交与内容冲突都不改变文件，下一轮接在末位之后。"""
    await _populate(root)
    before = {topic_id: _file(root, topic_id).read_bytes() for topic_id in (TOPIC_A, TOPIC_B)}

    async with _opened(root) as store:
        store.append_interaction(HERE, make_interaction("a1"), TOPIC_B)
        with pytest.raises(TopicConflictError):
            store.append_interaction(HERE, make_interaction("a1", "换了一个问题"), TOPIC_A)
        assert {topic_id: _file(root, topic_id).read_bytes() for topic_id in before} == before
        record, _ = store.append_interaction(HERE, make_interaction("a3"), TOPIC_A)
    assert record.position == 3


# ---- 写入中断 ----


def _fail_sync(patch: pytest.MonkeyPatch) -> None:
    def fail(descriptor):
        raise OSError("sync failed")

    patch.setattr(topic_store.os, "fsync", fail)


def _write_half(patch: pytest.MonkeyPatch) -> None:
    def fail(file, line):
        file.write(line[: len(line) // 2])
        raise OSError("disk full")

    patch.setattr(topic_store, "write_line", fail)


@pytest.mark.parametrize("restart", [False, True], ids=["same-process", "after-restart"])
async def test_half_written_turn_was_never_received(root, restart):
    """没有写完的半行被截掉，同一轮重交时重新写在原来的位置。"""
    _seed(root, make_topic(TOPIC_A))
    async with _opened(root) as store:
        before = _file(root, TOPIC_A).read_bytes()
        with pytest.MonkeyPatch.context() as patch:
            _write_half(patch)
            with pytest.raises(StorageWriteError) as caught:
                store.append_interaction(HERE, make_interaction("i1"), TOPIC_A)
        assert caught.value.details["stage"] == "append"
        assert len(_file(root, TOPIC_A).read_bytes()) > len(before)
        if not restart:
            assert store.get_interaction(HERE, "i1") is None
    async with _opened(root) as store:
        assert _file(root, TOPIC_A).read_bytes() == before
        record, appended = store.append_interaction(HERE, make_interaction("i1"), TOPIC_A)

    assert (record.position, appended) == (1, True)


@pytest.mark.parametrize("restart", [False, True], ids=["same-process", "after-restart"])
async def test_whole_creation_line_becomes_an_empty_topic(root, restart):
    """建立行已经写完、同步失败：恢复后可见这个空话题；再次建立另起一个，不沿用它。"""
    async with _opened(root) as store:
        with pytest.MonkeyPatch.context() as patch:
            _fail_sync(patch)
            with pytest.raises(StorageWriteError):
                store.create_topic(HERE, summary="看看报错")
        [left] = _topic_files(root)
        if not restart:
            again = store.create_topic(HERE)
    if restart:
        async with _opened(root) as store:
            again = store.create_topic(HERE)

    async with _opened(root) as store:
        assert store.get_topic(HERE, left).topic_summary == "看看报错"
        assert store.get_topic(HERE, again.topic_id) == again
    assert again.topic_id != left


@pytest.mark.parametrize("restart", [False, True], ids=["same-process", "after-restart"])
async def test_half_creation_line_never_becomes_a_topic(root, restart):
    """建立行只写了一部分：这个文件不成为话题，原样留在目录；再次建立另起一个。"""
    async with _opened(root) as store:
        with pytest.MonkeyPatch.context() as patch:
            _write_half(patch)
            with pytest.raises(StorageWriteError):
                store.create_topic(HERE)
        [left] = _topic_files(root)
        partial = _file(root, left).read_bytes()
        if not restart:
            again = store.create_topic(HERE)
    if restart:
        async with _opened(root) as store:
            again = store.create_topic(HERE)

    async with _opened(root) as store:
        with pytest.raises(ResourceNotFoundError):
            store.get_topic(HERE, left)
        assert store.get_topic(HERE, again.topic_id) == again
    assert _file(root, left).read_bytes() == partial


# ---- 开库只比较长度，用到时才核对内容 ----


async def test_clean_reopening_opens_no_topic_file(root, monkeypatch):
    await _populate(root)
    opened = []

    def recording_open(file, *args, **kwargs):
        opened.append(Path(file).name)
        return open(file, *args, **kwargs)

    monkeypatch.setattr(topic_store, "open", recording_open, raising=False)
    async with _opened(root) as store:
        # 时间线的末位与扫描也只读索引。
        assert store.timeline_positions(HERE) == {TOPIC_A: 2, TOPIC_B: 1}
        assert store.scan_timelines(HERE)[1] == {TOPIC_A: 2, TOPIC_B: 1}
        assert [name for name in opened if name.endswith(".jsonl")] == []
        store.get_topic(HERE, TOPIC_B)
    assert [name for name in opened if name.endswith(".jsonl")] == [f"{TOPIC_B}.jsonl"]


async def test_lagging_index_reads_only_the_new_lines(root):
    """补读从已索引的末端开始：更早的一行被等长改坏也不妨碍补读，要到读取这一行时才发现。"""
    await _populate(root)
    _append_bytes(_file(root, TOPIC_A), _line(TOPIC_A, 3, "a3"))
    _replace(_file(root, TOPIC_A), b'"interaction_id":"a1"', b'"interaction_id":"x1"')

    async with _opened(root) as store:
        recovered = store.get_interaction(HERE, "a3")
        assert recovered is not None and recovered.position == 3
        assert _reason(lambda: store.get_interaction(HERE, "a1")) == "index_mismatch"


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        (b'"position":2', b'"position":7', "index_mismatch"),
        (b'"interaction_id":"a2"', b'"interaction_id":"x2"', "index_mismatch"),
        (b'"kind":"thought"', b'"kind":"thinker"', "invalid_record"),
    ],
    ids=["position", "identifier", "unreadable"],
)
async def test_replaced_last_turn_is_noticed_before_the_first_append(root, old, new, reason):
    """本次运行第一次追加之前核对末行，不符时停用话题，文件不再改变。"""
    await _populate(root)
    path = _file(root, TOPIC_A)
    _replace(path, old, new)
    replaced = path.read_bytes()

    async with _opened(root) as store:
        turn = make_interaction("a3")
        assert _reason(lambda: store.append_interaction(HERE, turn, TOPIC_A)) == reason
        _assert_disabled(store, TOPIC_A, reason)
        assert store.get_interaction(HERE, "b1") is not None
    assert path.read_bytes() == replaced


async def test_replaced_owner_is_noticed_when_the_topic_is_read(root):
    await _populate(root)
    _replace(_file(root, TOPIC_A), b'"owner_user_id":"test_user"', b'"owner_user_id":"best_user"')

    async with _opened(root) as store:
        assert _reason(lambda: store.get_topic(HERE, TOPIC_A)) == "index_mismatch"


def _in_index(statement: str):
    return lambda root: _alter_index(statement)(root / "index.db")


@pytest.mark.parametrize(
    "damage",
    [
        _in_index("DELETE FROM interactions WHERE interaction_id = 'a1'"),
        _in_index("DELETE FROM interactions WHERE interaction_id = 'a2'"),
        _in_index("UPDATE interactions SET line_offset = 0 WHERE interaction_id = 'a2'"),
        lambda root: _replace(
            _file(root, TOPIC_A), b'"interaction_id":"a2"', b'"interaction_id":"x2"'
        ),
    ],
    ids=["first-not-indexed", "last-not-indexed", "lines-not-adjacent", "line-replaced"],
)
async def test_range_unlike_the_index_is_not_delivered_in_part(root, damage):
    """索引与原文的不符在按位置读取时才发现：不交出读到的几轮，停用话题，其他话题照常读取。"""
    records = await _populate(root)
    damage(root)

    async with _opened(root) as store:
        assert _reason(lambda: store.get_interactions(HERE, TOPIC_A, 1, 2)) == "index_mismatch"
        assert _reason(lambda: store.get_topic(HERE, TOPIC_A)) == "index_mismatch"
        assert store.get_interactions(HERE, TOPIC_B, 1, 1) == (records["b1"],)


async def test_append_is_refused_when_the_file_grew_while_open(root):
    """打开期间文件被别的程序追加：这一次不写入，核对后的下一次接在新的末尾之后。"""
    await _populate(root)
    async with _opened(root) as store:
        _append_bytes(_file(root, TOPIC_A), _line(TOPIC_A, 3, "a3"))
        turn = make_interaction("a4")

        assert _reason(lambda: store.append_interaction(HERE, turn, TOPIC_A)) == "file_changed"
        record, _ = store.append_interaction(HERE, turn, TOPIC_A)
    assert record.position == 4


# ---- 原文异常只停用一个话题 ----


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        (b"{broken}\n", "invalid_record"),
        (
            _line(TOPIC_A, 3, "a3").replace(b'"format_version":1', b'"format_version":2'),
            "unknown_format_version",
        ),
        (_line(TOPIC_A, 5, "a3"), "out_of_order"),
        (_line(TOPIC_B, 3, "a3"), "topic_mismatch"),
        (encode_record(make_topic(TOPIC_A)), "out_of_order"),
        (_line(TOPIC_A, 3, "a1"), "interaction_conflict"),
    ],
    ids=["broken", "newer-version", "gap", "other-topic", "second-creation", "repeated-turn"],
)
async def test_unacceptable_line_is_kept_and_disables_its_topic(root, line, reason):
    """已经换行的坏行不截掉，也不越过它继续；另一个话题照常追加，重新打开仍是同样的结论。"""
    await _populate(root)
    path = _file(root, TOPIC_A)
    _append_bytes(path, line + b'{"half')
    kept = path.read_bytes()

    for position in (2, 3):
        async with _opened(root) as store:
            _assert_disabled(store, TOPIC_A, reason)
            assert _reason(lambda: store.get_interaction(HERE, "a1")) == reason
            turn = make_interaction(f"b{position}")
            record, _ = store.append_interaction(HERE, turn, TOPIC_B)
            assert record.position == position
    assert path.read_bytes() == kept


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (b"{broken}\n", "invalid_record"),
        (encode_record(make_topic(TOPIC_B)), "topic_mismatch"),
        (_line(TOPIC_A, 1, "a1"), "out_of_order"),
    ],
    ids=["broken", "other-topic", "without-creation"],
)
async def test_file_without_a_valid_first_line_is_never_overwritten(root, content, reason):
    root.mkdir(parents=True)
    _file(root, TOPIC_A).write_bytes(content)

    async with _opened(root) as store:
        _assert_disabled(store, TOPIC_A, reason)
    assert _file(root, TOPIC_A).read_bytes() == content


async def test_new_topic_never_takes_over_an_existing_file(root, monkeypatch):
    """建立话题只新建文件：打开期间才出现的同名文件不被覆盖，这次建立报告写入失败。"""
    async with _opened(root) as store:
        _file(root, TOPIC_C).write_bytes(b"{broken}\n")
        monkeypatch.setattr(topic_store, "uuid4", lambda: UUID(TOPIC_C))

        with pytest.raises(StorageWriteError):
            store.create_topic(HERE)
    assert _file(root, TOPIC_C).read_bytes() == b"{broken}\n"


@pytest.mark.parametrize("reason", ["file_missing", "file_truncated"])
async def test_lost_text_disables_the_topic_until_the_file_is_restored(root, reason, caplog):
    """缩短之后前面完好的行也不再交出；开馆时就记下是哪个话题，错误只说明原因，不向查找方透露话题。"""
    records = await _populate(root)
    path = _file(root, TOPIC_A)
    original = path.read_bytes()
    if reason == "file_missing":
        path.unlink()
    else:
        path.write_bytes(original[:-10])

    async with _opened(root) as store:
        logged = [record.getMessage() for record in caplog.records if record.levelname == "ERROR"]
        assert len(logged) == 1 and TOPIC_A in logged[0] and reason in logged[0]
        _assert_disabled(store, TOPIC_A, reason)
        with pytest.raises(StorageReadError) as caught:
            store.get_interaction(HERE, "a1")
        assert caught.value.details == {"resource": "topic", "reason": reason}
        store.append_interaction(HERE, make_interaction("b2"), TOPIC_B)

    path.write_bytes(original)
    async with _opened(root) as store:
        assert store.get_interaction(HERE, "a2") == records["a2"]
        following, _ = store.append_interaction(HERE, make_interaction("a3"), TOPIC_A)
    assert following.position == 3


async def test_every_scan_reports_a_disabled_topic_without_its_end(root):
    """开馆时停用的话题在这次开馆期间每次扫描都列出，末位为空；其他话题照常增长，其他归属看不到它。"""
    await _populate(root)
    _file(root, TOPIC_A).unlink()

    async with _opened(root) as store:
        cursor, ends = store.scan_timelines(HERE)
        assert ends == {TOPIC_A: None, TOPIC_B: 1}
        store.append_interaction(HERE, make_interaction("b2"), TOPIC_B)
        cursor, ends = store.scan_timelines(HERE, after=cursor)
        assert ends == {TOPIC_A: None, TOPIC_B: 2}
        assert store.scan_timelines(HERE, after=cursor)[1] == {TOPIC_A: None}

        elsewhere, _ = store.scan_timelines(ELSEWHERE)
        assert store.scan_timelines(ELSEWHERE, after=elsewhere)[1] == {}


async def test_positions_keep_a_topic_disabled_while_open_without_its_end(root):
    """读一段时才发现原文不在了：这次开馆期间位置表保留它的键、末位为空，其他话题照常推进，其他归属
    看不到它；恢复文件之后重新开馆，末位重新可读。"""
    await _populate(root)
    original = _file(root, TOPIC_A).read_bytes()

    async with _opened(root) as store:
        _file(root, TOPIC_A).unlink()
        assert _reason(lambda: store.get_interactions(HERE, TOPIC_A, 1, 2)) == "file_missing"
        assert store.timeline_positions(HERE) == {TOPIC_A: None, TOPIC_B: 1}

        store.append_interaction(HERE, make_interaction("b2"), TOPIC_B)
        assert store.timeline_positions(HERE) == {TOPIC_A: None, TOPIC_B: 2}
        assert store.timeline_positions(ELSEWHERE) == {}

    _file(root, TOPIC_A).write_bytes(original)
    async with _opened(root) as store:
        assert store.timeline_positions(HERE) == {TOPIC_A: 2, TOPIC_B: 2}


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        (lambda path: path.write_bytes(path.read_bytes()[:-10]), "file_truncated"),
        (Path.unlink, "file_missing"),
    ],
    ids=["truncated", "removed"],
)
async def test_topic_disabled_while_open_is_reported_by_the_next_scan(root, damage, reason):
    """读取一段时才发现原文缩短或不在了：不交出读到的部分，之后的扫描列出它且末位为空。"""
    records = await _populate(root)

    async with _opened(root) as store:
        cursor, ends = store.scan_timelines(HERE)
        assert ends == {TOPIC_A: 2, TOPIC_B: 1}
        damage(_file(root, TOPIC_A))

        assert _reason(lambda: store.get_interactions(HERE, TOPIC_A, 1, 2)) == reason
        assert store.scan_timelines(HERE, after=cursor)[1] == {TOPIC_A: None}
        assert store.get_interactions(HERE, TOPIC_B, 1, 1) == (records["b1"],)


async def test_removing_the_index_accepts_only_the_remaining_files(root):
    """文件与索引都不在了，这个话题就不再存在，其他话题照常恢复。"""
    records = await _populate(root)
    _file(root, TOPIC_A).unlink()
    (root / "index.db").unlink()

    async with _opened(root) as store:
        with pytest.raises(ResourceNotFoundError):
            store.get_topic(HERE, TOPIC_A)
        assert store.get_interaction(HERE, "a1") is None
        assert store.get_interaction(HERE, "b1") == records["b1"]


async def test_turn_claimed_by_two_files_belongs_to_neither(root):
    """没有索引判明归属时两个话题都停用；查找与改投都报错，重新打开仍是同样的冲突。"""
    await _populate(root)
    _append_bytes(_file(root, TOPIC_B), _line(TOPIC_B, 2, "a1") + _line(TOPIC_B, 3, "b3"))
    (root / "index.db").unlink()

    for _ in range(2):
        async with _opened(root) as store:
            other = store.create_topic(HERE).topic_id
            _assert_disabled(store, TOPIC_A, "interaction_conflict")
            _assert_disabled(store, TOPIC_B, "interaction_conflict")
            # a2 与 b3 排在冲突的一轮之后，同样已经收下，不能回答为从未收下。
            for interaction_id in ("a1", "a2", "b3"):
                turn = make_interaction(interaction_id)
                assert (
                    _reason(lambda: store.append_interaction(HERE, turn, other))
                    == "interaction_conflict"
                )


async def test_indexed_turn_keeps_its_topic_when_another_file_claims_it(root):
    records = await _populate(root)
    _append_bytes(_file(root, TOPIC_B), _line(TOPIC_B, 2, "a1"))

    async with _opened(root) as store:
        assert store.get_interaction(HERE, "a1") == records["a1"]
        store.append_interaction(HERE, make_interaction("a3"), TOPIC_A)
        _assert_disabled(store, TOPIC_B, "interaction_conflict")


# ---- 索引不可用 ----


def _alter_index(statement: str):
    def alter(path: Path) -> None:
        connection = sqlite3.connect(path)
        connection.execute(statement)
        connection.commit()
        connection.close()

    return alter


@pytest.mark.parametrize(
    "damage",
    [
        lambda path: path.write_bytes(b"not a database" * 100),
        lambda path: path.write_bytes(path.read_bytes()[:4096]),
        _alter_index("PRAGMA user_version = 99"),
        _alter_index("ALTER TABLE topics ADD COLUMN note TEXT"),
    ],
    ids=["not-a-database", "cut-short", "other-version", "other-schema"],
)
async def test_unusable_index_is_rebuilt_from_the_files(root, damage):
    records = await _populate(root)
    damage(root / "index.db")

    async with _opened(root) as store:
        assert {key: store.get_interaction(HERE, key) for key in records} == records


async def test_interrupted_rebuild_leaves_no_partial_index(root, monkeypatch):
    """重建中途失败时报告故障并释放目录；下次打开从头重建，结果完整。"""
    records = await _populate(root)
    (root / "index.db").unlink()

    with monkeypatch.context() as patch:
        _fail_sync(patch)
        with pytest.raises(StorageReadError):
            async with _opened(root):
                pass
    assert not (root / "index.db").exists()

    async with _opened(root) as store:
        assert {key: store.get_interaction(HERE, key) for key in records} == records


async def test_index_in_use_is_not_rebuilt(root):
    """被占用不等于损坏：报告故障，不移除也不重建；占用解除后原索引照常可用。"""
    records = await _populate(root)
    holder = sqlite3.connect(root / "index.db", isolation_level=None)
    holder.execute("PRAGMA locking_mode = EXCLUSIVE")
    holder.execute("BEGIN EXCLUSIVE")
    before = sorted(root.iterdir())

    with pytest.raises(StorageReadError) as caught:
        async with _opened(root):
            pass
    assert caught.value.details["stage"] == "open"
    assert sorted(root.iterdir()) == before

    holder.close()
    async with _opened(root) as store:
        assert store.get_interaction(HERE, "a1") == records["a1"]


# ---- 独占与开闭 ----


async def test_directory_belongs_to_one_library_at_a_time(root):
    """第二座书库打不开同一个目录，也不影响第一座；第一座关闭后可以打开。"""
    async with _opened(root) as store:
        with pytest.raises(StorageOfflineError):
            async with _opened(root):
                pass
        topic = store.create_topic(HERE)

    async with _opened(root) as store:
        assert store.get_topic(HERE, topic.topic_id) == topic


async def test_closed_library_answers_nothing(root):
    """没有打开与已经关闭时都明确报告，不回答不存在；可以重复关闭。"""
    library = MemoryLibrary(MemoryLibraryConfig(topics=TopicStorageConfig(root_dir=str(root))))
    store = library.add_topics()

    with pytest.raises(StorageOfflineError):
        store.get_interaction(HERE, "i1")
    await library.open()
    topic = store.create_topic(HERE)
    await library.close()
    await library.close()
    with pytest.raises(StorageOfflineError):
        store.get_topic(HERE, topic.topic_id)
