"""FileTopicStorage：原文与索引的往返、写入中断后的恢复，以及原文异常时只停用受影响的话题。

经 MemoryLibrary 开闭，使用临时目录中的真实文件与 SQLite；关闭后重新打开代表进程重启。
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from hivememory.config.patchouli import MemoryLibraryConfig, TopicStorageConfig
from hivememory.core.errors import StorageOfflineError, StorageReadError, StorageWriteError
from hivememory.memory_library.library import MemoryLibrary
from hivememory.memory_library.topics import file_storage
from hivememory.memory_library.topics.file_storage import FileTopicStorage
from hivememory.memory_library.topics.index import TopicIndex
from hivememory.memory_library.topics.models import TopicInteraction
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


async def _populate(root: Path) -> dict[str, TopicInteraction]:
    """话题 A 有 a1、a2 两轮，话题 B 有 b1 一轮，交错写入；返回首次写成的记录。"""
    records = {}
    async with _opened(root) as store:
        store.create(make_topic(TOPIC_A, topic_summary="看看报错"))
        store.create(make_topic(TOPIC_B))
        for topic_id, interaction in [
            (TOPIC_A, make_interaction("a1")),
            (TOPIC_B, make_interaction("b1")),
            (TOPIC_A, make_background_interaction("a2")),
        ]:
            records[interaction.interaction_id], _ = store.append(HERE, topic_id, interaction)
    return records


def _file(root: Path, topic_id: str) -> Path:
    return root / f"{topic_id}.jsonl"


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
    """取得、追加与重复建立都报告同一个原因。"""
    assert _reason(lambda: store.get(HERE, topic_id)) == reason
    assert _reason(lambda: store.append(HERE, topic_id, make_interaction("new"))) == reason
    assert _reason(lambda: store.create(make_topic(topic_id))) == reason


# ---- 往返 ----


@pytest.mark.parametrize("summary", ["", "帮我看看这个报错"])
async def test_topic_without_turns_survives_reopening(root, summary):
    async with _opened(root) as store:
        topic = store.create(make_topic(topic_summary=summary))

    async with _opened(root) as store:
        assert store.get(HERE, TOPIC_A) == topic


async def test_turns_are_read_back_unchanged_after_reopening(root):
    """包括没有用户消息、事件序号有间隔、来源时间未知并带附件引用的一轮。"""
    records = await _populate(root)

    async with _opened(root) as store:
        assert {key: store.lookup(HERE, key) for key in records} == records
        following, _ = store.append(HERE, TOPIC_A, make_interaction("a3"))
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
        assert store.get(HERE, TOPIC_A) == make_topic(TOPIC_A, topic_summary="看看报错")
        assert {key: store.lookup(HERE, key) for key in records} == records
        following, _ = store.append(HERE, TOPIC_A, make_interaction("a3"))
    assert following.position == 3


@pytest.mark.parametrize("topic_id", ["../escape", "a\\b", TOPIC_A.upper(), "NEW_TOPIC"])
async def test_only_canonical_identifiers_become_files(root, topic_id):
    async with _opened(root) as store:
        with pytest.raises(ValueError, match="canonical"):
            store.create(make_topic(topic_id))
        assert store.get(HERE, topic_id) is None

    assert list(root.parent.rglob("*.jsonl")) == []


@pytest.mark.parametrize(
    ("position", "interaction_id"), [(2, "a1"), (1, "a2"), (3, "a2")], ids=["turn", "used", "gap"]
)
async def test_storage_appends_only_a_new_turn_at_the_next_position(root, position, interaction_id):
    """已经占用的交互标识、已用过的位置与跳过的位置都拒绝，文件不变。"""
    storage = FileTopicStorage(root)
    storage.open()
    storage.insert_topic(make_topic())
    storage.insert_interaction(
        TopicInteraction(
            topic_id=TOPIC_A, position=1, received_at=1.0, interaction=make_interaction("a1")
        )
    )
    before = _file(root, TOPIC_A).read_bytes()

    with pytest.raises(ValueError):
        storage.insert_interaction(
            TopicInteraction(
                topic_id=TOPIC_A,
                position=position,
                received_at=2.0,
                interaction=make_interaction(interaction_id),
            )
        )

    assert _file(root, TOPIC_A).read_bytes() == before
    storage.close()


# ---- 写入中断 ----


def _fail_index_commit(patch: pytest.MonkeyPatch) -> None:
    def fail(*args):
        raise sqlite3.OperationalError("disk I/O error")

    patch.setattr(TopicIndex, "add_interaction", fail)


def _fail_sync(patch: pytest.MonkeyPatch) -> None:
    def fail(descriptor):
        raise OSError("sync failed")

    patch.setattr(file_storage.os, "fsync", fail)


def _write_half(patch: pytest.MonkeyPatch) -> None:
    def fail(file, line):
        file.write(line[: len(line) // 2])
        raise OSError("disk full")

    patch.setattr(file_storage, "write_line", fail)


@pytest.mark.parametrize("restart", [False, True], ids=["same-process", "after-restart"])
@pytest.mark.parametrize(
    ("interrupt", "stage"), [(_fail_sync, "sync"), (_fail_index_commit, "index")]
)
async def test_turn_already_on_disk_is_found_after_a_failed_write(root, interrupt, stage, restart):
    """整行写完之后失败，调用方只知道结果不明；改投另一个话题重交，得到的仍是首次的位置。"""
    turn = make_interaction("i1")
    async with _opened(root) as store:
        store.create(make_topic(TOPIC_A))
        store.create(make_topic(TOPIC_B))
        with pytest.MonkeyPatch.context() as patch:
            interrupt(patch)
            with pytest.raises(StorageWriteError) as caught:
                store.append(HERE, TOPIC_A, turn)
        assert caught.value.details["stage"] == stage
        if not restart:
            record, appended = store.append(HERE, TOPIC_B, turn)
    if restart:
        async with _opened(root) as store:
            record, appended = store.append(HERE, TOPIC_B, turn)

    assert (record.topic_id, record.position, appended) == (TOPIC_A, 1, False)
    assert len(_file(root, TOPIC_A).read_bytes().splitlines()) == 2
    assert len(_file(root, TOPIC_B).read_bytes().splitlines()) == 1


@pytest.mark.parametrize("restart", [False, True], ids=["same-process", "after-restart"])
async def test_half_written_turn_was_never_received(root, restart):
    """没有写完的半行被截掉，同一轮重交时重新写在原来的位置。"""
    async with _opened(root) as store:
        store.create(make_topic(TOPIC_A))
        before = _file(root, TOPIC_A).read_bytes()
        with pytest.MonkeyPatch.context() as patch:
            _write_half(patch)
            with pytest.raises(StorageWriteError) as caught:
                store.append(HERE, TOPIC_A, make_interaction("i1"))
        assert caught.value.details["stage"] == "append"
        assert len(_file(root, TOPIC_A).read_bytes()) > len(before)
        if not restart:
            assert store.lookup(HERE, "i1") is None
    async with _opened(root) as store:
        assert _file(root, TOPIC_A).read_bytes() == before
        record, appended = store.append(HERE, TOPIC_A, make_interaction("i1"))

    assert (record.position, appended) == (1, True)


@pytest.mark.parametrize("restart", [False, True], ids=["same-process", "after-restart"])
@pytest.mark.parametrize(
    ("interrupt", "kept_created_at"),
    [(_fail_sync, 100.0), (_write_half, 900.0)],
    ids=["whole-line", "half-line"],
)
async def test_interrupted_create_can_be_repeated(root, interrupt, kept_created_at, restart):
    """建立行已经写完时沿用首次的建立时间；只写了一部分时话题没有建成，由重试重新建立。"""
    async with _opened(root) as store:
        with pytest.MonkeyPatch.context() as patch:
            interrupt(patch)
            with pytest.raises(StorageWriteError):
                store.create(make_topic(created_at=100.0))
        if not restart:
            topic = store.create(make_topic(created_at=900.0))
    if restart:
        async with _opened(root) as store:
            topic = store.create(make_topic(created_at=900.0))

    assert topic == make_topic(created_at=kept_created_at)
    async with _opened(root) as store:
        assert store.get(HERE, TOPIC_A) == topic


async def test_nothing_is_answered_until_recovery_succeeds(root):
    """恢复仍然失败时，连无关交互的查找也报告故障，不凭旧索引回答从未收下；故障消除后继续恢复。"""
    async with _opened(root) as store:
        store.create(make_topic(TOPIC_A))
        with pytest.MonkeyPatch.context() as patch:
            _fail_sync(patch)
            with pytest.raises(StorageWriteError):
                store.append(HERE, TOPIC_A, make_interaction("i1"))
            for interaction_id in ("i1", "unrelated"):
                with pytest.raises(StorageReadError) as caught:
                    store.lookup(HERE, interaction_id)
                assert caught.value.details["stage"] == "recover"

        assert store.lookup(HERE, "unrelated") is None
        found = store.lookup(HERE, "i1")
    assert found is not None and (found.topic_id, found.position) == (TOPIC_A, 1)


# ---- 开库只比较长度，用到时才核对内容 ----


async def test_clean_reopening_opens_no_topic_file(root, monkeypatch):
    await _populate(root)
    opened = []

    def recording_open(file, *args, **kwargs):
        opened.append(Path(file).name)
        return open(file, *args, **kwargs)

    monkeypatch.setattr(file_storage, "open", recording_open, raising=False)
    async with _opened(root) as store:
        assert [name for name in opened if name.endswith(".jsonl")] == []
        store.get(HERE, TOPIC_B)
    assert [name for name in opened if name.endswith(".jsonl")] == [f"{TOPIC_B}.jsonl"]


async def test_lagging_index_reads_only_the_new_lines(root):
    """补读从已索引的末端开始：更早的一行被等长改坏也不妨碍补读，要到读取这一行时才发现。"""
    await _populate(root)
    _append_bytes(_file(root, TOPIC_A), _line(TOPIC_A, 3, "a3"))
    _replace(_file(root, TOPIC_A), b'"interaction_id":"a1"', b'"interaction_id":"x1"')

    async with _opened(root) as store:
        recovered = store.lookup(HERE, "a3")
        assert recovered is not None and recovered.position == 3
        assert _reason(lambda: store.lookup(HERE, "a1")) == "index_mismatch"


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
        assert _reason(lambda: store.append(HERE, TOPIC_A, make_interaction("a3"))) == reason
        _assert_disabled(store, TOPIC_A, reason)
        assert store.lookup(HERE, "b1") is not None
    assert path.read_bytes() == replaced


async def test_replaced_owner_is_noticed_when_the_topic_is_read(root):
    await _populate(root)
    _replace(_file(root, TOPIC_A), b'"owner_user_id":"test_user"', b'"owner_user_id":"best_user"')

    async with _opened(root) as store:
        assert _reason(lambda: store.get(HERE, TOPIC_A)) == "index_mismatch"


async def test_append_is_refused_when_the_file_grew_while_open(root):
    """打开期间文件被别的程序追加：这一次不写入，核对后的下一次接在新的末尾之后。"""
    await _populate(root)
    async with _opened(root) as store:
        _append_bytes(_file(root, TOPIC_A), _line(TOPIC_A, 3, "a3"))

        assert (
            _reason(lambda: store.append(HERE, TOPIC_A, make_interaction("a4"))) == "file_changed"
        )
        record, _ = store.append(HERE, TOPIC_A, make_interaction("a4"))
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
            assert _reason(lambda: store.lookup(HERE, "a1")) == reason
            record, _ = store.append(HERE, TOPIC_B, make_interaction(f"b{position}"))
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
    """开馆前已有的文件与打开期间才出现的文件都一样，建立话题之前先核对。"""
    root.mkdir(parents=True)
    _file(root, TOPIC_A).write_bytes(content)

    async with _opened(root) as store:
        _assert_disabled(store, TOPIC_A, reason)
        _file(root, TOPIC_C).write_bytes(b"{broken}\n")
        assert _reason(lambda: store.create(make_topic(TOPIC_C))) == "invalid_record"
    assert _file(root, TOPIC_A).read_bytes() == content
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
            store.lookup(HERE, "a1")
        assert caught.value.details == {"resource": "topic", "reason": reason}
        store.append(HERE, TOPIC_B, make_interaction("b2"))

    path.write_bytes(original)
    async with _opened(root) as store:
        assert store.lookup(HERE, "a2") == records["a2"]
        following, _ = store.append(HERE, TOPIC_A, make_interaction("a3"))
    assert following.position == 3


async def test_removing_the_index_accepts_only_the_remaining_files(root):
    """文件与索引都不在了，这个话题就不再存在，其他话题照常恢复。"""
    records = await _populate(root)
    _file(root, TOPIC_A).unlink()
    (root / "index.db").unlink()

    async with _opened(root) as store:
        assert store.get(HERE, TOPIC_A) is None
        assert store.lookup(HERE, "a1") is None
        assert store.lookup(HERE, "b1") == records["b1"]


async def test_turn_claimed_by_two_files_belongs_to_neither(root):
    """没有索引判明归属时两个话题都停用；查找与改投都报错，重新打开仍是同样的冲突。"""
    await _populate(root)
    _append_bytes(_file(root, TOPIC_B), _line(TOPIC_B, 2, "a1") + _line(TOPIC_B, 3, "b3"))
    (root / "index.db").unlink()

    for _ in range(2):
        async with _opened(root) as store:
            store.create(make_topic(TOPIC_C))
            _assert_disabled(store, TOPIC_A, "interaction_conflict")
            _assert_disabled(store, TOPIC_B, "interaction_conflict")
            # a2 与 b3 排在冲突的一轮之后，同样已经收下，不能回答为从未收下。
            for interaction_id in ("a1", "a2", "b3"):
                turn = make_interaction(interaction_id)
                assert _reason(lambda: store.append(HERE, TOPIC_C, turn)) == "interaction_conflict"


async def test_indexed_turn_keeps_its_topic_when_another_file_claims_it(root):
    records = await _populate(root)
    _append_bytes(_file(root, TOPIC_B), _line(TOPIC_B, 2, "a1"))

    async with _opened(root) as store:
        assert store.lookup(HERE, "a1") == records["a1"]
        store.append(HERE, TOPIC_A, make_interaction("a3"))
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
        assert {key: store.lookup(HERE, key) for key in records} == records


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
        assert {key: store.lookup(HERE, key) for key in records} == records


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
        assert store.lookup(HERE, "a1") == records["a1"]


# ---- 独占与开闭 ----


async def test_directory_belongs_to_one_library_at_a_time(root):
    """第二座书库打不开同一个目录，也不影响第一座；第一座关闭后可以打开。"""
    async with _opened(root) as store:
        with pytest.raises(StorageOfflineError):
            async with _opened(root):
                pass
        topic = store.create(make_topic())

    async with _opened(root) as store:
        assert store.get(HERE, TOPIC_A) == topic


async def test_closed_library_answers_nothing(root):
    """没有打开与已经关闭时都明确报告，不回答不存在；可以重复关闭。"""
    library = MemoryLibrary(MemoryLibraryConfig(topics=TopicStorageConfig(root_dir=str(root))))
    store = library.add_topics()

    with pytest.raises(StorageOfflineError):
        store.lookup(HERE, "i1")
    await library.open()
    store.create(make_topic())
    await library.close()
    await library.close()
    with pytest.raises(StorageOfflineError):
        store.get(HERE, TOPIC_A)
