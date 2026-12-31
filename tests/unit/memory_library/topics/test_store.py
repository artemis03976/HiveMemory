"""TopicStore：建题与取题、交互归属的登记、追加顺序与重交核对、写入中断后的认定、时间线的增长与按位置读取，以及 Workspace 之间的隔离。"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from hivememory.core.constants import NEW_TOPIC
from hivememory.core.errors import (
    ResourceNotFoundError,
    StorageReadError,
    StorageWriteError,
    TopicConflictError,
    WorkspaceMismatchError,
)
from hivememory.memory_library.topics import store as topic_store
from hivememory.memory_library.topics.index import TopicIndex
from hivememory.memory_library.topics.models import TopicInteraction
from hivememory.memory_library.topics.store import TopicStore
from tests.helpers.topics import TOPIC_B, make_interaction
from tests.helpers.workspace import make_workspace_identity

HERE = make_workspace_identity()
ELSEWHERE = make_workspace_identity(workspace_id="other_workspace")
# 与 HERE 同名，属于另一个用户。
SAME_NAME = make_workspace_identity(owner_user_id="other_user")


class _Clock:
    now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> _Clock:
    return _Clock()


@pytest.fixture
def root(tmp_path) -> Path:
    return tmp_path / "topics"


@pytest.fixture
def store(root, clock) -> Iterator[TopicStore]:
    store = TopicStore(root, clock=clock)
    store.open()
    yield store
    store.close()


def _topic_files(root: Path) -> list[str]:
    return sorted(path.stem for path in root.glob("*.jsonl"))


def _fail_index_commit(patch: pytest.MonkeyPatch) -> None:
    def fail(*args):
        raise sqlite3.OperationalError("disk I/O error")

    patch.setattr(TopicIndex, "add_interaction", fail)


def _fail_sync(patch: pytest.MonkeyPatch) -> None:
    def fail(descriptor):
        raise OSError("sync failed")

    patch.setattr(topic_store.os, "fsync", fail)


def _written_without_index(store: TopicStore) -> str:
    """在新建的话题上写完 ``i1`` 的原文，提交索引时失败；返回这个话题。"""
    topic_id = store.create_topic(HERE).topic_id
    with pytest.MonkeyPatch.context() as patch:
        _fail_index_commit(patch)
        with pytest.raises(StorageWriteError):
            store.append_interaction(HERE, make_interaction("i1"), topic_id)
    return topic_id


# ---- 建题与取题 ----


def test_topic_exists_before_any_turn(store):
    """话题不需要交互就能建立；标题留空，第一轮写进来时才占第 1 个位置。"""
    topic = store.create_topic(HERE, summary="跑评测")

    assert (topic.workspace_identity, topic.created_at) == (HERE, 1000.0)
    assert (topic.topic_title, topic.topic_summary) == ("", "跑评测")
    assert store.get_topic(HERE, topic.topic_id) == topic
    first, _ = store.append_interaction(HERE, make_interaction("i1"), topic.topic_id)
    assert first.position == 1


def test_missing_topic_is_neither_continued_nor_created(store, root):
    """取题、登记与追加都报告话题不存在，不改为新开，也不留下登记。"""
    refused = [
        lambda: store.get_topic(HERE, TOPIC_B),
        lambda: store.get_interactions(HERE, TOPIC_B, 1, 1),
        lambda: store.register_interaction(HERE, "i1", TOPIC_B),
        lambda: store.append_interaction(HERE, make_interaction("i1"), TOPIC_B),
    ]
    for operation in refused:
        with pytest.raises(ResourceNotFoundError) as caught:
            operation()
        assert caught.value.details == {"resource": "topic"}

    assert store.topic_of(HERE, "i1") is None
    assert _topic_files(root) == []


# ---- 登记 ----


def test_registration_names_the_topic_without_taking_a_position(store):
    a = store.create_topic(HERE).topic_id

    assert store.register_interaction(HERE, "a", a) == a
    assert store.topic_of(HERE, "a") == a
    assert store.get_interaction(HERE, "a") is None
    first, _ = store.append_interaction(HERE, make_interaction("b"), a)
    assert first.position == 1


def test_registering_a_new_topic_opens_it_empty(store):
    topic_id = store.register_interaction(HERE, "a", NEW_TOPIC, "跑评测")

    assert store.get_topic(HERE, topic_id).topic_summary == "跑评测"
    assert store.topic_of(HERE, "a") == topic_id
    assert store.get_interaction(HERE, "a") is None


@pytest.mark.parametrize("later", [TOPIC_B, NEW_TOPIC], ids=["missing-topic", "new-topic"])
def test_registered_topic_is_kept_whatever_is_requested_later(store, root, later):
    """再次登记不核对、也不执行这次的选择：不存在的话题不报错，要求新开也不建题。"""
    a = store.register_interaction(HERE, "a", NEW_TOPIC)

    assert store.register_interaction(HERE, "a", later) == a
    assert _topic_files(root) == [a]


def test_registration_lasts_only_while_the_store_is_open(store):
    """闭馆之后登记不再有效；话题仍在，同一实例重新开馆后要求新开就另建一个。"""
    topic_id = store.register_interaction(HERE, "a", NEW_TOPIC, "跑评测")
    store.close()
    store.open()

    assert store.topic_of(HERE, "a") is None
    assert store.get_topic(HERE, topic_id).topic_summary == "跑评测"
    record, _ = store.append_interaction(HERE, make_interaction("a"), NEW_TOPIC)
    assert record.topic_id != topic_id


# ---- 追加与重交 ----


def test_turns_take_positions_in_the_order_they_are_written(store, root):
    """甲先登记，乙先写回：乙占第 1 轮。甲交回时即使要求新开，也写进登记的话题，成为第 2 轮。"""
    a = store.register_interaction(HERE, "a", NEW_TOPIC)
    first, _ = store.append_interaction(HERE, make_interaction("b"), a)

    second, appended = store.append_interaction(HERE, make_interaction("a"), NEW_TOPIC)

    assert (first.position, second.topic_id, second.position, appended) == (1, a, 2, True)
    assert store.topic_of(HERE, "a") == a
    assert _topic_files(root) == [a]


def test_positions_follow_the_order_of_appending(store, clock):
    """位置在各话题内从 1 连续递增；来源时间更早、接收时钟回拨都不改变先后。"""
    a = store.create_topic(HERE).topic_id
    b = store.create_topic(HERE).topic_id
    late = make_interaction("late", started_at=5.0, completed_at=6.0)

    store.append_interaction(HERE, make_interaction("i1", started_at=800.0), a)
    store.append_interaction(HERE, make_interaction("other"), b)
    clock.now = 10.0
    record, appended = store.append_interaction(HERE, late, a)

    assert appended is True
    assert record == TopicInteraction(topic_id=a, position=2, received_at=10.0, interaction=late)


def test_redelivered_turn_keeps_its_first_place(store, clock):
    """相同内容重交时，即使改投另一个话题，也返回首次的话题、位置与接收时间。"""
    a = store.create_topic(HERE).topic_id
    b = store.create_topic(HERE).topic_id
    first, _ = store.append_interaction(HERE, make_interaction("i1"), a)
    clock.now = 2000.0

    assert store.append_interaction(HERE, make_interaction("i1"), b) == (first, False)
    following, _ = store.append_interaction(HERE, make_interaction("i2"), b)
    assert following.position == 1


@pytest.mark.parametrize(
    "changed",
    [{"text": "换了一个问题"}, {"completed_at": 6.0}, {"outcome": "cancelled"}],
    ids=["text", "time-filled-in", "outcome"],
)
def test_same_identifier_with_different_content_is_refused(store, changed):
    """封口之后补上原先未知的结束时间也算另一份内容；原记录保持不变。"""
    a = store.create_topic(HERE).topic_id
    first, _ = store.append_interaction(HERE, make_interaction("i1"), a)

    with pytest.raises(TopicConflictError) as caught:
        store.append_interaction(HERE, make_interaction("i1", **changed), a)

    assert caught.value.details["reason"] == "interaction_differs"
    assert store.get_interaction(HERE, "i1") == first


def test_same_text_under_another_identifier_is_another_turn(store):
    a = store.create_topic(HERE).topic_id
    store.append_interaction(HERE, make_interaction("i1", "继续"), a)

    record, appended = store.append_interaction(HERE, make_interaction("i2", "继续"), a)

    assert (record.position, appended) == (2, True)


def test_each_new_turn_opens_its_own_topic(store):
    """话题标识独立生成：标识不同的两轮即使正文与摘要都相同，也各开一个话题。"""
    first, _ = store.append_interaction(HERE, make_interaction("i1", "继续"), NEW_TOPIC, "继续")
    second, _ = store.append_interaction(HERE, make_interaction("i2", "继续"), NEW_TOPIC, "继续")

    assert first.topic_id != second.topic_id
    assert (first.position, second.position) == (1, 1)


def test_written_turn_asking_for_a_new_topic_opens_none(store, root):
    """已经写成的一轮再要求新开：重交返回首次的记录，内容不同报告冲突，登记沿用原话题，都不建题。"""
    a = store.create_topic(HERE).topic_id
    first, _ = store.append_interaction(HERE, make_interaction("i1"), a)

    assert store.append_interaction(HERE, make_interaction("i1"), NEW_TOPIC) == (first, False)
    with pytest.raises(TopicConflictError):
        store.append_interaction(HERE, make_interaction("i1", "换了一个问题"), NEW_TOPIC)
    assert store.register_interaction(HERE, "i1", NEW_TOPIC) == a
    assert _topic_files(root) == [a]


def test_no_topic_is_opened_when_the_lookup_fails(store, root):
    """查不清这一轮是否已经收下时报告故障，不能当作从未收下而另建话题。"""
    a = store.create_topic(HERE).topic_id
    store.append_interaction(HERE, make_interaction("i1"), a)
    path = root / f"{a}.jsonl"
    path.write_bytes(path.read_bytes()[:-10])

    with pytest.raises(StorageReadError):
        store.append_interaction(HERE, make_interaction("i1"), NEW_TOPIC)
    with pytest.raises(StorageReadError):
        store.register_interaction(HERE, "i1", NEW_TOPIC)

    assert _topic_files(root) == [a]


# ---- 写入中断之后 ----


@pytest.mark.parametrize("restart", [False, True], ids=["same-process", "after-restart"])
@pytest.mark.parametrize(
    ("interrupt", "stage"), [(_fail_sync, "sync"), (_fail_index_commit, "index")]
)
def test_turn_already_on_disk_is_found_after_a_failed_write(store, interrupt, stage, restart):
    """整行写完之后失败，调用方只知道结果不明；改投另一个话题重交，得到的仍是首次的位置。"""
    turn = make_interaction("i1")
    a = store.create_topic(HERE).topic_id
    b = store.create_topic(HERE).topic_id
    with pytest.MonkeyPatch.context() as patch:
        interrupt(patch)
        with pytest.raises(StorageWriteError) as caught:
            store.append_interaction(HERE, turn, a)
    assert caught.value.details["stage"] == stage
    if restart:
        store.close()
        store.open()

    record, appended = store.append_interaction(HERE, turn, b)

    assert (record.topic_id, record.position, appended) == (a, 1, False)
    assert store.append_interaction(HERE, make_interaction("i2"), b)[0].position == 1


def test_registering_a_turn_written_before_a_failed_index_commit_finds_its_topic(store, root):
    a = _written_without_index(store)

    assert store.register_interaction(HERE, "i1", NEW_TOPIC) == a
    assert store.get_interaction(HERE, "i1").position == 1
    assert _topic_files(root) == [a]


def test_different_content_for_a_turn_written_before_a_failed_index_commit_is_refused(store, root):
    a = _written_without_index(store)
    before = (root / f"{a}.jsonl").read_bytes()

    with pytest.raises(TopicConflictError):
        store.append_interaction(HERE, make_interaction("i1", "换了一个问题"), NEW_TOPIC)

    assert (root / f"{a}.jsonl").read_bytes() == before


def test_turn_recovered_by_another_turn_is_still_recognized(store):
    """乙的写入先触发恢复，把甲补进索引；甲随后要求新开，得到的仍是首次的记录。"""
    a = _written_without_index(store)
    b = store.create_topic(HERE).topic_id
    store.append_interaction(HERE, make_interaction("i2"), b)

    record, appended = store.append_interaction(HERE, make_interaction("i1"), NEW_TOPIC)

    assert (record.topic_id, record.position, appended) == (a, 1, False)


def test_nothing_is_answered_until_recovery_succeeds(store):
    """恢复仍然失败时，连无关交互的查找也报告故障，不凭旧索引回答从未收下；故障消除后继续恢复。"""
    a = store.create_topic(HERE).topic_id
    with pytest.MonkeyPatch.context() as patch:
        _fail_sync(patch)
        with pytest.raises(StorageWriteError):
            store.append_interaction(HERE, make_interaction("i1"), a)
        for interaction_id in ("i1", "unrelated"):
            with pytest.raises(StorageReadError) as caught:
                store.get_interaction(HERE, interaction_id)
            assert caught.value.details["stage"] == "recover"

    assert store.get_interaction(HERE, "unrelated") is None
    found = store.get_interaction(HERE, "i1")
    assert (found.topic_id, found.position) == (a, 1)


# ---- 时间线的末位 ----


def test_positions_list_the_end_of_every_timeline_with_turns(store):
    """空库的位置表为空；有交互的话题各列出末位，空话题不列出。"""
    assert store.timeline_positions(HERE) == {}
    a = store.create_topic(HERE).topic_id
    b = store.create_topic(HERE).topic_id
    store.create_topic(HERE)
    for interaction_id, topic_id in [("a1", a), ("b1", b), ("a2", a)]:
        store.append_interaction(HERE, make_interaction(interaction_id), topic_id)

    assert store.timeline_positions(HERE) == {a: 2, b: 1}


def test_positions_move_only_when_a_turn_is_written(store):
    """建空题、登记归属与原样重交都不改变位置表；写成的一轮推进它所在话题的末位，新话题从 1 起。"""
    a = store.create_topic(HERE).topic_id
    b = store.create_topic(HERE).topic_id
    store.append_interaction(HERE, make_interaction("a1"), a)
    store.append_interaction(HERE, make_interaction("b1"), b)

    store.create_topic(HERE)
    store.register_interaction(HERE, "r", b)
    store.append_interaction(HERE, make_interaction("a1"), b)
    assert store.timeline_positions(HERE) == {a: 1, b: 1}

    store.append_interaction(HERE, make_interaction("a2"), a)
    d, _ = store.append_interaction(HERE, make_interaction("d1"), NEW_TOPIC)
    assert store.timeline_positions(HERE) == {a: 2, b: 1, d.topic_id: 1}


def test_each_position_table_is_a_read_only_snapshot(store):
    """交出的位置表不随之后的写入变化，读者也不能改写它。"""
    a = store.create_topic(HERE).topic_id
    store.append_interaction(HERE, make_interaction("a1"), a)
    seen = store.timeline_positions(HERE)

    store.append_interaction(HERE, make_interaction("a2"), a)

    assert (seen, store.timeline_positions(HERE)) == ({a: 1}, {a: 2})
    with pytest.raises(TypeError):
        seen[a] = 5  # type: ignore[index]


def test_turn_recovered_into_the_index_shows_in_the_positions(store):
    """原文写成、索引提交失败的一轮在下一次调用开头补进索引，位置表计入它。"""
    a = _written_without_index(store)

    assert store.timeline_positions(HERE) == {a: 1}


def test_positions_hold_nothing_of_a_same_named_workspace_of_another_user(store):
    mine = store.create_topic(HERE).topic_id
    theirs = store.create_topic(SAME_NAME).topic_id
    store.append_interaction(HERE, make_interaction("m1"), mine)
    store.append_interaction(SAME_NAME, make_interaction("t1"), theirs)
    store.append_interaction(SAME_NAME, make_interaction("t2"), theirs)

    assert store.timeline_positions(HERE) == {mine: 1}
    assert store.timeline_positions(SAME_NAME) == {theirs: 2}


# ---- 时间线的增长 ----


def test_first_scan_lists_every_timeline_with_turns(store):
    """空库没有可列的时间线；首次扫描列出每个有交互的话题及其末位，空话题不列出。"""
    assert store.scan_timelines(HERE)[1] == {}
    a = store.create_topic(HERE).topic_id
    b = store.create_topic(HERE).topic_id
    store.create_topic(HERE)
    for interaction_id, topic_id in [("a1", a), ("b1", b), ("a2", a)]:
        store.append_interaction(HERE, make_interaction(interaction_id), topic_id)

    _, ends = store.scan_timelines(HERE)

    assert ends == {a: 2, b: 1}


def test_later_scans_list_only_timelines_that_grew(store):
    """之后只列出新写成过交互的话题与新末位；建空题、登记归属与重交都不算增长。"""
    a = store.create_topic(HERE).topic_id
    b = store.create_topic(HERE).topic_id
    store.append_interaction(HERE, make_interaction("a1"), a)
    store.append_interaction(HERE, make_interaction("b1"), b)
    cursor, _ = store.scan_timelines(HERE)

    store.append_interaction(HERE, make_interaction("a2"), a)
    store.append_interaction(HERE, make_interaction("a3"), a)
    d, _ = store.append_interaction(HERE, make_interaction("d1"), NEW_TOPIC)
    cursor, ends = store.scan_timelines(HERE, after=cursor)
    assert ends == {a: 3, d.topic_id: 1}

    store.create_topic(HERE)
    store.register_interaction(HERE, "r", b)
    store.append_interaction(HERE, make_interaction("a1"), b)
    assert store.scan_timelines(HERE, after=cursor)[1] == {}


def test_turn_recovered_into_the_index_counts_as_growth(store):
    """原文写成、索引提交失败的一轮在下一次调用开头补进索引，扫描把它当作新增。"""
    cursor, _ = store.scan_timelines(HERE)
    a = _written_without_index(store)

    assert store.scan_timelines(HERE, after=cursor)[1] == {a: 1}


def test_scan_lists_nothing_of_a_same_named_workspace_of_another_user(store):
    """首次与之后的扫描都只列出这一归属的话题，同名 Workspace 中的增长不交出。"""
    mine = store.create_topic(HERE).topic_id
    theirs = store.create_topic(SAME_NAME).topic_id
    store.append_interaction(HERE, make_interaction("m1"), mine)
    store.append_interaction(SAME_NAME, make_interaction("t1"), theirs)
    cursor, ends = store.scan_timelines(HERE)
    assert ends == {mine: 1}

    store.append_interaction(SAME_NAME, make_interaction("t2"), theirs)

    assert store.scan_timelines(HERE, after=cursor)[1] == {}
    assert store.scan_timelines(SAME_NAME)[1] == {theirs: 2}


def test_every_owner_with_turns_is_listed_once(store, root):
    """有交互的话题所属的归属各列一次，同名 Workspace 属于另一个用户时分开列出；只有空话题、只登记了
    一轮的归属不列出。原文缺失而停用的话题仍算在它的归属下，末位由扫描报告为空。"""
    registered = make_workspace_identity(workspace_id="registered_workspace")
    assert store.list_workspaces() == ()
    a = store.create_topic(HERE).topic_id
    b = store.create_topic(HERE).topic_id
    store.append_interaction(HERE, make_interaction("a1"), a)
    store.append_interaction(HERE, make_interaction("b1"), b)
    theirs, _ = store.append_interaction(SAME_NAME, make_interaction("t1"), NEW_TOPIC)
    store.create_topic(ELSEWHERE)
    store.register_interaction(registered, "r1", NEW_TOPIC)
    assert sorted(store.list_workspaces(), key=repr) == sorted([HERE, SAME_NAME], key=repr)

    store.close()
    (root / f"{theirs.topic_id}.jsonl").unlink()
    store.open()

    assert sorted(store.list_workspaces(), key=repr) == sorted([HERE, SAME_NAME], key=repr)
    assert store.scan_timelines(SAME_NAME)[1] == {theirs.topic_id: None}


# ---- 按位置读取 ----


def test_range_delivers_the_turns_as_first_written(store, clock):
    """首末都包含，从话题中间开始也按位置交出首次写成的记录。"""
    a = store.create_topic(HERE).topic_id
    written = []
    for interaction_id in ("a1", "a2", "a3"):
        clock.now += 60
        written.append(store.append_interaction(HERE, make_interaction(interaction_id), a)[0])

    assert store.get_interactions(HERE, a, 1, 3) == tuple(written)
    assert store.get_interactions(HERE, a, 2, 3) == tuple(written[1:])
    assert store.get_interactions(HERE, a, 2, 2) == (written[1],)


def test_range_past_the_timeline_is_not_found(store):
    """末位超出时间线时不交出其中已有的几轮。"""
    a = store.create_topic(HERE).topic_id
    store.append_interaction(HERE, make_interaction("a1"), a)
    store.append_interaction(HERE, make_interaction("a2"), a)

    with pytest.raises(ResourceNotFoundError) as caught:
        store.get_interactions(HERE, a, 2, 3)

    assert caught.value.details == {"resource": "interaction"}


@pytest.mark.parametrize(
    ("first", "last"), [(0, 1), (3, 2)], ids=["before-the-first-turn", "reversed"]
)
def test_malformed_range_is_refused_before_reading(store, first, last):
    """不当作索引不符而停用话题；同一话题照常读取。"""
    a = store.create_topic(HERE).topic_id
    record, _ = store.append_interaction(HERE, make_interaction("a1"), a)

    with pytest.raises(ValueError):
        store.get_interactions(HERE, a, first, last)

    assert store.get_interactions(HERE, a, 1, 1) == (record,)


# ---- Workspace 之间 ----


def test_another_workspace_can_neither_reach_nor_reuse_a_topic_and_its_turns(store, root):
    """取题、查归属、读原文、登记、续接与重交都被拒绝，错误中不透露话题；归属方的内容与登记不变。"""
    topic = store.create_topic(HERE)
    a = topic.topic_id
    record, _ = store.append_interaction(HERE, make_interaction("i1"), a)
    store.register_interaction(HERE, "r", a)
    other = store.create_topic(ELSEWHERE).topic_id

    refused = [
        lambda: store.get_topic(ELSEWHERE, a),
        lambda: store.topic_of(ELSEWHERE, "i1"),
        lambda: store.get_interaction(ELSEWHERE, "i1"),
        lambda: store.get_interactions(ELSEWHERE, a, 1, 1),
        lambda: store.topic_of(ELSEWHERE, "r"),
        lambda: store.register_interaction(ELSEWHERE, "r", NEW_TOPIC),
        lambda: store.register_interaction(ELSEWHERE, "i2", a),
        lambda: store.append_interaction(ELSEWHERE, make_interaction("i2"), a),
        lambda: store.append_interaction(ELSEWHERE, make_interaction("i1"), other),
        lambda: store.append_interaction(ELSEWHERE, make_interaction("r"), NEW_TOPIC),
    ]
    for operation in refused:
        with pytest.raises(WorkspaceMismatchError) as caught:
            operation()
        assert caught.value.details == {"resource": "topic"}

    assert store.get_topic(HERE, a) == topic
    assert store.get_interaction(HERE, "i1") == record
    assert store.topic_of(HERE, "r") == a
    assert store.get_interaction(HERE, "i2") is None
    assert _topic_files(root) == sorted([a, other])
