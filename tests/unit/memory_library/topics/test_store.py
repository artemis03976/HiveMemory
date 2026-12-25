"""TopicStore：重复建立与重交的核对、话题内的追加顺序、新开话题，以及 Workspace 之间的隔离。"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from hivememory.core.errors import (
    ResourceNotFoundError,
    StorageReadError,
    StorageWriteError,
    TopicConflictError,
    WorkspaceMismatchError,
)
from hivememory.memory_library.topics.file_storage import FileTopicStorage
from hivememory.memory_library.topics.models import TopicInteraction
from hivememory.memory_library.topics.store import TopicStore
from tests.helpers.topics import TOPIC_A, TOPIC_B, make_interaction, make_topic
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
def storage(tmp_path) -> FileTopicStorage:
    return FileTopicStorage(tmp_path / "topics")


@pytest.fixture
def store(storage, clock) -> Iterator[TopicStore]:
    store = TopicStore(storage, clock=clock)
    store.open()
    yield store
    store.close()


def _fail_to_write(_record: TopicInteraction) -> None:
    raise StorageWriteError(details={"resource": "topic"})


def _open_without_first_turn(store, storage, workspace, interaction, summary) -> None:
    """新开话题只做到建立：第一轮写入失败，留下一个空话题。"""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(storage, "insert_interaction", _fail_to_write)
        with pytest.raises(StorageWriteError):
            store.append_to_new_topic(workspace, interaction, summary=summary)


def test_repeated_create_returns_the_first_topic(store):
    """初始标题与摘要一致时沿用首次的建立时间。"""
    first = store.create(make_topic(topic_summary="看看报错", created_at=100.0))

    assert store.create(make_topic(topic_summary="看看报错", created_at=900.0)) == first
    assert store.get(HERE, TOPIC_A) == first


@pytest.mark.parametrize("changed", [{"topic_title": "报错"}, {"topic_summary": "另一个请求"}])
def test_create_with_different_initial_text_is_refused(store, changed):
    first = store.create(make_topic(topic_summary="看看报错"))

    with pytest.raises(TopicConflictError) as caught:
        store.create(make_topic(**{"topic_summary": "看看报错", **changed}))

    assert caught.value.details["reason"] == "initial_metadata_differs"
    assert store.get(HERE, TOPIC_A) == first


def test_positions_follow_the_order_of_appending(store, clock):
    """位置在各话题内从 1 连续递增；来源时间更早、接收时钟回拨都不改变先后。"""
    store.create(make_topic(TOPIC_A))
    store.create(make_topic(TOPIC_B))
    late = make_interaction("late", started_at=5.0, completed_at=6.0)

    store.append(HERE, TOPIC_A, make_interaction("i1", started_at=800.0))
    store.append(HERE, TOPIC_B, make_interaction("other"))
    clock.now = 10.0
    record, appended = store.append(HERE, TOPIC_A, late)

    assert appended is True
    assert record == TopicInteraction(
        topic_id=TOPIC_A, position=2, received_at=10.0, interaction=late
    )


def test_redelivered_turn_keeps_its_first_place(store, clock):
    """相同内容重交时，即使改投另一个话题，也返回首次的话题、位置与接收时间。"""
    store.create(make_topic(TOPIC_A))
    store.create(make_topic(TOPIC_B))
    first, _ = store.append(HERE, TOPIC_A, make_interaction("i1"))
    clock.now = 2000.0

    assert store.append(HERE, TOPIC_B, make_interaction("i1")) == (first, False)
    following, _ = store.append(HERE, TOPIC_B, make_interaction("i2"))
    assert following.position == 1


@pytest.mark.parametrize(
    "changed", [{"text": "换了一个问题"}, {"completed_at": 6.0}], ids=["text", "time-filled-in"]
)
def test_same_identifier_with_different_content_is_refused(store, changed):
    """封口之后补上原先未知的结束时间也算另一份内容；原记录保持不变。"""
    store.create(make_topic())
    first, _ = store.append(HERE, TOPIC_A, make_interaction("i1"))

    with pytest.raises(TopicConflictError) as caught:
        store.append(HERE, TOPIC_A, make_interaction("i1", **changed))

    assert caught.value.details["reason"] == "interaction_differs"
    assert store.lookup(HERE, "i1") == first


def test_same_text_under_another_identifier_is_another_turn(store):
    store.create(make_topic())
    store.append(HERE, TOPIC_A, make_interaction("i1", "继续"))

    record, appended = store.append(HERE, TOPIC_A, make_interaction("i2", "继续"))

    assert (record.position, appended) == (2, True)


def test_append_does_not_create_the_topic(store):
    with pytest.raises(ResourceNotFoundError):
        store.append(HERE, TOPIC_A, make_interaction("i1"))

    assert store.get(HERE, TOPIC_A) is None
    assert store.lookup(HERE, "i1") is None


def test_each_new_turn_opens_its_own_topic(store):
    """新话题跟着交互标识走：标识不同就是另一轮，正文与摘要都相同也各开一个。"""
    first, _ = store.append_to_new_topic(HERE, make_interaction("i1", "继续"), summary="继续")
    second, _ = store.append_to_new_topic(HERE, make_interaction("i2", "继续"), summary="继续")

    assert first.topic_id != second.topic_id
    assert (first.position, second.position) == (1, 1)


def test_interrupted_new_topic_is_reused_as_first_created(store, storage, clock, tmp_path):
    """建立话题之后、写成第一轮之前中断：重试落在同一个话题，沿用首次的建立时间与摘要。

    这次给出的摘要不同也不拒绝：同一轮派生出的只会是同一个话题。
    """
    interaction = make_interaction("i1")
    _open_without_first_turn(store, storage, HERE, interaction, "看看报错")
    clock.now = 2000.0

    record, appended = store.append_to_new_topic(HERE, interaction, summary="换了一种节选")

    topic = store.get(HERE, record.topic_id)
    assert (record.position, record.received_at, appended) == (1, 2000.0, True)
    assert (topic.created_at, topic.topic_title, topic.topic_summary) == (1000.0, "", "看看报错")
    assert [path.stem for path in (tmp_path / "topics").glob("*.jsonl")] == [record.topic_id]


def test_received_turn_asking_for_a_new_topic_opens_none(store, tmp_path):
    """已经收下的一轮要求新开：返回首次的记录；内容不同时报告冲突。两种情况都不建立话题。"""
    store.create(make_topic(TOPIC_A))
    first, _ = store.append(HERE, TOPIC_A, make_interaction("i1"))

    assert store.append_to_new_topic(HERE, make_interaction("i1"), summary="") == (first, False)
    with pytest.raises(TopicConflictError):
        store.append_to_new_topic(HERE, make_interaction("i1", "换了一个问题"), summary="")
    assert [path.stem for path in (tmp_path / "topics").glob("*.jsonl")] == [TOPIC_A]


def test_no_topic_is_opened_when_the_lookup_fails(store, tmp_path):
    """查不清这一轮是否已经收下时报告故障，不能当作从未收下而另建话题。"""
    store.create(make_topic(TOPIC_A))
    store.append(HERE, TOPIC_A, make_interaction("i1"))
    path = tmp_path / "topics" / f"{TOPIC_A}.jsonl"
    path.write_bytes(path.read_bytes()[:-10])

    with pytest.raises(StorageReadError):
        store.append_to_new_topic(HERE, make_interaction("i1"), summary="")

    assert list(path.parent.glob("*.jsonl")) == [path]


def test_new_topic_left_by_another_workspace_is_not_taken_over(store, storage):
    """另一个 Workspace 为同一交互标识建立了话题、没有写成第一轮：这里要求新开时拒绝，不接着用它。"""
    _open_without_first_turn(store, storage, ELSEWHERE, make_interaction("i1"), "")

    with pytest.raises(WorkspaceMismatchError) as caught:
        store.append_to_new_topic(HERE, make_interaction("i1"), summary="")

    assert caught.value.details == {"resource": "topic"}
    assert store.lookup(HERE, "i1") is None


def test_another_workspace_can_neither_reach_nor_reuse_a_topic_and_its_turns(store):
    """取得、查找、追加与重复占用同一标识都被拒绝，错误中不透露话题；归属方的内容不变。"""
    topic = store.create(make_topic(TOPIC_A))
    record, _ = store.append(HERE, TOPIC_A, make_interaction("i1"))
    store.create(make_topic(TOPIC_B, workspace=ELSEWHERE))

    assert store.get(ELSEWHERE, TOPIC_A) is None
    refused = [
        lambda: store.create(make_topic(TOPIC_A, workspace=ELSEWHERE)),
        lambda: store.lookup(ELSEWHERE, "i1"),
        lambda: store.append(ELSEWHERE, TOPIC_A, make_interaction("i2")),
        lambda: store.append(ELSEWHERE, TOPIC_B, make_interaction("i1")),
    ]
    for operation in refused:
        with pytest.raises(WorkspaceMismatchError) as caught:
            operation()
        assert caught.value.details == {"resource": "topic"}

    assert store.get(HERE, TOPIC_A) == topic
    assert store.lookup(HERE, "i1") == record
    assert store.lookup(HERE, "i2") is None
