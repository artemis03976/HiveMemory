"""TopicStore：重复建立与重交的核对、话题内的追加顺序，以及 Workspace 之间的隔离。"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from hivememory.core.errors import (
    ResourceNotFoundError,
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
def store(tmp_path, clock) -> Iterator[TopicStore]:
    store = TopicStore(FileTopicStorage(tmp_path / "topics"), clock=clock)
    store.open()
    yield store
    store.close()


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
