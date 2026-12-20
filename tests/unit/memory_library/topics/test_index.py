"""话题时间线索引的单元测试：打开已有索引的判定、加入记录时的顺序核对与话题的末轮。

保护的契约：
- 文件不存在、不是 SQLite 数据库、索引版本不同或没有进度的文件都不作为索引打开，交由调用方重建；
- 每个话题只建立一次，交互与元信息更新只指向已经建立的话题，交互标识不重复，各话题的位置从 1
  连续递增；违反时抛出 ``ValueError``，索引不变；
- 话题的轮数与末轮的首次接收时间取自位置最大的一轮，不按接收时间取最大；列出话题按建立记录在
  原始文件中的先后；
- 某一偏移之后有交互的话题各列一次，不含偏移处的那一轮，按各话题最后一轮在原始文件中的先后排列；
  最后追加的一轮同样按原始文件的先后取，都不按接收时间；查询只按偏移范围读取交互，不扫完整张交互
  索引，开销不随历史长度增长。
"""

from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest

from hivememory.core.models import Topic, TopicInteraction
from hivememory.memory_library.topics.index import IndexProgress, TopicIndex
from hivememory.memory_library.topics.records import TopicMetadataUpdate
from tests.helpers.sessions import make_interaction
from tests.helpers.workspace import make_identity_scope

_WORKSPACE = make_identity_scope(user_id="u1").workspace_identity


def _topic(topic_id: str) -> Topic:
    return Topic.create(topic_id, _WORKSPACE, created_at=1.0, initial_request="")


def _placed(topic_id: str, position: int, interaction_id: str, received_at: float = 2.0):
    return TopicInteraction(
        topic_id=topic_id,
        position=position,
        received_at=received_at,
        interaction=make_interaction(interaction_id),
    )


def _progress(offset: int) -> IndexProgress:
    return IndexProgress(
        first_record_sha256="h",
        indexed_offset=offset,
        tail_sha256="t",
        topic_count=1,
        interaction_count=1,
    )


@pytest.fixture
def index(tmp_path):
    index = TopicIndex.create(tmp_path / "topics.db")
    with index.transaction():
        index.add(_topic("X"), 0, 100)
        index.add(_placed("X", 1, "I1"), 100, 50)
        index.set_progress(_progress(150))
    yield index
    index.close()


class TestOpen:
    def test_index_with_progress_is_opened(self, index, tmp_path):
        index.close()

        reopened = TopicIndex.open(tmp_path / "topics.db")

        assert reopened is not None
        assert reopened.progress == _progress(150)
        reopened.close()

    @pytest.mark.parametrize("damage", ["missing", "garbage", "other-version", "no-progress"])
    def test_files_that_are_not_a_usable_index_are_not_opened(self, tmp_path, damage):
        path = tmp_path / "topics.db"
        if damage == "garbage":
            path.write_bytes(b"not a database" * 100)
        elif damage in {"other-version", "no-progress"}:
            TopicIndex.create(path).close()
            if damage == "other-version":
                with closing(sqlite3.connect(path)) as connection:
                    connection.execute("PRAGMA user_version = 99")

        assert TopicIndex.open(path) is None


class TestAdd:
    @pytest.mark.parametrize(
        ("record", "match"),
        [
            (_topic("X"), "created twice"),
            (_placed("Z", 1, "I2"), "not created"),
            (_placed("X", 2, "I1"), "recorded twice"),
            (_placed("X", 3, "I2"), "increase by one"),
            (TopicMetadataUpdate(topic_id="Z", topic_title="t", topic_summary=""), "not created"),
        ],
        ids=[
            "topic-twice",
            "interaction-to-unknown-topic",
            "interaction-twice",
            "position-gap",
            "metadata-to-unknown-topic",
        ],
    )
    def test_records_contradicting_the_index_are_rejected(self, index, record, match):
        with pytest.raises(ValueError, match=match):
            with index.transaction():
                index.add(record, 150, 10)

        assert index.topic("X").interaction_count == 1
        assert index.topic("Z") is None
        assert index.progress == _progress(150)


def test_topic_length_comes_from_the_last_position_and_topics_list_in_creation_order(tmp_path):
    """接收时间回拨时末轮仍是位置最大的一轮；后建立的话题即使标识排序靠前也列在后面。"""
    index = TopicIndex.create(tmp_path / "topics.db")
    with index.transaction():
        index.add(_topic("b-first"), 0, 10)
        index.add(_topic("a-second"), 10, 10)
        index.add(_placed("b-first", 1, "I1", received_at=5.0), 20, 10)
        index.add(_placed("b-first", 2, "I2", received_at=3.0), 30, 10)

    rows = index.topics()

    assert [(row.topic_id, row.interaction_count, row.last_received_at) for row in rows] == [
        ("b-first", 2, 3.0),
        ("a-second", 0, None),
    ]
    index.close()


def test_changes_and_the_end_follow_the_order_records_were_written(tmp_path):
    """C1 比 B3 先写进文件、接收时间却更晚；空话题 D 和只在起点之前变化的 A 都不列出。"""
    index = TopicIndex.create(tmp_path / "topics.db")
    with index.transaction():
        for offset, topic_id in enumerate("ABCD"):
            index.add(_topic(topic_id), offset * 10, 10)
        for offset, (topic_id, position, interaction_id, received_at) in enumerate(
            [
                ("A", 1, "A1", 1.0),
                ("B", 1, "B1", 2.0),
                ("A", 2, "A2", 3.0),
                ("B", 2, "B2", 4.0),
                ("C", 1, "C1", 9.0),
                ("B", 3, "B3", 5.0),
            ],
            start=4,
        ):
            index.add(_placed(topic_id, position, interaction_id, received_at), offset * 10, 10)
    after_a2 = index.interaction("A2").offset

    rows = index.topics_changed_after(after_a2)

    assert [(row.topic_id, row.interaction_count, row.last_received_at) for row in rows] == [
        ("C", 1, 9.0),
        ("B", 3, 5.0),
    ]
    assert index.last_interaction_id() == "B3"
    index.close()


def test_changes_after_an_offset_do_not_scan_the_whole_interaction_index(tmp_path):
    """周期检查每次都按偏移查新增交互；查询计划扫完整张交互表时，开销随全部历史增长。"""
    path = tmp_path / "topics.db"
    TopicIndex.create(path).close()
    connection = sqlite3.connect(path, isolation_level=None)
    index = TopicIndex(connection)
    with index.transaction():
        index.add(_topic("A"), 0, 10)
        index.add(_placed("A", 1, "A1"), 10, 10)
        index.add(_placed("A", 2, "A2"), 20, 10)
    statements: list[str] = []
    connection.set_trace_callback(statements.append)
    index.topics_changed_after(10)
    connection.set_trace_callback(None)

    plan = [
        detail
        for statement in statements
        for *_, detail in connection.execute(
            f"EXPLAIN QUERY PLAN {statement}", [10] * statement.count("?")
        )
    ]
    index.close()

    assert plan
    assert not [detail for detail in plan if detail.startswith("SCAN interactions")]
