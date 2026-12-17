"""话题时间线存储的单元测试：建立与重复建立、追加与重交、元信息更新、读取范围与目录的独占访问。

被测对象：``TopicStore`` 在临时目录中的真实原始文件与索引上读写，时间由可控时钟给出。
保护的契约：
- 建立即是合法的空话题，读取得到零轮；重复建立核对初始元信息，一致时返回当前的话题，不重置建立
  时间、标题与摘要，不同时报告冲突；
- 追加不隐式建立话题，目标话题不存在时什么都不写；
- 位置在各话题内从 1 起按成功追加的顺序确定，时钟相同或回拨不影响位置；只取归属的查询回答首次
  收下的话题，没有收下时为空；
- 追加说明这次是否新增：首次写成为真，重交为假；
- 重交按交互标识核对：内容一致时返回首次的归属、位置与接收时间，即使这次指定了另一个话题；补上
  原先未知的来源时间或模型也报告冲突，首次的记录保留；标识不同的两轮即使原话相同也分别保留；
- 元信息成组更新：当前值已等于新值时直接成功、不再写；上次读到的值过期时报告冲突；写成过一次
  更新的话题算已命名，没有写成的不算；
- 近期话题表随话题池写入，重新打开后按原顺序读回，索引重建时清空，原文不受影响；
- 读取范围须满足 1 ≤ 首位置 ≤ 末位置 ≤ 当前轮数，话题不存在与话题为空分开报告；
- 同一目录同一时间只能由一个 Store 打开；建库要求目录尚不存在。
"""

from __future__ import annotations

import pytest

from hivememory.core.errors import (
    ResourceNotFoundError,
    ResourceUnavailableError,
    TopicConflictError,
)
from hivememory.memory_library.topics import TopicStore
from hivememory.memory_library.topics.store import RECORDS_FILE
from tests.helpers.sessions import make_interaction
from tests.helpers.topics import FakeClock
from tests.helpers.workspace import make_identity_scope

_WORKSPACE = make_identity_scope(user_id="u1").workspace_identity
_REQUEST = "帮我比较两套部署方案"


@pytest.fixture
def clock() -> FakeClock:
    clock = FakeClock()
    clock.now = 100.0
    return clock


@pytest.fixture
def store(tmp_path, clock):
    store = TopicStore.initialize(
        tmp_path / "timeline", _WORKSPACE, topic_id="X", initial_request=_REQUEST, clock=clock
    )
    yield store
    store.close()


def _records_size(tmp_path) -> int:
    return (tmp_path / "timeline" / RECORDS_FILE).stat().st_size


class TestCreate:
    def test_created_topic_is_an_empty_topic(self, store):
        store.create_topic("Y", "")

        overview = store.get_topic("Y")
        assert (overview.topic.topic_title, overview.topic.topic_summary) == ("新建话题", "")
        assert (overview.interaction_count, overview.last_received_at) == (0, None)
        assert not overview.named
        assert store.read("Y") == []
        assert store.get_topic("X").topic.topic_summary == _REQUEST

    def test_repeated_creation_returns_the_current_topic_without_resetting_it(self, store, clock):
        store.update_metadata(
            "X",
            seen_title="新建话题",
            seen_summary=_REQUEST,
            topic_title="部署方案比较",
            topic_summary="比较两套方案的取舍",
        )
        clock.now = 500.0

        topic = store.create_topic("X", _REQUEST)

        assert (topic.created_at, topic.topic_title, topic.topic_summary) == (
            100.0,
            "部署方案比较",
            "比较两套方案的取舍",
        )

    def test_repeated_creation_with_another_request_conflicts(self, store):
        with pytest.raises(TopicConflictError) as error:
            store.create_topic("X", "另一个请求")

        assert error.value.details == {"reason": "initial_metadata_differs", "topic_id": "X"}
        assert store.get_topic("X").topic.topic_summary == _REQUEST


class TestAppend:
    def test_append_does_not_create_a_missing_topic(self, store, tmp_path):
        size = _records_size(tmp_path)

        with pytest.raises(ResourceNotFoundError):
            store.append("Z", make_interaction("I1"))

        assert store.get_topic("Z") is None
        assert store.lookup("I1") is None
        assert store.topic_of_interaction("I1") is None
        assert _records_size(tmp_path) == size

    def test_positions_follow_successful_appends_per_topic_whatever_the_clock(self, store, clock):
        store.create_topic("Y", "")

        first, first_appended = store.append("X", make_interaction("I1"))
        other, other_appended = store.append("Y", make_interaction("I2"))
        clock.now = 90.0
        second, second_appended = store.append("X", make_interaction("I3"))

        assert [(p.topic_id, p.position, p.received_at) for p in (first, other, second)] == [
            ("X", 1, 100.0),
            ("Y", 1, 100.0),
            ("X", 2, 90.0),
        ]
        assert (first_appended, other_appended, second_appended) == (True, True, True)
        assert [p.interaction.interaction_id for p in store.read("X")] == ["I1", "I3"]
        assert store.get_topic("X").last_received_at == 90.0
        assert [store.topic_of_interaction(i) for i in ("I1", "I2", "I3", "I4")] == [
            "X",
            "Y",
            "X",
            None,
        ]

    def test_redelivery_returns_the_first_placement_even_to_another_topic(self, store, clock):
        store.create_topic("Y", "")
        store.append("X", make_interaction("I1"))
        clock.now = 200.0

        placed, appended = store.append("Y", make_interaction("I1"))

        assert (placed.topic_id, placed.position, placed.received_at) == ("X", 1, 100.0)
        assert not appended
        assert store.topic_of_interaction("I1") == "X"
        assert store.get_topic("X").interaction_count == 1
        assert store.get_topic("Y").interaction_count == 0

    @pytest.mark.parametrize(
        "changed", [{"completed_at": 1700000000.0}, {"model_used": "glm-5"}], ids=["time", "model"]
    )
    def test_redelivery_with_different_content_conflicts_and_keeps_the_first(self, store, changed):
        store.append("X", make_interaction("I1"))

        with pytest.raises(TopicConflictError) as error:
            store.append("X", make_interaction("I1", **changed))

        assert error.value.details == {
            "reason": "interaction_differs",
            "interaction_id": "I1",
            "topic_id": "X",
        }
        [kept] = store.read("X")
        assert kept.interaction == make_interaction("I1")

    def test_distinct_interactions_with_the_same_words_are_both_kept(self, store):
        store.append("X", make_interaction("I1", user_message="同一句话"))

        placed, appended = store.append("X", make_interaction("I2", user_message="同一句话"))

        assert (placed.position, appended) == (2, True)


class TestUpdateMetadata:
    def test_update_replaces_title_and_summary_together(self, store, clock):
        store.append("X", make_interaction("I1"))
        clock.now = 300.0

        topic = store.update_metadata(
            "X",
            seen_title="新建话题",
            seen_summary=_REQUEST,
            topic_title="标题",
            topic_summary="摘要",
        )

        overview = store.get_topic("X")
        assert overview.topic == topic
        assert (topic.topic_title, topic.topic_summary, topic.created_at) == ("标题", "摘要", 100.0)
        assert (overview.interaction_count, overview.last_received_at) == (1, 100.0)
        assert overview.named

    def test_update_to_the_current_values_writes_nothing_and_leaves_the_topic_unnamed(
        self, store, tmp_path
    ):
        size = _records_size(tmp_path)

        store.update_metadata(
            "X",
            seen_title="新建话题",
            seen_summary=_REQUEST,
            topic_title="新建话题",
            topic_summary=_REQUEST,
        )

        assert _records_size(tmp_path) == size
        assert not store.get_topic("X").named

    def test_retrying_an_applied_update_succeeds_without_writing(self, store, tmp_path):
        store.update_metadata(
            "X",
            seen_title="新建话题",
            seen_summary=_REQUEST,
            topic_title="标题",
            topic_summary="摘要",
        )
        size = _records_size(tmp_path)

        topic = store.update_metadata(
            "X",
            seen_title="新建话题",
            seen_summary=_REQUEST,
            topic_title="标题",
            topic_summary="摘要",
        )

        assert (topic.topic_title, topic.topic_summary) == ("标题", "摘要")
        assert _records_size(tmp_path) == size

    def test_update_from_stale_values_conflicts(self, store):
        store.update_metadata(
            "X",
            seen_title="新建话题",
            seen_summary=_REQUEST,
            topic_title="标题",
            topic_summary="摘要",
        )

        with pytest.raises(TopicConflictError) as error:
            store.update_metadata(
                "X",
                seen_title="新建话题",
                seen_summary=_REQUEST,
                topic_title="旧请求的标题",
                topic_summary="旧请求的摘要",
            )

        assert error.value.details == {"reason": "metadata_changed", "topic_id": "X"}
        assert store.get_topic("X").topic.topic_title == "标题"

    def test_update_of_a_missing_topic_is_not_found(self, store):
        with pytest.raises(ResourceNotFoundError):
            store.update_metadata(
                "Z", seen_title="新建话题", seen_summary="", topic_title="t", topic_summary=""
            )


class TestRecentTopics:
    def test_recent_topics_survive_reopening_but_not_an_index_rebuild(self, store, tmp_path):
        store.create_topic("Y", "")
        store.save_recent_topic_ids(["Y", "X"])
        store.close()

        reopened = TopicStore.open(tmp_path / "timeline", _WORKSPACE)
        try:
            assert reopened.recent_topic_ids() == ["Y", "X"]
        finally:
            reopened.close()

        rebuilt = TopicStore.open(tmp_path / "timeline", _WORKSPACE, rebuild_index=True)
        try:
            assert rebuilt.recent_topic_ids() == []
            assert {o.topic.topic_id for o in rebuilt.list_topics()} == {"X", "Y"}
        finally:
            rebuilt.close()


class TestRead:
    @pytest.fixture
    def three_turns(self, store):
        for interaction_id in ("I1", "I2", "I3"):
            store.append("X", make_interaction(interaction_id))
        return store

    @pytest.mark.parametrize(
        ("first", "last", "expected"),
        [
            (2, 3, ["I2", "I3"]),
            (2, 2, ["I2"]),
            (None, None, ["I1", "I2", "I3"]),
            (2, None, ["I2", "I3"]),
        ],
        ids=["closed-range", "one-turn", "whole-topic", "from-position"],
    )
    def test_reads_return_turns_in_position_order(self, three_turns, first, last, expected):
        turns = three_turns.read("X", first, last)

        assert [turn.interaction.interaction_id for turn in turns] == expected
        assert [turn.position for turn in turns] == [int(i[1]) for i in expected]

    @pytest.mark.parametrize(
        ("first", "last"), [(0, 1), (3, 2), (2, 4)], ids=["below-one", "reversed", "beyond-end"]
    )
    def test_ranges_outside_the_timeline_are_rejected(self, three_turns, first, last):
        with pytest.raises(ValueError, match="outside the topic"):
            three_turns.read("X", first, last)

    def test_missing_topic_differs_from_an_empty_topic(self, store):
        store.create_topic("Y", "")

        assert store.read("Y") == []
        with pytest.raises(ValueError, match="outside the topic"):
            store.read("Y", 1, 1)
        with pytest.raises(ResourceNotFoundError):
            store.read("Z")


class TestDirectory:
    def test_second_store_on_the_same_directory_is_busy(self, store, tmp_path):
        with pytest.raises(ResourceUnavailableError) as error:
            TopicStore.open(tmp_path / "timeline", _WORKSPACE)

        assert error.value.details["reason"] == "busy"
        store.close()
        with TopicStore.open(tmp_path / "timeline", _WORKSPACE) as reopened:
            assert reopened.get_topic("X") is not None

    def test_initialize_requires_a_new_directory(self, tmp_path):
        directory = tmp_path / "existing"
        directory.mkdir()

        with pytest.raises(ValueError, match="already exists"):
            TopicStore.initialize(directory, _WORKSPACE, topic_id="X", initial_request="")

        assert list(directory.iterdir()) == []
