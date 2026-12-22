"""话题库 Store 的单元测试：建立与重复建立、追加与重交、元信息更新、概况、读取范围与增量。

被测对象：``TopicStore``，以临时目录中的真实 ``FileTopicStorage`` 为协作者，时间由可控时钟给出。目录、
独占访问与恢复由文件存储的测试守护。
保护的契约：
- 建立即是合法的空话题，读取得到零轮；明确地重复建立时核对初始元信息，一致时返回当前的话题，不重置建立
  时间、标题与摘要，不同时报告冲突；只要求话题存在时，已有的话题直接沿用，不比较初始请求；
- 追加不隐式建立话题，目标话题不存在时什么都不写；
- 位置在各话题内从 1 起按成功追加的顺序确定，时钟相同或回拨不影响位置；只取归属的查询回答首次
  收下的话题，没有收下时为空；
- 追加说明这次是否新增：首次写成为真，重交为假；
- 重交按交互标识核对：内容一致时返回首次的归属、位置与接收时间，即使这次指定了另一个话题；补上
  原先未知的来源时间或模型也报告冲突，首次的记录保留；标识不同的两轮即使原话相同也分别保留；
- 元信息成组更新：当前值已等于新值时直接成功、不再写；上次读到的值过期时报告冲突；写成过一次
  更新的话题算已命名，没有写成的不算；
- 按标识取概况时保留输入的顺序与重复项，跳过不存在的；没有标识时为空，不扩大为全部；
- 近期话题表随话题池写入，重新打开后按原顺序读回，索引重建时清空，原文不受影响；
- 读取范围须满足 1 ≤ 首位置 ≤ 末位置 ≤ 当前轮数，话题不存在与话题为空分开报告；按范围取计量用同样的
  范围规则，给出各轮的位置、首次接收时间与原文的估算 token 数；
- 增量从起点那一轮之后算起，起点为空时从第一轮算起，只列出收到交互的话题，末端随同一次读取给出；建立
  话题、更新元信息与重交都不算新交互，也不移动末端；起点不是收下的交互时报告不存在。
"""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest

from hivememory.core.errors import ResourceNotFoundError, TopicConflictError
from hivememory.core.models import TopicOverview
from hivememory.memory_library.topics import FileTopicStorage, SingleTopicStorage, TopicStore
from hivememory.memory_library.topics.directory import RECORDS_FILE
from hivememory.memory_library.topics.file_storage import workspace_directory_name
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
    store = TopicStore(FileTopicStorage(tmp_path / "topics"), clock=clock)
    store.open()
    store.create_topic(_WORKSPACE, "X", _REQUEST)
    yield store
    store.close()


def _directory(tmp_path) -> Path:
    return tmp_path / "topics" / workspace_directory_name(_WORKSPACE)


def _records_size(tmp_path) -> int:
    return (_directory(tmp_path) / RECORDS_FILE).stat().st_size


def _overview(store: TopicStore, topic_id: str) -> TopicOverview:
    [overview] = store.get_topics(_WORKSPACE, (topic_id,))
    return overview


class TestCreate:
    def test_created_topic_is_an_empty_topic(self, store):
        store.create_topic(_WORKSPACE, "Y", "")

        overview = _overview(store, "Y")
        assert (overview.topic.topic_title, overview.topic.topic_summary) == ("新建话题", "")
        assert (overview.interaction_count, overview.last_received_at) == (0, None)
        assert not overview.named
        assert store.read(_WORKSPACE, "Y") == ()
        assert _overview(store, "X").topic.topic_summary == _REQUEST

    def test_repeated_creation_returns_the_current_topic_without_resetting_it(self, store, clock):
        store.update_metadata(
            _WORKSPACE,
            "X",
            seen_title="新建话题",
            seen_summary=_REQUEST,
            topic_title="部署方案比较",
            topic_summary="比较两套方案的取舍",
        )
        clock.now = 500.0

        topic = store.create_topic(_WORKSPACE, "X", _REQUEST)

        assert (topic.created_at, topic.topic_title, topic.topic_summary) == (
            100.0,
            "部署方案比较",
            "比较两套方案的取舍",
        )

    def test_repeated_creation_with_another_request_conflicts(self, store):
        with pytest.raises(TopicConflictError) as error:
            store.create_topic(_WORKSPACE, "X", "另一个请求")

        assert error.value.details == {"reason": "initial_metadata_differs", "topic_id": "X"}
        assert _overview(store, "X").topic.topic_summary == _REQUEST

    def test_a_topic_is_created_only_when_missing_and_otherwise_kept_as_it_is(
        self, store, clock, tmp_path
    ):
        store.update_metadata(
            _WORKSPACE,
            "X",
            seen_title="新建话题",
            seen_summary=_REQUEST,
            topic_title="部署方案比较",
            topic_summary="比较两套方案的取舍",
        )
        named, size = _overview(store, "X"), _records_size(tmp_path)

        kept = store.create_topic_if_missing(_WORKSPACE, "X", "另一个请求")
        size_after_keeping = _records_size(tmp_path)
        clock.now = 500.0
        created = store.create_topic_if_missing(_WORKSPACE, "Y", "另一个请求")

        assert (kept, _overview(store, "X"), size_after_keeping) == (False, named, size)
        topic = _overview(store, "Y").topic
        assert (created, topic.created_at, topic.topic_summary) == (True, 500.0, "另一个请求")


class TestAppend:
    def test_append_does_not_create_a_missing_topic(self, store, tmp_path):
        size = _records_size(tmp_path)

        with pytest.raises(ResourceNotFoundError):
            store.append(_WORKSPACE, "Z", make_interaction("I1"))

        assert store.get_topics(_WORKSPACE, ("Z",)) == ()
        assert store.lookup(_WORKSPACE, "I1") is None
        assert store.topic_of_interaction(_WORKSPACE, "I1") is None
        assert _records_size(tmp_path) == size

    def test_positions_follow_successful_appends_per_topic_whatever_the_clock(self, store, clock):
        store.create_topic(_WORKSPACE, "Y", "")

        first, first_appended = store.append(_WORKSPACE, "X", make_interaction("I1"))
        other, other_appended = store.append(_WORKSPACE, "Y", make_interaction("I2"))
        clock.now = 90.0
        second, second_appended = store.append(_WORKSPACE, "X", make_interaction("I3"))

        assert [(p.topic_id, p.position, p.received_at) for p in (first, other, second)] == [
            ("X", 1, 100.0),
            ("Y", 1, 100.0),
            ("X", 2, 90.0),
        ]
        assert (first_appended, other_appended, second_appended) == (True, True, True)
        assert [p.interaction.interaction_id for p in store.read(_WORKSPACE, "X")] == ["I1", "I3"]
        assert _overview(store, "X").last_received_at == 90.0
        assert [store.topic_of_interaction(_WORKSPACE, i) for i in ("I1", "I2", "I3", "I4")] == [
            "X",
            "Y",
            "X",
            None,
        ]

    def test_redelivery_returns_the_first_placement_even_to_another_topic(self, store, clock):
        store.create_topic(_WORKSPACE, "Y", "")
        store.append(_WORKSPACE, "X", make_interaction("I1"))
        clock.now = 200.0

        placed, appended = store.append(_WORKSPACE, "Y", make_interaction("I1"))

        assert (placed.topic_id, placed.position, placed.received_at) == ("X", 1, 100.0)
        assert not appended
        assert store.topic_of_interaction(_WORKSPACE, "I1") == "X"
        assert _overview(store, "X").interaction_count == 1
        assert _overview(store, "Y").interaction_count == 0

    @pytest.mark.parametrize(
        "changed", [{"completed_at": 1700000000.0}, {"model_used": "glm-5"}], ids=["time", "model"]
    )
    def test_redelivery_with_different_content_conflicts_and_keeps_the_first(self, store, changed):
        store.append(_WORKSPACE, "X", make_interaction("I1"))

        with pytest.raises(TopicConflictError) as error:
            store.append(_WORKSPACE, "X", make_interaction("I1", **changed))

        assert error.value.details == {
            "reason": "interaction_differs",
            "interaction_id": "I1",
            "topic_id": "X",
        }
        [kept] = store.read(_WORKSPACE, "X")
        assert kept.interaction == make_interaction("I1")

    def test_distinct_interactions_with_the_same_words_are_both_kept(self, store):
        store.append(_WORKSPACE, "X", make_interaction("I1", user_message="同一句话"))

        placed, appended = store.append(
            _WORKSPACE, "X", make_interaction("I2", user_message="同一句话")
        )

        assert (placed.position, appended) == (2, True)


class TestUpdateMetadata:
    def test_update_replaces_title_and_summary_together(self, store, clock):
        store.append(_WORKSPACE, "X", make_interaction("I1"))
        clock.now = 300.0

        topic = store.update_metadata(
            _WORKSPACE,
            "X",
            seen_title="新建话题",
            seen_summary=_REQUEST,
            topic_title="标题",
            topic_summary="摘要",
        )

        overview = _overview(store, "X")
        assert overview.topic == topic
        assert (topic.topic_title, topic.topic_summary, topic.created_at) == ("标题", "摘要", 100.0)
        assert (overview.interaction_count, overview.last_received_at) == (1, 100.0)
        assert overview.named

    def test_update_to_the_current_values_writes_nothing_and_leaves_the_topic_unnamed(
        self, store, tmp_path
    ):
        size = _records_size(tmp_path)

        store.update_metadata(
            _WORKSPACE,
            "X",
            seen_title="新建话题",
            seen_summary=_REQUEST,
            topic_title="新建话题",
            topic_summary=_REQUEST,
        )

        assert _records_size(tmp_path) == size
        assert not _overview(store, "X").named

    def test_retrying_an_applied_update_succeeds_without_writing(self, store, tmp_path):
        store.update_metadata(
            _WORKSPACE,
            "X",
            seen_title="新建话题",
            seen_summary=_REQUEST,
            topic_title="标题",
            topic_summary="摘要",
        )
        size = _records_size(tmp_path)

        topic = store.update_metadata(
            _WORKSPACE,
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
            _WORKSPACE,
            "X",
            seen_title="新建话题",
            seen_summary=_REQUEST,
            topic_title="标题",
            topic_summary="摘要",
        )

        with pytest.raises(TopicConflictError) as error:
            store.update_metadata(
                _WORKSPACE,
                "X",
                seen_title="新建话题",
                seen_summary=_REQUEST,
                topic_title="旧请求的标题",
                topic_summary="旧请求的摘要",
            )

        assert error.value.details == {"reason": "metadata_changed", "topic_id": "X"}
        assert _overview(store, "X").topic.topic_title == "标题"

    def test_update_of_a_missing_topic_is_not_found(self, store):
        with pytest.raises(ResourceNotFoundError):
            store.update_metadata(
                _WORKSPACE,
                "Z",
                seen_title="新建话题",
                seen_summary="",
                topic_title="t",
                topic_summary="",
            )


class TestOverviews:
    def test_topics_follow_the_requested_order_with_repeats_and_without_missing_ones(self, store):
        store.create_topic(_WORKSPACE, "Y", "")

        found = store.get_topics(_WORKSPACE, ("Y", "gone", "X", "Y"))

        assert [overview.topic.topic_id for overview in found] == ["Y", "X", "Y"]
        assert store.get_topics(_WORKSPACE, ()) == ()


class TestRecentTopics:
    def test_recent_topics_survive_reopening_but_not_an_index_rebuild(self, store, tmp_path):
        store.create_topic(_WORKSPACE, "Y", "")
        store.save_recent_topic_ids(_WORKSPACE, ("Y", "X"))
        store.close()

        store.open()
        reopened = store.recent_topic_ids(_WORKSPACE)
        store.close()
        rebuilt = TopicStore(
            SingleTopicStorage(_directory(tmp_path), _WORKSPACE, rebuild_index=True)
        )
        with closing(rebuilt):
            rebuilt.open()

            assert rebuilt.recent_topic_ids(_WORKSPACE) == ()
            assert [_overview(rebuilt, topic_id).topic.topic_id for topic_id in "XY"] == ["X", "Y"]
        assert reopened == ("Y", "X")


class TestRead:
    @pytest.fixture
    def three_turns(self, store):
        for interaction_id in ("I1", "I2", "I3"):
            store.append(_WORKSPACE, "X", make_interaction(interaction_id))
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
        turns = three_turns.read(_WORKSPACE, "X", first, last)

        assert [turn.interaction.interaction_id for turn in turns] == expected
        assert [turn.position for turn in turns] == [int(i[1]) for i in expected]

    @pytest.mark.parametrize(
        ("first", "last"), [(0, 1), (3, 2), (2, 4)], ids=["below-one", "reversed", "beyond-end"]
    )
    def test_ranges_outside_the_timeline_are_rejected(self, three_turns, first, last):
        with pytest.raises(ValueError, match="outside the topic"):
            three_turns.read(_WORKSPACE, "X", first, last)

    def test_missing_topic_differs_from_an_empty_topic(self, store):
        store.create_topic(_WORKSPACE, "Y", "")

        assert store.read(_WORKSPACE, "Y") == ()
        with pytest.raises(ValueError, match="outside the topic"):
            store.read(_WORKSPACE, "Y", 1, 1)
        with pytest.raises(ResourceNotFoundError):
            store.read(_WORKSPACE, "Z")

    def test_measures_give_each_turn_its_position_receive_time_and_estimate(self, store, clock):
        for interaction_id, chars in (("I1", 40), ("I2", 400), ("I3", 4000)):
            clock.now += 10
            store.append(_WORKSPACE, "X", make_interaction(interaction_id, "a" * chars))

        measures = store.read_measures(_WORKSPACE, "X", 2, 3)

        # 每轮只有一条 ASCII 用户消息，估算量是字符数的四分之一。
        assert [(m.position, m.received_at, m.estimated_tokens) for m in measures] == [
            (2, 120.0, 100),
            (3, 130.0, 1000),
        ]

    def test_measure_ranges_outside_the_timeline_are_rejected(self, three_turns):
        with pytest.raises(ValueError, match="outside the topic"):
            three_turns.read_measures(_WORKSPACE, "X", 2, 4)


def _changes(store, after: str | None) -> tuple[list[tuple[str, int]], str | None]:
    """``after`` 之后有新交互的话题与轮数，以及同一次读取的末端。"""
    changed, end = store.list_topics_changed_after(_WORKSPACE, after)
    return [(o.topic.topic_id, o.interaction_count) for o in changed], end


class TestChanges:
    def test_changes_start_after_the_given_interaction(self, store):
        store.create_topic(_WORKSPACE, "Y", "")
        for topic_id, interaction_id in [("X", "I1"), ("Y", "I2"), ("X", "I3")]:
            store.append(_WORKSPACE, topic_id, make_interaction(interaction_id))

        assert _changes(store, "I2") == ([("X", 2)], "I3")

    def test_creation_renaming_and_redelivery_are_not_changes(self, store):
        store.append(_WORKSPACE, "X", make_interaction("I1"))
        end = store.list_topics(_WORKSPACE)[1]

        store.create_topic(_WORKSPACE, "Y", "")
        store.update_metadata(
            _WORKSPACE,
            "X",
            seen_title="新建话题",
            seen_summary=_REQUEST,
            topic_title="t",
            topic_summary="",
        )
        store.append(_WORKSPACE, "X", make_interaction("I1"))

        assert _changes(store, end) == ([], end)

    def test_changes_from_the_start_list_only_topics_with_interactions(self, store):
        store.create_topic(_WORKSPACE, "Y", "")
        store.append(_WORKSPACE, "X", make_interaction("I1"))

        assert _changes(store, None) == ([("X", 1)], "I1")

    def test_a_timeline_without_interactions_has_no_changes_and_no_end(self, store):
        assert _changes(store, None) == ([], None)

    def test_an_unknown_start_is_not_found(self, store):
        store.append(_WORKSPACE, "X", make_interaction("I1"))

        with pytest.raises(ResourceNotFoundError) as error:
            store.list_topics_changed_after(_WORKSPACE, "never-delivered")

        assert error.value.details == {
            "resource": "interaction",
            "interaction_id": "never-delivered",
        }
