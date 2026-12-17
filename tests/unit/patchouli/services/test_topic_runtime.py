"""话题运行时的单元测试：一轮只确认一次归属、换出后仍交回原话题、话题池只按首次确认刷新。

被测对象：``TopicRuntime``，以临时目录中的真实 ``TopicStore`` 为协作者；结果不明的写入在 Store 的方法
边界注入。
保护的契约：
- 同一轮只确认一次：重复确定、另给选择、再次要求新开或省去目标，都沿用第一次确认的话题；新开只建立
  一个话题；
- 已确认的一轮在话题换出之后仍交回原话题，写回与重交不刷新话题池，也不把话题换回；时间线已经收下的
  一轮只按原结果回答，不算访问；
- 话题池按最近最少使用替换：每轮首次成功确认算一次访问，纯查询、重复确定与重交不算；新建的空话题
  从确认起占一个位置；
- 话题池随访问写进近期话题表，重新打开后接着用，只留仍然存在的话题；
- 确认与接收说明这次是否建立了话题、是否新增了一轮；
- 确认失败不登记、不改池：目标不存在时报告缺失；建立或追加结果不明之后以同一轮重试，不多建话题、
  不重复追加；同一标识的正文冲突原样报告；
- 缺少首次确认所需的选择、交互标识为空或容量非法时，在任何变更之前拒绝。
"""

import pytest

from hivememory.core.errors import ResourceNotFoundError, StorageWriteError, TopicConflictError
from hivememory.memory_library.topics import TopicStore
from hivememory.patchouli.services.topic_runtime import TopicRuntime
from tests.helpers.sessions import make_interaction
from tests.helpers.topics import FakeClock
from tests.helpers.workspace import make_identity_scope

_WORKSPACE = make_identity_scope(user_id="u1").workspace_identity


@pytest.fixture
def store(tmp_path):
    """只有 A～F 六个空话题的时间线。"""
    store = TopicStore.initialize(
        tmp_path / "timeline", _WORKSPACE, topic_id="A", initial_request="", clock=FakeClock()
    )
    for topic_id in "BCDEF":
        store.create_topic(topic_id, "")
    yield store
    store.close()


def _fails_once(monkeypatch, store: TopicStore, method: str, *, written: bool) -> None:
    """让 Store 的方法第一次调用报告写入失败；``written`` 时记录在报告失败之前已经写成。"""
    original = getattr(store, method)
    failed: list[bool] = []

    def failing_once(*args):
        if failed:
            return original(*args)
        failed.append(True)
        if written:
            original(*args)
        raise StorageWriteError(
            details={"stage": "sync" if written else "append", "record_may_be_written": written}
        )

    monkeypatch.setattr(store, method, failing_once)


class TestOneDeterminationPerTurn:
    def test_repeated_determinations_keep_the_first_topic(self, store):
        runtime = TopicRuntime(store, capacity=5)

        first, first_created = runtime.determine("I", "NEW_TOPIC", "重跑两组评测")
        again, again_created = runtime.determine("I", "NEW_TOPIC")
        other, other_created = runtime.determine("I", "B")

        assert again == other == first
        assert (first_created, again_created, other_created) == (True, False, False)
        assert len(store.list_topics()) == 7
        assert store.get_topic(first).topic.topic_summary == "重跑两组评测"
        assert runtime.recent_topic_ids() == (first,)

    def test_delivery_asking_for_a_new_topic_goes_to_the_determined_one(self, store):
        runtime = TopicRuntime(store, capacity=5)
        runtime.determine("I", "A")

        received = runtime.receive(make_interaction("I"), "NEW_TOPIC")

        placed = received.placed
        assert (placed.topic_id, placed.position) == ("A", 1)
        assert (received.appended, received.topic_created) == (True, False)
        assert len(store.list_topics()) == 6
        assert runtime.topic_of_interaction("I") == "A"

    def test_new_topic_from_the_first_delivery_uses_its_user_message(self, store):
        runtime = TopicRuntime(store, capacity=5)

        received = runtime.receive(make_interaction("I", "比较两套部署方案"), "NEW_TOPIC")

        placed = received.placed
        assert received.topic_created
        assert store.get_topic(placed.topic_id).topic.topic_summary == "比较两套部署方案"
        assert runtime.recent_topic_ids() == (placed.topic_id,)


class TestSwappedOutTopic:
    def test_a_determined_turn_returns_to_its_swapped_out_topic(self, store):
        runtime = TopicRuntime(store, capacity=5)
        runtime.determine("I", "A")
        runtime.determine("J", "B")
        for interaction_id, topic_id in zip(["IC", "ID", "IE", "IF"], "CDEF", strict=True):
            runtime.determine(interaction_id, topic_id)
        assert runtime.recent_topic_ids() == ("B", "C", "D", "E", "F")
        assert runtime.topic_of_interaction("I") == "A"

        late = runtime.receive(make_interaction("I"))
        early = runtime.receive(make_interaction("J"))
        redelivered = runtime.receive(make_interaction("I"))

        assert (late.placed.topic_id, late.placed.position, early.placed.topic_id) == ("A", 1, "B")
        assert (late.appended, redelivered.appended) == (True, False)
        assert redelivered.placed == late.placed
        assert runtime.recent_topic_ids() == ("B", "C", "D", "E", "F")
        assert runtime.determine("I2", "A") == ("A", False)
        assert runtime.recent_topic_ids() == ("C", "D", "E", "F", "A")
        assert [p.interaction.interaction_id for p in store.read("A")] == ["I"]

    def test_a_turn_the_timeline_already_holds_is_answered_without_a_visit(self, store):
        store.append("C", make_interaction("I"))
        runtime = TopicRuntime(store, capacity=5)

        determined, _created = runtime.determine("I", "NEW_TOPIC")
        received = runtime.receive(make_interaction("I"), "A")

        assert (determined, received.placed.topic_id, received.placed.position) == ("C", "C", 1)
        assert not received.appended
        assert runtime.recent_topic_ids() == ()
        assert len(store.list_topics()) == 6


class TestTopicPool:
    def test_only_the_first_determination_of_a_turn_is_a_visit(self, store):
        runtime = TopicRuntime(store, capacity=2)
        runtime.determine("I1", "A")
        runtime.determine("I2", "B")

        runtime.topic_of_interaction("I1")
        runtime.determine("I1", "A")
        runtime.receive(make_interaction("I1"))
        runtime.receive(make_interaction("I1"))
        runtime.recent_topic_ids()
        runtime.determine("I3", "C")

        assert runtime.recent_topic_ids() == ("B", "C")

    def test_a_new_empty_topic_takes_a_place_from_its_determination(self, store):
        runtime = TopicRuntime(store, capacity=1)

        created, _ = runtime.determine("I1", "NEW_TOPIC")
        assert runtime.recent_topic_ids() == (created,)
        runtime.determine("I2", "A")

        assert runtime.recent_topic_ids() == ("A",)
        assert store.get_topic(created).interaction_count == 0
        assert runtime.topic_of_interaction("I1") == created


class TestPoolAcrossReopening:
    def test_the_pool_is_read_back_after_reopening_keeping_only_existing_topics(
        self, store, tmp_path
    ):
        runtime = TopicRuntime(store, capacity=3)
        for interaction_id, topic_id in zip(["IA", "IB", "IC", "ID"], "ABCD", strict=True):
            runtime.determine(interaction_id, topic_id)
        store.save_recent_topic_ids(["B", "gone", "C", "D"])
        store.close()

        reopened = TopicStore.open(tmp_path / "timeline", _WORKSPACE, clock=FakeClock())
        try:
            restored = TopicRuntime(reopened, capacity=2)

            assert restored.recent_topic_ids() == ("C", "D")
            assert restored.topic_of_interaction("IA") is None
        finally:
            reopened.close()

    def test_a_pool_that_cannot_be_saved_does_not_change_the_determination(
        self, store, monkeypatch
    ):
        runtime = TopicRuntime(store, capacity=5)

        def unsavable(_ids):
            raise StorageWriteError(details={"stage": "recent_topics"})

        monkeypatch.setattr(store, "save_recent_topic_ids", unsavable)

        assert runtime.determine("I", "A") == ("A", False)
        assert runtime.recent_topic_ids() == ("A",)
        assert runtime.topic_of_interaction("I") == "A"


class TestFailures:
    def test_missing_target_is_reported_without_a_visit_or_a_determination(self, store):
        runtime = TopicRuntime(store, capacity=5)
        runtime.determine("I1", "A")

        with pytest.raises(ResourceNotFoundError) as error:
            runtime.determine("I2", "Z")

        assert error.value.details == {"resource": "topic", "topic_id": "Z"}
        assert runtime.recent_topic_ids() == ("A",)
        assert runtime.topic_of_interaction("I2") is None
        assert runtime.determine("I2", "B") == ("B", False)

    @pytest.mark.parametrize("written", [True, False], ids=["written", "not-written"])
    def test_retrying_an_unclear_creation_creates_one_topic(self, store, monkeypatch, written):
        runtime = TopicRuntime(store, capacity=5)
        for interaction_id, topic_id in zip(["IA", "IB", "IC", "ID", "IE"], "ABCDE", strict=True):
            runtime.determine(interaction_id, topic_id)
        _fails_once(monkeypatch, store, "create_topic", written=written)

        with pytest.raises(StorageWriteError):
            runtime.determine("I", "NEW_TOPIC", "重跑两组评测")
        assert runtime.topic_of_interaction("I") is None
        assert runtime.recent_topic_ids() == ("A", "B", "C", "D", "E")

        created, _ = runtime.determine("I", "NEW_TOPIC", "重跑两组评测")

        assert len(store.list_topics()) == 7
        assert runtime.recent_topic_ids() == ("B", "C", "D", "E", created)

    @pytest.mark.parametrize("written", [True, False], ids=["written", "not-written"])
    def test_retrying_an_unclear_append_keeps_the_topic_and_appends_once(
        self, store, monkeypatch, written
    ):
        runtime = TopicRuntime(store, capacity=1)
        _fails_once(monkeypatch, store, "append", written=written)

        with pytest.raises(StorageWriteError):
            runtime.receive(make_interaction("I"), "A")
        assert runtime.topic_of_interaction("I") == "A"
        runtime.determine("J", "B")

        received = runtime.receive(make_interaction("I"))

        assert (received.placed.topic_id, received.placed.position) == ("A", 1)
        assert received.appended is not written
        assert store.get_topic("A").interaction_count == 1
        assert runtime.recent_topic_ids() == ("B",)

    def test_different_content_under_the_same_interaction_conflicts(self, store):
        runtime = TopicRuntime(store, capacity=5)
        runtime.receive(make_interaction("I", "原话"), "A")

        with pytest.raises(TopicConflictError):
            runtime.receive(make_interaction("I", "改过的话"), "NEW_TOPIC")

        [kept] = store.read("A")
        assert kept.interaction == make_interaction("I", "原话")
        assert len(store.list_topics()) == 6

    def test_invalid_requests_are_rejected_before_any_change(self, store):
        with pytest.raises(ValueError):
            TopicRuntime(store, capacity=0)
        runtime = TopicRuntime(store, capacity=5)

        with pytest.raises(ValueError):
            runtime.receive(make_interaction("I"))
        with pytest.raises(ValueError):
            runtime.determine("", "A")

        assert runtime.recent_topic_ids() == ()
        assert store.get_topic("A").interaction_count == 0
