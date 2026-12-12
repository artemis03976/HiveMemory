"""话题生命周期的集成测试：沉淀、退役、为新话题腾位置、删除与沉淀到达终态。

真实协作：PerceptionFamiliar、TopicLifecycle、TopicMaintenance、MemoryPerceptionEngine、
TopicWorkingSet 与 ShortTermMemoryStore（话题日志写在临时目录）；Bus（生成队列）是边界之外的协作者，
使用替身，时间使用可控时钟。

测试覆盖:
- 池满时为新话题腾位置: 最久没用的话题退役、busy 候选改选、接纳失败传播
- settle_and_retire_topic / delete_topic，含 admission 失败可重试、已沉淀的话题退役不生成，未知接纳
  结果与取消照常传播、话题保留
- 话题扫描中的沉淀：话题停下够久时只沉淀，话题留在话题池、访问时间不变，没有新交互不再沉淀；
  从没接收过交互的空话题停下够久时直接退役；从不停下的话题积够了还没沉淀的交互时按量沉淀、留在
  池中，在途的那一段不再计入，空话题不因按量退役；两个维度同时成立时记为停下
- 沉淀进度在生成完成时推进：接纳后只记在途，在途期间不重复沉淀同一段，完成后日志记下进度；
  协调器没有建任务时立即记下
- 退役与删除：退役话题的日志保留到最后一次沉淀完成再删除，其间照样记下与交出本话题生成的记忆；
  没有未完成沉淀的退役与手动删除立即删除日志
"""

import asyncio
from unittest.mock import AsyncMock

import pytest

from hivememory.components.events.bus import RecordingRuntimeEventSink
from hivememory.components.work_queue import WorkQueueCapacityError, WorkQueueStoppedError
from hivememory.core.errors import ResourceNotFoundError
from hivememory.engines.perception.models import TriggerReason
from hivememory.memory_library.short_term.jsonl_storage import JsonlShortTermStorage
from hivememory.memory_library.short_term.store import ShortTermMemoryStore
from hivememory.patchouli.contracts.errors import TopicBusyError, TopicSettleAdmissionError
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.control.memory_generation.models import (
    MemoryGenerationSource,
    MemoryGenerationTask,
)
from tests.helpers.topics import (
    VOLUME_TOKENS,
    FakeClock,
    accept_settlement_task,
    apply_to_topic,
    medium_turn,
    topic_events,
    topic_log_exists,
    topic_scope,
    turn_payload,
)


def _generation_task(task_id="task-1", topic_id="t1") -> MemoryGenerationTask:
    return MemoryGenerationTask(
        task_id=task_id,
        topic_id=topic_id,
        label=topic_id,
        source=MemoryGenerationSource.SETTLE,
        belong_to=topic_scope().workspace_identity,
        from_actor=topic_scope().actor_identity,
    )


# ========== 池满时为新话题腾位置 ==========


class TestLruRetirement:
    @pytest.mark.asyncio
    async def test_pool_full_retires_least_recently_used_topic(self, topic_harness):
        clock = FakeClock()
        topics, store, _, bus = topic_harness(max_resident=2, clock=clock)
        scope = topic_scope()
        t1 = await topics.perception.receive_interaction(
            turn_payload("1"), belong_to=scope.workspace_identity, from_actor=scope.actor_identity
        )
        clock.advance(10)
        t2 = await topics.perception.receive_interaction(
            turn_payload("2"), belong_to=scope.workspace_identity, from_actor=scope.actor_identity
        )
        clock.advance(10)

        t3 = await topics.perception.receive_interaction(
            turn_payload("3"), belong_to=scope.workspace_identity, from_actor=scope.actor_identity
        )

        assert store.get(scope.workspace_identity, t1) is None  # 最久未访问被驱逐
        assert store.get(scope.workspace_identity, t2) is not None
        assert store.get(scope.workspace_identity, t3) is not None
        # 驱逐走统一 settle 时序并向 Generation 提交材料
        assert bus.request.await_args.args[0] == PatchouliLocalRoutes.GENERATION_SUBMIT_SETTLEMENT
        task = bus.request.await_args.args[1]
        assert task.topic_id == t1
        assert task.reason is TriggerReason.LRU_EVICTION
        assert task.retires_topic is True

    @pytest.mark.asyncio
    async def test_busy_candidate_is_skipped_for_older_leased_topic(self, topic_harness):
        clock = FakeClock()
        topics, store, working_set, _ = topic_harness(max_resident=2, clock=clock)
        scope = topic_scope()
        t1 = await topics.perception.receive_interaction(
            turn_payload("1"), belong_to=scope.workspace_identity, from_actor=scope.actor_identity
        )
        clock.advance(10)
        t2 = await topics.perception.receive_interaction(
            turn_payload("2"), belong_to=scope.workspace_identity, from_actor=scope.actor_identity
        )
        clock.advance(10)
        lease = working_set.acquire(scope.workspace_identity, t1)
        assert lease is not None

        t3 = await topics.perception.receive_interaction(
            turn_payload("3"), belong_to=scope.workspace_identity, from_actor=scope.actor_identity
        )

        # t1 被占用跳过，改选 t2 驱逐
        assert store.get(scope.workspace_identity, t1) is not None
        assert store.get(scope.workspace_identity, t2) is None
        assert store.get(scope.workspace_identity, t3) is not None
        working_set.release(lease)

    @pytest.mark.asyncio
    async def test_admission_failure_preserves_topic_and_propagates(self, topic_harness):
        topics, store, _, bus = topic_harness(max_resident=1)
        scope = topic_scope()
        t1 = await topics.perception.receive_interaction(
            turn_payload("1"), belong_to=scope.workspace_identity, from_actor=scope.actor_identity
        )
        bus.request = AsyncMock(side_effect=RuntimeError("admission boom"))

        with pytest.raises(RuntimeError, match="admission boom"):
            await topics.perception.receive_interaction(
                turn_payload("2"),
                belong_to=scope.workspace_identity,
                from_actor=scope.actor_identity,
            )

        # admission 失败：话题内容完整保留，可重试
        assert store.get(scope.workspace_identity, t1) is not None
        assert store.get(scope.workspace_identity, t1).interaction_count == 1

    @pytest.mark.asyncio
    async def test_pool_full_with_all_candidates_busy_raises(self, topic_harness):
        topics, _, working_set, _ = topic_harness(max_resident=1)
        scope = topic_scope()
        t1 = await topics.perception.receive_interaction(
            turn_payload("1"), belong_to=scope.workspace_identity, from_actor=scope.actor_identity
        )
        working_set.acquire(scope.workspace_identity, t1)  # 唯一候选正被占用

        with pytest.raises(TopicBusyError, match="全部话题正被占用"):
            await topics.perception.receive_interaction(
                turn_payload("2"),
                belong_to=scope.workspace_identity,
                from_actor=scope.actor_identity,
            )


# ========== 手动沉淀并退役与删除 ==========


class TestManualSettleAndDelete:
    @pytest.mark.asyncio
    async def test_settle_and_retire_admits_task_then_retires_topic(self, topic_harness):
        events = RecordingRuntimeEventSink()
        topics, store, _, bus = topic_harness(events=events)
        scope = topic_scope()
        topic_id = await topics.perception.receive_interaction(
            turn_payload(),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            interaction_id="i-1",
        )
        accepted = _generation_task("task-1", topic_id)
        bus.request = AsyncMock(return_value=accepted)

        result = await topics.lifecycle.settle_and_retire_topic(scope.workspace_identity, topic_id)

        assert result.topic_id == topic_id
        assert result.generation_task_id == "task-1"
        assert result.generation_submitted is True
        assert store.get(scope.workspace_identity, topic_id) is None
        route, task = bus.request.await_args.args
        assert route == PatchouliLocalRoutes.GENERATION_SUBMIT_SETTLEMENT
        assert task.retires_topic is True
        assert topic_events(events) == [
            ("topic.created", topic_id, {"created_by": "interaction"}),
            (
                "topic.settled",
                topic_id,
                {
                    "reason": TriggerReason.MANUAL_SETTLE.value,
                    "generation_submitted": True,
                    "retired": True,
                },
            ),
        ]

    @pytest.mark.asyncio
    async def test_settle_and_retire_retires_settled_topic_without_generation(
        self, topic_harness, tmp_path
    ):
        """停下后已沉淀完成、之后没有新交互的话题，手动沉淀并退役时直接退役，不再生成，日志立即删除。"""
        events = RecordingRuntimeEventSink()
        clock = FakeClock()
        topics, store, _, bus = topic_harness(settle_after=30, clock=clock, events=events)
        scope = topic_scope()
        topic_id = await topics.perception.receive_interaction(
            turn_payload(),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            interaction_id="i-1",
        )
        clock.advance(100)
        assert await topics.perception.scan_topics_once() == [topic_id]

        result = await topics.lifecycle.settle_and_retire_topic(scope.workspace_identity, topic_id)

        assert result.generation_submitted is False
        assert result.generation_task_id is None
        assert bus.request.await_count == 1  # 只有停下后的那次沉淀
        assert store.get(scope.workspace_identity, topic_id) is None
        assert not topic_log_exists(tmp_path, topic_id)  # 沉淀都已完成，日志随退役删除
        assert topic_events(events)[-1] == (
            "topic.settled",
            topic_id,
            {
                "reason": TriggerReason.MANUAL_SETTLE.value,
                "generation_submitted": False,
                "retired": True,
            },
        )

    @pytest.mark.asyncio
    async def test_settle_and_retire_busy_topic_raises_busy_error(self, topic_harness):
        topics, store, working_set, _ = topic_harness()
        scope = topic_scope()
        topic_id = await topics.perception.receive_interaction(
            turn_payload(),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            interaction_id="i-1",
        )
        working_set.acquire(scope.workspace_identity, topic_id)

        with pytest.raises(TopicBusyError):
            await topics.lifecycle.settle_and_retire_topic(scope.workspace_identity, topic_id)

        assert store.get(scope.workspace_identity, topic_id) is not None

    @pytest.mark.asyncio
    async def test_settle_and_retire_unknown_topic_raises_not_found(self, topic_harness):
        topics, _, _, _ = topic_harness()

        with pytest.raises(ResourceNotFoundError):
            await topics.lifecycle.settle_and_retire_topic(
                topic_scope().workspace_identity, "missing"
            )

    @pytest.mark.asyncio
    async def test_delete_topic_removes_topic_and_log_without_settling(
        self, topic_harness, tmp_path
    ):
        events = RecordingRuntimeEventSink()
        topics, store, working_set, bus = topic_harness(events=events)
        scope = topic_scope()
        topic_id = await topics.perception.receive_interaction(
            turn_payload(),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            interaction_id="i-1",
        )

        result = await topics.lifecycle.delete_topic(scope.workspace_identity, topic_id)

        await topics.lifecycle.record_settled(
            topic_id, belong_to=scope.workspace_identity, settled_until=1
        )

        assert result.removed is True
        assert store.get(scope.workspace_identity, topic_id) is None
        assert working_set.select_lru_candidate(scope.workspace_identity) is None
        assert not topic_log_exists(tmp_path, topic_id)  # 之后到达的沉淀完成没有日志可记
        bus.request.assert_not_awaited()  # 删除不沉淀
        assert [event_type for event_type, _, _ in topic_events(events)] == [
            "topic.created",
            "topic.deleted",
        ]

    @pytest.mark.asyncio
    async def test_delete_busy_topic_reports_not_removed(self, topic_harness):
        topics, store, working_set, _ = topic_harness()
        scope = topic_scope()
        topic_id = await topics.perception.receive_interaction(
            turn_payload(),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            interaction_id="i-1",
        )
        working_set.acquire(scope.workspace_identity, topic_id)

        result = await topics.lifecycle.delete_topic(scope.workspace_identity, topic_id)

        assert result.removed is False
        assert store.get(scope.workspace_identity, topic_id) is not None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "failure", [WorkQueueCapacityError("memory", 1), WorkQueueStoppedError("stopped")]
    )
    async def test_settle_and_retire_admission_failure_keeps_topic_intact_and_allows_retry(
        self, topic_harness, failure
    ):
        events = RecordingRuntimeEventSink()
        topics, store, _, bus = topic_harness(events=events)
        scope = topic_scope()
        topic_id = await topics.perception.receive_interaction(
            turn_payload("question", "answer"),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            target_topic_id="NEW_TOPIC",
        )
        before = store.get(scope.workspace_identity, topic_id)
        bus.request = AsyncMock(side_effect=failure)

        with pytest.raises(TopicSettleAdmissionError, match="可重试"):
            await topics.lifecycle.settle_and_retire_topic(scope.workspace_identity, topic_id)

        after = store.get(scope.workspace_identity, topic_id)
        assert after is not None
        assert after.interactions == before.interactions
        assert after.folds == before.folds
        assert "topic.settled" not in [event_type for event_type, _, _ in topic_events(events)]

        # 修复 admission 后可再次重试并成功结束生命周期
        bus.request = AsyncMock(return_value=None)
        result = await topics.lifecycle.settle_and_retire_topic(scope.workspace_identity, topic_id)
        assert result.topic_id == topic_id
        assert store.get(scope.workspace_identity, topic_id) is None


# ========== 话题扫描中的沉淀 ==========


class TestScanSettlement:
    @pytest.mark.asyncio
    async def test_scan_for_settle_settles_timed_out_topic_and_keeps_it_in_pool(
        self, topic_harness
    ):
        """停下后沉淀，话题仍在存储与驻留中，访问时间不变；协调器没有建任务时没有可等的完成，
        立即记下覆盖到的交互数。"""
        events = RecordingRuntimeEventSink()
        clock = FakeClock()
        topics, store, working_set, bus = topic_harness(settle_after=30, clock=clock, events=events)
        scope = topic_scope()
        stale_id = await topics.perception.receive_interaction(
            turn_payload("1"),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            interaction_id="i-1",
        )
        clock.advance(100)
        fresh_id = await topics.perception.receive_interaction(
            turn_payload("2"),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            interaction_id="i-2",
        )

        flushed = await topics.perception.scan_topics_once()

        assert flushed == [stale_id]
        assert store.get(scope.workspace_identity, stale_id).settled_until == 1
        assert store.get(scope.workspace_identity, fresh_id).settled_until == 0
        # 访问时间没有被沉淀刷新：话题仍在驻留集合中，停下的时长照旧。
        assert working_set.list_unleased() == [
            (scope.workspace_identity, stale_id, 100),
            (scope.workspace_identity, fresh_id, 0),
        ]
        route, settlement = bus.request.await_args.args
        assert route == PatchouliLocalRoutes.GENERATION_SUBMIT_SETTLEMENT
        assert settlement.reason == TriggerReason.IDLE_TIMEOUT
        assert settlement.retires_topic is False
        assert topic_events(events)[-1] == (
            "topic.settled",
            stale_id,
            {
                "reason": TriggerReason.IDLE_TIMEOUT.value,
                "generation_submitted": True,
                "retired": False,
            },
        )

    @pytest.mark.asyncio
    async def test_scan_for_settle_skips_leased_topic(self, topic_harness):
        clock = FakeClock()
        topics, store, working_set, _ = topic_harness(settle_after=30, clock=clock)
        scope = topic_scope()
        topic_id = await topics.perception.receive_interaction(
            turn_payload(),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            interaction_id="i-1",
        )
        clock.advance(100)
        working_set.acquire(scope.workspace_identity, topic_id)

        flushed = await topics.perception.scan_topics_once()

        assert flushed == []
        assert store.get(scope.workspace_identity, topic_id) is not None

    @pytest.mark.asyncio
    async def test_scan_for_settle_admission_failure_skips_and_preserves(self, topic_harness):
        clock = FakeClock()
        topics, store, _, bus = topic_harness(settle_after=30, clock=clock)
        scope = topic_scope()
        topic_id = await topics.perception.receive_interaction(
            turn_payload(),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            interaction_id="i-1",
        )
        clock.advance(100)
        bus.request = AsyncMock(side_effect=RuntimeError("admission boom"))

        flushed = await topics.perception.scan_topics_once()

        # 话题扫描不向上传播；话题与沉淀进度不变，下一轮重试
        assert flushed == []
        assert store.get(scope.workspace_identity, topic_id).has_unsettled_interactions is True
        bus.request = AsyncMock(return_value=None)
        assert await topics.perception.scan_topics_once() == [topic_id]

    @pytest.mark.asyncio
    async def test_scan_for_settle_settles_again_only_after_new_interactions(self, topic_harness):
        """话题停下的同一段时间里不重复沉淀；接收新交互后再次停下够久，沉淀覆盖到最新一轮。"""
        clock = FakeClock()
        topics, store, _, bus = topic_harness(settle_after=30, clock=clock)
        scope = topic_scope()
        topic_id = await topics.perception.receive_interaction(
            turn_payload("1"),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            interaction_id="i-1",
        )
        clock.advance(100)
        assert await topics.perception.scan_topics_once() == [topic_id]

        clock.advance(100)
        assert await topics.perception.scan_topics_once() == []
        assert bus.request.await_count == 1

        await apply_to_topic(topics, scope, topic_id, "2")
        clock.advance(100)
        assert await topics.perception.scan_topics_once() == [topic_id]

        assert bus.request.await_count == 2
        settlement = bus.request.await_args.args[1]
        assert [block.user_message for block in settlement.interactions] == ["1", "2"]
        assert store.get(scope.workspace_identity, topic_id).settled_until == 2

    @pytest.mark.asyncio
    async def test_scan_for_settle_retires_empty_topic_without_generation(
        self, topic_harness, tmp_path
    ):
        """为写入预先建立、从没接收过交互的空话题，停下够久时直接退役，不生成。"""
        events = RecordingRuntimeEventSink()
        clock = FakeClock()
        topics, store, working_set, bus = topic_harness(settle_after=30, clock=clock, events=events)
        scope = topic_scope()
        topic_id = await topics.perception.prepare_topic("NEW_TOPIC", "", scope.workspace_identity)

        clock.advance(100)
        flushed = await topics.perception.scan_topics_once()

        assert flushed == [topic_id]
        bus.request.assert_not_awaited()
        assert store.get(scope.workspace_identity, topic_id) is None
        assert working_set.select_lru_candidate(scope.workspace_identity) is None
        assert not topic_log_exists(tmp_path, topic_id)
        assert topic_events(events)[-1] == (
            "topic.settled",
            topic_id,
            {
                "reason": TriggerReason.IDLE_TIMEOUT.value,
                "generation_submitted": False,
                "retired": True,
            },
        )

    @pytest.mark.asyncio
    async def test_active_topic_settles_by_volume_and_stays_in_pool(self, topic_harness):
        """从不停下的话题，还没沉淀的交互积累超过阈值时按量沉淀，话题留在池中；在途的沉淀覆盖的
        那一段不再计入，之后的交互没积够时不再沉淀。从没接收过交互的空话题不因按量退役。"""
        events = RecordingRuntimeEventSink()
        topics, store, working_set, bus = topic_harness(
            settle_after_tokens=VOLUME_TOKENS, events=events
        )
        bus.request.side_effect = accept_settlement_task
        scope = topic_scope()
        workspace = scope.workspace_identity
        empty_id = await topics.perception.prepare_topic("NEW_TOPIC", "", workspace)
        store.create(workspace, topic_id="t1")

        await apply_to_topic(topics, scope, "t1", medium_turn("a"))
        below = await topics.perception.scan_topics_once()
        await apply_to_topic(topics, scope, "t1", medium_turn("b"))
        over = await topics.perception.scan_topics_once()
        await apply_to_topic(topics, scope, "t1", medium_turn("c"))
        after_in_flight = await topics.perception.scan_topics_once()

        assert (below, over, after_in_flight) == ([], ["t1"], [])
        settlement = bus.request.await_args.args[1]
        assert (settlement.reason, settlement.retires_topic) == (
            TriggerReason.VOLUME_THRESHOLD,
            False,
        )
        assert {topic_id for _, topic_id, _ in working_set.list_unleased()} == {empty_id, "t1"}
        assert topic_events(events)[-1] == (
            "topic.settled",
            "t1",
            {
                "reason": TriggerReason.VOLUME_THRESHOLD.value,
                "generation_submitted": True,
                "retired": False,
            },
        )

    @pytest.mark.asyncio
    async def test_topic_both_stopped_and_piled_up_settles_as_stopped(self, topic_harness):
        """停下够久与还没沉淀的交互积够了同时成立时，触发原因记为停下。"""
        clock = FakeClock()
        topics, store, _, bus = topic_harness(
            settle_after=30, settle_after_tokens=VOLUME_TOKENS, clock=clock
        )
        scope = topic_scope()
        store.create(scope.workspace_identity, topic_id="t1")
        await apply_to_topic(topics, scope, "t1", medium_turn("a"), medium_turn("b"))
        clock.advance(100)

        assert await topics.perception.scan_topics_once() == ["t1"]
        assert bus.request.await_args.args[1].reason == TriggerReason.IDLE_TIMEOUT


# ========== 沉淀进度与退役话题的日志 ==========


class TestSettlementProgress:
    @pytest.mark.asyncio
    async def test_accepted_settlement_stays_in_flight_until_generation_completes(
        self, topic_harness, tmp_path
    ):
        """接纳之后只记在途：日志中的进度不动，在途期间话题扫描不再沉淀同一段；生成完成后日志
        记下进度、在途清除，此后接收新交互的话题再次停下够久时照常沉淀。"""
        clock = FakeClock()
        topics, store, _, bus = topic_harness(settle_after=30, clock=clock)
        bus.request.side_effect = accept_settlement_task
        scope = topic_scope()
        workspace = scope.workspace_identity
        topic_id = await topics.perception.receive_interaction(
            turn_payload("1"), belong_to=workspace, from_actor=scope.actor_identity
        )
        clock.advance(100)
        assert await topics.perception.scan_topics_once() == [topic_id]
        in_flight = store.get(workspace, topic_id)
        clock.advance(100)
        assert await topics.perception.scan_topics_once() == []

        await topics.lifecycle.record_settled(topic_id, belong_to=workspace, settled_until=1)
        reloaded = ShortTermMemoryStore(JsonlShortTermStorage(tmp_path / "topics"))
        reloaded.load()
        await apply_to_topic(topics, scope, topic_id, "2")
        clock.advance(100)

        assert in_flight.settled_until == 0
        assert reloaded.get(workspace, topic_id).settled_until == 1
        assert await topics.perception.scan_topics_once() == [topic_id]
        assert bus.request.await_count == 2

    @pytest.mark.asyncio
    async def test_retired_topic_keeps_its_log_until_the_last_settlement_completes(
        self, topic_harness, tmp_path
    ):
        """退役随沉淀被接纳时话题离开话题池，日志保留，排在前面的沉淀生成的记忆照样记、照样
        读；这次沉淀完成时记下进度并删除日志。"""
        topics, store, _, bus = topic_harness()
        bus.request.side_effect = accept_settlement_task
        scope = topic_scope()
        workspace = scope.workspace_identity
        topic_id = await topics.perception.receive_interaction(
            turn_payload("1"), belong_to=workspace, from_actor=scope.actor_identity
        )

        await topics.lifecycle.settle_and_retire_topic(workspace, topic_id)
        await topics.perception.record_generated_memories(
            topic_id, belong_to=workspace, generated=frozenset({"m"}), absorbed_into={}
        )
        generated_while_retired = await topics.perception.get_generated_memories(
            topic_id, belong_to=workspace
        )
        kept = topic_log_exists(tmp_path, topic_id)
        await topics.lifecycle.record_settled(topic_id, belong_to=workspace, settled_until=1)

        assert (store.get(workspace, topic_id), kept) == (None, True)
        assert generated_while_retired == {"m"}
        assert not topic_log_exists(tmp_path, topic_id)
        assert await topics.perception.get_generated_memories(topic_id, belong_to=workspace) is None

    @pytest.mark.asyncio
    async def test_retiring_while_a_settlement_is_in_flight_waits_for_it(
        self, topic_harness, tmp_path
    ):
        """在途的沉淀已经覆盖全部交互时退役不再生成，日志保留到这次在途的沉淀完成。"""
        clock = FakeClock()
        topics, store, _, bus = topic_harness(settle_after=30, clock=clock)
        bus.request.side_effect = accept_settlement_task
        scope = topic_scope()
        workspace = scope.workspace_identity
        topic_id = await topics.perception.receive_interaction(
            turn_payload("1"), belong_to=workspace, from_actor=scope.actor_identity
        )
        clock.advance(100)
        await topics.perception.scan_topics_once()

        result = await topics.lifecycle.settle_and_retire_topic(workspace, topic_id)
        kept = topic_log_exists(tmp_path, topic_id)
        await topics.lifecycle.record_settled(topic_id, belong_to=workspace, settled_until=1)

        assert (result.generation_submitted, bus.request.await_count) == (False, 1)
        assert (store.get(workspace, topic_id), kept) == (None, True)
        assert not topic_log_exists(tmp_path, topic_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [KeyError("handler bug"), asyncio.CancelledError()])
async def test_settle_and_retire_unknown_failure_keeps_topic_and_propagates(topic_harness, failure):
    """未知接纳结果与取消不改判明确拒绝；保留材料并释放占用，供后续核实。"""
    topics, store, _, bus = topic_harness()
    scope = topic_scope()
    topic_id = await topics.perception.receive_interaction(
        turn_payload("question", "answer"),
        belong_to=scope.workspace_identity,
        from_actor=scope.actor_identity,
        target_topic_id="NEW_TOPIC",
    )
    before = store.get(scope.workspace_identity, topic_id)
    bus.request = AsyncMock(side_effect=failure)

    with pytest.raises(type(failure)) as caught:
        await topics.lifecycle.settle_and_retire_topic(scope.workspace_identity, topic_id)

    assert caught.value is failure
    assert store.get(scope.workspace_identity, topic_id) == before
    # 释放占用后仍可由拥有者操作话题；失败不能留下永久 busy 状态。
    result = await topics.lifecycle.delete_topic(scope.workspace_identity, topic_id)
    assert result.removed is True
    assert store.get(scope.workspace_identity, topic_id) is None
