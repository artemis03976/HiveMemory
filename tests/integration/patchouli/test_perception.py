"""感知的集成测试：话题的接入与读取、话题扫描。

真实协作：PerceptionFamiliar、TopicLifecycle、TopicMaintenance、MemoryPerceptionEngine、
TopicWorkingSet 与 ShortTermMemoryStore（话题日志写在临时目录）；模型与 Bus（生成队列）是边界之外的
协作者，使用替身，时间使用可控时钟。

测试覆盖:
- 新话题的标题与摘要：接收交互与为写入预先确定话题都以“新建话题”与这一轮的用户消息建立
- receive_interaction: 新建/指定话题写入、binding 幂等、话题正被占着时排队等且等待不计入时限、等待
  期间话题离开话题池时按目标不存在失败、未知目标
- 沉淀的折叠：执行时读话题当前的折叠记录，接着前面的沉淀写回的折叠往后折、不重折，剩下的不超过
  阈值时不再折叠；写回追加到话题、沉淀之后新到的交互保留；删除的话题不写
- 本话题生成的记忆不取 lease：沉淀等待接纳期间记下的生成的记忆在写回之后仍在
- 话题扫描：写进展记录与沉淀都到了时，同一次扫描既开始写一条、又沉淀
"""

import asyncio
from unittest.mock import AsyncMock

import pytest

from hivememory.components.events.bus import RecordingRuntimeEventSink
from hivememory.core.errors import ResourceNotFoundError
from hivememory.core.models import WorkspaceAssetRef
from tests.helpers.llm import ScriptedLLMService
from tests.helpers.topics import (
    FakeClock,
    accept_settlement_task,
    append_to_topic,
    medium_turn,
    named_topic,
    topic_log_exists,
    topic_scope,
    turn_payload,
    wait_until,
)

# ========== receive_interaction：接收一轮交互 ==========


class TestApplyInteraction:
    @pytest.mark.asyncio
    async def test_new_topic_creates_topic_and_tracks_residency(self, topic_harness):
        topics, store, working_set, bus = topic_harness()
        scope = topic_scope()

        topic_id = await topics.perception.receive_interaction(
            turn_payload(),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            interaction_id="i-1",
        )

        topic = store.get(scope.workspace_identity, topic_id)
        assert topic is not None
        assert topic.interaction_count == 1
        assert topic.topic_title == "新建话题"
        # 驻留工作集记录了话题
        assert working_set.select_lru_candidate(scope.workspace_identity) == topic_id

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("message", "summary"),
        [
            ("部署\n  贪吃蛇游戏", "部署 贪吃蛇游戏"),
            ("长" * 250, "长" * 200 + "(已截断)"),
            ("", ""),
        ],
    )
    async def test_new_topic_is_summarized_by_the_turns_user_message(
        self, topic_harness, message, summary
    ):
        """新话题的标题是“新建话题”，摘要是这一轮的用户消息，压成一行、截到 200 字；用户消息
        为空时摘要为空。"""
        topics, store, _, _ = topic_harness()
        scope = topic_scope()

        topic_id = await topics.perception.receive_interaction(
            turn_payload(message),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            interaction_id="i-new",
        )

        topic = store.get(scope.workspace_identity, topic_id)
        assert (topic.topic_title, topic.topic_summary) == ("新建话题", summary)

    @pytest.mark.asyncio
    async def test_prepared_new_topic_is_summarized_by_the_given_user_message(self, topic_harness):
        """为写入预先建立的话题同样以“新建话题”与交来的这一轮用户消息建立，那时还没有交互。"""
        topics, store, _, _ = topic_harness()
        workspace = topic_scope().workspace_identity

        topic_id = await topics.perception.prepare_topic(
            "NEW_TOPIC", "部署\n  贪吃蛇游戏", workspace
        )

        topic = store.get(workspace, topic_id)
        assert (topic.topic_title, topic.topic_summary) == ("新建话题", "部署 贪吃蛇游戏")

    @pytest.mark.asyncio
    async def test_existing_topic_appends_blocks_and_dedupes_bindings(self, topic_harness):
        topics, store, _, _ = topic_harness()
        scope = topic_scope()
        store.create(scope.workspace_identity, topic_id="t-fixed", topic_title="Fixed")
        ref = WorkspaceAssetRef(token="token-1", asset_id="asset-1")

        first = await topics.perception.receive_interaction(
            turn_payload("a"),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            target_topic_id="t-fixed",
            interaction_id="i-1",
            asset_refs=(ref,),
        )
        second = await topics.perception.receive_interaction(
            turn_payload("b"),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            target_topic_id="t-fixed",
            interaction_id="i-2",
            asset_refs=(WorkspaceAssetRef(token="token-1", asset_id="asset-1"),),
        )

        assert first == second == "t-fixed"
        topic = store.get(scope.workspace_identity, "t-fixed")
        assert topic.interaction_count == 2
        # 同一资产重复使用只保留首次交互事实
        assert len(topic.bindings) == 1
        assert topic.bindings[0].first_bound_interaction_id == "i-1"

    @pytest.mark.asyncio
    async def test_interaction_waits_for_a_held_topic_beyond_the_time_limit(self, topic_harness):
        """话题正被占着时这一轮排队等，等待不计入时限：放开之后照常写入，不报正忙、也不超时。"""
        topics, store, working_set, _ = topic_harness(apply_timeout_seconds=0.01)
        scope = topic_scope()
        workspace = scope.workspace_identity
        store.create(workspace, topic_id="t1")
        lease = working_set.acquire(workspace, "t1")

        receiving = asyncio.create_task(
            topics.perception.receive_interaction(
                turn_payload(),
                belong_to=workspace,
                from_actor=scope.actor_identity,
                target_topic_id="t1",
            )
        )
        finished_while_held, _ = await asyncio.wait({receiving}, timeout=0.05)
        written_while_held = store.get(workspace, "t1").interaction_count
        working_set.release(lease)
        topic_id = await asyncio.wait_for(receiving, timeout=1)

        assert (finished_while_held, written_while_held) == (set(), 0)
        assert topic_id == "t1"
        assert store.get(workspace, "t1").interaction_count == 1

    @pytest.mark.asyncio
    async def test_topic_leaving_the_pool_while_waiting_fails_as_unknown_target(
        self, topic_harness
    ):
        """排队等的期间，占着话题的一方删除了它：这一轮以目标不存在失败，不把话题写回。"""
        topics, store, working_set, _ = topic_harness()
        scope = topic_scope()
        workspace = scope.workspace_identity
        store.create(workspace, topic_id="t1")
        lease = working_set.acquire(workspace, "t1")
        receiving = asyncio.create_task(
            topics.perception.receive_interaction(
                turn_payload(),
                belong_to=workspace,
                from_actor=scope.actor_identity,
                target_topic_id="t1",
            )
        )
        await asyncio.sleep(0)

        store.delete(workspace, "t1")
        working_set.release(lease)

        with pytest.raises(ResourceNotFoundError):
            await asyncio.wait_for(receiving, timeout=1)
        assert store.get(workspace, "t1") is None

    @pytest.mark.asyncio
    async def test_unknown_target_is_rejected(self, topic_harness):
        topics, _, _, _ = topic_harness()

        with pytest.raises(ResourceNotFoundError):
            await topics.perception.receive_interaction(
                turn_payload(),
                belong_to=topic_scope().workspace_identity,
                from_actor=topic_scope().actor_identity,
                target_topic_id="missing",
            )


# ========== 沉淀写回折叠 ==========


class TestFold:
    """一次性沉淀的生成任务经 ``fold`` 请感知折叠：感知在执行时读话题当前的折叠记录，引擎折叠了就
    写回话题，交回这次生成要用的全部折叠记录。要不要折、折哪几轮由引擎判断，见引擎的单元测试。"""

    @pytest.mark.asyncio
    async def test_fold_is_appended_after_turns_that_arrived_since_the_settlement(
        self, topic_harness
    ):
        """沉淀冻结了前三轮，之后又到了一轮：除最近一轮之外的两轮折叠，追加到话题并交回，交互记录
        不变，折叠位置推进到被折叠的轮次之后，新到的一轮保留；写下时发出 topic.folded，带写摘要的
        耗时。"""
        events = RecordingRuntimeEventSink()
        topics, store, working_set, _ = topic_harness(events=events, folds_over_tokens=1)
        scope = topic_scope()
        workspace = scope.workspace_identity
        store.create(workspace, topic_id="t1")
        append_to_topic(store, working_set, scope, "t1", "q1", "q2", "q3")
        frozen = store.get(workspace, "t1").interactions
        append_to_topic(store, working_set, scope, "t1", "q4")

        [fold] = await topics.perception.fold(
            "t1", belong_to=workspace, interactions=frozen, folds=()
        )

        assert fold.folded_block_ids == (frozen[0].block_id, frozen[1].block_id)
        topic = store.get(workspace, "t1")
        assert [block.user_message for block in topic.interactions] == ["q1", "q2", "q3", "q4"]
        assert topic.folded_until == 2
        assert [item.summary for item in topic.folds] == [fold.summary]
        assert [
            (event_type, status, set(data)) for event_type, status, data in _fold_events(events)
        ] == [("topic.folded", "completed", {"duration_ms"})]

    @pytest.mark.asyncio
    async def test_fold_continues_from_the_fold_an_earlier_settlement_wrote_after_freezing(
        self, topic_harness
    ):
        """冻结之后，同一话题前一次沉淀折叠了第一轮并写回：这一次接着它往后折第二轮，不重折第一轮；
        交回两条折叠记录，话题上也是这两条，发出 completed。"""
        events = RecordingRuntimeEventSink()
        topics, store, working_set, _ = topic_harness(events=events, folds_over_tokens=1)
        scope = topic_scope()
        workspace = scope.workspace_identity
        store.create(workspace, topic_id="t1")
        append_to_topic(store, working_set, scope, "t1", "q1", "q2", "q3")
        frozen = store.get(workspace, "t1").interactions
        store.append_fold(
            workspace, "t1", folded_block_ids=[frozen[0].block_id], summary="较早的摘要"
        )

        folds = await topics.perception.fold(
            "t1", belong_to=workspace, interactions=frozen, folds=()
        )

        assert [item.folded_block_ids for item in folds] == [
            (frozen[0].block_id,),
            (frozen[1].block_id,),
        ]
        topic = store.get(workspace, "t1")
        assert [item.summary for item in topic.folds] == [item.summary for item in folds]
        assert [status for _, status, _ in _fold_events(events)] == ["completed"]

    @pytest.mark.asyncio
    async def test_no_fold_when_the_text_after_an_earlier_settlements_fold_is_under_threshold(
        self, topic_harness
    ):
        """冻结的折叠记录为空、全部原文超过阈值，但前一次沉淀已经折掉了第一轮，剩下的不超过阈值：
        不再折叠，交回话题当前的折叠记录，话题不变，不发事件。"""
        events = RecordingRuntimeEventSink()
        topics, store, working_set, _ = topic_harness(events=events, folds_over_tokens=100)
        scope = topic_scope()
        workspace = scope.workspace_identity
        store.create(workspace, topic_id="t1")
        append_to_topic(store, working_set, scope, "t1", medium_turn("a"), "q2", "q3")
        frozen = store.get(workspace, "t1").interactions
        store.append_fold(
            workspace, "t1", folded_block_ids=[frozen[0].block_id], summary="较早的摘要"
        )
        before = store.get(workspace, "t1")

        folds = await topics.perception.fold(
            "t1", belong_to=workspace, interactions=frozen, folds=()
        )

        assert folds == before.folds
        assert store.get(workspace, "t1") == before
        assert _fold_events(events) == []

    @pytest.mark.asyncio
    async def test_fold_of_a_deleted_topic_is_returned_but_not_written(
        self, topic_harness, tmp_path
    ):
        """话题在沉淀之后被删除：以冻结的折叠记录折叠，折叠照样交回，不留下日志，不发事件。"""
        events = RecordingRuntimeEventSink()
        topics, store, working_set, _ = topic_harness(events=events, folds_over_tokens=1)
        scope = topic_scope()
        workspace = scope.workspace_identity
        store.create(workspace, topic_id="t1")
        append_to_topic(store, working_set, scope, "t1", "q1", "q2")
        interactions = store.get(workspace, "t1").interactions
        store.delete(workspace, "t1")

        folds = await topics.perception.fold(
            "t1", belong_to=workspace, interactions=interactions, folds=()
        )

        assert [item.folded_block_ids for item in folds] == [(interactions[0].block_id,)]
        assert not topic_log_exists(tmp_path, "t1")
        assert _fold_events(events) == []


def _fold_events(events: RecordingRuntimeEventSink) -> list[tuple[str, str | None, dict]]:
    """``topic.folded`` 事件的类型、结局与 data，按发出顺序。"""
    return [
        (event.event_type, event.status, event.data)
        for event in events.events
        if event.event_type == "topic.folded"
    ]


# ========== 本话题生成的记忆 ==========


class TestGeneratedMemories:
    @pytest.mark.asyncio
    async def test_writes_recorded_while_awaiting_admission_survive_the_settlement(
        self, topic_harness
    ):
        """沉淀等待生成队列接纳期间记下的生成的记忆，接纳之后仍在话题上。"""
        clock = FakeClock()
        topics, store, _, bus = topic_harness(settle_after=30, clock=clock)
        scope = topic_scope()
        workspace = scope.workspace_identity
        topic_id = await topics.perception.receive_interaction(
            turn_payload("1"),
            belong_to=workspace,
            from_actor=scope.actor_identity,
            interaction_id="i-1",
        )
        admitting = asyncio.Event()
        release = asyncio.Event()

        async def admit(route, payload):
            admitting.set()
            await release.wait()
            return accept_settlement_task(route, payload)

        bus.request = AsyncMock(side_effect=admit)
        clock.advance(100)

        scan = asyncio.create_task(topics.perception.scan_topics_once())
        await asyncio.wait_for(admitting.wait(), timeout=1)
        await topics.perception.record_generated_memories(
            topic_id, belong_to=workspace, generated=frozenset({"m"}), absorbed_into={}
        )
        release.set()

        assert await scan == [topic_id]
        assert store.get(workspace, topic_id).topic_generated_memory_ids == {"m"}


# ========== 话题扫描 ==========


class TestTopicScan:
    @pytest.mark.asyncio
    async def test_one_scan_starts_an_entry_and_settles_the_same_topic(self, topic_harness):
        """写进展记录与沉淀在同一个话题扫描里检查：两者都到了时，同一轮既开始写一条、又沉淀，
        返回的话题只列一次。"""
        clock = FakeClock()
        llm = ScriptedLLMService('{"entry": "讨论了发布顺序"}')
        topics, store, _, _ = topic_harness(
            clock=clock, settle_after=60, progress_record_after=30, writer_llm=llm
        )
        scope = topic_scope()
        belong_to = scope.workspace_identity
        named_topic(store, belong_to, "t1")
        topic_id = await topics.perception.receive_interaction(
            turn_payload("q1"),
            belong_to=belong_to,
            from_actor=scope.actor_identity,
            target_topic_id="t1",
            interaction_id="i-1",
        )
        clock.advance(100)

        assert await topics.perception.scan_topics_once() == [topic_id]
        assert store.get(belong_to, topic_id).settled_until == 1
        await wait_until(lambda: len(store.get(belong_to, topic_id).progress_record) == 1)
