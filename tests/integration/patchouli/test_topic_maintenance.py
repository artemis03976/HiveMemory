"""话题维护的集成测试：写进展记录与命名，以及它们的执行。

真实协作：PerceptionFamiliar、TopicLifecycle、TopicMaintenance、TopicWriter、MemoryPerceptionEngine、
TopicWorkingSet 与 ShortTermMemoryStore（话题日志写在临时目录）；模型与 Bus（生成队列）是边界之外的
协作者，使用替身，时间使用可控时钟。

测试覆盖:
- 进展记录：话题停下超过阈值、或还没整理的交互积累超过阈值时扫描开始写一条，写一条只看旧进展
  记录与还没整理的交互原文（话题有折叠记录时也不读折叠摘要），写下之后两个维度都从这一条
  之后算，没有新交互不再开始；失败后同一位置不重试，有新交互后再写；写一条不取 lease，生成期间
  话题退役时这一条不记
- 话题的维护：交互不等写进展记录；同一话题同时至多一件；写下与失败各发出话题事件，失败只记日志与
  事件、话题不变；关闭维护取消进行中的、之后不再开始
- 命名：第一轮交互应用之后命名一次，之后不再命名；失败不写、发出失败的事件，下一轮交互应用之后再
  做；交互不等命名；命名期间话题退役时不记；关闭维护时取消进行中的命名
"""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from hivememory.components.events.bus import RecordingRuntimeEventSink
from hivememory.core.errors import ModelProviderError
from hivememory.infrastructure.llm.base import LLMCompletion, LLMUsage
from hivememory.memory_library.short_term.jsonl_storage import JsonlShortTermStorage
from hivememory.memory_library.short_term.store import ShortTermMemoryStore
from tests.helpers.llm import CallbackLLMService, ScriptedLLMService
from tests.helpers.topics import (
    VOLUME_TOKENS,
    FakeClock,
    accept_settlement_task,
    append_to_topic,
    apply_to_topic,
    medium_turn,
    named_topic,
    topic_scope,
    turn_payload,
    wait_until,
)

# ========== 进展记录 ==========


class TestProgressRecord:
    @pytest.mark.asyncio
    async def test_stopped_topic_gets_entries_over_its_unrecorded_turns(self, topic_harness):
        """停下够久且有还没整理的交互时扫描开始写一条；写一条只看旧进展记录与还没整理的交互，写下
        之后没有新交互就不再开始。没停下够久的话题与空话题不开始。"""
        clock = FakeClock()
        llm = ScriptedLLMService('{"entry": "讨论了发布顺序"}', '{"entry": "定下先发 staging"}')
        topics, store, _, _ = topic_harness(
            clock=clock, settle_after=999999, progress_record_after=30, writer_llm=llm
        )
        scope = topic_scope()
        belong_to = scope.workspace_identity

        async def apply(message, topic_id):
            return await topics.perception.receive_interaction(
                turn_payload(message),
                belong_to=belong_to,
                from_actor=scope.actor_identity,
                target_topic_id=topic_id,
                interaction_id=f"i-{message}",
            )

        def entries():
            return store.get(belong_to, stopped).progress_record

        named_topic(store, belong_to, "stopped")
        named_topic(store, belong_to, "fresh")
        stopped = await apply("q1", "stopped")
        await apply("q2", stopped)
        await topics.perception.prepare_topic("NEW_TOPIC", "", belong_to)  # 空话题
        clock.advance(100)
        fresh = await apply("fresh", "fresh")
        first_scan = await topics.perception.scan_topics_once()
        await wait_until(lambda: len(entries()) == 1)
        # 刚写入的话题只用来说明没停下够久的话题不开始，之后删掉，免得它停下够久时也写一条。
        await topics.lifecycle.delete_topic(belong_to, fresh)
        clock.advance(100)
        after_entry = await topics.perception.scan_topics_once()
        await apply("q3", stopped)
        clock.advance(100)
        after_new_turn = await topics.perception.scan_topics_once()
        await wait_until(lambda: len(entries()) == 2)

        assert (first_scan, after_entry, after_new_turn) == ([stopped], [], [stopped])
        assert [(entry.text, entry.covered_until) for entry in entries()] == [
            ("讨论了发布顺序", 2),
            ("定下先发 staging", 3),
        ]
        second_input = llm.calls[1].messages[1]["content"]
        assert second_input.startswith("[旧进展记录]\n- 讨论了发布顺序\n\n[新交互记录原文]\n")
        assert "[Turn 3]\n[User]: q3" in second_input
        assert "q1" not in second_input and "q2" not in second_input

    @pytest.mark.asyncio
    async def test_active_topic_gets_an_entry_once_its_unrecorded_turns_pile_up(
        self, topic_harness
    ):
        """从不停下的话题，还没整理的交互积累超过阈值时开始写一条，没超过时不开始；写下一条之后
        两个维度都从它之后算：话题停下够久不再为同一段开始，之后的交互没积够时也不开始。"""
        clock = FakeClock()
        llm = ScriptedLLMService('{"entry": "讨论了发布顺序"}')
        topics, store, _, _ = topic_harness(
            clock=clock,
            settle_after=999999,
            progress_record_after=30,
            progress_record_after_tokens=VOLUME_TOKENS,
            writer_llm=llm,
        )
        scope = topic_scope()
        belong_to = scope.workspace_identity
        named_topic(store, belong_to, "t1")

        await apply_to_topic(topics, scope, "t1", medium_turn("a"))
        below = await topics.perception.scan_topics_once()
        await apply_to_topic(topics, scope, "t1", medium_turn("b"))
        over = await topics.perception.scan_topics_once()
        await wait_until(lambda: len(store.get(belong_to, "t1").progress_record) == 1)
        clock.advance(100)
        stopped_after_entry = await topics.perception.scan_topics_once()
        await apply_to_topic(topics, scope, "t1", medium_turn("c"))
        after_new_turn = await topics.perception.scan_topics_once()

        assert (below, over, stopped_after_entry, after_new_turn) == ([], ["t1"], [], [])
        assert [entry.covered_until for entry in store.get(belong_to, "t1").progress_record] == [2]

    @pytest.mark.asyncio
    async def test_entry_is_written_from_the_raw_turns_after_the_previous_entry(
        self, topic_harness
    ):
        """写一条的材料是旧进展记录与上一条之后的全部原文，从话题中的轮次号接着编号：话题有折叠
        记录时，被折叠的轮次同样给原文，不读折叠摘要。"""
        llm = ScriptedLLMService('{"entry": "讨论了发布顺序"}', '{"entry": "定下先发 staging"}')
        topics, store, working_set, _ = topic_harness(writer_llm=llm)
        scope = topic_scope()
        belong_to = scope.workspace_identity
        store.create(belong_to, topic_id="t1")
        append_to_topic(store, working_set, scope, "t1", "q1", "q2")
        await topics.maintenance.write_progress_entry(belong_to, "t1")  # 覆盖第 1–2 轮
        append_to_topic(store, working_set, scope, "t1", "q3", "q4")
        interactions = store.get(belong_to, "t1").interactions
        store.append_fold(
            belong_to,
            "t1",
            folded_block_ids=[block.block_id for block in interactions[:3]],
            summary="第 1–3 轮的摘要",
        )

        await topics.maintenance.write_progress_entry(belong_to, "t1")

        assert store.get(belong_to, "t1").recorded_until == 4
        assert llm.calls[1].messages[1]["content"] == (
            "[旧进展记录]\n- 讨论了发布顺序\n\n[新交互记录原文]\n"
            "[Turn 3]\n[User]: q3\n[Assistant]: answer:q3\n\n"
            "[Turn 4]\n[User]: q4\n[Assistant]: answer:q4"
        )

    @pytest.mark.asyncio
    async def test_failed_entry_is_not_retried_until_the_topic_has_new_turns(self, topic_harness):
        """生成失败时话题不变；同一位置不再开始，有了新交互后再写，覆盖到新的位置。"""
        clock = FakeClock()
        llm = ScriptedLLMService(
            ModelProviderError("provider down"),
            ModelProviderError("provider down"),
            '{"entry": "讨论了发布顺序"}',
        )
        topics, store, working_set, _ = topic_harness(
            clock=clock, settle_after=999999, progress_record_after=30, writer_llm=llm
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
        await wait_until(lambda: working_set.progress_failed_until(belong_to, topic_id) == 1)

        clock.advance(100)
        retried_at_same_position = await topics.perception.scan_topics_once()
        await topics.perception.receive_interaction(
            turn_payload("q2"),
            belong_to=belong_to,
            from_actor=scope.actor_identity,
            target_topic_id=topic_id,
            interaction_id="i-2",
        )
        clock.advance(100)
        after_new_turn = await topics.perception.scan_topics_once()
        await wait_until(lambda: len(store.get(belong_to, topic_id).progress_record) == 1)

        assert retried_at_same_position == []
        assert after_new_turn == [topic_id]
        assert [
            entry.covered_until for entry in store.get(belong_to, topic_id).progress_record
        ] == [2]

    @pytest.mark.asyncio
    async def test_topic_retired_while_writing_keeps_no_entry(self, topic_harness, tmp_path):
        """写一条不取 lease：生成期间手动沉淀并退役照常让话题退役，生成完成后这一条不记到退役话题的日志。"""
        generating = asyncio.Event()
        release = asyncio.Event()

        async def slow_entry(messages, params):
            generating.set()
            await release.wait()
            return '{"entry": "讨论了发布顺序"}'

        bus = Mock()
        topics, store, _, bus = topic_harness(
            bus=bus, writer_llm=CallbackLLMService(complete=slow_entry)
        )
        bus.request = AsyncMock(side_effect=accept_settlement_task)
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

        writing = asyncio.create_task(topics.maintenance.write_progress_entry(belong_to, topic_id))
        await asyncio.wait_for(generating.wait(), timeout=2)
        await topics.lifecycle.settle_and_retire_topic(belong_to, topic_id)
        release.set()
        await asyncio.wait_for(writing, timeout=2)

        [(retired, _)] = (
            ShortTermMemoryStore(JsonlShortTermStorage(tmp_path / "topics")).load().retired
        )
        assert store.get(belong_to, topic_id) is None
        assert retired.topic_id == topic_id
        assert retired.progress_record == ()


# ========== 话题的维护：写进展记录的执行 ==========


def _blocking_entry_writer():
    """写进展记录的模型替身：停在生成上，直到测试放行；记下被调用了几次。"""
    generating = asyncio.Event()
    release = asyncio.Event()
    calls: list[int] = []

    async def complete(messages, params):
        calls.append(1)
        generating.set()
        await release.wait()
        return '{"entry": "讨论了发布顺序"}'

    return CallbackLLMService(complete=complete), generating, release, calls


def _maintenance_events(events: RecordingRuntimeEventSink) -> list[tuple]:
    """写进展记录的话题事件：类型、结局、原因与 data 的字段，按发出顺序。"""
    return [
        (event.event_type, event.status, event.reason, sorted(event.data))
        for event in events.events
        if event.event_type == "topic.progress_recorded"
    ]


class TestTopicMaintenance:
    @pytest.mark.asyncio
    async def test_interaction_does_not_wait_for_a_progress_entry(self, topic_harness):
        """写进展记录不占用话题：写的期间到达的交互照常写入，不等它。"""
        clock = FakeClock()
        llm, generating, release, _ = _blocking_entry_writer()
        topics, store, _, _ = topic_harness(
            clock=clock, settle_after=999999, progress_record_after=30, writer_llm=llm
        )
        scope = topic_scope()
        belong_to = scope.workspace_identity
        named_topic(store, belong_to, "t1")
        topic_id = await topics.perception.receive_interaction(
            turn_payload("q1"),
            belong_to=belong_to,
            from_actor=scope.actor_identity,
            target_topic_id="t1",
        )
        clock.advance(100)
        await topics.perception.scan_topics_once()
        await asyncio.wait_for(generating.wait(), timeout=1)

        await asyncio.wait_for(
            topics.perception.receive_interaction(
                turn_payload("q2"),
                belong_to=belong_to,
                from_actor=scope.actor_identity,
                target_topic_id=topic_id,
            ),
            timeout=1,
        )
        written_while_recording = store.get(belong_to, topic_id).interaction_count
        release.set()
        await wait_until(lambda: len(store.get(belong_to, topic_id).progress_record) == 1)

        assert written_while_recording == 2
        assert [
            entry.covered_until for entry in store.get(belong_to, topic_id).progress_record
        ] == [1]

    @pytest.mark.asyncio
    async def test_a_topic_runs_at_most_one_maintenance_at_a_time(self, topic_harness):
        """一件维护还在做时，同一话题的下一次触发不开始，留到下一次判断。"""
        clock = FakeClock()
        llm, generating, release, calls = _blocking_entry_writer()
        topics, store, _, _ = topic_harness(
            clock=clock, settle_after=999999, progress_record_after=30, writer_llm=llm
        )
        scope = topic_scope()
        belong_to = scope.workspace_identity
        named_topic(store, belong_to, "t1")
        topic_id = await topics.perception.receive_interaction(
            turn_payload("q1"),
            belong_to=belong_to,
            from_actor=scope.actor_identity,
            target_topic_id="t1",
        )
        clock.advance(100)

        first = await topics.perception.scan_topics_once()
        await asyncio.wait_for(generating.wait(), timeout=1)
        clock.advance(100)
        again = await topics.perception.scan_topics_once()
        release.set()
        await wait_until(lambda: len(store.get(belong_to, topic_id).progress_record) == 1)

        assert (first, again, len(calls)) == ([topic_id], [], 1)

    @pytest.mark.asyncio
    async def test_finished_maintenance_emits_its_topic_event(self, topic_harness):
        """写进展记录开始时发一次结局为 started 的同类事件；写下一条进展记录发出
        topic.progress_recorded，结局为 completed，带耗时与这件维护调用模型的用量。"""
        clock = FakeClock()
        events = RecordingRuntimeEventSink()
        topics, store, _, _ = topic_harness(
            clock=clock,
            settle_after=999999,
            progress_record_after=30,
            writer_llm=ScriptedLLMService(
                LLMCompletion(
                    text='{"entry": "讨论了发布顺序"}',
                    usage=LLMUsage(total_tokens=900, prompt_tokens=800, cached_prompt_tokens=512),
                )
            ),
            events=events,
        )
        scope = topic_scope()
        workspace = scope.workspace_identity
        named_topic(store, workspace, "t1")
        await apply_to_topic(topics, scope, "t1", "a", "b")
        clock.advance(100)
        await topics.perception.scan_topics_once()
        await wait_until(lambda: store.get(workspace, "t1").progress_record != ())

        assert _maintenance_events(events) == [
            ("topic.progress_recorded", "started", None, []),
            ("topic.progress_recorded", "completed", None, ["duration_ms", "model_usage"]),
        ]
        (completed,) = [event for event in events.events if event.status == "completed"]
        assert completed.data["model_usage"] == {
            "test-model": {
                "calls": 1,
                "prompt_tokens": 800,
                "cached_prompt_tokens": 512,
                "total_tokens": 900,
            }
        }

    @pytest.mark.asyncio
    async def test_failed_maintenance_is_reported_without_touching_the_topic(
        self, topic_harness, caplog
    ):
        """写进展记录失败时话题不变；记一条带原因码的日志，并发出结局为 failed 的事件，带原因码与
        异常类名。"""
        clock = FakeClock()
        events = RecordingRuntimeEventSink()
        topics, store, _, _ = topic_harness(
            clock=clock,
            settle_after=999999,
            progress_record_after=30,
            writer_llm=ScriptedLLMService(
                ModelProviderError("provider down"), ModelProviderError("provider down")
            ),
            events=events,
        )
        scope = topic_scope()
        workspace = scope.workspace_identity
        named_topic(store, workspace, "t1")
        await apply_to_topic(topics, scope, "t1", "a", "b")
        clock.advance(100)
        await topics.perception.scan_topics_once()
        await wait_until(lambda: len(_maintenance_events(events)) == 2)

        topic = store.get(workspace, "t1")
        assert (topic.progress_record, topic.interaction_count) == ((), 2)
        assert _maintenance_events(events) == [
            ("topic.progress_recorded", "started", None, []),
            (
                "topic.progress_recorded",
                "failed",
                "progress_record_failed",
                ["duration_ms", "error_class"],
            ),
        ]
        logged = [record.getMessage() for record in caplog.records]
        assert any("reason=progress_record_failed, topic_id=t1" in message for message in logged)


# ========== 命名 ==========

_NAMING_OUTPUT = '{"title": "部署贪吃蛇", "summary": "讨论贪吃蛇游戏的部署步骤"}'


def _blocking_naming_llm():
    """命名的模型替身：停在生成上，直到测试放行；记下被调用了几次与是否被取消。"""
    generating = asyncio.Event()
    release = asyncio.Event()
    cancelled = asyncio.Event()
    calls: list[int] = []

    async def complete(messages, params):
        calls.append(1)
        generating.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return _NAMING_OUTPUT

    return CallbackLLMService(complete=complete), generating, release, cancelled, calls


def _naming_events(events: RecordingRuntimeEventSink) -> list[tuple]:
    """命名的话题事件：类型、结局、原因与 data 的字段，按发出顺序。"""
    return [
        (event.event_type, event.status, event.reason, sorted(event.data))
        for event in events.events
        if event.event_type == "topic.named"
    ]


class TestNaming:
    @pytest.mark.asyncio
    async def test_unnamed_topic_is_named_once_after_its_first_interaction(self, topic_harness):
        """第一轮交互应用之后命名：标题与摘要换成命名写下的，发出 topic.named；话题已经命名之后，
        后来的交互不再命名。"""
        events = RecordingRuntimeEventSink()
        llm = ScriptedLLMService(_NAMING_OUTPUT)
        topics, store, _, _ = topic_harness(writer_llm=llm, events=events)
        scope = topic_scope()
        workspace = scope.workspace_identity

        topic_id = await topics.perception.receive_interaction(
            turn_payload("贪吃蛇怎么部署"),
            belong_to=workspace,
            from_actor=scope.actor_identity,
            interaction_id="i-1",
        )
        await wait_until(lambda: store.get(workspace, topic_id).named)
        await topics.perception.receive_interaction(
            turn_payload("继续"),
            belong_to=workspace,
            from_actor=scope.actor_identity,
            target_topic_id=topic_id,
            interaction_id="i-2",
        )

        assert await topics.maintenance.name_topic(workspace, topic_id) is False
        topic = store.get(workspace, topic_id)
        assert (topic.topic_title, topic.topic_summary) == (
            "部署贪吃蛇",
            "讨论贪吃蛇游戏的部署步骤",
        )
        assert len(llm.calls) == 1
        assert _naming_events(events) == [
            ("topic.named", "started", None, []),
            ("topic.named", "completed", None, ["duration_ms"]),
        ]

    @pytest.mark.asyncio
    async def test_failed_naming_writes_nothing_and_is_retried_after_the_next_interaction(
        self, topic_harness, caplog
    ):
        """命名的输出不合格时不写，话题保持建立时的标题与摘要；记一条带原因码的日志，发出结局为
        failed 的 topic.named。下一轮交互应用之后话题仍未命名，再做一次。"""
        events = RecordingRuntimeEventSink()
        llm = ScriptedLLMService("不是 JSON", _NAMING_OUTPUT)
        topics, store, _, _ = topic_harness(writer_llm=llm, events=events)
        scope = topic_scope()
        workspace = scope.workspace_identity

        topic_id = await topics.perception.receive_interaction(
            turn_payload("贪吃蛇怎么部署"),
            belong_to=workspace,
            from_actor=scope.actor_identity,
            interaction_id="i-1",
        )
        await wait_until(lambda: len(_naming_events(events)) == 2)
        after_failure = store.get(workspace, topic_id)
        await topics.perception.receive_interaction(
            turn_payload("继续"),
            belong_to=workspace,
            from_actor=scope.actor_identity,
            target_topic_id=topic_id,
            interaction_id="i-2",
        )
        await wait_until(lambda: store.get(workspace, topic_id).named)

        assert (after_failure.topic_title, after_failure.topic_summary, after_failure.named) == (
            "新建话题",
            "贪吃蛇怎么部署",
            False,
        )
        assert store.get(workspace, topic_id).topic_title == "部署贪吃蛇"
        assert _naming_events(events) == [
            ("topic.named", "started", None, []),
            ("topic.named", "failed", "topic_naming_failed", ["duration_ms", "error_class"]),
            ("topic.named", "started", None, []),
            ("topic.named", "completed", None, ["duration_ms"]),
        ]
        failed = next(event for event in events.events if event.status == "failed")
        assert failed.data["error_class"] == "JSONParseError"
        logged = [record.getMessage() for record in caplog.records]
        assert any(
            f"reason=topic_naming_failed, topic_id={topic_id}" in message for message in logged
        )

    @pytest.mark.asyncio
    async def test_interactions_do_not_wait_for_naming(self, topic_harness):
        """命名不占用话题：第一轮在命名之前返回，命名期间到达的一轮照常写入；命名还在做时，这一轮
        不再开始一次命名。"""
        llm, generating, release, _, calls = _blocking_naming_llm()
        topics, store, _, _ = topic_harness(writer_llm=llm)
        scope = topic_scope()
        workspace = scope.workspace_identity

        topic_id = await asyncio.wait_for(
            topics.perception.receive_interaction(
                turn_payload("贪吃蛇怎么部署"), belong_to=workspace, from_actor=scope.actor_identity
            ),
            timeout=1,
        )
        await asyncio.wait_for(generating.wait(), timeout=1)
        await asyncio.wait_for(
            topics.perception.receive_interaction(
                turn_payload("继续"),
                belong_to=workspace,
                from_actor=scope.actor_identity,
                target_topic_id=topic_id,
            ),
            timeout=1,
        )
        written_while_naming = store.get(workspace, topic_id).interaction_count
        release.set()
        await wait_until(lambda: store.get(workspace, topic_id).named)

        assert written_while_naming == 2
        assert len(calls) == 1

    @pytest.mark.asyncio
    async def test_topic_retired_while_naming_keeps_no_naming(self, topic_harness, tmp_path):
        """命名期间手动沉淀并退役照常让话题退役，命名写完后不记到退役话题的日志。"""
        llm, generating, release, _, _ = _blocking_naming_llm()
        topics, store, working_set, bus = topic_harness(writer_llm=llm)
        bus.request = AsyncMock(side_effect=accept_settlement_task)
        scope = topic_scope()
        workspace = scope.workspace_identity
        store.create(workspace, topic_id="t1")
        append_to_topic(store, working_set, scope, "t1", "q1")

        naming = asyncio.create_task(topics.maintenance.name_topic(workspace, "t1"))
        await asyncio.wait_for(generating.wait(), timeout=1)
        await topics.lifecycle.settle_and_retire_topic(workspace, "t1")
        release.set()
        written = await asyncio.wait_for(naming, timeout=1)

        [(retired, _)] = (
            ShortTermMemoryStore(JsonlShortTermStorage(tmp_path / "topics")).load().retired
        )
        assert written is False
        assert (retired.topic_id, retired.topic_title, retired.named) == ("t1", "新建话题", False)

    @pytest.mark.asyncio
    async def test_closing_maintenance_cancels_naming_and_writes_nothing(self, topic_harness):
        """关闭话题的维护时进行中的命名被取消：话题保持建立时的标题，只留下开始时的事件、不发结局；
        之后的交互不再命名。"""
        events = RecordingRuntimeEventSink()
        llm, generating, _, cancelled, calls = _blocking_naming_llm()
        topics, store, _, _ = topic_harness(writer_llm=llm, events=events)
        scope = topic_scope()
        workspace = scope.workspace_identity
        topic_id = await topics.perception.receive_interaction(
            turn_payload("贪吃蛇怎么部署"), belong_to=workspace, from_actor=scope.actor_identity
        )
        await asyncio.wait_for(generating.wait(), timeout=1)

        await topics.maintenance.close()
        await topics.perception.receive_interaction(
            turn_payload("继续"),
            belong_to=workspace,
            from_actor=scope.actor_identity,
            target_topic_id=topic_id,
        )

        topic = store.get(workspace, topic_id)
        assert cancelled.is_set()
        assert (topic.topic_title, topic.named, topic.interaction_count) == ("新建话题", False, 2)
        assert _naming_events(events) == [("topic.named", "started", None, [])]
        assert len(calls) == 1
