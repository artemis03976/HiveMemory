"""生成控制器的接纳、终态发布与后续合并调度测试。"""

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from hivememory.components.events.bus import RecordingRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.components.work_queue import (
    QueuePolicy,
    WorkQueueCapacityError,
    WorkQueueStoppedError,
)
from hivememory.core.contracts.runtime_events import RuntimeEventType
from hivememory.core.errors import MemoryMergeAbortedError
from hivememory.core.models import (
    PendingAtomResolution,
    PendingAtomSettlement,
    TopicData,
)
from hivememory.engines.generation.models import (
    GenerationAction,
    GenerationContext,
    GenerationRequest,
    MergeFocus,
)
from hivememory.infrastructure.llm.base import LLMCompletion, LLMRequestParams, LLMUsage
from hivememory.patchouli.contracts.local_events import PatchouliLocalEvents
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.contracts.memory_tasks import MemoryGenerationAdmissionStatus
from hivememory.patchouli.control.memory_generation.controller import (
    SHUTDOWN_DISCARDED_REASON,
    SHUTDOWN_PERSISTED_REASON,
    MemoryGenerationTaskController,
)
from hivememory.patchouli.control.memory_generation.models import (
    InteractionArtifactInput,
    MemoryGenerationResult,
    MemoryGenerationSource,
    MemoryGenerationTask,
    MemoryGenerationTaskSpec,
    MemoryGenerationTaskStatus,
    memory_task_from_spec,
)
from hivememory.patchouli.control.memory_generation.saved_work import write_saved_work
from hivememory.patchouli.control.memory_generation.task_history import write_task_history
from tests.helpers.generation_bus import make_generation_bus, make_request_preparer
from tests.helpers.llm import ScriptedLLMService
from tests.helpers.memory import make_memory_identity_scope
from tests.helpers.sessions import make_logical_block


def _task_handle(
    *,
    task_id="j1",
    topic_id="t1",
    source=MemoryGenerationSource.SETTLE,
):
    return MemoryGenerationTask(
        task_id=task_id,
        topic_id=topic_id,
        label=topic_id,
        source=source,
    )


def _spec(
    *,
    topic_id="t1",
    label="t1",
    source=MemoryGenerationSource.SETTLE,
    intent_id=None,
    pending_alias=None,
    request=None,
    retires_topic=False,
    interactions=(),
):
    """生成任务规范；话题沉淀与生产中一样带着冻结材料时话题的全部交互。"""
    return MemoryGenerationTaskSpec(
        belong_to=make_memory_identity_scope().workspace_identity,
        from_actor=make_memory_identity_scope().actor_identity,
        topic_id=topic_id,
        label=label,
        source=source,
        request=request
        or GenerationRequest(
            context=GenerationContext(),
        ),
        interaction_input=(
            InteractionArtifactInput(topic_id=topic_id, interactions=tuple(interactions))
            if source == MemoryGenerationSource.SETTLE
            else None
        ),
        intent_id=intent_id,
        pending_alias=pending_alias,
        retires_topic=retires_topic,
    )


def _topic(topic_id, generated=(), interactions=()):
    """控制器读取与记下生成的记忆、记下沉淀完成的话题：只有本话题生成的记忆与交互数与生成相关。"""
    return TopicData(
        topic_id=topic_id,
        workspace_identity=make_memory_identity_scope().workspace_identity,
        topic_title=topic_id,
        interactions=tuple(interactions),
        last_update=1.0,
        topic_generated_memory_ids=frozenset(generated),
    )


def _controller(*, bus, request_preparer=None, **kwargs) -> MemoryGenerationTaskController:
    """被测的控制器；缺省的准备请求组件按一次性生成、不折叠，经同一个总线替身读本话题生成的记忆。"""
    return MemoryGenerationTaskController(
        bus=bus, request_preparer=request_preparer or make_request_preparer(bus), **kwargs
    )


def _runtime_event_types_for_task(recorder, memory_task):
    return [event.event_type for event in recorder.events if event.task_id == memory_task.task_id]


def _assert_runtime_event_task_payload(event, memory_task):
    assert event.task_id == memory_task.task_id
    assert event.topic_id == memory_task.topic_id
    assert event.status == memory_task.status.value
    assert event.data["task_id"] == memory_task.task_id
    assert event.data["topic_id"] == memory_task.topic_id
    assert event.data["source"] == memory_task.source.value
    assert event.data["status"] == memory_task.status.value
    assert "pending_alias" in event.data
    assert "cancel_requested" in event.data
    assert "cancelled" in event.data


class TestMemoryGenerationTaskController:
    @pytest.mark.asyncio
    async def test_active_intent_reuses_existing_generation_task(self):
        blocker = asyncio.Event()
        recorder = RecordingRuntimeEventSink()

        async def request(route, spec, on_commit_started):
            await blocker.wait()
            return []

        execute = AsyncMock(side_effect=request)
        controller = _controller(
            bus=make_generation_bus(execute), runtime_events=RuntimeEventPublisher(recorder)
        )
        await controller.start()
        spec = _spec(
            source=MemoryGenerationSource.WRITE,
            intent_id="intent_stable",
            pending_alias="draft_stable",
        )

        first = await controller.submit_generation(spec)
        second = await controller.submit_generation(spec)

        assert first.task_id == "active:intent_stable"
        assert second.task_id == first.task_id
        created_events = [
            event
            for event in recorder.events
            if event.event_type == RuntimeEventType.MEMORY_TASK_CREATED
        ]
        assert len(created_events) == 1

        blocker.set()
        await controller.wait_task(first.task_id)
        assert execute.await_count == 1

    @pytest.mark.asyncio
    async def test_active_intent_rejects_conflicting_spec(self):
        bus = make_generation_bus()
        controller = _controller(bus=bus)
        await controller.start()
        first_spec = _spec(
            label="first",
            source=MemoryGenerationSource.WRITE,
            intent_id="intent_conflict",
            pending_alias="draft-conflict",
        )
        conflicting_spec = _spec(
            label="second",
            source=MemoryGenerationSource.WRITE,
            intent_id="intent_conflict",
            pending_alias="draft-conflict",
        )

        first = await controller.submit_generation(first_spec)
        with pytest.raises(ValueError, match="different spec"):
            await controller.submit_generation(conflicting_spec)
        conflict = await controller.admit_generation(conflicting_spec)
        # 既有任务仍拥有该 intent 的结算权：冲突按结果未知处理，不发布失败。
        assert conflict.status is MemoryGenerationAdmissionStatus.UNKNOWN
        bus.publish.assert_not_awaited()

        await controller.wait_task(first.task_id)

    @pytest.mark.asyncio
    async def test_admit_generation_settles_deterministic_rejection_as_failed(self):
        """确定性拒绝结算关联的 PendingAtom 为失败，不伪造 FAILED 任务。"""
        bus = make_generation_bus()
        controller = _controller(bus=bus)
        await controller.start()
        try:
            admission = await controller.admit_generation(
                _spec(label="", intent_id="intent-failed", pending_alias="draft-failed")
            )

            assert admission.status is MemoryGenerationAdmissionStatus.REJECTED
            assert admission.task is None
            assert await controller.list_tasks() == []
            bus.publish.assert_awaited_once_with(
                PatchouliLocalEvents.PENDING_ATOM_FAILED,
                pending_alias="draft-failed",
                intent_id="intent-failed",
                reason=None,
            )
        finally:
            await controller.stop()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "failure", [ConnectionError("response lost"), ValueError("after admission")]
    )
    async def test_admit_generation_keeps_unknown_admission_pending(self, failure):
        queue = Mock()
        queue.start = AsyncMock()
        queue.started = True
        queue.submit = AsyncMock(side_effect=failure)
        bus = Mock(publish=AsyncMock())
        controller = _controller(bus=bus, memory_queue=queue)

        admission = await controller.admit_generation(
            _spec(
                label="unknown",
                intent_id="intent-unknown",
                pending_alias="draft-unknown",
            )
        )

        assert admission.status is MemoryGenerationAdmissionStatus.UNKNOWN
        bus.publish.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_submit_generation_returns_before_background_generation_completes(self):
        blocker = asyncio.Event()

        async def request(route, spec, on_commit_started):
            assert route == PatchouliLocalRoutes.GENERATION_EXECUTE_SPEC
            await blocker.wait()
            return []

        controller = _controller(bus=make_generation_bus(request))
        await controller.start()

        memory_task = await controller.submit_generation(_spec())

        assert isinstance(memory_task, MemoryGenerationTask)
        waiter = asyncio.create_task(controller.wait_task(memory_task.task_id))
        await asyncio.sleep(0)
        assert not waiter.done()
        blocker.set()
        await waiter

    @pytest.mark.asyncio
    async def test_completed_task_does_not_publish_local_status_event(self):
        bus = make_generation_bus()
        controller = _controller(bus=bus)
        await controller.start()

        memory_task = await controller.submit_generation(_spec())
        await controller.wait_task(memory_task.task_id)
        completed = await controller.get_task(memory_task.task_id)

        assert completed.status == MemoryGenerationTaskStatus.COMPLETED
        bus.publish.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_failed_task_marked_failed(self):
        bus = make_generation_bus(AsyncMock(side_effect=RuntimeError("generation error")))
        controller = _controller(bus=bus)
        await controller.start()

        memory_task = await controller.submit_generation(_spec())
        await controller.wait_task(memory_task.task_id)
        failed = await controller.get_task(memory_task.task_id)

        assert failed.status == MemoryGenerationTaskStatus.FAILED
        assert failed.error == "记忆生成失败，请检查服务状态"

    @pytest.mark.asyncio
    async def test_failed_task_events_carry_the_work_record_reason_code(self):
        """工作记录、work.failed、memory.task.failed 与写入意图的失败事件带同一个原因码，
        任务事件载荷带异常类名。"""
        recorder = RecordingRuntimeEventSink()
        bus = make_generation_bus(
            AsyncMock(
                side_effect=MemoryMergeAbortedError(
                    details={"reason": "version_changed", "memory_id": "m1"}
                )
            )
        )
        controller = _controller(bus=bus, runtime_events=RuntimeEventPublisher(recorder))
        await controller.start()

        memory_task = await controller.submit_generation(
            _spec(
                source=MemoryGenerationSource.WRITE,
                intent_id="intent_reason",
                pending_alias="draft_reason",
            )
        )
        await controller.wait_task(memory_task.task_id)
        record = await controller.queue.get(controller.queue.work_id_for(memory_task.task_id))

        reason = "merge_aborted.version_changed"
        assert record.last_error.message == reason
        bus.publish.assert_awaited_once_with(
            PatchouliLocalEvents.PENDING_ATOM_FAILED,
            pending_alias="draft_reason",
            intent_id="intent_reason",
            reason=reason,
        )
        (work_failed,) = [
            e for e in recorder.events if e.event_type == RuntimeEventType.WORK_FAILED
        ]
        (task_failed,) = [
            e for e in recorder.events if e.event_type == RuntimeEventType.MEMORY_TASK_FAILED
        ]
        assert work_failed.reason == reason
        assert (
            task_failed.reason,
            task_failed.data["reason"],
            task_failed.data["error_class"],
        ) == (
            reason,
            reason,
            "MemoryMergeAbortedError",
        )

    @pytest.mark.asyncio
    async def test_failed_task_event_keeps_the_usage_of_calls_made_before_a_timeout(self):
        """生成在一次模型调用之后超时：memory.task.failed 带上超时之前已经完成的那次调用的用量。"""
        recorder = RecordingRuntimeEventSink()
        llm = ScriptedLLMService(
            LLMCompletion(
                text="step",
                usage=LLMUsage(total_tokens=1300, prompt_tokens=1200, cached_prompt_tokens=1024),
            )
        )
        never = asyncio.Event()

        async def execute(route, spec, on_commit_started):
            await llm.complete(
                [{"role": "user", "content": "settle"}],
                LLMRequestParams(model="deepseek/deepseek-flash"),
            )
            await never.wait()

        controller = _controller(
            bus=make_generation_bus(execute),
            runtime_events=RuntimeEventPublisher(recorder),
            queue_policy=QueuePolicy(capacity=4, max_concurrency=1, timeout_seconds=0.05),
        )
        await controller.start()

        memory_task = await controller.submit_generation(_spec())
        await controller.wait_task(memory_task.task_id)

        (task_failed,) = [
            e for e in recorder.events if e.event_type == RuntimeEventType.MEMORY_TASK_FAILED
        ]
        assert (task_failed.reason, task_failed.data["model_usage"]) == (
            "memory_generation_timed_out",
            {
                "deepseek/deepseek-flash": {
                    "calls": 1,
                    "prompt_tokens": 1200,
                    "cached_prompt_tokens": 1024,
                    "total_tokens": 1300,
                }
            },
        )

    @pytest.mark.asyncio
    async def test_active_success_publishes_settlement_and_runtime_events(self):
        recorder = RecordingRuntimeEventSink()
        settlement = PendingAtomSettlement(
            pending_alias="draft_matrix",
            intent_id="intent_draft_matrix",
            resolution=PendingAtomResolution.CREATED,
            canonical_alias="fact_matrix",
            canonical_uuid="uuid_matrix",
        )
        results = [
            MemoryGenerationResult(
                action=GenerationAction.CREATE,
                canonical_alias="fact_matrix",
                settlement=settlement,
            )
        ]
        bus = make_generation_bus(AsyncMock(return_value=results))
        controller = _controller(bus=bus, runtime_events=RuntimeEventPublisher(recorder))
        await controller.start()

        memory_task = await controller.submit_generation(
            _spec(
                topic_id="topic_active",
                label="draft_matrix",
                source=MemoryGenerationSource.WRITE,
                intent_id="intent_draft_matrix",
                pending_alias="draft_matrix",
            )
        )
        await controller.wait_task(memory_task.task_id)
        completed = await controller.get_task(memory_task.task_id)

        assert completed.status == MemoryGenerationTaskStatus.COMPLETED
        assert completed.canonical_alias == "fact_matrix"
        bus.publish.assert_any_await(
            PatchouliLocalEvents.PENDING_ATOM_SETTLED,
            settlement=settlement,
        )
        assert _runtime_event_types_for_task(recorder, memory_task) == [
            RuntimeEventType.MEMORY_TASK_CREATED,
            RuntimeEventType.MEMORY_TASK_STATUS,
            RuntimeEventType.MEMORY_TASK_COMPLETED,
        ]
        _assert_runtime_event_task_payload(recorder.events[-1], completed)

    @pytest.mark.asyncio
    async def test_active_writes_are_recorded_on_their_topic_before_the_next_task(self):
        """主动写入与更新结算到的记忆执行之后、仍在这个任务里记回任务话题：同一话题之后的沉淀执行时
        已经读得到它们。其他话题不受影响。"""

        def written(label, memory_id, resolution=PendingAtomResolution.CREATED):
            return [
                MemoryGenerationResult(
                    action=(
                        GenerationAction.CREATE
                        if resolution == PendingAtomResolution.CREATED
                        else GenerationAction.UPDATE
                    ),
                    canonical_alias=f"fact_{label}",
                    settlement=PendingAtomSettlement(
                        pending_alias=label,
                        intent_id=f"intent_{label}",
                        resolution=resolution,
                        canonical_alias=f"fact_{label}",
                        canonical_uuid=memory_id,
                    ),
                )
            ]

        replies = {
            "w1": written("w1", "m1"),
            "u1": written("u1", "m2", PendingAtomResolution.UPDATED),
            "w2": written("w2", "m3"),
        }
        settlement_saw = []

        async def execute(route, spec, on_commit_started):
            if spec.label == "settle":
                settlement_saw.append(spec.request.topic_generated_memory_ids)
            return replies.get(spec.label, [])

        topics = {
            "topic_a": _topic("topic_a", {"earlier"}),
            "topic_b": _topic("topic_b", {"other"}),
        }
        controller = _controller(bus=make_generation_bus(execute, topics=topics))
        await controller.start()
        write, update = MemoryGenerationSource.WRITE, MemoryGenerationSource.UPDATE
        try:
            for spec in [
                _spec(
                    topic_id="topic_a", label="w1", source=write, intent_id="i1", pending_alias="w1"
                ),
                _spec(
                    topic_id="topic_a",
                    label="u1",
                    source=update,
                    intent_id="i2",
                    pending_alias="u1",
                ),
                _spec(
                    topic_id="topic_a", label="w2", source=write, intent_id="i3", pending_alias="w2"
                ),
                _spec(topic_id="topic_a", label="settle"),
            ]:
                memory_task = await controller.submit_generation(spec)
                await controller.wait_task(memory_task.task_id)
        finally:
            await controller.stop()

        assert topics["topic_a"].topic_generated_memory_ids == {"earlier", "m1", "m2", "m3"}
        assert settlement_saw == [frozenset({"earlier", "m1", "m2", "m3"})]
        assert topics["topic_b"].topic_generated_memory_ids == {"other"}

    @pytest.mark.asyncio
    async def test_settle_scan_records_only_the_memories_it_created(self):
        """不退役的沉淀执行后只把这次新建的记忆记回话题；触碰与修订的是已有记忆，不是这个话题
        写下的，不记。同一话题的下一次沉淀读得到它们。"""
        replies = {
            "idle_1": [
                MemoryGenerationResult(action=GenerationAction.CREATE, canonical_uuid="created"),
                MemoryGenerationResult(action=GenerationAction.TOUCH, canonical_uuid="touched"),
                MemoryGenerationResult(action=GenerationAction.UPDATE, canonical_uuid="revised"),
            ],
            "idle_2": [
                MemoryGenerationResult(action=GenerationAction.CREATE, canonical_uuid="created_2")
            ],
        }
        seen = []

        async def execute(route, spec, on_commit_started):
            seen.append((spec.label, spec.request.topic_generated_memory_ids))
            return replies[spec.label]

        topics = {"t1": _topic("t1")}
        controller = _controller(bus=make_generation_bus(execute, topics=topics))
        await controller.start()
        try:
            for label in ("idle_1", "idle_2"):
                memory_task = await controller.submit_generation(_spec(label=label))
                await controller.wait_task(memory_task.task_id)
        finally:
            await controller.stop()

        assert seen == [("idle_1", frozenset()), ("idle_2", frozenset({"created"}))]
        assert topics["t1"].topic_generated_memory_ids == {"created", "created_2"}

    @pytest.mark.asyncio
    async def test_merge_absorbing_a_recorded_memory_redirects_the_topic_record(self):
        """合并吸收了本话题沉淀新建的记忆后，话题的记录改为保留的那条，被吸收的已经删除。"""
        nomination = MergeFocus(retained_memory_id="retained", absorbed_memory_id="absorbed")

        async def execute(route, spec, on_commit_started):
            if spec.source == MemoryGenerationSource.MERGE:
                return [
                    MemoryGenerationResult(
                        action=GenerationAction.UPDATE,
                        canonical_uuid="retained",
                        absorbed_memory_uuid="absorbed",
                    )
                ]
            return [
                MemoryGenerationResult(
                    action=GenerationAction.CREATE,
                    canonical_uuid="absorbed",
                    merge_nomination=nomination,
                )
            ]

        topics = {"t1": _topic("t1")}
        controller = _controller(bus=make_generation_bus(execute, topics=topics))
        await controller.start()
        try:
            idle = await controller.submit_generation(_spec(label="idle"))
            await controller.wait_task(idle.task_id)
            await controller.wait_all()
        finally:
            await controller.stop()

        assert topics["t1"].topic_generated_memory_ids == {"retained"}

    @pytest.mark.asyncio
    async def test_cancel_task_via_registry_cancels_background_task(self):
        started = asyncio.Event()
        released = asyncio.Event()

        async def request(route, spec, on_commit_started):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                released.set()

        bus = make_generation_bus(request)
        controller = _controller(bus=bus)
        await controller.start()

        memory_task = await controller.submit_generation(_spec())
        await asyncio.wait_for(started.wait(), timeout=1)

        assert await controller.cancel_task(memory_task.task_id) is True
        await asyncio.wait_for(released.wait(), timeout=1)
        result = await controller.wait_task(memory_task.task_id)
        assert result.status == MemoryGenerationTaskStatus.CANCELLED

    @pytest.mark.asyncio
    async def test_cancel_task_before_background_coroutine_starts_marks_cancelled(self):
        bus = make_generation_bus()
        controller = _controller(bus=bus)
        await controller.start()

        memory_task = await controller.submit_generation(
            _spec(
                source=MemoryGenerationSource.WRITE,
                intent_id="intent_early_cancel",
                pending_alias="draft_early_cancel",
            )
        )

        assert await controller.cancel_task(memory_task.task_id) is True
        await controller.wait_task(memory_task.task_id)
        cancelled = await controller.get_task(memory_task.task_id)

        assert cancelled.status == MemoryGenerationTaskStatus.CANCELLED
        assert cancelled.finished_at is not None
        assert bus.request.await_count == 0
        bus.publish.assert_any_await(
            PatchouliLocalEvents.PENDING_ATOM_CANCELLED,
            pending_alias="draft_early_cancel",
            intent_id="intent_early_cancel",
        )

    @pytest.mark.asyncio
    async def test_cancel_many_uses_shutdown_timeout_reason(self):
        recorder = RecordingRuntimeEventSink()
        started = asyncio.Event()
        released = asyncio.Event()

        async def request(route, spec, on_commit_started):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                released.set()

        bus = make_generation_bus(request)
        controller = _controller(
            bus=bus,
            runtime_events=RuntimeEventPublisher(recorder),
        )
        await controller.start()

        memory_task = await controller.submit_generation(_spec())
        await asyncio.wait_for(started.wait(), timeout=1)

        assert (
            await controller.cancel_many(
                [memory_task.task_id],
                reason="shutdown_timeout",
            )
            == 1
        )
        await asyncio.wait_for(released.wait(), timeout=1)
        await controller.wait_task(memory_task.task_id)

        task_events = [event for event in recorder.events if event.task_id == memory_task.task_id]
        assert task_events[-2].event_type == RuntimeEventType.MEMORY_TASK_CANCEL_REQUESTED
        assert task_events[-2].reason == "shutdown_timeout"
        assert task_events[-2].data["reason"] == "shutdown_timeout"
        assert task_events[-1].event_type == RuntimeEventType.MEMORY_TASK_CANCELLED
        assert task_events[-1].reason == "shutdown_timeout"
        assert task_events[-1].data["reason"] == "shutdown_timeout"

    @pytest.mark.asyncio
    async def test_terminal_snapshot_is_stable_across_repeated_waits(self):
        bus = make_generation_bus()
        controller = _controller(bus=bus)
        await controller.start()
        memory_task = await controller.submit_generation(_spec())
        first = await controller.wait_task(memory_task.task_id)
        second = await controller.wait_task(memory_task.task_id)

        assert first == second

    @pytest.mark.asyncio
    async def test_running_status_is_published_before_work_completes(self):
        recorder = RecordingRuntimeEventSink()
        started = asyncio.Event()
        release = asyncio.Event()

        async def request(route, spec, on_commit_started):
            started.set()
            await release.wait()
            return []

        bus = make_generation_bus(request)
        controller = _controller(
            bus=bus,
            runtime_events=RuntimeEventPublisher(recorder),
        )
        await controller.start()

        memory_task = await controller.submit_generation(_spec())
        await asyncio.wait_for(started.wait(), timeout=1)
        for _ in range(10):
            task_event_types = _runtime_event_types_for_task(recorder, memory_task)
            if RuntimeEventType.MEMORY_TASK_STATUS in task_event_types:
                break
            await asyncio.sleep(0)

        assert RuntimeEventType.MEMORY_TASK_STATUS in task_event_types
        assert (await controller.get_task(memory_task.task_id)).status == (
            MemoryGenerationTaskStatus.RUNNING
        )

        release.set()
        await controller.wait_task(memory_task.task_id)

    @pytest.mark.asyncio
    async def test_wait_task_waits_for_background_completion(self):
        blocker = asyncio.Event()

        async def request(route, spec, on_commit_started):
            await blocker.wait()
            return []

        bus = make_generation_bus(request)
        controller = _controller(bus=bus)
        await controller.start()

        memory_task = await controller.submit_generation(_spec())
        waiter = asyncio.create_task(controller.wait_task(memory_task.task_id))

        await asyncio.sleep(0)
        assert not waiter.done()
        blocker.set()
        result = await waiter

        assert result is not None
        assert result.status == MemoryGenerationTaskStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_wait_task_timeout_does_not_cancel_background_task(self):
        blocker = asyncio.Event()

        async def request(route, spec, on_commit_started):
            await blocker.wait()
            return []

        bus = make_generation_bus(request)
        controller = _controller(bus=bus)
        await controller.start()

        memory_task = await controller.submit_generation(_spec())
        result = await controller.wait_task(memory_task.task_id, timeout=0.01)

        assert result is not None
        assert result.status in {
            MemoryGenerationTaskStatus.PENDING,
            MemoryGenerationTaskStatus.RUNNING,
        }

        blocker.set()
        completed = await controller.wait_task(memory_task.task_id)
        assert completed.status == MemoryGenerationTaskStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_wait_task_returns_not_found_for_missing_task(self):
        bus = Mock()
        bus.publish = AsyncMock()
        controller = _controller(bus=bus)

        result = await controller.wait_task("missing-task")

        assert result is None

    @pytest.mark.asyncio
    async def test_wait_many_returns_ordered_snapshots_and_missing_entries(self):
        blocker = asyncio.Event()

        async def request(route, spec, on_commit_started):
            await blocker.wait()
            return []

        bus = make_generation_bus(request)
        controller = _controller(bus=bus)
        await controller.start()

        memory_task = await controller.submit_generation(_spec())
        results = await controller.wait_many(
            [memory_task.task_id, "missing-task"],
            timeout=0.01,
        )

        assert len(results) == 2
        assert results[0] is not None
        assert results[0].task_id == memory_task.task_id
        assert results[0].status in {
            MemoryGenerationTaskStatus.PENDING,
            MemoryGenerationTaskStatus.RUNNING,
        }
        assert results[1] is None

        blocker.set()
        await controller.wait_task(memory_task.task_id)

    @pytest.mark.asyncio
    async def test_wait_all_waits_for_current_running_tasks(self):
        blocker = asyncio.Event()

        async def request(route, spec, on_commit_started):
            await blocker.wait()
            return []

        bus = make_generation_bus(request)
        controller = _controller(bus=bus)
        await controller.start()

        first = await controller.submit_generation(_spec(label="first"))
        second = await controller.submit_generation(_spec(label="second"))
        waiter = asyncio.create_task(controller.wait_all())

        await asyncio.sleep(0)
        assert not waiter.done()
        blocker.set()
        completed = await waiter

        assert all(task.status == MemoryGenerationTaskStatus.COMPLETED for task in completed)
        assert {task.task_id for task in completed} == {
            first.task_id,
            second.task_id,
        }


def _merge_spec():
    """合并规范只在 focus 中保留改指坐标，任务本身不持有写入意图。"""
    return _spec(
        source=MemoryGenerationSource.MERGE,
        request=GenerationRequest(
            merge_focus=MergeFocus(
                retained_memory_id="retained",
                absorbed_memory_id="absorbed",
                intent_id="original",
                pending_alias="draft",
            )
        ),
    )


@pytest.mark.asyncio
async def test_successful_nomination_settles_first_then_submits_and_redirects():
    """提名沿用原任务归属与话题，首次结算先于合并，成功后发布独立改指事件。"""
    events = []
    executed = []
    created = PendingAtomSettlement(
        pending_alias="draft",
        intent_id="original",
        resolution=PendingAtomResolution.CREATED,
        canonical_uuid="absorbed",
    )
    merged = created.model_copy(
        update={
            "resolution": PendingAtomResolution.MERGED,
            "canonical_uuid": "retained",
            "canonical_alias": "fact_retained",
        }
    )

    async def execute(route, spec, on_commit_started):
        executed.append(spec)
        if spec.source == MemoryGenerationSource.WRITE:
            return [
                MemoryGenerationResult(
                    action=GenerationAction.CREATE,
                    settlement=created,
                    merge_nomination=_merge_spec().request.merge_focus,
                )
            ]
        assert events == [(PatchouliLocalEvents.PENDING_ATOM_SETTLED, {"settlement": created})]
        return [
            MemoryGenerationResult(
                action=GenerationAction.UPDATE, settlement=merged, absorbed_memory_uuid="absorbed"
            )
        ]

    async def publish(event, **payload):
        events.append((event, payload))

    bus = make_generation_bus(execute)
    bus.publish.side_effect = publish
    controller = _controller(bus=bus)
    await controller.start()
    try:
        original = _spec(
            source=MemoryGenerationSource.WRITE, pending_alias="draft", intent_id="original"
        )
        task = await controller.submit_generation(original)
        completed = await controller.wait_task(task.task_id)
        tasks = await controller.list_tasks()
        merge_task = next(item for item in tasks if item.source == MemoryGenerationSource.MERGE)
        merged_task = await controller.wait_task(merge_task.task_id)

        assert (completed.status, merged_task.status, merged_task.canonical_alias) == (
            MemoryGenerationTaskStatus.COMPLETED,
            MemoryGenerationTaskStatus.COMPLETED,
            "fact_retained",
        )
        spec = executed[1]
        assert (spec.belong_to, spec.from_actor, spec.topic_id) == (
            original.belong_to,
            original.from_actor,
            original.topic_id,
        )
        assert (
            spec.intent_id,
            spec.pending_alias,
            spec.interaction_input,
            spec.request.context.turns,
        ) == (None, None, None, [])
        assert merge_task.task_id != task.task_id
        assert events[-1] == (
            PatchouliLocalEvents.PENDING_ATOM_MERGED,
            {"settlement": merged, "absorbed_memory_uuid": "absorbed"},
        )
    finally:
        await controller.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", [WorkQueueStoppedError("stopped"), WorkQueueCapacityError("generation", 1)]
)
async def test_merge_submission_rejection_keeps_original_success(error, monkeypatch, caplog):
    created = PendingAtomSettlement(
        pending_alias="draft",
        intent_id="original",
        resolution=PendingAtomResolution.CREATED,
        canonical_uuid="absorbed",
    )
    bus = make_generation_bus(
        AsyncMock(
            return_value=[
                MemoryGenerationResult(
                    action=GenerationAction.CREATE,
                    settlement=created,
                    merge_nomination=_merge_spec().request.merge_focus,
                )
            ]
        )
    )
    controller = _controller(bus=bus)
    submit = controller.queue.submit

    async def submit_or_reject(task_id, spec):
        if spec.source == MemoryGenerationSource.MERGE:
            raise error
        return await submit(task_id, spec)

    monkeypatch.setattr(controller.queue, "submit", submit_or_reject)
    await controller.start()
    try:
        task = await controller.submit_generation(
            _spec(source=MemoryGenerationSource.WRITE, pending_alias="draft", intent_id="original")
        )
        completed = await controller.wait_task(task.task_id)
        assert completed.status == MemoryGenerationTaskStatus.COMPLETED
        assert [item.task_id for item in await controller.list_tasks()] == [task.task_id]
        bus.publish.assert_awaited_once_with(
            PatchouliLocalEvents.PENDING_ATOM_SETTLED, settlement=created
        )
        assert "Memory merge submission rejected" in caplog.text
    finally:
        await controller.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True], ids=["failure", "cancel"])
async def test_merge_failure_or_cancel_never_settles_original_intent(cancel):
    entered = asyncio.Event()
    release = asyncio.Event()

    async def execute(route, spec, on_commit_started):
        entered.set()
        await release.wait()
        raise RuntimeError("merge failed")

    bus = make_generation_bus(execute)
    controller = _controller(bus=bus)
    await controller.start()
    try:
        task = await controller.submit_generation(_merge_spec())
        async with asyncio.timeout(5):
            await entered.wait()
        if cancel:
            assert await controller.cancel_task(task.task_id)
        else:
            release.set()
        completed = await controller.wait_task(task.task_id)
        assert completed.status == (
            MemoryGenerationTaskStatus.CANCELLED if cancel else MemoryGenerationTaskStatus.FAILED
        )
        bus.publish.assert_not_awaited()
    finally:
        release.set()
        await controller.stop()


@pytest.mark.asyncio
async def test_shutdown_saves_unexecuted_work_but_not_settlements(tmp_path):
    """关闭时排队中的写入与合并写进保存文件，已开始写入的沉淀写完并记下进度；还没写入的沉淀
    （在跑或排队）不保存、以关闭为原因取消，话题的进度停在上一次完成的位置。"""
    executed = []
    commit_gate = asyncio.Event()
    both_running = asyncio.Event()

    async def execute(route, spec, on_commit_started):
        executed.append(spec.label)
        if len(executed) == 2:
            both_running.set()
        if spec.label == "committing":
            on_commit_started()
            await commit_gate.wait()
            return []
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            # 写入中的任务只能在控制器取消这项还没开始写入的任务之后结束。
            commit_gate.set()
            raise

    block = make_logical_block("question", "answer")
    topics = {topic_id: _topic(topic_id, interactions=(block,)) for topic_id in ("ta", "tb", "td")}
    bus = make_generation_bus(execute, topics=topics)
    controller = _controller(bus=bus)
    await controller.start()
    path = tmp_path / "pending_generation.json"
    try:
        committing = await controller.submit_generation(
            _spec(topic_id="ta", label="committing", interactions=(block,))
        )
        interrupted = await controller.submit_generation(
            _spec(topic_id="tb", label="computing", interactions=(block,))
        )
        async with asyncio.timeout(5):
            await both_running.wait()
        write = await controller.submit_generation(
            _spec(
                topic_id="tc",
                label="write",
                source=MemoryGenerationSource.WRITE,
                intent_id="intent-w",
                pending_alias="draft-w",
            )
        )
        merge = await controller.submit_generation(_merge_spec())
        queued_settle = await controller.submit_generation(
            _spec(topic_id="td", label="queued", interactions=(block,))
        )

        await controller.stop_dispatch()
        async with asyncio.timeout(5):
            report = await controller.save_unfinished(path)

        assert executed == ["committing", "computing"]
        assert (report.saved_by_source, report.waited_for_commit, report.file_written) == (
            {"WRITE": 1, "MERGE": 1},
            1,
            True,
        )
        saved = json.loads(path.read_text(encoding="utf-8"))["work"]
        assert [controller.queue.decode_for_restart(item).label for item in saved] == [
            "write",
            "t1",
        ]
        finished = {
            task.task_id: (task.status, task.cancel_reason)
            for task in await controller.wait_many(
                [
                    committing.task_id,
                    interrupted.task_id,
                    write.task_id,
                    merge.task_id,
                    queued_settle.task_id,
                ]
            )
        }
        cancelled = MemoryGenerationTaskStatus.CANCELLED
        assert finished == {
            committing.task_id: (MemoryGenerationTaskStatus.COMPLETED, None),
            interrupted.task_id: (cancelled, SHUTDOWN_DISCARDED_REASON),
            write.task_id: (cancelled, SHUTDOWN_PERSISTED_REASON),
            merge.task_id: (cancelled, SHUTDOWN_PERSISTED_REASON),
            queued_settle.task_id: (cancelled, SHUTDOWN_DISCARDED_REASON),
        }
        settled = {topic_id: topic.settled_until for topic_id, topic in topics.items()}
        assert settled == {"ta": 1, "tb": 0, "td": 0}
        # 保存的写入下次启动后还会结算，不发布写入意图的取消。
        bus.publish.assert_not_awaited()
    finally:
        commit_gate.set()
        await controller.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["succeeded", "failed", "user_cancelled"])
async def test_settlement_reaching_a_terminal_state_records_its_progress(ending):
    """沉淀成功、失败与被用户取消都算完成：话题记下冻结材料时的交互数，失败的不重试、取消的
    不重做。"""
    started = asyncio.Event()

    async def execute(route, spec, on_commit_started):
        started.set()
        if ending == "failed":
            raise RuntimeError("generation error")
        if ending == "user_cancelled":
            await asyncio.Event().wait()
        return []

    blocks = (make_logical_block("q1", "a1"), make_logical_block("q2", "a2"))
    topics = {"t1": _topic("t1", interactions=blocks)}
    controller = _controller(bus=make_generation_bus(execute, topics=topics))
    await controller.start()
    try:
        memory_task = await controller.submit_generation(_spec(interactions=blocks))
        if ending == "user_cancelled":
            await asyncio.wait_for(started.wait(), timeout=1)
            await controller.cancel_task(memory_task.task_id)
        await controller.wait_task(memory_task.task_id)
    finally:
        await controller.stop()

    assert topics["t1"].settled_until == 2


@pytest.mark.asyncio
async def test_restore_resubmits_saved_work_and_sets_aside_unreadable_items(tmp_path):
    executed = []

    async def execute(route, spec, on_commit_started):
        executed.append(spec)
        return []

    path = tmp_path / "pending_generation.json"
    writer = _controller(bus=Mock())
    original = _spec(
        source=MemoryGenerationSource.WRITE, intent_id="intent-w", pending_alias="draft-w"
    )
    readable = writer.queue.encode_for_restart("old", original)
    unknown_version = {**readable, "schema_version": "0.9"}
    write_saved_work(path, [readable, unknown_version])

    controller = _controller(bus=make_generation_bus(execute))
    await controller.start()
    try:
        report = await controller.restore_saved(path)
        await controller.wait_all()

        assert (report.read, report.resubmitted, report.rejected) == (2, 1, 1)
        assert executed == [original]
        assert [task.task_id for task in await controller.list_tasks()] == ["active:intent-w"]
        rejected = json.loads(Path(report.rejected_file).read_text(encoding="utf-8"))["work"]
        assert rejected == [unknown_version]
    finally:
        await controller.stop()


@pytest.mark.asyncio
async def test_restore_sets_aside_unparseable_file_without_failing(tmp_path):
    path = tmp_path / "pending_generation.json"
    path.write_text("{not json", encoding="utf-8")
    controller = _controller(bus=Mock())
    await controller.start()
    try:
        report = await controller.restore_saved(path)

        assert Path(report.rejected_file).read_text(encoding="utf-8") == "{not json"
        assert await controller.list_tasks() == []
    finally:
        await controller.stop()


@pytest.mark.asyncio
async def test_settlement_saved_by_an_earlier_version_runs_with_only_its_frozen_record(tmp_path):
    """升级前关闭时保存的沉淀照常读回执行：它的话题不在新的话题池里，执行时只用冻结材料时
    本话题生成的记忆，完成时没有话题可记进度。"""
    path = tmp_path / "pending_generation.json"
    writer = _controller(bus=Mock())
    saved = _spec(
        retires_topic=True,
        request=GenerationRequest(topic_generated_memory_ids=frozenset({"frozen"})),
        interactions=(make_logical_block("question", "answer"),),
    )
    write_saved_work(path, [writer.queue.encode_for_restart("old", saved)])
    executed = []

    async def execute(route, spec, on_commit_started):
        executed.append(spec)
        return []

    topics: dict[str, TopicData] = {}
    controller = _controller(bus=make_generation_bus(execute, topics=topics))
    await controller.start()
    try:
        await controller.restore_saved(path)
        await controller.wait_all()
    finally:
        await controller.stop()

    [settlement] = executed
    assert (settlement.retires_topic, settlement.request.topic_generated_memory_ids) == (
        True,
        frozenset({"frozen"}),
    )
    assert topics == {}


@pytest.mark.asyncio
async def test_finished_tasks_survive_restart_but_work_saved_at_shutdown_does_not(tmp_path):
    """正常关闭时已结束的任务写进历史，下次启动读回后照常列出与查询；关闭时保存的工作不算已结束，
    它在下次启动后以同一任务 ID 继续执行。"""
    history = tmp_path / "memory_tasks.json"

    async def execute(route, spec, on_commit_started):
        if spec.label == "broken":
            raise RuntimeError("generation error")
        return []

    first = _controller(bus=make_generation_bus(execute))
    await first.start()
    try:
        done = await first.submit_generation(_spec(topic_id="ta", label="done"))
        broken = await first.submit_generation(_spec(topic_id="tb", label="broken"))
        await first.wait_many([done.task_id, broken.task_id])
        await first.stop_dispatch()
        await first.submit_generation(
            _spec(
                topic_id="tc",
                label="saved",
                source=MemoryGenerationSource.WRITE,
                intent_id="intent-saved",
                pending_alias="draft-saved",
            )
        )
        await first.save_unfinished(tmp_path / "pending_generation.json")
    finally:
        await first.stop()
    first.save_task_history(history, retention=timedelta(days=7))
    finished = {
        task_id: await first.get_task(task_id) for task_id in (done.task_id, broken.task_id)
    }

    second = _controller(bus=Mock())
    second.restore_task_history(history, retention=timedelta(days=7))

    assert {task.task_id: task for task in await second.list_tasks()} == finished
    assert await second.get_task(broken.task_id) == finished[broken.task_id]
    assert [finished[done.task_id].status, finished[broken.task_id].status] == [
        MemoryGenerationTaskStatus.COMPLETED,
        MemoryGenerationTaskStatus.FAILED,
    ]


def _finished_task(task_id: str, *, days_ago: float) -> MemoryGenerationTask:
    finished_at = datetime.now(UTC) - timedelta(days=days_ago)
    created = memory_task_from_spec(task_id, _spec(), created_at=finished_at - timedelta(hours=1))
    return replace(created, status=MemoryGenerationTaskStatus.COMPLETED, finished_at=finished_at)


@pytest.mark.asyncio
async def test_restored_history_keeps_recent_tasks_within_the_terminal_cap(tmp_path):
    """读回只保留结束于保留期内的最近若干条；历史计入已结束任务的上限，新任务结束时先淘汰最早的历史。"""
    history = tmp_path / "memory_tasks.json"
    write_task_history(
        history,
        [
            _finished_task("stale", days_ago=8),
            _finished_task("older", days_ago=3),
            _finished_task("old", days_ago=2),
            _finished_task("recent", days_ago=1),
        ],
    )
    controller = _controller(
        bus=make_generation_bus(),
        queue_policy=QueuePolicy(
            capacity=8, max_concurrency=1, timeout_seconds=5.0, max_attempts=1, terminal_retention=2
        ),
    )

    controller.restore_task_history(history, retention=timedelta(days=7))

    assert [task.task_id for task in await controller.list_tasks()] == ["old", "recent"]
    await controller.start()
    try:
        task = await controller.submit_generation(_spec())
        await controller.wait_task(task.task_id)

        assert [listed.task_id for listed in await controller.list_tasks()] == [
            "recent",
            task.task_id,
        ]
    finally:
        await controller.stop()
