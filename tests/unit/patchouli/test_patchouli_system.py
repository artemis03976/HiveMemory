import asyncio
from unittest.mock import AsyncMock, MagicMock, call

import pytest

from hivememory.patchouli.system import PatchouliSystem


def _system_with_mocked_runtime() -> PatchouliSystem:
    system = PatchouliSystem.__new__(PatchouliSystem)
    system.runtime = MagicMock()
    system.runtime.ensure_storage_ready = AsyncMock()
    system.runtime.restore_topic_pool = AsyncMock()
    system.runtime.start_memory_generation_queue = AsyncMock()
    system.runtime.resettle_retired_topics = AsyncMock()
    system.runtime.restore_saved_generation = AsyncMock()
    system.runtime.memory_library.mid_term.reconcile_quietly = AsyncMock()
    system.runtime.close_storage = AsyncMock()
    system.runtime.local_routes_registered = False
    system.runtime.mount_local_routes = MagicMock()
    system._service = MagicMock()
    system._bridge = MagicMock()
    system._interaction_submission_queue = MagicMock()
    system._interaction_submission_queue.start = AsyncMock()
    system._scheduler = None
    system._maintenance_registered = False
    system._index_reconcile_task = None
    return system


@pytest.mark.asyncio
async def test_start_ensures_storage_ready_before_mounting_routes():
    system = _system_with_mocked_runtime()

    await system.start()

    system.runtime.ensure_storage_ready.assert_awaited_once()
    system.runtime.mount_local_routes.assert_called_once_with(system.service)
    system._bridge.mount.assert_called_once()
    system._interaction_submission_queue.start.assert_awaited_once()
    system.runtime.start_memory_generation_queue.assert_awaited_once()
    system.runtime.restore_saved_generation.assert_awaited_once()


@pytest.mark.asyncio
async def test_start_restores_topic_pool_before_interactions_and_resettles_after_queue_starts():
    """话题池先于公开路由与交互提交读回，交互与 Gateway 看到的是上次运行留下的话题池；退役
    话题没有完成的最后一次沉淀要等生成队列启动后才能重新发起。"""
    system = _system_with_mocked_runtime()
    steps = MagicMock()
    steps.attach_mock(system.runtime.restore_topic_pool, "restore_topic_pool")
    steps.attach_mock(system._bridge.mount, "mount_public_routes")
    steps.attach_mock(system._interaction_submission_queue.start, "start_interactions")
    steps.attach_mock(system.runtime.restore_task_history, "restore_task_history")
    steps.attach_mock(system.runtime.start_memory_generation_queue, "start_generation")
    steps.attach_mock(system.runtime.resettle_retired_topics, "resettle_retired_topics")
    steps.attach_mock(system.runtime.restore_saved_generation, "restore_saved_generation")

    await system.start()

    assert steps.mock_calls == [
        call.restore_topic_pool(),
        call.mount_public_routes(),
        call.start_interactions(),
        call.restore_task_history(),
        call.start_generation(),
        call.resettle_retired_topics(),
        call.restore_saved_generation(),
    ]


@pytest.mark.asyncio
async def test_stop_closes_topic_maintenance_before_draining_interactions():
    """停止时先关闭感知的维护（取消进行中的写进展记录与命名），再排空交互提交队列：排空期间写进
    话题的交互不再开始新的维护。"""
    system = _system_with_mocked_runtime()
    for name in (
        "shutdown_drain",
        "stop_memory_generation_queue",
        "stop_inference_workers",
    ):
        setattr(system.runtime, name, AsyncMock())
    system.runtime.perception_familiar.close_maintenance = AsyncMock()
    system._interaction_submission_queue.drain_all = AsyncMock()
    system._interaction_submission_queue.stop = AsyncMock()
    steps = MagicMock()
    steps.attach_mock(system.runtime.perception_familiar.close_maintenance, "close_maintenance")
    steps.attach_mock(system._interaction_submission_queue.drain_all, "drain_interactions")

    await system.stop()

    assert steps.mock_calls == [call.close_maintenance(), call.drain_interactions(timeout=None)]


def _stoppable(system: PatchouliSystem) -> PatchouliSystem:
    for name in ("shutdown_drain", "stop_memory_generation_queue", "stop_inference_workers"):
        setattr(system.runtime, name, AsyncMock())
    system.runtime.perception_familiar.close_maintenance = AsyncMock()
    system._interaction_submission_queue.drain_all = AsyncMock()
    system._interaction_submission_queue.stop = AsyncMock()
    return system


@pytest.mark.asyncio
async def test_start_does_not_wait_for_index_reconcile_and_stop_cancels_it():
    """向量索引的对账与记忆条数成正比，在后台执行：启动不等它，停止时取消它。"""
    system = _stoppable(_system_with_mocked_runtime())
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def reconcile_forever():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    system.runtime.memory_library.mid_term.reconcile_quietly = reconcile_forever

    await system.start()
    await asyncio.wait_for(started.wait(), timeout=1)
    await system.stop()

    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_stop_closes_record_store_after_generation_queue_stops():
    """生成队列排空期间仍在写记录系统：数据库在队列停止之后才关闭。"""
    system = _stoppable(_system_with_mocked_runtime())
    steps = MagicMock()
    steps.attach_mock(system.runtime.stop_memory_generation_queue, "stop_generation")
    steps.attach_mock(system.runtime.close_storage, "close_storage")

    await system.stop()

    assert steps.mock_calls == [call.stop_generation(), call.close_storage()]
