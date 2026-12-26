"""外部会话的串行与关闭边界。"""

import asyncio

import pytest

from hivememory.core.models import ActorIdentity
from hivememory.system.services.import_bus import (
    ImportBusIngestor,
    ImportBusUnavailableError,
    InFlightTurn,
)


@pytest.mark.asyncio
async def test_shutdown_drains_active_turn_and_rejects_waiting_and_new_turns() -> None:
    """同会话的下一轮等待，其他会话可进入。关闭等当前轮退出，阻止排队与新请求进入。"""
    ingestor = ImportBusIngestor()
    actor = ActorIdentity(user_id="u1", agent_id="worker")
    first = InFlightTurn(
        source="claude-code",
        external_conversation_id="session-1",
        external_turn_id="turn-1",
        user_message="检查测试",
    )
    second = first.model_copy(update={"external_turn_id": "turn-2"})
    other = first.model_copy(update={"external_conversation_id": "session-2"})
    queued = asyncio.Event()
    closing = asyncio.Event()

    async def wait_for_same_session() -> None:
        queued.set()
        async with ingestor._serialized(second, actor):
            pytest.fail("关闭期间不应开始同会话的下一轮")

    async def shutdown() -> dict:
        closing.set()
        return await ingestor.shutdown()

    async with asyncio.timeout(3):
        async with ingestor._serialized(first, actor):
            waiting = asyncio.create_task(wait_for_same_session())
            await queued.wait()
            async with ingestor._serialized(other, actor):
                assert not waiting.done()

            draining = asyncio.create_task(shutdown())
            await closing.wait()
            assert not draining.done()
            with pytest.raises(ImportBusUnavailableError) as rejected:
                async with ingestor._serialized(other, actor):
                    pytest.fail("关闭期间不应接纳新请求")
            assert rejected.value.details["reason"] == "shutting_down"

        with pytest.raises(ImportBusUnavailableError) as interrupted:
            await waiting
        assert interrupted.value.details["reason"] == "shutting_down"
        assert await draining == {"waited_requests": 2}
