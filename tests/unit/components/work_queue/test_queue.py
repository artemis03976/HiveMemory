"""进程内工作队列：整批接纳与容量，按键保序、异键轮转，延迟、暂停与异常退出，以及关闭。"""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any

import pytest

from hivememory.components.work_queue import (
    WorkQueue,
    WorkQueueCapacityError,
    WorkQueueClosedError,
)

pytestmark = pytest.mark.asyncio


class _Clock:
    """测试控制的单调时钟。"""

    now = 0.0

    def __call__(self) -> float:
        return self.now


async def _take_item(queue: WorkQueue[str]) -> str | None:
    """领取一项并正常交还，返回领到的值；队列关闭时为 ``None``。"""
    async with queue.take() as work:
        return None if work is None else work.item


async def _started[R](coroutine: Coroutine[Any, Any, R]) -> asyncio.Task[R]:
    """启动一个领取者，让它完成首次扫描：没有可取的项时它已经在等待。"""
    task = asyncio.create_task(coroutine)
    await asyncio.sleep(0)
    return task


# ---- 接纳 ----


async def test_a_batch_beyond_the_remaining_capacity_is_rejected_whole():
    queue = WorkQueue[str](capacity=2)
    queue.submit("X1", key="X")

    with pytest.raises(WorkQueueCapacityError):
        queue.submit_many(("A1", "A2"), key="A")
    assert not queue.has_pending("A")

    queue.submit("A1", key="A")
    assert [await _take_item(queue), await _take_item(queue)] == ["X1", "A1"]
    assert not queue.has_pending("A")  # 被拒的那一批没有留下任何一项。


async def test_an_unbounded_queue_delivers_a_large_batch_in_order():
    queue = WorkQueue[str]()
    batch = tuple(f"A{n}" for n in range(1, 501))

    queue.submit_many(batch, key="A")

    assert [await _take_item(queue) for _ in batch] == list(batch)
    assert not queue.has_pending("A")


async def test_taken_delayed_and_held_items_keep_their_place():
    queue = WorkQueue[str](capacity=3, clock=_Clock())
    for key in ("D", "H", "T"):
        queue.submit(f"{key}1", key=key)
    async with queue.take() as delayed:
        delayed.retry_after(30)
    async with queue.take() as held:
        held.hold()

    async with queue.take() as taken:
        assert (delayed.item, held.item, taken.item) == ("D1", "H1", "T1")
        with pytest.raises(WorkQueueCapacityError):
            queue.submit("X1")
        assert [queue.has_pending(key) for key in ("D", "H", "T")] == [True, True, True]

    assert not queue.has_pending("T")
    queue.submit("X1")  # 正常交还的 T1 让出了位置。


async def test_an_empty_batch_is_refused():
    queue = WorkQueue[str]()

    with pytest.raises(ValueError, match="empty"):
        queue.submit_many((), key="A")
    assert not queue.has_pending("A")


# ---- 顺序 ----


async def test_one_consumer_alternates_keys_and_keeps_each_key_in_order():
    queue = WorkQueue[str]()
    queue.submit_many(("A1", "A2"), key="A")
    queue.submit("B1", key="B")

    assert [await _take_item(queue) for _ in range(3)] == ["A1", "B1", "A2"]


async def test_a_second_consumer_takes_another_key_while_the_next_item_waits_for_its_head():
    queue = WorkQueue[str]()
    queue.submit_many(("A1", "A2"), key="A")
    queue.submit("B1", key="B")

    async with queue.take() as first:
        async with queue.take() as second:
            assert (first.item, second.item) == ("A1", "B1")
        third = await _started(_take_item(queue))
        assert not third.done()  # 另一个键已经交还，同键后项仍等首项。

    assert await asyncio.wait_for(third, 1) == "A2"


async def test_items_submitted_without_a_key_do_not_wait_for_each_other():
    queue = WorkQueue[str]()
    queue.submit("W")
    queue.submit("U")

    async with asyncio.timeout(1), queue.take() as first, queue.take() as second:
        assert (first.item, second.item) == ("W", "U")


async def test_a_waiting_consumer_receives_a_later_submission():
    queue = WorkQueue[str]()
    waiting = await _started(_take_item(queue))
    assert not waiting.done()

    queue.submit("A1", key="A")

    assert await asyncio.wait_for(waiting, 1) == "A1"


async def test_a_delayed_item_is_skipped_until_due_and_then_handed_to_a_waiting_consumer():
    """延迟期间其他键照常，同键后项不越过；只推进时钟，等待的领取者到期即取得原项，尝试次数递增。"""
    clock = _Clock()
    queue = WorkQueue[str](clock=clock)
    queue.submit_many(("A1", "A2"), key="A")
    attempts = []

    async def take_and_record() -> str:
        async with queue.take() as work:
            attempts.append(work.attempt)
            return work.item

    async with queue.take() as work:
        attempts.append(work.attempt)
        work.retry_after(0.01)
    queue.submit("B1", key="B")  # 排在 A 之后。
    assert await _take_item(queue) == "B1"

    waiting = await _started(take_and_record())
    assert not waiting.done()
    clock.now = 0.01  # 不提交也不交还，只让时刻到达。
    assert await asyncio.wait_for(waiting, 1) == "A1"
    assert attempts == [1, 2]
    assert await _take_item(queue) == "A2"


async def test_a_held_key_stops_while_other_keys_go_on():
    queue = WorkQueue[str]()
    queue.submit_many(("A1", "A2"), key="A")
    queue.submit("B1", key="B")

    async with queue.take() as work:
        work.hold()
    assert await _take_item(queue) == "B1"

    waiting = await _started(_take_item(queue))
    assert not waiting.done()  # 同键后项不越过暂停的首项。
    assert queue.has_pending("A")
    queue.close()
    assert await asyncio.wait_for(waiting, 1) is None


async def test_a_consumer_cancelled_inside_a_take_holds_its_key():
    """取消从领取范围内传出，这个键停在原项，其他键照常交付。"""
    queue = WorkQueue[str]()
    queue.submit_many(("A1", "A2"), key="A")
    queue.submit("B1", key="B")
    entered = asyncio.Event()

    async def consume_forever() -> None:
        async with queue.take():
            entered.set()
            await asyncio.Event().wait()

    consumer = asyncio.create_task(consume_forever())
    await asyncio.wait_for(entered.wait(), 1)
    consumer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await consumer

    assert await _take_item(queue) == "B1"
    waiting = await _started(_take_item(queue))
    assert not waiting.done()
    queue.close()
    assert await asyncio.wait_for(waiting, 1) is None


# ---- 关闭 ----


async def test_close_refuses_submissions_and_releases_waiting_consumers():
    queue = WorkQueue[str]()
    waiting = await _started(_take_item(queue))

    queue.close()

    assert await asyncio.wait_for(waiting, 1) is None
    with pytest.raises(WorkQueueClosedError):
        queue.submit("A1")
    assert await _take_item(queue) is None


async def test_close_drops_untaken_items_and_lets_the_taken_one_leave():
    """等待、延迟与暂停的项随关闭移除；已领取的项照常交还，关闭期间要求的重试不再生效。"""
    queue = WorkQueue[str](clock=_Clock())
    queue.submit_many(("D1", "D2"), key="D")
    for key in ("H", "T", "W"):
        queue.submit(f"{key}1", key=key)
    async with queue.take() as work:
        work.retry_after(30)
    async with queue.take() as work:
        work.hold()

    async with queue.take() as taken:
        assert taken.item == "T1"
        queue.close()
        assert [queue.has_pending(key) for key in ("D", "H", "W", "T")] == [
            False,
            False,
            False,
            True,
        ]
        taken.retry_after(0)

    assert not queue.has_pending("T")
    assert await _take_item(queue) is None
