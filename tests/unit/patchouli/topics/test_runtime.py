"""话题运行时的单元测试：话题池、有界交接、调用方离开不影响已交出的操作、启动与关闭。

被测对象：``TopicRuntime``，以临时目录中的真实话题库为协作者；占住话题线程的操作以线程事件控制，等待都有
时限。目录、建库与关闭各目录的规则由文件存储的测试守护，归属与什么算访问由话题使魔的测试守护。
保护的契约：
- 话题池按最近最少使用替换；随访问写进近期话题表，重新打开后接着用，只留仍然存在的话题、至多池容量个；
  近期话题表写不进或读不回都不妨碍访问；话题库本身读不出时访问照常失败，不当作空池，恢复之后仍读回原来的池；
- 话题线程被占住时事件循环照常运行；未完成的操作（等待执行与执行中的）达到上限时立即拒绝，不排队；
  操作结束才归还名额；
- 调用方取消或离开只结束自己的等待：已交出、甚至还没开始执行的操作照常执行到底，名额在它结束后归还；
- 开启线程之后、开始接受之前，外部交接以 ``shutting_down`` 拒绝，话题库的打开照常在线程上执行；名额用尽
  与停止接受之后，话题库的关闭同样照常执行，排在已经交出的操作之后；
- 收尾先拒绝新的交接，等已接纳的确认与接收处理完结果（包括调用方已经离开的）、已交出的操作全部结束；
  没有启动过或已经收尾、关闭时，再次收尾与关闭都直接返回；
- 话题池容量非法时不能建立运行时。
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import NamedTuple

import pytest
import pytest_asyncio

from hivememory.core.errors import (
    ResourceUnavailableError,
    StorageReadError,
    StorageWriteError,
)
from hivememory.memory_library import MemoryLibrary
from hivememory.memory_library.topics import FileTopicStorage, TopicStore
from hivememory.patchouli.topics.runtime import TopicRuntime
from tests.helpers.sessions import make_interaction
from tests.helpers.topics import start_topic_runtime, stop_topic_runtime
from tests.helpers.workspace import make_identity_scope

_WORKSPACE = make_identity_scope(user_id="u1", workspace_id="ws-a").workspace_identity
_WAIT = 5.0


def _hold(started: threading.Event, release: threading.Event):
    """一个占住话题线程、直到 ``release`` 置位才结束的操作。"""

    def operation():
        started.set()
        if not release.wait(_WAIT):
            raise TimeoutError("测试没有放行占住线程的操作")
        return "held"

    return operation


class _Topics(NamedTuple):
    """话题运行时与它使用的话题库；``store`` 只在交给话题线程的操作中使用。"""

    runtime: TopicRuntime
    store: TopicStore


def _build(root, *, pool_capacity: int = 5, **options) -> _Topics:
    """``root`` 上的话题运行时，与线上的装配相同；尚未启动。"""
    store = TopicStore(FileTopicStorage(root))
    return _Topics(TopicRuntime(store=store, pool_capacity=pool_capacity, **options), store)


@asynccontextmanager
async def _running(root, **options) -> AsyncIterator[_Topics]:
    topics = _build(root, **options)
    library = MemoryLibrary(topics=topics.store)
    await start_topic_runtime(topics.runtime, library)
    try:
        yield topics
    finally:
        await stop_topic_runtime(topics.runtime, library)


@pytest_asyncio.fixture
async def topics(tmp_path):
    async with _running(tmp_path / "topics", operation_limit=2) as running:
        yield running


def _write_first_turn(store: TopicStore):
    """一个写进第一轮的操作：新话题 A 收下交互 I，交回它的位置与首次接收时间。"""

    def operation():
        store.create_topic(_WORKSPACE, "A", "")
        placed, _ = store.append(_WORKSPACE, "A", make_interaction("I"))
        return placed

    return operation


async def _create_topics(topics: _Topics, topic_ids: str) -> None:
    def operation():
        for topic_id in topic_ids:
            topics.store.create_topic(_WORKSPACE, topic_id, "")

    await topics.runtime.run(operation)


async def _visit(runtime: TopicRuntime, topic_ids: str) -> tuple[str, ...]:
    """依次访问各话题，返回之后的话题池，最久未访问的在前。"""

    def operation():
        for topic_id in topic_ids:
            runtime.visit_topic(_WORKSPACE, topic_id)
        return runtime.recent_topic_ids(_WORKSPACE)

    return await runtime.run(operation)


# ---- 话题池 ----


@pytest.mark.asyncio
async def test_a_full_pool_drops_the_topic_visited_longest_ago(tmp_path):
    async with _running(tmp_path / "topics", pool_capacity=2) as topics:
        await _create_topics(topics, "ABC")

        assert await _visit(topics.runtime, "ABA") == ("B", "A")
        assert await _visit(topics.runtime, "C") == ("A", "C")


@pytest.mark.asyncio
async def test_the_pool_is_read_back_after_reopening_keeping_only_existing_topics(tmp_path):
    async with _running(tmp_path / "topics", pool_capacity=4) as topics:
        await _create_topics(topics, "ABCD")
        visited = await _visit(topics.runtime, "ABCD")
    async with _running(tmp_path / "topics", pool_capacity=4) as topics:
        reopened = await topics.runtime.run(lambda: topics.runtime.recent_topic_ids(_WORKSPACE))
        await topics.runtime.run(
            lambda: topics.store.save_recent_topic_ids(_WORKSPACE, ("B", "C", "gone", "D"))
        )
    async with _running(tmp_path / "topics", pool_capacity=2) as topics:
        restored = await topics.runtime.run(lambda: topics.runtime.recent_topic_ids(_WORKSPACE))

    assert reopened == visited == ("A", "B", "C", "D")
    assert restored == ("C", "D")


@pytest.mark.parametrize(
    ("method", "error"),
    [("save_recent_topic_ids", StorageWriteError), ("recent_topic_ids", StorageReadError)],
    ids=["unsavable", "unreadable"],
)
@pytest.mark.asyncio
async def test_a_failing_recent_topic_table_does_not_stop_a_visit(
    topics, monkeypatch, method, error
):
    await _create_topics(topics, "AB")

    def failing(*_args):
        raise error(details={"stage": "recent_topics"})

    monkeypatch.setattr(TopicStore, method, failing)

    assert await _visit(topics.runtime, "AB") == ("A", "B")


@pytest.mark.parametrize("method", ["recent_topic_ids", "get_topics"])
@pytest.mark.asyncio
async def test_an_unreadable_library_fails_the_visit_instead_of_starting_an_empty_pool(
    tmp_path, monkeypatch, method
):
    """两步读取中任何一步失败在话题库本身时，池都没有读回：当作空池会在下一次保存时丢掉原来的顺序。"""
    async with _running(tmp_path / "topics") as topics:
        await _create_topics(topics, "ABC")
        await _visit(topics.runtime, "AB")

    def unreadable(*_args):
        raise StorageReadError(details={"stage": "recover"})

    async with _running(tmp_path / "topics") as topics:
        with monkeypatch.context() as broken:
            broken.setattr(TopicStore, method, unreadable)
            with pytest.raises(StorageReadError):
                await _visit(topics.runtime, "C")

        assert await _visit(topics.runtime, "C") == ("A", "B", "C")


# ---- 交接、启动与关闭 ----


@pytest.mark.asyncio
async def test_operations_beyond_the_limit_are_rejected_until_one_ends(topics):
    runtime = topics.runtime
    started, release = threading.Event(), threading.Event()
    first = asyncio.create_task(runtime.run(_hold(started, release)))
    second = asyncio.create_task(runtime.run(lambda: "queued"))
    await asyncio.to_thread(started.wait, _WAIT)
    progressed = asyncio.Event()
    asyncio.get_running_loop().call_soon(progressed.set)
    await asyncio.wait_for(progressed.wait(), _WAIT)
    assert not first.done()

    with pytest.raises(ResourceUnavailableError) as rejected:
        await runtime.run(lambda: "rejected")

    assert rejected.value.details == {"resource": "topic_thread", "reason": "capacity_rejected"}
    release.set()
    assert (await first, await second) == ("held", "queued")
    assert await runtime.run(lambda: "after") == "after"


@pytest.mark.asyncio
async def test_a_caller_that_leaves_does_not_cancel_its_handed_off_operation(topics):
    runtime, store = topics
    started, release = threading.Event(), threading.Event()
    holder = asyncio.create_task(runtime.run(_hold(started, release)))
    await asyncio.to_thread(started.wait, _WAIT)
    waiter = asyncio.create_task(runtime.run(_write_first_turn(store)))
    await asyncio.sleep(0)

    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    with pytest.raises(ResourceUnavailableError):
        await runtime.run(lambda: "still occupied")
    release.set()
    await holder

    assert await runtime.run(lambda: store.topic_of_interaction(_WORKSPACE, "I")) == "A"


@pytest.mark.asyncio
async def test_draining_finishes_accepted_work_and_refuses_new_handoffs(topics):
    runtime, store = topics
    started, release = threading.Event(), threading.Event()
    held = asyncio.create_task(runtime.run(_hold(started, release)))
    await asyncio.to_thread(started.wait, _WAIT)
    finished = []
    caller = asyncio.create_task(runtime.run_detached(_write_first_turn(store), finished.append))
    await asyncio.sleep(0)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller

    draining = asyncio.create_task(runtime.drain())
    await asyncio.sleep(0)
    with pytest.raises(ResourceUnavailableError) as rejected:
        await runtime.run(lambda: "too late")
    assert not draining.done()
    release.set()
    await draining

    assert rejected.value.details == {"resource": "topic_thread", "reason": "shutting_down"}
    assert await held == "held"
    kept = []
    await runtime.execute_on_thread(lambda: kept.append(store.lookup(_WORKSPACE, "I")))
    assert finished == kept


@pytest.mark.asyncio
async def test_the_thread_serves_the_library_before_and_after_operations_are_accepted(tmp_path):
    """开始接受之前只有话题库的打开能上线程；满额且停止接受之后，话题库的关闭仍能排进去。"""
    runtime = _build(tmp_path / "topics", operation_limit=1).runtime
    order: list[str] = []
    runtime.start()
    with pytest.raises(ResourceUnavailableError) as early:
        await runtime.run(lambda: order.append("early"))
    await runtime.execute_on_thread(lambda: order.append("open"))
    runtime.accept_operations()
    started, release = threading.Event(), threading.Event()
    hold = _hold(started, release)
    held = asyncio.create_task(runtime.run(lambda: order.append(hold())))
    await asyncio.to_thread(started.wait, _WAIT)

    draining = asyncio.create_task(runtime.drain())
    closing = asyncio.create_task(runtime.execute_on_thread(lambda: order.append("close")))
    # 让收尾走完不必等线程的部分；查询没有交给运行时持有的任务，收尾仍要等它结束。
    for _ in range(10):
        await asyncio.sleep(0)
    assert not draining.done()
    release.set()
    await asyncio.gather(held, draining, closing)
    runtime.close()

    assert early.value.details == {"resource": "topic_thread", "reason": "shutting_down"}
    assert order == ["open", "held", "close"]


@pytest.mark.asyncio
async def test_draining_and_closing_are_safe_before_the_start_and_when_repeated(tmp_path):
    runtime = _build(tmp_path / "topics").runtime
    threads = set(threading.enumerate())

    await runtime.drain()
    runtime.close()
    runtime.start()
    await runtime.execute_on_thread(lambda: None)
    for _ in range(2):
        await runtime.drain()
        runtime.close()

    assert set(threading.enumerate()) <= threads


def test_a_pool_without_room_is_refused_at_construction(tmp_path):
    with pytest.raises(ValueError, match="pool capacity"):
        _build(tmp_path / "topics", pool_capacity=0)
