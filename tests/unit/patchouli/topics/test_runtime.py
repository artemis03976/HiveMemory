"""话题运行时的单元测试：话题池、有界交接、调用方离开不影响已交出的操作、启动与关闭。

被测对象：``TopicRuntime``，以临时目录中的真实话题库与话题库管理为协作者；占住话题线程的操作以线程事件
控制，等待都有时限。目录、建库、列出与关闭各库的规则由话题库管理的测试守护，归属与什么算访问由话题使魔
的测试守护。
保护的契约：
- 话题池按最近最少使用替换；随访问写进近期话题表，重新打开后接着用，只留仍然存在的话题、至多池容量个；
  近期话题表写不进或读不回都不妨碍访问；
- 话题线程被占住时事件循环照常运行；未完成的操作（等待执行与执行中的）达到上限时立即拒绝，不排队；
  操作结束才归还名额；
- 调用方取消或离开只结束自己的等待：已交出、甚至还没开始执行的操作照常执行到底，名额在它结束后归还；
- 关闭先拒绝新的交接，等已接纳的确认与接收处理完结果（包括调用方已经离开的）、已交出的操作全部结束，
  再关闭各话题库、释放目录，之后重新打开能核对原样重交；
- 话题库管理打不开时启动失败，话题线程退出，之后的交接一律拒绝；启动在打开途中被取消时，已经打开的库
  照样关闭，目录可以立即重新打开；
- 话题池容量非法时不能建立运行时。
"""

from __future__ import annotations

import asyncio
import functools
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest
import pytest_asyncio

from hivememory.core.errors import (
    ResourceUnavailableError,
    StorageReadError,
    StorageWriteError,
)
from hivememory.memory_library.topics import TopicStore, TopicStores
from hivememory.patchouli.topics.runtime import TopicRuntime
from tests.helpers.sessions import make_interaction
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


def _build(root, *, pool_capacity: int = 5, **options) -> TopicRuntime:
    """``root`` 上按 Workspace 分库的话题运行时，与线上的装配相同；尚未启动。"""
    return TopicRuntime(
        functools.partial(TopicStores, root), pool_capacity=pool_capacity, **options
    )


@asynccontextmanager
async def _running(root, **options) -> AsyncIterator[TopicRuntime]:
    runtime = _build(root, **options)
    await runtime.start()
    try:
        yield runtime
    finally:
        await runtime.close()


@pytest_asyncio.fixture
async def runtime(tmp_path):
    async with _running(tmp_path / "topics", operation_limit=2) as topic_runtime:
        yield topic_runtime


def _write_first_turn(runtime: TopicRuntime):
    """一个建库并写进第一轮的操作：话题 A 收下交互 I，交回它的位置与首次接收时间。"""

    def operation():
        store = runtime.stores.create(_WORKSPACE, "A", "")
        placed, _ = store.append("A", make_interaction("I"))
        return placed

    return operation


async def _create_topics(runtime: TopicRuntime, topic_ids: str) -> None:
    def operation():
        store = runtime.stores.create(_WORKSPACE, topic_ids[0], "")
        for topic_id in topic_ids[1:]:
            store.create_topic(topic_id, "")

    await runtime.run(operation)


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
    async with _running(tmp_path / "topics", pool_capacity=2) as runtime:
        await _create_topics(runtime, "ABC")

        assert await _visit(runtime, "ABA") == ("B", "A")
        assert await _visit(runtime, "C") == ("A", "C")


@pytest.mark.asyncio
async def test_the_pool_is_read_back_after_reopening_keeping_only_existing_topics(tmp_path):
    async with _running(tmp_path / "topics", pool_capacity=4) as runtime:
        await _create_topics(runtime, "ABCD")
        visited = await _visit(runtime, "ABCD")
    async with _running(tmp_path / "topics", pool_capacity=4) as runtime:
        reopened = await runtime.run(lambda: runtime.recent_topic_ids(_WORKSPACE))
        await runtime.run(
            lambda: runtime.stores.open(_WORKSPACE).save_recent_topic_ids(["B", "C", "gone", "D"])
        )
    async with _running(tmp_path / "topics", pool_capacity=2) as runtime:
        restored = await runtime.run(lambda: runtime.recent_topic_ids(_WORKSPACE))

    assert reopened == visited == ("A", "B", "C", "D")
    assert restored == ("C", "D")


@pytest.mark.parametrize(
    ("method", "error"),
    [("save_recent_topic_ids", StorageWriteError), ("recent_topic_ids", StorageReadError)],
    ids=["unsavable", "unreadable"],
)
@pytest.mark.asyncio
async def test_a_failing_recent_topic_table_does_not_stop_a_visit(
    runtime, monkeypatch, method, error
):
    await _create_topics(runtime, "AB")

    def failing(*_args):
        raise error(details={"stage": "recent_topics"})

    monkeypatch.setattr(TopicStore, method, failing)

    assert await _visit(runtime, "AB") == ("A", "B")


# ---- 交接、启动与关闭 ----


@pytest.mark.asyncio
async def test_operations_beyond_the_limit_are_rejected_until_one_ends(runtime):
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
async def test_a_caller_that_leaves_does_not_cancel_its_handed_off_operation(runtime):
    started, release = threading.Event(), threading.Event()
    holder = asyncio.create_task(runtime.run(_hold(started, release)))
    await asyncio.to_thread(started.wait, _WAIT)
    waiter = asyncio.create_task(runtime.run(_write_first_turn(runtime)))
    await asyncio.sleep(0)

    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    with pytest.raises(ResourceUnavailableError):
        await runtime.run(lambda: "still occupied")
    release.set()
    await holder

    known = await runtime.run(lambda: runtime.stores.open(_WORKSPACE).topic_of_interaction("I"))
    assert known == "A"


@pytest.mark.asyncio
async def test_closing_finishes_accepted_work_and_releases_the_libraries(tmp_path):
    root = tmp_path / "topics"
    runtime = _build(root)
    await runtime.start()
    started, release = threading.Event(), threading.Event()
    held = asyncio.create_task(runtime.run(_hold(started, release)))
    await asyncio.to_thread(started.wait, _WAIT)
    finished = []
    caller = asyncio.create_task(runtime.run_detached(_write_first_turn(runtime), finished.append))
    await asyncio.sleep(0)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller

    closing = asyncio.create_task(runtime.close())
    await asyncio.sleep(0)
    with pytest.raises(ResourceUnavailableError) as rejected:
        await runtime.run(lambda: "too late")
    assert not closing.done()
    release.set()
    await closing

    assert rejected.value.details == {"resource": "topic_thread", "reason": "shutting_down"}
    assert await held == "held"
    async with _running(root) as reopened:
        kept = await reopened.run(lambda: reopened.stores.open(_WORKSPACE).lookup("I"))
    assert finished == [kept]


@pytest.mark.asyncio
async def test_a_refused_root_stops_the_start_and_every_handoff(tmp_path):
    root = tmp_path / "topics"
    root.mkdir()
    (root / "0f1e2d3c.jsonl").write_bytes(b'{"kind":"created"}\n')
    runtime = _build(root)
    threads = set(threading.enumerate())

    with pytest.raises(StorageReadError) as error:
        await runtime.start()

    assert error.value.details["reason"] == "legacy_topic_logs"
    assert set(threading.enumerate()) <= threads
    with pytest.raises(ResourceUnavailableError):
        await runtime.run(lambda: "never")


@pytest.mark.asyncio
async def test_a_start_cancelled_while_opening_closes_what_it_opened(tmp_path):
    root = tmp_path / "topics"
    async with _running(root) as built:
        await built.run(_write_first_turn(built))
    opening, release = threading.Event(), threading.Event()

    def open_slowly() -> TopicStores:
        opening.set()
        assert release.wait(_WAIT)
        stores = TopicStores(root)
        stores.open(_WORKSPACE)
        return stores

    starting = asyncio.create_task(TopicRuntime(open_slowly, pool_capacity=5).start())
    await asyncio.to_thread(opening.wait, _WAIT)
    starting.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await starting

    stores = TopicStores(root)
    try:
        assert stores.open(_WORKSPACE).topic_of_interaction("I") == "A"
    finally:
        stores.close()


def test_a_pool_without_room_is_refused_at_construction(tmp_path):
    with pytest.raises(ValueError, match="pool capacity"):
        TopicRuntime(functools.partial(TopicStores, tmp_path / "topics"), pool_capacity=0)
