"""话题运行时的单元测试：有界交接、调用方离开不影响已交出的操作、启动与关闭。

被测对象：``TopicRuntime``，以临时目录中的真实话题库、话题库管理与话题状态为协作者；占住话题线程的
操作以线程事件控制，等待都有时限。目录、建库、列出与关闭各库的规则由话题库管理的测试守护。
保护的契约：
- 一个 Workspace 的话题状态还没有库时向话题库管理要库：首次建库失败、首条建立记录已经写成之后，同一轮
  重交接着用已有的库，不再建库；
- 话题线程被占住时事件循环照常运行；未完成的操作（等待执行与执行中的）达到上限时立即拒绝，不排队；
  操作结束才归还名额；
- 调用方取消或离开只结束自己的等待：已交出、甚至还没开始执行的操作照常执行到底，名额在它结束后归还；
- 关闭先拒绝新的交接，等已接纳的确认与接收处理完结果（包括调用方已经离开的）、已交出的操作全部结束，
  再关闭各话题库、释放目录，之后重新打开能核对原样重交；
- 列出话题库与其他操作共用名额；
- 话题库管理打不开时启动失败，话题线程退出，之后的交接一律拒绝；启动在打开途中被取消时，已经打开的库
  照样关闭，目录可以立即重新打开；
- 话题池容量非法时不能建立运行时。
"""

from __future__ import annotations

import asyncio
import functools
import threading

import pytest
import pytest_asyncio

from hivememory.core.errors import (
    ResourceUnavailableError,
    StorageReadError,
    StorageWriteError,
)
from hivememory.memory_library.topics import TopicStores
from hivememory.memory_library.topics.records import RecordFile
from hivememory.patchouli.topics.runtime import TopicRuntime
from hivememory.patchouli.topics.state import new_topic_id
from tests.helpers.sessions import make_interaction
from tests.helpers.workspace import make_identity_scope

_WORKSPACE = make_identity_scope(user_id="u1", workspace_id="ws-a").workspace_identity
_WAIT = 5.0


def _hold(started: threading.Event, release: threading.Event):
    """一个占住话题线程、直到 ``release`` 置位才结束的操作。"""

    def operation(_state):
        started.set()
        if not release.wait(_WAIT):
            raise TimeoutError("测试没有放行占住线程的操作")
        return "held"

    return operation


def _build(root, **options) -> TopicRuntime:
    """``root`` 上按 Workspace 分库的话题运行时，与线上的装配相同；尚未启动。"""
    return TopicRuntime(functools.partial(TopicStores, root), pool_capacity=5, **options)


@pytest_asyncio.fixture
async def runtime(tmp_path):
    topic_runtime = _build(tmp_path / "topics", operation_limit=2)
    await topic_runtime.start()
    yield topic_runtime
    await topic_runtime.close()


def _fail_first_record_once(monkeypatch, *, written: bool) -> None:
    """让首条建立记录失败一次：``written`` 时已经写下、同步落盘时失败，否则写到一半失败、没有写成。"""
    method = "sync" if written else "append"
    original = getattr(RecordFile, method)
    failed: list[bool] = []

    def failing_once(self, *args):
        if not failed:
            failed.append(True)
            if written:
                original(self, *args)
            raise OSError("injected")
        return original(self, *args)

    monkeypatch.setattr(RecordFile, method, failing_once)


async def _receive_new(runtime: TopicRuntime, interaction_id: str):
    return await runtime.run(
        _WORKSPACE, lambda state: state.receive(make_interaction(interaction_id), "NEW_TOPIC")
    )


@pytest.mark.asyncio
async def test_a_failed_first_build_with_its_record_written_is_used_on_the_next_access(
    runtime, monkeypatch
):
    _fail_first_record_once(monkeypatch, written=True)
    with pytest.raises(StorageWriteError):
        await _receive_new(runtime, "I")

    retried = await _receive_new(runtime, "I")

    placed = retried.placed
    assert (placed.topic_id, placed.position, retried.appended) == (new_topic_id("I"), 1, True)
    topics = await runtime.run(_WORKSPACE, lambda state: state.store.list_topics())
    assert [overview.topic.topic_id for overview in topics] == [new_topic_id("I")]


@pytest.mark.asyncio
async def test_operations_beyond_the_limit_are_rejected_until_one_ends(runtime):
    started, release = threading.Event(), threading.Event()
    first = asyncio.create_task(runtime.run(_WORKSPACE, _hold(started, release)))
    second = asyncio.create_task(runtime.run(_WORKSPACE, lambda state: "queued"))
    await asyncio.to_thread(started.wait, _WAIT)
    progressed = asyncio.Event()
    asyncio.get_running_loop().call_soon(progressed.set)
    await asyncio.wait_for(progressed.wait(), _WAIT)
    assert not first.done()

    with pytest.raises(ResourceUnavailableError) as rejected:
        await runtime.run(_WORKSPACE, lambda state: "rejected")

    assert rejected.value.details == {"resource": "topic_thread", "reason": "capacity_rejected"}
    with pytest.raises(ResourceUnavailableError):
        await runtime.list_workspaces()
    release.set()
    assert (await first, await second) == ("held", "queued")
    assert await runtime.run(_WORKSPACE, lambda state: "after") == "after"


@pytest.mark.asyncio
async def test_a_caller_that_leaves_does_not_cancel_its_handed_off_operation(runtime):
    started, release = threading.Event(), threading.Event()
    holder = asyncio.create_task(runtime.run(_WORKSPACE, _hold(started, release)))
    await asyncio.to_thread(started.wait, _WAIT)
    waiter = asyncio.create_task(
        runtime.run(_WORKSPACE, lambda state: state.receive(make_interaction("I"), "NEW_TOPIC"))
    )
    await asyncio.sleep(0)

    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    with pytest.raises(ResourceUnavailableError):
        await runtime.run(_WORKSPACE, lambda state: "still occupied")
    release.set()
    await holder

    known = await runtime.run(_WORKSPACE, lambda state: state.topic_of_interaction("I"))
    assert known is not None


@pytest.mark.asyncio
async def test_closing_finishes_accepted_work_and_releases_the_libraries(tmp_path):
    root = tmp_path / "topics"
    runtime = _build(root)
    await runtime.start()
    started, release = threading.Event(), threading.Event()
    held = asyncio.create_task(runtime.run(_WORKSPACE, _hold(started, release)))
    await asyncio.to_thread(started.wait, _WAIT)
    finished = []
    caller = asyncio.create_task(
        runtime.run_detached(
            _WORKSPACE,
            lambda state: state.receive(make_interaction("I"), "NEW_TOPIC"),
            finished.append,
        )
    )
    await asyncio.sleep(0)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller

    closing = asyncio.create_task(runtime.close())
    await asyncio.sleep(0)
    with pytest.raises(ResourceUnavailableError) as rejected:
        await runtime.run(_WORKSPACE, lambda state: "too late")
    assert not closing.done()
    release.set()
    await closing

    assert rejected.value.details == {"resource": "topic_thread", "reason": "shutting_down"}
    assert await held == "held"
    [received] = finished
    assert received.appended
    reopened = _build(root)
    await reopened.start()
    try:
        resent = await reopened.run(
            _WORKSPACE, lambda state: state.receive(make_interaction("I"), "NEW_TOPIC")
        )
    finally:
        await reopened.close()
    assert (resent.placed, resent.appended) == (received.placed, False)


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
        await runtime.run(_WORKSPACE, lambda state: "never")


@pytest.mark.asyncio
async def test_a_start_cancelled_while_opening_closes_what_it_opened(tmp_path):
    root = tmp_path / "topics"
    built = _build(root)
    await built.start()
    await _receive_new(built, "I")
    await built.close()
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
        assert stores.open(_WORKSPACE).topic_of_interaction("I") == new_topic_id("I")
    finally:
        stores.close()


def test_a_pool_without_room_is_refused_at_construction(tmp_path):
    with pytest.raises(ValueError, match="pool capacity"):
        TopicRuntime(functools.partial(TopicStores, tmp_path / "topics"), pool_capacity=0)
