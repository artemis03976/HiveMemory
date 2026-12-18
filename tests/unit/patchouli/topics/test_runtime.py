"""话题运行时的单元测试：按 Workspace 分区打开话题库、有界交接、调用方离开不影响已交出的操作与关闭。

被测对象：``TopicRuntime``，以临时目录中的真实话题时间线与话题状态为协作者；占住话题线程的操作以线程
事件控制，等待都有时限。
保护的契约：
- 每个 Workspace 只用由完整归属得出的自己的目录：查询与失败的确认不建目录，第一次新开时在这个目录中
  建库；不同 Workspace 互不可见；
- 首次建库失败而留下目录时，同一进程的下一次访问按已有目录打开：首条建立记录已经写成就接着用，没有写成
  就以存储读取错误报告，不再尝试建库；
- 话题线程被占住时事件循环照常运行；未完成的操作（等待执行与执行中的）达到上限时立即拒绝，不排队；
  操作结束才归还名额；
- 调用方取消或离开只结束自己的等待：已交出、甚至还没开始执行的操作照常执行到底，名额在它结束后归还；
- 关闭先拒绝新的交接，等已接纳的确认与接收处理完结果（包括调用方已经离开的）、已交出的操作全部结束，
  再关闭各话题库、释放目录，之后重新打开能核对原样重交；
- 根目录下直接留有旧版本的话题日志时启动失败，不改动这些文件；
- 列出话题库每次都重新检查根目录：已打开的库由话题状态回答，未打开的库只读首条建立记录、读完释放
  目录，没有库的 Workspace 与不像话题库的目录不计入；任一目录核对不了归属（原始记录残缺、目录名不是
  归属的摘要）时整次失败，已经打开的库照常可用，目录修好后下一次列出即可成功；列出与其他操作共用名额。
"""

from __future__ import annotations

import asyncio
import shutil
import threading

import pytest
import pytest_asyncio

from hivememory.core.errors import (
    ResourceNotFoundError,
    ResourceUnavailableError,
    StorageReadError,
    StorageWriteError,
    WorkspaceMismatchError,
)
from hivememory.memory_library.topics import TopicStore
from hivememory.memory_library.topics.records import RecordFile
from hivememory.memory_library.topics.store import RECORDS_FILE
from hivememory.patchouli.topics.runtime import TopicRuntime, workspace_directory_name
from hivememory.patchouli.topics.state import new_topic_id
from tests.helpers.sessions import make_interaction
from tests.helpers.workspace import make_identity_scope

_WORKSPACE = make_identity_scope(user_id="u1", workspace_id="ws-a").workspace_identity
_OTHER = make_identity_scope(user_id="u1", workspace_id="ws-b").workspace_identity
_THIRD = make_identity_scope(user_id="u2", workspace_id="ws-a").workspace_identity
_WAIT = 5.0


def _hold(started: threading.Event, release: threading.Event):
    """一个占住话题线程、直到 ``release`` 置位才结束的操作。"""

    def operation(_state):
        started.set()
        if not release.wait(_WAIT):
            raise TimeoutError("测试没有放行占住线程的操作")
        return "held"

    return operation


@pytest_asyncio.fixture
async def runtime(tmp_path):
    topic_runtime = TopicRuntime(tmp_path / "topics", pool_capacity=5, operation_limit=2)
    await topic_runtime.start()
    yield topic_runtime
    await topic_runtime.close()


@pytest.mark.asyncio
async def test_a_workspace_without_topics_answers_empty_and_creates_nothing(runtime, tmp_path):
    assert await runtime.run(_WORKSPACE, lambda state: state.topic_of_interaction("I")) is None
    with pytest.raises(ResourceNotFoundError):
        await runtime.run(_WORKSPACE, lambda state: state.determine("I", "A"))

    assert await runtime.list_workspaces() == ()
    assert not (tmp_path / "topics").exists()


@pytest.mark.asyncio
async def test_the_first_new_topic_builds_the_library_in_the_workspace_directory(runtime, tmp_path):
    received = await runtime.run(
        _WORKSPACE,
        lambda state: state.receive(make_interaction("I", "比较两套方案"), "NEW_TOPIC"),
    )

    root = tmp_path / "topics"
    assert [path.name for path in root.iterdir()] == [workspace_directory_name(_WORKSPACE)]
    topic_id = received.placed.topic_id
    overview = await runtime.run(_WORKSPACE, lambda state: state.get_topic(topic_id))
    assert (overview.topic.topic_summary, overview.interaction_count) == ("比较两套方案", 1)
    assert await runtime.run(_OTHER, lambda state: state.topic_of_interaction("I")) is None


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
async def test_a_failed_first_build_without_its_record_reports_a_storage_error_next(
    runtime, monkeypatch
):
    _fail_first_record_once(monkeypatch, written=False)
    with pytest.raises(StorageWriteError):
        await _receive_new(runtime, "I")

    with pytest.raises(StorageReadError) as error:
        await _receive_new(runtime, "I")

    assert error.value.details["reason"] == "first_record_incomplete"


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
    runtime = TopicRuntime(root, pool_capacity=5)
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
    reopened = TopicRuntime(root, pool_capacity=5)
    await reopened.start()
    try:
        resent = await reopened.run(
            _WORKSPACE, lambda state: state.receive(make_interaction("I"), "NEW_TOPIC")
        )
    finally:
        await reopened.close()
    assert (resent.placed, resent.appended) == (received.placed, False)


@pytest.mark.asyncio
async def test_legacy_topic_logs_under_the_root_stop_the_start(tmp_path):
    root = tmp_path / "topics"
    root.mkdir()
    legacy = root / "0f1e2d3c.jsonl"
    legacy.write_bytes(b'{"kind":"created"}\n')
    rejected = root / "9a8b7c6d.rejected-20261201.jsonl"
    rejected.write_bytes(b"broken\n")
    runtime = TopicRuntime(root, pool_capacity=5)

    with pytest.raises(StorageReadError) as error:
        await runtime.start()

    assert error.value.details["reason"] == "legacy_topic_logs"
    assert legacy.read_bytes() == b'{"kind":"created"}\n'
    assert rejected.read_bytes() == b"broken\n"
    with pytest.raises(ResourceUnavailableError):
        await runtime.run(_WORKSPACE, lambda state: "never")


async def _build_libraries(root, *workspaces) -> None:
    """用一个话题运行时为每个 Workspace 新开一个话题，随后关闭运行时、释放全部目录。"""
    builder = TopicRuntime(root, pool_capacity=5)
    await builder.start()
    try:
        for workspace in workspaces:
            await builder.run(
                workspace, lambda state: state.receive(make_interaction("I"), "NEW_TOPIC")
            )
    finally:
        await builder.close()


@pytest.mark.asyncio
async def test_libraries_built_before_a_restart_are_listed_without_being_opened(tmp_path):
    root = tmp_path / "topics"
    await _build_libraries(root, _WORKSPACE, _OTHER)
    (root / "notes").mkdir()
    runtime = TopicRuntime(root, pool_capacity=5)
    await runtime.start()
    try:
        await runtime.run(_THIRD, lambda state: state.topic_of_interaction("I"))

        listed = await runtime.list_workspaces()

        assert listed == tuple(sorted((_WORKSPACE, _OTHER), key=workspace_directory_name))
        with TopicStore.open(root / workspace_directory_name(_OTHER), _OTHER) as unlocked:
            assert len(unlocked.list_topics()) == 1
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_a_library_built_while_running_is_listed_from_its_open_state(runtime):
    await runtime.run(_WORKSPACE, lambda state: state.receive(make_interaction("I"), "NEW_TOPIC"))

    assert await runtime.list_workspaces() == (_WORKSPACE,)


@pytest.mark.asyncio
async def test_an_unreadable_directory_fails_the_listing_until_it_is_gone(runtime, tmp_path):
    await runtime.run(_WORKSPACE, lambda state: state.receive(make_interaction("I"), "NEW_TOPIC"))
    broken = tmp_path / "topics" / ("0" * 32)
    broken.mkdir()
    (broken / RECORDS_FILE).write_bytes(b'{"kind":"created"')

    with pytest.raises(StorageReadError) as error:
        await runtime.list_workspaces()
    known = await runtime.run(_WORKSPACE, lambda state: state.topic_of_interaction("I"))
    shutil.rmtree(broken)

    assert error.value.details["reason"] == "first_record_incomplete"
    assert known == new_topic_id("I")
    assert await runtime.list_workspaces() == (_WORKSPACE,)


@pytest.mark.parametrize("renamed_to", ["f" * 32, "copied-library"], ids=["digest", "plain"])
@pytest.mark.asyncio
async def test_a_library_under_another_directory_name_is_a_mismatch(tmp_path, renamed_to):
    root = tmp_path / "topics"
    await _build_libraries(root, _WORKSPACE)
    (root / workspace_directory_name(_WORKSPACE)).rename(root / renamed_to)
    runtime = TopicRuntime(root, pool_capacity=5)
    await runtime.start()
    try:
        with pytest.raises(WorkspaceMismatchError) as error:
            await runtime.list_workspaces()
    finally:
        await runtime.close()

    assert error.value.details["reason"] == "directory_name_mismatch"
