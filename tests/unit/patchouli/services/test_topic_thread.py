"""话题线程的单元测试：按 Workspace 打开话题库、有界交接、调用方离开不影响已交出的操作与关闭。

被测对象：``TopicThread`` 与它在线程上持有的 ``WorkspaceTopics``，以临时目录中的真实话题时间线为
协作者；占住线程的操作以线程事件控制，等待都有时限。
保护的契约：
- 还没有建立过话题的 Workspace 按空回答，不建目录；第一次新开时随首条建立记录建库，这次算新建了话题；
  没有库时确认已有话题报告话题不存在；不同 Workspace 各用自己的目录，互不可见；
- 未完成的操作（等待执行与执行中的）达到上限时立即拒绝，不排队；操作结束才归还名额；
- 调用方取消或离开只结束自己的等待：已交出、甚至还没开始执行的操作照常执行到底，名额在它结束后归还；
- 关闭先拒绝新的交接，等已交出的操作全部结束，再关闭各话题库、释放目录；
- 根目录下直接留有旧版本的话题日志时启动失败，不改动这些文件。
"""

from __future__ import annotations

import asyncio
import threading

import pytest
import pytest_asyncio

from hivememory.core.errors import ResourceNotFoundError, ResourceUnavailableError, StorageReadError
from hivememory.memory_library.topics import TopicStore
from hivememory.patchouli.services.topic_thread import TopicThread, workspace_directory_name
from tests.helpers.sessions import make_interaction
from tests.helpers.workspace import make_identity_scope

_WORKSPACE = make_identity_scope(user_id="u1", workspace_id="ws-a").workspace_identity
_OTHER = make_identity_scope(user_id="u1", workspace_id="ws-b").workspace_identity
_WAIT = 5.0


def _hold(started: threading.Event, release: threading.Event):
    """一个占住话题线程、直到 ``release`` 置位才结束的操作。"""

    def operation(_topics):
        started.set()
        if not release.wait(_WAIT):
            raise TimeoutError("测试没有放行占住线程的操作")
        return "held"

    return operation


@pytest_asyncio.fixture
async def thread(tmp_path):
    topic_thread = TopicThread(tmp_path / "topics", pool_capacity=5, operation_limit=2)
    await topic_thread.start()
    yield topic_thread
    await topic_thread.close()


@pytest.mark.asyncio
async def test_a_workspace_without_topics_answers_empty_and_creates_nothing(thread, tmp_path):
    assert await thread.run(_WORKSPACE, lambda topics: topics.topic_of_interaction("I")) is None
    assert await thread.run(_WORKSPACE, lambda topics: topics.recent_topic_ids()) == ()
    assert await thread.run(_WORKSPACE, lambda topics: topics.get_topic("A")) is None
    with pytest.raises(ResourceNotFoundError):
        await thread.run(_WORKSPACE, lambda topics: topics.determine("I", "A"))

    assert not (tmp_path / "topics").exists()


@pytest.mark.asyncio
async def test_the_first_new_topic_creates_the_library_and_counts_as_created(thread, tmp_path):
    received = await thread.run(
        _WORKSPACE,
        lambda topics: topics.receive(make_interaction("I", "比较两套方案"), "NEW_TOPIC"),
    )
    again = await thread.run(
        _WORKSPACE, lambda topics: topics.receive(make_interaction("I", "比较两套方案"), "A")
    )

    assert (received.appended, received.topic_created) == (True, True)
    assert (again.appended, again.topic_created) == (False, False)
    assert again.placed == received.placed
    assert (tmp_path / "topics" / workspace_directory_name(_WORKSPACE)).is_dir()
    topic_id = received.placed.topic_id
    overview = await thread.run(_WORKSPACE, lambda topics: topics.get_topic(topic_id))
    assert (overview.topic.topic_summary, overview.interaction_count) == ("比较两套方案", 1)
    assert await thread.run(_OTHER, lambda topics: topics.topic_of_interaction("I")) is None


@pytest.mark.asyncio
async def test_operations_beyond_the_limit_are_rejected_until_one_ends(thread):
    started, release = threading.Event(), threading.Event()
    first = asyncio.create_task(thread.run(_WORKSPACE, _hold(started, release)))
    second = asyncio.create_task(thread.run(_WORKSPACE, lambda topics: "queued"))
    await asyncio.to_thread(started.wait, _WAIT)

    with pytest.raises(ResourceUnavailableError) as rejected:
        await thread.run(_WORKSPACE, lambda topics: "rejected")

    assert rejected.value.details == {"resource": "topic_thread", "reason": "capacity_rejected"}
    release.set()
    assert (await first, await second) == ("held", "queued")
    assert await thread.run(_WORKSPACE, lambda topics: "after") == "after"


@pytest.mark.asyncio
async def test_a_caller_that_leaves_does_not_cancel_its_handed_off_operation(thread):
    started, release = threading.Event(), threading.Event()
    holder = asyncio.create_task(thread.run(_WORKSPACE, _hold(started, release)))
    await asyncio.to_thread(started.wait, _WAIT)
    waiter = asyncio.create_task(
        thread.run(_WORKSPACE, lambda topics: topics.receive(make_interaction("I"), "NEW_TOPIC"))
    )
    await asyncio.sleep(0)

    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    with pytest.raises(ResourceUnavailableError):
        await thread.run(_WORKSPACE, lambda topics: "still occupied")
    release.set()
    await holder

    known = await thread.run(_WORKSPACE, lambda topics: topics.topic_of_interaction("I"))
    assert known is not None


@pytest.mark.asyncio
async def test_closing_waits_for_handed_off_operations_and_releases_the_libraries(tmp_path):
    thread = TopicThread(tmp_path / "topics", pool_capacity=5)
    await thread.start()
    await thread.run(_WORKSPACE, lambda topics: topics.receive(make_interaction("I"), "NEW_TOPIC"))
    started, release = threading.Event(), threading.Event()
    held = asyncio.create_task(thread.run(_WORKSPACE, _hold(started, release)))
    await asyncio.to_thread(started.wait, _WAIT)

    closing = asyncio.create_task(thread.close())
    await asyncio.sleep(0)
    with pytest.raises(ResourceUnavailableError) as rejected:
        await thread.run(_WORKSPACE, lambda topics: "too late")
    assert not closing.done()
    release.set()
    await closing

    assert rejected.value.details == {"resource": "topic_thread", "reason": "shutting_down"}
    assert await held == "held"
    directory = tmp_path / "topics" / workspace_directory_name(_WORKSPACE)
    with TopicStore.open(directory, _WORKSPACE) as reopened:
        assert reopened.topic_of_interaction("I") is not None


@pytest.mark.asyncio
async def test_legacy_topic_logs_under_the_root_stop_the_start(tmp_path):
    root = tmp_path / "topics"
    root.mkdir()
    legacy = root / "0f1e2d3c.jsonl"
    legacy.write_bytes(b'{"kind":"created"}\n')
    rejected = root / "9a8b7c6d.rejected-20261201.jsonl"
    rejected.write_bytes(b"broken\n")
    thread = TopicThread(root, pool_capacity=5)

    with pytest.raises(StorageReadError) as error:
        await thread.start()

    assert error.value.details["reason"] == "legacy_topic_logs"
    assert legacy.read_bytes() == b'{"kind":"created"}\n'
    assert rejected.read_bytes() == b"broken\n"
    with pytest.raises(ResourceUnavailableError):
        await thread.run(_WORKSPACE, lambda topics: "never")
