"""TopicFamiliar 的单元测试：接收一轮交互、为一轮确认话题、交互归属、话题池列表与选中话题的背景。

被测对象：话题使魔，以真实的话题运行时（含话题命名）与临时目录中的话题时间线为协作者；占住话题线程的
操作以线程事件控制，原始记录的读取量在文件读取的边界计数，命名模型以计数替身代替。
保护的契约：
- 首次收下一轮时新增并建立话题，发布一次建题事件并命名一次；原样重交返回原话题、不再新增，即使给了
  不同的目标；同一标识的内容不同时报告冲突，保留首次的记录；一轮只写进给出的 Workspace；
- 调用方在操作写成之前离开，操作照常写完，建题事件与命名照常发出，重发核对为重交；
- 为一轮确认话题时，已有话题换出之后仍可确认；新开以这一轮的用户消息作初始请求并发出建题事件；同一轮
  再次确认沿用第一次的话题，确认之后、写成之前也能查到这一轮的归属；
- 列表只给话题池中的话题，默认最近访问的在前、略去空话题；每项的轮数、模型与末轮节选取自时间线，记忆
  加工提供的几项为空；读取量只与池中话题有关，不随历史增长；
- 选中话题的背景按时间线顺序给出最近至多若干轮；空话题或上限为零时不读正文；读取不改变话题池。
"""

from __future__ import annotations

import asyncio
import threading

import pytest
import pytest_asyncio

from hivememory.components.events.bus import RecordingRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.core.errors import TopicConflictError
from hivememory.core.models import TurnEvent
from hivememory.memory_library.topics.records import RecordFile
from hivememory.patchouli.services.topics import TopicFamiliar
from hivememory.patchouli.topics.runtime import TopicRuntime
from tests.helpers.sessions import make_interaction
from tests.helpers.workspace import make_workspace_identity

_WAIT = 5.0
_WORKSPACE = make_workspace_identity(owner_user_id="u1", workspace_id="main_workspace")


class _CountingWriter:
    def __init__(self) -> None:
        self.calls = 0
        self.called = asyncio.Event()

    async def write_name(self, _turns):
        self.calls += 1
        self.called.set()
        return "标题", "摘要"


def _open(root, *, sink=None, writer=None) -> tuple[TopicRuntime, TopicFamiliar]:
    events = RuntimeEventPublisher(sink) if sink is not None else None
    runtime = TopicRuntime(root, pool_capacity=3, topic_writer=writer, runtime_events=events)
    return runtime, TopicFamiliar(runtime=runtime, runtime_events=events)


@pytest_asyncio.fixture
async def start_topics(tmp_path):
    """开启 ``tmp_path / "topics"`` 上的话题运行时与话题使魔；测试结束时关闭运行时。"""
    opened: list[TopicRuntime] = []

    async def start(*, sink=None, writer=None) -> tuple[TopicRuntime, TopicFamiliar]:
        runtime, familiar = _open(tmp_path / "topics", sink=sink, writer=writer)
        await runtime.start()
        opened.append(runtime)
        return runtime, familiar

    yield start
    for runtime in opened:
        await runtime.close()


async def _receive(familiar: TopicFamiliar, interaction, target="NEW_TOPIC", workspace=_WORKSPACE):
    return await familiar.receive_interaction(interaction, target, belong_to=workspace)


def _created(sink: RecordingRuntimeEventSink) -> list:
    return [event for event in sink.events if event.event_type == "topic.created"]


def _hold(started: threading.Event, release: threading.Event):
    def operation(_state):
        started.set()
        if not release.wait(_WAIT):
            raise TimeoutError("测试没有放行占住线程的操作")

    return operation


# ---- 接收一轮交互 ----


@pytest.mark.asyncio
async def test_the_first_receipt_creates_and_names_the_topic_and_a_resend_adds_nothing(
    start_topics,
):
    sink, writer = RecordingRuntimeEventSink(), _CountingWriter()
    runtime, familiar = await start_topics(sink=sink, writer=writer)

    first = await _receive(familiar, make_interaction("I", "比较两套方案"))
    await asyncio.wait_for(writer.called.wait(), _WAIT)
    again = await _receive(familiar, make_interaction("I", "比较两套方案"), target="other")

    assert (first.appended, first.new_topic) == (True, True)
    assert (again.topic_id, again.appended, again.new_topic) == (first.topic_id, False, False)
    created = _created(sink)
    assert [(e.topic_id, e.data) for e in created] == [
        (first.topic_id, {"created_by": "interaction"})
    ]
    assert writer.calls == 1


@pytest.mark.asyncio
async def test_changed_content_under_the_same_id_conflicts_and_keeps_the_first(start_topics):
    runtime, familiar = await start_topics()
    first = await _receive(familiar, make_interaction("I", "原话"))

    with pytest.raises(TopicConflictError) as conflict:
        await _receive(familiar, make_interaction("I", "改过的话"))

    assert conflict.value.details["reason"] == "interaction_differs"
    stored = await runtime.run(_WORKSPACE, lambda state: state.read(first.topic_id, 1, 1))
    assert stored[0].interaction == make_interaction("I", "原话")


@pytest.mark.asyncio
async def test_a_turn_lands_only_in_the_workspace_it_was_given(start_topics):
    runtime, familiar = await start_topics()
    other = make_workspace_identity(owner_user_id="u1", workspace_id="other_workspace")

    await _receive(familiar, make_interaction("I"))

    assert await familiar.topic_of_interaction("I", belong_to=_WORKSPACE) is not None
    assert await familiar.topic_of_interaction("I", belong_to=other) is None


@pytest.mark.asyncio
async def test_a_caller_that_leaves_still_gets_the_topic_announced_and_named(start_topics):
    sink, writer = RecordingRuntimeEventSink(), _CountingWriter()
    runtime, familiar = await start_topics(sink=sink, writer=writer)
    started, release = threading.Event(), threading.Event()
    held = asyncio.create_task(runtime.run(_WORKSPACE, _hold(started, release)))
    await asyncio.to_thread(started.wait, _WAIT)

    caller = asyncio.create_task(_receive(familiar, make_interaction("I", "比较两套方案")))
    await asyncio.sleep(0)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    release.set()
    await held
    await asyncio.wait_for(writer.called.wait(), _WAIT)
    resent = await _receive(familiar, make_interaction("I", "比较两套方案"))

    assert [e.topic_id for e in _created(sink)] == [resent.topic_id]
    assert (resent.appended, writer.calls) == (False, 1)


# ---- 为一轮确认话题 ----


@pytest.mark.asyncio
async def test_preparing_a_turn_confirms_once_and_can_reach_a_swapped_out_topic(start_topics):
    sink = RecordingRuntimeEventSink()
    runtime, familiar = await start_topics(sink=sink)
    a = await familiar.prepare_topic("IA", "NEW_TOPIC", "评测 A", _WORKSPACE)
    for n in range(3):
        await familiar.prepare_topic(f"other-{n}", "NEW_TOPIC", f"其他 {n}", _WORKSPACE)
    swapped_pool = await runtime.run(_WORKSPACE, lambda state: state.recent_topic_ids())

    continued = await familiar.prepare_topic("I13", a, "接着做", _WORKSPACE)
    again = await familiar.prepare_topic("I13", "NEW_TOPIC", "", _WORKSPACE)

    assert a not in swapped_pool
    assert continued == again == a
    assert await familiar.topic_of_interaction("I13", belong_to=_WORKSPACE) == a
    overview = await runtime.run(_WORKSPACE, lambda state: state.get_topic(a))
    assert overview.topic.topic_summary == "评测 A"
    created = _created(sink)
    assert len(created) == 4
    assert all(e.data == {"created_by": "prepare"} for e in created)


# ---- 话题池列表与选中话题的背景 ----


@pytest.mark.asyncio
async def test_the_pool_list_shows_recent_topics_from_the_timeline(start_topics):
    runtime, familiar = await start_topics()
    old = (
        await _receive(familiar, make_interaction("I1", "第一件事", model_used="glm-5"))
    ).topic_id
    empty = await familiar.prepare_topic("I2", "NEW_TOPIC", "空", _WORKSPACE)
    wake = make_interaction(
        "I3",
        turn_events=(TurnEvent(kind="assistant_message", sequence=0, content="后台唤醒的回复"),),
    )
    recent = (await _receive(familiar, wake)).topic_id

    listed = await familiar.list_active_topics(belong_to=_WORKSPACE)
    managed = await familiar.list_active_topics(belong_to=_WORKSPACE, include_empty=True)
    oldest_first = await familiar.list_active_topics(belong_to=_WORKSPACE, sort_by_recency=False)

    assert [s.topic_id for s in listed] == [recent, old]
    assert [s.topic_id for s in managed] == [recent, empty, old]
    assert [s.topic_id for s in oldest_first] == [old, recent]
    first = listed[1]
    assert (first.block_count, first.model_used, first.last_turn_excerpt.user) == (
        1,
        "glm-5",
        "第一件事",
    )
    assert (listed[0].last_turn_excerpt.user, listed[0].last_turn_excerpt.assistant) == (
        "",
        "后台唤醒的回复",
    )
    assert (first.total_tokens, first.progress_record, first.unrecorded_turn_count) == (
        None,
        None,
        None,
    )
    assert first.has_unsettled_interactions is None


@pytest.mark.asyncio
async def test_listing_reads_the_same_bytes_however_long_the_history(tmp_path, monkeypatch):
    read: list[int] = []
    original = RecordFile.read_at

    def counting(self, offset, length):
        data = original(self, offset, length)
        read.append(len(data))
        return data

    async def measure(directory, unrelated: int) -> int:
        runtime, familiar = _open(directory)
        await runtime.start()
        try:
            for n in range(unrelated):
                await _receive(familiar, make_interaction(f"old-{n}", "旧的讨论" * 200))
            for n in range(3):
                await _receive(familiar, make_interaction(f"recent-{n}", "眼下的事"))
            monkeypatch.setattr(RecordFile, "read_at", counting)
            read.clear()
            await familiar.list_active_topics(belong_to=_WORKSPACE)
            monkeypatch.setattr(RecordFile, "read_at", original)
            return sum(read)
        finally:
            await runtime.close()

    small = await measure(tmp_path / "small", 0)
    large = await measure(tmp_path / "large", 40)

    # 两份历史只差在 40 轮无关的长讨论（每轮数千字节）；列表读取量只随记录中的时间戳位数略有出入。
    assert abs(large - small) <= 100


@pytest.mark.asyncio
async def test_the_routed_topic_gives_its_recent_turns_without_touching_the_pool(start_topics):
    runtime, familiar = await start_topics()
    topic_id = (await _receive(familiar, make_interaction("I1", "第一轮"))).topic_id
    for n in (2, 3, 4):
        await _receive(familiar, make_interaction(f"I{n}", f"第{n}轮"), topic_id)
    empty = await familiar.prepare_topic("E", "NEW_TOPIC", "", _WORKSPACE)
    pool = await runtime.run(_WORKSPACE, lambda state: state.recent_topic_ids())

    async def recent(target: str, limit: int):
        return await familiar.get_recent_interactions(
            target, belong_to=_WORKSPACE, recent_limit=limit
        )

    two, nothing, blank, missing = (
        await recent(topic_id, 2),
        await recent(topic_id, 0),
        await recent(empty, 2),
        await recent("gone", 2),
    )

    assert [p.position for p in two.interactions] == [3, 4]
    assert two.topic.topic_id == topic_id
    assert (nothing.interactions, blank.interactions, missing) == ((), (), None)
    assert await runtime.run(_WORKSPACE, lambda state: state.recent_topic_ids()) == pool
