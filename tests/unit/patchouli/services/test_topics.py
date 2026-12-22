"""TopicFamiliar 的单元测试：接收一轮交互、为一轮确认话题、交互归属、按范围查概况与按位置读原文。

被测对象：话题使魔，以真实的话题运行时（含话题命名）与临时目录中的话题时间线为协作者；占住话题线程的
操作以线程事件控制，命名模型以计数替身代替。
保护的契约：
- 首次收下一轮时新增并建立话题，发布一次建题事件并命名一次；原样重交返回原话题、不再新增，即使给了
  不同的目标；同一标识的内容不同时报告冲突，保留首次的记录；一轮只写进给出的 Workspace；
- 调用方在操作写成之前离开，操作照常写完，建题事件与命名照常发出，重发核对为重交；
- 为一轮确认话题时，已有话题换出之后仍可确认；新开以这一轮的用户消息作初始请求并发出建题事件；同一轮
  再次确认沿用第一次的话题，确认之后、写成之前也能查到这一轮的归属；
- 池内概况只给话题池中的话题，最近访问的在前，含空话题；按标识查概况池外也可查，不存在时为空；
  全部概况按建立顺序给出，增量从游标接续，两者都带同一次读取的末端；查询与回读都不改变话题池；
- 范围的参数必须与范围相符：按标识查必须给出标识，标识与起点不能用在别的范围；
- 回读按段的顺序给出各段整轮原文，计量视图按同样的段给出各轮的位置与首次接收时间；没有段、一段越界
  或话题不存在时整批失败，两种视图相同。
"""

from __future__ import annotations

import asyncio
import functools
import threading

import pytest
import pytest_asyncio

from hivememory.components.events.bus import RecordingRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.core.errors import ResourceNotFoundError, TopicConflictError
from hivememory.memory_library.topics import TopicStores
from hivememory.patchouli.services.topics import TopicFamiliar
from hivememory.patchouli.topics.runtime import TopicRuntime
from hivememory.patchouli.topics.state import new_topic_id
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
    runtime = TopicRuntime(
        functools.partial(TopicStores, root),
        pool_capacity=3,
        topic_writer=writer,
        runtime_events=events,
    )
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


# ---- 按范围查概况与按位置读原文 ----


def _ids(overviews) -> list[tuple[str, int]]:
    return [(o.topic.topic_id, o.interaction_count) for o in overviews]


async def _pool(runtime: TopicRuntime) -> tuple[str, ...]:
    return await runtime.run(_WORKSPACE, lambda state: state.recent_topic_ids())


@pytest.mark.asyncio
async def test_the_pool_selection_lists_pooled_topics_recent_first_with_empty_ones(start_topics):
    runtime, familiar = await start_topics()
    swapped = (await _receive(familiar, make_interaction("I1"))).topic_id
    empty = await familiar.prepare_topic("IE", "NEW_TOPIC", "空", _WORKSPACE)
    older = (await _receive(familiar, make_interaction("I2"))).topic_id
    newer = (await _receive(familiar, make_interaction("I3"))).topic_id

    overviews, cursor = await familiar.list_topic_overviews("pool", belong_to=_WORKSPACE)

    assert _ids(overviews) == [(newer, 1), (older, 1), (empty, 0)]
    assert swapped not in [o.topic.topic_id for o in overviews]
    assert cursor is None


@pytest.mark.asyncio
async def test_a_topic_outside_the_pool_is_read_without_changing_the_pool(start_topics):
    runtime, familiar = await start_topics()
    swapped = (await _receive(familiar, make_interaction("I1"))).topic_id
    for n in range(3):
        await familiar.prepare_topic(f"other-{n}", "NEW_TOPIC", "", _WORKSPACE)
    pool = await _pool(runtime)

    found = await familiar.list_topic_overviews("by_id", belong_to=_WORKSPACE, topic_id=swapped)
    missing = await familiar.list_topic_overviews("by_id", belong_to=_WORKSPACE, topic_id="gone")
    turns = await familiar.read_interactions(((swapped, 1, 1),), belong_to=_WORKSPACE)
    measures = await familiar.read_interactions(
        ((swapped, 1, 1),), belong_to=_WORKSPACE, view="measure"
    )

    assert swapped not in pool
    assert (_ids(found[0]), found[1]) == ([(swapped, 1)], None)
    assert missing == ((), None)
    assert [turn.interaction.interaction_id for turn in turns] == ["I1"]
    assert [measure.position for measure in measures] == [1]
    assert await _pool(runtime) == pool


@pytest.mark.asyncio
async def test_all_topics_come_with_the_end_and_changes_continue_from_it(start_topics):
    runtime, familiar = await start_topics()
    first = (await _receive(familiar, make_interaction("I1"))).topic_id
    empty = await familiar.prepare_topic("IE", "NEW_TOPIC", "", _WORKSPACE)
    second = (await _receive(familiar, make_interaction("I2"))).topic_id

    listed, end = await familiar.list_topic_overviews("all", belong_to=_WORKSPACE)
    await _receive(familiar, make_interaction("I3"), first)
    await _receive(familiar, make_interaction("I4"), second)
    changed, cursor = await familiar.list_topic_overviews(
        "changed", belong_to=_WORKSPACE, after_interaction_id=end
    )
    unchanged = await familiar.list_topic_overviews(
        "changed", belong_to=_WORKSPACE, after_interaction_id=cursor
    )

    assert (_ids(listed), end) == ([(first, 1), (empty, 0), (second, 1)], "I2")
    assert (_ids(changed), cursor) == ([(first, 2), (second, 2)], "I4")
    assert unchanged == ((), "I4")


@pytest.mark.parametrize(
    ("selection", "arguments"),
    [
        ("by_id", {}),
        ("pool", {"topic_id": "A"}),
        ("all", {"after_interaction_id": "I1"}),
    ],
    ids=["by-id-without-id", "id-with-pool", "start-with-all"],
)
@pytest.mark.asyncio
async def test_arguments_that_do_not_belong_to_the_selection_are_rejected(
    start_topics, selection, arguments
):
    runtime, familiar = await start_topics()

    with pytest.raises(ValueError):
        await familiar.list_topic_overviews(selection, belong_to=_WORKSPACE, **arguments)


@pytest.mark.asyncio
async def test_ranges_are_read_as_whole_turns_in_request_order(start_topics):
    runtime, familiar = await start_topics()
    a = (await _receive(familiar, make_interaction("A1"))).topic_id
    for interaction_id in ("A2", "A3"):
        await _receive(familiar, make_interaction(interaction_id), a)
    b = (await _receive(familiar, make_interaction("B1"))).topic_id

    turns = await familiar.read_interactions(((b, 1, 1), (a, 2, 3)), belong_to=_WORKSPACE)

    assert [(t.topic_id, t.position, t.interaction.interaction_id) for t in turns] == [
        (b, 1, "B1"),
        (a, 2, "A2"),
        (a, 3, "A3"),
    ]


@pytest.mark.asyncio
async def test_measures_follow_the_same_segments_as_the_whole_turns(start_topics):
    runtime, familiar = await start_topics()
    a = (await _receive(familiar, make_interaction("A1"))).topic_id
    for interaction_id in ("A2", "A3"):
        await _receive(familiar, make_interaction(interaction_id), a)
    b = (await _receive(familiar, make_interaction("B1"))).topic_id
    ranges = ((b, 1, 1), (a, 2, 3))

    turns = await familiar.read_interactions(ranges, belong_to=_WORKSPACE)
    measures = await familiar.read_interactions(ranges, belong_to=_WORKSPACE, view="measure")

    assert [(m.position, m.received_at) for m in measures] == [
        (t.position, t.received_at) for t in turns
    ]


_FIRST = new_topic_id("I1")


@pytest.mark.parametrize(
    ("ranges", "view", "error"),
    [
        ((), "full", ValueError),
        (((_FIRST, 1, 1), (_FIRST, 1, 9)), "full", ValueError),
        (((_FIRST, 1, 1), ("gone", 1, 1)), "full", ResourceNotFoundError),
        (((_FIRST, 1, 1), (_FIRST, 1, 9)), "measure", ValueError),
    ],
    ids=["no-segments", "beyond-the-end", "missing-topic", "measures-beyond-the-end"],
)
@pytest.mark.asyncio
async def test_one_bad_segment_fails_the_whole_read(start_topics, ranges, view, error):
    runtime, familiar = await start_topics()
    await _receive(familiar, make_interaction("I1"))

    with pytest.raises(error):
        await familiar.read_interactions(ranges, belong_to=_WORKSPACE, view=view)
