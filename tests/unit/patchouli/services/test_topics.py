"""TopicFamiliar 的单元测试：为一轮确认话题、接收一轮交互、交互归属、按范围查概况与按位置读原文。

被测对象：话题使魔，以真实的话题运行时与临时目录中的话题时间线为协作者；占住话题线程的操作以线程事件
控制，命名模型以计数替身代替，结果不明的写入在存储端口的方法边界注入。命名本身的规则另有测试。
保护的契约：
- 一轮只确认一次归属：再次确认、另给目标、要求新开或省去目标，都沿用第一次的话题；提前确认与写回时才
  首次确认落到同一个话题，只有首次确认算一次访问，写回、重交与查询都不改变话题池；
- 已确认的一轮在话题换出之后仍交回原话题，写成后不再占用登记；重新打开之后，已经写成的归属由时间线回答，没有写成的不再
  记得；只确认、还没写成的一轮可以查到归属，但不出现在增量中，也不能作为增量的起点；
- 首次收下一轮时新增并建立话题，发布一次建题事件并命名一次；原样重交返回原话题、不再新增；同一标识的
  内容不同时报告冲突，保留首次的记录；一轮只写进、也只登记在给出的 Workspace；
- 还没有话题库时查询按空回答、确认已有话题报告缺失，都不建库；第一次新开随首条建立记录建库，只报告一次
  建立了话题；
- 确认失败不登记、不改池：目标不存在时报告缺失，读不回话题池时照样失败；建库、建题或追加结果不明之后以同一轮
  重试，不多建话题、不重复追加；缺少首次确认的目标或交互标识为空时，在任何变更之前拒绝；
- 调用方在操作写成之前离开，操作照常写完，建题事件与命名照常发出，重发核对为重交；
- 池内概况只给话题池中的话题，最近访问的在前，含空话题，池为空时不改给全部话题；按标识查概况依次给出
  要的话题，池外也可查，不存在的跳过，没有给出标识时为空；全部概况按建立顺序给出，增量从游标接续，两者
  都带同一次读取的末端；查询与回读都不改变话题池；
- 范围的参数必须与范围相符：按标识查必须给出标识，标识与起点不能用在别的范围，空的一组标识同样算给出；
- 回读按段的顺序给出各段整轮原文，计量视图按同样的段给出各轮的位置与首次接收时间；没有段、一段越界
  或话题不存在时整批失败，两种视图相同。
"""

from __future__ import annotations

import asyncio
import threading

import pytest
import pytest_asyncio

from hivememory.components.events.bus import RecordingRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.core.errors import (
    ResourceNotFoundError,
    StorageReadError,
    StorageWriteError,
    TopicConflictError,
)
from hivememory.memory_library import MemoryLibrary
from hivememory.memory_library.topics import FileTopicStorage, TopicStore
from hivememory.memory_library.topics.directory import INDEX_FILE
from hivememory.memory_library.topics.records import RecordFile
from hivememory.patchouli.services.topics import NEW_TOPIC, TopicFamiliar, new_topic_id
from hivememory.patchouli.topics.runtime import TopicRuntime
from tests.helpers.sessions import make_interaction
from tests.helpers.topics import start_topic_runtime, stop_topic_runtime
from tests.helpers.workspace import make_workspace_identity

_WAIT = 5.0
_WORKSPACE = make_workspace_identity(owner_user_id="u1", workspace_id="main_workspace")
_OTHER_WORKSPACE = make_workspace_identity(owner_user_id="u1", workspace_id="other_workspace")


class _CountingWriter:
    def __init__(self) -> None:
        self.calls = 0
        self.called = asyncio.Event()

    async def write_name(self, _turns):
        self.calls += 1
        self.called.set()
        return "标题", "摘要"


@pytest.fixture
def libraries() -> dict[TopicRuntime, MemoryLibrary]:
    """``start_topics`` 开启过的话题运行时与它的书库，供中途停止其中一个的测试使用。"""
    return {}


@pytest_asyncio.fixture
async def start_topics(tmp_path, libraries):
    """开启 ``tmp_path / "topics"`` 上的话题运行时与话题使魔，话题池至多三个；测试结束时停止并闭馆。"""

    async def start(*, sink=None, writer=None) -> tuple[TopicRuntime, TopicFamiliar]:
        events = RuntimeEventPublisher(sink) if sink is not None else None
        store = TopicStore(FileTopicStorage(tmp_path / "topics"))
        runtime = TopicRuntime(store=store, pool_capacity=3)
        familiar = TopicFamiliar(
            store=store, runtime=runtime, topic_writer=writer, runtime_events=events
        )
        libraries[runtime] = MemoryLibrary(topics=store)
        await start_topic_runtime(runtime, libraries[runtime])
        return runtime, familiar

    yield start
    for runtime, library in libraries.items():
        await stop_topic_runtime(runtime, library)


async def _receive(familiar: TopicFamiliar, interaction, target=NEW_TOPIC):
    return await familiar.receive_interaction(interaction, target, belong_to=_WORKSPACE)


async def _prepare(
    familiar: TopicFamiliar, interaction_id: str, target=NEW_TOPIC, message=""
) -> str:
    return await familiar.prepare_topic(interaction_id, target, message, _WORKSPACE)


async def _known(familiar: TopicFamiliar, interaction_id: str) -> str | None:
    return await familiar.topic_of_interaction(interaction_id, belong_to=_WORKSPACE)


async def _pool(familiar: TopicFamiliar) -> list[str]:
    """话题池中的话题，最近访问的在前。"""
    overviews, _ = await familiar.list_topic_overviews("pool", belong_to=_WORKSPACE)
    return [overview.topic.topic_id for overview in overviews]


async def _topics(familiar: TopicFamiliar) -> list[tuple[str, int]]:
    """库中全部话题的标识与轮数，按建立顺序。"""
    overviews, _ = await familiar.list_topic_overviews("all", belong_to=_WORKSPACE)
    return _ids(overviews)


async def _summary(familiar: TopicFamiliar, topic_id: str) -> str:
    [overview], _ = await familiar.list_topic_overviews(
        "by_ids", belong_to=_WORKSPACE, topic_ids=(topic_id,)
    )
    return overview.topic.topic_summary


def _ids(overviews) -> list[tuple[str, int]]:
    return [(o.topic.topic_id, o.interaction_count) for o in overviews]


def _created(sink: RecordingRuntimeEventSink) -> list:
    return [event for event in sink.events if event.event_type == "topic.created"]


def _hold(started: threading.Event, release: threading.Event):
    def operation():
        started.set()
        if not release.wait(_WAIT):
            raise TimeoutError("测试没有放行占住线程的操作")

    return operation


def _write_fails_once(monkeypatch, method: str, *, written: bool) -> None:
    """让存储的一个写入方法第一次调用报告写入失败；``written`` 时记录在报告失败之前已经写成。"""
    original = getattr(FileTopicStorage, method)
    failed: list[bool] = []

    def failing_once(self, *args):
        if failed:
            return original(self, *args)
        failed.append(True)
        if written:
            original(self, *args)
        raise StorageWriteError(
            details={"stage": "sync" if written else "append", "record_may_be_written": written}
        )

    monkeypatch.setattr(FileTopicStorage, method, failing_once)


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
    [stored] = await familiar.read_interactions(((first.topic_id, 1, 1),), belong_to=_WORKSPACE)
    assert stored.interaction == make_interaction("I", "原话")


@pytest.mark.asyncio
async def test_a_turn_lands_only_in_the_workspace_it_was_given(start_topics):
    _, familiar = await start_topics()

    await _receive(familiar, make_interaction("I"))
    await _prepare(familiar, "unwritten")

    for interaction_id in ("I", "unwritten"):
        assert await _known(familiar, interaction_id) is not None
        assert (
            await familiar.topic_of_interaction(interaction_id, belong_to=_OTHER_WORKSPACE) is None
        )
    assert await familiar.list_topic_overviews("pool", belong_to=_OTHER_WORKSPACE) == ((), None)


@pytest.mark.asyncio
async def test_a_caller_that_leaves_still_gets_the_topic_announced_and_named(start_topics):
    sink, writer = RecordingRuntimeEventSink(), _CountingWriter()
    runtime, familiar = await start_topics(sink=sink, writer=writer)
    started, release = threading.Event(), threading.Event()
    held = asyncio.create_task(runtime.run(_hold(started, release)))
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


# ---- 一轮只确认一次归属 ----


@pytest.mark.asyncio
async def test_a_confirmed_turn_keeps_its_topic_whatever_is_asked_later(start_topics):
    sink = RecordingRuntimeEventSink()
    runtime, familiar = await start_topics(sink=sink)
    other = await _prepare(familiar, "IB")

    first = await _prepare(familiar, "I", NEW_TOPIC, "重跑两组评测")
    asked_again = [await _prepare(familiar, "I"), await _prepare(familiar, "I", other)]
    received = await _receive(familiar, make_interaction("I"), other)
    pending = await runtime.run(lambda: runtime.pending_topic(_WORKSPACE, "I"))

    assert asked_again == [first, first]
    assert (received.topic_id, received.appended, received.new_topic) == (first, True, False)
    assert pending is None
    assert await _topics(familiar) == [(other, 0), (first, 1)]
    assert await _summary(familiar, first) == "重跑两组评测"
    assert [(e.topic_id, e.data) for e in _created(sink)] == [
        (other, {"created_by": "prepare"}),
        (first, {"created_by": "prepare"}),
    ]


@pytest.mark.parametrize("confirmed_early", [True, False], ids=["early", "on-delivery"])
@pytest.mark.asyncio
async def test_only_the_first_confirmation_visits_a_swapped_out_topic(
    start_topics, confirmed_early
):
    """两种时序都写进已经换出的 A：提前确认过的，写回不把 A 换回来；写回时才首次确认的，A 回到池中。"""
    _, familiar = await start_topics()
    a = await _prepare(familiar, "IA")
    if confirmed_early:
        await _prepare(familiar, "I", a)
    b, c, d = [await _prepare(familiar, f"other-{n}") for n in range(3)]
    known = await _known(familiar, "I")

    received = await _receive(familiar, make_interaction("I"), None if confirmed_early else a)
    pool = await _pool(familiar)
    resent = await _receive(familiar, make_interaction("I"))
    again = await _prepare(familiar, "I", b)

    assert known == (a if confirmed_early else None)
    assert (received.topic_id, received.appended) == (a, True)
    assert pool == ([d, c, b] if confirmed_early else [a, d, c])
    assert (resent.topic_id, resent.appended, again) == (a, False, a)
    assert await _pool(familiar) == pool
    assert (a, 1) in await _topics(familiar)


@pytest.mark.asyncio
async def test_after_reopening_the_timeline_answers_only_for_written_turns(start_topics, libraries):
    runtime, familiar = await start_topics()
    a = await _prepare(familiar, "IA")
    await _receive(familiar, make_interaction("written"), a)
    b = await _prepare(familiar, "unwritten")
    await stop_topic_runtime(runtime, libraries[runtime])

    _, reopened = await start_topics()

    assert await _known(reopened, "unwritten") is None
    assert await _prepare(reopened, "written") == a
    assert await _pool(reopened) == [b, a]


@pytest.mark.asyncio
async def test_a_confirmed_but_unwritten_turn_is_neither_a_change_nor_a_start(start_topics):
    _, familiar = await start_topics()
    await _receive(familiar, make_interaction("I1"))
    unwritten = await _prepare(familiar, "I2")

    changed = await familiar.list_topic_overviews(
        "changed", belong_to=_WORKSPACE, after_interaction_id="I1"
    )

    assert await _known(familiar, "I2") == unwritten
    assert changed == ((), "I1")
    with pytest.raises(ResourceNotFoundError):
        await familiar.list_topic_overviews(
            "changed", belong_to=_WORKSPACE, after_interaction_id="I2"
        )


# ---- 首次建库与失败 ----


@pytest.mark.asyncio
async def test_without_a_library_nothing_is_found_and_nothing_is_built(start_topics, tmp_path):
    _, familiar = await start_topics()

    assert await _known(familiar, "I") is None
    for selection, arguments in (
        ("pool", {}),
        ("by_ids", {"topic_ids": ("A",)}),
        ("all", {}),
        ("changed", {}),
    ):
        found = await familiar.list_topic_overviews(selection, belong_to=_WORKSPACE, **arguments)
        assert found == ((), None)
    with pytest.raises(ResourceNotFoundError):
        await familiar.list_topic_overviews(
            "changed", belong_to=_WORKSPACE, after_interaction_id="I"
        )
    with pytest.raises(ResourceNotFoundError):
        await familiar.read_interactions((("A", 1, 1),), belong_to=_WORKSPACE)
    with pytest.raises(ResourceNotFoundError):
        await _prepare(familiar, "I", "A")
    with pytest.raises(ResourceNotFoundError):
        await _receive(familiar, make_interaction("I"), "A")

    assert await _known(familiar, "I") is None
    assert not (tmp_path / "topics").exists()


@pytest.mark.asyncio
async def test_a_topic_from_the_first_delivery_starts_from_its_user_message(start_topics):
    _, familiar = await start_topics()

    received = await _receive(familiar, make_interaction("I", "比较两套部署方案"))

    assert received.new_topic
    assert await _summary(familiar, received.topic_id) == "比较两套部署方案"
    assert await _pool(familiar) == [received.topic_id]


@pytest.mark.asyncio
async def test_a_missing_target_changes_nothing_and_the_turn_can_be_confirmed_again(start_topics):
    _, familiar = await start_topics()
    a = await _prepare(familiar, "IA")
    b = await _prepare(familiar, "IB")

    with pytest.raises(ResourceNotFoundError) as error:
        await _prepare(familiar, "I", "gone")

    assert error.value.details == {"resource": "topic", "topic_id": "gone"}
    assert await _pool(familiar) == [b, a]
    assert await _known(familiar, "I") is None
    assert await _prepare(familiar, "I", a) == a


@pytest.mark.asyncio
async def test_a_turn_stays_unconfirmed_when_the_pool_cannot_be_read_back(
    start_topics, libraries, monkeypatch
):
    """重启后的第一次访问要先读回话题池：话题库此时读不出，这一轮就没有确认，也没有访问，重试即可。"""
    runtime, familiar = await start_topics()
    a = await _prepare(familiar, "IA")
    b = await _prepare(familiar, "IB")
    await stop_topic_runtime(runtime, libraries[runtime])
    _, familiar = await start_topics()

    def unrecoverable(*_args):
        raise StorageReadError(details={"stage": "recover"})

    with monkeypatch.context() as broken:
        broken.setattr(FileTopicStorage, "recent_topic_ids", unrecoverable)
        with pytest.raises(StorageReadError):
            await _prepare(familiar, "I", a)

    assert await _known(familiar, "I") is None
    assert await _pool(familiar) == [b, a]
    assert await _prepare(familiar, "I", a) == a
    assert await _pool(familiar) == [a, b]


@pytest.mark.asyncio
async def test_a_first_build_that_failed_after_its_record_was_written_is_used_on_the_next_try(
    start_topics, monkeypatch
):
    original = RecordFile.sync
    failed: list[bool] = []

    def failing_once(self, *args):
        original(self, *args)
        if not failed:
            failed.append(True)
            raise OSError("injected")

    monkeypatch.setattr(RecordFile, "sync", failing_once)
    _, familiar = await start_topics()

    with pytest.raises(StorageWriteError):
        await _receive(familiar, make_interaction("I"))
    received = await _receive(familiar, make_interaction("I"))

    assert (received.topic_id, received.appended) == (new_topic_id("I"), True)
    assert await _topics(familiar) == [(new_topic_id("I"), 1)]


@pytest.mark.parametrize("written", [True, False], ids=["written", "not-written"])
@pytest.mark.asyncio
async def test_retrying_an_unclear_creation_creates_one_topic(start_topics, monkeypatch, written):
    sink = RecordingRuntimeEventSink()
    _, familiar = await start_topics(sink=sink)
    a, b, c = [await _prepare(familiar, f"other-{n}") for n in range(3)]
    _write_fails_once(monkeypatch, "write_topic", written=written)

    with pytest.raises(StorageWriteError):
        await _prepare(familiar, "I", NEW_TOPIC, "重跑两组评测")
    after_failure = (await _known(familiar, "I"), await _pool(familiar))
    created = await _prepare(familiar, "I", NEW_TOPIC, "重跑两组评测")

    assert after_failure == (None, [c, b, a])
    assert await _topics(familiar) == [(a, 0), (b, 0), (c, 0), (created, 0)]
    assert await _pool(familiar) == [created, c, b]
    # 上一次已经写成时，重试只是沿用它，不算建立话题。
    announced = [event.topic_id for event in _created(sink)]
    assert announced == ([a, b, c] if written else [a, b, c, created])


@pytest.mark.parametrize("written", [True, False], ids=["written", "not-written"])
@pytest.mark.asyncio
async def test_retrying_an_unclear_append_keeps_the_topic_and_appends_once(
    start_topics, monkeypatch, written
):
    _, familiar = await start_topics()
    a = await _prepare(familiar, "IA")
    b = await _prepare(familiar, "IB")
    _write_fails_once(monkeypatch, "write_interaction", written=written)

    with pytest.raises(StorageWriteError):
        await _receive(familiar, make_interaction("I"), a)
    after_failure = await _known(familiar, "I")
    await _prepare(familiar, "J", b)
    received = await _receive(familiar, make_interaction("I"), None)

    assert after_failure == received.topic_id == a
    assert received.appended is not written
    assert await _topics(familiar) == [(a, 1), (b, 0)]
    assert await _pool(familiar) == [b, a]


@pytest.mark.asyncio
async def test_a_turn_without_a_first_target_or_an_id_is_refused_before_any_change(
    start_topics, tmp_path
):
    _, familiar = await start_topics()

    with pytest.raises(ValueError, match="needs a target"):
        await _receive(familiar, make_interaction("I"), None)
    with pytest.raises(ValueError, match="interaction_id"):
        await _prepare(familiar, "")

    assert not (tmp_path / "topics").exists()


# ---- 按范围查概况与按位置读原文 ----


@pytest.mark.asyncio
async def test_the_pool_selection_lists_pooled_topics_recent_first_with_empty_ones(start_topics):
    runtime, familiar = await start_topics()
    swapped = (await _receive(familiar, make_interaction("I1"))).topic_id
    empty = await familiar.prepare_topic("IE", NEW_TOPIC, "空", _WORKSPACE)
    older = (await _receive(familiar, make_interaction("I2"))).topic_id
    newer = (await _receive(familiar, make_interaction("I3"))).topic_id

    overviews, cursor = await familiar.list_topic_overviews("pool", belong_to=_WORKSPACE)

    assert _ids(overviews) == [(newer, 1), (older, 1), (empty, 0)]
    assert swapped not in [o.topic.topic_id for o in overviews]
    assert cursor is None


@pytest.mark.asyncio
async def test_an_empty_pool_gives_no_topics_although_some_exist(start_topics, libraries, tmp_path):
    runtime, familiar = await start_topics()
    topic_id = (await _receive(familiar, make_interaction("I"))).topic_id
    await stop_topic_runtime(runtime, libraries[runtime])
    # 近期话题表随索引重建清空，话题仍在原始记录中。
    [index] = (tmp_path / "topics").rglob(INDEX_FILE)
    index.unlink()
    _, reopened = await start_topics()

    assert await reopened.list_topic_overviews("pool", belong_to=_WORKSPACE) == ((), None)
    assert await _topics(reopened) == [(topic_id, 1)]


@pytest.mark.asyncio
async def test_topics_in_or_outside_the_pool_are_read_without_changing_the_pool(start_topics):
    runtime, familiar = await start_topics()
    swapped = (await _receive(familiar, make_interaction("I1"))).topic_id
    for n in range(3):
        await familiar.prepare_topic(f"other-{n}", NEW_TOPIC, "", _WORKSPACE)
    pool = await _pool(familiar)
    empty = pool[-1]

    found = await familiar.list_topic_overviews(
        "by_ids", belong_to=_WORKSPACE, topic_ids=(empty, "gone", swapped, empty)
    )
    none_wanted = await familiar.list_topic_overviews("by_ids", belong_to=_WORKSPACE, topic_ids=())
    turns = await familiar.read_interactions(((swapped, 1, 1),), belong_to=_WORKSPACE)
    measures = await familiar.read_interactions(
        ((swapped, 1, 1),), belong_to=_WORKSPACE, view="measure"
    )

    assert swapped not in pool
    assert (_ids(found[0]), found[1]) == ([(empty, 0), (swapped, 1), (empty, 0)], None)
    assert none_wanted == ((), None)
    assert [turn.interaction.interaction_id for turn in turns] == ["I1"]
    assert [measure.position for measure in measures] == [1]
    assert await _pool(familiar) == pool


@pytest.mark.asyncio
async def test_all_topics_come_with_the_end_and_changes_continue_from_it(start_topics):
    runtime, familiar = await start_topics()
    first = (await _receive(familiar, make_interaction("I1"))).topic_id
    empty = await familiar.prepare_topic("IE", NEW_TOPIC, "", _WORKSPACE)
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
        ("by_ids", {}),
        ("pool", {"topic_ids": ()}),
        ("all", {"after_interaction_id": "I1"}),
    ],
    ids=["by-ids-without-ids", "ids-with-pool", "start-with-all"],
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
