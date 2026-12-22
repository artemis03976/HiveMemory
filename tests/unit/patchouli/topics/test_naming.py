"""话题命名的单元测试：新增一轮后命名一次，只更新元信息，过期的结果不覆盖新值，关闭时放弃在途的命名。

被测对象：``TopicFamiliar`` 的命名，经真实的话题运行时（它持有在途的命名）与临时目录中的话题时间线读写；
模型以按脚本应答的写作者替代，事件写入记录用的事件接收端。
保护的契约：
- 一轮实际新增到还没命名的话题后开始命名，读最初至多三轮，写成新的标题与摘要并发出写成事件；已经命名
  的话题不再调用模型；
- 同一话题的命名还在做时，新增的一轮不再开始另一次；
- 等模型时不占用话题线程，也不占交接名额；
- 命名期间元信息已被改动时，这次结果作废，不覆盖新值；写出的与原值相同时不写，话题仍算没有命名；
- 模型失败时话题保持初始元信息，发出失败事件，之后新增的一轮可以再次开始；
- 没有配置模型时不命名；
- 关闭不被还在等模型的命名拖住：放弃它，不写入任何东西，也不留下在途的任务；关闭还在等已接纳的接收时，
  已经写出的名字照常写回。
"""

from __future__ import annotations

import asyncio
import threading

import pytest
import pytest_asyncio

from hivememory.components.events.bus import RecordingRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.memory_library import MemoryLibrary
from hivememory.memory_library.topics import FileTopicStorage, TopicStore
from hivememory.patchouli.services.topics import NEW_TOPIC, TopicFamiliar
from hivememory.patchouli.topics.runtime import TopicRuntime
from tests.helpers.sessions import make_interaction
from tests.helpers.topics import start_topic_runtime, stop_topic_runtime
from tests.helpers.workspace import make_identity_scope

_WORKSPACE = make_identity_scope(user_id="u1").workspace_identity


class _ScriptedWriter:
    """按脚本写名字的写作者：``gate`` 不为空时先等它放行；``error`` 不为空时抛出它。"""

    def __init__(self, *, error: Exception | None = None) -> None:
        self.calls: list[list[str]] = []
        self.gate: asyncio.Event | None = None
        self.started = asyncio.Event()
        self.error = error
        self.name = ("部署方案比较", "比较两套部署方案的取舍")

    async def write_name(self, turns):
        self.calls.append(
            [next(e.content for e in events if e.kind == "user_message") for events in turns]
        )
        self.started.set()
        if self.gate is not None:
            await self.gate.wait()
        if self.error is not None:
            raise self.error
        return self.name


@pytest.fixture
def libraries() -> dict[TopicRuntime, MemoryLibrary]:
    """``start_topics`` 开启过的话题运行时与它的书库，供中途停止其中一个的测试使用。"""
    return {}


@pytest_asyncio.fixture
async def start_topics(tmp_path, libraries):
    """开启 ``tmp_path / "topics"`` 上的话题运行时与话题使魔，命名用给出的写作者；测试结束时停止并闭馆。

    要在命名期间直接改动话题的测试给出自己的 ``store``，只经话题线程使用它。
    """

    async def start(
        *, writer=None, sink=None, operation_limit: int = 256, store: TopicStore | None = None
    ) -> tuple[TopicRuntime, TopicFamiliar]:
        store = store or TopicStore(FileTopicStorage(tmp_path / "topics"))
        runtime = TopicRuntime(store=store, pool_capacity=5, operation_limit=operation_limit)
        familiar = TopicFamiliar(
            store=store,
            runtime=runtime,
            topic_writer=writer,
            runtime_events=RuntimeEventPublisher(sink) if sink is not None else None,
        )
        libraries[runtime] = MemoryLibrary(topics=store)
        await start_topic_runtime(runtime, libraries[runtime])
        return runtime, familiar

    yield start
    for runtime, library in libraries.items():
        await stop_topic_runtime(runtime, library)


async def _receive(
    familiar: TopicFamiliar, interaction_id: str, message: str, target: str = NEW_TOPIC
) -> str:
    received = await familiar.receive_interaction(
        make_interaction(interaction_id, message), target, belong_to=_WORKSPACE
    )
    return received.topic_id


async def _overview(familiar: TopicFamiliar, topic_id: str):
    [overview], _ = await familiar.list_topic_overviews(
        "by_ids", belong_to=_WORKSPACE, topic_ids=(topic_id,)
    )
    return overview


async def _settled(runtime: TopicRuntime) -> None:
    """等在途的命名结束；命名没有对外的完成信号，只能看运行时持有的命名是否还在做。"""
    async with asyncio.timeout(5):
        while runtime._naming:
            await asyncio.sleep(0)


def _named_events(sink: RecordingRuntimeEventSink) -> list:
    return [event for event in sink.events if event.event_type == "topic.named"]


@pytest.mark.asyncio
async def test_an_unnamed_topic_is_named_once_from_its_first_three_turns(start_topics, libraries):
    unnamed_runtime, unnamed = await start_topics()
    topic_id = await _receive(unnamed, "I1", "比较两套部署方案")
    for n in (2, 3, 4):
        await _receive(unnamed, f"I{n}", f"第 {n} 轮", topic_id)
    await stop_topic_runtime(unnamed_runtime, libraries[unnamed_runtime])
    sink, writer = RecordingRuntimeEventSink(), _ScriptedWriter()
    runtime, familiar = await start_topics(writer=writer, sink=sink)

    await _receive(familiar, "I5", "第 5 轮", topic_id)
    await _settled(runtime)
    await _receive(familiar, "I6", "第 6 轮", topic_id)
    await _settled(runtime)

    overview = await _overview(familiar, topic_id)
    assert (overview.topic.topic_title, overview.topic.topic_summary) == writer.name
    assert overview.named
    assert writer.calls == [["比较两套部署方案", "第 2 轮", "第 3 轮"]]
    assert [event.status for event in _named_events(sink)] == ["started", "completed"]


@pytest.mark.asyncio
async def test_a_turn_added_while_the_topic_is_being_named_starts_no_second_naming(start_topics):
    writer = _ScriptedWriter()
    writer.gate = asyncio.Event()
    runtime, familiar = await start_topics(writer=writer)
    topic_id = await _receive(familiar, "I1", "比较两套部署方案")
    await asyncio.wait_for(writer.started.wait(), 5)

    await _receive(familiar, "I2", "第二轮", topic_id)
    writer.gate.set()
    await _settled(runtime)

    assert writer.calls == [["比较两套部署方案"]]
    assert (await _overview(familiar, topic_id)).named


@pytest.mark.asyncio
async def test_waiting_for_the_model_holds_neither_the_topic_thread_nor_a_slot(start_topics):
    writer = _ScriptedWriter()
    writer.gate = asyncio.Event()
    runtime, familiar = await start_topics(writer=writer, operation_limit=1)
    topic_id = await _receive(familiar, "I1", "比较两套部署方案")
    await asyncio.wait_for(writer.started.wait(), 5)

    other = await familiar.prepare_topic("J1", NEW_TOPIC, "另一件事", _WORKSPACE)
    known = await familiar.topic_of_interaction("J1", belong_to=_WORKSPACE)
    writer.gate.set()
    await _settled(runtime)

    assert known == other != topic_id
    assert (await _overview(familiar, topic_id)).named


@pytest.mark.asyncio
async def test_a_stale_name_does_not_overwrite_metadata_changed_meanwhile(start_topics, tmp_path):
    sink, writer = RecordingRuntimeEventSink(), _ScriptedWriter()
    writer.gate = asyncio.Event()
    store = TopicStore(FileTopicStorage(tmp_path / "topics"))
    runtime, familiar = await start_topics(writer=writer, sink=sink, store=store)
    topic_id = await _receive(familiar, "I1", "比较两套部署方案")
    await asyncio.wait_for(writer.started.wait(), 5)

    await runtime.run(
        lambda: store.update_metadata(
            _WORKSPACE,
            topic_id,
            seen_title="新建话题",
            seen_summary="比较两套部署方案",
            topic_title="人工改过的标题",
            topic_summary="人工改过的摘要",
        )
    )
    writer.gate.set()
    await _settled(runtime)

    overview = await _overview(familiar, topic_id)
    assert overview.topic.topic_title == "人工改过的标题"
    assert [event.status for event in _named_events(sink)] == ["started"]


@pytest.mark.asyncio
async def test_a_name_equal_to_the_initial_metadata_leaves_the_topic_unnamed(start_topics):
    sink, writer = RecordingRuntimeEventSink(), _ScriptedWriter()
    writer.name = ("新建话题", "比较两套部署方案")
    runtime, familiar = await start_topics(writer=writer, sink=sink)

    topic_id = await _receive(familiar, "I1", "比较两套部署方案")
    await _settled(runtime)

    assert not (await _overview(familiar, topic_id)).named
    assert [event.status for event in _named_events(sink)] == ["started"]


@pytest.mark.asyncio
async def test_a_failed_name_keeps_the_initial_metadata_and_a_later_turn_retries(start_topics):
    sink = RecordingRuntimeEventSink()
    writer = _ScriptedWriter(error=TimeoutError())
    runtime, familiar = await start_topics(writer=writer, sink=sink)

    topic_id = await _receive(familiar, "I1", "比较两套部署方案")
    await _settled(runtime)
    failed = await _overview(familiar, topic_id)
    writer.error = None
    await _receive(familiar, "I2", "第二轮", topic_id)
    await _settled(runtime)

    assert (failed.topic.topic_title, failed.named) == ("新建话题", False)
    events = _named_events(sink)
    assert [event.status for event in events] == ["started", "failed", "started", "completed"]
    assert events[1].reason == "topic_naming_failed"
    assert (await _overview(familiar, topic_id)).named


@pytest.mark.asyncio
async def test_without_a_model_no_topic_is_named(start_topics):
    sink = RecordingRuntimeEventSink()
    runtime, familiar = await start_topics(writer=None, sink=sink)

    topic_id = await _receive(familiar, "I1", "比较两套部署方案")
    await _settled(runtime)

    assert not (await _overview(familiar, topic_id)).named
    assert _named_events(sink) == []


@pytest.mark.asyncio
async def test_closing_gives_up_naming_still_waiting_for_the_model(start_topics, libraries):
    writer = _ScriptedWriter()
    writer.gate = asyncio.Event()
    runtime, familiar = await start_topics(writer=writer)
    topic_id = await _receive(familiar, "I1", "比较两套部署方案")
    await asyncio.wait_for(writer.started.wait(), 5)

    await asyncio.wait_for(stop_topic_runtime(runtime, libraries[runtime]), 5)
    left = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
    _, reopened = await start_topics()

    assert left == []
    assert not (await _overview(reopened, topic_id)).named
    assert len(writer.calls) == 1


@pytest.mark.asyncio
async def test_a_name_ready_while_closing_waits_for_an_accepted_turn_is_still_written(
    start_topics, libraries
):
    writer = _ScriptedWriter()
    writer.gate = asyncio.Event()
    runtime, familiar = await start_topics(writer=writer)
    topic_id = await _receive(familiar, "I1", "比较两套部署方案")
    await asyncio.wait_for(writer.started.wait(), 5)
    held, release = threading.Event(), threading.Event()

    def hold():
        held.set()
        assert release.wait(5)

    holding = asyncio.create_task(runtime.run(hold))
    await asyncio.to_thread(held.wait, 5)
    accepted = asyncio.create_task(_receive(familiar, "I2", "第二轮", topic_id))
    await asyncio.sleep(0)
    closing = asyncio.create_task(stop_topic_runtime(runtime, libraries[runtime]))
    await asyncio.sleep(0)
    writer.gate.set()
    # 模型放行之后，命名在同一步里交出写回；这时关闭仍在等 I2。
    await asyncio.sleep(0)
    release.set()
    await asyncio.gather(holding, accepted, closing)
    _, reopened = await start_topics()

    overview = await _overview(reopened, topic_id)
    assert (overview.interaction_count, overview.named) == (2, True)
