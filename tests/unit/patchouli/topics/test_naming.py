"""话题命名的单元测试：首轮写成后命名一次，只更新元信息，过期的结果不覆盖新值，关闭时放弃在途的命名。

被测对象：``TopicNaming``，经真实的话题运行时（它建立并关闭命名）与临时目录中的话题时间线读写；模型以
按脚本应答的写作者替代，事件写入记录用的事件接收端。
保护的契约：
- 一轮实际新增到还没命名的话题后开始命名，读最初至多三轮，写成新的标题与摘要并发出写成事件；已经命名
  的话题不再调用模型；
- 等模型时不占用话题线程，也不占交接名额；
- 命名期间元信息已被改动时，这次结果作废，不覆盖新值；
- 模型失败时话题保持初始元信息，发出失败事件，之后新增的一轮可以再次开始；
- 没有配置模型时不命名；
- 关闭不被还在等模型的命名拖住：放弃它，不写入任何东西，之后也不再开始命名。
"""

from __future__ import annotations

import asyncio
import functools

import pytest
import pytest_asyncio

from hivememory.components.events.bus import RecordingRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.memory_library.topics import TopicStores
from hivememory.patchouli.topics.runtime import TopicRuntime
from tests.helpers.sessions import make_interaction
from tests.helpers.workspace import make_identity_scope

_WORKSPACE = make_identity_scope(user_id="u1").workspace_identity


class _ScriptedWriter:
    """按脚本写名字的写作者：``gate`` 不为空时先等它放行；``error`` 不为空时抛出它。"""

    def __init__(self, *, error: Exception | None = None) -> None:
        self.calls: list[list[str]] = []
        self.gate: asyncio.Event | None = None
        self.started = asyncio.Event()
        self.error = error

    async def write_name(self, turns):
        self.calls.append(
            [next(e.content for e in events if e.kind == "user_message") for events in turns]
        )
        self.started.set()
        if self.gate is not None:
            await self.gate.wait()
        if self.error is not None:
            raise self.error
        return "部署方案比较", "比较两套部署方案的取舍"


@pytest_asyncio.fixture
async def start_runtime(tmp_path):
    """开启 ``tmp_path / "topics"`` 上的话题运行时，命名用给出的写作者；测试结束时关闭。"""
    opened: list[TopicRuntime] = []

    async def start(*, writer=None, sink=None, operation_limit: int = 256) -> TopicRuntime:
        runtime = TopicRuntime(
            functools.partial(TopicStores, tmp_path / "topics"),
            pool_capacity=5,
            topic_writer=writer,
            runtime_events=RuntimeEventPublisher(sink) if sink is not None else None,
            operation_limit=operation_limit,
        )
        await runtime.start()
        opened.append(runtime)
        return runtime

    yield start
    for runtime in opened:
        await runtime.close()


async def _receive(
    runtime: TopicRuntime, interaction_id: str, message: str, target: str = "NEW_TOPIC"
):
    received = await runtime.run(
        _WORKSPACE, lambda state: state.receive(make_interaction(interaction_id, message), target)
    )
    return received.placed.topic_id


async def _overview(runtime: TopicRuntime, topic_id: str):
    return await runtime.run(_WORKSPACE, lambda state: state.get_topic(topic_id))


async def _settled(runtime: TopicRuntime) -> None:
    """等在途的命名结束；命名没有对外的完成信号，只能看运行时持有的命名是否还在做。"""
    async with asyncio.timeout(5):
        while runtime._naming._running:
            await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_the_first_turns_name_the_topic_once(start_runtime):
    sink = RecordingRuntimeEventSink()
    writer = _ScriptedWriter()
    runtime = await start_runtime(writer=writer, sink=sink)
    topic_id = await _receive(runtime, "I1", "比较两套部署方案")
    await _receive(runtime, "I2", "第二轮", topic_id)

    runtime.start_naming(_WORKSPACE, topic_id)
    await _settled(runtime)
    runtime.start_naming(_WORKSPACE, topic_id)
    await _settled(runtime)

    overview = await _overview(runtime, topic_id)
    assert (overview.topic.topic_title, overview.topic.topic_summary) == (
        "部署方案比较",
        "比较两套部署方案的取舍",
    )
    assert overview.named
    assert writer.calls == [["比较两套部署方案", "第二轮"]]
    assert [(e.event_type, e.status) for e in sink.events] == [
        ("topic.named", "started"),
        ("topic.named", "completed"),
    ]


@pytest.mark.asyncio
async def test_waiting_for_the_model_holds_neither_the_topic_thread_nor_a_slot(start_runtime):
    writer = _ScriptedWriter()
    writer.gate = asyncio.Event()
    runtime = await start_runtime(writer=writer, operation_limit=1)
    topic_id = await _receive(runtime, "I1", "比较两套部署方案")

    runtime.start_naming(_WORKSPACE, topic_id)
    await asyncio.wait_for(writer.started.wait(), 5)
    other = await _receive(runtime, "J1", "另一件事")
    writer.gate.set()
    await _settled(runtime)

    assert other != topic_id
    assert (await _overview(runtime, topic_id)).named


@pytest.mark.asyncio
async def test_a_stale_name_does_not_overwrite_metadata_changed_meanwhile(start_runtime):
    writer = _ScriptedWriter()
    writer.gate = asyncio.Event()
    runtime = await start_runtime(writer=writer)
    topic_id = await _receive(runtime, "I1", "比较两套部署方案")

    runtime.start_naming(_WORKSPACE, topic_id)
    await asyncio.wait_for(writer.started.wait(), 5)
    await runtime.run(
        _WORKSPACE,
        lambda state: state.store.update_metadata(
            topic_id,
            seen_title="新建话题",
            seen_summary="比较两套部署方案",
            topic_title="人工改过的标题",
            topic_summary="人工改过的摘要",
        ),
    )
    writer.gate.set()
    await _settled(runtime)

    overview = await _overview(runtime, topic_id)
    assert overview.topic.topic_title == "人工改过的标题"


@pytest.mark.asyncio
async def test_a_failed_name_keeps_the_initial_metadata_and_a_later_turn_retries(start_runtime):
    sink = RecordingRuntimeEventSink()
    writer = _ScriptedWriter(error=TimeoutError())
    runtime = await start_runtime(writer=writer, sink=sink)
    topic_id = await _receive(runtime, "I1", "比较两套部署方案")

    runtime.start_naming(_WORKSPACE, topic_id)
    await _settled(runtime)
    failed = await _overview(runtime, topic_id)
    writer.error = None
    await _receive(runtime, "I2", "第二轮", topic_id)
    runtime.start_naming(_WORKSPACE, topic_id)
    await _settled(runtime)

    assert (failed.topic.topic_title, failed.named) == ("新建话题", False)
    assert sink.events[1].status == "failed"
    assert sink.events[1].reason == "topic_naming_failed"
    assert (await _overview(runtime, topic_id)).named


@pytest.mark.asyncio
async def test_without_a_model_no_topic_is_named(start_runtime):
    runtime = await start_runtime(writer=None)
    topic_id = await _receive(runtime, "I1", "比较两套部署方案")

    runtime.start_naming(_WORKSPACE, topic_id)
    await _settled(runtime)

    assert not (await _overview(runtime, topic_id)).named


@pytest.mark.asyncio
async def test_closing_gives_up_naming_still_waiting_for_the_model(start_runtime):
    writer = _ScriptedWriter()
    writer.gate = asyncio.Event()
    runtime = await start_runtime(writer=writer)
    topic_id = await _receive(runtime, "I1", "比较两套部署方案")
    runtime.start_naming(_WORKSPACE, topic_id)
    await asyncio.wait_for(writer.started.wait(), 5)

    await asyncio.wait_for(runtime.close(), 5)
    runtime.start_naming(_WORKSPACE, topic_id)
    reopened = await start_runtime()

    assert not (await _overview(reopened, topic_id)).named
    assert len(writer.calls) == 1
