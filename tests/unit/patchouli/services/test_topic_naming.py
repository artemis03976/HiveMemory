"""话题命名的单元测试：首轮写成后命名一次，只更新元信息，过期的结果不覆盖新值，关闭时取消在途的命名。

被测对象：``TopicNaming``，以真实的话题线程与临时目录中的话题时间线为协作者；模型以按脚本应答的写作者
替代，事件写入记录用的事件接收端。
保护的契约：
- 一轮实际新增到还没命名的话题后开始命名，读最初至多三轮，写成新的标题与摘要并发出写成事件；已经命名
  的话题不再调用模型；
- 命名期间元信息已被改动时，这次结果作废，不覆盖新值；
- 模型失败时话题保持初始元信息，发出失败事件，之后新增的一轮可以再次开始；
- 没有配置模型时不命名；
- 关闭时取消在途的命名，不写入任何东西。
"""

from __future__ import annotations

import asyncio

import pytest
import pytest_asyncio

from hivememory.components.events.bus import RecordingRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.patchouli.services.topic_naming import TopicNaming
from hivememory.patchouli.services.topic_thread import TopicThread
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
async def thread(tmp_path):
    topic_thread = TopicThread(tmp_path / "topics", pool_capacity=5)
    await topic_thread.start()
    yield topic_thread
    await topic_thread.close()


async def _receive(
    thread: TopicThread, interaction_id: str, message: str, target: str = "NEW_TOPIC"
):
    received = await thread.run(
        _WORKSPACE, lambda topics: topics.receive(make_interaction(interaction_id, message), target)
    )
    return received.placed.topic_id


async def _overview(thread: TopicThread, topic_id: str):
    return await thread.run(_WORKSPACE, lambda topics: topics.get_topic(topic_id))


async def _settled(naming: TopicNaming) -> None:
    async with asyncio.timeout(5):
        while naming._running:
            await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_the_first_turns_name_the_topic_once(thread):
    sink = RecordingRuntimeEventSink()
    writer = _ScriptedWriter()
    naming = TopicNaming(
        topic_thread=thread, topic_writer=writer, runtime_events=RuntimeEventPublisher(sink)
    )
    topic_id = await _receive(thread, "I1", "比较两套部署方案")
    await _receive(thread, "I2", "第二轮", topic_id)

    naming.start_if_needed(_WORKSPACE, topic_id)
    await _settled(naming)
    naming.start_if_needed(_WORKSPACE, topic_id)
    await _settled(naming)

    overview = await _overview(thread, topic_id)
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
async def test_a_stale_name_does_not_overwrite_metadata_changed_meanwhile(thread):
    writer = _ScriptedWriter()
    writer.gate = asyncio.Event()
    naming = TopicNaming(topic_thread=thread, topic_writer=writer)
    topic_id = await _receive(thread, "I1", "比较两套部署方案")

    naming.start_if_needed(_WORKSPACE, topic_id)
    await asyncio.wait_for(writer.started.wait(), 5)
    await thread.run(
        _WORKSPACE,
        lambda topics: topics.store.update_metadata(
            topic_id,
            seen_title="新建话题",
            seen_summary="比较两套部署方案",
            topic_title="人工改过的标题",
            topic_summary="人工改过的摘要",
        ),
    )
    writer.gate.set()
    await _settled(naming)

    overview = await _overview(thread, topic_id)
    assert overview.topic.topic_title == "人工改过的标题"


@pytest.mark.asyncio
async def test_a_failed_name_keeps_the_initial_metadata_and_a_later_turn_retries(thread):
    sink = RecordingRuntimeEventSink()
    writer = _ScriptedWriter(error=TimeoutError())
    naming = TopicNaming(
        topic_thread=thread, topic_writer=writer, runtime_events=RuntimeEventPublisher(sink)
    )
    topic_id = await _receive(thread, "I1", "比较两套部署方案")

    naming.start_if_needed(_WORKSPACE, topic_id)
    await _settled(naming)
    failed = await _overview(thread, topic_id)
    writer.error = None
    await _receive(thread, "I2", "第二轮", topic_id)
    naming.start_if_needed(_WORKSPACE, topic_id)
    await _settled(naming)

    assert (failed.topic.topic_title, failed.named) == ("新建话题", False)
    assert sink.events[1].status == "failed"
    assert sink.events[1].reason == "topic_naming_failed"
    assert (await _overview(thread, topic_id)).named


@pytest.mark.asyncio
async def test_without_a_model_no_topic_is_named(thread):
    naming = TopicNaming(topic_thread=thread, topic_writer=None)
    topic_id = await _receive(thread, "I1", "比较两套部署方案")

    naming.start_if_needed(_WORKSPACE, topic_id)
    await _settled(naming)

    assert not (await _overview(thread, topic_id)).named


@pytest.mark.asyncio
async def test_closing_cancels_naming_in_flight_without_writing(thread):
    writer = _ScriptedWriter()
    writer.gate = asyncio.Event()
    naming = TopicNaming(topic_thread=thread, topic_writer=writer)
    topic_id = await _receive(thread, "I1", "比较两套部署方案")
    naming.start_if_needed(_WORKSPACE, topic_id)
    await asyncio.wait_for(writer.started.wait(), 5)

    await naming.close()
    naming.start_if_needed(_WORKSPACE, topic_id)

    assert not (await _overview(thread, topic_id)).named
    assert len(writer.calls) == 1
