"""话题测试的装配与辅助。

``open_topic_services`` 按生产的局部路由表装配话题线程、命名与话题使魔，交出经本地总线调用它们的
应用服务。其余辅助服务于不再装配的旧短期链路（感知、话题的生命周期与维护共用同一份话题存储与驻留
记录），供其保留的测试使用。"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

from hivememory.components.events.bus import RecordingRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.config.patchouli import GenerationTranscriptConfig, PerceptionEngineConfig
from hivememory.core.models import system_actor_for_workspace
from hivememory.core.protocol.models import InteractionPayload
from hivememory.engines.perception import MemoryPerceptionEngine, TopicWriter
from hivememory.engines.perception.fold_summary import RuleFoldSummaryWriter
from hivememory.memory_library.short_term.jsonl_storage import JsonlShortTermStorage
from hivememory.memory_library.short_term.store import ShortTermMemoryStore
from hivememory.patchouli.application import InteractionSubmissionService, TopicManagementService
from hivememory.patchouli.control.memory_generation.models import (
    MemoryGenerationSource,
    MemoryGenerationTask,
)
from hivememory.patchouli.runtime.bus import PatchouliBus
from hivememory.patchouli.runtime.route_bindings import build_patchouli_route_bindings
from hivememory.patchouli.services.perception import PerceptionFamiliar
from hivememory.patchouli.services.topic_lifecycle import TopicLifecycle
from hivememory.patchouli.services.topic_maintenance import TopicMaintenance
from hivememory.patchouli.services.topic_naming import TopicNaming
from hivememory.patchouli.services.topic_thread import TopicThread
from hivememory.patchouli.services.topic_working_set import TopicWorkingSet
from hivememory.patchouli.services.topics import TopicFamiliar
from tests.helpers.llm import DEFAULT_LLM_PARAMS
from tests.helpers.sessions import make_interaction_payload
from tests.helpers.workspace import make_identity_scope


@dataclass(frozen=True)
class TopicServices:
    perception: PerceptionFamiliar
    lifecycle: TopicLifecycle
    maintenance: TopicMaintenance


def make_topic_services(
    *,
    engine: MemoryPerceptionEngine,
    store: ShortTermMemoryStore,
    working_set: TopicWorkingSet,
    bus: Any,
    config: Any,
    topic_writer: TopicWriter | None = None,
    runtime_events: RuntimeEventPublisher | None = None,
    apply_timeout_seconds: float = 30.0,
) -> TopicServices:
    """``config`` 只需带上测试会读到的阈值；没有 ``topic_writer`` 时不写进展记录、也不命名。"""
    lifecycle = TopicLifecycle(
        store=store,
        working_set=working_set,
        bus=bus,
        config=config,
        runtime_events=runtime_events,
    )
    maintenance = TopicMaintenance(
        topic_writer=topic_writer,
        store=store,
        working_set=working_set,
        config=config,
        runtime_events=runtime_events,
    )
    perception = PerceptionFamiliar(
        engine=engine,
        store=store,
        working_set=working_set,
        lifecycle=lifecycle,
        maintenance=maintenance,
        runtime_events=runtime_events,
        apply_timeout_seconds=apply_timeout_seconds,
    )
    return TopicServices(perception=perception, lifecycle=lifecycle, maintenance=maintenance)


class FakeClock:
    """可控单调时钟：由测试手动推进，替代真实时间。"""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def build_topic_harness(
    tmp_path,
    *,
    max_resident=5,
    settle_after=30,
    bus=None,
    clock=None,
    events: RecordingRuntimeEventSink | None = None,
    progress_record_after=30,
    progress_record_after_tokens=999999,
    settle_after_tokens=999999,
    writer_llm=None,
    apply_timeout_seconds=30.0,
    folds_over_tokens=None,
) -> tuple[TopicServices, ShortTermMemoryStore, TopicWorkingSet, Mock]:
    """构造 (话题的三部分, store, working_set, bus)，话题日志写在 ``tmp_path / "topics"``。

    Engine、写进展记录与命名的 TopicWriter、Store、WorkingSet 与日志为真实对象；模型与生成队列是
    边界外的替身，没有给出 ``writer_llm`` 时不写进展记录、也不命名；时间使用可控时钟。给出
    ``writer_llm`` 时，还没有命名的话题收到交互之后也会命名，只测写进展记录的测试因此从已经命名的
    话题开始（``named_topic``）。按量的两个阈值缺省足够大，只看停下多久的测试不受它们影响。给出
    ``folds_over_tokens`` 时装配折叠：最后一次折叠之后的原文超过它就折叠，保留最近一轮，摘要按规则写。
    """
    clock = clock or FakeClock()
    store = ShortTermMemoryStore(JsonlShortTermStorage(tmp_path / "topics"))
    working_set = TopicWorkingSet(max_resident=max_resident, clock=clock)
    bus = bus or Mock()
    bus.request = AsyncMock(return_value=None)
    topic_writer = None
    if writer_llm is not None:
        topic_writer = TopicWriter(
            writer_llm,
            DEFAULT_LLM_PARAMS,
            timeout_seconds=60,
            transcript_config=GenerationTranscriptConfig(),
        )
    engine = MemoryPerceptionEngine(config=PerceptionEngineConfig())
    if folds_over_tokens is not None:
        engine = MemoryPerceptionEngine(
            config=PerceptionEngineConfig(
                fold_token_threshold=folds_over_tokens, fold_retain_recent_blocks=1
            ),
            fold_summary_writer=RuleFoldSummaryWriter(),
        )
    topics = make_topic_services(
        engine=engine,
        topic_writer=topic_writer,
        store=store,
        working_set=working_set,
        bus=bus,
        config=SimpleNamespace(
            settle_after_seconds=settle_after,
            progress_record_after_seconds=progress_record_after,
            settle_after_tokens=settle_after_tokens,
            progress_record_after_tokens=progress_record_after_tokens,
        ),
        runtime_events=RuntimeEventPublisher(events) if events is not None else None,
        apply_timeout_seconds=apply_timeout_seconds,
    )
    return topics, store, working_set, bus


def topic_scope():
    return make_identity_scope(user_id="u1", agent_id="a1")


def turn_payload(message: str = "hello", answer: str | None = None) -> InteractionPayload:
    return make_interaction_payload(message, answer if answer is not None else f"answer:{message}")


def accept_settlement_task(route, payload) -> MemoryGenerationTask:
    """在 generation 边界返回确定性的已接纳任务快照。"""
    return MemoryGenerationTask(
        task_id=f"memtask-{payload.topic_id}",
        topic_id=payload.topic_id,
        label=payload.topic_id,
        source=MemoryGenerationSource.SETTLE,
        belong_to=payload.belong_to,
        from_actor=system_actor_for_workspace(payload.belong_to),
    )


async def wait_until(condition, timeout: float = 2.0) -> None:
    """有界地等后台的维护做完：条件成立即返回，超时则失败。"""
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.01)


def append_to_topic(store, working_set, scope, topic_id: str, *messages: str) -> None:
    """不经过感知、直接把几轮写进话题并登记驻留：只测折叠、沉淀或写进展记录本身时，写入不会顺带
    开始一次命名。"""
    engine = MemoryPerceptionEngine(config=PerceptionEngineConfig())
    for message in messages:
        payload = turn_payload(message)
        store.append_interaction(
            scope.workspace_identity,
            topic_id,
            block=engine.build_block(payload, scope.actor_identity),
            interaction_id=f"i-{topic_id}-{message}",
            model_used=payload.model_used,
        )
    working_set.touch(scope.workspace_identity, topic_id)


async def apply_to_topic(topics: TopicServices, scope, topic_id: str, *messages: str) -> None:
    """经感知把几轮依次写进话题。"""
    for message in messages:
        await topics.perception.receive_interaction(
            turn_payload(message),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            target_topic_id=topic_id,
            interaction_id=f"i-{topic_id}-{message}",
        )


def named_topic(store, belong_to, topic_id: str) -> None:
    """建立一个已经命名的话题：它收到交互之后不再命名，只测写进展记录或折叠时用它。"""
    store.create(belong_to, topic_id=topic_id)
    store.append_named(belong_to, topic_id, title="发布", summary="讨论发布流程")


def topic_log_exists(tmp_path, topic_id: str) -> bool:
    return (tmp_path / "topics" / f"{topic_id}.jsonl").exists()


def topic_events(events: RecordingRuntimeEventSink) -> list[tuple[str, str | None, dict]]:
    """话题事件的类型、话题与 data，按发出顺序。"""
    return [
        (event.event_type, event.topic_id, event.data)
        for event in events.events
        if event.event_type.startswith("topic.")
    ]


# 按量触发的测试用的阈值：``medium_turn`` 的一轮连同回复约 107 token，一轮没超过，两轮超过。
VOLUME_TOKENS = 150


def medium_turn(letter: str) -> str:
    """约 100 token 的一条用户消息；不同的字母给出不同的交互 id。"""
    return letter * 200


__all__ = [
    "VOLUME_TOKENS",
    "FakeClock",
    "TopicServices",
    "accept_settlement_task",
    "append_to_topic",
    "apply_to_topic",
    "build_topic_harness",
    "make_topic_services",
    "medium_turn",
    "named_topic",
    "topic_events",
    "topic_log_exists",
    "topic_scope",
    "turn_payload",
    "wait_until",
]


@dataclass(frozen=True)
class OpenTopicServices:
    """经真实本地总线连到话题使魔的两个应用服务，及其背后的话题线程。"""

    thread: TopicThread
    familiar: TopicFamiliar
    bus: PatchouliBus
    submissions: InteractionSubmissionService
    topics: TopicManagementService


@asynccontextmanager
async def open_topic_services(
    root: Path,
    *,
    pool_capacity: int = 8,
    operation_limit: int = 256,
    topic_writer: Any = None,
    runtime_events: RuntimeEventPublisher | None = None,
) -> AsyncIterator[OpenTopicServices]:
    """开启真实的话题线程、命名与话题使魔，本地总线按生产的局部路由表挂载（中期记忆不装配）。

    关闭顺序同 Patchouli 停止：先等调用方已经离开的接收，再停命名，最后关闭话题线程。
    """
    thread = TopicThread(root, pool_capacity=pool_capacity, operation_limit=operation_limit)
    naming = TopicNaming(
        topic_thread=thread, topic_writer=topic_writer, runtime_events=runtime_events
    )
    familiar = TopicFamiliar(topic_thread=thread, naming=naming, runtime_events=runtime_events)
    bus = PatchouliBus()
    for route, handler in build_patchouli_route_bindings(
        Mock(topics=familiar, mid_term=None), Mock()
    ):
        bus.register(route, handler)
    await thread.start()
    try:
        yield OpenTopicServices(
            thread=thread,
            familiar=familiar,
            bus=bus,
            submissions=InteractionSubmissionService(bus=bus),
            topics=TopicManagementService(bus=bus),
        )
    finally:
        await familiar.close()
        await naming.close()
        await thread.close()
