"""话题测试的装配与辅助：可控时钟，按生产的次序启停话题运行时与书库的 ``start_topic_runtime`` 与
``stop_topic_runtime``，按生产的局部路由表装配话题运行时、话题使魔与短期记忆的
``open_topic_services``（它交出经本地总线调用它们的应用服务），等短期记忆写成到某一轮的
``wait_for_progress``，构造一次话题读取结果的 ``make_topic_reading``，以及话题池列表一项的
``make_topic_list_item``。"""

import asyncio
import time
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import Mock

from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.core.models import (
    Interaction,
    ProgressEntry,
    Topic,
    TopicInteraction,
    TopicListItem,
    TopicOverview,
    TopicReading,
    TopicReadTarget,
    TopicTurnExcerpt,
    WorkspaceIdentity,
)
from hivememory.memory_library import MemoryLibrary
from hivememory.memory_library.short_term import ShortTermMemoryStore
from hivememory.memory_library.topics import FileTopicStorage, TopicStore
from hivememory.patchouli.application import InteractionSubmissionService, TopicManagementService
from hivememory.patchouli.runtime.bus import PatchouliBus
from hivememory.patchouli.runtime.route_bindings import build_patchouli_route_bindings
from hivememory.patchouli.services.short_term import ShortTermFamiliar
from hivememory.patchouli.services.topics import TopicFamiliar
from hivememory.patchouli.short_term.runtime import ShortTermRuntime
from hivememory.patchouli.topics.runtime import TopicRuntime


class FakeClock:
    """可控单调时钟：由测试手动推进，替代真实时间。"""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


async def start_topic_runtime(runtime: TopicRuntime, library: MemoryLibrary) -> None:
    """开启话题线程，在线程上开馆，再开始接受操作。"""
    runtime.start()
    await library.open(on_topic_thread=runtime.execute_on_thread)
    runtime.accept_operations()


async def stop_topic_runtime(runtime: TopicRuntime, library: MemoryLibrary) -> None:
    """收尾，在话题线程上闭馆，再退出线程；可以重复调用。"""
    await runtime.drain()
    await library.close(on_topic_thread=runtime.execute_on_thread)
    runtime.close()


@dataclass(frozen=True)
class OpenTopicServices:
    """经真实本地总线连到话题使魔的两个应用服务，及其背后的话题库、话题运行时与短期使魔。

    ``store`` 只能在话题线程上使用，经 ``runtime.run`` 访问。
    """

    store: TopicStore
    runtime: TopicRuntime
    familiar: TopicFamiliar
    bus: PatchouliBus
    submissions: InteractionSubmissionService
    topics: TopicManagementService
    short_term: ShortTermFamiliar


@asynccontextmanager
async def open_topic_services(
    root: Path,
    *,
    pool_capacity: int = 8,
    operation_limit: int = 256,
    topic_writer: Any = None,
    runtime_events: RuntimeEventPublisher | None = None,
    short_term_store: ShortTermMemoryStore | None = None,
    short_term_writer: Any = None,
    clock: Callable[[], float] = time.time,
) -> AsyncIterator[OpenTopicServices]:
    """开启真实的话题运行时与话题使魔，本地总线按生产的局部路由表挂载（中期记忆不装配）。

    与生产相同的分工：像 Patchouli 运行时一样始终装配短期使魔，给了 ``short_term_store`` 时由书库开闭它、
    并装配短期运行时，它与 ``short_term_writer`` 缺少时由使魔按原因拒绝；像 Patchouli 系统一样在开馆
    之后、短期能加工时启动消费者，退出时先关闭短期运行时，再收尾话题运行时并闭馆。命名用
    ``topic_writer``，与短期写作分开给出，只测写作的测试因此不必应付命名的模型调用。``clock`` 给出各轮的
    首次接收时间。
    """
    store = TopicStore(FileTopicStorage(root), clock=clock)
    library = MemoryLibrary(topics=store, short_term=short_term_store)
    runtime = TopicRuntime(
        store=store, pool_capacity=pool_capacity, operation_limit=operation_limit
    )
    familiar = TopicFamiliar(
        store=store, runtime=runtime, topic_writer=topic_writer, runtime_events=runtime_events
    )
    bus = PatchouliBus()
    short_term_runtime = ShortTermRuntime() if short_term_store is not None else None
    short_term = ShortTermFamiliar(
        store=short_term_store, runtime=short_term_runtime, topic_writer=short_term_writer, bus=bus
    )
    assembled = Mock(
        topics=familiar,
        short_term_runtime=short_term_runtime,
        short_term=short_term,
        local_bus=bus,
        mid_term=None,
    )
    try:
        await start_topic_runtime(runtime, library)
        if short_term.processing_unavailable_reason is None:
            assert short_term_runtime is not None
            short_term_runtime.serve(short_term.write_progress_entry)
        for route, handler in build_patchouli_route_bindings(assembled, Mock()):
            bus.register(route, handler)
        yield OpenTopicServices(
            store=store,
            runtime=runtime,
            familiar=familiar,
            bus=bus,
            submissions=InteractionSubmissionService(bus=bus),
            topics=TopicManagementService(bus=bus),
            short_term=short_term,
        )
    finally:
        if short_term_runtime is not None:
            await short_term_runtime.close()
        await stop_topic_runtime(runtime, library)


async def wait_for_progress(
    store: ShortTermMemoryStore,
    belong_to: WorkspaceIdentity,
    topic_id: str,
    last_position: int,
    *,
    timeout: float = 5.0,
) -> tuple[ProgressEntry, ...]:
    """轮询短期库，等话题的末条写到 ``last_position``，交回这时的全部进展；超时则失败。"""
    async with asyncio.timeout(timeout):
        while True:
            entries = await store.list_entries(belong_to, topic_id)
            if entries and entries[-1].last_position == last_position:
                return entries
            await asyncio.sleep(0.01)


def make_topic_reading(
    *,
    workspace_identity: WorkspaceIdentity,
    topic_id: str = "topic-1",
    title: str = "话题",
    summary: str = "",
    interactions: Sequence[Interaction] = (),
    first_position: int = 1,
    count: int | None = None,
    browse: tuple[int, int] | None = None,
) -> TopicReading:
    """一次话题读取的结果：``interactions`` 从 ``first_position`` 起依次排在时间线上。

    ``count`` 是取材时话题的轮数，缺省为最后一轮的位置；``browse`` 给出浏览的首末轮，缺省为打开。
    """
    last_position = first_position + len(interactions) - 1
    target = (
        TopicReadTarget(topic_id=topic_id, mode="open")
        if browse is None
        else TopicReadTarget(topic_id=topic_id, mode="browse", first=browse[0], last=browse[1])
    )
    overview = TopicOverview(
        topic=Topic(
            topic_id=topic_id,
            workspace_identity=workspace_identity,
            created_at=1.0,
            topic_title=title,
            topic_summary=summary,
        ),
        interaction_count=last_position if count is None else count,
        last_received_at=None,
        named=True,
    )
    placed = tuple(
        TopicInteraction(
            topic_id=topic_id, position=position, received_at=float(position), interaction=turn
        )
        for position, turn in enumerate(interactions, start=first_position)
    )
    return TopicReading(target=target, overview=overview, interactions=placed)


__all__ = [
    "FakeClock",
    "OpenTopicServices",
    "make_topic_reading",
    "open_topic_services",
    "start_topic_runtime",
    "stop_topic_runtime",
    "wait_for_progress",
]


def make_topic_list_item(
    topic_id: str,
    *,
    workspace_identity: WorkspaceIdentity,
    title: str = "话题",
    summary: str = "",
    interaction_count: int = 0,
    last_turn_excerpt: TopicTurnExcerpt | None = None,
    progress_count: int | None = 0,
    latest_progress: str | None = None,
) -> TopicListItem:
    """话题池列表中的一项：话题建立于固定时刻，末轮的接收时间取轮数，空话题没有末轮。"""
    topic = Topic(
        topic_id=topic_id,
        workspace_identity=workspace_identity,
        created_at=1_700_000_000.0,
        topic_title=title,
        topic_summary=summary,
    )
    return TopicListItem(
        overview=TopicOverview(
            topic=topic,
            interaction_count=interaction_count,
            last_received_at=float(interaction_count) if interaction_count else None,
            named=True,
        ),
        last_turn_excerpt=last_turn_excerpt,
        progress_count=progress_count,
        latest_progress=latest_progress,
    )
