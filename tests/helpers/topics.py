"""话题测试的装配与辅助：可控时钟，按生产的局部路由表装配话题运行时、话题使魔与短期记忆的
``open_topic_services``（它交出经本地总线调用它们的应用服务），以及等短期记忆写成到某一轮的
``wait_for_progress``。"""

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import Mock

from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.core.models import ProgressEntry, WorkspaceIdentity
from hivememory.memory_library.short_term import ShortTermMemoryStore
from hivememory.patchouli.application import InteractionSubmissionService, TopicManagementService
from hivememory.patchouli.runtime.bus import PatchouliBus
from hivememory.patchouli.runtime.route_bindings import build_patchouli_route_bindings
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


@dataclass(frozen=True)
class OpenTopicServices:
    """经真实本地总线连到话题使魔的两个应用服务，及其背后的话题运行时。"""

    runtime: TopicRuntime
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
    short_term_runtime: ShortTermRuntime | None = None,
    short_term_writer: Any = None,
    clock: Callable[[], float] = time.time,
) -> AsyncIterator[OpenTopicServices]:
    """开启真实的话题运行时与话题使魔，本地总线按生产的局部路由表挂载（中期记忆不装配）。

    短期记忆写作的绑定与生产一样按 ``short_term_runtime`` 的开库结果与 ``short_term_writer`` 选择，没有
    给出运行时时按停用绑定；短期运行时的启停由调用方负责，挂载前应已启动。命名用 ``topic_writer``，与
    短期写作分开给出，只测写作的测试因此不必应付命名的模型调用。``clock`` 给出各轮的首次接收时间。退出时
    同 Patchouli 停止，关闭话题运行时。
    """
    runtime = TopicRuntime(
        root,
        pool_capacity=pool_capacity,
        operation_limit=operation_limit,
        topic_writer=topic_writer,
        runtime_events=runtime_events,
        clock=clock,
    )
    familiar = TopicFamiliar(runtime=runtime, runtime_events=runtime_events)
    bus = PatchouliBus()
    assembled = Mock(
        topics=familiar,
        short_term_runtime=short_term_runtime,
        topic_writer=short_term_writer,
        local_bus=bus,
        mid_term=None,
    )
    for route, handler in build_patchouli_route_bindings(assembled, Mock()):
        bus.register(route, handler)
    await runtime.start()
    try:
        yield OpenTopicServices(
            runtime=runtime,
            familiar=familiar,
            bus=bus,
            submissions=InteractionSubmissionService(bus=bus),
            topics=TopicManagementService(bus=bus),
        )
    finally:
        await runtime.close()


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


__all__ = ["FakeClock", "OpenTopicServices", "open_topic_services", "wait_for_progress"]
