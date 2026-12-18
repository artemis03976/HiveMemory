"""话题测试的装配与辅助：可控时钟，以及按生产的局部路由表装配话题运行时与话题使魔的
``open_topic_services``，它交出经本地总线调用它们的应用服务。"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import Mock

from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.patchouli.application import InteractionSubmissionService, TopicManagementService
from hivememory.patchouli.runtime.bus import PatchouliBus
from hivememory.patchouli.runtime.route_bindings import build_patchouli_route_bindings
from hivememory.patchouli.services.topics import TopicFamiliar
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
) -> AsyncIterator[OpenTopicServices]:
    """开启真实的话题运行时与话题使魔，本地总线按生产的局部路由表挂载（中期记忆不装配）。

    退出时同 Patchouli 停止，关闭话题运行时。
    """
    runtime = TopicRuntime(
        root,
        pool_capacity=pool_capacity,
        operation_limit=operation_limit,
        topic_writer=topic_writer,
        runtime_events=runtime_events,
    )
    familiar = TopicFamiliar(runtime=runtime, runtime_events=runtime_events)
    bus = PatchouliBus()
    for route, handler in build_patchouli_route_bindings(
        Mock(topics=familiar, mid_term=None), Mock()
    ):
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


__all__ = ["FakeClock", "OpenTopicServices", "open_topic_services"]
