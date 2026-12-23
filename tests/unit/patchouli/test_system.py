"""PatchouliSystem 作为独立入口：空实例的启停、健康状态，以及开馆中断后的收尾。"""

from __future__ import annotations

import asyncio

import pytest

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.config.patchouli import PatchouliConfig
from hivememory.core.contracts.route import Route
from hivememory.memory_library.library import MemoryLibrary
from hivememory.patchouli.system import PatchouliSystem

# 同一总线上其他使用方的路由。
NEIGHBOUR_PING: Route[[], str] = Route("test.neighbour.ping")


async def _pong() -> str:
    return "pong"


@pytest.fixture
def shared_bus() -> GlobalSystemBus:
    """已有其他使用方的总线；Patchouli 只是借用它。"""
    bus = GlobalSystemBus()
    bus.register(NEIGHBOUR_PING, _pong)
    return bus


@pytest.fixture
def library_steps(monkeypatch) -> list[str]:
    """按发生的先后记下书库的开闭。"""
    steps: list[str] = []

    def record(name: str) -> None:
        original = getattr(MemoryLibrary, name)

        async def step(self):
            steps.append(name)
            await original(self)

        monkeypatch.setattr(MemoryLibrary, name, step)

    record("open")
    record("close")
    return steps


@pytest.mark.asyncio
async def test_empty_instance_opens_and_closes_the_library(shared_bus, library_steps):
    """启动时开馆、停止时闭馆，运行中重复启动没有效果；公开契约没有处理者，不伪造回答。"""
    patchouli = PatchouliSystem(config=PatchouliConfig(), global_bus=shared_bus)

    await patchouli.start()
    await patchouli.start()

    assert library_steps == ["open"]
    assert await patchouli.health() == {"status": "empty"}
    assert shared_bus.list_routes() == [NEIGHBOUR_PING]

    await patchouli.stop()
    await patchouli.stop()

    assert library_steps == ["open", "close", "close"]
    assert await shared_bus.request(NEIGHBOUR_PING) == "pong"

    # 停止之后可以重新启动。
    await patchouli.start()
    await patchouli.stop()
    assert library_steps == ["open", "close", "close", "open", "close"]


@pytest.mark.parametrize("fault", ["failed", "cancelled"])
@pytest.mark.asyncio
async def test_interrupted_opening_still_closes_the_library(
    monkeypatch, shared_bus, library_steps, fault
):
    """开馆途中失败或被取消，传出原来的错误之前已经闭馆，借用的总线照常可用。"""
    opening = asyncio.Event()

    async def interrupted_open(self):
        opening.set()
        if fault == "failed":
            raise RuntimeError("open failed")
        await asyncio.Event().wait()

    monkeypatch.setattr(MemoryLibrary, "open", interrupted_open)
    patchouli = PatchouliSystem(config=PatchouliConfig(), global_bus=shared_bus)

    starting = asyncio.create_task(patchouli.start())
    await asyncio.wait_for(opening.wait(), timeout=5)
    if fault == "cancelled":
        starting.cancel()
    with pytest.raises(asyncio.CancelledError if fault == "cancelled" else RuntimeError):
        await starting

    assert library_steps == ["close"]
    assert await shared_bus.request(NEIGHBOUR_PING) == "pong"

    # 宿主收尾时还会再停止一次。
    await patchouli.stop()
    assert shared_bus.list_routes() == [NEIGHBOUR_PING]
