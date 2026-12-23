"""PatchouliSystem 作为独立入口：模型就绪的回答、启停的先后，以及启动中断后的收尾。"""

from __future__ import annotations

import asyncio

import pytest

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.config.patchouli import PatchouliConfig
from hivememory.core.contracts.route import Route
from hivememory.memory_library.library import MemoryLibrary
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.patchouli.system import PatchouliSystem

MODEL_ROUTES = sorted(
    [
        PatchouliRoutes.WARMUP_MODELS,
        PatchouliRoutes.PREFETCH_MODELS,
        PatchouliRoutes.MODELS_READY,
        PatchouliRoutes.MODELS_FAILED,
    ]
)


# 同一总线上其他使用方的路由。
NEIGHBOUR_PING: Route[[], str] = Route("test.neighbour.ping")


async def _pong() -> str:
    return "pong"


@pytest.fixture
def watch_library(monkeypatch):
    """记下书库每次开闭的时刻，总线上还开放着哪些 Patchouli 路由。"""

    def watch(bus: GlobalSystemBus) -> list[tuple[str, list[str]]]:
        steps: list[tuple[str, list[str]]] = []

        def record(name: str) -> None:
            original = getattr(MemoryLibrary, name)

            async def step(self):
                steps.append((name, [r for r in bus.list_routes() if r in MODEL_ROUTES]))
                await original(self)

            monkeypatch.setattr(MemoryLibrary, name, step)

        record("open")
        record("close")
        return steps

    return watch


@pytest.mark.asyncio
async def test_running_instance_answers_only_the_model_routes():
    """没有装配能力时，模型就绪照常可查，且与健康状态一致；其余契约没有处理者，不伪造空结果。"""
    bus = GlobalSystemBus()
    patchouli = PatchouliSystem(config=PatchouliConfig(), global_bus=bus)
    assert bus.list_routes() == []

    await patchouli.start()

    assert bus.list_routes() == MODEL_ROUTES
    assert await bus.request(PatchouliRoutes.WARMUP_MODELS) is None
    assert await bus.request(PatchouliRoutes.PREFETCH_MODELS) is None
    assert await bus.request(PatchouliRoutes.MODELS_READY) is True
    assert await bus.request(PatchouliRoutes.MODELS_FAILED) == []
    assert await patchouli.health() == {"status": "empty", "models_ready": True}

    await patchouli.stop()

    assert bus.list_routes() == []


@pytest.mark.asyncio
async def test_routes_are_only_open_while_the_library_is(watch_library):
    """开馆在开放路由之前，撤销路由在闭馆之前；重复启动不再开馆，停止之后可以重新启动。"""
    bus = GlobalSystemBus()
    steps = watch_library(bus)
    patchouli = PatchouliSystem(config=PatchouliConfig(), global_bus=bus)

    await patchouli.start()
    await patchouli.start()
    assert steps == [("open", [])]

    await patchouli.stop()
    await patchouli.stop()
    assert steps == [("open", []), ("close", []), ("close", [])]

    await patchouli.start()
    assert bus.list_routes() == MODEL_ROUTES
    await patchouli.stop()
    assert bus.list_routes() == []


@pytest.mark.parametrize("fault", ["mount_failed", "open_cancelled"])
@pytest.mark.asyncio
async def test_interrupted_start_leaves_only_other_users_routes(monkeypatch, watch_library, fault):
    """挂载中途失败、开馆途中被取消，都撤销已挂载的路由并闭馆，借用的总线照常可用。"""
    routes_when_interrupted: list[str] = []
    opening = asyncio.Event()

    class FailingBus(GlobalSystemBus):
        def register(self, route, handler):
            super().register(route, handler)
            if route == PatchouliRoutes.MODELS_READY:
                # 与真实总线一致：处理者已经登记，之后解析签名时出错。
                routes_when_interrupted.extend(self.list_routes())
                raise RuntimeError("mount failed")

    async def block_opening(self):
        opening.set()
        await asyncio.Event().wait()

    if fault == "open_cancelled":
        monkeypatch.setattr(MemoryLibrary, "open", block_opening)
    bus = FailingBus()
    steps = watch_library(bus)
    bus.register(NEIGHBOUR_PING, _pong)
    patchouli = PatchouliSystem(config=PatchouliConfig(), global_bus=bus)

    if fault == "mount_failed":
        with pytest.raises(RuntimeError, match="mount failed"):
            await patchouli.start()
        assert PatchouliRoutes.WARMUP_MODELS in routes_when_interrupted
        assert PatchouliRoutes.MODELS_READY in routes_when_interrupted
    else:
        starting = asyncio.create_task(patchouli.start())
        await asyncio.wait_for(opening.wait(), timeout=5)
        starting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await starting

    assert bus.list_routes() == [NEIGHBOUR_PING]
    assert await bus.request(NEIGHBOUR_PING) == "pong"
    assert steps == [("open", []), ("close", [])]

    # 宿主收尾时还会再停止一次。
    await patchouli.stop()
    assert bus.list_routes() == [NEIGHBOUR_PING]
