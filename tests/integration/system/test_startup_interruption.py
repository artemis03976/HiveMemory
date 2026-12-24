"""生产组合根装配的宿主启动中断后，真实的路由、调度器、订阅与共享资源都已归还。"""

from __future__ import annotations

import asyncio

import pytest

from hivememory.alice.system import AliceSystem
from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.components.scheduler.global_scheduler import GlobalMaintenanceScheduler
from hivememory.config.app import HiveMemoryConfig
from hivememory.gateway.contracts import GatewayPublicRoutes
from hivememory.memory_library.library import MemoryLibrary
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.system.system import HiveMemorySystem

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("fault", ["alice_failed", "alice_cancelled", "scheduler_failed"])
@pytest.mark.asyncio
async def test_interrupted_start_returns_every_resource(monkeypatch, tmp_path, fault):
    """Alice 启动后失败、启动途中被取消、调度器开始运行后失败，都不需要调用方再停止一次。"""
    bus = GlobalSystemBus()
    monkeypatch.setattr("hivememory.system.assembler.GlobalSystemBus", lambda: bus)
    start_alice = AliceSystem.start
    start_scheduler = GlobalMaintenanceScheduler.start
    interrupted = asyncio.Event()
    routes_when_interrupted: list[str] = []
    close_library = MemoryLibrary.close
    library_closed_after_interruption: list[bool] = []

    async def record_closing(self):
        library_closed_after_interruption.append(interrupted.is_set())
        await close_library(self)

    monkeypatch.setattr(MemoryLibrary, "close", record_closing)

    def interrupt():
        routes_when_interrupted.extend(bus.list_routes())
        interrupted.set()

    async def fail_alice(self):
        await start_alice(self)
        interrupt()
        raise RuntimeError("alice failed")

    async def block_alice(self):
        await start_alice(self)
        interrupt()
        await asyncio.Event().wait()

    def fail_scheduler(self):
        start_scheduler(self)
        interrupt()
        raise RuntimeError("scheduler failed")

    if fault == "scheduler_failed":
        monkeypatch.setattr(GlobalMaintenanceScheduler, "start", fail_scheduler)
    else:
        monkeypatch.setattr(
            AliceSystem, "start", fail_alice if fault == "alice_failed" else block_alice
        )

    system = HiveMemorySystem.build(
        config=HiveMemoryConfig(
            runtime_events={"enabled": False},
            patchouli={
                "agent_profiles": {"enabled": True},
                "memory_library": {"agent_profiles": {"root_dir": str(tmp_path / "profiles")}},
            },
        )
    )
    other_tasks = asyncio.all_tasks()
    starting = asyncio.create_task(system.start())
    await asyncio.wait_for(interrupted.wait(), timeout=5)
    if fault == "alice_cancelled":
        starting.cancel()
    with pytest.raises(asyncio.CancelledError if fault == "alice_cancelled" else RuntimeError):
        await starting

    # 中断之前 Gateway 与 Patchouli 都已挂载，收尾之后总线上什么都不剩，书库也已闭馆。
    assert {GatewayPublicRoutes.PROCESS, PatchouliRoutes.GET_AGENT_PROFILE} <= set(
        routes_when_interrupted
    )
    assert library_closed_after_interruption == [True]
    assert (bus.list_routes(), bus.list_events()) == ([], [])
    assert asyncio.all_tasks() <= other_tasks
    assert system.access_gateway.is_closed is True
    assert system.workspace_read_view.is_closed is True
    assert system._workspace_asset_store.is_closed is True
