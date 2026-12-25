"""PatchouliSystem 作为独立入口：空实例与装配了图纸的实例怎样启停，以及启动中断后的收尾。"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.config.patchouli import PatchouliConfig
from hivememory.core.contracts.route import Route
from hivememory.core.errors import StorageReadError
from hivememory.core.models import OMNI_DOLL_PROFILE, AgentProfile
from hivememory.memory_library.library import MemoryLibrary
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.patchouli.runtime import PatchouliRuntime
from hivememory.patchouli.system import PatchouliSystem

# 同一总线上其他使用方的路由。
NEIGHBOUR_PING: Route[[], str] = Route("test.neighbour.ping")


# 装配了图纸业务时开放的公开路由。
PROFILE_ROUTES = [
    PatchouliRoutes.AGENT_PROFILE_CREATE,
    PatchouliRoutes.AGENT_PROFILE_UPDATE,
    PatchouliRoutes.AGENT_PROFILE_LIST,
    PatchouliRoutes.AGENT_PROFILE_DELETE,
    PatchouliRoutes.GET_AGENT_PROFILE,
]


async def _pong() -> str:
    return "pong"


@pytest.fixture
def profile_root(tmp_path) -> Path:
    """图纸目录，还不存在。"""
    return tmp_path / "agent_profiles"


@pytest.fixture
def profile_config(profile_root) -> PatchouliConfig:
    """只启用图纸业务。"""
    return PatchouliConfig.model_validate(
        {
            "agent_profiles": {"enabled": True},
            "memory_library": {"agent_profiles": {"root_dir": str(profile_root)}},
        }
    )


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


@pytest.mark.asyncio
async def test_public_routes_are_served_only_while_the_library_is_open(
    monkeypatch, shared_bus, profile_config
):
    """开馆之后才挂载，闭馆之前先撤下；同一实例可以重新启动，健康状态随之变化。"""
    routes_at: list[tuple[str, list[str]]] = []

    def record(name: str) -> None:
        original = getattr(MemoryLibrary, name)

        async def step(self):
            routes_at.append((name, shared_bus.list_routes()))
            await original(self)

        monkeypatch.setattr(MemoryLibrary, name, step)

    record("open")
    record("close")
    patchouli = PatchouliSystem(config=profile_config, global_bus=shared_bus)
    assert await patchouli.health() == {"status": "stopped"}

    for _ in range(2):
        await patchouli.start()
        assert shared_bus.list_routes() == sorted([*PROFILE_ROUTES, NEIGHBOUR_PING])
        assert await patchouli.health() == {"status": "ok"}
        assert await shared_bus.request(PatchouliRoutes.GET_AGENT_PROFILE, None) == (
            OMNI_DOLL_PROFILE
        )
        await patchouli.stop()
        assert await patchouli.health() == {"status": "stopped"}

    assert routes_at == [("open", [NEIGHBOUR_PING]), ("close", [NEIGHBOUR_PING])] * 2
    with pytest.raises(KeyError, match="not registered"):
        await shared_bus.request(PatchouliRoutes.GET_AGENT_PROFILE, None)


@pytest.mark.asyncio
async def test_profile_directory_is_touched_only_by_requests(
    shared_bus, profile_config, profile_root
):
    """构造、启动与停止都不访问图纸目录：目录不可用时照常启停，到读取时才报告存储故障。"""
    profile_root.write_text("这个位置不是目录", encoding="utf-8")
    patchouli = PatchouliSystem(config=profile_config, global_bus=shared_bus)

    await patchouli.start()
    with pytest.raises(StorageReadError):
        await shared_bus.request(PatchouliRoutes.GET_AGENT_PROFILE, "reviewer")
    await patchouli.stop()

    profile_root.unlink()
    await patchouli.start()
    await patchouli.stop()
    assert not profile_root.exists()


@pytest.mark.parametrize(
    ("enabled", "routes"),
    [
        ((), []),
        (("agent_profiles",), PROFILE_ROUTES),
        (("topics",), [PatchouliRoutes.TOPIC_RECEIVE]),
        (("agent_profiles", "topics"), [*PROFILE_ROUTES, PatchouliRoutes.TOPIC_RECEIVE]),
    ],
    ids=["none", "profiles", "topics", "both"],
)
def test_each_business_opens_only_its_own_routes(enabled, routes):
    """业务各自启用，互不带动；两级处理者的参数标注都能解析，类型不符的请求在总线上就被拒绝。"""
    runtime = PatchouliRuntime(
        PatchouliConfig.model_validate({name: {"enabled": True} for name in enabled})
    )
    public_bus = GlobalSystemBus()
    for route, handler in runtime.public_routes:
        public_bus.register(route, handler)

    assert public_bus.list_routes() == sorted(routes)
    assert public_bus.list_unresolved_routes() == []
    assert runtime.local_bus.list_unresolved_routes() == []


@pytest.mark.asyncio
async def test_occupied_route_fails_the_start_and_keeps_its_handler(
    shared_bus, library_steps, profile_config
):
    """同名路由已有处理者时启动失败：一条也不挂载，之后再停止也不撤下别人的路由。"""

    async def occupant(agent_alias: str | None) -> AgentProfile:
        return AgentProfile(agent_id="occupant")

    shared_bus.register(PatchouliRoutes.GET_AGENT_PROFILE, occupant)
    routes_before = shared_bus.list_routes()
    patchouli = PatchouliSystem(config=profile_config, global_bus=shared_bus)

    with pytest.raises(RuntimeError, match=PatchouliRoutes.GET_AGENT_PROFILE):
        await patchouli.start()
    assert library_steps == ["open", "close"]

    await patchouli.stop()
    assert shared_bus.list_routes() == routes_before
    resolved = await shared_bus.request(PatchouliRoutes.GET_AGENT_PROFILE, None)
    assert resolved.agent_id == "occupant"


@pytest.mark.asyncio
async def test_interrupted_mounting_withdraws_every_route_of_this_start(
    monkeypatch, shared_bus, library_steps, profile_config
):
    """挂载到最后一条时出错，这条路由已经写入总线：前后几条一起撤下，再闭馆。"""
    register = shared_bus.register

    def fail_on_the_last(route, handler):
        register(route, handler)
        if len(shared_bus.list_routes()) == len(PROFILE_ROUTES) + 1:
            raise RuntimeError("mount failed")

    monkeypatch.setattr(shared_bus, "register", fail_on_the_last)
    patchouli = PatchouliSystem(config=profile_config, global_bus=shared_bus)

    with pytest.raises(RuntimeError, match="mount failed"):
        await patchouli.start()

    assert library_steps == ["open", "close"]
    assert shared_bus.list_routes() == [NEIGHBOUR_PING]
    assert await shared_bus.request(NEIGHBOUR_PING) == "pong"


@pytest.mark.parametrize("fault", ["failed", "cancelled"])
@pytest.mark.asyncio
async def test_interrupted_opening_still_closes_the_library(
    monkeypatch, shared_bus, library_steps, profile_config, fault
):
    """开馆途中失败或被取消，传出原来的错误之前已经闭馆，没有挂载过路由，借用的总线照常可用。"""
    opening = asyncio.Event()

    async def interrupted_open(self):
        opening.set()
        if fault == "failed":
            raise RuntimeError("open failed")
        await asyncio.Event().wait()

    monkeypatch.setattr(MemoryLibrary, "open", interrupted_open)
    patchouli = PatchouliSystem(config=profile_config, global_bus=shared_bus)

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


@pytest.mark.asyncio
async def test_failed_cleanup_does_not_replace_the_original_error(
    monkeypatch, caplog, shared_bus, profile_config
):
    """启动失败后闭馆又出错：传出的仍是启动的错误，收尾的错误单独记入日志。"""

    async def fail_open(self):
        raise RuntimeError("open failed")

    async def fail_close(self):
        raise RuntimeError("close failed")

    monkeypatch.setattr(MemoryLibrary, "open", fail_open)
    monkeypatch.setattr(MemoryLibrary, "close", fail_close)
    patchouli = PatchouliSystem(config=profile_config, global_bus=shared_bus)

    with pytest.raises(RuntimeError, match="open failed"):
        await patchouli.start()

    logged = [str(record.exc_info[1]) for record in caplog.records if record.exc_info]
    assert logged == ["close failed"]
