"""系统生命周期测试：启动与停止的步骤，以及停止时各步的先后。"""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.components.events.bus import NullRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.components.scheduler.global_scheduler import GlobalMaintenanceScheduler
from hivememory.config.workspace import WorkspaceSessionConfig
from hivememory.system.assembler import (
    _RegistriesBundle,
    _RuntimeBundle,
    _ServicesBundle,
    _SubsystemBundle,
)
from hivememory.system.system import HiveMemorySystem
from hivememory.workspace.assets.store import InMemoryWorkspaceAssetStore
from hivememory.workspace.authentication import ActorAuthenticationGateway
from hivememory.workspace.sessions import ConversationSessionService
from tests.helpers.workspace import (
    make_workspace_read_view,
)


@pytest.fixture
def mock_patchouli():
    """系统生命周期眼中的 Patchouli：一个有名字、能启动、停止与报告健康的子系统。"""
    patchouli = MagicMock()
    patchouli.name = "patchouli"
    patchouli.start = AsyncMock()
    patchouli.stop = AsyncMock()
    patchouli.health = AsyncMock(return_value={"status": "ok"})
    return patchouli


@pytest.fixture
def global_bus():
    return GlobalSystemBus()


@pytest.fixture
def scheduler():
    return GlobalMaintenanceScheduler(tick_seconds=0.05, shutdown_wait_seconds=0.5)


@pytest.fixture
def system_factory(mock_patchouli, global_bus, scheduler):
    def _build(**kwargs):
        process_service = kwargs.pop("process_service", MagicMock(shutdown=AsyncMock()))
        agent_service = kwargs.pop("agent_service", MagicMock())
        alice = kwargs.pop("alice", MagicMock())
        gateway = kwargs.pop("gateway", MagicMock())
        gateway.name = "gateway"
        gateway.start = AsyncMock()
        gateway.stop = AsyncMock()
        gateway.health = AsyncMock(return_value={"status": "ok"})
        alice.name = "alice"
        alice.start = AsyncMock()
        alice.stop = AsyncMock()
        alice.health = AsyncMock(return_value={"status": "ok"})
        runtime_event_sink = NullRuntimeEventSink()
        runtime = _RuntimeBundle(
            global_bus=global_bus,
            scheduler=scheduler,
            workspace_asset_store=InMemoryWorkspaceAssetStore(),
            workspace_read_view=make_workspace_read_view(),
            sessions=ConversationSessionService(WorkspaceSessionConfig()),
            event_bus=None,
            event_publisher=RuntimeEventPublisher(runtime_event_sink),
        )
        registries = _RegistriesBundle(
            provider_registry=MagicMock(),
            model_registry=MagicMock(),
        )
        subsystems = _SubsystemBundle(
            gateway=gateway,
            patchouli=mock_patchouli,
            alice=alice,
        )
        services = _ServicesBundle(
            process=process_service,
            operation_entry=MagicMock(),
            root_agent=agent_service,
            root_session=object(),  # type: ignore[arg-type]
            root_access=MagicMock(),
            root_workspace_assets=MagicMock(),
            plugins=MagicMock(),
        )
        return HiveMemorySystem(
            config=MagicMock(),
            runtime=runtime,
            registries=registries,
            subsystems=subsystems,
            services=services,
            access_gateway=MagicMock(spec=ActorAuthenticationGateway),
            principal_registry=MagicMock(),
        )

    return _build


class TestHiveMemorySystemLifecycle:
    @pytest.mark.asyncio
    async def test_start_starts_global_scheduler(self, system_factory, scheduler):
        system = system_factory()

        await system.start()
        try:
            assert scheduler.is_running
        finally:
            # 清理真实启动的后台调度循环
            await system.stop()

    @pytest.mark.asyncio
    async def test_stop_stops_scheduler_and_runtime(self, system_factory, scheduler):
        system = system_factory()

        await system.start()
        await system.stop()

        assert not scheduler.is_running

    @pytest.mark.asyncio
    async def test_stop_shuts_down_the_process_service_before_patchouli(
        self, system_factory, mock_patchouli
    ):
        """任务进程在关闭中提交的交互仍有处理者：进程服务关闭之后才停止 Patchouli。"""
        order = []
        mock_patchouli.stop = AsyncMock(side_effect=lambda: order.append("patchouli.stop"))
        process_service = MagicMock(
            shutdown=AsyncMock(side_effect=lambda: order.append("process_service.shutdown"))
        )
        system = system_factory(process_service=process_service)

        await system.start()
        await system.stop()

        assert order == ["process_service.shutdown", "patchouli.stop"]

    @pytest.mark.asyncio
    async def test_cancelled_stop_reports_the_cancellation_over_an_earlier_error(
        self, system_factory, mock_patchouli
    ):
        """Alice 已报错、随后等待 Patchouli 时被取消：调用方收到取消，Patchouli 之后的资源保留。"""
        alice = MagicMock()
        system = system_factory(alice=alice)
        alice.stop = AsyncMock(side_effect=RuntimeError("alice boom"))
        waiting = asyncio.Event()

        async def wait_forever():
            waiting.set()
            await asyncio.Event().wait()

        mock_patchouli.stop = wait_forever
        await system.start()
        stopping = asyncio.create_task(system.stop())
        await asyncio.wait_for(waiting.wait(), timeout=5)
        stopping.cancel()

        with pytest.raises(asyncio.CancelledError):
            await stopping

        assert system.workspace_read_view.is_closed is False

    @pytest.mark.asyncio
    async def test_stop_without_start_is_noop(self, system_factory, mock_patchouli):
        system = system_factory()
        await system.stop()
        mock_patchouli.stop.assert_not_awaited()
