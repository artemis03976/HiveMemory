"""HiveMemorySystem 门面委托测试"""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.components.events.bus import RecordingRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.components.scheduler.global_scheduler import GlobalMaintenanceScheduler
from hivememory.config.workspace import WorkspaceSessionConfig
from hivememory.core.contracts.runtime_events import RuntimeEventType
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.system.application.readiness_service import SystemReadinessService
from hivememory.system.assembler import (
    _RegistriesBundle,
    _RuntimeBundle,
    _ServicesBundle,
    _SubsystemBundle,
)
from hivememory.system.system import HiveMemorySystem
from hivememory.workspace.assets.store import InMemoryWorkspaceAssetStore
from hivememory.workspace.authentication import ActorAuthenticationGateway
from hivememory.workspace.capability.root.topic import RootTopicService
from hivememory.workspace.process import TaskProcessService
from hivememory.workspace.sessions import ConversationSessionService
from tests.helpers.workspace import (
    make_access_composition,
    make_actor_access_record,
    make_workspace_read_view,
)


@pytest.fixture
def mock_patchouli():
    p = MagicMock()
    p.name = "patchouli"
    p.runtime = MagicMock()
    p.runtime.is_models_ready.return_value = True
    p.runtime.warmup_models = AsyncMock()
    p.health = AsyncMock(return_value={"status": "ok", "models_ready": True})
    p.start = AsyncMock()
    p.stop = AsyncMock()
    p.runtime.storage = MagicMock()
    p.service = MagicMock()
    return p


@pytest.fixture
def recorded_events():
    """记录系统生命周期事件的 sink，经组装根的 publisher 写入。"""
    return RecordingRuntimeEventSink()


@pytest.fixture
def system(mock_patchouli, recorded_events):
    config = MagicMock()
    global_bus = GlobalSystemBus()
    scheduler = GlobalMaintenanceScheduler(tick_seconds=0.05, shutdown_wait_seconds=0.5)
    alice = MagicMock()
    alice.name = "alice"
    alice.start = AsyncMock()
    alice.stop = AsyncMock()
    alice.health = AsyncMock(return_value={"status": "ok"})
    gateway = MagicMock()
    gateway.name = "gateway"
    gateway.start = AsyncMock()
    gateway.stop = AsyncMock()
    gateway.health = AsyncMock(return_value={"status": "ok"})
    process_service = MagicMock(spec=TaskProcessService)
    import_bus_service = MagicMock()
    import_bus_service.shutdown = AsyncMock(return_value={"waited_requests": 0})
    memory_service = MagicMock()
    memory_task_service = MagicMock()
    agent_service = MagicMock()
    runtime_events = recorded_events
    # 访问控制组合：Topic 能力服务的操作授权经共享操作授权者完成；
    # 门面的认证网关以替身注入。
    access_composition = make_access_composition(
        [make_actor_access_record(owner_user_id="u1", agent_id="system")]
    )
    topic_service = RootTopicService(
        global_bus=global_bus,
        operation_authorizer=access_composition.authorizer,
    )
    readiness_service = MagicMock(spec=SystemReadinessService)

    runtime = _RuntimeBundle(
        global_bus=global_bus,
        scheduler=scheduler,
        workspace_asset_store=InMemoryWorkspaceAssetStore(),
        workspace_read_view=make_workspace_read_view(),
        sessions=ConversationSessionService(WorkspaceSessionConfig()),
        event_bus=None,
        event_publisher=RuntimeEventPublisher(runtime_events),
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
        import_bus=import_bus_service,
        operation_entry=MagicMock(),
        root_memory=memory_service,
        root_memory_task=memory_task_service,
        root_agent=agent_service,
        root_session=object(),  # type: ignore[arg-type]
        root_access=MagicMock(),
        root_topic=topic_service,
        readiness=readiness_service,
        root_workspace_assets=MagicMock(),
        plugins=MagicMock(),
    )

    system = HiveMemorySystem(
        config=config,
        runtime=runtime,
        registries=registries,
        subsystems=subsystems,
        services=services,
        access_gateway=MagicMock(spec=ActorAuthenticationGateway),
        principal_registry=MagicMock(),
    )
    return system


def _record_stops(system) -> list[str]:
    """按先后记下各组件收到的停止请求，调度器照常真实停止。"""
    stopped: list[str] = []
    stop_scheduler = system._scheduler.stop

    async def record_scheduler():
        stopped.append("scheduler")
        await stop_scheduler()

    system._scheduler.stop = record_scheduler
    system._import_bus_service.shutdown.side_effect = lambda: stopped.append("import_bus")
    system._process_service.shutdown.side_effect = lambda: stopped.append("process_service")
    system._alice.stop.side_effect = lambda: stopped.append("alice")
    system._patchouli.stop.side_effect = lambda: stopped.append("patchouli")
    system._gateway.stop.side_effect = lambda: stopped.append("gateway")
    return stopped


class TestHiveMemorySystem:
    @pytest.mark.asyncio
    async def test_start_emits_system_lifecycle_events(self, system, recorded_events):
        system._scheduler.start = MagicMock()

        await system.start()

        events = recorded_events.events
        assert [event.event_type for event in events] == [
            RuntimeEventType.SYSTEM_STARTING,
            RuntimeEventType.SYSTEM_READY,
        ]
        assert events[0].status == "starting"
        assert events[0].source == "system"
        assert events[0].subsystem == "system"
        assert events[0].component == "hivememory_system"
        assert events[1].status == "ready"
        assert events[1].data["completed_steps"] == [
            "gateway.start",
            "patchouli.start",
            "alice.start",
            "scheduler.start",
        ]
        assert isinstance(events[1].data["duration_ms"], float)

    @pytest.mark.asyncio
    async def test_start_failure_emits_failed_lifecycle_event(self, system, recorded_events):
        system._scheduler.start = MagicMock()
        system._alice.start = AsyncMock(side_effect=RuntimeError("boom"))

        with pytest.raises(RuntimeError, match="boom"):
            await system.start()

        events = recorded_events.events
        assert [event.event_type for event in events] == [
            RuntimeEventType.SYSTEM_STARTING,
            RuntimeEventType.SYSTEM_START_FAILED,
        ]
        failed = events[-1]
        assert failed.status == "failed"
        assert failed.severity == "error"
        assert failed.reason == "start_step_failed"
        assert failed.data["completed_steps"] == [
            "gateway.start",
            "patchouli.start",
        ]
        assert failed.data["failed_step"] == "alice.start"
        assert failed.data["error_class"] == "RuntimeError"
        assert "boom" not in failed.model_dump_json()
        assert system._started is False

    @pytest.mark.asyncio
    async def test_start_failure_stops_entered_components_and_releases_the_rest(self, system):
        """Alice 启动失败：连同它在内逆序停止，没有进入启动的调度器不收到停止请求。"""
        stopped = _record_stops(system)
        system._alice.start = AsyncMock(side_effect=RuntimeError("boom"))

        with pytest.raises(RuntimeError, match="boom"):
            await system.start()

        assert stopped == ["import_bus", "process_service", "alice", "patchouli", "gateway"]
        system._access_gateway.close.assert_called_once_with()
        assert system.workspace_read_view.is_closed is True
        assert system._workspace_asset_store.is_closed is True

        # 已经收尾的实例再停止一次不重复释放，也不能重新启动。
        await system.stop()
        assert len(stopped) == 5
        with pytest.raises(RuntimeError, match="重启必须重新装配"):
            await system.start()

    @pytest.mark.asyncio
    async def test_scheduler_failing_after_it_runs_is_stopped_first(self, system, recorded_events):
        """调度器已经开始运行才抛错：它也算进入启动，最先停止，不留下调度循环。"""
        stopped = _record_stops(system)
        scheduler = system._scheduler
        start_scheduler = scheduler.start

        def start_then_fail():
            start_scheduler()
            raise RuntimeError("scheduler boom")

        scheduler.start = start_then_fail

        with pytest.raises(RuntimeError, match="scheduler boom"):
            await system.start()

        assert stopped[0] == "scheduler"
        assert scheduler.is_running is False
        failed = recorded_events.events[-1]
        assert failed.event_type == RuntimeEventType.SYSTEM_START_FAILED
        assert failed.data["failed_step"] == "scheduler.start"

    @pytest.mark.asyncio
    async def test_cancelled_start_cleans_up_and_stays_cancelled(self, system, recorded_events):
        """启动被取消时与启动失败同样收尾，调用方收到的仍是取消。"""
        stopped = _record_stops(system)
        entered = asyncio.Event()

        async def wait_forever():
            entered.set()
            await asyncio.Event().wait()

        system._alice.start = wait_forever
        starting = asyncio.create_task(system.start())
        await asyncio.wait_for(entered.wait(), timeout=5)
        starting.cancel()

        with pytest.raises(asyncio.CancelledError):
            await starting

        assert stopped == ["import_bus", "process_service", "alice", "patchouli", "gateway"]
        assert system._workspace_asset_store.is_closed is True
        failed = recorded_events.events[-1]
        assert failed.event_type == RuntimeEventType.SYSTEM_START_FAILED
        assert (failed.data["failed_step"], failed.data["error_class"]) == (
            "alice.start",
            "CancelledError",
        )

    @pytest.mark.asyncio
    async def test_cleanup_error_does_not_replace_the_start_failure(self, system, caplog):
        """收尾中的错误只留下日志：传出的仍是启动失败，其余清理照常完成。"""
        stopped = _record_stops(system)
        system._alice.start = AsyncMock(side_effect=RuntimeError("boom"))
        system._alice.stop = AsyncMock(side_effect=ValueError("cleanup boom"))

        with pytest.raises(RuntimeError, match="boom"):
            await system.start()

        assert stopped == ["import_bus", "process_service", "patchouli", "gateway"]
        assert system._workspace_asset_store.is_closed is True
        assert "系统停止步骤失败: step=alice.stop" in caplog.text

    @pytest.mark.asyncio
    async def test_stop_stops_scheduler_then_drain_then_registry(self, system):
        calls = []

        async def scheduler_stop_side_effect():
            calls.append("stop_scheduler")

        async def import_bus_shutdown_side_effect():
            calls.append("import_bus_shutdown")
            return {"waited_requests": 0}

        async def stop_subsystem_side_effect():
            calls.append("stop")

        system._patchouli.start = AsyncMock()
        system._scheduler.start = MagicMock()
        system._scheduler.stop = AsyncMock(side_effect=scheduler_stop_side_effect)
        system._patchouli.stop = AsyncMock(side_effect=stop_subsystem_side_effect)
        system._import_bus_service.shutdown.side_effect = import_bus_shutdown_side_effect

        await system.start()

        await system.stop()

        # 顺序契约：scheduler 停止 → 等待在途导入 → 子系统停止
        assert calls == ["stop_scheduler", "import_bus_shutdown", "stop"]

    @pytest.mark.asyncio
    async def test_stop_emits_system_lifecycle_events(self, system, recorded_events):
        system._scheduler.start = MagicMock()
        system._scheduler.stop = AsyncMock()

        await system.start()
        recorded_events.events.clear()
        await system.stop()

        events = recorded_events.events
        assert [event.event_type for event in events] == [
            RuntimeEventType.SYSTEM_SHUTTING_DOWN,
            RuntimeEventType.SYSTEM_STOPPED,
        ]
        stopped = events[-1]
        assert stopped.status == "stopped"
        assert stopped.data["already_stopped"] is False
        assert stopped.data["completed_steps"] == [
            "access_gateway.close",
            "scheduler.stop",
            "import_bus.shutdown",
            "process_service.shutdown",
            "sessions.close_and_clear",
            "alice.stop",
            "patchouli.stop",
            "gateway.stop",
            "workspace_read_view.close",
            "workspace_asset_store.close_and_clear",
        ]
        assert system.workspace_read_view.is_closed is True
        assert stopped.data["scheduler_stopped"] is True
        assert stopped.data["import_bus_shutdown"] == {"waited_requests": 0}
        assert isinstance(stopped.data["duration_ms"], float)

    @pytest.mark.asyncio
    async def test_stop_when_not_started_emits_stopped_without_subsystem_stop(
        self, system, recorded_events
    ):
        system._scheduler.stop = AsyncMock()

        await system.stop()

        events = recorded_events.events
        assert [event.event_type for event in events] == [
            RuntimeEventType.SYSTEM_SHUTTING_DOWN,
            RuntimeEventType.SYSTEM_STOPPED,
        ]
        stopped = events[-1]
        assert stopped.data["already_stopped"] is True
        assert stopped.data["completed_steps"] == [
            "access_gateway.close",
            "import_bus.shutdown",
            "process_service.shutdown",
            "sessions.close_and_clear",
            "workspace_read_view.close",
            "workspace_asset_store.close_and_clear",
        ]
        assert system.workspace_read_view.is_closed is True
        assert stopped.data["scheduler_stopped"] is False
        assert stopped.data["import_bus_shutdown"] == {"waited_requests": 0}
        system._alice.stop.assert_not_called()
        system._patchouli.stop.assert_not_called()
        system._scheduler.stop.assert_not_called()
        assert system._workspace_asset_store.is_closed is True

    @pytest.mark.asyncio
    async def test_stopped_system_must_be_assembled_again(self, system):
        system._scheduler.start = MagicMock()
        system._scheduler.stop = AsyncMock()
        await system.start()
        await system.stop()

        with pytest.raises(RuntimeError, match="重启必须重新装配"):
            await system.start()

    @pytest.mark.asyncio
    async def test_stop_failure_finishes_the_remaining_cleanup(self, system, recorded_events):
        """Alice 停止报错时其余步骤照常完成，事件给出失败的一步，最后抛出它的错误。"""
        await system.start()
        recorded_events.events.clear()
        system._alice.stop = AsyncMock(side_effect=RuntimeError("stop boom"))

        with pytest.raises(RuntimeError, match="stop boom"):
            await system.stop()

        events = recorded_events.events
        assert [event.event_type for event in events] == [
            RuntimeEventType.SYSTEM_SHUTTING_DOWN,
            RuntimeEventType.SYSTEM_STOP_FAILED,
        ]
        failed = events[-1]
        assert failed.status == "failed"
        assert failed.severity == "error"
        assert failed.reason == "stop_step_failed"
        assert failed.data["completed_steps"] == [
            "access_gateway.close",
            "scheduler.stop",
            "import_bus.shutdown",
            "process_service.shutdown",
            "sessions.close_and_clear",
            "patchouli.stop",
            "gateway.stop",
            "workspace_read_view.close",
            "workspace_asset_store.close_and_clear",
        ]
        assert failed.data["failed_step"] == "alice.stop"
        assert failed.data["scheduler_stopped"] is True
        assert failed.data["import_bus_shutdown"] == {"waited_requests": 0}
        assert failed.data["error_class"] == "RuntimeError"
        assert "stop boom" not in failed.model_dump_json()

    @pytest.mark.parametrize(
        ("component", "stop", "failed_step"),
        [
            ("_import_bus_service", "shutdown", "import_bus.shutdown"),
            ("_process_service", "shutdown", "process_service.shutdown"),
            ("_patchouli", "stop", "patchouli.stop"),
        ],
    )
    @pytest.mark.asyncio
    async def test_stop_keeps_resources_that_unfinished_work_may_still_use(
        self, system, recorded_events, component, stop, failed_step
    ):
        """在途工作或 Patchouli 没有停下时，其后的步骤都不执行；再次停止从这一步接着做完。"""
        await system.start()
        recorded_events.events.clear()
        holder = getattr(system, component)
        release = getattr(holder, stop)
        setattr(holder, stop, AsyncMock(side_effect=RuntimeError("still busy")))

        with pytest.raises(RuntimeError, match="still busy"):
            await system.stop()

        failed = recorded_events.events[-1].data
        finished = len(failed["completed_steps"])
        assert failed["failed_step"] == failed_step
        assert failed["completed_steps"] == failed["steps"][:finished]
        assert failed["steps"][finished] == failed_step
        assert system.workspace_read_view.is_closed is False
        assert system._workspace_asset_store.is_closed is False

        setattr(holder, stop, release)
        await system.stop()

        stopped = recorded_events.events[-1]
        assert stopped.event_type == RuntimeEventType.SYSTEM_STOPPED
        assert stopped.data["completed_steps"] == failed["steps"][finished:]
        assert system._workspace_asset_store.is_closed is True

    @pytest.mark.asyncio
    async def test_repeated_stop_releases_nothing_again(self, system, recorded_events):
        """停止之后再次停止没有要做的步骤，组件不会再收到一次停止请求。"""
        await system.start()
        await system.stop()

        await system.stop()

        stopped = recorded_events.events[-1]
        assert stopped.event_type == RuntimeEventType.SYSTEM_STOPPED
        assert (stopped.data["already_stopped"], stopped.data["completed_steps"]) == (True, [])
        for component in (system._alice, system._patchouli, system._gateway):
            component.stop.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_health_returns_structure(self, system):
        system._scheduler.start = MagicMock()
        system._scheduler.stop = AsyncMock()
        await system.start()
        try:
            h = await system.health()
            assert h["status"] == "ok"
            assert "subsystems" in h
            assert h["models_ready"] is True
        finally:
            await system.stop()

    @pytest.mark.asyncio
    async def test_preset_agent_profiles_are_seeded_once_per_data_root(self, system, tmp_path):
        """写入成功后留下标记，之后不再写入：用户删掉预设 Agent 后重启不会写回。"""
        marker = tmp_path / ".hivememory" / "preset_agent_profiles_seeded"
        system.config.system.preset_agent_profiles_marker = str(marker)
        seed = AsyncMock(return_value=["coder_doll"])
        system._global_bus.register(PatchouliRoutes.AGENT_PROFILE_SEED_PRESETS, seed)

        assert await system.seed_preset_agent_profiles() == ["coder_doll"]
        assert marker.exists()
        assert await system.seed_preset_agent_profiles() == []
        seed.assert_awaited_once_with()
