"""系统生命周期与 PatchouliSystem 子系统能力测试"""

import inspect
from unittest.mock import AsyncMock, MagicMock

import pytest

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.components.events.bus import NullRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.components.scheduler.global_scheduler import GlobalMaintenanceScheduler
from hivememory.config.workspace import WorkspaceSessionConfig
from hivememory.core.constants import SYSTEM_AGENT_ID
from hivememory.memory_library import MemoryLibrary, build_memory_library
from hivememory.memory_library.topics import FileTopicStorage, TopicStore
from hivememory.patchouli.application import InteractionSubmissionService
from hivememory.patchouli.contracts.errors import InteractionAdmissionUnavailableError
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.runtime.bus import PatchouliBus
from hivememory.patchouli.runtime.core import PatchouliRuntime
from hivememory.patchouli.services.topics import NEW_TOPIC, TopicFamiliar
from hivememory.patchouli.system import PatchouliSystem
from hivememory.patchouli.topics.runtime import TopicRuntime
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
from tests.helpers.sessions import make_interaction
from tests.helpers.workspace import make_identity_scope, make_workspace_read_view


def _build_runtime_with_local_bus(tmp_path):
    runtime = MagicMock()
    runtime._local_bus = PatchouliBus()
    runtime._local_routes = []
    runtime.local_routes_registered = False
    runtime.local_bus = runtime._local_bus
    runtime.topic_runtime.drain = AsyncMock()
    # 短期记忆按停用装配：没有短期运行时，写作路由照常挂载。
    runtime.short_term_runtime = None
    runtime.short_term.processing_unavailable_reason = "short_term_disabled"
    runtime.memory_library = build_memory_library(agent_profiles_dir=tmp_path / "agents")
    runtime.agent_profiles = runtime.memory_library.agent_profiles
    runtime.stop_inference_workers = AsyncMock()
    runtime.mount_local_routes = PatchouliRuntime.mount_local_routes.__get__(
        runtime, PatchouliRuntime
    )
    runtime.unmount_local_routes = PatchouliRuntime.unmount_local_routes.__get__(
        runtime, PatchouliRuntime
    )
    runtime.list_local_routes = PatchouliRuntime.list_local_routes.__get__(
        runtime, PatchouliRuntime
    )
    return runtime


def _with_patchouli_lifecycle(patchouli: MagicMock) -> MagicMock:
    """让替身走真实的启停流程：``PatchouliSystem`` 上定义的方法都绑到替身上，运行时、桥接与调度器
    仍是替身给出的；绑定之后替身另设的方法会覆盖真实方法。"""
    for name, member in vars(PatchouliSystem).items():
        if inspect.isfunction(member) and not name.startswith("__"):
            setattr(patchouli, name, member.__get__(patchouli, PatchouliSystem))
    return patchouli


@pytest.fixture
def mock_patchouli(tmp_path):
    p = _with_patchouli_lifecycle(MagicMock())
    runtime = MagicMock()
    runtime.is_models_ready.return_value = True
    runtime.local_routes_registered = False
    runtime.topic_runtime.drain = AsyncMock()
    runtime.short_term_runtime = None
    runtime.short_term.processing_unavailable_reason = "short_term_disabled"
    runtime.memory_library = build_memory_library(agent_profiles_dir=tmp_path / "agents")
    runtime.agent_profiles = runtime.memory_library.agent_profiles
    runtime.stop_inference_workers = AsyncMock()
    runtime.mount_local_routes = MagicMock(
        side_effect=lambda service: setattr(runtime, "local_routes_registered", True)
    )
    runtime.unmount_local_routes = MagicMock(
        side_effect=lambda: setattr(runtime, "local_routes_registered", False)
    )
    p.runtime = runtime
    p.register_maintenance_tasks = MagicMock()
    p.unregister_maintenance_tasks = MagicMock(return_value=1)
    p.name = "patchouli"
    p._global_bus = None
    p._scheduler = None
    p._maintenance_registered = False
    p._bridge = MagicMock()
    p._index_reconcile_task = None
    p.service = MagicMock()
    return p


@pytest.fixture
def global_bus():
    return GlobalSystemBus()


@pytest.fixture
def scheduler():
    return GlobalMaintenanceScheduler(tick_seconds=0.05, shutdown_wait_seconds=0.5)


@pytest.fixture
def system_factory(mock_patchouli, global_bus, scheduler):
    def _build(**kwargs):
        import_bus_service = kwargs.pop(
            "import_bus_service",
            MagicMock(shutdown=AsyncMock(return_value={"waited_requests": 0})),
        )
        process_service = kwargs.pop("process_service", MagicMock(shutdown=AsyncMock()))
        memory_service = kwargs.pop("memory_service", MagicMock())
        memory_task_service = kwargs.pop("memory_task_service", MagicMock())
        agent_service = kwargs.pop("agent_service", MagicMock())
        topic_service = kwargs.pop("topic_service", MagicMock())
        readiness_service = kwargs.pop("readiness_service", MagicMock())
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
        mock_patchouli._scheduler = scheduler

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
    async def test_stop_writes_process_submissions_before_closing_topic_thread(
        self, system_factory, mock_patchouli, tmp_path
    ):
        """任务进程在关闭中提交的交互照常写成：话题运行时在进程服务关闭之后才停止接受。"""
        topic_store = TopicStore(FileTopicStorage(tmp_path / "topics"))
        topic_runtime = TopicRuntime(store=topic_store, pool_capacity=4)
        familiar = TopicFamiliar(store=topic_store, runtime=topic_runtime)
        runtime = mock_patchouli.runtime
        runtime.topic_runtime, runtime.topics = topic_runtime, familiar
        runtime.memory_library = MemoryLibrary(topics=topic_store)
        local_bus = PatchouliBus()
        local_bus.register(
            PatchouliLocalRoutes.TOPIC_RECEIVE_INTERACTION, familiar.receive_interaction
        )
        submissions = InteractionSubmissionService(bus=local_bus)
        scope = make_identity_scope(user_id="u1", agent_id=SYSTEM_AGENT_ID)
        outcomes = []

        async def shutdown_process_service():
            # 进程服务关闭时等待进程持有的提交结束；提交经交互提交 API 等待写成。
            outcomes.append(
                await submissions.submit_interaction(
                    identity_scope=scope,
                    interaction=make_interaction("process_in_shutdown", "问题", "回答"),
                    target_topic_id=NEW_TOPIC,
                    origin="active_chat",
                )
            )

        system = system_factory(process_service=MagicMock(shutdown=shutdown_process_service))

        await system.start()
        await system.stop()

        assert [(outcome.appended, outcome.new_topic) for outcome in outcomes] == [(True, True)]
        # 系统停止之后话题线程已经关闭，新的提交不再被接纳。
        with pytest.raises(InteractionAdmissionUnavailableError) as rejected:
            await submissions.submit_interaction(
                identity_scope=scope,
                interaction=make_interaction("after_stop", "迟到的问题", "回答"),
                target_topic_id=NEW_TOPIC,
                origin="active_chat",
            )
        assert rejected.value.details["reason"] == "shutting_down"

    @pytest.mark.asyncio
    async def test_stop_without_start_is_noop(self, system_factory, mock_patchouli):
        system = system_factory()
        await system.stop()
        mock_patchouli.runtime.topic_runtime.drain.assert_not_called()


class TestPatchouliSystemLocalRoutes:
    @pytest.mark.asyncio
    async def test_start_registers_runtime_local_routes_and_stop_unregisters(self, tmp_path):
        runtime = _build_runtime_with_local_bus(tmp_path)
        patchouli = _with_patchouli_lifecycle(MagicMock())
        patchouli.runtime = runtime
        patchouli._scheduler = None
        patchouli._global_bus = None
        patchouli._maintenance_registered = False
        patchouli._bridge = MagicMock()
        patchouli._index_reconcile_task = None
        patchouli.service = MagicMock()

        assert not set(PatchouliLocalRoutes.ALL).intersection(runtime.local_bus.list_routes())

        await patchouli.start()

        routes = set(runtime.local_bus.list_routes())
        assert PatchouliLocalRoutes.RUNTIME_STORAGE_HEALTH in routes

        await patchouli.stop()

        routes = set(runtime.local_bus.list_routes())
        assert not set(PatchouliLocalRoutes.ALL).intersection(routes)
        runtime.topic_runtime.drain.assert_awaited_once()
        runtime.topic_runtime.close.assert_called_once()
