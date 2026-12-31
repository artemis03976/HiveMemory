"""PatchouliSystem 作为独立入口：空实例与装配了各个库的实例怎样启停、报告健康状态，两级路由只在运行期间可用，启动中断后的收尾，感知与写作的装配，以及重新开馆。"""

from __future__ import annotations

import asyncio
from itertools import product
from pathlib import Path

import pytest
import pytest_asyncio

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.components.scheduler.async_scheduler import AsyncMaintenanceScheduler
from hivememory.components.scheduler.models import MaintenanceTaskSpec
from hivememory.config.patchouli import PatchouliConfig
from hivememory.config.runtime import MaintenanceTasksConfig
from hivememory.config.shared import EmbeddingConfig
from hivememory.core.constants import NEW_TOPIC, SYSTEM_AGENT_ID
from hivememory.core.contracts.route import Route
from hivememory.core.errors import ModelNotFoundError, StorageOfflineError, StorageReadError
from hivememory.core.models import OMNI_DOLL_PROFILE, AgentProfile
from hivememory.core.models.model_definition import ModelSelection
from hivememory.infrastructure.llm.base import LLMRequestParams
from hivememory.memory_library.library import MemoryLibrary
from hivememory.memory_library.short_term.store import ShortTermMemoryStore
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.contracts.progress_tasks import ProgressTask
from hivememory.patchouli.system import PatchouliSystem
from tests.helpers.llm import ScriptedLLMService
from tests.helpers.mid_term_index import install_index_fakes
from tests.helpers.topics import make_interaction
from tests.helpers.workspace import make_identity_scope, make_workspace_identity

WORKSPACE = make_workspace_identity()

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

# 每项业务装配之后在运行期间开放的两级路由；中期没有路由，感知不开放公开路由。
LOCAL_ROUTES = {
    "agent_profiles": [
        PatchouliLocalRoutes.AGENT_PROFILE_CREATE,
        PatchouliLocalRoutes.AGENT_PROFILE_UPDATE,
        PatchouliLocalRoutes.AGENT_PROFILE_LIST,
        PatchouliLocalRoutes.AGENT_PROFILE_DELETE,
        PatchouliLocalRoutes.AGENT_PROFILE_RESOLVE,
    ],
    "topics": [
        PatchouliLocalRoutes.TOPIC_RECEIVE,
        PatchouliLocalRoutes.TOPIC_LIST_WORKSPACES,
        PatchouliLocalRoutes.TOPIC_GET_TIMELINE_POSITIONS,
        PatchouliLocalRoutes.TOPIC_GET_INTERACTIONS,
    ],
    "short_term": [
        PatchouliLocalRoutes.SHORT_TERM_LAST_POSITIONS,
        PatchouliLocalRoutes.SHORT_TERM_LIST_ENTRIES,
        PatchouliLocalRoutes.SHORT_TERM_GET_SCHEDULED_UNTIL,
    ],
    "mid_term": [],
    "perception": [PatchouliLocalRoutes.PERCEPTION_PLAN_PROGRESS_TASKS],
    "generation": [PatchouliLocalRoutes.SHORT_TERM_WRITE_PROGRESS],
}
PUBLIC_ROUTES = {
    "agent_profiles": PROFILE_ROUTES,
    "topics": [PatchouliRoutes.TOPIC_RECEIVE],
    "short_term": [],
    "mid_term": [],
    "perception": [],
    "generation": [],
}
# 六个开关的全部组合；规划与写作缺话题或短期时不能装配。
COMBINATIONS = [
    tuple(name for name, on in zip(LOCAL_ROUTES, flags, strict=True) if on)
    for flags in product((False, True), repeat=len(LOCAL_ROUTES))
]
ASSEMBLED = [
    enabled
    for enabled in COMBINATIONS
    if not {"perception", "generation"} & set(enabled) or {"topics", "short_term"} <= set(enabled)
]
# 规划、写作或两者，各缺两座库、只缺短期或只缺话题。
MISSING_LIBRARY = [
    (*libraries, *users)
    for libraries in ((), ("topics",), ("short_term",))
    for users in (("perception",), ("generation",), ("perception", "generation"))
]

# 配置里的模型选择，以及写作按它解析、要求 JSON 输出之后的请求参数。
SELECTION = {"model_id": "writer", "temperature": 0.3, "max_tokens": 4096}
WRITER_PARAMS = LLMRequestParams(
    model="provider/writer", temperature=0.3, max_tokens=4096, json_output=True
)


def _resolve(selection: ModelSelection) -> LLMRequestParams:
    if selection.model_id != "writer":
        raise ModelNotFoundError(selection.model_id)
    return WRITER_PARAMS.model_copy(update={"json_output": False})


def _sections(enabled: tuple[str, ...]) -> dict:
    """各项业务的配置段：写作是短期段里的开关，单独开启时不顺带装配短期进展库。"""
    sections: dict = {name: {"enabled": True} for name in enabled if name != "generation"}
    if "generation" in enabled:
        sections.setdefault("short_term", {})["generation_enabled"] = True
    return sections


# 借来的调度器上其他使用方的周期任务，以及 Patchouli 自己登记的检查。
NEIGHBOUR_TASK = MaintenanceTaskSpec(owner="test", name="neighbour", interval_seconds=60)
SCAN_KEY = "patchouli.perception_scan"


async def _neighbour_tick() -> None:
    return None


def _scheduler_with_neighbour() -> AsyncMaintenanceScheduler:
    """没有启动的调度器，已有其他使用方的周期任务。"""
    scheduler = AsyncMaintenanceScheduler()
    scheduler.register(NEIGHBOUR_TASK, _neighbour_tick)
    return scheduler


def _task_keys(scheduler: AsyncMaintenanceScheduler) -> list[str]:
    return [task.task_key for task in scheduler.list_tasks()]


def _automatic(
    shared_bus: GlobalSystemBus,
    tmp_path: Path,
    *,
    maintenance: MaintenanceTasksConfig | None = None,
    scheduler: AsyncMaintenanceScheduler | None,
) -> PatchouliSystem:
    """话题、短期、规划与写作都开启，并请求周期检查。"""
    return PatchouliSystem(
        config=PatchouliConfig.model_validate(
            {
                "memory_library": _locations(tmp_path),
                "llm": SELECTION,
                **_sections(("topics", "short_term", "perception", "generation")),
            }
        ),
        global_bus=shared_bus,
        llm_service=ScriptedLLMService(),
        resolve_model=_resolve,
        maintenance=maintenance or MaintenanceTasksConfig(),
        scheduler=scheduler,
    )


def _combination_id(enabled: tuple[str, ...]) -> str:
    return "+".join(enabled) or "none"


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
async def test_routes_are_served_only_while_the_library_is_open(
    monkeypatch, shared_bus, profile_config
):
    """开馆之后才挂载两级路由，闭馆之前先撤下；同一实例可以重新启动，健康状态随之变化。"""
    patchouli = PatchouliSystem(config=profile_config, global_bus=shared_bus)
    local_bus = patchouli.local_bus
    routes_at: list[tuple[str, list[str], list[str]]] = []

    def record(name: str) -> None:
        original = getattr(MemoryLibrary, name)

        async def step(self):
            routes_at.append((name, shared_bus.list_routes(), local_bus.list_routes()))
            await original(self)

        monkeypatch.setattr(MemoryLibrary, name, step)

    record("open")
    record("close")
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

    assert routes_at == [("open", [NEIGHBOUR_PING], []), ("close", [NEIGHBOUR_PING], [])] * 2
    with pytest.raises(KeyError, match="not registered"):
        await shared_bus.request(PatchouliRoutes.GET_AGENT_PROFILE, None)
    with pytest.raises(KeyError, match="not registered"):
        await local_bus.request(PatchouliLocalRoutes.AGENT_PROFILE_RESOLVE, None)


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


def _locations(tmp_path: Path) -> dict:
    return {
        "agent_profiles": {"root_dir": str(tmp_path / "agent_profiles")},
        "topics": {"root_dir": str(tmp_path / "topics")},
        "short_term": {"db_path": str(tmp_path / "short_term" / "progress.db")},
        "mid_term": {"db_path": str(tmp_path / "mid_term" / "memories.db")},
    }


@pytest.mark.parametrize(
    ("enabled", "created"),
    [
        ((), []),
        (("short_term",), ["short_term"]),
        (("mid_term",), ["mid_term"]),
        (("short_term", "mid_term"), ["mid_term", "short_term"]),
        (("topics", "short_term"), ["short_term", "topics"]),
        (
            ("agent_profiles", "topics", "short_term", "mid_term"),
            ["mid_term", "short_term", "topics"],
        ),
    ],
    ids=["none", "short-term", "mid-term", "short-and-mid-term", "topics-and-short-term", "all"],
)
@pytest.mark.asyncio
async def test_only_the_selected_stores_are_opened(shared_bus, tmp_path, enabled, created):
    """装了库就报告运行状态，即使没有公开路由；只有选中的库出现在磁盘上，图纸目录到请求时才访问。"""
    config = PatchouliConfig.model_validate(
        {"memory_library": _locations(tmp_path), **{name: {"enabled": True} for name in enabled}}
    )
    patchouli = PatchouliSystem(config=config, global_bus=shared_bus)
    stopped = {"status": "empty"} if not enabled else {"status": "stopped"}
    assert await patchouli.health() == stopped

    await patchouli.start()
    assert await patchouli.health() == ({"status": "ok"} if enabled else {"status": "empty"})
    await patchouli.stop()

    assert await patchouli.health() == stopped
    assert sorted(path.name for path in tmp_path.iterdir()) == created
    assert shared_bus.list_routes() == [NEIGHBOUR_PING]


@pytest.mark.parametrize("enabled", ASSEMBLED, ids=_combination_id)
@pytest.mark.asyncio
async def test_each_business_serves_its_routes_only_while_running(shared_bus, tmp_path, enabled):
    """构造完成与停止之后两条总线上都没有这个实例的处理者；运行期间每项业务只开放自己的两级路由。
    处理者的参数标注都能解析，类型不符的请求在总线上就被拒绝。"""
    config = PatchouliConfig.model_validate(
        {"memory_library": _locations(tmp_path), "llm": SELECTION, **_sections(enabled)}
    )
    patchouli = PatchouliSystem(
        config=config,
        global_bus=shared_bus,
        llm_service=ScriptedLLMService(),
        resolve_model=_resolve,
    )
    local_bus = patchouli.local_bus
    outside = ([], [NEIGHBOUR_PING])
    assert (local_bus.list_routes(), shared_bus.list_routes()) == outside

    await patchouli.start()
    assert local_bus.list_routes() == sorted(
        route for name in enabled for route in LOCAL_ROUTES[name]
    )
    assert shared_bus.list_routes() == sorted(
        [NEIGHBOUR_PING, *(route for name in enabled for route in PUBLIC_ROUTES[name])]
    )
    assert local_bus.list_unresolved_routes() == []
    assert shared_bus.list_unresolved_routes() == []
    await patchouli.stop()

    assert (local_bus.list_routes(), shared_bus.list_routes()) == outside


@pytest.mark.parametrize("enabled", MISSING_LIBRARY, ids=_combination_id)
def test_planning_or_writing_without_both_libraries_fails_the_assembly(shared_bus, enabled):
    """不替调用方启用缺少的话题或短期进展；构造失败时借用的总线没有变化。"""
    config = PatchouliConfig.model_validate({"llm": SELECTION, **_sections(enabled)})

    with pytest.raises(ValueError, match="进展的规划与写作都需要同时启用话题与短期进展"):
        PatchouliSystem(
            config=config,
            global_bus=shared_bus,
            llm_service=ScriptedLLMService(),
            resolve_model=_resolve,
        )
    assert shared_bus.list_routes() == [NEIGHBOUR_PING]


def _writing_config(tmp_path: Path, **fields) -> PatchouliConfig:
    """话题、短期与写作；``fields`` 覆盖其余配置段，例如模型选择。"""
    return PatchouliConfig.model_validate(
        {
            "memory_library": _locations(tmp_path),
            "llm": SELECTION,
            **_sections(("topics", "short_term", "generation")),
            **fields,
        }
    )


@pytest.mark.parametrize(
    "missing", ["model_selection", "llm_service", "resolve_model"], ids=lambda name: name
)
def test_a_selected_writer_without_its_model_dependencies_fails_the_assembly(
    shared_bus, tmp_path, missing
):
    dependencies = {"llm_service": ScriptedLLMService(), "resolve_model": _resolve}
    fields = {"llm": None} if missing == "model_selection" else {}
    dependencies.pop(missing, None)

    with pytest.raises(ValueError, match="进展的写作需要模型选择、模型服务与模型解析"):
        PatchouliSystem(
            config=_writing_config(tmp_path, **fields), global_bus=shared_bus, **dependencies
        )
    assert shared_bus.list_routes() == [NEIGHBOUR_PING]


def test_a_selected_writer_with_an_unknown_model_fails_the_assembly(shared_bus, tmp_path):
    """模型在构造时解析一次：清单外的模型名在开馆之前失败，不访问磁盘。"""
    config = _writing_config(tmp_path, llm={"model_id": "not-in-the-registry"})

    with pytest.raises(ModelNotFoundError, match="not-in-the-registry"):
        PatchouliSystem(
            config=config,
            global_bus=shared_bus,
            llm_service=ScriptedLLMService(),
            resolve_model=_resolve,
        )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("enabled", "maintenance", "checking"),
    [
        (("perception", "generation"), MaintenanceTasksConfig(), True),
        (("perception", "generation"), MaintenanceTasksConfig(enable_perception_scan=False), False),
        (("perception", "generation"), None, False),
        (("perception",), MaintenanceTasksConfig(), False),
        (("generation",), MaintenanceTasksConfig(), False),
    ],
    ids=["check-on", "check-off", "no-maintenance", "planning-only", "writing-only"],
)
@pytest.mark.asyncio
async def test_a_periodic_check_is_assembled_only_with_both_ends(
    shared_bus, tmp_path, enabled, maintenance, checking
):
    """接纳只有周期检查一个发起方：规划与写作都装配了、调用方开启了周期检查，才在运行期间登记检查、
    挂载接纳入口、运行消费者；其余情况下规划与写作各自的入口照常，不登记也不留下后台任务。"""
    config = PatchouliConfig.model_validate(
        {
            "memory_library": _locations(tmp_path),
            "llm": SELECTION,
            **_sections(("topics", "short_term", *enabled)),
        }
    )
    scheduler = _scheduler_with_neighbour()
    patchouli = PatchouliSystem(
        config=config,
        global_bus=shared_bus,
        llm_service=ScriptedLLMService(),
        resolve_model=_resolve,
        maintenance=maintenance,
        scheduler=scheduler,
    )
    local_bus = patchouli.local_bus
    before = asyncio.all_tasks()

    await patchouli.start()
    routes = local_bus.list_routes()
    registered = _task_keys(scheduler)
    running = asyncio.all_tasks() - before
    await patchouli.stop()

    assert (PatchouliLocalRoutes.PROGRESS_ACCEPT in routes) == checking
    assert registered == (
        [NEIGHBOUR_TASK.task_key, SCAN_KEY] if checking else [NEIGHBOUR_TASK.task_key]
    )
    assert len(running) == (1 if checking else 0)
    assert set(routes) - {PatchouliLocalRoutes.PROGRESS_ACCEPT} == {
        route for name in ("topics", "short_term", *enabled) for route in LOCAL_ROUTES[name]
    }
    assert (local_bus.list_routes(), _task_keys(scheduler)) == ([], [NEIGHBOUR_TASK.task_key])
    assert asyncio.all_tasks() == before


@pytest.mark.parametrize(
    ("maintenance", "scheduler", "message"),
    [
        (MaintenanceTasksConfig(), None, "感知的周期检查需要调度器"),
        (
            MaintenanceTasksConfig(perception_scan_interval_seconds=0),
            AsyncMaintenanceScheduler(),
            "感知的周期检查间隔必须大于零",
        ),
    ],
    ids=["no-scheduler", "non-positive-interval"],
)
def test_a_periodic_check_without_a_usable_schedule_fails_the_assembly(
    shared_bus, tmp_path, maintenance, scheduler, message
):
    with pytest.raises(ValueError, match=message):
        _automatic(shared_bus, tmp_path, maintenance=maintenance, scheduler=scheduler)
    assert shared_bus.list_routes() == [NEIGHBOUR_PING]


@pytest.mark.asyncio
async def test_each_run_of_the_same_instance_registers_its_check_once(shared_bus, tmp_path):
    """重复启动不重复登记；停止时撤销登记、停下消费者，再次启动重新登记、换一个消费者。登记的
    间隔来自周期维护的配置段。"""
    scheduler = _scheduler_with_neighbour()
    patchouli = _automatic(
        shared_bus,
        tmp_path,
        maintenance=MaintenanceTasksConfig(perception_scan_interval_seconds=12.5),
        scheduler=scheduler,
    )
    before = asyncio.all_tasks()
    consumers = []

    for _ in range(2):
        await patchouli.start()
        await patchouli.start()
        consumers.append(asyncio.all_tasks() - before)
        assert _task_keys(scheduler) == [NEIGHBOUR_TASK.task_key, SCAN_KEY]
        assert [task.interval_seconds for task in scheduler.list_tasks()] == [60, 12.5]
        await patchouli.stop()
        assert _task_keys(scheduler) == [NEIGHBOUR_TASK.task_key]
        assert asyncio.all_tasks() == before

    assert [len(running) for running in consumers] == [1, 1]
    assert consumers[0] != consumers[1]


async def _occupant() -> None:
    return None


@pytest.mark.parametrize(
    "fault", ["local-mount", "public-route-taken", "check-name-taken", "check-registration"]
)
@pytest.mark.asyncio
async def test_a_failed_start_leaves_no_consumer_or_registration_of_its_own(
    monkeypatch, shared_bus, tmp_path, library_steps, fault
):
    """局部挂载中断、公开路由或周期任务名已被占用、登记出错时启动失败：撤下两级路由、停下消费者、
    撤销自己的登记并闭馆；借来的总线与调度器上别人的处理者和周期任务原样保留。"""
    scheduler = _scheduler_with_neighbour()
    patchouli = _automatic(shared_bus, tmp_path, scheduler=scheduler)
    local_bus = patchouli.local_bus
    occupied = MaintenanceTaskSpec(owner="patchouli", name="perception_scan", interval_seconds=60)
    if fault == "local-mount":
        register = local_bus.register

        def fail_on_the_third(route, handler):
            register(route, handler)
            if len(local_bus.list_routes()) == 3:
                raise RuntimeError("local mount failed")

        monkeypatch.setattr(local_bus, "register", fail_on_the_third)
    elif fault == "public-route-taken":
        shared_bus.register(PatchouliRoutes.TOPIC_RECEIVE, _occupant)
    elif fault == "check-name-taken":
        scheduler.register(occupied, _occupant)
    else:

        def fail_to_register(spec, callback):
            raise RuntimeError("registration failed")

        monkeypatch.setattr(scheduler, "register", fail_to_register)
    routes_before, tasks_before = shared_bus.list_routes(), scheduler.list_tasks()
    before = asyncio.all_tasks()

    with pytest.raises(RuntimeError):
        await patchouli.start()

    assert library_steps == ["open", "close"]
    assert asyncio.all_tasks() == before
    assert local_bus.list_routes() == []
    assert shared_bus.list_routes() == routes_before
    assert scheduler.list_tasks() == tasks_before
    assert all(a is b for a, b in zip(scheduler.list_tasks(), tasks_before, strict=True))


@pytest.mark.asyncio
async def test_an_unselected_writer_never_resolves_the_model(shared_bus, tmp_path):
    """只规划时，配置保留的模型名不在清单里、也没有给模型服务，照常启停并规划。"""
    config = PatchouliConfig.model_validate(
        {
            "memory_library": _locations(tmp_path),
            "llm": {"model_id": "not-in-the-registry"},
            **_sections(("topics", "short_term", "perception")),
        }
    )
    patchouli = PatchouliSystem(config=config, global_bus=shared_bus, resolve_model=_resolve)
    runtime = patchouli._runtime

    await patchouli.start()
    try:
        observation = await runtime.perception.observe_timelines(belong_to=WORKSPACE)
        plans = await runtime.local_bus.request(
            PatchouliLocalRoutes.PERCEPTION_PLAN_PROGRESS_TASKS, observation=observation
        )
    finally:
        await patchouli.stop()

    assert plans == {}


@pytest.mark.asyncio
async def test_withdrawing_the_writer_keeps_its_entries(shared_bus, tmp_path):
    """写成一条之后关掉写作：同一份配置的库照常开馆，写作入口不再挂载，已写的进展原样留在库里。"""
    llm = ScriptedLLMService('{"entry": "第一轮的进展"}')
    writer = PatchouliSystem(
        config=_writing_config(tmp_path),
        global_bus=shared_bus,
        llm_service=llm,
        resolve_model=_resolve,
    )
    await writer.start()
    try:
        local_bus = writer.local_bus
        receipt = await local_bus.request(
            PatchouliLocalRoutes.TOPIC_RECEIVE,
            belong_to=WORKSPACE,
            requested_topic_id=NEW_TOPIC,
            interaction=make_interaction("a1"),
        )
        written = await local_bus.request(
            PatchouliLocalRoutes.SHORT_TERM_WRITE_PROGRESS,
            task=ProgressTask(
                belong_to=WORKSPACE,
                topic_id=receipt.topic_id,
                first_position=1,
                last_position=1,
            ),
        )
    finally:
        await writer.stop()

    reader = PatchouliSystem(
        config=_writing_config(tmp_path, short_term={"enabled": True}), global_bus=shared_bus
    )
    await reader.start()
    try:
        with pytest.raises(KeyError, match="not registered"):
            await reader.local_bus.request(
                PatchouliLocalRoutes.SHORT_TERM_WRITE_PROGRESS,
                task=ProgressTask(
                    belong_to=WORKSPACE,
                    topic_id=receipt.topic_id,
                    first_position=2,
                    last_position=2,
                ),
            )
    finally:
        await reader.stop()

    store = ShortTermMemoryStore(_locations(tmp_path)["short_term"]["db_path"])
    store.open()
    try:
        assert store.list_entries(WORKSPACE, receipt.topic_id) == (written,)
    finally:
        store.close()
    assert [call.params for call in llm.calls] == [WRITER_PARAMS]


@pytest.mark.asyncio
async def test_every_route_reaches_its_handler_through_both_buses(shared_bus, tmp_path):
    """全开时：公开图纸路由经局部路由读写同一份图纸，公开接收交给话题使魔，规划组合位置表、已安排
    位置与原文三条读取；停止后两级都不可寻址，重新启动划出同样的段，按它写成、按编号读回之后不再划出。"""
    config = PatchouliConfig.model_validate(
        {
            "memory_library": _locations(tmp_path),
            "llm": SELECTION,
            "agent_profiles": {"enabled": True},
            "topics": {"enabled": True},
            "short_term": {"enabled": True, "generation_enabled": True},
            # 每一轮都越过积量阈值，各成一段。
            "perception": {"enabled": True, "progress_record_after_tokens": 1},
        }
    )
    before = shared_bus.list_routes()
    patchouli = PatchouliSystem(
        config=config,
        global_bus=shared_bus,
        llm_service=ScriptedLLMService('{"entry": "第一轮的进展"}'),
        resolve_model=_resolve,
    )
    local_bus = patchouli.local_bus
    perception = patchouli._runtime.perception
    scope = make_identity_scope(agent_id=SYSTEM_AGENT_ID)
    workspace = scope.workspace_identity

    async def planned() -> list[tuple[str, int, int]]:
        """只看划分，不推进感知。"""
        observation = await perception.observe_timelines(belong_to=workspace)
        plans = await local_bus.request(
            PatchouliLocalRoutes.PERCEPTION_PLAN_PROGRESS_TASKS, observation=observation
        )
        return [
            (topic_id, span.first_position, span.last_position)
            for topic_id, plan in plans.items()
            for span in plan.ranges
        ]

    await patchouli.start()
    try:
        await patchouli.start()
        assert len(local_bus.list_routes()) == 14
        assert len(shared_bus.list_routes()) == len(before) + 6

        await shared_bus.request(PatchouliRoutes.AGENT_PROFILE_CREATE, "reviewer", {})
        await shared_bus.request(
            PatchouliRoutes.AGENT_PROFILE_UPDATE, "reviewer", {"title": "审查员"}
        )
        listed = await shared_bus.request(PatchouliRoutes.AGENT_PROFILE_LIST)
        resolved = await shared_bus.request(PatchouliRoutes.GET_AGENT_PROFILE, "reviewer")
        assert listed[0].profile == resolved and resolved.title == "审查员"
        assert await shared_bus.request(PatchouliRoutes.AGENT_PROFILE_DELETE, "reviewer")

        receipt = await shared_bus.request(
            PatchouliRoutes.TOPIC_RECEIVE,
            identity_scope=scope,
            requested_topic_id=NEW_TOPIC,
            interaction=make_interaction("a1"),
        )
        assert await planned() == [(receipt.topic_id, 1, 1)]
    finally:
        await patchouli.stop()

    await patchouli.stop()
    assert (local_bus.list_routes(), shared_bus.list_routes()) == ([], before)
    with pytest.raises(KeyError, match="not registered"):
        await local_bus.request(PatchouliLocalRoutes.AGENT_PROFILE_RESOLVE, agent_alias=None)
    with pytest.raises(KeyError, match="not registered"):
        await shared_bus.request(PatchouliRoutes.GET_AGENT_PROFILE, None)

    await patchouli.start()
    try:
        assert await shared_bus.request(PatchouliRoutes.AGENT_PROFILE_LIST) == []
        assert await planned() == [(receipt.topic_id, 1, 1)]
        entry = await local_bus.request(
            PatchouliLocalRoutes.SHORT_TERM_WRITE_PROGRESS,
            task=ProgressTask(workspace, receipt.topic_id, 1, 1),
        )
        assert (entry.text, entry.first_position, entry.last_position) == ("第一轮的进展", 1, 1)
        assert await local_bus.request(
            PatchouliLocalRoutes.SHORT_TERM_LIST_ENTRIES,
            belong_to=workspace,
            topic_id=receipt.topic_id,
            first_entry=None,
            last_entry=None,
        ) == (entry,)
        assert await planned() == []
    finally:
        await patchouli.stop()


@pytest.mark.parametrize("mid_term", [False, True], ids=["without-mid-term", "with-mid-term"])
@pytest.mark.asyncio
async def test_restarting_the_same_instance_starts_perception_over(shared_bus, tmp_path, mid_term):
    """闭馆时清空感知的观测与残余：每次规划之后都推进，一次开馆时缺了原文的话题，恢复文件后同一实例
    重新启动就按已安排位置重新发现它。接收交互不会顺带写进展或开放别的公开路由。"""
    locations = _locations(tmp_path)
    config = PatchouliConfig.model_validate(
        {
            "memory_library": locations,
            "topics": {"enabled": True},
            "short_term": {"enabled": True},
            "mid_term": {"enabled": mid_term},
            # 每一轮都越过积量阈值，各成一段。
            "perception": {"enabled": True, "progress_record_after_tokens": 1},
        }
    )
    patchouli = PatchouliSystem(config=config, global_bus=shared_bus)
    # 感知还没有公开路由，从内部的局部总线进入。
    local_bus = patchouli.local_bus
    perception = patchouli._runtime.perception
    scope = make_identity_scope(agent_id=SYSTEM_AGENT_ID)

    async def planned() -> set[tuple[str, int, int]]:
        """划分之后推进，下一次只看新增的原文。"""
        observation = await perception.observe_timelines(belong_to=scope.workspace_identity)
        plans = await local_bus.request(
            PatchouliLocalRoutes.PERCEPTION_PLAN_PROGRESS_TASKS, observation=observation
        )
        perception.advance_progress(observation, plans)
        return {
            (topic_id, span.first_position, span.last_position)
            for topic_id, plan in plans.items()
            for span in plan.ranges
        }

    await patchouli.start()
    a, b = [
        (
            await shared_bus.request(
                PatchouliRoutes.TOPIC_RECEIVE,
                identity_scope=scope,
                requested_topic_id=NEW_TOPIC,
                interaction=make_interaction(key),
            )
        ).topic_id
        for key in ("a1", "b1")
    ]
    assert await planned() == {(a, 1, 1), (b, 1, 1)}
    assert await planned() == set()
    assert shared_bus.list_routes() == sorted([NEIGHBOUR_PING, PatchouliRoutes.TOPIC_RECEIVE])
    await patchouli.stop()

    path = Path(locations["topics"]["root_dir"]) / f"{a}.jsonl"
    moved = path.rename(path.with_name("moved-aside"))
    await patchouli.start()
    assert await planned() == {(b, 1, 1)}
    await patchouli.stop()

    moved.rename(path)
    await patchouli.start()
    assert await planned() == {(a, 1, 1), (b, 1, 1)}
    await patchouli.stop()


@pytest.mark.parametrize("broken", ["short_term", "mid_term"], ids=["short-term", "mid-term"])
@pytest.mark.asyncio
async def test_unopenable_database_fails_the_start_until_it_is_fixed(shared_bus, tmp_path, broken):
    """选中的正式库打不开时启动失败，不留下路由，也放开已经取得的话题目录与另一个数据库；修正后同一实例可以启动。"""
    locations = _locations(tmp_path)
    config = PatchouliConfig.model_validate(
        {
            "memory_library": locations,
            "topics": {"enabled": True},
            "short_term": {"enabled": True},
            "mid_term": {"enabled": True},
        }
    )
    database = Path(locations[broken]["db_path"])
    database.parent.mkdir(parents=True)
    database.write_bytes(b"not a database" * 100)
    patchouli = PatchouliSystem(config=config, global_bus=shared_bus)

    with pytest.raises(StorageOfflineError):
        await patchouli.start()
    assert shared_bus.list_routes() == [NEIGHBOUR_PING]

    database.unlink()
    await patchouli.start()
    assert await patchouli.health() == {"status": "ok"}
    await patchouli.stop()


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
    assert patchouli.local_bus.list_routes() == []

    await patchouli.stop()
    assert shared_bus.list_routes() == routes_before
    resolved = await shared_bus.request(PatchouliRoutes.GET_AGENT_PROFILE, None)
    assert resolved.agent_id == "occupant"


@pytest.mark.asyncio
async def test_interrupted_mounting_withdraws_every_route_of_this_start(
    monkeypatch, shared_bus, library_steps, profile_config
):
    """公开路由挂载到最后一条时出错，这条已经写入总线：前后几条一起撤下，再撤下局部路由并闭馆。
    每一条公开路由写入时，局部路由都已经挂好。"""
    patchouli = PatchouliSystem(config=profile_config, global_bus=shared_bus)
    local_bus = patchouli.local_bus
    register = shared_bus.register
    local_at_public: list[list[str]] = []

    def fail_on_the_last(route, handler):
        local_at_public.append(local_bus.list_routes())
        register(route, handler)
        if len(shared_bus.list_routes()) == len(PROFILE_ROUTES) + 1:
            raise RuntimeError("mount failed")

    monkeypatch.setattr(shared_bus, "register", fail_on_the_last)

    with pytest.raises(RuntimeError, match="mount failed"):
        await patchouli.start()

    assert local_at_public == [sorted(LOCAL_ROUTES["agent_profiles"])] * len(PROFILE_ROUTES)
    assert library_steps == ["open", "close"]
    assert shared_bus.list_routes() == [NEIGHBOUR_PING]
    assert patchouli.local_bus.list_routes() == []
    assert await shared_bus.request(NEIGHBOUR_PING) == "pong"


@pytest.mark.asyncio
async def test_interrupted_local_mounting_withdraws_it_and_the_instance_starts_again(
    monkeypatch, shared_bus, library_steps, profile_config
):
    """局部注册到第三条时出错，这一条已经写入：按局部绑定整批撤下，公开总线没有变动，再闭馆；
    故障解除之后同一实例照常启动。"""
    patchouli = PatchouliSystem(config=profile_config, global_bus=shared_bus)
    local_bus = patchouli.local_bus
    register = local_bus.register

    def fail_on_the_third(route, handler):
        register(route, handler)
        if len(local_bus.list_routes()) == 3:
            raise RuntimeError("local mount failed")

    with monkeypatch.context() as patch:
        patch.setattr(local_bus, "register", fail_on_the_third)
        with pytest.raises(RuntimeError, match="local mount failed"):
            await patchouli.start()

    assert library_steps == ["open", "close"]
    assert (local_bus.list_routes(), shared_bus.list_routes()) == ([], [NEIGHBOUR_PING])

    await patchouli.start()
    assert await shared_bus.request(PatchouliRoutes.GET_AGENT_PROFILE, None) == OMNI_DOLL_PROFILE
    await patchouli.stop()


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
    assert patchouli.local_bus.list_routes() == []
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


@pytest_asyncio.fixture
async def index_fakes(monkeypatch):
    service, encoder = install_index_fakes(monkeypatch)
    yield service, encoder
    await service.client.close()


def _indexed_config(tmp_path: Path, *extra: str) -> PatchouliConfig:
    return PatchouliConfig.model_validate(
        {
            "memory_library": _locations(tmp_path),
            "storage": {"host": "storage.invalid", "port": 1, "collection_name": "test_memories"},
            "mid_term": {"enabled": True, "index_enabled": True},
            **{name: {"enabled": True} for name in extra},
        }
    )


def test_a_selected_index_without_an_embedding_configuration_fails_the_assembly(
    shared_bus, tmp_path
):
    with pytest.raises(ValueError):
        PatchouliSystem(config=_indexed_config(tmp_path), global_bus=shared_bus)

    PatchouliSystem(
        config=_indexed_config(tmp_path), global_bus=shared_bus, embedding=EmbeddingConfig()
    )


@pytest.mark.asyncio
async def test_an_offline_index_leaves_the_other_libraries_working(
    shared_bus, tmp_path, index_fakes
):
    """四库全开、索引离线时照常启动：图纸照常解析，话题照常挂载，停止后不留下路由。"""
    qdrant, _ = index_fakes
    qdrant.offline = True
    patchouli = PatchouliSystem(
        config=_indexed_config(tmp_path, "agent_profiles", "topics", "short_term"),
        global_bus=shared_bus,
        embedding=EmbeddingConfig(),
    )

    await patchouli.start()
    try:
        assert await patchouli.health() == {"status": "ok"}
        assert await shared_bus.request(PatchouliRoutes.GET_AGENT_PROFILE, None) == (
            OMNI_DOLL_PROFILE
        )
        assert PatchouliRoutes.TOPIC_RECEIVE in shared_bus.list_routes()
    finally:
        await patchouli.stop()

    assert qdrant.connections == 1
    assert shared_bus.list_routes() == [NEIGHBOUR_PING]


@pytest.mark.asyncio
async def test_an_unselected_index_is_never_connected(shared_bus, tmp_path, index_fakes):
    """只开记录库时，Qdrant 地址不可达也照常启停，不连接也不编码。"""
    qdrant, encoder = index_fakes
    config = _indexed_config(tmp_path)
    config.mid_term.index_enabled = False
    patchouli = PatchouliSystem(config=config, global_bus=shared_bus)

    await patchouli.start()
    assert await patchouli.health() == {"status": "ok"}
    await patchouli.stop()

    assert (qdrant.connections, encoder.encodings) == (0, 0)
