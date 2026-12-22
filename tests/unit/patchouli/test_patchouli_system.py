"""PatchouliSystem 的启停：话题系统随系统启动与接收，重启后接着用，没有装配的记忆生成的工作文件不被触碰；
短期记忆按配置装配，库打不开时不影响话题。

被测对象：真实装配的 ``PatchouliSystem``（不装配中期记忆与记忆生成，不连向量服务），经全局总线
调用它的公开路由，短期写作经它的局部路由提交任务、由短期的消费者写成；话题根目录由测试夹具隔离到临时目录，模型是可控的替身。
保护的契约：
- 开馆后管理与解析共用书库里的 Profile 存储，手改的正文下一次解析即生效，重启后仍能读回；
  书库健康时，中期记忆仍不可用；
- 一轮交互经公开提交路由写进话题时间线；停止之后重新启动，交互的归属与话题池都还在；
- 重复启停不读回、不保存、也不清理记忆生成的工作：保存的生成工作、任务历史与拒绝文件的字节不变；
- 话题根目录留有旧版本的话题日志时启动失败，日志字节不变，话题线程已关闭、没有挂载路由、短期库没有
  创建，再次停止可以安全返回；
- 短期记忆停用时写作以停用拒绝、不创建库文件；启用而没有模型时库照常打开、写作以没有写作者拒绝；库
  打不开时即使没有模型也先报告存储不可用；
- 只有短期能加工时才启动写进展的消费者；再加上给了调度器并且开启了感知扫描时才注册周期检查（不重入、按配置
  的周期），停止之后调度器上不留下任务；注册之后调度器自己运行检查，不经任何显式请求就写成进展；
- 有模型时话题照常命名，与短期记忆是否启用、折叠摘要按规则还是用模型写都无关；
- 短期库打不开时系统照常启动并记下启动错误，写作以存储不可用拒绝，库文件保持原样，话题照常接收与
  回读；恢复原库并重启后，重交的一轮核对为已收下，显式写作补齐缺口；短期能加工时中期存储仍不可用；
- 启动在开馆途中被取消：等线程上的开馆结束才退出，传出的是取消，已经占用的话题目录释放、可以立即重新
  打开，短期库没有创建；
- 停止时话题线程上还有写到一半的一轮、名额已经用尽、它的调用方也已离开：停止等它写完再闭馆，重启后核对为
  已收下；
- 启动在短期库建立连接时被取消（取消一次、两次，或放行后开库失败）：启动等开库真正结束才退出，传出的
  是取消；已经建立的连接随收尾关闭，话题线程已关闭，没有挂载路由；
- 挂载公共入口到一半失败：传出原来的错误，已挂载的局部路由、事件转发与公共路由都已撤销，其他组件的
  注册保留，短期库与话题线程都已关闭，再次停止可以安全返回；收尾中某一步失败时其余步骤照常执行，
  传出的仍是最初的启动错误；正常停止时报告首个错误，短期库关闭失败时话题库照样关闭、话题线程照样退出。
  消费者退出、话题停止接受、卸载入口之后才闭馆。
"""

import asyncio
import logging
import sqlite3
import threading
from pathlib import Path

import pytest

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.components.scheduler.async_scheduler import AsyncMaintenanceScheduler
from hivememory.config.patchouli import PatchouliConfig
from hivememory.config.runtime import MaintenanceTasksConfig, SchedulerConfig
from hivememory.core.constants import SYSTEM_AGENT_ID
from hivememory.core.errors import ResourceUnavailableError, StorageReadError
from hivememory.core.models import ProgressEntry, ProgressTask
from hivememory.i18n import get_topic_naming_prompt_text
from hivememory.memory_library.short_term import ShortTermMemoryStore
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.system import PatchouliSystem
from hivememory.patchouli.topics.runtime import DEFAULT_OPERATION_LIMIT
from tests.helpers.llm import DEFAULT_LLM_PARAMS, CallbackLLMService
from tests.helpers.sessions import make_interaction
from tests.helpers.topics import wait_for_progress
from tests.helpers.workspace import make_identity_scope

_ROOT_SCOPE = make_identity_scope(user_id="u1", agent_id=SYSTEM_AGENT_ID)
_WORKSPACE = _ROOT_SCOPE.workspace_identity
_NAMED_TITLE = "部署方案的比较"


def _config(tmp_path, **sections) -> PatchouliConfig:
    return PatchouliConfig.model_validate(
        {
            "agent_profiles": {"root_dir": str(tmp_path / "agents")},
            "shutdown": {
                "pending_work_file": str(tmp_path / "saved" / "pending_generation.json"),
                "task_history_file": str(tmp_path / "saved" / "task_history.json"),
            },
            **sections,
        }
    )


def _system(
    tmp_path,
    bus: GlobalSystemBus | None = None,
    *,
    llm=None,
    scheduler: AsyncMaintenanceScheduler | None = None,
    scheduler_config: SchedulerConfig | None = None,
    **sections,
) -> PatchouliSystem:
    return PatchouliSystem(
        _config(tmp_path, **sections),
        global_bus=bus or GlobalSystemBus(),
        scheduler=scheduler,
        scheduler_config=scheduler_config,
        llm_service=llm,
        llm_params=None if llm is None else DEFAULT_LLM_PARAMS,
    )


def _model() -> CallbackLLMService:
    """命名时交回标题与摘要，写进展时交回一条正文。"""

    async def complete(messages, params) -> str:
        if messages[0]["content"] == get_topic_naming_prompt_text("system_prompt"):
            return f'{{"title": "{_NAMED_TITLE}", "summary": "比较两套部署方案"}}'
        return '{"entry": "比较了两套部署方案"}'

    return CallbackLLMService(complete=complete)


async def _submit(bus: GlobalSystemBus, interaction_id: str, target: str = "NEW_TOPIC"):
    return await bus.request(
        PatchouliRoutes.INTERACTION_SUBMIT,
        identity_scope=_ROOT_SCOPE,
        interaction=make_interaction(interaction_id, "比较两套部署方案"),
        target_topic_id=target,
        origin="import_bus",
    )


def _short_term_store(system: PatchouliSystem) -> ShortTermMemoryStore:
    store = system.runtime.memory_library.short_term
    assert store is not None
    return store


def _consumers() -> list[asyncio.Task]:
    """正在运行的短期消费者。"""
    return [task for task in asyncio.all_tasks() if task.get_name() == "short-term-consumer"]


async def _write(system: PatchouliSystem, topic_id: str, first: int, last: int) -> ProgressEntry:
    """经局部路由提交一项任务，等短期的消费者写成，交回写成的这一条。"""
    task = ProgressTask(
        belong_to=_WORKSPACE, topic_id=topic_id, first_position=first, last_position=last
    )
    await system.runtime.local_bus.request(
        PatchouliLocalRoutes.SHORT_TERM_SUBMIT_PROGRESS_TASKS, (task,)
    )
    entries = await wait_for_progress(_short_term_store(system), _WORKSPACE, topic_id, last)
    return entries[-1]


async def _check_profiles(system: PatchouliSystem, bus: GlobalSystemBus) -> None:
    library = system.runtime.memory_library
    assert library.agent_profiles is not None
    assert system.runtime.agent_profiles is library.agent_profiles
    assert (await library.check_storage_health()).healthy
    assert await bus.request(PatchouliRoutes.STORAGE_AVAILABLE) is False

    await bus.request(PatchouliRoutes.AGENT_PROFILE_CREATE, "scribe", {"persona": "记录结论"})
    profile = await bus.request(PatchouliRoutes.GET_AGENT_PROFILE, "scribe")
    assert profile.persona == "记录结论"


@pytest.mark.asyncio
async def test_restart_preserves_edited_profile_and_does_not_append_the_same_turn_twice(tmp_path):
    bus = GlobalSystemBus()
    system = _system(tmp_path, bus)
    path = tmp_path / "agents" / "scribe.md"
    await system.start()
    try:
        assert not path.parent.exists()
        await _check_profiles(system, bus)
        edited = path.read_bytes().replace("记录结论".encode(), "记录结论和依据".encode())
        path.write_bytes(edited)
        profile = await bus.request(PatchouliRoutes.GET_AGENT_PROFILE, "scribe")
        assert profile.persona == "记录结论和依据"
        result = await _submit(bus, "I1")
    finally:
        await system.stop()

    restarted = _system(tmp_path, bus)
    await restarted.start()
    try:
        profile = await bus.request(PatchouliRoutes.GET_AGENT_PROFILE, "scribe")
        assert profile.persona == "记录结论和依据"
        assert await bus.request(PatchouliRoutes.STORAGE_AVAILABLE) is False
        known = await bus.request(
            PatchouliRoutes.TOPIC_OF_INTERACTION, identity_scope=_ROOT_SCOPE, interaction_id="I1"
        )
        pool = await bus.request(
            PatchouliRoutes.TOPIC_LIST_ACTIVE, identity_scope=_ROOT_SCOPE, include_empty=True
        )
        resent = await _submit(bus, "I1")
        detail = await bus.request(
            PatchouliRoutes.TOPIC_GET_DETAIL, identity_scope=_ROOT_SCOPE, topic_id=result.topic_id
        )
    finally:
        await restarted.stop()

    assert path.read_bytes() == edited
    assert list(path.parent.iterdir()) == [path]
    assert (result.appended, result.new_topic) == (True, True)
    assert known == result.topic_id
    assert [item.overview.topic.topic_id for item in pool] == [result.topic_id]
    assert (resent.topic_id, resent.appended) == (result.topic_id, False)
    assert detail.overview.interaction_count == 1
    assert detail.last_turn.user == "比较两套部署方案"


def _observe_library_close(
    system: PatchouliSystem, bus: GlobalSystemBus, monkeypatch
) -> asyncio.Event:
    """在真实闭馆时核对：两级入口都已撤下，话题已经停止接受，短期的消费者已经退出。"""
    other_routes = set(bus.list_routes())
    library = system.runtime.memory_library
    close = library.close
    closed = asyncio.Event()

    async def close_after_unmount(*, on_topic_thread) -> None:
        assert set(bus.list_routes()) == other_routes
        assert not system.runtime.local_routes_registered
        assert not _consumers()
        with pytest.raises(ResourceUnavailableError):
            await system.runtime.topics.list_workspaces()
        await close(on_topic_thread=on_topic_thread)
        closed.set()

    monkeypatch.setattr(library, "close", close_after_unmount)
    return closed


@pytest.mark.asyncio
async def test_repeated_start_and_stop_leave_unassembled_storage_and_work_untouched(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    saved = tmp_path / "saved"
    files = {
        tmp_path / ".hivememory" / "memory.db": b"not a database",
        tmp_path / "data" / "archived" / "archive_index.json": b"not JSON",
        saved / "pending_generation.json": b'{"items":[{"kind":"settle"}]}',
        saved / "task_history.json": b'{"tasks":[]}',
        saved / "pending_generation.rejected-20261201.json": b"broken",
    }
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    before = set(tmp_path.rglob("*"))

    for _ in range(2):
        bus = GlobalSystemBus()
        system = _system(tmp_path, bus)
        closed = _observe_library_close(system, bus, monkeypatch)
        await system.start()
        await system.stop()
        assert closed.is_set()

    assert set(tmp_path.rglob("*")) == before
    assert {path: path.read_bytes() for path in files} == files


@pytest.mark.asyncio
async def test_library_open_failure_stops_before_topics_and_still_closes(tmp_path, monkeypatch):
    bus = GlobalSystemBus()
    system = _system(tmp_path, bus)
    closed = _observe_library_close(system, bus, monkeypatch)
    failure = OSError("library open failed")

    async def fail_open(*, on_topic_thread) -> None:
        with pytest.raises(ResourceUnavailableError):
            await system.runtime.topics.list_workspaces()
        raise failure

    monkeypatch.setattr(system.runtime.memory_library, "open", fail_open)
    with pytest.raises(OSError) as error:
        await system.start()

    assert error.value is failure
    assert closed.is_set()
    await _assert_shut_down(system)


@pytest.mark.asyncio
async def test_legacy_topic_logs_stop_the_start_and_stay_untouched(tmp_path):
    database = tmp_path / "short_term.db"
    system = _system(tmp_path, short_term={"enabled": True, "db_path": str(database)})
    root = system.runtime.topic_dir
    root.mkdir(parents=True, exist_ok=True)
    legacy = root / "0f1e2d3c.jsonl"
    legacy.write_bytes(b'{"kind":"created"}\n')

    with pytest.raises(StorageReadError) as error:
        await system.start()
    await system.stop()

    assert error.value.details["reason"] == "legacy_topic_logs"
    assert legacy.read_bytes() == b'{"kind":"created"}\n'
    await _assert_shut_down(system)
    assert not database.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("short_term", "llm", "damaged", "reason", "database_created"),
    [
        ({}, _model, False, "short_term_disabled", False),
        ({"enabled": True}, None, False, "short_term_writer_unavailable", True),
        ({"enabled": True}, None, True, "short_term_storage_unavailable", True),
    ],
    ids=["disabled", "enabled-without-model", "damaged-without-model"],
)
async def test_short_term_writing_is_rejected_by_how_the_instance_assembled_it(
    tmp_path, short_term, llm, damaged, reason, database_created
):
    database = tmp_path / "short_term.db"
    if damaged:
        database.write_bytes(b"not a database" * 64)
    bus = GlobalSystemBus()
    system = _system(
        tmp_path,
        bus,
        llm=None if llm is None else llm(),
        short_term={**short_term, "db_path": str(database)},
    )
    await system.start()
    try:
        topic_id = (await _submit(bus, "I1")).topic_id
        with pytest.raises(ResourceUnavailableError) as rejected:
            await _write(system, topic_id, 1, 1)
    finally:
        await system.stop()

    assert rejected.value.details == {"resource": "short_term", "reason": reason}
    assert database.exists() is database_created


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "short_term",
        "with_model",
        "damaged",
        "with_scheduler",
        "scan_enabled",
        "consuming",
        "registered",
    ),
    [
        ({"enabled": False}, True, False, True, True, False, False),
        ({"enabled": True}, False, False, True, True, False, False),
        ({"enabled": True}, True, True, True, True, False, False),
        ({"enabled": True}, True, False, False, True, True, False),
        ({"enabled": True}, True, False, True, False, True, False),
        ({"enabled": True}, True, False, True, True, True, True),
    ],
    ids=[
        "short-term-disabled",
        "without-writer",
        "store-unopenable",
        "without-scheduler",
        "scan-disabled",
        "writable",
    ],
)
async def test_the_consumer_and_the_perception_scan_start_only_when_short_term_can_write(
    tmp_path, short_term, with_model, damaged, with_scheduler, scan_enabled, consuming, registered
):
    database = tmp_path / "short_term.db"
    if damaged:
        database.write_bytes(b"not a database" * 64)
    scheduler = AsyncMaintenanceScheduler() if with_scheduler else None
    system = _system(
        tmp_path,
        llm=_model() if with_model else None,
        scheduler=scheduler,
        scheduler_config=SchedulerConfig(
            tasks=MaintenanceTasksConfig(
                enable_perception_scan=scan_enabled, perception_scan_interval_seconds=7.0
            )
        ),
        short_term={**short_term, "db_path": str(database)},
    )
    await system.start()
    try:
        consumers = _consumers()
        tasks = [] if scheduler is None else scheduler.list_tasks()
        specs = [
            (spec.task_key, spec.interval_seconds, spec.non_reentrant, spec.skip_if_running)
            for spec in tasks
        ]
    finally:
        await system.stop()

    assert bool(consumers) is consuming
    assert specs == ([("patchouli.perception_scan", 7.0, True, True)] if registered else [])
    assert scheduler is None or scheduler.list_tasks() == []


@pytest.mark.asyncio
async def test_a_started_system_writes_progress_on_its_own(tmp_path):
    """积量阈值 1 token：每收下一轮，周期检查就把它划成一段交给短期记忆。"""
    bus = GlobalSystemBus()
    scheduler = AsyncMaintenanceScheduler(tick_seconds=0.01)
    system = _system(
        tmp_path,
        bus,
        llm=_model(),
        scheduler=scheduler,
        scheduler_config=SchedulerConfig(
            tasks=MaintenanceTasksConfig(perception_scan_interval_seconds=0.05)
        ),
        short_term={"enabled": True, "db_path": str(tmp_path / "short_term.db")},
        perception={"progress_record_after_tokens": 1},
    )
    await system.start()
    scheduler.start()
    try:
        topic_id = (await _submit(bus, "I1")).topic_id
        entries = await wait_for_progress(_short_term_store(system), _WORKSPACE, topic_id, 1)
    finally:
        await scheduler.stop()
        await system.stop()

    assert [(entry.first_position, entry.last_position) for entry in entries] == [(1, 1)]


@pytest.mark.asyncio
async def test_topics_are_named_whether_or_not_short_term_or_the_fold_writer_use_the_model(
    tmp_path,
):
    """短期记忆停用、折叠摘要按规则写，有模型时话题照样命名。"""
    bus = GlobalSystemBus()
    system = _system(
        tmp_path, bus, llm=_model(), perception={"engine": {"summary_writer": {"type": "simple"}}}
    )
    await system.start()
    try:
        await _submit(bus, "I1")
        async with asyncio.timeout(5):
            while True:
                (item,) = await bus.request(
                    PatchouliRoutes.TOPIC_LIST_ACTIVE, identity_scope=_ROOT_SCOPE
                )
                if item.overview.topic.topic_title == _NAMED_TITLE:
                    break
                await asyncio.sleep(0.01)
    finally:
        await system.stop()


@pytest.mark.asyncio
async def test_unopenable_short_term_store_leaves_topics_working_until_it_is_restored(
    tmp_path, caplog
):
    database = tmp_path / "short_term.db"
    sections = {"short_term": {"enabled": True, "db_path": str(database)}}
    bus = GlobalSystemBus()

    system = _system(tmp_path, bus, llm=_model(), **sections)
    await system.start()
    try:
        topic_id = (await _submit(bus, "I1")).topic_id
        await _write(system, topic_id, 1, 1)
    finally:
        await system.stop()
    original = database.read_bytes()
    damaged = b"not a database" * 64
    database.write_bytes(damaged)

    system = _system(tmp_path, bus, llm=_model(), **sections)
    with caplog.at_level(logging.ERROR):
        await system.start()
    try:
        received = await _submit(bus, "I2", target=topic_id)
        with pytest.raises(ResourceUnavailableError) as rejected:
            await _write(system, topic_id, 2, 2)
        read_back = await system.runtime.local_bus.request(
            PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS, ((topic_id, 1, 2),), belong_to=_WORKSPACE
        )
    finally:
        await system.stop()

    assert rejected.value.details["reason"] == "short_term_storage_unavailable"
    assert "reason=short_term_storage_unavailable" in caplog.text
    assert database.read_bytes() == damaged
    assert (received.topic_id, received.appended) == (topic_id, True)
    assert [turn.interaction.interaction_id for turn in read_back] == ["I1", "I2"]

    database.write_bytes(original)
    system = _system(tmp_path, bus, llm=_model(), **sections)
    await system.start()
    try:
        resent = await _submit(bus, "I2", target=topic_id)
        filled = await _write(system, topic_id, 2, 2)
        mid_term_available = await system.runtime.local_bus.request(
            PatchouliLocalRoutes.RUNTIME_STORAGE_HEALTH
        )
    finally:
        await system.stop()

    assert resent.appended is False
    assert (filled.entry_number, filled.first_position, filled.last_position) == (2, 2, 2)
    assert mid_term_available is False


async def _assert_shut_down(system: PatchouliSystem) -> None:
    """话题停止接受、话题线程已退出，局部路由都已卸下，短期库（装配了的话）不再可读。"""
    with pytest.raises(ResourceUnavailableError) as topics:
        await system.runtime.topics.list_workspaces()
    assert topics.value.details["reason"] == "shutting_down"
    assert not [t for t in threading.enumerate() if t.name.startswith("patchouli-topics")]
    assert not set(PatchouliLocalRoutes.ALL) & set(system.runtime.list_local_routes())
    if system.runtime.memory_library.short_term is not None:
        with pytest.raises(RuntimeError, match="尚未打开或已经关闭"):
            await _short_term_store(system).list_entries(_WORKSPACE, "A")
    await system.stop()


@pytest.mark.asyncio
async def test_a_start_cancelled_while_opening_the_library_releases_the_topic_directory(
    tmp_path, monkeypatch
):
    database = tmp_path / "short_term.db"
    bus = GlobalSystemBus()
    system = _system(tmp_path, bus)
    await system.start()
    topic_id = (await _submit(bus, "I1")).topic_id
    await system.stop()

    system = _system(tmp_path, bus, short_term={"enabled": True, "db_path": str(database)})
    store = system.runtime.memory_library.topics
    assert store is not None
    opening, release = threading.Event(), threading.Event()
    open_store = store.open

    def open_slowly() -> None:
        opening.set()
        assert release.wait(5)
        open_store()
        # 读一次，占住这个 Workspace 的目录。
        assert store.get_topics(_WORKSPACE, (topic_id,)) != ()

    monkeypatch.setattr(store, "open", open_slowly)
    starting = asyncio.create_task(system.start())
    assert await asyncio.to_thread(opening.wait, 5)
    starting.cancel()
    await asyncio.sleep(0)
    assert not starting.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await starting

    assert not database.exists()
    await _assert_shut_down(system)
    system = _system(tmp_path, bus)
    await system.start()
    try:
        assert (await _submit(bus, "I1", target=topic_id)).appended is False
    finally:
        await system.stop()


@pytest.mark.asyncio
async def test_stopping_at_full_capacity_writes_the_turn_whose_caller_has_left(
    tmp_path, monkeypatch
):
    bus = GlobalSystemBus()
    system = _system(tmp_path, bus)
    await system.start()
    store = system.runtime.memory_library.topics
    assert store is not None
    appending, release = threading.Event(), threading.Event()
    append = store.append

    def append_slowly(*args):
        appending.set()
        assert release.wait(5)
        return append(*args)

    monkeypatch.setattr(store, "append", append_slowly)
    caller = asyncio.create_task(_submit(bus, "I1"))
    assert await asyncio.to_thread(appending.wait, 5)
    queries = [
        asyncio.create_task(system.runtime.topics.list_workspaces())
        for _ in range(DEFAULT_OPERATION_LIMIT - 1)
    ]
    await asyncio.sleep(0)
    with pytest.raises(ResourceUnavailableError) as full:
        await system.runtime.topics.list_workspaces()
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller

    stopping = asyncio.create_task(system.stop())
    await asyncio.sleep(0)
    release.set()
    await stopping

    assert full.value.details["reason"] == "capacity_rejected"
    assert await asyncio.gather(*queries) == [(_WORKSPACE,)] * len(queries)
    await _assert_shut_down(system)
    system = _system(tmp_path, bus)
    await system.start()
    try:
        resent = await _submit(bus, "I1")
    finally:
        await system.stop()
    assert (resent.appended, resent.new_topic) == (False, False)


class _GatedOpen:
    """短期库的连接停在建立之前，放行后照常建立（或以 ``fail`` 失败）；其余连接照常。"""

    def __init__(self, database: Path, *, fail: bool) -> None:
        self._database = database
        self._fail = fail
        self._connect = sqlite3.connect
        self.entered = threading.Event()
        self.release = threading.Event()
        self.connections: list[sqlite3.Connection] = []

    def __call__(self, target, *args, **kwargs):
        if Path(target) != self._database:
            return self._connect(target, *args, **kwargs)
        self.entered.set()
        self.release.wait(timeout=5)
        if self._fail:
            raise sqlite3.OperationalError("unable to open database file")
        connection = self._connect(target, *args, **kwargs)
        self.connections.append(connection)
        return connection


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cancels", "open_fails", "opened"),
    [(1, False, 1), (2, False, 1), (1, True, 0)],
    ids=["cancelled-once", "cancelled-twice", "open-fails-after-cancel"],
)
async def test_cancelled_start_waits_for_the_store_to_open_and_closes_what_it_opened(
    tmp_path, monkeypatch, cancels, open_fails, opened
):
    database = tmp_path / "short_term.db"
    gate = _GatedOpen(database, fail=open_fails)
    monkeypatch.setattr(sqlite3, "connect", gate)
    bus = GlobalSystemBus()
    system = _system(
        tmp_path, bus, llm=_model(), short_term={"enabled": True, "db_path": str(database)}
    )
    closed = _observe_library_close(system, bus, monkeypatch)

    starting = asyncio.create_task(system.start())
    assert await asyncio.to_thread(gate.entered.wait, 5)
    for _ in range(cancels):
        starting.cancel()
        await asyncio.sleep(0)
    assert not starting.done()
    gate.release.set()

    with pytest.raises(asyncio.CancelledError):
        await starting
    assert closed.is_set()
    assert len(gate.connections) == opened
    for connection in gate.connections:
        with pytest.raises(sqlite3.ProgrammingError):
            connection.execute("SELECT 1")
    await _assert_shut_down(system)


def _failing_registration(bus: GlobalSystemBus, monkeypatch, failing_route: str) -> None:
    """让公共入口挂载到 ``failing_route`` 时失败，之前的路由照常注册。"""
    register = bus.register

    def register_until_failure(route, handler):
        if route == failing_route:
            raise RuntimeError("register failed")
        register(route, handler)

    monkeypatch.setattr(bus, "register", register_until_failure)


async def _unrelated_route() -> str:
    return "other"


@pytest.mark.asyncio
async def test_start_interrupted_while_mounting_undoes_its_mounts_and_closes_its_resources(
    tmp_path, monkeypatch
):
    database = tmp_path / "short_term.db"
    bus = GlobalSystemBus()
    bus.register("other.route", _unrelated_route)
    system = _system(
        tmp_path, bus, llm=_model(), short_term={"enabled": True, "db_path": str(database)}
    )
    global_routes = set(bus.list_routes())
    local_events = set(system.runtime.local_bus.list_events())
    closed = _observe_library_close(system, bus, monkeypatch)
    _failing_registration(bus, monkeypatch, PatchouliRoutes.TOPIC_LIST_ACTIVE)

    with pytest.raises(RuntimeError, match="register failed"):
        await system.start()

    assert set(bus.list_routes()) == global_routes
    assert set(system.runtime.local_bus.list_events()) == local_events
    assert closed.is_set()
    assert database.exists()
    await _assert_shut_down(system)


@pytest.mark.asyncio
async def test_failed_cleanup_step_does_not_hide_the_start_error_or_skip_the_rest(
    tmp_path, monkeypatch
):
    bus = GlobalSystemBus()
    system = _system(tmp_path, bus, llm=_model(), short_term={"enabled": True})
    closed = _observe_library_close(system, bus, monkeypatch)
    _failing_registration(bus, monkeypatch, PatchouliRoutes.TOPIC_LIST_ACTIVE)
    short_term = system.runtime.short_term_runtime
    close_short_term = short_term.close

    async def close_then_fail() -> None:
        await close_short_term()
        raise OSError("close failed")

    monkeypatch.setattr(short_term, "close", close_then_fail)

    with pytest.raises(RuntimeError, match="register failed"):
        await system.start()

    assert not bus.list_routes()
    assert closed.is_set()
    # 之后再次停止时不再注入关闭失败。
    monkeypatch.setattr(short_term, "close", close_short_term)
    await _assert_shut_down(system)


@pytest.mark.asyncio
async def test_stop_reports_the_first_failure_and_still_closes_topics_when_short_term_fails(
    tmp_path, monkeypatch, caplog
):
    bus = GlobalSystemBus()
    system = _system(tmp_path, bus, llm=_model(), short_term={"enabled": True})
    await system.start()
    await _submit(bus, "I1")
    short_term, store = system.runtime.short_term_runtime, _short_term_store(system)
    close_short_term, close_store = short_term.close, store.close

    async def close_then_fail() -> None:
        await close_short_term()
        raise OSError("close failed")

    async def close_store_then_fail() -> None:
        await close_store()
        raise RuntimeError("library close failed")

    monkeypatch.setattr(short_term, "close", close_then_fail)
    monkeypatch.setattr(store, "close", close_store_then_fail)

    with pytest.raises(OSError, match="close failed"):
        await system.stop()

    assert "step=memory_library" in caplog.text
    assert not bus.list_routes()
    # 之后再次停止时不再注入关闭失败。
    monkeypatch.setattr(short_term, "close", close_short_term)
    monkeypatch.setattr(store, "close", close_store)
    await _assert_shut_down(system)
    # 话题目录已经释放，同一轮重交核对为已收下。
    system = _system(tmp_path, bus)
    await system.start()
    try:
        assert (await _submit(bus, "I1")).appended is False
    finally:
        await system.stop()
