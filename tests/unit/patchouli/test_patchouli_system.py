"""PatchouliSystem 的启停：话题系统随系统启动与接收，重启后接着用，没有装配的记忆生成的工作文件不被触碰；
短期记忆按配置装配，库打不开时不影响话题。

被测对象：真实装配的 ``PatchouliSystem``（不装配中期记忆与记忆生成，不连向量服务），经全局总线
调用它的公开路由，短期写作经它的局部路由；话题根目录由测试夹具隔离到临时目录，模型是可控的替身。
保护的契约：
- 一轮交互经公开提交路由写进话题时间线；停止之后重新启动，交互的归属与话题池都还在；
- 重复启停不读回、不保存、也不清理记忆生成的工作：保存的生成工作、任务历史与拒绝文件的字节不变；
- 话题根目录留有旧版本的话题日志时启动失败，日志字节不变；
- 短期记忆停用时写作以停用拒绝、不创建库文件；启用而没有模型时库照常打开、写作以没有写作者拒绝；
- 有模型时话题照常命名，与短期记忆是否启用、折叠摘要按规则还是用模型写都无关；
- 短期库打不开时系统照常启动并记下启动错误，写作以存储不可用拒绝，库文件保持原样，话题照常接收与
  回读；恢复原库并重启后，重交的一轮核对为已收下，显式写作补齐缺口；短期可写时中期存储仍不可用。
"""

import asyncio
import logging

import pytest

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.config.patchouli import PatchouliConfig
from hivememory.core.constants import SYSTEM_AGENT_ID
from hivememory.core.errors import ResourceUnavailableError, StorageReadError
from hivememory.i18n import get_topic_naming_prompt_text
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.system import PatchouliSystem
from tests.helpers.llm import DEFAULT_LLM_PARAMS, CallbackLLMService
from tests.helpers.sessions import make_interaction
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
    tmp_path, bus: GlobalSystemBus | None = None, *, llm=None, **sections
) -> PatchouliSystem:
    return PatchouliSystem(
        _config(tmp_path, **sections),
        global_bus=bus or GlobalSystemBus(),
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


async def _write(system: PatchouliSystem, topic_id: str, first: int, last: int):
    return await system.runtime.local_bus.request(
        PatchouliLocalRoutes.SHORT_TERM_WRITE_PROGRESS_ENTRY,
        topic_id,
        first,
        last,
        belong_to=_WORKSPACE,
    )


@pytest.mark.asyncio
async def test_the_system_receives_a_turn_and_resumes_its_topics_after_a_restart(tmp_path):
    bus = GlobalSystemBus()
    system = _system(tmp_path, bus)
    await system.start()
    try:
        result = await _submit(bus, "I1")
    finally:
        await system.stop()

    restarted = _system(tmp_path, bus)
    await restarted.start()
    try:
        known = await bus.request(
            PatchouliRoutes.TOPIC_OF_INTERACTION, identity_scope=_ROOT_SCOPE, interaction_id="I1"
        )
        pool = await bus.request(
            PatchouliRoutes.TOPIC_LIST_ACTIVE, identity_scope=_ROOT_SCOPE, include_empty=True
        )
        resent = await _submit(bus, "I1")
    finally:
        await restarted.stop()

    assert (result.appended, result.new_topic) == (True, True)
    assert known == result.topic_id
    assert [snapshot.topic_id for snapshot in pool] == [result.topic_id]
    assert (resent.topic_id, resent.appended) == (result.topic_id, False)


@pytest.mark.asyncio
async def test_repeated_start_and_stop_leave_generation_work_files_untouched(tmp_path):
    saved = tmp_path / "saved"
    saved.mkdir()
    files = {
        saved / "pending_generation.json": b'{"items":[{"kind":"settle"}]}',
        saved / "task_history.json": b'{"tasks":[]}',
        saved / "pending_generation.rejected-20261201.json": b"broken",
    }
    for path, content in files.items():
        path.write_bytes(content)

    for _ in range(2):
        system = _system(tmp_path)
        await system.start()
        await system.stop()

    assert {path: path.read_bytes() for path in files} == files


@pytest.mark.asyncio
async def test_legacy_topic_logs_stop_the_start_and_stay_untouched(tmp_path):
    system = _system(tmp_path)
    root = system.runtime.topic_dir
    root.mkdir(parents=True, exist_ok=True)
    legacy = root / "0f1e2d3c.jsonl"
    legacy.write_bytes(b'{"kind":"created"}\n')

    with pytest.raises(StorageReadError) as error:
        await system.start()

    assert error.value.details["reason"] == "legacy_topic_logs"
    assert legacy.read_bytes() == b'{"kind":"created"}\n'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("short_term", "llm", "reason", "database_created"),
    [
        ({}, _model, "short_term_disabled", False),
        ({"enabled": True}, None, "short_term_writer_unavailable", True),
    ],
    ids=["disabled", "enabled-without-model"],
)
async def test_short_term_writing_is_rejected_by_how_the_instance_assembled_it(
    tmp_path, short_term, llm, reason, database_created
):
    database = tmp_path / "short_term.db"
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
                (snapshot,) = await bus.request(
                    PatchouliRoutes.TOPIC_LIST_ACTIVE, identity_scope=_ROOT_SCOPE
                )
                if snapshot.topic_title == _NAMED_TITLE:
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
