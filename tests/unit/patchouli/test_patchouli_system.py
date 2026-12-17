"""PatchouliSystem 的启停：话题系统随系统启动与接收，重启后接着用，没有装配的记忆生成的工作文件不被触碰。

被测对象：真实装配的 ``PatchouliSystem``（记忆系统重设计期间不装配中期记忆与记忆生成，不连向量
服务），经全局总线调用它的公开路由；话题根目录由测试夹具隔离到临时目录。
保护的契约：
- 一轮交互经公开提交路由写进话题时间线；停止之后重新启动，交互的归属与话题池都还在；
- 重复启停不读回、不保存、也不清理记忆生成的工作：保存的生成工作、任务历史与拒绝文件的字节不变；
- 话题根目录留有旧版本的话题日志时启动失败，日志字节不变。
"""

import pytest

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.config.patchouli import PatchouliConfig
from hivememory.core.constants import SYSTEM_AGENT_ID
from hivememory.core.errors import StorageReadError
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.patchouli.system import PatchouliSystem
from tests.helpers.sessions import make_interaction
from tests.helpers.workspace import make_identity_scope

_ROOT_SCOPE = make_identity_scope(user_id="u1", agent_id=SYSTEM_AGENT_ID)


def _config(tmp_path) -> PatchouliConfig:
    return PatchouliConfig.model_validate(
        {
            "agent_profiles": {"root_dir": str(tmp_path / "agents")},
            "shutdown": {
                "pending_work_file": str(tmp_path / "saved" / "pending_generation.json"),
                "task_history_file": str(tmp_path / "saved" / "task_history.json"),
            },
        }
    )


def _system(tmp_path, bus: GlobalSystemBus | None = None) -> PatchouliSystem:
    return PatchouliSystem(_config(tmp_path), global_bus=bus or GlobalSystemBus())


async def _submit(bus: GlobalSystemBus, interaction_id: str):
    return await bus.request(
        PatchouliRoutes.INTERACTION_SUBMIT,
        identity_scope=_ROOT_SCOPE,
        interaction=make_interaction(interaction_id, "比较两套部署方案"),
        target_topic_id="NEW_TOPIC",
        origin="import_bus",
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
