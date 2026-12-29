"""宿主用共享模型服务和调度器驱动 Patchouli 写进展，重新装配后从已写位置继续。"""

import asyncio

import pytest

from hivememory.config.app import HiveMemoryConfig
from hivememory.config.patchouli import PatchouliConfig
from hivememory.core.constants import NEW_TOPIC
from hivememory.core.models.model_definition import ModelSelection
from hivememory.infrastructure.llm import LiteLLMService
from hivememory.infrastructure.llm.base import LLMCompletion, LLMRequestParams
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.contracts.progress_tasks import ProgressTask
from hivememory.system.assembler import SystemAssembler
from tests.helpers.topics import make_interaction
from tests.helpers.workspace import make_workspace_identity

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture
def patchouli(tmp_path) -> PatchouliConfig:
    return PatchouliConfig.model_validate(
        {
            "llm": {"model_id": "deepseek-chat"},
            "topics": {"enabled": True},
            "short_term": {"enabled": True, "generation_enabled": True},
            "memory_library": {
                "topics": {"root_dir": str(tmp_path / "topics")},
                "short_term": {"db_path": str(tmp_path / "short_term" / "progress.db")},
            },
        }
    )


async def test_host_writes_progress_with_the_shared_service_and_the_registry_model(
    patchouli, monkeypatch
):
    """宿主只交出共享的模型服务与注册表的解析入口：写作经它们按注册表的模型请求 JSON 输出。"""
    requests: list[LLMRequestParams] = []

    async def complete(self, messages, params):
        requests.append(params)
        return LLMCompletion(text='{"entry": "第一轮的进展"}')

    monkeypatch.setattr(LiteLLMService, "_complete", complete)
    config = HiveMemoryConfig(
        runtime_events={"enabled": False},
        patchouli=patchouli,
    )
    assembler = SystemAssembler(config)
    system = assembler.assemble()
    workspace = make_workspace_identity()

    await system.start()
    try:
        local_bus = system._patchouli._runtime.local_bus
        receipt = await local_bus.request(
            PatchouliLocalRoutes.TOPIC_RECEIVE,
            belong_to=workspace,
            requested_topic_id=NEW_TOPIC,
            interaction=make_interaction("a1"),
        )
        entry = await local_bus.request(
            PatchouliLocalRoutes.SHORT_TERM_WRITE_PROGRESS,
            task=ProgressTask(
                belong_to=workspace, topic_id=receipt.topic_id, first_position=1, last_position=1
            ),
        )
    finally:
        await system.stop()

    expected = assembler._build_registries().model_registry.resolve(
        ModelSelection(model_id="deepseek-chat")
    )
    assert requests == [expected.model_copy(update={"json_output": True})]
    assert entry.text == "第一轮的进展"


async def test_host_writes_progress_on_its_periodic_check_and_a_new_assembly_continues(
    patchouli, monkeypatch
):
    """宿主交出全局调度器与周期维护的配置：收下一轮之后，不再有请求，周期检查也把它写成进展。停止后
    另用一次新装配重启，下一条接着上次写到的位置，以上一条为背景。"""
    prompts: list[str] = []

    async def complete(self, messages, params):
        prompts.append(messages[-1]["content"])
        return LLMCompletion(text='{"entry": "上一轮的进展"}')

    monkeypatch.setattr(LiteLLMService, "_complete", complete)
    patchouli.perception.enabled = True
    # 每一轮都越过积量阈值，各成一段。
    patchouli.perception.progress_record_after_tokens = 1
    config = HiveMemoryConfig(
        runtime_events={"enabled": False},
        scheduler={"tick_seconds": 0.01, "tasks": {"perception_scan_interval_seconds": 0.02}},
        patchouli=patchouli,
    )
    workspace = make_workspace_identity()
    topic_id = NEW_TOPIC
    covered = []

    for position, key in enumerate(("a1", "a2"), start=1):
        system = SystemAssembler(config).assemble()
        await system.start()
        try:
            local_bus = system._patchouli._runtime.local_bus
            receipt = await local_bus.request(
                PatchouliLocalRoutes.TOPIC_RECEIVE,
                belong_to=workspace,
                requested_topic_id=topic_id,
                interaction=make_interaction(key),
            )
            topic_id = receipt.topic_id
            async with asyncio.timeout(5):
                while True:
                    positions = await local_bus.request(
                        PatchouliLocalRoutes.SHORT_TERM_LAST_POSITIONS,
                        belong_to=workspace,
                        topic_ids=(topic_id,),
                    )
                    if positions[topic_id] >= position:
                        break
                    await asyncio.sleep(0)
            covered.append(positions[topic_id])
        finally:
            await system.stop()

    assert covered == [1, 2]
    assert len(prompts) == 2
    assert "[旧进展记录]\n暂无" in prompts[0]
    assert "[Turn 1]" in prompts[0]
    assert "[旧进展记录]\n- 上一轮的进展" in prompts[1]
    assert "[Turn 2]" in prompts[1]
