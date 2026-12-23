"""完整宿主的模型就绪：Patchouli 没有装配能力时，健康状态与就绪服务给出同一个回答。"""

from __future__ import annotations

import pytest

from hivememory.config.app import HiveMemoryConfig
from hivememory.config.patchouli import PatchouliConfig, QdrantConfig
from hivememory.core.models.model_definition import ModelSelection
from hivememory.system.system import HiveMemorySystem

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_host_is_ready_without_resolving_the_patchouli_configuration():
    """配置里写着清单外的模型和连不上的存储，也不影响启动：没有能力读取它们。"""
    config = HiveMemoryConfig(
        runtime_events={"enabled": False},
        patchouli=PatchouliConfig(
            llm=ModelSelection(model_id="not-in-the-registry"),
            storage=QdrantConfig(host="storage.invalid", port=1),
        ),
    )
    system = HiveMemorySystem.build(config=config)
    await system.start()
    try:
        await system.readiness_service.warmup_models()
        health = await system.health()

        assert await system.readiness_service.readiness() == {
            "status": "ready",
            "models_ready": True,
        }
        assert health["models_ready"] is True
        assert health["subsystems"]["patchouli"]["status"] == "empty"
    finally:
        await system.stop()

    # 停止之后没有处理者，不能把路由缺失当成没有启用模型。
    with pytest.raises(KeyError):
        await system.readiness_service.readiness()
