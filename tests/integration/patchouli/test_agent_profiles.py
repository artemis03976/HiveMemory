"""独立运行的 Patchouli 经公开路由管理与解析图纸，关掉这项业务再打开，图纸仍在原处。"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.config.patchouli import PatchouliConfig
from hivememory.core.models import AgentProfile
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.patchouli.system import PatchouliSystem

pytestmark = pytest.mark.integration


def _config(root: Path, *, enabled: bool) -> PatchouliConfig:
    return PatchouliConfig.model_validate(
        {
            "agent_profiles": {"enabled": enabled},
            "memory_library": {"agent_profiles": {"root_dir": str(root)}},
        }
    )


@pytest.mark.asyncio
async def test_profile_survives_removing_and_restoring_the_business(tmp_path):
    root = tmp_path / "agent_profiles"
    reviewer = AgentProfile(agent_id="reviewer", title="审查员", persona="严格审查。")
    bus = GlobalSystemBus()

    first = PatchouliSystem(config=_config(root, enabled=True), global_bus=bus)
    await first.start()
    created = await bus.request(
        PatchouliRoutes.AGENT_PROFILE_CREATE,
        agent_id="reviewer",
        fields={"title": "审查员", "persona": "严格审查。"},
    )
    await first.stop()
    assert created.profile == reviewer
    saved = {path.name: path.read_bytes() for path in root.iterdir()}

    # 目录设置还在，但没有业务使用它：连内置图纸也没有人回答。
    without_profiles = PatchouliSystem(config=_config(root, enabled=False), global_bus=bus)
    await without_profiles.start()
    assert await without_profiles.health() == {"status": "empty"}
    with pytest.raises(KeyError, match="not registered"):
        await bus.request(PatchouliRoutes.GET_AGENT_PROFILE, None)
    await without_profiles.stop()
    assert {path.name: path.read_bytes() for path in root.iterdir()} == saved

    restored = PatchouliSystem(config=_config(root, enabled=True), global_bus=bus)
    await restored.start()
    assert await bus.request(PatchouliRoutes.GET_AGENT_PROFILE, "reviewer") == reviewer
    await restored.stop()


@pytest.mark.asyncio
async def test_concurrent_updates_of_different_fields_are_both_kept(tmp_path):
    """两次修改同时提交：各自从读到写不让出事件循环，后一次不会用旧内容盖掉前一次。"""
    bus = GlobalSystemBus()
    patchouli = PatchouliSystem(
        config=_config(tmp_path / "agent_profiles", enabled=True), global_bus=bus
    )
    await patchouli.start()
    await bus.request(PatchouliRoutes.AGENT_PROFILE_CREATE, agent_id="reviewer", fields={})

    await asyncio.gather(
        *(
            bus.request(PatchouliRoutes.AGENT_PROFILE_UPDATE, agent_id="reviewer", changes=changes)
            for changes in ({"title": "审查员"}, {"summary": "指出问题"}, {"persona": "严格审查。"})
        )
    )

    [stored] = await bus.request(PatchouliRoutes.AGENT_PROFILE_LIST)
    assert stored.profile == AgentProfile(
        agent_id="reviewer", title="审查员", summary="指出问题", persona="严格审查。"
    )
    assert await bus.request(PatchouliRoutes.AGENT_PROFILE_DELETE, agent_id="reviewer") is True
    await patchouli.stop()
