"""完整宿主只启用图纸业务：管理请求经 root API，执行端经读取视图，两边看到同一份图纸。"""

from __future__ import annotations

from pathlib import Path

import pytest

from hivememory.config import access as access_config
from hivememory.config.app import HiveMemoryConfig
from hivememory.config.files import SHIPPED_CONFIGS_DIR
from hivememory.core.access import CallerPrincipal, WorkingActor
from hivememory.core.constants import SYSTEM_AGENT_ID
from hivememory.core.errors import ResourceNotFoundError
from hivememory.core.models import ActorIdentity
from hivememory.core.models.workspace import resolve_default_workspace_identity
from hivememory.patchouli.contracts.errors import ProfileResolutionError
from hivememory.system.access import HTTP_ADAPTER
from hivememory.system.system import HiveMemorySystem

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def shipped_access_registrations(monkeypatch):
    """使用随仓库发布的访问登记，不读本机修改过的登记。"""
    for env, name in (
        (access_config.PRINCIPALS_FILE_ENV, "system_principals.example.yaml"),
        (access_config.WORKSPACE_ACTORS_FILE_ENV, "workspace_actors.example.yaml"),
    ):
        monkeypatch.setenv(env, str(SHIPPED_CONFIGS_DIR / name))


def _build_host(root: Path) -> HiveMemorySystem:
    return HiveMemorySystem.build(
        config=HiveMemoryConfig(
            runtime_events={"enabled": False},
            patchouli={
                "agent_profiles": {"enabled": True},
                "memory_library": {"agent_profiles": {"root_dir": str(root)}},
            },
        )
    )


async def _authenticate_manager(host: HiveMemorySystem) -> WorkingActor:
    """与 HTTP 管理请求相同：以 server 自身的来源认证默认用户的 system。"""
    return await host.access_gateway.authenticate(
        adapter=HTTP_ADAPTER,
        principal=CallerPrincipal(host.config.system.server_principal_id),
        credential=None,
        actor=ActorIdentity(user_id="default", agent_id=SYSTEM_AGENT_ID),
        workspace=resolve_default_workspace_identity("default"),
    )


@pytest.mark.asyncio
async def test_managed_profile_reaches_execution_until_it_is_disabled_or_deleted(tmp_path):
    root = tmp_path / "agent_profiles"
    host = _build_host(root)
    await host.start()
    manager = await _authenticate_manager(host)
    target = {"target_workspace": manager.workspace, "actor": manager}
    management, profiles = host.root_agent_service, host.workspace_read_view.profiles

    await management.create_agent_profile("reviewer", {"title": "审查员"}, **target)
    updated = await management.update_agent_profile("reviewer", {"persona": "严格审查。"}, **target)
    assert (updated.profile.title, updated.profile.persona) == ("审查员", "严格审查。")
    assert await profiles.get("reviewer") == updated.profile

    # 停用之后仍能管理，执行端拒绝使用；重新启用立即生效。
    disabled = await management.update_agent_profile("reviewer", {"enabled": False}, **target)
    assert await management.list_agent_profiles(**target) == [disabled]
    with pytest.raises(ProfileResolutionError) as refused:
        await profiles.get("reviewer")
    assert refused.value.details["reason"] == "profile_disabled"
    await management.update_agent_profile("reviewer", {"enabled": True}, **target)
    assert await profiles.get("reviewer") == updated.profile

    assert await management.delete_agent_profile("reviewer", **target) is True
    await host.stop()

    # 删除已经落到文件上，重新装配的宿主同样找不到。
    restarted = _build_host(root)
    await restarted.start()
    with pytest.raises(ResourceNotFoundError):
        await restarted.workspace_read_view.profiles.get("reviewer")
    await restarted.stop()
