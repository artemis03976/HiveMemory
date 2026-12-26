"""生产组合根在装配的最后读回写入意图登记，关闭时保存；
装配或启停中断时，下一次装配仍能读回同一份登记。"""

from __future__ import annotations

import asyncio

import pytest
from fastapi import FastAPI

from hivememory.alice.system import AliceSystem
from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.config.app import HiveMemoryConfig
from hivememory.core.models.pending import (
    WriteFocus,
)
from hivememory.gateway.contracts import GatewayPublicRoutes
from hivememory.server import app as app_module
from hivememory.server import deps
from hivememory.system.plugins import PluginInstallationService
from hivememory.system.system import HiveMemorySystem
from tests.helpers.workspace import make_identity_scope, make_write_intent_registry

pytestmark = pytest.mark.integration

SCOPE = make_identity_scope()


def _save_previous_handles() -> set[str]:
    """留下上一次关闭时写盘的两条有效登记，返回它们的别名。"""
    previous = make_write_intent_registry()
    aliases = {
        previous.register_write(
            WriteFocus(content=content),
            belong_to=SCOPE.workspace_identity,
            from_actor=SCOPE.actor_identity,
        ).pending_alias
        for content in ("第一条写入", "第二条写入")
    }
    previous.save()
    return aliases


def _build_system() -> HiveMemorySystem:
    return HiveMemorySystem.build(config=HiveMemoryConfig(runtime_events={"enabled": False}))


def _handles_after_next_assembly(aliases: set[str]) -> set[str]:
    """重新装配一次，返回调用方在启动之前就能找到的句柄。"""
    intents = _build_system().workspace_read_view.intents
    return {alias for alias in aliases if intents.get(alias, SCOPE.workspace_identity)}


def _raise(message: str):
    raise RuntimeError(message)


def test_assembly_failure_leaves_the_record_for_the_next_assembly(monkeypatch):
    """最后一个应用服务构造失败时还没有接管登记，修正之后重新装配仍能读回。"""
    aliases = _save_previous_handles()
    with monkeypatch.context() as broken:
        broken.setattr(
            "hivememory.system.assembler.PluginInstallationService",
            lambda **_kwargs: _raise("service unavailable"),
        )
        with pytest.raises(RuntimeError, match="service unavailable"):
            _build_system()

    assert _handles_after_next_assembly(aliases) == aliases


@pytest.mark.parametrize("operation", ["start", "stop"])
@pytest.mark.asyncio
async def test_lifecycle_failure_saves_the_record_for_the_next_assembly(monkeypatch, operation):
    """Alice 启动失败，或停止时报错，登记都已写回。"""
    aliases = _save_previous_handles()
    original = getattr(AliceSystem, operation)

    async def fail_afterwards(self):
        await original(self)
        raise RuntimeError(f"alice {operation} failed")

    with monkeypatch.context() as broken:
        broken.setattr(AliceSystem, operation, fail_afterwards)
        system = _build_system()
        with pytest.raises(RuntimeError, match=f"alice {operation} failed"):
            await system.start()
            await system.stop()

    assert _handles_after_next_assembly(aliases) == aliases


@pytest.mark.parametrize("skill_write_fails", [False, True])
@pytest.mark.asyncio
async def test_server_exit_saves_the_record_and_leaves_nothing_behind(
    monkeypatch, tmp_path, skill_write_fails
):
    """经 Server 启动的真实宿主，正常退出与插件初始化失败退出都归还路由、任务与单例，
    登记写回原处。"""
    aliases = _save_previous_handles()
    config = HiveMemoryConfig(runtime_events={"enabled": False})
    bus = GlobalSystemBus()

    def write_skill(_self, _language):
        if skill_write_fails:
            raise OSError("disk full")

    with monkeypatch.context() as serving:
        serving.setattr("hivememory.system.assembler.GlobalSystemBus", lambda: bus)
        serving.setattr(PluginInstallationService, "write_skill", write_skill)
        serving.setattr(app_module, "MANAGEMENT_CREDENTIAL_PATH", tmp_path / "management.token")
        serving.setattr(app_module, "load_app_config", lambda: config)
        serving.setattr(app_module, "configure_logging", lambda _config: None)
        other_tasks = asyncio.all_tasks()

        if skill_write_fails:
            # MCP 会话管理器在任务组中运行，经过它的错误包在异常组里。
            with pytest.RaisesGroup(pytest.RaisesExc(OSError, match="disk full")):
                async with app_module.lifespan(FastAPI()):
                    pytest.fail("插件初始化失败之后不能开始接单")
        else:
            async with app_module.lifespan(FastAPI()):
                assert GatewayPublicRoutes.PROCESS in bus.list_routes()

        assert (bus.list_routes(), bus.list_events()) == ([], [])
        assert asyncio.all_tasks() <= other_tasks
        with pytest.raises(RuntimeError):
            deps.get_system()

    assert _handles_after_next_assembly(aliases) == aliases
