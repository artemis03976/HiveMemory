"""生产组合根在装配的最后读回写入意图登记并订阅 workspace 事件，关闭时解除订阅；
装配或启停中断时，下一次装配仍能读回同一份登记。"""

from __future__ import annotations

import asyncio

import pytest
from fastapi import FastAPI

from hivememory.alice.system import AliceSystem
from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.config.app import HiveMemoryConfig
from hivememory.core.contracts.events import GlobalEvents
from hivememory.core.models import IndexLayer, MemoryAtom, MemoryChangeEvent, PayloadLayer
from hivememory.core.models.pending import (
    PendingAtomResolution,
    PendingAtomSettlement,
    PendingAtomStatus,
    WriteFocus,
)
from hivememory.gateway.contracts import GatewayPublicRoutes
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.server import app as app_module
from hivememory.server import deps
from hivememory.system.plugins import PluginInstallationService
from hivememory.system.system import HiveMemorySystem
from tests.helpers.memory import make_memory_metadata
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


def test_interrupted_subscription_writes_the_complete_record_back(monkeypatch):
    """读回已经取走文件，订阅到一半失败：撤销已建立的订阅，两条登记都写回。"""

    class FailingBus(GlobalSystemBus):
        def subscribe(self, event, callback):
            if event == GlobalEvents.PENDING_ATOM_FAILED:
                raise RuntimeError("subscription failed")
            super().subscribe(event, callback)

    aliases = _save_previous_handles()
    bus = FailingBus()
    with monkeypatch.context() as broken:
        broken.setattr("hivememory.system.assembler.GlobalSystemBus", lambda: bus)
        with pytest.raises(RuntimeError, match="subscription failed"):
            _build_system()

    assert bus.list_events() == []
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
    """经 Server 启动的真实宿主，正常退出与插件初始化失败退出都归还路由、订阅、任务与单例，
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


@pytest.mark.asyncio
async def test_composition_subscribes_before_start_and_unsubscribes_after_stop(monkeypatch):
    """首次启动前已读回上次关闭写盘的登记，并能失效和结算：Patchouli 启动时恢复的写入结算时，
    事件落到读回的句柄上；关闭后发布事件不再修改保留的登记。"""
    scope = SCOPE
    previous = make_write_intent_registry()
    pending = previous.register_write(
        WriteFocus(content="上次关闭前的写入"),
        belong_to=scope.workspace_identity,
        from_actor=scope.actor_identity,
    )
    previous.save()
    # 只固定真实总线的实例来源，组合根的装配与订阅逻辑完整运行。
    bus = GlobalSystemBus()
    monkeypatch.setattr("hivememory.system.assembler.GlobalSystemBus", lambda: bus)
    system = _build_system()
    runtime = system.workspace_read_view
    atom = MemoryAtom(
        meta=make_memory_metadata(
            user_id=scope.actor_identity.user_id, source_agent_id=scope.actor_identity.agent_id
        ),
        index=IndexLayer(
            title="组合根失效", summary="装配验收", alias="assembled", tags=[], memory_type="FACT"
        ),
        payload=PayloadLayer(content="old"),
    )

    async def backing(*_args, **_kwargs):
        return atom.model_copy(deep=True)

    bus.register(PatchouliRoutes.MEMORY_READ, backing)
    try:
        first = await runtime.memory.read(atom.id, scope=scope)
        assert first.payload.content == "old"
        atom.payload.content = "new"
        await bus.publish(
            GlobalEvents.PATCHOULI_MEMORY_CHANGED,
            payload=MemoryChangeEvent(
                belong_to=scope.workspace_identity, memory_id=atom.id, operation="patch"
            ),
        )
        second = await runtime.memory.read(atom.id, scope=scope)
        assert second.payload.content == "new"

        await bus.publish(
            GlobalEvents.PENDING_ATOM_FAILED,
            pending_alias=pending.pending_alias,
            intent_id=pending.intent_id,
            reason="model_provider_failed",
        )
        loaded = runtime.intents.get(pending.pending_alias, scope.workspace_identity)
        assert (loaded.status, loaded.failure_reason) == (
            PendingAtomStatus.FAILED,
            "model_provider_failed",
        )

        retained = runtime.intents.register_write(
            WriteFocus(content="关闭后不再接收结算"),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            process_id="after-stop",
            thread_id="main",
        )
        await system.stop()
        await bus.publish(
            GlobalEvents.PENDING_ATOM_SETTLED,
            settlement=PendingAtomSettlement(
                pending_alias=retained.pending_alias,
                intent_id=retained.intent_id,
                resolution=PendingAtomResolution.DISCARDED,
            ),
        )
        assert runtime.intents.get(retained.pending_alias, scope.workspace_identity).status == (
            PendingAtomStatus.MATERIALIZING
        )
        assert {
            GlobalEvents.PATCHOULI_MEMORY_CHANGED,
            GlobalEvents.PENDING_ATOM_SETTLED,
            GlobalEvents.PENDING_ATOM_FAILED,
            GlobalEvents.PENDING_ATOM_CANCELLED,
        }.isdisjoint(bus.list_events())
    finally:
        await system.stop()
