"""server.app 的生命周期：启动接线，以及取得系统之后每种退出方式的收尾。"""

import asyncio
import contextlib
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from fastapi import FastAPI

from hivememory import __version__
from hivememory.config.app import HiveMemoryConfig
from hivememory.infrastructure.log_handler import WebSocketLogHandler
from hivememory.server import app as app_module
from hivememory.server import deps
from hivememory.server.management_credential import use_desktop_credential
from tests.helpers.mcp import connect_mcp


@pytest.mark.asyncio
async def test_lifespan_starts_and_shuts_down_hivememory_system():
    """lifespan 装配并停止系统，期间运行 MCP 会话管理器，应用的 /mcp 可以直接连接。"""
    mock_system = MagicMock()
    mock_system.start = AsyncMock()
    mock_system.config = MagicMock()
    mock_system.readiness_service = MagicMock()
    steps = MagicMock()
    mock_system.readiness_service.warmup_models = AsyncMock()
    mock_system.readiness_service.is_models_ready = AsyncMock(return_value=True)
    mock_system.seed_preset_agent_profiles = AsyncMock(return_value=[])
    steps.attach_mock(mock_system.readiness_service.warmup_models, "warmup")
    steps.attach_mock(mock_system.seed_preset_agent_profiles, "seed")
    config = MagicMock()

    with (
        patch.object(app_module, "load_app_config", return_value=config),
        patch.object(app_module, "configure_logging") as configure_logging,
        patch.object(app_module, "load_management_credential", return_value="credential"),
        patch.object(app_module, "init_system", return_value=mock_system) as init_system,
        patch.object(app_module, "init_websocket_log_broadcasting"),
        patch.object(app_module, "shutdown_system", AsyncMock()) as shutdown_system,
        patch.object(app_module, "shutdown_websocket_log_broadcasting", AsyncMock()) as shutdown_ws,
    ):
        app = FastAPI()
        async with app_module.lifespan(app):
            # 管理凭据中间件从 app.state 读取凭据；缺少它时 /api/ 下的请求全部被拒。
            assert app.state.management_credential == "credential"
            # 列出工具不经门面：只验证 /mcp 路由与会话管理器的接线。
            async with connect_mcp(app_module.app, {}) as session:
                tools = await session.list_tools()
            assert {tool.name for tool in tools.tools} == {
                "memory_search",
                "memory_read",
                "memory_write",
                "memory_update",
            }

        # 日志按同一份配置设置，系统也以这份配置装配，两种启动方式一致。
        configure_logging.assert_called_once_with(config.logging)
        init_system.assert_called_once_with(config)
        mock_system.start.assert_awaited_once()
        # 预设 Agent 是 Profile 文件，不等模型预热，在接受请求之前写进不带身份声明的
        # 请求所在的 Workspace；预热随后在后台进行。
        assert steps.mock_calls == [
            call.seed(),
            call.warmup(),
        ]
        shutdown_system.assert_awaited_once()
        shutdown_ws.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_app_and_health_report_package_version():
    response = await app_module.health()

    assert app_module.app.version == __version__
    assert response.version == __version__


@pytest.mark.asyncio
async def test_lifespan_in_desktop_mode_keeps_desktop_credential_and_writes_no_file(tmp_path):
    """桌面模式的凭据只在内存中：lifespan 沿用入口收到的凭据，不生成凭据文件。

    MCP 会话管理器每个进程只能运行一次，这里换成空的上下文，不进入真实的会话管理器。
    """
    credential_path = tmp_path / "management.token"
    mock_system = MagicMock()
    mock_system.start = AsyncMock()
    mock_system.readiness_service.warmup_models = AsyncMock()
    mock_system.readiness_service.is_models_ready = AsyncMock(return_value=True)
    mock_system.seed_preset_agent_profiles = AsyncMock(return_value=[])
    idle_mcp = SimpleNamespace(session_manager=SimpleNamespace(run=contextlib.nullcontext))

    with (
        patch.object(app_module, "MANAGEMENT_CREDENTIAL_PATH", credential_path),
        patch.object(app_module, "create_mcp_server", return_value=idle_mcp),
        patch.object(app_module, "create_http_app", return_value=object()),
        patch.object(app_module, "load_app_config", return_value=MagicMock()),
        patch.object(app_module, "configure_logging"),
        patch.object(app_module, "init_system", return_value=mock_system),
        patch.object(app_module, "init_websocket_log_broadcasting"),
        patch.object(app_module, "shutdown_system", AsyncMock()),
        patch.object(app_module, "shutdown_websocket_log_broadcasting", AsyncMock()),
    ):
        app = FastAPI()
        use_desktop_credential(app, "desktop-credential")
        async with app_module.lifespan(app):
            assert app.state.management_credential == "desktop-credential"

    assert not credential_path.exists()


class _HostedSystem:
    """只替换系统本身：记下停止时还有哪些后台任务在使用它，并在指定的步骤失败或阻塞。

    单例、日志广播与后台任务的管理都走 Server 的真实实现。
    """

    def __init__(self) -> None:
        self.config = HiveMemoryConfig(logging={"websocket_enabled": True})
        self.readiness_service = SimpleNamespace(warmup_models=self._work)
        self.plugin_service = SimpleNamespace(
            write_skill=self._write_skill, update_copied_plugins=self._work
        )
        self.blocked_step: str | None = None
        self.blocked = asyncio.Event()
        self.skill_error: Exception | None = None
        self.stop_error: Exception | None = None
        self.working = 0
        self.both_working = asyncio.Event()
        self.lingers = False
        self.lingering = asyncio.Event()
        self.working_when_stopped: list[int] = []

    async def _reach(self, step: str) -> None:
        if step == self.blocked_step:
            self.blocked.set()
            await asyncio.Event().wait()

    async def start(self) -> None:
        await self._reach("start")

    def _write_skill(self, _language) -> None:
        if self.skill_error is not None:
            raise self.skill_error

    async def seed_preset_agent_profiles(self) -> list[str]:
        await self._reach("seed_presets")
        return []

    async def _work(self) -> None:
        """不会自己结束的后台任务；``lingers`` 时收到取消后还要一段时间才退出。"""
        self.working += 1
        if self.working == 2:
            self.both_working.set()
        try:
            await asyncio.Event().wait()
        finally:
            try:
                if self.lingers:
                    self.lingering.set()
                    # 有时限：没有人再次取消时，测试以断言失败告终，而不是卡住。
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(asyncio.Event().wait(), timeout=5)
            finally:
                self.working -= 1

    async def stop(self) -> None:
        self.working_when_stopped.append(self.working)
        if self.stop_error is not None:
            raise self.stop_error


@pytest.fixture
def hosted(monkeypatch) -> _HostedSystem:
    system = _HostedSystem()
    idle_mcp = SimpleNamespace(session_manager=SimpleNamespace(run=contextlib.nullcontext))
    monkeypatch.setattr(app_module, "create_mcp_server", lambda *_args: idle_mcp)
    monkeypatch.setattr(app_module, "create_http_app", lambda _server: object())
    monkeypatch.setattr(app_module, "load_app_config", lambda: system.config)
    monkeypatch.setattr(app_module, "configure_logging", lambda _config: None)
    monkeypatch.setattr(deps.HiveMemorySystem, "build", lambda config: system)
    return system


def _desktop_app() -> FastAPI:
    """桌面模式同时有预热与插件更新两个后台任务，也不读写凭据文件。"""
    app = FastAPI()
    use_desktop_credential(app, "desktop-credential")
    return app


def _log_handlers() -> list[logging.Handler]:
    return [h for h in logging.getLogger().handlers if isinstance(h, WebSocketLogHandler)]


def _assert_released(system: _HostedSystem) -> None:
    """系统在后台任务全部退出之后停止过一次，单例与日志广播都已解除。"""
    assert system.working_when_stopped == [0]
    with pytest.raises(RuntimeError):
        deps.get_system()
    with pytest.raises(RuntimeError):
        deps.get_ws_manager()
    assert _log_handlers() == []


@pytest.mark.parametrize("stop_error", [None, RuntimeError("stop failed")])
@pytest.mark.asyncio
async def test_exit_ends_background_work_before_stopping_the_system(hosted, stop_error):
    """正常退出先结束仍在运行的预热与插件更新；停机报错照样解除引用，再把错误传给入口。"""
    hosted.stop_error = stop_error
    outcome = (
        pytest.raises(RuntimeError, match="stop failed") if stop_error else contextlib.nullcontext()
    )

    with outcome:
        async with app_module.lifespan(_desktop_app()):
            await asyncio.wait_for(hosted.both_working.wait(), timeout=5)
            assert deps.get_system() is hosted
            assert len(_log_handlers()) == 1

    _assert_released(hosted)


@pytest.mark.parametrize(
    ("fault", "stop_error"),
    [
        ("start_cancelled", None),
        ("skill_write_failed", None),
        ("skill_write_failed", RuntimeError("stop failed")),
        ("seed_presets_cancelled", None),
        ("serving_cancelled", None),
    ],
)
@pytest.mark.asyncio
async def test_interruption_releases_the_system_and_keeps_the_original_error(
    hosted, fault, stop_error
):
    """开始接单之前失败、被取消，或接单期间被取消，都会收尾；收尾再出错也不替换原来的错误。"""
    hosted.stop_error = stop_error
    serving = asyncio.Event()
    if fault == "skill_write_failed":
        hosted.skill_error = OSError("disk full")
    else:
        hosted.blocked_step = fault.removesuffix("_cancelled")
    reached = hosted.both_working if fault == "serving_cancelled" else hosted.blocked

    async def serve() -> None:
        async with app_module.lifespan(_desktop_app()):
            serving.set()
            await asyncio.Event().wait()

    running = asyncio.create_task(serve())
    if fault == "skill_write_failed":
        with pytest.raises(OSError, match="disk full"):
            await asyncio.wait_for(running, timeout=5)
    else:
        await asyncio.wait_for(reached.wait(), timeout=5)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(running, timeout=5)

    assert serving.is_set() is (fault == "serving_cancelled")
    _assert_released(hosted)


@pytest.mark.asyncio
async def test_exit_cancelled_while_waiting_for_background_work_still_stops_the_system(hosted):
    """退出时后台任务迟迟不结束，等待又被取消：仍等任务退出，再停止系统并传出取消。"""
    hosted.lingers = True
    leave = asyncio.Event()

    async def serve() -> None:
        async with app_module.lifespan(_desktop_app()):
            await hosted.both_working.wait()
            leave.set()

    running = asyncio.create_task(serve())
    await asyncio.wait_for(hosted.lingering.wait(), timeout=5)
    assert leave.is_set()
    assert hosted.working_when_stopped == []
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(running, timeout=5)

    _assert_released(hosted)
