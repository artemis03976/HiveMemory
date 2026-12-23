from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any

from hivememory.components.events.bus import RuntimeEventBus
from hivememory.components.events.publisher import Severity
from hivememory.config.app import HiveMemoryConfig
from hivememory.config.files import write_atomically
from hivememory.core.contracts.runtime_events import RuntimeEventType
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.system.assembler import (
    SystemAssembler,
    _RegistriesBundle,
    _RuntimeBundle,
    _ServicesBundle,
    _SubsystemBundle,
)
from hivememory.system.model_registry import ModelRegistry
from hivememory.system.provider_registry import ProviderRegistry

if TYPE_CHECKING:
    from hivememory.gateway import GatewaySystem
    from hivememory.system.access import SystemActorAccessRegistry
    from hivememory.system.application.import_bus_service import ImportBusService
    from hivememory.system.application.readiness_service import SystemReadinessService
    from hivememory.system.plugins import PluginInstallationService
    from hivememory.workspace.authentication import ActorAuthenticationGateway
    from hivememory.workspace.capability.operations import WorkspaceOperationEntry
    from hivememory.workspace.capability.root.access import RootAccessService
    from hivememory.workspace.capability.root.agent_profiles import RootAgentProfileService
    from hivememory.workspace.capability.root.assets import RootWorkspaceAssetService
    from hivememory.workspace.capability.root.memory import RootMemoryService
    from hivememory.workspace.capability.root.memory_tasks import RootMemoryTaskService
    from hivememory.workspace.capability.root.session import RootSessionService
    from hivememory.workspace.capability.root.topic import RootTopicService
    from hivememory.workspace.process.service import TaskProcessService
    from hivememory.workspace.read_view import WorkspaceReadView

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _StopStep:
    """停止流程的一步。

    ``guards_rest`` 的步骤没有完成时，仍在进行的工作可能还要用到后面各步的资源，
    停止流程到此为止。
    """

    name: str
    run: Callable[[], Any]
    guards_rest: bool = False


class HiveMemorySystem:
    """
    HiveMemory 顶层系统门面

    薄门面 + 宿主容器。装配逻辑委托给 SystemAssembler，
    本类只负责生命周期管理与应用服务入口。
    """

    def __init__(
        self,
        config: HiveMemoryConfig,
        runtime: _RuntimeBundle,
        registries: _RegistriesBundle,
        subsystems: _SubsystemBundle,
        services: _ServicesBundle,
        access_gateway: ActorAuthenticationGateway,
        principal_registry: SystemActorAccessRegistry,
    ) -> None:
        self._config = config

        # 运行时基础设施
        self._global_bus = runtime.global_bus
        self._scheduler = runtime.scheduler
        self._workspace_asset_store = runtime.workspace_asset_store
        self._workspace_read_view = runtime.workspace_read_view
        self._sessions = runtime.sessions
        self._runtime_events = runtime.event_bus
        self._lifecycle_events = runtime.event_publisher.scoped(
            subsystem="system", source="system", component="hivememory_system"
        )

        # 子系统
        self._gateway = subsystems.gateway
        self._patchouli = subsystems.patchouli
        self._alice = subsystems.alice

        # 应用服务
        self._process_service = services.process
        self._import_bus_service = services.import_bus
        self._operation_entry = services.operation_entry
        self._root_memory_service = services.root_memory
        self._root_memory_task_service = services.root_memory_task
        self._root_agent_service = services.root_agent
        self._root_topic_service = services.root_topic
        self._root_session_service = services.root_session
        self._root_access_service = services.root_access
        self._readiness_service = services.readiness
        self._root_workspace_asset_service = services.root_workspace_assets
        self._plugin_service = services.plugins

        # 注册表：全局单例，供 API 层（deps.py）注入到路由
        self._model_registry = registries.model_registry
        self._provider_registry = registries.provider_registry

        # 访问控制：统一认证网关是唯一对外认证入口，生产 HTTP 入口经它
        # 认证，得到工作 actor。操作授权者无状态、不需要关闭，门面只持有
        # 网关以在停止时先关闭、拒绝新认证。
        self._access_gateway = access_gateway
        # 接入登记属于 System：管理接口与提供商、模型接口一样直接读写注册表。
        self._principal_registry = principal_registry

        self._started = False
        # 开始停止之后不能再启动，重启必须重新装配。
        self._closed = False
        # 宿主仍须执行的停止步骤：装配时取得的资源从一开始就在其中，子系统与调度器在
        # 进入启动之前加入，步骤完成后移除。
        self._pending_stops = {
            "access_gateway.close",
            "import_bus.shutdown",
            "process_service.shutdown",
            "sessions.close_and_clear",
            "workspace_read_view.close",
            "workspace_asset_store.close_and_clear",
        }

    @classmethod
    def build(
        cls,
        config: HiveMemoryConfig | None = None,
    ) -> HiveMemorySystem:
        from hivememory.config.app import load_app_config

        config = config or load_app_config()
        return SystemAssembler(config).assemble()

    # ========== 生命周期 ==========

    async def start(self) -> None:
        """依次启动 Gateway、Patchouli、Alice 与调度器，全部完成后发布就绪。

        途中失败或被取消时，传出原来的异常或取消之前，先按停止顺序收尾：停下已进入启动
        的组件，包括失败的那一个，再释放装配时取得的资源；调用方不需要再停止一次。
        """
        if self._closed:
            raise RuntimeError("HiveMemorySystem 已经停止，重启必须重新装配")
        start_time = monotonic()
        completed_steps: list[str] = []
        if self._started:
            self._emit_lifecycle_event(
                RuntimeEventType.SYSTEM_STARTING,
                status="starting",
                data={
                    "already_started": True,
                    "steps": [],
                    "completed_steps": completed_steps,
                },
            )
            self._emit_lifecycle_event(
                RuntimeEventType.SYSTEM_READY,
                status="ready",
                duration_ms=(monotonic() - start_time) * 1000,
                data={
                    "already_started": True,
                    "steps": [],
                    "completed_steps": completed_steps,
                },
            )
            return

        steps = [
            "gateway.start",
            "patchouli.start",
            "alice.start",
            "scheduler.start",
        ]
        self._emit_lifecycle_event(
            RuntimeEventType.SYSTEM_STARTING,
            status="starting",
            data={
                "already_started": False,
                "steps": steps,
                "completed_steps": completed_steps,
            },
        )
        try:
            # 进入一步之前先承担它的停止责任：启动到一半失败的组件也可能已经取得资源。
            self._pending_stops.add("gateway.stop")
            await self._gateway.start()
            completed_steps.append("gateway.start")
            self._pending_stops.add("patchouli.stop")
            await self._patchouli.start()
            completed_steps.append("patchouli.start")
            self._pending_stops.add("alice.stop")
            await self._alice.start()
            completed_steps.append("alice.start")
            self._pending_stops.add("scheduler.stop")
            self._scheduler.start()
            completed_steps.append("scheduler.start")
        except (Exception, asyncio.CancelledError) as exc:
            self._emit_lifecycle_event(
                RuntimeEventType.SYSTEM_START_FAILED,
                status="failed",
                severity="error",
                reason="start_step_failed",
                duration_ms=(monotonic() - start_time) * 1000,
                data={
                    "already_started": False,
                    "steps": steps,
                    "completed_steps": completed_steps,
                    "failed_step": steps[len(completed_steps)],
                    "error_class": type(exc).__name__,
                },
            )
            # 收尾中的错误只进日志，不替换启动失败的原因。
            await self._run_stop_steps(self._outstanding_stop_steps())
            raise

        self._started = True
        self._emit_lifecycle_event(
            RuntimeEventType.SYSTEM_READY,
            status="ready",
            duration_ms=(monotonic() - start_time) * 1000,
            data={
                "already_started": False,
                "steps": steps,
                "completed_steps": completed_steps,
            },
        )

    async def stop(self) -> None:
        """停止系统；从未启动时归还装配取得的资源。

        一步失败后继续其余可以安全完成的步骤，最后抛出第一个错误。在途工作没有结束或
        Patchouli 没有停下时到此为止，保留其后的资源。再次调用只执行还没有完成的步骤。
        """
        start_time = monotonic()
        was_started = self._started
        stop_steps = self._outstanding_stop_steps()
        steps = [step.name for step in stop_steps]
        self._emit_lifecycle_event(
            RuntimeEventType.SYSTEM_SHUTTING_DOWN,
            status="shutting_down",
            data={
                "already_stopped": not was_started,
                "steps": steps,
                "completed_steps": [],
            },
        )

        completed, failures = await self._run_stop_steps(stop_steps)

        duration_ms = (monotonic() - start_time) * 1000
        summary = {
            "already_stopped": not was_started,
            "steps": steps,
            "completed_steps": list(completed),
            "scheduler_stopped": "scheduler.stop" in completed,
            "import_bus_shutdown": completed.get("import_bus.shutdown"),
        }
        if not failures:
            self._emit_lifecycle_event(
                RuntimeEventType.SYSTEM_STOPPED,
                status="stopped",
                duration_ms=duration_ms,
                data=summary,
            )
            return

        failed_step, error = failures[0]
        self._emit_lifecycle_event(
            RuntimeEventType.SYSTEM_STOP_FAILED,
            status="failed",
            severity="error",
            reason="stop_step_failed",
            duration_ms=duration_ms,
            data={
                **summary,
                "failed_step": failed_step,
                "error_class": type(error).__name__,
            },
        )
        # 调用方取消停止时，取消优先于更早的步骤错误传出，不能被当作普通失败吞掉。
        raise next(
            (failure for _, failure in failures if isinstance(failure, asyncio.CancelledError)),
            error,
        )

    def _outstanding_stop_steps(self) -> list[_StopStep]:
        """按依赖顺序列出还没有完成的停止步骤，没有进入启动的组件不在其中。"""
        ordered = [
            # 先关闭统一认证网关、拒绝新认证：新的请求与导入不再取得工作 actor，
            # 已有进程照常收尾；在途请求由随后各组件的关闭拒绝。
            _StopStep("access_gateway.close", self._access_gateway.close),
            _StopStep("scheduler.stop", self._scheduler.stop),
            # 认证网关已关闭，新的导入请求以 503 拒绝；这里只等待在途导入，
            # 已接纳的交互由 Patchouli 停止时排空提交队列。
            _StopStep("import_bus.shutdown", self._import_bus_service.shutdown, guards_rest=True),
            _StopStep("process_service.shutdown", self._process_service.shutdown, guards_rest=True),
            _StopStep("sessions.close_and_clear", self._sessions.close_and_clear),
            _StopStep("alice.stop", self._alice.stop),
            # Patchouli 停下之前仍可能结算写入意图、读取附件。
            _StopStep("patchouli.stop", self._patchouli.stop, guards_rest=True),
            _StopStep("gateway.stop", self._gateway.stop),
            # 读取视图在 Patchouli 停止期间仍接收结算与失效，随后退订、保存登记并清理派生
            # 缓存（不触碰 canonical）；附件工作集在全部消费者之后清理。
            _StopStep("workspace_read_view.close", self._workspace_read_view.close),
            _StopStep(
                "workspace_asset_store.close_and_clear",
                self._workspace_asset_store.close_and_clear,
            ),
        ]
        return [step for step in ordered if step.name in self._pending_stops]

    async def _run_stop_steps(
        self, steps: list[_StopStep]
    ) -> tuple[dict[str, Any], list[tuple[str, BaseException]]]:
        """执行停止步骤，返回完成的步骤及其结果，与失败的步骤及其错误。

        启动中断的收尾与正常停止共用。步骤中的取消与其他错误一样记为这一步失败，向外传出
        哪一个错误由调用处决定。
        """
        self._closed = True
        self._started = False
        completed: dict[str, Any] = {}
        failures: list[tuple[str, BaseException]] = []
        for step in steps:
            try:
                result = step.run()
                if inspect.isawaitable(result):
                    result = await result
            except (Exception, asyncio.CancelledError) as error:
                logger.error("系统停止步骤失败: step=%s", step.name, exc_info=True)
                failures.append((step.name, error))
                if step.guards_rest:
                    break
                continue
            completed[step.name] = result
            self._pending_stops.discard(step.name)
        if failures:
            logger.error(
                "系统停止后仍有未完成的清理: steps=%s",
                [step.name for step in steps if step.name not in completed],
            )
        return completed, failures

    def _emit_lifecycle_event(
        self,
        event_type: RuntimeEventType,
        *,
        status: str,
        severity: Severity = "info",
        reason: str | None = None,
        duration_ms: float | None = None,
        data: dict[str, Any] | None = None,
    ) -> None:
        # 系统生命周期事件只用于外部观测，不改变 start/stop 的业务语义。
        payload = {
            "duration_ms": duration_ms,
            **(data or {}),
        }
        self._lifecycle_events.emit(
            event_type, status=status, severity=severity, reason=reason, data=payload
        )

    async def health(self) -> dict[str, Any]:
        subsystem_health = {
            self._gateway.name: await self._gateway.health(),
            self._patchouli.name: await self._patchouli.health(),
            self._alice.name: await self._alice.health(),
        }
        return {
            "status": "ok" if self._started else "stopped",
            "subsystems": subsystem_health,
            "models_ready": bool(subsystem_health[self._patchouli.name].get("models_ready")),
        }

    async def seed_preset_agent_profiles(self) -> list[str]:
        """初次部署时写入预设 Agent，只做一次，返回写入的 agent_id。

        数据根中有标记文件时什么也不做；写入成功后留下标记，用户之后删掉预设 Agent
        也不会在重启时写回。预设写成 Profile 文件，已有同名文件的跳过；写入不需要
        模型，启动后即可调用。
        """
        marker = Path(self._config.system.preset_agent_profiles_marker)
        if marker.exists():
            return []
        created: list[str] = await self._global_bus.request(
            PatchouliRoutes.AGENT_PROFILE_SEED_PRESETS
        )
        write_atomically(marker, b"")
        return created

    # ========== 应用服务入口 ==========

    @property
    def process_service(self) -> TaskProcessService:
        return self._process_service

    @property
    def import_bus_service(self) -> ImportBusService:
        """Import Bus 服务：接收外部 harness 一轮完整交互记录，也为写入中的一轮确定话题。

        导入路由使用前者；MCP 入口在写入与更新前使用后者。
        """
        return self._import_bus_service

    @property
    def operation_entry(self) -> WorkspaceOperationEntry:
        """actor API 唯一的调用方：与 Alice 共用同一实例，门面只供 MCP 入口使用。

        MCP 入口以每次调用认证得到的工作 actor 经 ``execute_request`` 提交检索、
        读取、写入与更新；门面不交出 actor API 本身。
        """
        return self._operation_entry

    @property
    def root_memory_service(self) -> RootMemoryService:
        """只供 root 调用的记忆管理 API，actor 操作经操作入口提交。"""
        return self._root_memory_service

    @property
    def root_memory_task_service(self) -> RootMemoryTaskService:
        """只供 root 调用的记忆任务管理 API。"""
        return self._root_memory_task_service

    @property
    def root_agent_service(self) -> RootAgentProfileService:
        """只供 root 调用的 Agent Profile 管理 API。"""
        return self._root_agent_service

    @property
    def root_session_service(self) -> RootSessionService:
        """会话管理 root API。"""
        return self._root_session_service

    @property
    def root_access_service(self) -> RootAccessService:
        """root 访问记录管理 API（准入与 actor 操作白名单）。"""
        return self._root_access_service

    @property
    def principal_registry(self) -> SystemActorAccessRegistry:
        """System 接入注册表：外部来源的列表与修改；登记与删除经插件服务。"""
        return self._principal_registry

    @property
    def plugin_service(self) -> PluginInstallationService:
        """插件服务：为支持的外部 harness 安装、卸载插件并维护它的接入。"""
        return self._plugin_service

    @property
    def root_topic_service(self) -> RootTopicService:
        """只供 root 调用的话题管理 API。"""
        return self._root_topic_service

    @property
    def readiness_service(self) -> SystemReadinessService:
        return self._readiness_service

    @property
    def root_workspace_asset_service(self) -> RootWorkspaceAssetService:
        """只供 root 调用的 WorkspaceAsset 上传 API。"""
        return self._root_workspace_asset_service

    @property
    def workspace_read_view(self) -> WorkspaceReadView:
        """workspace 读取能力与派生缓存的运行时聚合。"""
        return self._workspace_read_view

    @property
    def gateway(self) -> GatewaySystem:
        return self._gateway

    @property
    def runtime_events(self) -> RuntimeEventBus | None:
        return self._runtime_events

    # ========== 配置管理 ==========

    @property
    def config(self) -> HiveMemoryConfig:
        """运行配置：启动时装配的配置对象树，组件持有其中的配置段，不整体替换。"""
        return self._config

    @property
    def model_registry(self) -> ModelRegistry:
        return self._model_registry

    @property
    def provider_registry(self) -> ProviderRegistry:
        return self._provider_registry

    @property
    def access_gateway(self) -> ActorAuthenticationGateway:
        """统一 Actor Authentication 网关。"""
        return self._access_gateway
