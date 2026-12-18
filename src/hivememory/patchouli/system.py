"""
帕秋莉子系统 (The Patchouli System / The Facility)

定位：话题与记忆的子系统外壳，负责装配、公共路由与启停。
职责：
    - 持有 PatchouliRuntime：话题运行时与话题使魔、启用时的短期运行时与写作使魔、Agent Profile 存储；
      中期记忆的装配保留在运行时中，不调用
    - 提供 Patchouli 的公开路由；中期记忆与记忆加工没有装配，它们的路由背后没有实现
    - 实现 SubsystemProtocol 契约

数据流:
    Active: 任务进程 -> 预检索 (memory.retrieve) -> CPU 端口 (Alice)
            -> root API 提交交互 -> interaction.submit (公开路由) -> 话题线程写入时间线
    Import: ImportBusService -> root API 提交交互 -> interaction.submit (公开路由)
            -> 话题线程写入时间线
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import TYPE_CHECKING, Any

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.components.events.bus import NullRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.components.scheduler.models import MaintenanceTaskSpec
from hivememory.config.patchouli import PatchouliConfig
from hivememory.config.runtime import SchedulerConfig
from hivememory.config.shared import SharedConfig
from hivememory.core.contracts.subsystem import SubsystemProtocol
from hivememory.core.ports.workspace_assets import WorkspaceAssetReaderPort
from hivememory.patchouli.application import (
    AgentProfileManagementService,
    InteractionSubmissionService,
    MemoryIntentSubmissionService,
    MemoryManagementService,
    MemoryTaskManagementService,
    ModelReadinessService,
    TopicManagementService,
)
from hivememory.patchouli.runtime import PatchouliRuntime
from hivememory.patchouli.runtime.bridge import PatchouliBridge, PatchouliPublicApi
from hivememory.patchouli.service import PatchouliService

if TYPE_CHECKING:
    from hivememory.components.scheduler.async_scheduler import AsyncMaintenanceScheduler
    from hivememory.infrastructure.llm.base import BaseLLMService, LLMRequestParams

logger = logging.getLogger(__name__)


class PatchouliSystem(SubsystemProtocol):
    """
    帕秋莉体系 (The Facility) - HiveMemory 的完整封装 v4.0

    外层容器，持有 PatchouliRuntime (运行时宿主) 与对外的应用服务。

    架构:
        - PatchouliRuntime (帕秋莉运行时)
            - TopicRuntime / TopicFamiliar: 话题时间线的读写、话题命名与它们的启停
            - ShortTermRuntime / ShortTermFamiliar: 短期库与按指定范围写进展，启用时装配
            - AgentProfileStore: Agent Profile 文件
    """

    def __init__(
        self,
        config: PatchouliConfig,
        global_bus: GlobalSystemBus | None = None,
        scheduler: AsyncMaintenanceScheduler | None = None,
        runtime_events: RuntimeEventPublisher | None = None,
        workspace_asset_reader: WorkspaceAssetReaderPort | None = None,
        *,
        shared_config: SharedConfig | None = None,
        scheduler_config: SchedulerConfig | None = None,
        llm_service: BaseLLMService | None = None,
        llm_params: LLMRequestParams | None = None,
    ):
        # 各配置段由组合根从根配置中取出后注入；Patchouli 不依赖根配置类型。
        # 共享的 LLM 服务与由 Librarian 组件配置转换的请求参数同样由组合根注入。
        self.config = config
        self._shared_config = shared_config or SharedConfig()
        self._scheduler_config = scheduler_config or SchedulerConfig()
        self._global_bus = global_bus
        self._runtime_events = runtime_events or RuntimeEventPublisher(NullRuntimeEventSink())

        # 1. 初始化 Runtime（运行时负责组装话题系统与 Agent Profile 存储）

        # 启动后在后台执行的向量索引对账；关闭时取消。中期记忆没有装配时不启动。
        self._index_reconcile_task: asyncio.Task[None] | None = None
        self.runtime = PatchouliRuntime(
            patchouli_config=self.config,
            shared_config=self._shared_config,
            runtime_events=self._runtime_events,
            workspace_asset_reader=workspace_asset_reader,
            llm_service=llm_service,
            llm_params=llm_params,
        )

        # 2. Patchouli 对外能力门面。访问边界：Patchouli 是授权点以下的
        # 资源 owner，公开方法只接收授权点组装的 IdentityScope，
        # 不接收工作 actor，也不注入共享操作授权。
        self._service = PatchouliService(bus=self.runtime.local_bus)
        self._memory_management_service = MemoryManagementService(
            bus=self.runtime.local_bus,
        )
        self._memory_task_management_service = MemoryTaskManagementService(
            bus=self.runtime.local_bus,
        )
        self._agent_profile_management_service = AgentProfileManagementService(
            store=self.runtime.agent_profiles,
            bus=self.runtime.local_bus,
        )
        # 公开交互提交/意图提交用例：经本地路由交给话题与生成提交链。任务进程与
        # Import Bus 都经 root API 调用这里，不直接持有话题线程。
        self._interaction_submission_service = InteractionSubmissionService(
            bus=self.runtime.local_bus,
        )
        self._memory_intent_submission_service = MemoryIntentSubmissionService(
            bus=self.runtime.local_bus,
        )
        self._topic_management_service = TopicManagementService(
            bus=self.runtime.local_bus,
        )
        self._model_readiness_service = ModelReadinessService(
            bus=self.runtime.local_bus,
        )
        self._public_api = PatchouliPublicApi(
            chat=self._service,
            memory=self._memory_management_service,
            memory_tasks=self._memory_task_management_service,
            agent_profiles=self._agent_profile_management_service,
            interactions=self._interaction_submission_service,
            memory_intents=self._memory_intent_submission_service,
            topics=self._topic_management_service,
            readiness=self._model_readiness_service,
        )
        self._bridge = PatchouliBridge(
            local_bus=self.runtime.local_bus,
            global_bus=global_bus,
            public_api=self._public_api,
        )
        self._scheduler = scheduler
        self._maintenance_registered = False

        logger.info("PatchouliSystem 帕秋莉系统初始化完成")

    @property
    def service(self) -> PatchouliService:
        """访问 Patchouli 对外能力门面。"""
        return self._service

    @property
    def name(self) -> str:
        return "patchouli"

    # ========== 维护任务注册 ==========

    _MAINTENANCE_OWNER = "patchouli"

    def register_maintenance_tasks(self, scheduler: AsyncMaintenanceScheduler) -> None:
        """向全局维护器注册中期记忆的维护任务，各任务按自己的开关启停。"""
        tasks_config = self._scheduler_config.tasks
        scheduler.register(
            MaintenanceTaskSpec(
                owner=self._MAINTENANCE_OWNER,
                name="memory_gardening",
                interval_seconds=tasks_config.lifecycle_gc_interval_hours * 3600,
                enabled=tasks_config.enable_lifecycle_gc,
            ),
            self.runtime.lifecycle_familiar.run_gardening_once,
        )
        scheduler.register(
            MaintenanceTaskSpec(
                owner=self._MAINTENANCE_OWNER,
                name="model_idle_unload",
                interval_seconds=tasks_config.model_idle_unload_interval_seconds,
                enabled=tasks_config.enable_model_idle_unload,
            ),
            self.runtime.unload_idle_models,
        )

    def unregister_maintenance_tasks(self, scheduler: AsyncMaintenanceScheduler) -> int:
        """从全局维护器卸载 Patchouli 子系统的维护任务。"""
        return scheduler.unregister_owner(self._MAINTENANCE_OWNER)

    async def start(self) -> None:
        """开启话题运行时（根目录留有旧版本的话题日志时失败），再打开短期库，最后挂载路由。

        短期库打不开时短期运行时只记下启动错误、拒绝短期操作，系统照常启动；其余失败关闭已经开启的
        话题运行时后传出。中期记忆没有装配：不开馆、不注册维护任务、不对账向量索引。
        """
        await self.runtime.topic_runtime.start()
        if self.runtime.short_term_runtime is not None:
            try:
                await self.runtime.short_term_runtime.start()
            except BaseException:
                await self.runtime.topic_runtime.close()
                raise

        if not self.runtime.local_routes_registered:
            self.runtime.mount_local_routes(self.service)
        self._bridge.mount()

    async def stop(self) -> None:
        """关闭短期运行时，再关闭话题运行时，最后卸下路由。

        任务进程与外部导入的收尾由系统在此之前完成。短期运行时先拒绝新的写作，取消并等候在途的写作
        （已经开始的提交照常完成），再关闭短期库。话题运行时自己决定收尾的次序：先让已接纳的接收与
        确认处理完结果（包括调用方已经离开的），再停止并取消命名，最后等已交出的存储操作结束、关闭各
        话题库。
        """
        if self._scheduler and self._maintenance_registered:
            self.unregister_maintenance_tasks(self._scheduler)
            self._maintenance_registered = False

        if self._index_reconcile_task is not None:
            self._index_reconcile_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._index_reconcile_task
            self._index_reconcile_task = None

        if self.runtime.short_term_runtime is not None:
            await self.runtime.short_term_runtime.close()
        await self.runtime.topic_runtime.close()

        self._bridge.unmount()

        self.runtime.unmount_local_routes()

    async def health(self) -> dict[str, Any]:
        models_ready = self.runtime.is_models_ready()
        return {
            "status": "ok" if models_ready else "warming_up",
            "models_ready": models_ready,
        }


__all__ = [
    "PatchouliSystem",
]
