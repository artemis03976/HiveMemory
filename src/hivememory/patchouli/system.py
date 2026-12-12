"""
帕秋莉子系统 (The Patchouli System / The Facility)

定位：记忆存储、检索与感知子系统 (v4 Phase B/C)
职责：
    - 持有 PatchouliRuntime: 记忆运行时，管理感知 (Perception)、检索 (Retrieval)、生成 (Generation) 与生命周期 (Lifecycle)
    - 消费 System Gateway 注入的 gaze 能力
    - 提供记忆能力公开路由 (memory.retrieve, memory.retrieve_by_aliases)
    - 实现 SubsystemProtocol 契约

数据流:
    Active: 任务进程 -> 预检索 (memory.retrieve) -> CPU 端口 (Alice) -> root API 提交交互
            -> interaction.submit (公开路由) -> InteractionSubmissionQueue -> receive_interaction
    Import: ImportBusService -> root API 提交交互 -> interaction.submit (公开路由)
            -> InteractionSubmissionQueue -> receive_interaction

    ┌─────────────────────────────────────────┐
    │  PatchouliSystem (The Facility)         │
    │                                         │
    │  System Gateway gaze ─→ PatchouliRuntime│
    │                         ├── Perception  │
    │                         ├── Retrieval   │
    │                         ├── Generation  │
    │                         └── Lifecycle   │
    └─────────────────────────────────────────┘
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
from hivememory.patchouli.control.interaction_submission import (
    InteractionSubmissionQueue,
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

    外层容器，持有 PatchouliRuntime (运行时宿主)，并消费 System Gateway
    注入的 gaze callable。入口分析完成后，标准化请求传入 Runtime / Service
    进行后续记忆处理。

    架构:
        - PatchouliRuntime (帕秋莉运行时): 记忆域运行时宿主
            - PerceptionFamiliar (感知使魔): 话题的接入与读取、话题扫描
            - TopicLifecycle / TopicMaintenance: 话题的沉淀与退役；写进展记录与命名
            - RetrievalFamiliar (检索使魔): 上下文检索 (Hot)
            - MemoryGenerationFamiliar / Coordinator: 记忆生成执行与编排
            - LifecycleFamiliar (生命周期使魔): 活力维护与园艺任务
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

        # 1. 初始化 Runtime（运行时负责组装感知、检索、生成、生命周期组件图）
        self.runtime = PatchouliRuntime(
            patchouli_config=self.config,
            shared_config=self._shared_config,
            runtime_events=self._runtime_events,
            workspace_asset_reader=workspace_asset_reader,
            llm_service=llm_service,
            llm_params=llm_params,
        )

        # 启动后在后台执行的向量索引对账；关闭时取消。
        self._index_reconcile_task: asyncio.Task[None] | None = None

        self._interaction_submission_queue = InteractionSubmissionQueue(
            self.runtime.perception_familiar.receive_interaction,
            runtime_events=self._runtime_events.scoped(
                subsystem="patchouli",
                component="interaction_submission_queue",
            ),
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
            store=self.runtime.memory_library.agent_profiles,
            bus=self.runtime.local_bus,
        )
        # 公开交互提交/意图提交用例：封装内部 queue 与生成提交链。任务进程与
        # Import Bus 共用同一条 interaction lane，都经 root API 调用这里，不直接
        # 持有内部协作者。
        self._interaction_submission_service = InteractionSubmissionService(
            interaction_queue=self._interaction_submission_queue,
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
        """向全局维护器注册 Patchouli 子系统的维护任务，各任务按自己的开关启停。"""
        tasks_config = self._scheduler_config.tasks
        # 话题扫描开始该写的进展记录（作为话题的维护，扫描不等它写完），沉淀在扫描中直接交给
        # 生成队列。
        scheduler.register(
            MaintenanceTaskSpec(
                owner=self._MAINTENANCE_OWNER,
                name="perception_scan",
                interval_seconds=tasks_config.perception_scan_interval_seconds,
                enabled=tasks_config.enable_perception_scan,
            ),
            self.runtime.perception_familiar.scan_topics_once,
        )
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
        await self.runtime.ensure_storage_ready()

        if not self.runtime.local_routes_registered:
            self.runtime.mount_local_routes(self.service)

        # 话题池先于公开路由与交互提交从日志读回：交互与 Gateway 看到的是上次运行留下的
        # 话题池。
        await self.runtime.restore_topic_pool()
        self._bridge.mount()
        await self._interaction_submission_queue.start()
        # 已结束任务的历史先于保存的工作读回：任务列表合并两者时，同一 ID 以本进程的为准。
        self.runtime.restore_task_history()
        await self.runtime.start_memory_generation_queue()
        # 退役话题没有完成的最后一次沉淀与上次关闭时保存的生成工作只入队、在后台执行，
        # 不拖慢启动。
        await self.runtime.resettle_retired_topics()
        await self.runtime.restore_saved_generation()

        if self._scheduler and not self._maintenance_registered:
            self.register_maintenance_tasks(self._scheduler)
            self._maintenance_registered = True

        # 向量索引的对账与记忆条数成正比，放到对外服务之后在后台执行，不拖慢启动。
        self._index_reconcile_task = asyncio.create_task(
            self.runtime.memory_library.reconcile_index(),
            name="patchouli-index-reconcile",
        )

    async def stop(self) -> None:
        if self._scheduler and self._maintenance_registered:
            self.unregister_maintenance_tasks(self._scheduler)
            self._maintenance_registered = False

        if self._index_reconcile_task is not None:
            self._index_reconcile_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._index_reconcile_task
            self._index_reconcile_task = None

        # interaction work 不可取消；先等待所有已接纳 work 完成，交互在关闭之前写进话题
        # 的日志。任务进程的提交由进程持有，系统关闭时进程服务先于 Patchouli 停止，等待
        # 已经在那里完成。话题维护（写进展记录与命名）先行关闭：进行中的取消，排空期间写进话题的
        # 交互不再开始新的维护、不再等模型。话题随时落盘，关闭时不沉淀、也不为停下的话题写进展
        # 记录；排队中的生成工作保存到下次启动继续，还没执行的沉淀不保存，重启后重新沉淀。
        await self.runtime.topic_maintenance.close()
        await self._interaction_submission_queue.drain_all(timeout=None)
        await self._interaction_submission_queue.stop()
        await self.runtime.shutdown_drain()
        await self.runtime.stop_memory_generation_queue()
        # 队列停止后任务都已有终态；关闭时保存的工作不写进历史，下次启动后继续执行。
        self.runtime.save_task_history()
        await self.runtime.stop_inference_workers()
        # 生成队列已停止，之后不再有写入记录系统的工作。
        await self.runtime.close_storage()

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
