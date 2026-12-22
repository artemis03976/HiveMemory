"""
帕秋莉子系统 (The Patchouli System / The Facility)

定位：话题与记忆的子系统外壳，负责装配、公共路由与启停。
职责：
    - 持有 PatchouliRuntime：提供 Agent Profile 存储与话题库的书库、话题运行时与话题使魔、
      感知使魔、启用时的短期运行时与短期使魔
    - 提供 Patchouli 的公开路由。中期记忆与记忆生成没有装配，对应的局部路由不挂载
    - 实现 SubsystemProtocol 契约

数据流:
    Active: 任务进程 -> 读取 Profile、确认已有话题、查询记忆可用性 -> CPU 端口 (Alice)
            -> root API 提交交互 -> interaction.submit (公开路由) -> 话题线程写入时间线
    Import: ImportBusService -> root API 提交交互 -> interaction.submit (公开路由)
            -> 话题线程写入时间线
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.components.cancellation import join_shielded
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
            - PerceptionFamiliar: 发现话题的新增交互，划出进展范围交给短期记忆；短期能加工时周期检查
            - ShortTermRuntime / ShortTermFamiliar: 短期库、按编号读回进展、整批接纳进展任务并依次
              写成；短期运行时启用时装配，短期使魔始终装配
            - MemoryLibrary: 为管理与解析提供同一份 AgentProfileStore，为话题运行时与话题使魔提供
              同一份 TopicStore，统一开闭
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

    def _register_perception_scan(self) -> None:
        """短期能加工、给了调度器并且开启了感知扫描时，向全局维护调度器注册感知的周期检查。

        调度器不让它重入：上一轮检查还没结束时跳过这一周期。首次检查在注册之后满一个周期时进行。
        """
        tasks = self._scheduler_config.tasks
        if (
            self._scheduler is None
            or not tasks.enable_perception_scan
            or self.runtime.short_term.processing_unavailable_reason is not None
        ):
            return
        self._scheduler.register(
            MaintenanceTaskSpec(
                owner=self._MAINTENANCE_OWNER,
                name="perception_scan",
                interval_seconds=tasks.perception_scan_interval_seconds,
            ),
            self.runtime.perception.scan,
        )
        self._maintenance_registered = True

    def unregister_maintenance_tasks(self, scheduler: AsyncMaintenanceScheduler) -> int:
        """从全局维护器卸载 Patchouli 子系统的维护任务。"""
        return scheduler.unregister_owner(self._MAINTENANCE_OWNER)

    async def start(self) -> None:
        """开启话题线程，在线程上开馆（话题根目录留有旧版本的话题日志时失败），开馆之后话题运行时才
        接受操作；再打开短期库，短期能加工时启动短期的消费者，开库结果确定之后挂载局部路由与公共入口，
        最后注册感知的周期检查。

        只有一个失败出口：任一步传出异常或启动被取消时，等自身的 ``stop()`` 按实际取得的资源收尾完成，
        再传出原异常或取消，调用方无须再调用 ``stop()``，已经启动的消费者随短期运行时关闭。短期运行时
        已经隔离的开库故障不算失败，短期使魔按原因拒绝加工与读取。只有短期能加工、给了调度器并且开启了
        感知扫描时才注册周期检查。中期记忆没有装配，不注册其维护任务，也不对账向量索引。
        """
        try:
            topic_runtime = self.runtime.topic_runtime
            topic_runtime.start()
            await self.runtime.memory_library.open(on_topic_thread=topic_runtime.execute_on_thread)
            topic_runtime.accept_operations()
            short_term = self.runtime.short_term_runtime
            if short_term is not None:
                await short_term.start()
            if self.runtime.short_term.processing_unavailable_reason is None:
                # 能加工意味着短期运行时已经装配、库已经打开、写作者已经配置。
                assert short_term is not None
                short_term.serve(self.runtime.short_term.write_progress_entry)
            if not self.runtime.local_routes_registered:
                self.runtime.mount_local_routes(self.service)
            self._bridge.mount()
            self._register_perception_scan()
        except BaseException:
            # 收尾中各步的错误已由 stop() 记下；传出的仍是最初的启动失败或取消。
            with contextlib.suppress(Exception):
                await self.stop()
            raise

    async def stop(self) -> None:
        """依次注销周期检查、关闭短期运行时、收尾话题运行时，卸下公共入口与局部路由，再在话题线程上闭馆，
        最后退出话题线程。

        任务进程与外部导入的收尾由系统在此之前完成，全局维护调度器也已经停下：在途的周期检查已经结束
        或被取消，注销只移除登记。收尾在独立任务中进行，调用方反复取消也等它做完；
        组件只启动了一部分、或已经关闭时，各步都可以安全返回。某一步失败时记下并继续其余步骤，最后
        抛出第一个错误。短期运行时先拒绝新的接纳，取消消费者并等它退出（已经开始的提交照常完成），丢弃
        待办，再关闭短期库。话题运行时自己决定收尾的次序：先让已接纳的接收与确认处理完结果（包括调用方已经
        离开的），再停止并取消命名，最后等已交出的存储操作结束。闭馆排在启动时可能还没结束的开馆之后，
        闭馆失败时照样退出话题线程。
        """
        await join_shielded(asyncio.create_task(self._shut_down()))

    async def _shut_down(self) -> None:
        # 同步的步骤调用即完成，异步的步骤交回要等待的协程。
        steps: tuple[tuple[str, Callable[[], Awaitable[None] | None]], ...] = (
            ("maintenance_tasks", self._unregister_maintenance),
            ("index_reconcile", self._stop_index_reconcile),
            ("short_term", self._close_short_term),
            ("topics", self.runtime.topic_runtime.drain),
            ("bridge", self._bridge.unmount),
            ("local_routes", self.runtime.unmount_local_routes),
            ("memory_library", self._close_memory_library),
            ("topic_thread", self.runtime.topic_runtime.close),
        )
        failures: list[Exception] = []
        for step, action in steps:
            try:
                pending = action()
                if inspect.isawaitable(pending):
                    await pending
            except Exception as error:
                logger.error(
                    "Patchouli 停止时一步收尾失败，继续其余步骤: "
                    "reason=patchouli_stop_step_failed, step=%s",
                    step,
                    exc_info=error,
                )
                failures.append(error)
        if failures:
            raise failures[0]

    def _unregister_maintenance(self) -> None:
        if self._scheduler and self._maintenance_registered:
            self.unregister_maintenance_tasks(self._scheduler)
            self._maintenance_registered = False

    async def _stop_index_reconcile(self) -> None:
        if self._index_reconcile_task is None:
            return
        self._index_reconcile_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._index_reconcile_task
        self._index_reconcile_task = None

    async def _close_short_term(self) -> None:
        if self.runtime.short_term_runtime is not None:
            await self.runtime.short_term_runtime.close()

    async def _close_memory_library(self) -> None:
        await self.runtime.memory_library.close(
            on_topic_thread=self.runtime.topic_runtime.execute_on_thread
        )

    async def health(self) -> dict[str, Any]:
        models_ready = self.runtime.is_models_ready()
        return {
            "status": "ok" if models_ready else "warming_up",
            "models_ready": models_ready,
        }


__all__ = [
    "PatchouliSystem",
]
