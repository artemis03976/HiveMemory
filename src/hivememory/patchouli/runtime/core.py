"""
帕秋莉运行时 (Patchouli Runtime) - v4.0

定位：记忆域 Runtime 宿主 与 State Manager (状态管理器)
职责：
    - 管理 Perception/Retrieval/Generation/Lifecycle 使魔与生成协调器
    - 基础设施初始化（存储、Reranker），持有组合根注入的 Librarian LLM
    - 引擎构建（Perception、Generation、Lifecycle、Retrieval）
    - 持有 Patchouli local bus 与内部能力路由
    - 提供模型预热与空闲卸载、health、shutdown drain 等运行时能力

架构定位：
    PatchouliRuntime 是记忆域的能力运行环境宿主，
    负责与存储层 (Qdrant) 的直接交互。

    GatewaySystem 已独立成决策子系统，由顶层系统装配，Patchouli 只消费其决策输出。
    计算与智能编排职责已在 Phase C 迁移至 Alice 子系统。

    ┌─────────────────────────────────────────┐
    │  PatchouliSystem (The Facility)         │
    │                                         │
    │  PatchouliRuntime                       │
    │      ├── PerceptionFamiliar             │
    │      ├── TopicLifecycle                 │
    │      ├── TopicMaintenance               │
    │      ├── RetrievalFamiliar              │
    │      ├── GenerationFamiliar             │
    │      ├── GenerationCoordinator          │
    │      └── LifecycleFamiliar              │
    └─────────────────────────────────────────┘
"""

from __future__ import annotations

import logging
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

from hivememory.components.events.bus import NullRuntimeEventSink
from hivememory.components.events.operations import RuntimeOperationObserver
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.components.work_queue import (
    QueuePolicy,
    WorkQueueShutdownSummary,
)
from hivememory.config.patchouli import LLMSummaryWriterConfig, PatchouliConfig
from hivememory.config.shared import SharedConfig
from hivememory.infrastructure.model_service import ModelLoadState
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.control.memory_change_publisher import MemoryChangePublisher
from hivememory.patchouli.control.memory_generation.saved_work import (
    RestoredWorkReport,
    SavedWorkReport,
)
from hivememory.patchouli.control.pending_atom_settler import PendingAtomSettler
from hivememory.patchouli.runtime.bus import PatchouliBus
from hivememory.patchouli.runtime.models import RestoredTopicPoolReport
from hivememory.patchouli.runtime.route_bindings import build_patchouli_route_bindings
from hivememory.patchouli.runtime.shutdown_drain import (
    restore_completed_severity,
    restore_completed_status,
    shutdown_drain_completed_severity,
    shutdown_drain_completed_status,
    summarize_restore_result,
    summarize_shutdown_drain_failure,
    summarize_shutdown_drain_result,
    summarize_topic_pool_restore,
    topic_pool_restore_completed_severity,
    topic_pool_restore_completed_status,
)

if TYPE_CHECKING:
    from hivememory.core.models import TopicData
    from hivememory.infrastructure.llm.base import BaseLLMService, LLMRequestParams
    from hivememory.infrastructure.model_service import SingletonModelService
    from hivememory.infrastructure.rerank import FastEmbedRerankerService
    from hivememory.memory_library import MemoryLibrary
    from hivememory.memory_library.short_term.topic_log import TopicRetiredRecord
    from hivememory.patchouli.control.memory_generation import MemoryGenerationCoordinator
    from hivememory.patchouli.service import PatchouliService
    from hivememory.patchouli.services.lifecycle import LifecycleFamiliar
    from hivememory.patchouli.services.memory_generation import MemoryGenerationFamiliar
    from hivememory.patchouli.services.perception import PerceptionFamiliar
    from hivememory.patchouli.services.retrieval import RetrievalFamiliar
    from hivememory.patchouli.services.topic_lifecycle import TopicLifecycle
    from hivememory.patchouli.services.topic_maintenance import TopicMaintenance

logger = logging.getLogger(__name__)


class _PatchouliServices(TypedDict, total=False):
    """``_register_services`` 装配的内部服务；按键取值即得对应类型。"""

    perception: PerceptionFamiliar
    topic_lifecycle: TopicLifecycle
    topic_maintenance: TopicMaintenance
    retrieval: RetrievalFamiliar
    generation: MemoryGenerationFamiliar
    generation_coordinator: MemoryGenerationCoordinator
    lifecycle: LifecycleFamiliar


class PatchouliRuntime:
    """
    帕秋莉运行时 (Patchouli Runtime) - v4.0

    记忆域运行时装配根，管理感知、检索、生成、生命周期等内部服务。

    职责:
        - 基础设施初始化 (storage, embedding, reranker)；LLM 由组合根注入
        - 引擎构建 (perception, generation, lifecycle, retrieval)
        - 服务注册与持有
        - 持有 Patchouli local bus 与内部能力路由
        - 承担 shutdown drain 运行时行为

    使用示例:
        >>> # 推荐：通过 PatchouliSystem 使用（由组合根按配置段装配）
        >>> from hivememory.config.patchouli import PatchouliConfig
        >>> from hivememory.patchouli.system import PatchouliSystem
        >>> system = PatchouliSystem(config=PatchouliConfig())
        >>> runtime = system.runtime
        >>>
        >>> # 高级：直接使用 Runtime（需自行管理 Gateway）
        >>> from hivememory.patchouli.runtime import PatchouliRuntime
        >>> runtime = PatchouliRuntime()
    """

    def __init__(
        self,
        patchouli_config: PatchouliConfig,
        shared_config: SharedConfig,
        runtime_events: RuntimeEventPublisher | None = None,
        workspace_asset_reader=None,
        *,
        llm_service: BaseLLMService | None = None,
        llm_params: LLMRequestParams | None = None,
    ):
        self._patchouli_config = patchouli_config
        self._shared_config = shared_config
        self._runtime_events = runtime_events or RuntimeEventPublisher(NullRuntimeEventSink())
        # Librarian LLM：共享服务与组件请求参数由组合根注入；缺少任一项时
        # 记忆抽取以 No-Op 运行，沉淀不折叠，话题也不写进展记录、不命名。
        self._llm_service = llm_service
        self._llm_params = llm_params
        # 进程级唯一 WorkspaceAssetStore 的只读 reader：供记忆生成
        # 使魔在 promotion 时按 binding.asset_ref acquire 内容。
        self._workspace_asset_reader = workspace_asset_reader
        self._local_bus = PatchouliBus()
        self._pending_atom_settler = PendingAtomSettler(self._local_bus)
        self._local_routes_registered = False
        self._shutdown_drain_started = False
        # 读回话题池时已经退役、最后一次沉淀没有完成的话题，等生成队列启动后重新发起。
        self._retired_topics_to_resettle: list[tuple[TopicData, TopicRetiredRecord]] = []

        # 1. 初始化基础设施
        self._init_infrastructure()

        # 2. 构建引擎
        self._engines: dict[str, Any] = self._build_engines()

        # 3. 注册微服务
        self._services: _PatchouliServices = {}
        self._register_services()

        logger.info("PatchouliRuntime 帕秋莉运行时初始化完成")

    @property
    def local_bus(self) -> PatchouliBus:
        return self._local_bus

    @property
    def local_routes_registered(self) -> bool:
        return self._local_routes_registered

    @property
    def pending_atom_settler(self) -> PendingAtomSettler:
        return self._pending_atom_settler

    def mount_local_routes(self, service: PatchouliService) -> None:
        if self._local_routes_registered:
            return

        for route, handler in build_patchouli_route_bindings(self, service):
            self._local_bus.register(route, handler)
        self._local_routes_registered = True

    def unmount_local_routes(self) -> None:
        if not self._local_routes_registered:
            return

        for route in PatchouliLocalRoutes.ALL:
            self._local_bus.unregister(route)
        self._local_routes_registered = False

    def list_local_routes(self) -> list[str]:
        return self._local_bus.list_routes()

    async def start_memory_generation_queue(self) -> None:
        """启动记忆生成 lane。"""
        await self._task_controller.start()

    async def stop_memory_generation_queue(self) -> WorkQueueShutdownSummary:
        """停止记忆生成 lane，并返回通用队列 drain 摘要。"""
        return await self._task_controller.stop()

    async def stop_inference_workers(self) -> None:
        """取消在途的模型预取，释放嵌入与重排模型的推理线程，等待在途推理结束。

        在记忆生成 lane 停止之后调用：drain 期间的生成仍需要嵌入编码。
        """
        for service in self._model_services():
            await service.close()

    # ========== 模型驻留 ==========

    def _model_services(self) -> list[SingletonModelService[Any]]:
        """启用的推理模型服务：存储层嵌入模型，以及启用重排时的重排模型。"""
        services: list[SingletonModelService[Any]] = [self.storage.embedding_service]
        if self.reranker_service is not None:
            services.append(self.reranker_service)
        return services

    async def warmup_models(self) -> None:
        """
        后台预热所有推理模型 (Embedding + Reranker)

        在各模型的推理线程中依次加载，避免首次请求时的延迟，并尽早暴露模型文件或配置
        错误；``idle_unload`` 模型同样加载一次，之后按空闲时限卸载。服务启动后由
        lifespan 异步调用，不阻塞 HTTP 服务可用性。
        """
        import time

        start = time.time()
        logger.info("开始后台预热推理模型...")

        for service in self._model_services():
            try:
                await service.load()
            except Exception as e:
                # 预热失败不阻塞服务，也不跳过其余模型：失败的模型保持未就绪，下一次使用时重新加载。
                logger.error("模型预热失败: %s: %s", service.model_name, e, exc_info=True)

        elapsed = (time.time() - start) * 1000
        logger.info("推理模型预热结束 (%.0fms)", elapsed)

    async def prefetch_models(self) -> None:
        """在后台开始加载尚未加载的推理模型并立即返回，不等待加载完成。

        加载任务由各模型服务持有，``stop_inference_workers`` 时取消；已加载或正在加载
        的模型不受影响。
        """
        for service in self._model_services():
            service.prefetch()

    def is_models_ready(self) -> bool:
        """
        检查推理模型是否就绪

        每个启用的模型自进程启动后至少成功加载过一次，且当前不处于加载失败状态时
        就绪；空闲卸载不改变就绪。

        Returns:
            True 如果所有启用的模型都就绪，否则 False
        """
        return all(service.is_ready() for service in self._model_services())

    def failed_models(self) -> list[str]:
        """最近一次加载失败的推理模型名。

        失败的模型保持未就绪，下一次使用或预取时重新加载；重新开始加载后不再列出。
        """
        return [
            service.model_name
            for service in self._model_services()
            if service.state is ModelLoadState.FAILED
        ]

    async def unload_idle_models(self) -> list[str]:
        """卸载空闲超过各自时限的 ``idle_unload`` 模型，返回本次卸载的模型名。

        由全局维护调度器周期调用；没有卸载时返回空列表，调度器不发事件。
        """
        unloaded: list[str] = []
        for service in self._model_services():
            if await service.unload_if_idle():
                unloaded.append(service.model_name)
        return unloaded

    async def shutdown_drain(self) -> dict[str, Any]:
        """服务关闭前把还没执行的记忆生成工作保存到磁盘；话题随时落盘，关闭时不处理。"""
        observer = RuntimeOperationObserver(
            self._runtime_events,
            subsystem="patchouli",
            component="patchouli_runtime",
            operation_key="patchouli.shutdown_drain",
            operation_name="shutdown_drain",
            operation_kind="shutdown",
        )
        return await observer.observe(
            self._run_shutdown_drain,
            started_data={"reentrant": self._shutdown_drain_started},
            summarize=summarize_shutdown_drain_result,
            completed_status=shutdown_drain_completed_status,
            completed_severity=shutdown_drain_completed_severity,
            failed_data=summarize_shutdown_drain_failure,
        )

    async def _run_shutdown_drain(self) -> dict[str, Any]:
        if self._shutdown_drain_started:
            logger.info("shutdown drain 已执行，跳过重复调用")
            return {"success": True, "generation": SavedWorkReport(), "reentrant": True}

        self._shutdown_drain_started = True
        logger.info("开始执行 shutdown drain")

        # 先停止取新工作，再保存排队中的工作，下次启动后继续：退出不等待提取与合并的模型调用。
        # 还没执行的沉淀不保存：话题的日志停在上一次完成的沉淀，重启后重新沉淀。
        await self._task_controller.stop_dispatch()
        saved = await self._task_controller.save_unfinished(self.saved_generation_path)
        result = {
            "success": saved.saved == 0 or saved.file_written,
            "generation": saved,
            "reentrant": False,
        }
        logger.info(
            "shutdown drain 完成: saved_generation=%d, waited_for_commit=%d, "
            "saved_file_written=%s",
            saved.saved,
            saved.waited_for_commit,
            saved.file_written,
        )
        return result

    @property
    def topic_dir(self) -> Path:
        """短期话题日志所在的目录；相对路径按工作目录（数据根）解析。"""
        return Path(self._patchouli_config.perception.topic_dir)

    async def restore_topic_pool(self) -> RestoredTopicPoolReport:
        """重放话题日志，读回话题池；在挂载公开路由与接收交互之前调用。

        没有退役的话题回到存储与驻留；已经退役、最后一次沉淀没有完成的话题留待
        :meth:`resettle_retired_topics` 在生成队列启动之后重新发起。
        """
        observer = RuntimeOperationObserver(
            self._runtime_events,
            subsystem="patchouli",
            component="patchouli_runtime",
            operation_key="patchouli.restore_topic_pool",
            operation_name="restore_topic_pool",
            operation_kind="startup",
        )

        async def restore() -> RestoredTopicPoolReport:
            loaded = self.memory_library.short_term.load()
            self.topic_lifecycle.restore_topics(loaded.topics)
            self._retired_topics_to_resettle = loaded.retired
            return RestoredTopicPoolReport(
                restored=len(loaded.topics),
                retired=len(loaded.retired),
                rejected=len(loaded.rejected_files),
            )

        report: RestoredTopicPoolReport = await observer.observe(
            restore,
            summarize=summarize_topic_pool_restore,
            completed_status=topic_pool_restore_completed_status,
            completed_severity=topic_pool_restore_completed_severity,
        )
        if report.restored or report.retired or report.rejected:
            logger.info(
                "已从日志读回话题池: restored=%d, retired=%d, rejected=%d",
                report.restored,
                report.retired,
                report.rejected,
            )
        return report

    async def resettle_retired_topics(self) -> None:
        """重新发起读回时已退役、最后一次沉淀没有完成的话题的沉淀；在生成队列启动之后调用。"""
        retired, self._retired_topics_to_resettle = self._retired_topics_to_resettle, []
        if not retired:
            return
        resubmitted = await self.topic_lifecycle.resettle_retired_topics(retired)
        logger.info(
            "已重新发起退役话题的最后一次沉淀: retired=%d, resubmitted=%d",
            len(retired),
            resubmitted,
        )

    @property
    def record_store_path(self) -> Path:
        """中期记忆记录系统的数据库文件；相对路径按工作目录（数据根）解析。"""
        return Path(self._patchouli_config.record_store.db_path)

    @property
    def legacy_archive_dir(self) -> Path:
        """旧版本的冷归档目录，只在第一次启动时读取；相对路径按工作目录（数据根）解析。"""
        return Path(self._patchouli_config.lifecycle.archiver.archive_dir)

    @property
    def saved_generation_path(self) -> Path:
        """关闭时保存未执行生成工作的文件；相对路径按工作目录（数据根）解析。"""
        return Path(self._patchouli_config.shutdown.pending_work_file)

    @property
    def task_history_path(self) -> Path:
        """关闭时写入已结束生成任务的文件；相对路径按工作目录（数据根）解析。"""
        return Path(self._patchouli_config.shutdown.task_history_file)

    def restore_task_history(self) -> None:
        """读回上次关闭时写盘的已结束生成任务；在读回保存的生成工作之前调用。"""
        self._task_controller.restore_task_history(
            self.task_history_path, retention=self._task_history_retention
        )

    def save_task_history(self) -> None:
        """把已结束的生成任务写盘；在生成队列停止之后调用。"""
        self._task_controller.save_task_history(
            self.task_history_path, retention=self._task_history_retention
        )

    @property
    def _task_history_retention(self) -> timedelta:
        return timedelta(days=self._patchouli_config.shutdown.task_history_retention_days)

    async def restore_saved_generation(self) -> RestoredWorkReport:
        """读回上次关闭时保存的生成工作并重新接纳；在生成队列启动之后调用。"""
        observer = RuntimeOperationObserver(
            self._runtime_events,
            subsystem="patchouli",
            component="patchouli_runtime",
            operation_key="patchouli.restore_saved_generation",
            operation_name="restore_saved_generation",
            operation_kind="startup",
        )
        report: RestoredWorkReport = await observer.observe(
            lambda: self._task_controller.restore_saved(self.saved_generation_path),
            summarize=summarize_restore_result,
            completed_status=restore_completed_status,
            completed_severity=restore_completed_severity,
        )
        if report.read:
            logger.info(
                "已读回上次关闭时保存的生成工作: read=%d, resubmitted=%d, rejected=%d",
                report.read,
                report.resubmitted,
                report.rejected,
            )
        return report

    # ========== 基础设施初始化 ==========

    def _init_infrastructure(self) -> None:
        """
        初始化运行时基础设施组件（单例服务）

        包含：存储层、Reranker、MemoryLibrary
        """
        from hivememory.infrastructure.storage import QdrantMemoryStore

        self.storage = QdrantMemoryStore(
            qdrant_config=self._patchouli_config.storage,
            embedding_config=self._shared_config.embedding.default,
        )

        from hivememory.infrastructure.rerank import get_fast_embed_reranker_service

        # 重排序是召回之后的独立阶段，与召回策略无关。
        reranker_config = self._patchouli_config.retrieval.reranker
        self.reranker_service: FastEmbedRerankerService | None = None
        if reranker_config.enabled:
            self.reranker_service = get_fast_embed_reranker_service(config=reranker_config)

        # MemoryLibrary：记忆存储协调层，在引擎构建前初始化以便注入
        self.memory_library = self._build_memory_library()

    def _build_memory_library(self) -> MemoryLibrary:
        """装配书库：存储的组成与开馆顺序由书库自己负责，这里只给出路径与共享的 Qdrant 存储。"""
        from hivememory.memory_library import build_memory_library

        artifact_config = self._patchouli_config.artifacts
        artifact_store = None
        if artifact_config.enabled:
            from hivememory.memory_library.artifacts.filesystem import (
                FilesystemArtifactStorageAdapter,
            )
            from hivememory.memory_library.artifacts.store import ArtifactStore

            artifact_store = ArtifactStore(
                FilesystemArtifactStorageAdapter(
                    root_dir=artifact_config.root_dir,
                    max_inline_summary_chars=artifact_config.max_inline_summary_chars,
                )
            )

        return build_memory_library(
            topic_dir=self.topic_dir,
            record_store_path=self.record_store_path,
            legacy_archive_dir=self.legacy_archive_dir,
            agent_profiles_dir=Path(self._patchouli_config.agent_profiles.root_dir),
            artifact_store=artifact_store,
            qdrant_store=self.storage,
            change_publisher=MemoryChangePublisher(self._local_bus),
        )

    # ========== 引擎构建 ==========

    def _build_engines(self) -> dict[str, Any]:
        """
        构建所有引擎，返回字典统一管理

        包含：perception, generation, lifecycle, retrieval, artifact
        """
        # 生成引擎先装配：它决定沉淀是否按目录读取、一次性沉淀是否折叠，感知引擎据此装配折叠。
        return {
            "generation": self._build_generation_engine(),
            "perception": self._build_perception_engine(),
            "lifecycle": self._build_lifecycle_engine(),
            "retrieval": self._build_retrieval_engine(),
            "artifact": self._build_artifact_engine(),
        }

    def _build_retrieval_engine(self):
        """[私有构建器] 构建 Retrieval 引擎"""
        from hivememory.engines.retrieval import (
            BaseMemoryRetriever,
            RetrievalEngine,
            create_reranker,
            create_retriever,
        )

        config = self._patchouli_config.retrieval

        retriever: BaseMemoryRetriever = create_retriever(
            self.memory_library.mid_term,
            config.retriever,
        )
        # 重排序是引擎中召回之后的独立阶段；关闭时由 NoopReranker 顶替。
        reranker = create_reranker(config=config.reranker, service=self.reranker_service)

        return RetrievalEngine(retriever=retriever, reranker=reranker, config=config)

    def _build_perception_engine(self):
        """[私有构建器] 组装 Perception 引擎

        Engine 不持有 Store / Queue 等运行时状态；编排依赖（话题的写作者、WorkingSet、Store）由
        PerceptionFamiliar 持有。一次性沉淀要折叠时，它持有折叠摘要的写作者，提供完整的折叠。
        """
        from hivememory.engines.perception import MemoryPerceptionEngine

        return MemoryPerceptionEngine(
            config=self._patchouli_config.perception.engine,
            transcript_config=self._patchouli_config.generation.transcript,
            fold_summary_writer=self._build_settlement_fold_summary_writer(),
        )

    def _build_topic_writer(self):
        """[私有构建器] 写进展记录与命名的话题写作者；折叠摘要不用模型、或没有配置模型时为 None。

        与用模型写的折叠摘要用同一个模型与时限。
        """
        from hivememory.engines.perception import TopicWriter

        summary_writer = self._patchouli_config.perception.engine.summary_writer
        if (
            not isinstance(summary_writer, LLMSummaryWriterConfig)
            or self._llm_service is None
            or self._llm_params is None
        ):
            return None
        return TopicWriter(
            self._llm_service,
            self._llm_params,
            timeout_seconds=summary_writer.summary_timeout_seconds,
            transcript_config=self._patchouli_config.generation.transcript,
        )

    def _build_settlement_fold_summary_writer(self):
        """[私有构建器] 一次性沉淀折叠时写摘要的写作者；馆长沉淀或提取器关闭时为 None，不折叠。

        写法沿用感知配置中的 ``summary_writer``。
        """
        from hivememory.engines.perception import create_fold_summary_writer

        if not self._settlement_folds:
            return None
        return create_fold_summary_writer(
            self._patchouli_config.perception.engine.summary_writer,
            self._llm_service,
            self._llm_params,
            transcript_config=self._patchouli_config.generation.transcript,
        )

    def _build_generation_engine(self):
        """[私有构建器] 组装 Generation 引擎"""
        from hivememory.engines.generation import (
            AliasGenerator,
            BaseDeduplicator,
            BaseMemoryExtractor,
            MemoryGenerationEngine,
            NoOpMemoryExtractor,
            create_deduplicator,
            create_extractor,
            create_librarian,
        )

        config = self._patchouli_config.generation

        extractor: BaseMemoryExtractor = create_extractor(
            config.extractor,
            self._llm_service,
            self._llm_params,
        )

        deduplicator: BaseDeduplicator = create_deduplicator(config.deduplicator)

        # 话题沉淀选馆长时才装配；否则沉淀走一次性生成。装配了馆长时沉淀按目录读取，执行时准备
        # 请求的组件注册时读这个结果，两者在同一次装配中决定，按目录读取的请求因此不会交给一次性
        # 生成。
        librarian = create_librarian(
            config,
            mid_term=self.memory_library.mid_term,
            llm_service=self._llm_service,
            llm_params=self._llm_params,
        )
        self._settle_reads_toc = librarian is not None
        # 只有一次性生成真的要读材料时才在沉淀任务里折叠：馆长按目录读原文，提取器关闭（或没有
        # 模型）时一次性生成不读材料，折叠没有读者。
        self._settlement_folds = librarian is None and not isinstance(
            extractor, NoOpMemoryExtractor
        )

        return MemoryGenerationEngine(
            mid_term=self.memory_library.mid_term,
            extractor=extractor,
            deduplicator=deduplicator,
            # alias 唯一性第一层：生成侧以中期库为占用查询端口。
            alias_generator=AliasGenerator(self.memory_library.mid_term),
            librarian=librarian,
        )

    def _build_artifact_engine(self):
        """[私有构建器] 组装 ArtifactEngine — store 由 MemoryLibrary 统一持有"""
        from hivememory.engines.artifacts import (
            ArtifactEngine,
            NoOpMemoryArtifactBuilder,
            create_document_builder,
            create_interaction_builder,
            create_memory_builder,
        )

        config = self._patchouli_config.artifacts
        store = self.memory_library.artifact_store
        if not config.enabled:
            store = None

        memory_builder = create_memory_builder(config.memory, store)
        if isinstance(memory_builder, NoOpMemoryArtifactBuilder):
            # 版本记录是内容提交成功的前置条件。此处只做启动
            # 诊断——内容 create/update 会在 Familiar 明确失败。
            logger.warning(
                "Memory 版本存储未启用（patchouli.artifacts.enabled=%s, "
                "patchouli.artifacts.memory.enabled=%s, ArtifactStore=%s）：内容 "
                "create/update 将失败；既有资源读取与 lifecycle 更新不受影响。",
                config.enabled,
                config.memory.enabled,
                "已装配" if store is not None else "未装配",
            )

        return ArtifactEngine(
            config=config,
            interaction=create_interaction_builder(config.interaction, store),
            document=create_document_builder(config.document, store),
            memory=memory_builder,
        )

    def _build_lifecycle_engine(self):
        """[私有构建器] 组装 Lifecycle 模块"""
        from hivememory.engines.lifecycle import (
            BaseGarbageCollector,
            DynamicReinforcementEngine,
            MemoryLifecycleEngine,
            VitalityCalculator,
            create_garbage_collector,
        )

        vitality_calculator = VitalityCalculator(
            self._patchouli_config.lifecycle.vitality_calculator
        )

        reinforcement_engine = DynamicReinforcementEngine(
            mid_term=self.memory_library.mid_term,
            config=self._patchouli_config.lifecycle.reinforcement,
            vitality_calculator=vitality_calculator,
        )

        garbage_collector: BaseGarbageCollector = create_garbage_collector(
            self.memory_library, self._patchouli_config.lifecycle.garbage_collector
        )

        return MemoryLifecycleEngine(
            mid_term=self.memory_library.mid_term,
            vitality_calculator=vitality_calculator,
            reinforcement_engine=reinforcement_engine,
            garbage_collector=garbage_collector,
        )

    # ========== 服务注册 ==========

    def _register_services(self) -> None:
        """
        注册微服务到运行时

        当前注册：perception、topic_lifecycle、topic_maintenance、retrieval、generation、
        generation_coordinator、lifecycle。
        MemoryGenerationTaskController 通过 local bus 请求生成执行，不再注入馆长本体。
        """
        from hivememory.patchouli.control.memory_generation import (
            MemoryGenerationCoordinator,
            MemoryGenerationRequestPreparer,
            MemoryGenerationTaskController,
        )
        from hivememory.patchouli.services.lifecycle import LifecycleFamiliar
        from hivememory.patchouli.services.memory_generation import MemoryGenerationFamiliar
        from hivememory.patchouli.services.perception import PerceptionFamiliar
        from hivememory.patchouli.services.retrieval import RetrievalFamiliar
        from hivememory.patchouli.services.topic_lifecycle import TopicLifecycle
        from hivememory.patchouli.services.topic_maintenance import TopicMaintenance
        from hivememory.patchouli.services.topic_working_set import TopicWorkingSet

        self._services["retrieval"] = RetrievalFamiliar(
            engine=self._engines["retrieval"],
            memory_library=self.memory_library,
            local_bus=self._local_bus,
        )

        self._services["generation"] = MemoryGenerationFamiliar(
            generation_engine=self._engines["generation"],
            memory_library=self.memory_library,
            artifact_engine=self._engines["artifact"],
            asset_reader=self._workspace_asset_reader,
        )

        self._services["generation_coordinator"] = MemoryGenerationCoordinator(
            bus=self._local_bus,
            recent_block_limit=self._patchouli_config.generation.active_recent_blocks,
            pending_atom_settler=self._pending_atom_settler,
            transcript_config=self._patchouli_config.generation.transcript,
        )

        request_preparer = MemoryGenerationRequestPreparer(
            bus=self._local_bus,
            transcript_config=self._patchouli_config.generation.transcript,
            settle_reads_toc=self._settle_reads_toc,
            settlement_folds=self._settlement_folds,
        )
        self._task_controller = MemoryGenerationTaskController(
            bus=self._local_bus,
            request_preparer=request_preparer,
            pending_atom_settler=self._pending_atom_settler,
            runtime_events=self._runtime_events.scoped(
                subsystem="patchouli",
                component="memory_generation_task_controller",
            ),
            queue_policy=QueuePolicy(
                capacity=self._patchouli_config.generation.queue_capacity,
                max_concurrency=(self._patchouli_config.generation.queue_max_concurrency),
                timeout_seconds=(self._patchouli_config.generation.queue_timeout_seconds),
                max_attempts=1,
                terminal_retention=100,
            ),
        )

        # 感知、话题的生命周期与话题的维护共用同一份话题存储与驻留记录。
        perception_config = self._patchouli_config.perception
        topic_store = self.memory_library.short_term
        working_set = TopicWorkingSet(max_resident=perception_config.max_resident_topics)
        topic_lifecycle = TopicLifecycle(
            store=topic_store,
            working_set=working_set,
            bus=self._local_bus,
            config=perception_config,
            runtime_events=self._runtime_events,
        )
        topic_maintenance = TopicMaintenance(
            topic_writer=self._build_topic_writer(),
            store=topic_store,
            working_set=working_set,
            config=perception_config,
            runtime_events=self._runtime_events,
        )
        self._services["topic_lifecycle"] = topic_lifecycle
        self._services["topic_maintenance"] = topic_maintenance
        self._services["perception"] = PerceptionFamiliar(
            engine=self._engines["perception"],
            store=topic_store,
            working_set=working_set,
            lifecycle=topic_lifecycle,
            maintenance=topic_maintenance,
            runtime_events=self._runtime_events,
        )

        self._services["lifecycle"] = LifecycleFamiliar(
            lifecycle_engine=self._engines["lifecycle"],
            memory_library=self.memory_library,
        )

    @property
    def perception_familiar(self) -> PerceptionFamiliar:
        """访问感知使魔服务。"""
        return self._services["perception"]

    @property
    def topic_lifecycle(self) -> TopicLifecycle:
        """访问话题的生命周期：沉淀、退役、腾位置、删除与启动读回。"""
        return self._services["topic_lifecycle"]

    @property
    def topic_maintenance(self) -> TopicMaintenance:
        """访问话题的维护：写进展记录与命名。"""
        return self._services["topic_maintenance"]

    @property
    def retrieval_familiar(self) -> RetrievalFamiliar:
        """访问检索使魔服务"""
        return self._services["retrieval"]

    @property
    def memory_generation_familiar(self) -> MemoryGenerationFamiliar:
        """访问记忆生成使魔服务。"""
        return self._services["generation"]

    @property
    def memory_generation_coordinator(self) -> MemoryGenerationCoordinator:
        """访问记忆生成协调器。"""
        return self._services["generation_coordinator"]

    @property
    def lifecycle_familiar(self) -> LifecycleFamiliar:
        """访问生命周期使魔服务。"""
        return self._services["lifecycle"]

    # ========== 健康检查 ==========

    async def check_storage_health(self) -> bool:
        """
        存储层健康检查

        用于系统级降级判断：如果 Qdrant 不可达，
        在 System Prompt 中注入降级通知，阻止 Agent 发出 MTP 指令。

        Returns:
            bool: True 表示存储可用，False 表示离线
        """
        report = await self.memory_library.check_storage_health()
        if not report.healthy:
            unhealthy = [
                component
                for component in report.components
                if component.required and not component.healthy
            ]
            detail = {component.name: component.detail for component in unhealthy}
            logger.warning("存储健康检查失败: %s", detail)
        return report.healthy

    async def ensure_storage_ready(self) -> None:
        """启动时书库开馆；开馆顺序与它做什么由书库负责。"""
        await self.memory_library.open()

    async def close_storage(self) -> None:
        """书库闭馆：合并 WAL 并释放数据库文件；在生成队列停止之后调用。"""
        await self.memory_library.close()


__all__ = [
    "PatchouliRuntime",
]
