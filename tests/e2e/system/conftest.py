"""HTTP 系统验收的真实 Patchouli/Gateway 组合，仅替换外部存储与 LLM 端口。"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import pytest_asyncio

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.components.events.bus import RecordingRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.config.gateway import SystemGatewayConfig
from hivememory.config.patchouli import (
    ArtifactConfig,
    DeduplicatorConfig,
    DenseRetrieverConfig,
    GarbageCollectorConfig,
    MemoryPerceptionConfig,
    MemoryRetrievalConfig,
    PerceptionEngineConfig,
    ReinforcementEngineConfig,
    VitalityCalculatorConfig,
)
from hivememory.engines.artifacts.engine import ArtifactEngine
from hivememory.engines.generation.deduplicator import MemoryDeduplicator
from hivememory.engines.generation.edits import OutputRetry
from hivememory.engines.generation.engine import MemoryGenerationEngine
from hivememory.engines.generation.models import ExtractedMemoryDraft
from hivememory.engines.lifecycle.engine import MemoryLifecycleEngine
from hivememory.engines.lifecycle.garbage_collector import PeriodicGarbageCollector
from hivememory.engines.lifecycle.reinforcement import DynamicReinforcementEngine
from hivememory.engines.lifecycle.vitality import VitalityCalculator
from hivememory.engines.perception.memory_perception_engine import MemoryPerceptionEngine
from hivememory.engines.retrieval.engine import RetrievalEngine
from hivememory.engines.retrieval.reranker import NoopReranker
from hivememory.engines.retrieval.retriever import DenseRetriever
from hivememory.gateway.contracts import GatewayPublicRoutes
from hivememory.gateway.runtime import GatewayRuntime
from hivememory.gateway.service import GatewayService
from hivememory.memory_library.agent_profiles import AgentProfileStore
from hivememory.memory_library.artifacts.filesystem import FilesystemArtifactStorageAdapter
from hivememory.memory_library.artifacts.store import ArtifactStore
from hivememory.memory_library.library import MemoryLibrary
from hivememory.memory_library.mid_term.sqlite_record_store import SQLiteMemoryRecordStore
from hivememory.memory_library.mid_term.store import MidTermMemoryStore
from hivememory.memory_library.short_term.jsonl_storage import JsonlShortTermStorage
from hivememory.memory_library.short_term.store import ShortTermMemoryStore
from hivememory.patchouli.application import (
    AgentProfileManagementService,
    InteractionSubmissionService,
    MemoryIntentSubmissionService,
    MemoryManagementService,
    MemoryTaskManagementService,
    ModelReadinessService,
    TopicManagementService,
)
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.control.interaction_submission import InteractionSubmissionQueue
from hivememory.patchouli.control.memory_generation.controller import MemoryGenerationTaskController
from hivememory.patchouli.control.memory_generation.coordinator import MemoryGenerationCoordinator
from hivememory.patchouli.runtime.bridge import PatchouliBridge, PatchouliPublicApi
from hivememory.patchouli.runtime.bus import PatchouliBus
from hivememory.patchouli.service import PatchouliService
from hivememory.patchouli.services.lifecycle import LifecycleFamiliar
from hivememory.patchouli.services.memory_generation import MemoryGenerationFamiliar
from hivememory.patchouli.services.perception import PerceptionFamiliar
from hivememory.patchouli.services.retrieval import RetrievalFamiliar
from hivememory.patchouli.services.topic_working_set import TopicWorkingSet
from tests.helpers.generation_bus import make_request_preparer
from tests.helpers.memory_store import InMemoryVectorIndex


class _VectorStore(InMemoryVectorIndex):
    """外部向量服务的内存替身；记录系统与中期存储保持真实。

    语义匹配由替身提供：只有登记在 ``search_matches`` 中的查询命中对应 alias，其余查询没有
    命中。``write_allowed`` 清除时写向量停在外部服务边界，写入调用随之不返回，验收借此
    精确区分进程关闭与生成完成的先后。
    """

    def __init__(self) -> None:
        super().__init__()
        self.write_allowed = asyncio.Event()
        self.write_allowed.set()

    async def search_keys(self, belong_to, query, top_k, filters, mode, score_threshold, **_):
        if query not in self.search_matches:
            return []
        return await super().search_keys(
            belong_to, query, top_k, filters, mode, score_threshold, **_
        )

    async def write_with_vectors(self, memory, signature) -> None:
        await self.write_allowed.wait()
        await super().write_with_vectors(memory, signature)


class _Extractor:
    """外部 LLM 提取端口的确定性替身，生成业务流程由真实 engine 执行。"""

    def __init__(self) -> None:
        self.inputs: list[dict[str, Any]] = []

    async def extract_write(
        self,
        transcript: str,
        *,
        content: str,
        reason: str | None,
        title: str | None,
        retry: OutputRetry | None = None,
    ) -> str:
        self.inputs.append(
            {"transcript": transcript, "content": content, "reason": reason, "title": title}
        )
        return ExtractedMemoryDraft(
            title="跨边界写入",
            alias_suffix="http_chat",
            summary="保存本轮事实",
            tags=[],
            memory_type="FACT",
            content="HTTP chat materialized content",
            confidence_score=1.0,
            has_value=True,
        ).model_dump_json()


@dataclass
class PatchouliChatStack:
    """供公开 HTTP 验收使用的真实组件与外部存储替身。"""

    bus: GlobalSystemBus
    short_term: ShortTermMemoryStore
    mid_term: MidTermMemoryStore
    agent_profiles: AgentProfileStore
    controller: MemoryGenerationTaskController
    lifecycle: LifecycleFamiliar
    vector_store: _VectorStore
    events: RecordingRuntimeEventSink
    extractor: _Extractor
    # 交互提交队列：导入验收据此等待已接纳的交互应用完成，不靠固定等待。
    interaction_queue: InteractionSubmissionQueue


@pytest_asyncio.fixture
async def patchouli_chat_stack(tmp_path) -> AsyncIterator[PatchouliChatStack]:
    """话题准备、检索、交互提交、引用和物化链路共用同一份真实资源所有者。"""
    global_bus = GlobalSystemBus()
    local_bus = PatchouliBus()
    short_term = ShortTermMemoryStore(JsonlShortTermStorage(tmp_path / "topics"))
    vector_store = _VectorStore()
    records = SQLiteMemoryRecordStore(tmp_path / "memory.db")
    await records.initialize()
    mid_term = MidTermMemoryStore(records, vector_store)
    artifacts = ArtifactStore(
        FilesystemArtifactStorageAdapter(root_dir=str(tmp_path / "artifacts"))
    )
    agent_profiles = AgentProfileStore(tmp_path / "agent_profiles")
    library = MemoryLibrary(
        agent_profiles=agent_profiles,
        short_term=short_term,
        mid_term=mid_term,
        artifact_store=artifacts,
    )
    retrieval_config = MemoryRetrievalConfig(retriever=DenseRetrieverConfig(top_k=5))
    retrieval = RetrievalFamiliar(
        RetrievalEngine(
            DenseRetriever(mid_term, retrieval_config.retriever),
            reranker=NoopReranker(),
            config=retrieval_config,
        ),
        library,
        local_bus,
    )
    perception = PerceptionFamiliar(
        engine=MemoryPerceptionEngine(PerceptionEngineConfig(fold_token_threshold=999999)),
        topic_writer=None,
        store=short_term,
        # 为多轮会话样本预留话题容量；LRU 退役由资源归属层单独验证。
        working_set=TopicWorkingSet(max_resident=16),
        bus=local_bus,
        config=MemoryPerceptionConfig(),
    )
    extractor = _Extractor()
    generation = MemoryGenerationFamiliar(
        generation_engine=MemoryGenerationEngine(
            mid_term=mid_term,
            extractor=extractor,
            deduplicator=MemoryDeduplicator(DeduplicatorConfig()),
        ),
        memory_library=library,
        artifact_engine=ArtifactEngine.from_store(artifacts, ArtifactConfig()),
    )
    vitality = VitalityCalculator(VitalityCalculatorConfig())
    lifecycle = LifecycleFamiliar(
        lifecycle_engine=MemoryLifecycleEngine(
            mid_term,
            vitality,
            DynamicReinforcementEngine(mid_term, ReinforcementEngineConfig(), vitality),
            PeriodicGarbageCollector(library, GarbageCollectorConfig()),
        ),
        memory_library=library,
    )
    events = RecordingRuntimeEventSink()
    controller = MemoryGenerationTaskController(
        bus=local_bus,
        request_preparer=make_request_preparer(local_bus),
        runtime_events=RuntimeEventPublisher(events),
    )
    coordinator = MemoryGenerationCoordinator(bus=local_bus, recent_block_limit=5)

    async def storage_health() -> bool:
        """读取真实书库健康结果，省去验收范围之外的模型装配。"""
        return (await library.check_storage_health()).healthy

    for route, handler in (
        (PatchouliLocalRoutes.TOPIC_PREPARE, perception.prepare_topic),
        (PatchouliLocalRoutes.TOPIC_GET, retrieval.get_topic),
        (PatchouliLocalRoutes.TOPIC_GET_GENERATED_MEMORIES, perception.get_generated_memories),
        (
            PatchouliLocalRoutes.TOPIC_RECORD_GENERATED_MEMORIES,
            perception.record_generated_memories,
        ),
        (PatchouliLocalRoutes.TOPIC_RECORD_SETTLED, perception.record_settled),
        (PatchouliLocalRoutes.TOPIC_LIST_ACTIVE, retrieval.list_active_topics),
        (PatchouliLocalRoutes.GET_AGENT_PROFILE, retrieval.get_agent_profile),
        (PatchouliLocalRoutes.MEMORY_RETRIEVE, retrieval.retrieve_async),
        (PatchouliLocalRoutes.MEMORY_RETRIEVE_BY_ALIASES, retrieval.retrieve_by_aliases_async),
        (PatchouliLocalRoutes.MEMORY_GET, retrieval.get_memory),
        (PatchouliLocalRoutes.MEMORY_RECORD_HIT, lifecycle.record_hit),
        (PatchouliLocalRoutes.MEMORY_RECORD_CITATION, lifecycle.record_citation),
        (PatchouliLocalRoutes.REFRESH_MEMORY_VITALITY, lifecycle.refresh_memory_vitality),
        (PatchouliLocalRoutes.RUNTIME_STORAGE_HEALTH, storage_health),
        (PatchouliLocalRoutes.GENERATION_SUBMIT_ACTIVE, coordinator.submit_active),
        (PatchouliLocalRoutes.GENERATION_EXECUTE_SPEC, generation.execute),
        (
            PatchouliLocalRoutes.MEMORY_TASK_ADMIT_GENERATION,
            controller.admit_generation,
        ),
    ):
        local_bus.register(route, handler)
    queue = InteractionSubmissionQueue(perception.receive_interaction)
    chat_service = PatchouliService(local_bus)
    bridge = PatchouliBridge(
        local_bus=local_bus,
        global_bus=global_bus,
        public_api=PatchouliPublicApi(
            chat=chat_service,
            memory=MemoryManagementService(bus=local_bus),
            memory_tasks=MemoryTaskManagementService(bus=local_bus),
            agent_profiles=AgentProfileManagementService(store=agent_profiles, bus=local_bus),
            interactions=InteractionSubmissionService(interaction_queue=queue),
            memory_intents=MemoryIntentSubmissionService(bus=local_bus),
            topics=TopicManagementService(bus=local_bus),
            readiness=ModelReadinessService(local_bus),
        ),
    )
    bridge.mount()
    # 无模型保守模式仍经过真实 Gateway workflow 和话题上下文读取。
    gateway = GatewayService(GatewayRuntime(config=SystemGatewayConfig(), global_bus=global_bus))
    global_bus.register(GatewayPublicRoutes.PROCESS, gateway.process)
    await controller.start()
    await queue.start()
    try:
        yield PatchouliChatStack(
            global_bus,
            short_term,
            mid_term,
            agent_profiles,
            controller,
            lifecycle,
            vector_store,
            events,
            extractor,
            queue,
        )
    finally:
        await queue.stop()
        await controller.stop()
        await records.close()
        bridge.unmount()
        global_bus.unregister(GatewayPublicRoutes.PROCESS)
