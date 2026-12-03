"""话题沉淀的发起者与生成查重可见性跨组件回归。"""

import pytest

from hivememory.config.patchouli import (
    ArtifactConfig,
    DeduplicatorConfig,
    GenerationTranscriptConfig,
    MemoryPerceptionConfig,
    PerceptionEngineConfig,
)
from hivememory.core.constants import SYSTEM_AGENT_ID
from hivememory.core.models import (
    ActorIdentity,
    IndexLayer,
    MemoryAccessPolicy,
    MemoryAtom,
    MemoryVisibility,
    PayloadLayer,
    WorkspaceIdentity,
    WriteFocus,
    system_actor_for_workspace,
)
from hivememory.engines.artifacts.engine import ArtifactEngine
from hivememory.engines.generation.deduplicator import MemoryDeduplicator
from hivememory.engines.generation.engine import MemoryGenerationEngine
from hivememory.engines.generation.models import (
    ExtractedMemoryDraft,
    GenerationAction,
    GenerationContext,
    GenerationRequest,
    GenerationTurn,
)
from hivememory.engines.perception.fold_summary import RuleFoldSummaryWriter
from hivememory.engines.perception.memory_perception_engine import MemoryPerceptionEngine
from hivememory.memory_library.adapters.artifact import FilesystemArtifactStorageAdapter
from hivememory.memory_library.adapters.long_term import FileBasedStorageAdapter
from hivememory.memory_library.adapters.mid_term import QdrantStorageAdapter
from hivememory.memory_library.adapters.short_term import JsonlShortTermStorage
from hivememory.memory_library.agent_profiles import AgentProfileStore
from hivememory.memory_library.library import MemoryLibrary
from hivememory.memory_library.stores import (
    ArtifactStore,
    LongTermMemoryStore,
    MidTermMemoryStore,
    ShortTermMemoryStore,
)
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.contracts.memory_tasks import MemoryGenerationTaskStatus
from hivememory.patchouli.control.memory_generation.controller import MemoryGenerationTaskController
from hivememory.patchouli.control.memory_generation.coordinator import MemoryGenerationCoordinator
from hivememory.patchouli.control.memory_generation.request_preparer import (
    MemoryGenerationRequestPreparer,
)
from hivememory.patchouli.runtime.bus import PatchouliBus
from hivememory.patchouli.services.memory_generation import MemoryGenerationFamiliar
from hivememory.patchouli.services.perception import PerceptionFamiliar
from hivememory.patchouli.services.topic_working_set import TopicWorkingSet
from tests.helpers.generation_bus import register_topic_routes
from tests.helpers.memory import make_memory_metadata
from tests.helpers.sessions import make_interaction_payload


class _Clock:
    """测试驱动的单调时钟，无需真的等话题停下。"""

    value = 0.0

    def __call__(self) -> float:
        return self.value


class _Extractor:
    """LLM 提取边界的确定性草稿替身；结算与 WRITE 得到同一份草稿。"""

    @staticmethod
    def _draft() -> ExtractedMemoryDraft:
        return ExtractedMemoryDraft(
            title="相似记忆",
            summary="新的总结",
            tags=[],
            memory_type="FACT",
            content="new content",
            confidence_score=1.0,
            has_value=True,
            alias_suffix="shared_fact",
        )

    async def extract(self, transcript):
        return [self._draft()]

    async def extract_write(self, transcript, *, content, reason, title, retry=None):
        return self._draft().model_dump_json()


class _LeakyVectorStore:
    """向量服务即使泄漏受限命中，真实 adapter 也必须重验可见性。"""

    def __init__(self, memory: MemoryAtom):
        self.memory = memory

    async def search_memories(self, **_kwargs):
        return [{"memory": self.memory, "score": 0.98}]

    async def get_memory_ids_by_alias(self, *_args, **_kwargs):
        return []


@pytest.mark.asyncio
@pytest.mark.parametrize("active_write", [False, True], ids=["settle", "write"])
async def test_settle_skips_restricted_dedup_but_write_keeps_actor_visibility(
    active_write: bool,
) -> None:
    """同一受限内容对 SETTLE 不可见，WRITE 仍以提交者可见性命中并 TOUCH。

    两种生成模式以不同发起者查重；受限策略的 PRIVATE/TEAM 判定矩阵归 core
    可读性单测，这里取 PRIVATE 代表。
    """
    belong_to = WorkspaceIdentity(
        owner_user_id="owner-1", workspace_key="main_workspace", workspace_id="main_workspace"
    )
    from_actor = ActorIdentity(user_id="owner-1", agent_id="agent-1", team_id="team-1")
    policy = MemoryAccessPolicy(visibility=MemoryVisibility.PRIVATE, target_agent_id="agent-1")
    existing = MemoryAtom(
        meta=make_memory_metadata(
            user_id="owner-1",
            source_agent_id="agent-1",
            access_policy=policy,
            contributing_agent_ids=("historical",),
        ),
        index=IndexLayer(title="相似记忆", summary="旧总结", memory_type="FACT"),
        payload=PayloadLayer(content="new content"),
    )
    engine = MemoryGenerationEngine(
        mid_term=MidTermMemoryStore(QdrantStorageAdapter(_LeakyVectorStore(existing))),
        extractor=_Extractor(),
        deduplicator=MemoryDeduplicator(DeduplicatorConfig()),
    )
    request = GenerationRequest(
        context=GenerationContext(
            turns=[GenerationTurn(turn_id="turn-1", user_message="question", identity=from_actor)]
        ),
        write_focus=WriteFocus(content="new content") if active_write else None,
    )
    outcomes = await engine.process(
        request,
        belong_to=belong_to,
        from_actor=from_actor if active_write else system_actor_for_workspace(belong_to),
    )

    assert [outcome.action for outcome in outcomes] == [
        GenerationAction.TOUCH if active_write else GenerationAction.CREATE
    ]
    assert outcomes[0].merge_target_id is None
    atom = outcomes[0].atom
    assert atom.workspace_identity == belong_to
    assert atom.payload.content == "new content"
    assert atom.meta.access_policy == (policy if active_write else MemoryAccessPolicy.public())
    assert (atom.id == existing.id) is active_write
    assert atom.meta.provenance.source_agent_id == ("agent-1" if active_write else SYSTEM_AGENT_ID)
    assert atom.meta.provenance.contributing_agent_ids == (
        ("historical",) if active_write else ("agent-1",)
    )


class _WritableVectorStore:
    """外部 Qdrant 技术端口的内存替身，保留真实读写效果。"""

    def __init__(self, memory: MemoryAtom) -> None:
        self._memories = {memory.id: memory.model_copy(deep=True)}

    async def search_memories(self, **_kwargs):
        return [
            {"memory": memory.model_copy(deep=True), "score": 0.9}
            for memory in self._memories.values()
        ]

    async def get_memory_ids_by_alias(self, alias, *, limit, **_kwargs):
        return [memory.id for memory in self._memories.values() if memory.index.alias == alias][
            :limit
        ]

    async def upsert_memory(self, memory, **_kwargs):
        self._memories[memory.id] = memory.model_copy(deep=True)

    async def get_memory(self, key):
        memory = self._memories.get(key.memory_id)
        return memory.model_copy(deep=True) if memory is not None else None

    async def get_memories_page(self, **_kwargs):
        return [memory.model_copy(deep=True) for memory in self._memories.values()], None


@pytest.mark.asyncio
async def test_settle_scan_persists_public_memory_without_merging_similar_private(
    tmp_path,
) -> None:
    """话题停下后的完整沉淀链必须新建 PUBLIC，既有高相似 PRIVATE 内容保持不变。"""
    belong_to = WorkspaceIdentity(
        owner_user_id="owner-1", workspace_key="main_workspace", workspace_id="main_workspace"
    )
    from_actor = ActorIdentity(user_id="owner-1", agent_id="agent-1", team_id="team-1")
    private = MemoryAtom(
        meta=make_memory_metadata(
            user_id="owner-1",
            source_agent_id="agent-1",
            visibility=MemoryVisibility.PRIVATE,
        ),
        index=IndexLayer(
            title="相似记忆", summary="旧总结", memory_type="FACT", alias="fact_private"
        ),
        payload=PayloadLayer(content="old private content"),
    )
    mid_term = MidTermMemoryStore(QdrantStorageAdapter(_WritableVectorStore(private)))
    store = ShortTermMemoryStore(JsonlShortTermStorage(tmp_path / "topics"))
    artifacts = ArtifactStore(
        FilesystemArtifactStorageAdapter(root_dir=str(tmp_path / "artifacts"))
    )
    library = MemoryLibrary(
        agent_profiles=AgentProfileStore(tmp_path / "agent_profiles"),
        short_term=store,
        mid_term=mid_term,
        long_term=LongTermMemoryStore(
            FileBasedStorageAdapter(archive_dir=str(tmp_path / "archive"))
        ),
        artifact_store=artifacts,
    )
    bus = PatchouliBus()
    # 与组合根相同：一次性生成、提取器开着，准备请求的组件要折叠，感知引擎持有折叠摘要的写作者。
    perception_engine = MemoryPerceptionEngine(
        PerceptionEngineConfig(fold_token_threshold=999999),
        fold_summary_writer=RuleFoldSummaryWriter(),
    )
    coordinator = MemoryGenerationCoordinator(bus=bus, recent_block_limit=5)
    controller = MemoryGenerationTaskController(
        bus=bus,
        request_preparer=MemoryGenerationRequestPreparer(
            bus=bus,
            transcript_config=GenerationTranscriptConfig(),
            settle_reads_toc=False,
            settlement_folds=True,
        ),
    )
    generation = MemoryGenerationFamiliar(
        generation_engine=MemoryGenerationEngine(
            mid_term=mid_term,
            extractor=_Extractor(),
            deduplicator=MemoryDeduplicator(DeduplicatorConfig()),
        ),
        memory_library=library,
        artifact_engine=ArtifactEngine.from_store(artifacts, ArtifactConfig(enabled=True)),
    )
    bus.register(PatchouliLocalRoutes.GENERATION_SUBMIT_SETTLEMENT, coordinator.submit_settlement)
    bus.register(PatchouliLocalRoutes.MEMORY_TASK_SUBMIT_GENERATION, controller.submit_generation)
    bus.register(PatchouliLocalRoutes.GENERATION_EXECUTE_SPEC, generation.execute)
    register_topic_routes(bus, store, engine=perception_engine)
    clock = _Clock()
    perception = PerceptionFamiliar(
        engine=perception_engine,
        topic_writer=None,
        store=store,
        working_set=TopicWorkingSet(clock=clock),
        bus=bus,
        config=MemoryPerceptionConfig(settle_after_seconds=5),
    )
    await controller.start()
    try:
        topic_id = await perception.receive_interaction(
            make_interaction_payload("question", "answer"),
            belong_to=belong_to,
            from_actor=from_actor,
            interaction_id="idle-interaction",
        )
        clock.value = 6
        assert await perception.scan_topics_once() == [topic_id]
        (task,) = await controller.list_tasks()
        completed = await controller.wait_task(task.task_id, timeout=2)

        assert completed.status == MemoryGenerationTaskStatus.COMPLETED
        assert completed.from_actor == system_actor_for_workspace(belong_to)
        assert completed.belong_to == belong_to
        stored_private = await mid_term.get(belong_to, private.id, from_actor=from_actor)
        assert stored_private.payload.content == "old private content"
        assert stored_private.meta.version == 1
        assert stored_private.meta.access_policy.visibility == MemoryVisibility.PRIVATE
        (public,), _ = await mid_term.scroll(
            belong_to, from_actor=system_actor_for_workspace(belong_to)
        )
        assert public.id != private.id
        assert public.index.alias == completed.canonical_alias
        assert public.payload.content == "new content"
        assert public.meta.access_policy == MemoryAccessPolicy.public()
        assert public.meta.provenance.source_agent_id == SYSTEM_AGENT_ID
        assert public.meta.provenance.contributing_agent_ids == ("agent-1",)
        assert len(await artifacts.list_by_memory(belong_to, str(public.id))) == 2
    finally:
        await controller.stop()
