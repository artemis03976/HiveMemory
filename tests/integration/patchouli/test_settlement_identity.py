"""话题沉淀的发起者与生成查重可见性跨组件回归。"""

import pytest

from hivememory.config.patchouli import (
    ArtifactConfig,
    DeduplicatorConfig,
    GenerationTranscriptConfig,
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
from hivememory.engines.perception.models import TopicSettleMaterial, TriggerReason
from hivememory.memory_library.agent_profiles import AgentProfileStore
from hivememory.memory_library.artifacts.filesystem import FilesystemArtifactStorageAdapter
from hivememory.memory_library.artifacts.store import ArtifactStore
from hivememory.memory_library.library import MemoryLibrary
from hivememory.memory_library.mid_term.sqlite_record_store import SQLiteMemoryRecordStore
from hivememory.memory_library.mid_term.store import MidTermMemoryStore
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.contracts.memory_tasks import MemoryGenerationTaskStatus
from hivememory.patchouli.control.memory_generation.controller import MemoryGenerationTaskController
from hivememory.patchouli.control.memory_generation.coordinator import MemoryGenerationCoordinator
from hivememory.patchouli.control.memory_generation.request_preparer import (
    MemoryGenerationRequestPreparer,
)
from hivememory.patchouli.runtime.bus import PatchouliBus
from hivememory.patchouli.services.memory_generation import MemoryGenerationFamiliar
from tests.helpers.generation_bus import register_topic_routes
from tests.helpers.memory import make_memory_metadata
from tests.helpers.memory_store import InMemoryVectorIndex, open_mid_term
from tests.helpers.sessions import make_logical_block, make_topic_data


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


@pytest.mark.asyncio
@pytest.mark.parametrize("active_write", [False, True], ids=["settle", "write"])
async def test_settle_skips_restricted_dedup_but_write_keeps_actor_visibility(
    active_write: bool, tmp_path
) -> None:
    """同一受限内容对 SETTLE 不可见，WRITE 仍以提交者可见性命中并 TOUCH。

    向量索引替身不按读取策略预过滤、把受限记忆当作候选交出，中期存储取回后必须重验可见性。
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
    request = GenerationRequest(
        context=GenerationContext(
            turns=[GenerationTurn(turn_id="turn-1", user_message="question", identity=from_actor)]
        ),
        write_focus=WriteFocus(content="new content") if active_write else None,
    )
    async with open_mid_term(tmp_path) as stack:
        await stack.store.upsert(existing)
        engine = MemoryGenerationEngine(
            mid_term=stack.store,
            extractor=_Extractor(),
            deduplicator=MemoryDeduplicator(DeduplicatorConfig()),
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


@pytest.mark.asyncio
async def test_settlement_persists_public_memory_without_merging_similar_private(
    tmp_path,
) -> None:
    """话题交出沉淀材料之后的完整生成链必须新建 PUBLIC，既有高相似 PRIVATE 内容保持不变。"""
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
    records = SQLiteMemoryRecordStore(tmp_path / "memory.db")
    await records.initialize()
    mid_term = MidTermMemoryStore(records, InMemoryVectorIndex())
    await mid_term.upsert(private)
    topic = make_topic_data(
        workspace_identity=belong_to,
        topic_id="idle-topic",
        turns=(make_logical_block("question", "answer", identity=from_actor),),
    )
    artifacts = ArtifactStore(
        FilesystemArtifactStorageAdapter(root_dir=str(tmp_path / "artifacts"))
    )
    library = MemoryLibrary(
        agent_profiles=AgentProfileStore(tmp_path / "agent_profiles"),
        mid_term=mid_term,
        artifact_store=artifacts,
    )
    bus = PatchouliBus()
    # 一次性生成、提取器开着，准备请求的组件请求折叠；话题一侧是表替身，不折叠。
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
    register_topic_routes(bus, {topic.topic_id: topic})
    await controller.start()
    try:
        material = TopicSettleMaterial.from_topic_data(
            topic,
            belong_to=belong_to,
            reason=TriggerReason.IDLE_TIMEOUT,
            retires_topic=False,
            settled_until=0,
        )
        assert material is not None
        await coordinator.submit_settlement(material)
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
        await records.close()
