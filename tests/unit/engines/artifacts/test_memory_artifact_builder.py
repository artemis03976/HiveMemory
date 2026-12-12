"""Memory Artifact Builder 的 Workspace 归属、provenance 与完整快照行为测试。"""

from datetime import UTC, datetime
from uuid import uuid4

import pytest

from hivememory.core.constants import SYSTEM_AGENT_ID
from hivememory.core.errors import WorkspaceMismatchError
from hivememory.core.models import (
    IndexLayer,
    MemoryAtom,
    MemoryType,
    PayloadLayer,
)
from hivememory.core.models.artifact import (
    ArtifactType,
    CitedSegment,
    InteractionArtifact,
    MemoryVersionArtifact,
    snapshot_memory_atom,
)
from hivememory.engines.artifacts.memory import MemoryArtifactBuilder, MemoryCreationBundle
from hivememory.engines.generation.models import GenerationContext
from hivememory.memory_library.artifacts.filesystem import (
    FilesystemArtifactStorageAdapter,
)
from hivememory.memory_library.artifacts.store import ArtifactStore
from tests.helpers.memory import make_memory_metadata
from tests.helpers.workspace import make_identity_scope


@pytest.fixture
def identity_scope():
    return make_identity_scope(
        user_id="u1",
        agent_id="source-agent",
        workspace_id="main_workspace",
    )


@pytest.fixture
def store(tmp_path):
    return ArtifactStore(FilesystemArtifactStorageAdapter(root_dir=str(tmp_path)))


def _make_atom(
    identity_scope,
    *,
    memory_id=None,
    source_agent_id="source-agent",
    contributing_agent_ids=("contrib-agent",),
) -> MemoryAtom:
    return MemoryAtom(
        id=memory_id or uuid4(),
        meta=make_memory_metadata(
            source_agent_id=source_agent_id,
            user_id=identity_scope.workspace_identity.owner_user_id,
            workspace_id=identity_scope.workspace_identity.workspace_id,
            contributing_agent_ids=contributing_agent_ids,
        ),
        index=IndexLayer(
            title="Test Title",
            summary="A test memory summary with enough detail",
            tags=["tag1", "tag2"],
            memory_type=MemoryType.FACT,
            alias="my-alias",
        ),
        payload=PayloadLayer(content="Initial content"),
    )


@pytest.mark.asyncio
async def test_build_for_create_persists_scoped_artifacts_and_links_initial_version(
    store,
    identity_scope,
):
    atom = _make_atom(identity_scope)
    builder = MemoryArtifactBuilder(store)

    bundle = await builder.build_for_create(
        memory=atom,
        context=GenerationContext(),
        source_intent="WRITE",
        source_artifact_refs=[],
    )

    assert isinstance(bundle, MemoryCreationBundle)
    version = await store.get(identity_scope.workspace_identity, bundle.initial_version_ref)
    creation = await store.get(identity_scope.workspace_identity, bundle.creation_ref)
    assert version["artifact_type"] == ArtifactType.MEMORY_VERSION.value
    assert creation["artifact_type"] == ArtifactType.MEMORY_CREATION.value
    assert version["schema_version"] == "2"
    assert creation["schema_version"] == "2"
    assert version["workspace_identity"] == identity_scope.workspace_identity.model_dump()
    assert creation["initial_version_ref"]["artifact_id"] == bundle.initial_version_ref.artifact_id
    assert version["provenance"]["source_agent_id"] == "source-agent"
    assert creation["provenance"]["source_agent_id"] == "source-agent"
    assert version["provenance"]["contributing_agent_ids"] == ["contrib-agent"]
    assert creation["provenance"]["contributing_agent_ids"] == ["contrib-agent"]
    assert "owner_agent_id" not in version
    assert "owner_agent_id" not in creation
    # 快照是完整原子 canonical JSON，不再使用裁剪字段。
    assert version["snapshot_before"] is None
    assert version["snapshot_after"]["schema_version"] == "2.1"
    assert version["snapshot_after"]["payload"]["content"] == "Initial content"
    assert version["snapshot_after"]["index"]["alias"] == "my-alias"
    assert version["snapshot_after"]["index"]["title"] == "Test Title"
    assert set(version["snapshot_after"]["index"]["tags"]) == {"tag1", "tag2"}
    assert version["snapshot_after"]["index"]["memory_type"] == "FACT"
    assert version["version_number"] == 1
    assert creation["title"] == ""
    assert "alias" not in creation
    assert "tags" not in creation


@pytest.mark.asyncio
async def test_build_for_update_keeps_memory_provenance_and_scope(store, identity_scope):
    atom = _make_atom(identity_scope)
    atom.meta.version = 2
    snapshot_before = snapshot_memory_atom(atom)
    atom.meta.version = 3
    atom.payload.content = "Updated content"
    builder = MemoryArtifactBuilder(store)

    ref = await builder.build_for_update(
        memory_after=atom,
        snapshot_before=snapshot_before,
        update_source="MERGE",
        changelog="Updated reason",
    )

    data = await store.get(identity_scope.workspace_identity, ref)
    assert data["artifact_type"] == ArtifactType.MEMORY_VERSION.value
    assert data["version_number"] == 3
    assert data["update_source"] == "MERGE"
    assert data["workspace_identity"] == identity_scope.workspace_identity.model_dump()
    assert data["provenance"]["source_agent_id"] == atom.meta.provenance.source_agent_id
    assert data["provenance"]["contributing_agent_ids"] == list(
        atom.meta.provenance.contributing_agent_ids
    )
    assert data["snapshot_before"]["payload"]["content"] == "Initial content"
    assert data["snapshot_after"]["payload"]["content"] == "Updated content"
    assert "owner_agent_id" not in data


@pytest.mark.asyncio
async def test_version_record_keeps_cited_segments_and_older_records_read_without_them(
    store, identity_scope
):
    """版本记录保存这一版引用的段；没有这个字段的旧记录照常读取，读作空列表。"""
    cited = [CitedSegment(turn_id="turn-1", first_sequence=0, last_sequence=4)]

    bundle = await MemoryArtifactBuilder(store).build_for_create(
        memory=_make_atom(identity_scope),
        context=GenerationContext(),
        source_intent="SYSTEM",
        source_artifact_refs=[],
        cited_segments=cited,
    )

    stored = await store.get(identity_scope.workspace_identity, bundle.initial_version_ref)
    assert MemoryVersionArtifact.model_validate(stored).cited_segments == cited
    older = {key: value for key, value in stored.items() if key != "cited_segments"}
    assert MemoryVersionArtifact.model_validate(older).cited_segments == []


@pytest.mark.asyncio
async def test_build_for_create_allows_reserved_system_source_for_settlement(store, identity_scope):
    """SETTLE 没有具体 Agent 作为操作来源主体：artifact 允许记录保留 system 来源。"""
    atom = _make_atom(
        identity_scope,
        source_agent_id=SYSTEM_AGENT_ID,
        contributing_agent_ids=(),
    )
    builder = MemoryArtifactBuilder(store)

    bundle = await builder.build_for_create(
        memory=atom,
        context=GenerationContext(),
        source_intent="SYSTEM",
        source_artifact_refs=[],
    )

    version = await store.get(identity_scope.workspace_identity, bundle.initial_version_ref)
    creation = await store.get(identity_scope.workspace_identity, bundle.creation_ref)
    assert version["provenance"]["source_agent_id"] == SYSTEM_AGENT_ID
    assert creation["provenance"]["source_agent_id"] == SYSTEM_AGENT_ID
    assert version["provenance"]["contributing_agent_ids"] == []
    assert creation["provenance"]["contributing_agent_ids"] == []


@pytest.mark.asyncio
async def test_builder_rejects_source_ref_from_another_workspace(store, identity_scope):
    other = make_identity_scope(
        user_id="u1",
        agent_id="other-agent",
        workspace_id="isolation_workspace",
    )
    source = await store.put(
        InteractionArtifact(
            artifact_id="source-artifact",
            workspace_identity=other.workspace_identity,
            topic_id="other-topic",
            created_at=datetime(2026, 1, 1, tzinfo=UTC),
        )
    )
    atom = _make_atom(identity_scope)
    builder = MemoryArtifactBuilder(store)

    with pytest.raises(WorkspaceMismatchError, match="workspace.mismatch"):
        await builder.build_for_create(
            memory=atom,
            context=GenerationContext(),
            source_intent="WRITE",
            source_artifact_refs=[source],
        )

    assert await store.list_by_memory(identity_scope.workspace_identity, str(atom.id)) == []
