"""外部创建撞名时在写版本 Artifact 之前失败的集成测试。

真实协作边界：``MemoryGenerationFamiliar``、``ArtifactEngine``（临时目录）与中期存储（真实记录
系统，向量索引是内存替身）。alias 唯一性本身由中期存储与记录系统的单元测试守护。
"""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

import pytest
import pytest_asyncio

from hivememory.core.errors import MemoryAliasConflictError
from hivememory.core.models import (
    ActorIdentity,
    IndexLayer,
    MemoryAtom,
    MemoryType,
    PayloadLayer,
)
from hivememory.engines.artifacts import ArtifactEngine
from hivememory.memory_library.artifacts.filesystem import (
    FilesystemArtifactStorageAdapter,
)
from hivememory.memory_library.artifacts.store import ArtifactStore
from hivememory.patchouli.services.memory_generation import MemoryGenerationFamiliar
from tests.helpers.memory import make_memory_metadata
from tests.helpers.memory_store import open_mid_term
from tests.helpers.workspace import make_identity_scope

FIXED_NOW = datetime(2026, 9, 25, 12, 0, 0, tzinfo=UTC)


@pytest_asyncio.fixture
async def mid_term(tmp_path):
    async with open_mid_term(tmp_path) as stack:
        yield stack.store


def _scope(workspace_id: str = "main_workspace", *, agent_id: str = "agent-a"):
    return make_identity_scope(
        actor_identity=ActorIdentity(user_id="u1", agent_id=agent_id, team_id="team-a"),
        workspace_id=workspace_id,
    )


def _memory(scope, *, alias: str, content: str = "content") -> MemoryAtom:
    return MemoryAtom(
        id=uuid4(),
        meta=make_memory_metadata(
            user_id=scope.actor_identity.user_id,
            source_agent_id=scope.actor_identity.agent_id,
            team_id=scope.actor_identity.team_id,
            workspace_id=scope.workspace_identity.workspace_id,
        ),
        index=IndexLayer(
            title="Alias uniqueness memory",
            summary="Memory used to verify workspace-scoped alias uniqueness.",
            memory_type=MemoryType.FACT,
            alias=alias,
        ),
        payload=PayloadLayer(content=content),
    )


class _UnusedGenerationEngine:
    """外部创建/编辑路径不调用生成引擎。"""

    async def process(self, *args, **kwargs):  # pragma: no cover - 不应被调用
        raise AssertionError("external create/update must not run generation")


def _familiar(store, artifact_store) -> MemoryGenerationFamiliar:
    return MemoryGenerationFamiliar(
        generation_engine=_UnusedGenerationEngine(),
        memory_library=type("Library", (), {"mid_term": store})(),
        artifact_engine=ArtifactEngine.from_store(store=artifact_store),
        now=lambda: FIXED_NOW,
    )


def _artifact_store(tmp_path) -> ArtifactStore:
    return ArtifactStore(FilesystemArtifactStorageAdapter(root_dir=str(tmp_path / "artifacts")))


@pytest.mark.asyncio
async def test_external_create_conflict_fails_before_version_artifact(mid_term, tmp_path):
    """外部创建撞名在写版本 Artifact 前失败：不留下孤立历史记录。

    捕获只依赖 upsert 兜底、冲突前已写入版本记录的缺陷。
    """
    store = mid_term
    scope = _scope()
    artifact_store = _artifact_store(tmp_path)
    familiar = _familiar(store, artifact_store)
    original = _memory(scope, alias="fact_manual")
    await store.upsert(original)

    with pytest.raises(MemoryAliasConflictError):
        await familiar.create_external_memory(
            scope.workspace_identity,
            from_actor=scope.actor_identity,
            memory_type=MemoryType.FACT,
            title="Duplicate",
            content="content",
            alias="fact_manual",
        )

    # 既有记忆直接写入中期库、不产生 artifact：目录为空说明冲突的创建没有留下版本记录。
    assert not any((tmp_path / "artifacts").rglob("*.json"))
    assert await store.list_alias_holders(scope.workspace_identity, "fact_manual") == [original.id]
