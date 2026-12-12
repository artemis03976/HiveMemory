"""MemoryLibrary 的开馆顺序与存储健康报告聚合。

归档、复活与删除由 MemoryLibrary 直接委托中期存储，行为在中期存储与记录系统的测试中守护。
"""

from unittest.mock import AsyncMock, Mock

import pytest

from hivememory.core.errors import StorageOfflineError
from hivememory.core.models import (
    IndexLayer,
    MemoryAtom,
    MemoryType,
    PayloadLayer,
    WorkspaceMemoryKey,
)
from hivememory.memory_library import (
    ArtifactStore,
    IndexSignature,
    LibraryStorage,
    MemoryLibrary,
    MidTermMemoryStore,
    ShortTermMemoryStore,
    SQLiteMemoryRecordStore,
    StorageHealthComponent,
)
from tests.helpers.memory import make_memory_metadata
from tests.helpers.memory_store import InMemoryVectorIndex, open_mid_term
from tests.helpers.workspace import make_identity_scope


def _library(mid_term, *, artifact_store=None) -> MemoryLibrary:
    short_term = Mock(spec=ShortTermMemoryStore)
    short_term.check_health = AsyncMock(return_value=StorageHealthComponent("short_term", True))
    return MemoryLibrary(
        agent_profiles=Mock(),
        short_term=short_term,
        mid_term=mid_term,
        artifact_store=artifact_store,
    )


@pytest.mark.asyncio
async def test_check_storage_health_reports_record_store_and_vector_index(tmp_path):
    """报告依次列出短期存储、记录系统、向量索引与 Artifact 仓库。"""
    artifact_store = Mock(spec=ArtifactStore)
    artifact_store.check_health = AsyncMock(
        return_value=StorageHealthComponent("artifact", True, required=False)
    )
    async with open_mid_term(tmp_path) as stack:
        report = await _library(stack.store, artifact_store=artifact_store).check_storage_health()

    assert report.healthy is True
    assert [component.name for component in report.components] == [
        "short_term",
        "record_store",
        "vector_index",
        "artifact",
    ]


@pytest.mark.asyncio
async def test_check_storage_health_fails_when_vector_index_is_offline(tmp_path):
    """向量索引是必需组件：它离线时整体不健康。"""
    async with open_mid_term(tmp_path) as stack:
        stack.index.fail_with = StorageOfflineError(details={"operation": "test"})
        report = await _library(stack.store).check_storage_health()

    assert report.healthy is False
    assert [c.name for c in report.components if not c.healthy] == ["vector_index"]


@pytest.mark.asyncio
async def test_check_storage_health_fails_when_record_store_is_closed(tmp_path):
    """记录系统不可用时整体不健康。"""
    async with open_mid_term(tmp_path) as stack:
        await stack.records.close()
        report = await _library(stack.store).check_storage_health()

    assert report.healthy is False
    assert [c.name for c in report.components if not c.healthy] == ["record_store"]


@pytest.mark.asyncio
async def test_check_storage_health_ignores_optional_artifact_failure(tmp_path):
    artifact_store = Mock(spec=ArtifactStore)
    artifact_store.check_health = AsyncMock(
        return_value=StorageHealthComponent(
            "artifact", False, required=False, detail="artifact store down"
        )
    )
    async with open_mid_term(tmp_path) as stack:
        report = await _library(stack.store, artifact_store=artifact_store).check_storage_health()

    assert report.healthy is True
    assert report.components[-1].healthy is False


@pytest.mark.asyncio
async def test_check_storage_health_marks_missing_artifact_store_disabled(tmp_path):
    async with open_mid_term(tmp_path) as stack:
        report = await _library(stack.store).check_storage_health()

    assert report.healthy is True
    assert report.components[-1] == StorageHealthComponent(
        name="artifact",
        healthy=True,
        required=False,
        detail="disabled",
    )


class _LegacyQdrant:
    """旧集合所在 Qdrant 的替身：就绪即返回，一页交出全部存量点的完整 payload。"""

    def __init__(self, payloads: list[dict]) -> None:
        self.payloads = payloads

    async def ensure_ready(self) -> None:
        return None

    async def scroll_payloads(self, *, fields, limit, offset=None):
        return self.payloads, None


def _legacy_point(memory: MemoryAtom) -> dict:
    """旧版本写进 Qdrant 的 payload：完整原子加平铺的归属投影。"""
    payload = memory.model_dump(mode="json")
    workspace = memory.workspace_identity
    payload["meta"].update(
        owner_user_id=workspace.owner_user_id,
        workspace_key=workspace.workspace_key,
        workspace_id=workspace.workspace_id,
    )
    return payload


@pytest.mark.asyncio
async def test_open_migrates_legacy_memories_before_checking_the_index_model(tmp_path):
    """第一次开馆先迁入存量再检查索引模型：存量向量所在的集合原样保留，迁入的记忆可读可检索。

    捕获先检查模型的缺陷：那时还没有登记模型，集合会被当成别的模型建的而删掉重建。
    """
    scope = make_identity_scope(user_id="u1", agent_id="reader")
    legacy = MemoryAtom(
        meta=make_memory_metadata(source_agent_id="writer", user_id="u1"),
        index=IndexLayer(title="Legacy", summary="Legacy memory", memory_type=MemoryType.FACT),
        payload=PayloadLayer(content="content"),
    )
    key = WorkspaceMemoryKey(workspace_identity=legacy.workspace_identity, memory_id=legacy.id)
    records = SQLiteMemoryRecordStore(tmp_path / "memory.db")
    index = InMemoryVectorIndex(model_id="Xenova/bge-m3")
    index.points[key] = (legacy, IndexSignature(vector_input_hash="", projection_hash=""))
    library = MemoryLibrary(
        short_term=Mock(),
        mid_term=MidTermMemoryStore(records, index),
        agent_profiles=Mock(),
        storage=LibraryStorage(
            qdrant_store=_LegacyQdrant([_legacy_point(legacy)]),
            record_store=records,
            vector_index=index,
            legacy_archive_dir=tmp_path / "archived",
        ),
    )
    try:
        await library.open()

        hits = await library.mid_term.search(
            scope.workspace_identity, "query", 5, from_actor=scope.actor_identity
        )
        assert index.recreated == 0
        assert [hit["memory"].id for hit in hits] == [legacy.id]
    finally:
        await library.close()
