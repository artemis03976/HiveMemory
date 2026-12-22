"""书库按需装配、开闭与健康报告。"""

from unittest.mock import AsyncMock, Mock

import pytest

from hivememory.config.patchouli import ArtifactConfig
from hivememory.core.errors import StorageOfflineError
from hivememory.core.models import AgentProfile
from hivememory.infrastructure.storage import QdrantMemoryStore
from hivememory.memory_library import (
    MemoryLibrary,
    MidTermMemoryStore,
    SQLiteMemoryRecordStore,
    StorageHealthComponent,
    build_memory_library,
)
from hivememory.memory_library.mid_term import MemoryChangePublisherPort
from tests.helpers.memory_store import InMemoryVectorIndex, open_mid_term


@pytest.fixture
def without_mid_term(tmp_path, monkeypatch):
    """在默认路径放入不可解码的旧数据，任何中期初始化都会失败。"""
    monkeypatch.chdir(tmp_path)
    database = tmp_path / ".hivememory" / "memory.db"
    archive = tmp_path / "data" / "archived" / "archive_index.json"
    database.parent.mkdir()
    archive.parent.mkdir(parents=True)
    database.write_bytes(b"old database")
    archive.write_bytes(b"old archive")

    def unexpected_client(*args, **kwargs):
        pytest.fail("未装配中期记忆时不应创建 Qdrant 客户端")

    monkeypatch.setattr(
        "hivememory.infrastructure.storage.vector_store.create_async_qdrant_client",
        unexpected_client,
    )
    yield
    assert database.read_bytes() == b"old database"
    assert archive.read_bytes() == b"old archive"
    assert list(database.parent.iterdir()) == [database]
    assert list(archive.parent.iterdir()) == [archive]


@pytest.mark.asyncio
async def test_empty_library_opens_without_storage(without_mid_term, tmp_path):
    library = build_memory_library()
    await library.open()
    report = await library.check_storage_health()
    await library.close()

    assert report.healthy and report.components == ()
    assert library.agent_profiles is None
    assert {path.name for path in tmp_path.iterdir()} == {".hivememory", "data"}


@pytest.mark.asyncio
async def test_profile_only_library_reads_saved_profile_after_reopening(without_mid_term, tmp_path):
    directory = tmp_path / "agents"
    profile = AgentProfile(agent_id="writer", title="作者", persona="写作")
    library = build_memory_library(agent_profiles_dir=directory)
    await library.open()
    report = await library.check_storage_health()
    assert report.healthy and report.components == ()
    assert not directory.exists()
    library.agent_profiles.save(profile)
    await library.close()

    saved = directory / "writer.md"
    content = saved.read_bytes()
    reopened = build_memory_library(agent_profiles_dir=directory)
    await reopened.open()
    assert reopened.agent_profiles.get("writer").profile == profile
    await reopened.close()
    assert saved.read_bytes() == content
    assert list(directory.iterdir()) == [saved]


@pytest.mark.parametrize(
    "missing", ["record_store_path", "legacy_archive_dir", "qdrant_store", "change_publisher"]
)
def test_incomplete_mid_term_dependencies_fail_during_assembly(tmp_path, missing):
    dependencies = {
        "record_store_path": tmp_path / "memory.db",
        "legacy_archive_dir": tmp_path / "archived",
        "qdrant_store": Mock(spec=QdrantMemoryStore),
        "change_publisher": Mock(spec=MemoryChangePublisherPort),
    }
    del dependencies[missing]
    with pytest.raises(ValueError, match=missing):
        build_memory_library(**dependencies)
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_mid_term_waits_for_shared_qdrant_before_opening_records(tmp_path):
    database = tmp_path / "memory.db"
    qdrant = Mock(spec=QdrantMemoryStore)
    qdrant.client = AsyncMock()
    qdrant.embedding_model_id = "current-model"
    qdrant.ensure_ready.side_effect = StorageOfflineError(details={"operation": "test"})
    qdrant.scroll_payloads.return_value = ([], None)
    qdrant.count_points.return_value = 0
    library = build_memory_library(
        record_store_path=database,
        legacy_archive_dir=tmp_path / "archived",
        qdrant_store=qdrant,
        change_publisher=Mock(spec=MemoryChangePublisherPort),
        artifact_config=ArtifactConfig(root_dir=str(tmp_path / "artifacts")),
    )
    assert not list(tmp_path.iterdir())
    with pytest.raises(StorageOfflineError):
        await library.open()
    assert not database.exists()

    qdrant.ensure_ready.side_effect = None
    await library.open()
    try:
        report = await library.check_storage_health()
        assert report.healthy
        assert [component.name for component in report.components] == [
            "record_store",
            "vector_index",
            "artifact",
        ]
        assert report.components[-1].detail is None
    finally:
        await library.close()
    qdrant.client.close.assert_not_awaited()


@pytest.mark.asyncio
async def test_check_storage_health_fails_when_vector_index_is_offline(tmp_path):
    """向量索引是必需组件，离线时整体不健康。"""
    async with open_mid_term(tmp_path) as stack:
        stack.index.fail_with = StorageOfflineError(details={"operation": "test"})
        report = await MemoryLibrary(mid_term=stack.store).check_storage_health()

    assert report.healthy is False
    assert [c.name for c in report.components if not c.healthy] == ["vector_index"]


@pytest.mark.asyncio
async def test_library_opens_and_closes_an_injected_mid_term_store(tmp_path):
    records = SQLiteMemoryRecordStore(tmp_path / "memory.db")
    library = MemoryLibrary(mid_term=MidTermMemoryStore(records, InMemoryVectorIndex()))
    await library.open()
    assert (await library.check_storage_health()).healthy
    await library.close()
    report = await library.check_storage_health()

    assert report.healthy is False
    assert [c.name for c in report.components if not c.healthy] == ["record_store"]


@pytest.mark.asyncio
async def test_check_storage_health_ignores_optional_artifact_failure(tmp_path):
    blocked = tmp_path / "artifacts"
    blocked.write_text("occupied", encoding="utf-8")
    library = build_memory_library(artifact_config=ArtifactConfig(root_dir=str(blocked)))
    report = await library.check_storage_health()

    assert report.healthy is True
    (artifact,) = report.components
    assert artifact.name == "artifact" and not artifact.healthy and not artifact.required


@pytest.mark.asyncio
async def test_check_storage_health_marks_missing_artifact_store_disabled(tmp_path):
    async with open_mid_term(tmp_path) as stack:
        report = await MemoryLibrary(mid_term=stack.store).check_storage_health()

    assert report.healthy is True
    assert report.components[-1] == StorageHealthComponent(
        name="artifact",
        healthy=True,
        required=False,
        detail="disabled",
    )
