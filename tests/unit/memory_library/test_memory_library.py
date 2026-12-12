"""MemoryLibrary 的存储健康报告聚合。

归档、复活与删除由 MemoryLibrary 直接委托中期存储，行为在中期存储与记录系统的测试中守护。
"""

from unittest.mock import AsyncMock, Mock

import pytest

from hivememory.core.errors import StorageOfflineError
from hivememory.memory_library import (
    ArtifactStore,
    MemoryLibrary,
    ShortTermMemoryStore,
    StorageHealthComponent,
)
from tests.helpers.memory_store import open_mid_term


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
