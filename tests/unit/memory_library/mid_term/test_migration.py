"""旧存储到记录系统的一次性迁移：导入、去重、fail closed 与幂等。

记录系统使用真实的 SQLite 实现；旧 Qdrant 集合与向量索引是替身，旧冷归档按旧适配器的目录
布局写在临时目录。
"""

from __future__ import annotations

import gzip
import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from hivememory.core.errors import MemoryAliasConflictError, StorageOfflineError, StorageReadError
from hivememory.core.models import (
    IndexLayer,
    MemoryAtom,
    MemoryType,
    PayloadLayer,
    WorkspaceMemoryKey,
)
from hivememory.memory_library import IndexSignature, MidTermMemoryStore, SQLiteMemoryRecordStore
from hivememory.memory_library.mid_term.migration import LegacyMemorySource, migrate_legacy_memories
from hivememory.utils.time import utc_now
from tests.helpers.memory import make_memory_metadata
from tests.helpers.memory_store import InMemoryVectorIndex
from tests.helpers.workspace import make_identity_scope


class _LegacyQdrant:
    """旧集合的替身：按页交出点上的完整 payload。"""

    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self.payloads = payloads

    async def ensure_ready(self) -> None:
        return None

    async def scroll_payloads(self, *, fields, limit, offset=None):
        start = int(offset or 0)
        page = self.payloads[start : start + limit]
        following = start + limit
        return page, str(following) if following < len(self.payloads) else None


def _memory(alias: str | None = None, *, version: int = 1) -> MemoryAtom:
    return MemoryAtom(
        meta=make_memory_metadata(source_agent_id="writer", user_id="u1", version=version),
        index=IndexLayer(
            title="Legacy",
            summary="Legacy memory written by the old storage",
            tags=["t"],
            memory_type=MemoryType.FACT,
            alias=alias,
        ),
        payload=PayloadLayer(content="content"),
    )


def _key(memory: MemoryAtom) -> WorkspaceMemoryKey:
    return WorkspaceMemoryKey(workspace_identity=memory.workspace_identity, memory_id=memory.id)


def _legacy_point(memory: MemoryAtom) -> dict[str, Any]:
    """旧版本写进 Qdrant 的 payload：完整原子、平铺的归属投影与已删除的关系层。"""
    payload = memory.model_dump(mode="json")
    workspace = memory.workspace_identity
    payload["meta"].update(
        owner_user_id=workspace.owner_user_id,
        workspace_key=workspace.workspace_key,
        workspace_id=workspace.workspace_id,
    )
    payload["relations"] = {"relates_to": [], "supersedes": [], "depends_on": []}
    return payload


def _write_archive(archive_dir: Path, *memories: MemoryAtom) -> None:
    """按旧冷归档适配器的布局写下归档文件与索引。"""
    index = {}
    for memory in memories:
        path = archive_dir / "ws" / f"{memory.id}.json.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8") as file:
            json.dump(memory.model_dump(mode="json"), file)
        index[f"key-{memory.id}"] = {
            "memory_id": str(memory.id),
            "original_vitality": 1.0,
            "archived_at": utc_now().isoformat(),
            "storage_path": str(path),
            "compressed_size_bytes": None,
        }
    (archive_dir / "archive_index.json").write_text(json.dumps(index), encoding="utf-8")


@pytest_asyncio.fixture
async def records(tmp_path):
    store = SQLiteMemoryRecordStore(tmp_path / "memory.db")
    await store.initialize()
    yield store
    await store.close()


@pytest.mark.asyncio
async def test_open_migrates_legacy_memories_before_checking_the_index_model(tmp_path):
    """迁移先登记存量向量的模型，避免首次开库误删仍保存完整记忆的集合。"""
    scope = make_identity_scope(user_id="u1", agent_id="reader")
    legacy = _memory()
    index = InMemoryVectorIndex(model_id="Xenova/bge-m3")
    index.points[_key(legacy)] = (legacy, IndexSignature(vector_input_hash="", projection_hash=""))
    store = MidTermMemoryStore(
        SQLiteMemoryRecordStore(tmp_path / "memory.db"),
        index,
        legacy_source=LegacyMemorySource(
            _LegacyQdrant([_legacy_point(legacy)]), tmp_path / "archived"
        ),
    )
    await store.open()
    try:
        hits = await store.search(
            scope.workspace_identity, "query", 5, from_actor=scope.actor_identity
        )
        assert index.recreated == 0
        assert index.vector_writes == 0
        assert [hit["memory"].id for hit in hits] == [legacy.id]
    finally:
        await store.close()

    # 重开时即使发现索引已空，也只标记需要重建，全量对账留给后台。
    index.points.clear()
    await store.open()
    try:
        assert (await store.get_by_key(_key(legacy))).id == legacy.id
        assert index.points == {}
        with pytest.raises(StorageOfflineError) as error:
            await store.search(
                scope.workspace_identity, "query", 5, from_actor=scope.actor_identity
            )
        assert error.value.details["reason"] == "vector_index_rebuilding"
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_failed_index_check_closes_records_and_preserves_error_on_cleanup_failure(
    tmp_path, monkeypatch
):
    records = SQLiteMemoryRecordStore(tmp_path / "memory.db")
    index = InMemoryVectorIndex()
    failure = StorageOfflineError(details={"operation": "count"})
    index.fail_with = failure
    source = _LegacyQdrant([])
    store = MidTermMemoryStore(
        records, index, legacy_source=LegacyMemorySource(source, tmp_path / "archived")
    )
    close = records.close

    async def failing_close():
        await close()
        raise OSError("close failed")

    with monkeypatch.context() as patch:
        patch.setattr(records, "close", failing_close)
        with pytest.raises(StorageOfflineError) as error:
            await store.open()
    assert error.value is failure
    assert not (await records.check_health()).healthy

    # 迁移已提交，重开不得再把投影当作完整的旧记忆解码。
    source.payloads = [{"projection": True}]
    index.fail_with = None
    await store.open()
    try:
        assert (await records.check_health()).healthy
        assert await store.list_all_for_maintenance() == []
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_legacy_memories_are_imported_once_and_points_keep_their_vectors(tmp_path, records):
    """活跃与休眠的存量记忆迁入记录系统，存量点只改写投影，旧归档原样保留，再次启动跳过。"""
    active, dormant = _memory("fact_active"), _memory("fact_dormant")
    archive_dir = tmp_path / "archived"
    _write_archive(archive_dir, dormant)
    index = InMemoryVectorIndex()

    await migrate_legacy_memories(
        records, _LegacyQdrant([_legacy_point(active)]), index, archive_dir
    )
    await migrate_legacy_memories(records, _LegacyQdrant([]), index, archive_dir)

    assert (await records.get_active(_key(active))).id == active.id
    assert await records.is_dormant(_key(dormant)) is True
    assert set(index.points) == {_key(active)}
    assert index.vector_writes == 0
    assert await records.get_meta("vector_index_model") == "Xenova/bge-m3"
    assert json.loads(await records.get_meta("legacy_migration_done"))["dormant"] == 1
    assert (archive_dir / "archive_index.json").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("archived_version", "kept_dormant"),
    [(2, True), (1, False)],
)
async def test_memory_in_both_stores_keeps_the_newer_copy(
    tmp_path, records, archived_version, kept_dormant
):
    """同一记忆同时在旧集合与旧归档中时保留版本更高的一份；相同时保留活跃的一份。"""
    live = _memory("fact_dup")
    archived = live.model_copy(deep=True)
    archived.meta.version = archived_version
    archived.meta.updated_at = live.meta.updated_at + timedelta(seconds=archived_version - 1)
    archive_dir = tmp_path / "archived"
    _write_archive(archive_dir, archived)

    await migrate_legacy_memories(
        records, _LegacyQdrant([_legacy_point(live)]), InMemoryVectorIndex(), archive_dir
    )

    assert await records.is_dormant(_key(live)) is kept_dormant


@pytest.mark.asyncio
async def test_undecodable_legacy_point_aborts_without_importing(tmp_path, records):
    """读不回的存量记录让迁移失败、拒绝启动，记录系统不留下任何导入。"""
    broken = _legacy_point(_memory())
    broken["schema_version"] = 2

    with pytest.raises(StorageReadError) as exc_info:
        await migrate_legacy_memories(
            records,
            _LegacyQdrant([_legacy_point(_memory()), broken]),
            InMemoryVectorIndex(),
            tmp_path / "archived",
        )

    assert exc_info.value.details["reason"] == "undecodable"
    assert await records.has_active() is False
    assert await records.get_meta("legacy_migration_done") is None


@pytest.mark.asyncio
async def test_duplicate_active_alias_aborts_without_importing(tmp_path, records):
    """同一 Workspace 两条活跃存量记忆占用同一 alias 时迁移失败，指出冲突的两条。"""
    first, second = _memory("fact_same"), _memory("fact_same")

    with pytest.raises(MemoryAliasConflictError) as exc_info:
        await migrate_legacy_memories(
            records,
            _LegacyQdrant([_legacy_point(first), _legacy_point(second)]),
            InMemoryVectorIndex(),
            tmp_path / "archived",
        )

    assert {
        exc_info.value.details["memory_id"],
        exc_info.value.details["conflicting_memory_id"],
    } == {
        str(first.id),
        str(second.id),
    }
    assert await records.get_meta("legacy_migration_done") is None


@pytest.mark.asyncio
async def test_fresh_install_records_the_current_model(tmp_path, records):
    """没有存量数据时只写下迁移标记与当前嵌入模型。"""
    index = InMemoryVectorIndex(model_id="current-model")

    await migrate_legacy_memories(records, _LegacyQdrant([]), index, tmp_path / "archived")

    assert json.loads(await records.get_meta("legacy_migration_done"))["source"] == "fresh"
    assert await records.get_meta("vector_index_model") == "current-model"
