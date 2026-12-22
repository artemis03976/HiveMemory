"""
旧存储到记录系统的一次性迁移

旧版本以 Qdrant 点上的完整 payload 为活跃记忆的真相，以冷归档目录保存休眠记忆。新版本第一次
启动时把两处的记忆一次性导入记录系统：读不回的记录或同一 Workspace 内重复的活跃 alias 都让
迁移失败、拒绝启动，事务回滚，源数据不动。导入之后把存量点的 payload 改写为最小投影与签名，
向量原样保留（存量向量就是当前编译文本的向量，与迁移前的状态相同）；改写中途失败不影响已
提交的迁移，没有签名的点由之后的对账按规则重算向量。
"""

from __future__ import annotations

import gzip
import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from hivememory.core.errors import (
    MemoryAliasConflictError,
    StorageOfflineError,
    StorageReadError,
    StorageWriteError,
)
from hivememory.core.models import MemoryAtom, WorkspaceMemoryKey
from hivememory.engines.lifecycle.models import ArchiveRecord
from hivememory.engines.retrieval.memory_codec import MemoryDecodeError, decode_memory_payload
from hivememory.infrastructure.embedding.bge_m3 import BGE_M3_MODEL
from hivememory.infrastructure.storage import QdrantMemoryStore
from hivememory.memory_library.mid_term.ports import (
    VECTOR_INDEX_MODEL_KEY,
    MemoryRecordStoragePort,
    MemoryState,
    VectorIndexPort,
)
from hivememory.utils.time import utc_now

logger = logging.getLogger(__name__)

LEGACY_MIGRATION_DONE_KEY = "legacy_migration_done"
_SCROLL_PAGE_SIZE = 256

_LegacyRecord = tuple[MemoryAtom, MemoryState, datetime | None]


@dataclass(frozen=True)
class LegacyMemorySource:
    """旧版本的活跃与休眠记忆必须一起迁入，不能只给其中一个来源。"""

    qdrant_store: QdrantMemoryStore
    archive_dir: Path


async def migrate_legacy_memories(
    record_store: MemoryRecordStoragePort,
    qdrant_store: QdrantMemoryStore,
    vector_index: VectorIndexPort,
    archive_dir: Path,
) -> None:
    """记录系统没有迁移标记时，把旧 Qdrant 集合与旧冷归档中的记忆导入记录系统。"""
    if await record_store.get_meta(LEGACY_MIGRATION_DONE_KEY) is not None:
        return
    active = await _read_qdrant_memories(qdrant_store)
    dormant = _read_archived_memories(archive_dir)
    if not active and not dormant:
        await record_store.import_legacy(
            [],
            {
                LEGACY_MIGRATION_DONE_KEY: _marker("fresh", 0, 0),
                VECTOR_INDEX_MODEL_KEY: vector_index.model_id,
            },
        )
        return

    records = _resolve_duplicates(active, dormant)
    _require_unique_active_aliases(records)
    active_count = sum(1 for _, state, _ in records if state == "active")
    await record_store.import_legacy(
        records,
        {
            LEGACY_MIGRATION_DONE_KEY: _marker("legacy", active_count, len(records) - active_count),
            # 旧版本只用 BGE-M3 写向量，存量点上的向量都来自它。
            VECTOR_INDEX_MODEL_KEY: BGE_M3_MODEL,
        },
    )
    logger.info(
        "存量记忆已迁入记录系统: active=%d, dormant=%d, archive_dir=%s",
        active_count,
        len(records) - active_count,
        archive_dir,
    )
    await _rewrite_legacy_points(
        vector_index, [atom for atom, state, _ in records if state == "active"]
    )


async def _read_qdrant_memories(qdrant_store: QdrantMemoryStore) -> list[MemoryAtom]:
    memories: list[MemoryAtom] = []
    offset: str | None = None
    while True:
        payloads, offset = await qdrant_store.scroll_payloads(
            fields=True, limit=_SCROLL_PAGE_SIZE, offset=offset
        )
        memories.extend(_decode(payload, source="qdrant") for payload in payloads)
        if offset is None:
            return memories


def _read_archived_memories(archive_dir: Path) -> list[tuple[MemoryAtom, datetime]]:
    """按旧冷归档的索引读出全部归档记忆与归档时间；目录或索引不存在时没有归档。"""
    index_path = archive_dir / "archive_index.json"
    if not index_path.exists():
        return []
    index = json.loads(index_path.read_text(encoding="utf-8"))
    archived: list[tuple[MemoryAtom, datetime]] = []
    for entry in index.values():
        record = ArchiveRecord(**entry)
        # 索引中的路径与旧适配器写下时一致，相对路径按工作目录（数据根）解析。
        path = Path(record.storage_path)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as file:
            archived.append((_decode(json.load(file), source="archive"), record.archived_at))
    return archived


def _decode(payload: dict[str, Any], *, source: str) -> MemoryAtom:
    try:
        return decode_memory_payload(payload)
    except MemoryDecodeError as exc:
        raise StorageReadError(
            "存量记忆无法解码，迁移中止",
            details={
                "operation": "legacy_migration",
                "source": source,
                "memory_id": str(payload.get("id")),
                "reason": "undecodable",
            },
        ) from exc


def _resolve_duplicates(
    active: list[MemoryAtom], dormant: list[tuple[MemoryAtom, datetime]]
) -> list[_LegacyRecord]:
    """同一记忆同时在 Qdrant 与冷归档中（旧的非事务归档留下的中间态）时只留一份。

    保留版本更高、内容更新的一份；仍然相同时保留活跃的一份。
    """
    records: dict[WorkspaceMemoryKey, _LegacyRecord] = {
        _key_of(atom): (atom, "active", None) for atom in active
    }
    for atom, archived_at in dormant:
        key = _key_of(atom)
        existing = records.get(key)
        if existing is not None:
            current = existing[0]
            keep_dormant = (atom.meta.version, atom.meta.updated_at) > (
                current.meta.version,
                current.meta.updated_at,
            )
            logger.warning(
                "存量记忆同时在向量库与冷归档中，只保留一份: memory_id=%s, kept=%s",
                atom.id,
                "dormant" if keep_dormant else "active",
            )
            if not keep_dormant:
                continue
        records[key] = (atom, "dormant", archived_at)
    return list(records.values())


def _require_unique_active_aliases(records: list[_LegacyRecord]) -> None:
    holders: dict[tuple[str, str, str], list[MemoryAtom]] = defaultdict(list)
    for atom, state, _ in records:
        if state == "active" and atom.index.alias:
            workspace = atom.workspace_identity
            holders[(workspace.owner_user_id, workspace.workspace_id, atom.index.alias)].append(
                atom
            )
    for (_, workspace_id, alias), atoms in holders.items():
        if len(atoms) > 1:
            raise MemoryAliasConflictError(
                "存量记忆中同一 Workspace 有多条活跃记忆占用同一 alias，迁移中止",
                details={
                    "operation": "legacy_migration",
                    "workspace_id": workspace_id,
                    "alias": alias,
                    "memory_id": str(atoms[0].id),
                    "conflicting_memory_id": str(atoms[1].id),
                    "reason": "alias_occupied",
                },
            )


async def _rewrite_legacy_points(vector_index: VectorIndexPort, memories: list[MemoryAtom]) -> None:
    """把存量点的 payload 改写为最小投影与签名，不重算向量。"""
    for memory in memories:
        try:
            await vector_index.write_projection(memory, vector_index.signature(memory))
        except (StorageOfflineError, StorageReadError, StorageWriteError) as exc:
            logger.warning(
                "存量点的投影改写中止，剩余的点由对账处理: reason=legacy_point_rewrite_failed, "
                "memory_id=%s, error_code=%s",
                memory.id,
                exc.code,
                exc_info=True,
            )
            return


def _key_of(atom: MemoryAtom) -> WorkspaceMemoryKey:
    return WorkspaceMemoryKey(workspace_identity=atom.workspace_identity, memory_id=atom.id)


def _marker(source: str, active: int, dormant: int) -> str:
    return json.dumps(
        {
            "source": source,
            "migrated_at": utc_now().isoformat(),
            "active": active,
            "dormant": dormant,
        }
    )


__all__ = ["LEGACY_MIGRATION_DONE_KEY", "LegacyMemorySource", "migrate_legacy_memories"]
