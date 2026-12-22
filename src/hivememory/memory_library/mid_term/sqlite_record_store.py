"""
SQLiteMemoryRecordStore — MemoryRecordStoragePort 的 SQLite 实现

一个 SQLite 文件保存中期记忆的完整真相（规范化的 ``MemoryAtom`` JSON）、活跃/休眠状态与
显式删除记录。提取列由写入口从同一个原子派生，只服务查询与约束，不单独修改。

全部读写经 ``asyncio.to_thread`` 在一把线程锁内、同一个连接上执行：事务严格串行，不阻塞
事件循环。
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import TypeVar
from uuid import UUID

from hivememory.core.errors import MemoryAliasConflictError
from hivememory.core.models import (
    ActorIdentity,
    MemoryAtom,
    MemoryEventLog,
    MemoryEventType,
    WorkspaceIdentity,
    WorkspaceMemoryKey,
)
from hivememory.core.models.query import QueryFilters
from hivememory.memory_library.mid_term.ports import MemoryRecordStoragePort, MemoryState
from hivememory.memory_library.models import StorageHealthComponent
from hivememory.utils.time import utc_now

_T = TypeVar("_T")

_SCHEMA_VERSION = "1"

# 记录按 (owner_user_id, workspace_id, memory_id) 定位，与 Qdrant 点 ID 相同。不存
# workspace_key：WorkspaceIdentity 要求它与 workspace_id 相同，完整归属在 payload_json 中。
_DDL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memories (
    owner_user_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    memory_id TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('active', 'dormant')),
    alias TEXT,
    memory_type TEXT NOT NULL,
    visibility TEXT NOT NULL,
    target_agent_id TEXT,
    target_team_id TEXT,
    source_agent_id TEXT,
    confidence_score REAL NOT NULL,
    vitality_score REAL NOT NULL,
    version INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    archived_at TEXT,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (owner_user_id, workspace_id, memory_id)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_memories_active_alias
    ON memories (owner_user_id, workspace_id, alias)
    WHERE state = 'active' AND alias IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_memories_state_vitality
    ON memories (state, vitality_score);

CREATE TABLE IF NOT EXISTS deleted_memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    owner_user_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    memory_id TEXT NOT NULL,
    alias TEXT,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    memory_type TEXT NOT NULL,
    deleted_at TEXT NOT NULL,
    source TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_deleted_memories_ws_time
    ON deleted_memories (owner_user_id, workspace_id, deleted_at DESC);
"""

# 提取列与 payload_json，由 _row_values 从同一个原子派生。
_EXTRACTED_COLUMNS = (
    "alias",
    "memory_type",
    "visibility",
    "target_agent_id",
    "target_team_id",
    "source_agent_id",
    "confidence_score",
    "vitality_score",
    "version",
    "created_at",
    "updated_at",
    "payload_json",
)

# 新记忆插入为 active；已有的记忆只更新内容与提取列，状态只由归档与复活改变。
_UPSERT_SQL = f"""
INSERT INTO memories (owner_user_id, workspace_id, memory_id, state, {", ".join(_EXTRACTED_COLUMNS)})
VALUES (?, ?, ?, 'active', {", ".join("?" for _ in _EXTRACTED_COLUMNS)})
ON CONFLICT (owner_user_id, workspace_id, memory_id) DO UPDATE SET
    {", ".join(f"{column} = excluded.{column}" for column in _EXTRACTED_COLUMNS)}
"""

# 存量迁移直接写入状态：休眠记忆的 alias 不参与活跃唯一约束，不能先按 active 插入。
_INSERT_WITH_STATE_SQL = f"""
INSERT INTO memories (
    owner_user_id, workspace_id, memory_id, state, archived_at, {", ".join(_EXTRACTED_COLUMNS)}
)
VALUES (?, ?, ?, ?, ?, {", ".join("?" for _ in _EXTRACTED_COLUMNS)})
"""

_KEY_WHERE = "owner_user_id = ? AND workspace_id = ? AND memory_id = ?"


class SQLiteMemoryRecordStore(MemoryRecordStoragePort):
    """中期记忆记录系统（SQLite 单文件，WAL 模式）。"""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._conn: sqlite3.Connection | None = None
        self._lock = threading.Lock()

    # ========== 生命周期 ==========

    async def initialize(self) -> None:
        await asyncio.to_thread(self._open)

    def _open(self) -> None:
        with self._lock:
            if self._conn is not None:
                return
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            # 自动提交模式：事务由 _transaction 显式开启与提交。
            conn = sqlite3.connect(self._db_path, check_same_thread=False, isolation_level=None)
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.execute("PRAGMA foreign_keys=ON")
                conn.execute("PRAGMA busy_timeout=5000")
                conn.executescript(_DDL)
                conn.execute(
                    "INSERT OR IGNORE INTO schema_meta (key, value) VALUES ('schema_version', ?)",
                    (_SCHEMA_VERSION,),
                )
            except BaseException:
                conn.close()
                raise
            self._conn = conn

    async def close(self) -> None:
        await asyncio.to_thread(self._close)

    def _close(self) -> None:
        with self._lock:
            if self._conn is None:
                return
            try:
                self._conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
            finally:
                self._conn.close()
                self._conn = None

    async def check_health(self) -> StorageHealthComponent:
        try:
            await self._run(lambda conn: conn.execute("SELECT 1").fetchone())
        except (sqlite3.Error, RuntimeError) as exc:
            return StorageHealthComponent(name="record_store", healthy=False, detail=str(exc))
        return StorageHealthComponent(name="record_store", healthy=True)

    # ========== 库级元数据 ==========

    async def get_meta(self, key: str) -> str | None:
        def read(conn: sqlite3.Connection) -> str | None:
            row = conn.execute("SELECT value FROM schema_meta WHERE key = ?", (key,)).fetchone()
            return None if row is None else row[0]

        return await self._run(read)

    async def set_meta(self, key: str, value: str) -> None:
        await self._run(lambda conn: _write_meta(conn, key, value))

    # ========== 读取 ==========

    async def get_active(self, key: WorkspaceMemoryKey) -> MemoryAtom | None:
        return await self._run(lambda conn: _select_atom(conn, key, "active"))

    async def get_active_many(
        self, belong_to: WorkspaceIdentity, memory_ids: Sequence[UUID]
    ) -> dict[UUID, MemoryAtom]:
        if not memory_ids:
            return {}

        def read(conn: sqlite3.Connection) -> dict[UUID, MemoryAtom]:
            placeholders = ", ".join("?" for _ in memory_ids)
            rows = conn.execute(
                "SELECT payload_json FROM memories WHERE owner_user_id = ? AND workspace_id = ? "
                f"AND state = 'active' AND memory_id IN ({placeholders})",
                (
                    belong_to.owner_user_id,
                    belong_to.workspace_id,
                    *(str(memory_id) for memory_id in memory_ids),
                ),
            ).fetchall()
            atoms = (MemoryAtom.model_validate_json(row[0]) for row in rows)
            return {atom.id: atom for atom in atoms}

        return await self._run(read)

    async def get_active_by_alias(
        self, belong_to: WorkspaceIdentity, alias: str
    ) -> MemoryAtom | None:
        def read(conn: sqlite3.Connection) -> MemoryAtom | None:
            row = conn.execute(
                "SELECT payload_json FROM memories WHERE owner_user_id = ? AND workspace_id = ? "
                "AND state = 'active' AND alias = ?",
                (belong_to.owner_user_id, belong_to.workspace_id, alias),
            ).fetchone()
            return None if row is None else MemoryAtom.model_validate_json(row[0])

        return await self._run(read)

    async def list_alias_holders(
        self, belong_to: WorkspaceIdentity, alias: str, *, limit: int
    ) -> list[UUID]:
        def read(conn: sqlite3.Connection) -> list[UUID]:
            rows = conn.execute(
                "SELECT memory_id FROM memories WHERE owner_user_id = ? AND workspace_id = ? "
                "AND state = 'active' AND alias = ? LIMIT ?",
                (belong_to.owner_user_id, belong_to.workspace_id, alias, limit),
            ).fetchall()
            return [UUID(row[0]) for row in rows]

        return await self._run(read)

    async def is_dormant(self, key: WorkspaceMemoryKey) -> bool:
        def read(conn: sqlite3.Connection) -> bool:
            row = conn.execute(
                f"SELECT 1 FROM memories WHERE {_KEY_WHERE} AND state = 'dormant'",
                _key_params(key),
            ).fetchone()
            return row is not None

        return await self._run(read)

    async def page_active(
        self,
        belong_to: WorkspaceIdentity,
        *,
        filters: QueryFilters,
        reader: ActorIdentity | None,
        limit: int,
        cursor: str | None,
    ) -> tuple[list[MemoryAtom], str | None]:
        where, params = _filter_clause(belong_to, filters, reader)
        if cursor is not None:
            where += " AND memory_id >= ?"
            params.append(str(UUID(cursor)))

        def read(conn: sqlite3.Connection) -> tuple[list[MemoryAtom], str | None]:
            # 多取一条：它的 memory_id 就是下一页的起点。
            rows = conn.execute(
                f"SELECT memory_id, payload_json FROM memories WHERE {where} "
                "ORDER BY memory_id LIMIT ?",
                (*params, limit + 1),
            ).fetchall()
            next_cursor = rows[limit][0] if len(rows) > limit else None
            return [MemoryAtom.model_validate_json(row[1]) for row in rows[:limit]], next_cursor

        return await self._run(read)

    async def count_active(
        self,
        belong_to: WorkspaceIdentity,
        *,
        filters: QueryFilters,
        reader: ActorIdentity | None,
    ) -> int:
        where, params = _filter_clause(belong_to, filters, reader)

        def read(conn: sqlite3.Connection) -> int:
            return int(
                conn.execute(f"SELECT COUNT(*) FROM memories WHERE {where}", params).fetchone()[0]
            )

        return await self._run(read)

    async def list_active(self, limit: int | None = None) -> list[MemoryAtom]:
        def read(conn: sqlite3.Connection) -> list[MemoryAtom]:
            rows = conn.execute(
                "SELECT payload_json FROM memories WHERE state = 'active' LIMIT ?",
                (-1 if limit is None else limit,),
            ).fetchall()
            return [MemoryAtom.model_validate_json(row[0]) for row in rows]

        return await self._run(read)

    async def has_active(self) -> bool:
        def read(conn: sqlite3.Connection) -> bool:
            return (
                conn.execute("SELECT 1 FROM memories WHERE state = 'active' LIMIT 1").fetchone()
                is not None
            )

        return await self._run(read)

    # ========== 写入 ==========

    async def upsert(self, memory: MemoryAtom) -> None:
        def write(conn: sqlite3.Connection) -> None:
            with _transaction(conn):
                _upsert(conn, memory)

        await self._run(write)

    async def patch(
        self, key: WorkspaceMemoryKey, apply: Callable[[MemoryAtom], MemoryAtom]
    ) -> MemoryAtom | None:
        def write(conn: sqlite3.Connection) -> MemoryAtom | None:
            with _transaction(conn):
                current = _select_atom(conn, key, "active")
                if current is None:
                    return None
                updated = apply(current)
                _upsert(conn, updated)
                return updated

        return await self._run(write)

    async def delete_active(self, key: WorkspaceMemoryKey) -> bool:
        def write(conn: sqlite3.Connection) -> bool:
            with _transaction(conn):
                atom = _select_atom(conn, key, "active")
                if atom is None:
                    return False
                conn.execute(f"DELETE FROM memories WHERE {_KEY_WHERE}", _key_params(key))
                conn.execute(
                    "INSERT INTO deleted_memories (owner_user_id, workspace_id, memory_id, alias, "
                    "title, summary, memory_type, deleted_at, source) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'manual')",
                    (
                        *_key_params(key),
                        atom.index.alias or None,
                        atom.index.title,
                        atom.index.summary,
                        atom.index.memory_type.value,
                        utc_now().isoformat(),
                    ),
                )
                return True

        return await self._run(write)

    async def archive(self, key: WorkspaceMemoryKey) -> MemoryAtom:
        def write(conn: sqlite3.Connection) -> MemoryAtom:
            with _transaction(conn):
                atom = _select_atom(conn, key, "active")
                if atom is None:
                    raise ValueError(f"Memory {key.memory_id} not found in mid-term storage")
                atom.payload.artifacts.events.append(
                    MemoryEventLog(event_type=MemoryEventType.ARCHIVED)
                )
                _set_state(conn, atom, "dormant", archived_at=utc_now())
                return atom

        return await self._run(write)

    async def revive(self, key: WorkspaceMemoryKey) -> MemoryAtom:
        def write(conn: sqlite3.Connection) -> MemoryAtom:
            with _transaction(conn):
                atom = _select_atom(conn, key, "dormant")
                if atom is None:
                    raise ValueError(f"Memory {key.memory_id} not found among dormant memories")
                atom.payload.artifacts.events.append(
                    MemoryEventLog(event_type=MemoryEventType.REVIVED)
                )
                _set_state(conn, atom, "active", archived_at=None)
                return atom

        return await self._run(write)

    async def commit_merge(self, retained: MemoryAtom, absorbed_key: WorkspaceMemoryKey) -> None:
        if absorbed_key.workspace_identity != retained.workspace_identity:
            raise ValueError("合并的两条记忆必须属于同一 Workspace")

        def write(conn: sqlite3.Connection) -> None:
            with _transaction(conn):
                # 先删被吸收的记忆再写回保留的记忆：保留记忆接过对方的 alias 时不触发唯一约束。
                deleted = conn.execute(
                    f"DELETE FROM memories WHERE {_KEY_WHERE} AND state = 'active'",
                    _key_params(absorbed_key),
                )
                if deleted.rowcount == 0:
                    raise ValueError(f"被吸收的记忆已不存在: memory_id={absorbed_key.memory_id}")
                _upsert(conn, retained)

        await self._run(write)

    async def import_legacy(
        self,
        records: Sequence[tuple[MemoryAtom, MemoryState, datetime | None]],
        meta: Mapping[str, str],
    ) -> None:
        def write(conn: sqlite3.Connection) -> None:
            with _transaction(conn):
                for atom, state, archived_at in records:
                    try:
                        conn.execute(
                            _INSERT_WITH_STATE_SQL,
                            (
                                *_key_params(_key_of(atom)),
                                state,
                                None if archived_at is None else archived_at.isoformat(),
                                *_row_values(atom),
                            ),
                        )
                    except sqlite3.IntegrityError as exc:
                        _raise_if_alias_conflict(exc, atom)
                        raise
                imported = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
                if imported != len(records):
                    raise RuntimeError(
                        f"存量迁移后的记录数与期望不符: expected={len(records)}, actual={imported}"
                    )
                for key, value in meta.items():
                    _write_meta(conn, key, value)

        await self._run(write)

    # ========== 内部 ==========

    async def _run(self, fn: Callable[[sqlite3.Connection], _T]) -> _T:
        return await asyncio.to_thread(self._locked, fn)

    def _locked(self, fn: Callable[[sqlite3.Connection], _T]) -> _T:
        with self._lock:
            if self._conn is None:
                raise RuntimeError("记录系统尚未初始化或已经关闭")
            return fn(self._conn)


@contextmanager
def _transaction(conn: sqlite3.Connection) -> Iterator[None]:
    """立即取得写锁的事务；块内任何异常回滚后原样传播。"""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


def _key_params(key: WorkspaceMemoryKey) -> tuple[str, str, str]:
    workspace = key.workspace_identity
    return workspace.owner_user_id, workspace.workspace_id, str(key.memory_id)


def _key_of(atom: MemoryAtom) -> WorkspaceMemoryKey:
    return WorkspaceMemoryKey(workspace_identity=atom.workspace_identity, memory_id=atom.id)


def _select_atom(
    conn: sqlite3.Connection, key: WorkspaceMemoryKey, state: MemoryState
) -> MemoryAtom | None:
    row = conn.execute(
        f"SELECT payload_json FROM memories WHERE {_KEY_WHERE} AND state = ?",
        (*_key_params(key), state),
    ).fetchone()
    return None if row is None else MemoryAtom.model_validate_json(row[0])


def _row_values(atom: MemoryAtom) -> tuple[object, ...]:
    """按 _EXTRACTED_COLUMNS 的顺序从原子派生提取列与 payload_json。"""
    meta = atom.meta
    policy = meta.access_policy
    return (
        atom.index.alias or None,
        atom.index.memory_type.value,
        policy.visibility.value,
        policy.target_agent_id,
        policy.target_team_id,
        meta.provenance.source_agent_id,
        meta.lifecycle.confidence_score,
        meta.lifecycle.vitality_score,
        meta.version,
        meta.created_at.isoformat(),
        meta.updated_at.isoformat(),
        atom.model_dump_json(),
    )


def _upsert(conn: sqlite3.Connection, atom: MemoryAtom) -> None:
    try:
        conn.execute(_UPSERT_SQL, (*_key_params(_key_of(atom)), *_row_values(atom)))
    except sqlite3.IntegrityError as exc:
        _raise_if_alias_conflict(exc, atom)
        raise


def _set_state(
    conn: sqlite3.Connection, atom: MemoryAtom, state: MemoryState, *, archived_at: datetime | None
) -> None:
    try:
        conn.execute(
            f"UPDATE memories SET state = ?, archived_at = ?, payload_json = ? WHERE {_KEY_WHERE}",
            (
                state,
                None if archived_at is None else archived_at.isoformat(),
                atom.model_dump_json(),
                *_key_params(_key_of(atom)),
            ),
        )
    except sqlite3.IntegrityError as exc:
        _raise_if_alias_conflict(exc, atom)
        raise


def _raise_if_alias_conflict(exc: sqlite3.IntegrityError, atom: MemoryAtom) -> None:
    """活跃记忆的 alias 唯一约束被触发时转为领域错误；其余完整性错误原样传播。"""
    if "memories.alias" not in str(exc):
        return
    raise MemoryAliasConflictError(
        "alias 已被同一 Workspace 内的其他记忆占用",
        details={"alias": atom.index.alias, "memory_id": str(atom.id), "reason": "alias_occupied"},
    ) from exc


def _write_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO schema_meta (key, value) VALUES (?, ?) "
        "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
        (key, value),
    )


def _filter_clause(
    belong_to: WorkspaceIdentity, filters: QueryFilters, reader: ActorIdentity | None
) -> tuple[str, list[object]]:
    """活跃记忆的列表与计数共用的预过滤：归属、业务过滤与 actor 读取策略。

    读取策略与 ``access_policy_permits`` 同义；它只是预过滤，取回后仍以 ``memory_is_readable``
    复核。列表只按记忆类型、排除类型与最低置信度过滤，其余业务维度显式拒绝。
    """
    if filters.source_agent_id is not None or filters.tags or filters.time_range is not None:
        raise ValueError("记忆列表只支持按记忆类型、排除类型与最低置信度过滤")
    clauses = ["owner_user_id = ?", "workspace_id = ?", "state = 'active'"]
    params: list[object] = [belong_to.owner_user_id, belong_to.workspace_id]
    if filters.memory_type is not None:
        clauses.append("memory_type = ?")
        params.append(filters.memory_type.value)
    if filters.exclude_memory_types:
        clauses.append(
            f"memory_type NOT IN ({', '.join('?' for _ in filters.exclude_memory_types)})"
        )
        params.extend(memory_type.value for memory_type in filters.exclude_memory_types)
    if filters.min_confidence > 0:
        clauses.append("confidence_score >= ?")
        params.append(filters.min_confidence)
    if reader is not None:
        clauses.append(
            "(visibility = 'PUBLIC' OR (visibility = 'PRIVATE' AND target_agent_id = ?) "
            "OR (visibility = 'TEAM' AND target_team_id = ?))"
        )
        params.extend([reader.agent_id, reader.team_id or None])
    return " AND ".join(clauses), params


__all__ = ["SQLiteMemoryRecordStore"]
