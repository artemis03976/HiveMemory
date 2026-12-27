"""SQLiteMemoryRecords：中期记忆的正式记录。

一个 SQLite 文件保存每条记忆的完整 ``MemoryAtom``、手动删除的记录，以及检索索引在本地的认领。
查询用到的列（归属、别名、类型、置信度、读取策略、版本）在同一次写入中由同一个原子写出，不单独
修改。记忆标识在全库唯一，正式别名在所属 Workspace 内唯一，占用由唯一约束在写入时裁定。

这里只交付按归属定位到的行或已经提交的结果，不判断读者能否看见，也不认识检索索引。每次写入在
一个事务内定位当前行、核对前提并写回；交付的值是本次写下的独立副本，调用方之后改动传入的对象不会
改变它。
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from pydantic import ValidationError

from hivememory.core.errors import (
    MemoryAliasConflictError,
    MemoryMergeAbortedError,
    MemoryUpdateBaseChangedError,
    ResourceNotFoundError,
    StorageOfflineError,
    WorkspaceMismatchError,
)
from hivememory.core.models import (
    IndexLayer,
    MemoryAccessPolicy,
    MemoryAtom,
    MetaData,
    WorkspaceIdentity,
)
from hivememory.core.models.query import QueryFilters
from hivememory.infrastructure.sqlite_database import open_database, reading, writing

_RESOURCE = "mid_term"

# 记录库的格式版本，记在数据库的 user_version 中。认不出的数据库不打开，也不改写。
_FORMAT_VERSION = 1

# 文件头里认出这是记录库的标记（ASCII "HMmt"）。
_APPLICATION_ID = 0x484D6D74

_SCHEMA = (
    """
    CREATE TABLE memories (
        memory_id TEXT PRIMARY KEY,
        owner_user_id TEXT NOT NULL,
        workspace_key TEXT NOT NULL,
        workspace_id TEXT NOT NULL,
        alias TEXT,
        memory_type TEXT NOT NULL,
        confidence_score REAL NOT NULL,
        visibility TEXT NOT NULL,
        target_agent_id TEXT,
        target_team_id TEXT,
        version INTEGER NOT NULL,
        payload_json TEXT NOT NULL
    ) WITHOUT ROWID
    """,
    # 没有正式别名的记忆写 NULL，不受这条约束限制。
    "CREATE UNIQUE INDEX memory_alias ON memories (owner_user_id, workspace_id, alias)",
    """
    CREATE TABLE deleted_memories (
        owner_user_id TEXT NOT NULL,
        workspace_key TEXT NOT NULL,
        workspace_id TEXT NOT NULL,
        memory_id TEXT NOT NULL,
        alias TEXT,
        title TEXT NOT NULL,
        summary TEXT NOT NULL,
        memory_type TEXT NOT NULL,
        deleted_at TEXT NOT NULL,
        source TEXT NOT NULL
    )
    """,
    # 检索索引认领的集合与本库的索引标识；撤下索引时保留，重新启用沿用同一集合。
    "CREATE TABLE index_bindings (target TEXT PRIMARY KEY, index_id TEXT NOT NULL)",
)

# 读取话题句柄的一方把这个前缀的名字当作话题，正式别名不能用它。
_RESERVED_ALIAS_PREFIX = "topic:"

# 由原子写出的列，与 _columns 返回值同序。
_DERIVED_COLUMNS = (
    "alias",
    "memory_type",
    "confidence_score",
    "visibility",
    "target_agent_id",
    "target_team_id",
    "version",
    "payload_json",
)

_POLICY_COLUMNS = ("visibility", "target_agent_id", "target_team_id")

_OWNER_WHERE = "owner_user_id = ? AND workspace_key = ? AND workspace_id = ?"

# 盘点时每批读取的记录数。
_BATCH_SIZE = 256

# 局部更新可以替换的字段：生命周期的七个动态字段，以及整体替换的读取策略。
_PATCHABLE_PATHS = frozenset(
    {
        "meta.lifecycle.access_count",
        "meta.lifecycle.last_accessed_at",
        "meta.lifecycle.event_vitality_boost",
        "meta.lifecycle.vitality_score",
        "meta.lifecycle.confidence_score",
        "meta.lifecycle.verification_status",
        "meta.lifecycle.decay_anchor_at",
        "meta.access_policy",
    }
)


@dataclass(frozen=True)
class MemoryRow:
    """一行候选记录的值；``policy`` 与 ``atom()`` 都从手中的值还原，不持有游标，也不再查库。"""

    visibility: str
    target_agent_id: str | None
    target_team_id: str | None
    payload_json: str

    @property
    def policy(self) -> MemoryAccessPolicy:
        return _policy(self.visibility, self.target_agent_id, self.target_team_id)

    def atom(self) -> MemoryAtom:
        return MemoryAtom.model_validate_json(self.payload_json)


class SQLiteMemoryRecords:
    """正式记录的打开与关闭、按归属定位与筛选、各项写入事务、本地认领与盘点遍历。"""

    def __init__(self, db_path: str | Path, *, clock: Callable[[], datetime]) -> None:
        self._path = Path(db_path)
        self._clock = clock
        self._conn: sqlite3.Connection | None = None

    def open(self) -> None:
        """打开记录库；新文件建好表，认不出的数据库拒绝打开。失败时不留下已经取得的连接。"""
        conn = open_database(
            self._path,
            schema=_SCHEMA,
            application_id=_APPLICATION_ID,
            version=_FORMAT_VERSION,
            resource=_RESOURCE,
        )
        try:
            (bindings,) = conn.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'index_bindings'"
            ).fetchone()
        except BaseException:
            conn.close()
            raise
        if not bindings:
            # 同一版本早先建出的文件没有认领表；不补表、不迁移，按认不出的格式拒绝。
            conn.close()
            raise StorageOfflineError(details={"resource": _RESOURCE, "reason": "unknown_format"})
        self._conn = conn

    def close(self) -> None:
        """释放连接；没有打开或已经关闭时直接返回。"""
        conn, self._conn = self._conn, None
        if conn is not None:
            conn.close()

    # ---- 读取 ----

    def find(self, workspace: WorkspaceIdentity, key: UUID | str) -> MemoryRow | None:
        """按标识或正式别名定位本 Workspace 的一行。"""
        column = "memory_id" if isinstance(key, UUID) else "alias"
        return next(self._rows(workspace, [f"{column} = ?"], [str(key)]), None)

    def matching(
        self,
        workspace: WorkspaceIdentity,
        filters: QueryFilters,
        *,
        after: UUID | None = None,
        ids: list[UUID] | None = None,
    ) -> Iterator[MemoryRow]:
        """按标识顺序逐行交付满足类型、排除类型与最低置信度的行，可以限定起点或一组标识。"""
        clauses, params = _conditions(filters)
        if after is not None:
            clauses.append("memory_id > ?")
            params.append(str(after))
        if ids is not None:
            clauses.append(f"memory_id IN ({', '.join('?' for _ in ids)})")
            params.extend(str(memory_id) for memory_id in ids)
        return self._rows(workspace, clauses, params)

    def policies(
        self, workspace: WorkspaceIdentity, filters: QueryFilters
    ) -> Iterator[MemoryAccessPolicy]:
        """与 ``matching`` 同样条件下每一行的读取策略，只读策略列。"""
        clauses, params = _conditions(filters)
        with reading(self._connection(), _RESOURCE) as conn:
            for values in conn.execute(
                _select(_POLICY_COLUMNS, clauses), (*_owner(workspace), *params)
            ):
                yield _policy(*values)

    def scan(self) -> Iterator[MemoryAtom]:
        """按标识顺序交付全部记录，跨所有 Workspace；取完一批就结束那一次数据库读取。"""
        after = ""
        while True:
            with reading(self._connection(), _RESOURCE) as conn:
                rows = conn.execute(
                    "SELECT payload_json FROM memories WHERE memory_id > ? "
                    "ORDER BY memory_id LIMIT ?",
                    (after, _BATCH_SIZE),
                ).fetchall()
            if not rows:
                return
            batch = [MemoryAtom.model_validate_json(payload) for (payload,) in rows]
            yield from batch
            after = str(batch[-1].id)

    def binding_for(self, target: str) -> str | None:
        """检索索引在 ``target`` 上认领时记下的索引标识。"""
        with reading(self._connection(), _RESOURCE) as conn:
            row = conn.execute(
                "SELECT index_id FROM index_bindings WHERE target = ?", (target,)
            ).fetchone()
        return None if row is None else row[0]

    # ---- 写入 ----

    def insert(self, workspace: WorkspaceIdentity, atom: MemoryAtom) -> MemoryAtom:
        """保存一条新记忆，返回写下的副本。

        原子必须属于 ``workspace``，内容版本为 1。标识已被使用时以 ``ValueError`` 拒绝，正式别名被
        同一 Workspace 的其他记忆占用或使用保留前缀时以 ``MemoryAliasConflictError`` 拒绝，都不写入。
        """
        if atom.workspace_identity != workspace:
            raise WorkspaceMismatchError(details={"resource": "memory"})
        if atom.meta.version != 1:
            raise ValueError("a new memory starts at content version 1")
        _require_usable_alias(atom.index.alias)
        saved = atom.model_copy(deep=True)
        with writing(self._connection(), _RESOURCE) as conn:
            _write(
                conn,
                f"INSERT INTO memories (memory_id, owner_user_id, workspace_key, workspace_id, "
                f"{', '.join(_DERIVED_COLUMNS)}) "
                f"VALUES (?, ?, ?, ?, {', '.join('?' for _ in _DERIVED_COLUMNS)})",
                (str(saved.id), *_owner(workspace), *_columns(saved)),
                saved.index.alias,
            )
        return saved

    def replace_content(
        self,
        workspace: WorkspaceIdentity,
        base: MemoryAtom,
        index: IndexLayer,
        content: str,
        *,
        absorb: MemoryAtom | None = None,
    ) -> tuple[MemoryAtom, bool]:
        """以新的索引内容与正文修订 ``base`` 指向的记忆，返回写下的值与内容是否改变。

        ``base`` 只提供此前读到的标识与内容版本；当前版本不同时以 ``MemoryUpdateBaseChangedError``
        拒绝，即使正文相同。内容相同时不推进版本。给出 ``absorb`` 时在同一事务里先删除这条被吸收的
        记忆，保留的一条因此可以接过它的正式别名：它已不存在时以 ``MemoryMergeAbortedError``
        （``memory_missing``）拒绝，版本已变时为 ``version_changed``，任一失败两条都不变。
        """
        if absorb is not None and absorb.id == base.id:
            raise ValueError("cannot merge a memory into itself")
        with writing(self._connection(), _RESOURCE) as conn:
            if absorb is not None:
                _absorb(conn, workspace, absorb)
            current = _current(conn, workspace, base.id)
            if current.meta.version != base.meta.version:
                raise MemoryUpdateBaseChangedError(
                    details={"memory_id": str(base.id), "base_version": base.meta.version}
                )
            if (current.index, current.payload.content) == (index, content):
                # 有吸收时，删除照样随事务提交。
                return current, False
            _require_usable_alias(index.alias)
            current.index = index.model_copy(deep=True)
            current.payload.content = content
            current.meta.version += 1
            now = self._clock()
            current.meta.updated_at = now
            current.meta.lifecycle.decay_anchor_at = now
            _replace(conn, current)
            return current, True

    def patch(
        self, workspace: WorkspaceIdentity, memory_id: UUID, changes: Mapping[str, Any]
    ) -> tuple[MetaData, MemoryAtom]:
        """替换一条记忆的生命周期动态字段或读取策略，返回修改前的元数据与写下的值。

        ``changes`` 是字段路径到完整替换值的映射。空的更新、不允许的路径或不合规的值以
        ``ValueError`` 拒绝；不推进内容版本，也不改正文、别名或身份。
        """
        if not changes:
            raise ValueError("patch must change at least one field")
        unknown = set(changes) - _PATCHABLE_PATHS
        if unknown:
            raise ValueError(f"fields that cannot be patched: {sorted(unknown)}")
        with writing(self._connection(), _RESOURCE) as conn:
            saved = _current(conn, workspace, memory_id)
            before = saved.meta.model_copy(deep=True)
            try:
                for path, value in changes.items():
                    if path == "meta.access_policy":
                        # 写下的策略与调用方的对象分开，之后改动那个对象不影响记录与索引。
                        saved.meta.access_policy = deepcopy(value)
                    else:
                        setattr(saved.meta.lifecycle, path.rsplit(".", 1)[1], value)
            except ValidationError as exc:
                raise ValueError(f"patch value rejected: {exc}") from exc
            _replace(conn, saved)
        return before, saved

    def remove_manually(self, workspace: WorkspaceIdentity, memory_id: UUID) -> bool:
        """手动删除一条记忆，同时留下删除记录；没有这条记忆时返回 ``False``，也不留记录。"""
        with writing(self._connection(), _RESOURCE) as conn:
            removed = _delete(
                conn,
                workspace,
                memory_id,
                "alias, json_extract(payload_json, '$.index.title'), "
                "json_extract(payload_json, '$.index.summary'), memory_type",
            )
            if removed is None:
                return False
            conn.execute(
                "INSERT INTO deleted_memories (owner_user_id, workspace_key, workspace_id, "
                "memory_id, alias, title, summary, memory_type, deleted_at, source) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'manual')",
                (*_owner(workspace), str(memory_id), *removed, self._clock().isoformat()),
            )
        return True

    def save_binding(self, target: str, index_id: str) -> None:
        with writing(self._connection(), _RESOURCE) as conn:
            conn.execute(
                "INSERT INTO index_bindings (target, index_id) VALUES (?, ?)", (target, index_id)
            )

    # ---- 内部 ----

    def _rows(
        self, workspace: WorkspaceIdentity, clauses: list[str], params: list[object]
    ) -> Iterator[MemoryRow]:
        """一条查询取得本 Workspace 内满足条件的行，按标识排序逐行交付。"""
        with reading(self._connection(), _RESOURCE) as conn:
            for values in conn.execute(
                _select((*_POLICY_COLUMNS, "payload_json"), clauses),
                (*_owner(workspace), *params),
            ):
                yield MemoryRow(*values)

    def _connection(self) -> sqlite3.Connection:
        if self._conn is None:
            raise StorageOfflineError(details={"resource": _RESOURCE, "reason": "not_open"})
        return self._conn


def _select(columns: tuple[str, ...], clauses: list[str]) -> str:
    condition = "".join(f" AND {clause}" for clause in clauses)
    return (
        f"SELECT {', '.join(columns)} FROM memories WHERE {_OWNER_WHERE}{condition} "
        "ORDER BY memory_id"
    )


def _conditions(filters: QueryFilters) -> tuple[list[str], list[object]]:
    """类型、排除类型与最低置信度在记录中的条件。"""
    clauses: list[str] = []
    params: list[object] = []
    if filters.memory_type is not None:
        clauses.append("memory_type = ?")
        params.append(filters.memory_type.value)
    if filters.exclude_memory_types:
        placeholders = ", ".join("?" for _ in filters.exclude_memory_types)
        clauses.append(f"memory_type NOT IN ({placeholders})")
        params.extend(memory_type.value for memory_type in filters.exclude_memory_types)
    if filters.min_confidence > 0:
        clauses.append("confidence_score >= ?")
        params.append(filters.min_confidence)
    return clauses, params


def _current(conn: sqlite3.Connection, workspace: WorkspaceIdentity, memory_id: UUID) -> MemoryAtom:
    """在本次事务中定位本 Workspace 的这一条；没有时以 ``ResourceNotFoundError`` 停止。"""
    row = conn.execute(
        f"SELECT payload_json FROM memories WHERE {_OWNER_WHERE} AND memory_id = ?",
        (*_owner(workspace), str(memory_id)),
    ).fetchone()
    if row is None:
        raise ResourceNotFoundError(details={"resource": "memory", "memory_id": str(memory_id)})
    return MemoryAtom.model_validate_json(row[0])


def _delete(
    conn: sqlite3.Connection, workspace: WorkspaceIdentity, memory_id: UUID, returning: str
) -> tuple[Any, ...] | None:
    """删除本 Workspace 的这一条，交付 ``returning`` 选出的值；没有命中时为 ``None``。"""
    row = conn.execute(
        f"DELETE FROM memories WHERE {_OWNER_WHERE} AND memory_id = ? RETURNING {returning}",
        (*_owner(workspace), str(memory_id)),
    ).fetchone()
    return None if row is None else tuple(row)


def _absorb(conn: sqlite3.Connection, workspace: WorkspaceIdentity, drop: MemoryAtom) -> None:
    """合并时删除被吸收的一条，用删掉的版本区分缺失与冲突；在事务内抛出，删除随之回滚。"""
    removed = _delete(conn, workspace, drop.id, "version")
    if removed is None:
        raise MemoryMergeAbortedError(
            details={"reason": "memory_missing", "memory_id": str(drop.id)}
        )
    if removed[0] != drop.meta.version:
        raise MemoryMergeAbortedError(
            details={"reason": "version_changed", "memory_id": str(drop.id)}
        )


def _replace(conn: sqlite3.Connection, atom: MemoryAtom) -> None:
    """改写本次事务中已经定位的这一条。"""
    assignments = ", ".join(f"{column} = ?" for column in _DERIVED_COLUMNS)
    _write(
        conn,
        f"UPDATE memories SET {assignments} WHERE memory_id = ?",
        (*_columns(atom), str(atom.id)),
        atom.index.alias,
    )


def _require_usable_alias(alias: str | None) -> None:
    if alias is not None and alias.startswith(_RESERVED_ALIAS_PREFIX):
        raise MemoryAliasConflictError(details={"reason": "alias_reserved", "alias": alias})


def _columns(atom: MemoryAtom) -> tuple[object, ...]:
    """按 ``_DERIVED_COLUMNS`` 的顺序由原子写出各列。"""
    policy = atom.meta.access_policy
    return (
        atom.index.alias,
        atom.index.memory_type.value,
        atom.meta.lifecycle.confidence_score,
        policy.visibility.value,
        policy.target_agent_id,
        policy.target_team_id,
        atom.meta.version,
        atom.model_dump_json(),
    )


def _write(
    conn: sqlite3.Connection, sql: str, params: tuple[object, ...], alias: str | None
) -> None:
    """执行一次写入，把唯一约束的拒绝换成领域错误；错误中不带占用者的资料。"""
    try:
        conn.execute(sql, params)
    except sqlite3.IntegrityError as exc:
        message = str(exc)
        if "memories.alias" in message:
            raise MemoryAliasConflictError(
                details={"reason": "alias_occupied", "alias": alias}
            ) from exc
        if "memories.memory_id" in message:
            raise ValueError("memory id is already in use") from exc
        raise


def _owner(workspace: WorkspaceIdentity) -> tuple[str, str, str]:
    return workspace.owner_user_id, workspace.workspace_key, workspace.workspace_id


def _policy(
    visibility: str, target_agent_id: str | None, target_team_id: str | None
) -> MemoryAccessPolicy:
    return MemoryAccessPolicy.model_validate(
        {
            "visibility": visibility,
            "target_agent_id": target_agent_id,
            "target_team_id": target_team_id,
        }
    )


__all__ = ["MemoryRow", "SQLiteMemoryRecords"]
