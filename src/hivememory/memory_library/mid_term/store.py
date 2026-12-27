"""MidTermMemoryStore：正式记忆的当前记录。

一个 SQLite 文件保存每条记忆的完整 ``MemoryAtom``、活跃或休眠状态与归档时间，以及手动删除的记录。
查询用到的列（归属、别名、类型、置信度、读取策略、版本）在同一次写入中由同一个原子写出，不单独
修改。记忆标识在全库唯一；正式别名只在所属 Workspace 的活跃记忆中唯一，休眠即释放。占用由数据库的
唯一约束在写入时裁定，不先查后写。

读取都限定在给出的 Workspace 内，读取策略在交付时按本次读者判断一次，不可见与不存在同样不交付。
写入在一个事务内定位当前行、核对前提并写回，交付写下的值。每个操作都在一次调用内完成，中间不让出
事件循环。
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator, Mapping
from datetime import datetime
from itertools import islice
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
from hivememory.core.memory_access import access_policy_permits
from hivememory.core.models import (
    ActorIdentity,
    IndexLayer,
    MemoryAccessPolicy,
    MemoryAtom,
    MemoryEventLog,
    MemoryEventType,
    WorkspaceIdentity,
)
from hivememory.core.models.query import QueryFilters
from hivememory.infrastructure.sqlite_database import open_database, reading, writing
from hivememory.utils.time import utc_now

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
        state TEXT NOT NULL CHECK (state IN ('active', 'dormant')),
        archived_at TEXT,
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
    """
    CREATE UNIQUE INDEX active_alias
        ON memories (owner_user_id, workspace_id, alias)
        WHERE state = 'active' AND alias IS NOT NULL
    """,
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

_POLICY_COLUMNS = "visibility, target_agent_id, target_team_id"

_OWNER_WHERE = "owner_user_id = ? AND workspace_key = ? AND workspace_id = ?"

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


class MidTermMemoryStore:
    """正式记忆的读取、创建、修订、局部更新、休眠与复活、删除与合并。"""

    def __init__(self, db_path: str | Path, *, clock: Callable[[], datetime] = utc_now) -> None:
        self._path = Path(db_path)
        self._clock = clock
        self._conn: sqlite3.Connection | None = None

    # ---- 打开与关闭 ----

    async def open(self) -> None:
        """打开记录库；新文件建好表，认不出的数据库拒绝打开。失败时不留下已经取得的连接。"""
        self._conn = open_database(
            self._path,
            schema=_SCHEMA,
            application_id=_APPLICATION_ID,
            version=_FORMAT_VERSION,
            resource=_RESOURCE,
        )

    def close(self) -> None:
        """释放连接；没有打开或已经关闭时直接返回。"""
        conn, self._conn = self._conn, None
        if conn is not None:
            conn.close()

    # ---- 读取 ----

    def get(
        self, workspace: WorkspaceIdentity, key: UUID | str, *, actor: ActorIdentity
    ) -> MemoryAtom | None:
        """按标识或正式别名取得一条活跃记忆；没有、已休眠或这位读者不可见时返回 ``None``。"""
        where, value = ("memory_id = ?", str(key)) if isinstance(key, UUID) else ("alias = ?", key)
        with reading(self._connection(), _RESOURCE) as conn:
            rows = _active_rows(conn, workspace, f"{_POLICY_COLUMNS}, payload_json", where, [value])
            return next(_readable(rows, actor), None)

    def list_memories(
        self,
        workspace: WorkspaceIdentity,
        filters: QueryFilters,
        *,
        actor: ActorIdentity,
        after: UUID | None,
        limit: int,
    ) -> tuple[list[MemoryAtom], UUID | None]:
        """按标识的顺序取得一页这位读者可见的活跃记忆，以及下一页从哪个标识之后开始。

        下一页的位置是本页最后一条的标识，取完时为 ``None``。只支持按类型、排除类型与最低置信度
        过滤，其余条件以 ``ValueError`` 拒绝。两次调用之间有写入时不承诺同一份快照。
        """
        if limit < 1:
            raise ValueError("page size must be positive")
        where, params = _listing(filters, after)
        with reading(self._connection(), _RESOURCE) as conn:
            rows = _active_rows(conn, workspace, f"{_POLICY_COLUMNS}, payload_json", where, params)
            # 只为判断是否还有下一页多看一条。
            found = list(islice(_readable(rows, actor), limit + 1))
        page = found[:limit]
        return page, page[-1].id if len(found) > limit else None

    def count(
        self, workspace: WorkspaceIdentity, filters: QueryFilters, *, actor: ActorIdentity
    ) -> int:
        """与 ``list_memories`` 同样条件下这位读者可见的活跃记忆有几条；只读取读取策略。"""
        where, params = _listing(filters, None)
        with reading(self._connection(), _RESOURCE) as conn:
            rows = _active_rows(conn, workspace, _POLICY_COLUMNS, where, params)
            return sum(access_policy_permits(_policy(*row), actor) for row in rows)

    # ---- 写入 ----

    async def create(self, workspace: WorkspaceIdentity, atom: MemoryAtom) -> MemoryAtom:
        """保存一条新记忆，返回写下的值。

        原子必须属于 ``workspace``，内容版本为 1。标识已被使用时以 ``ValueError`` 拒绝，正式别名被
        同一 Workspace 的其他活跃记忆占用或使用保留前缀时以 ``MemoryAliasConflictError`` 拒绝，都不
        写入。
        """
        if atom.workspace_identity != workspace:
            raise WorkspaceMismatchError(details={"resource": "memory"})
        if atom.meta.version != 1:
            raise ValueError("a new memory starts at content version 1")
        with writing(self._connection(), _RESOURCE) as conn:
            _write(
                conn,
                f"INSERT INTO memories (memory_id, owner_user_id, workspace_key, workspace_id, "
                f"state, {', '.join(_DERIVED_COLUMNS)}) "
                f"VALUES (?, ?, ?, ?, 'active', {', '.join('?' for _ in _DERIVED_COLUMNS)})",
                (str(atom.id), *_owner(workspace), *_columns(atom)),
                atom,
            )
        return atom

    async def revise(
        self, workspace: WorkspaceIdentity, base: MemoryAtom, *, index: IndexLayer, content: str
    ) -> MemoryAtom:
        """以新的索引内容与正文修订 ``base`` 指向的记忆，返回写下的值。

        ``base`` 只提供此前读到的标识与内容版本。当前记录的内容版本已经不同时以
        ``MemoryUpdateBaseChangedError`` 拒绝；只改过读取策略等其他字段时照常修订并保留它们。内容
        相同就原样返回、不推进版本。休眠的记忆修订后仍然休眠。
        """
        with writing(self._connection(), _RESOURCE) as conn:
            return _revise(conn, workspace, base, index, content, self._clock())

    async def patch_payload(
        self, workspace: WorkspaceIdentity, memory_id: UUID, changes: Mapping[str, Any]
    ) -> MemoryAtom:
        """替换一条活跃记忆的生命周期动态字段或读取策略，返回写下的值。

        ``changes`` 是字段路径到完整替换值的映射。空的更新、不允许的路径或不合规的值以
        ``ValueError`` 拒绝；不推进内容版本，也不改正文、别名或身份。
        """
        if not changes:
            raise ValueError("patch must change at least one field")
        unknown = set(changes) - _PATCHABLE_PATHS
        if unknown:
            raise ValueError(f"fields that cannot be patched: {sorted(unknown)}")
        with writing(self._connection(), _RESOURCE) as conn:
            current = _current(conn, workspace, memory_id, state="active")
            return _replace(conn, _patched(current, changes))

    async def archive(self, workspace: WorkspaceIdentity, memory_id: UUID) -> None:
        """活跃记忆转为休眠，释放它的正式别名，并记下归档事件。"""
        with writing(self._connection(), _RESOURCE) as conn:
            current = _current(conn, workspace, memory_id, state="active")
            _set_state(conn, current, "dormant", self._clock())

    async def revive(self, workspace: WorkspaceIdentity, memory_id: UUID) -> MemoryAtom:
        """休眠记忆转回活跃，返回写下的值。

        期间正式别名被另一条活跃记忆取得时以 ``MemoryAliasConflictError`` 拒绝，仍然休眠，也不记下
        复活事件。
        """
        with writing(self._connection(), _RESOURCE) as conn:
            current = _current(conn, workspace, memory_id, state="dormant")
            return _set_state(conn, current, "active", self._clock())

    async def delete(self, workspace: WorkspaceIdentity, memory_id: UUID) -> bool:
        """手动删除一条活跃记忆，同时留下删除记录；没有这条活跃记忆时返回 ``False``。"""
        with writing(self._connection(), _RESOURCE) as conn:
            removed = _delete_active(conn, workspace, memory_id)
            if removed is None:
                return False
            conn.execute(
                "INSERT INTO deleted_memories (owner_user_id, workspace_key, workspace_id, "
                "memory_id, alias, title, summary, memory_type, deleted_at, source) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'manual')",
                (
                    *_owner(workspace),
                    str(removed.id),
                    removed.index.alias,
                    removed.index.title,
                    removed.index.summary,
                    removed.index.memory_type.value,
                    self._clock().isoformat(),
                ),
            )
        return True

    async def commit_merge(
        self,
        workspace: WorkspaceIdentity,
        keep: MemoryAtom,
        drop: MemoryAtom,
        *,
        index: IndexLayer,
        content: str,
    ) -> MemoryAtom:
        """把 ``drop`` 并入 ``keep``：删除被吸收的一条，按给出的内容修订保留的一条，同一事务提交。

        被吸收的一条已不是活跃记录时以 ``MemoryMergeAbortedError``（``memory_missing``）拒绝，内容
        版本已变时为 ``version_changed``。保留的一条按 ``revise`` 的条件核对并以同样的错误拒绝，且
        必须仍然活跃。任一不满足时两条都不变。被吸收的一条不留删除记录，保留的一条可以接过它的
        正式别名。
        """
        if keep.id == drop.id:
            raise ValueError("cannot merge a memory into itself")
        with writing(self._connection(), _RESOURCE) as conn:
            removed = _delete_active(conn, workspace, drop.id)
            if removed is None or removed.meta.version != drop.meta.version:
                # 在事务内抛出，删除随之回滚。
                reason = "memory_missing" if removed is None else "version_changed"
                raise MemoryMergeAbortedError(details={"reason": reason, "memory_id": str(drop.id)})
            return _revise(conn, workspace, keep, index, content, self._clock(), state="active")

    # ---- 内部 ----

    def _connection(self) -> sqlite3.Connection:
        if self._conn is None:
            raise StorageOfflineError(details={"resource": _RESOURCE, "reason": "not_open"})
        return self._conn


def _active_rows(
    conn: sqlite3.Connection,
    workspace: WorkspaceIdentity,
    columns: str,
    where: str,
    params: list[object],
) -> sqlite3.Cursor:
    """一条查询取得本 Workspace 内满足条件的活跃记录，按标识排序，逐行读出。"""
    condition = f" AND {where}" if where else ""
    return conn.execute(
        f"SELECT {columns} FROM memories WHERE {_OWNER_WHERE} AND state = 'active'{condition} "
        "ORDER BY memory_id",
        (*_owner(workspace), *params),
    )


def _readable(rows: sqlite3.Cursor, actor: ActorIdentity) -> Iterator[MemoryAtom]:
    """按当前行的读取策略只交付这位读者可见的记忆，只解码交付的那几行。"""
    for visibility, target_agent_id, target_team_id, payload in rows:
        if access_policy_permits(_policy(visibility, target_agent_id, target_team_id), actor):
            yield MemoryAtom.model_validate_json(payload)


def _listing(filters: QueryFilters, after: UUID | None) -> tuple[str, list[object]]:
    if filters.source_agent_id is not None or filters.tags or filters.time_range is not None:
        raise ValueError("memory listing filters only by type, excluded types and confidence")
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
    if after is not None:
        clauses.append("memory_id > ?")
        params.append(str(after))
    return " AND ".join(clauses), params


def _current(
    conn: sqlite3.Connection,
    workspace: WorkspaceIdentity,
    memory_id: UUID,
    *,
    state: str | None = None,
) -> MemoryAtom:
    """在本次事务中定位本 Workspace 的这一条，可以限定前态；没有时以 ``ResourceNotFoundError`` 停止。"""
    sql = f"SELECT payload_json FROM memories WHERE {_OWNER_WHERE} AND memory_id = ?"
    params: list[object] = [*_owner(workspace), str(memory_id)]
    if state is not None:
        sql += " AND state = ?"
        params.append(state)
    row = conn.execute(sql, params).fetchone()
    if row is None:
        raise ResourceNotFoundError(details={"resource": "memory", "memory_id": str(memory_id)})
    return MemoryAtom.model_validate_json(row[0])


def _revise(
    conn: sqlite3.Connection,
    workspace: WorkspaceIdentity,
    base: MemoryAtom,
    index: IndexLayer,
    content: str,
    now: datetime,
    *,
    state: str | None = None,
) -> MemoryAtom:
    """取当前行核对内容版本，有变化时在它上面替换索引内容与正文；身份、策略、来源与事件原样保留。"""
    current = _current(conn, workspace, base.id, state=state)
    if current.meta.version != base.meta.version:
        raise MemoryUpdateBaseChangedError(
            details={"memory_id": str(base.id), "base_version": base.meta.version}
        )
    if (current.index, current.payload.content) == (index, content):
        return current
    revised = current.model_copy(deep=True)
    revised.index = index.model_copy(deep=True)
    revised.payload.content = content
    revised.meta.version = current.meta.version + 1
    revised.meta.updated_at = now
    revised.meta.lifecycle.decay_anchor_at = now
    return _replace(conn, revised)


def _patched(current: MemoryAtom, changes: Mapping[str, Any]) -> MemoryAtom:
    """把替换值赋到当前记录的副本上，由模型的赋值校验拒绝不合规的值。"""
    patched = current.model_copy(deep=True)
    try:
        for path, value in changes.items():
            if path == "meta.access_policy":
                patched.meta.access_policy = value
            else:
                setattr(patched.meta.lifecycle, path.rsplit(".", 1)[-1], value)
    except ValidationError as exc:
        raise ValueError(f"patch value rejected: {exc}") from exc
    return patched


def _replace(conn: sqlite3.Connection, atom: MemoryAtom) -> MemoryAtom:
    """改写本次事务中已经定位的这一条；状态与归档时间不变。"""
    assignments = ", ".join(f"{column} = ?" for column in _DERIVED_COLUMNS)
    _write(
        conn,
        f"UPDATE memories SET {assignments} WHERE memory_id = ?",
        (*_columns(atom), str(atom.id)),
        atom,
    )
    return atom


def _set_state(
    conn: sqlite3.Connection, current: MemoryAtom, state: str, now: datetime
) -> MemoryAtom:
    """切换活跃与休眠，同一次写入记下归档或复活事件；复活时清除归档时间。"""
    changed = current.model_copy(deep=True)
    event = MemoryEventType.ARCHIVED if state == "dormant" else MemoryEventType.REVIVED
    changed.payload.artifacts.events.append(MemoryEventLog(event_type=event, at=now))
    assignments = ", ".join(f"{column} = ?" for column in _DERIVED_COLUMNS)
    _write(
        conn,
        f"UPDATE memories SET state = ?, archived_at = ?, {assignments} WHERE memory_id = ?",
        (
            state,
            now.isoformat() if state == "dormant" else None,
            *_columns(changed),
            str(changed.id),
        ),
        changed,
    )
    return changed


def _delete_active(
    conn: sqlite3.Connection, workspace: WorkspaceIdentity, memory_id: UUID
) -> MemoryAtom | None:
    """删除本 Workspace 的这一条活跃记录，返回删掉的原子；没有命中时为 ``None``。"""
    row = conn.execute(
        f"DELETE FROM memories WHERE {_OWNER_WHERE} AND memory_id = ? AND state = 'active' "
        "RETURNING payload_json",
        (*_owner(workspace), str(memory_id)),
    ).fetchone()
    return None if row is None else MemoryAtom.model_validate_json(row[0])


def _columns(atom: MemoryAtom) -> tuple[object, ...]:
    """按 ``_DERIVED_COLUMNS`` 的顺序由原子写出各列；保留前缀的别名在这里拒绝。"""
    alias = atom.index.alias
    if alias is not None and alias.startswith(_RESERVED_ALIAS_PREFIX):
        raise MemoryAliasConflictError(details={"reason": "alias_reserved", "alias": alias})
    policy = atom.meta.access_policy
    return (
        alias,
        atom.index.memory_type.value,
        atom.meta.lifecycle.confidence_score,
        policy.visibility.value,
        policy.target_agent_id,
        policy.target_team_id,
        atom.meta.version,
        atom.model_dump_json(),
    )


def _write(
    conn: sqlite3.Connection, sql: str, params: tuple[object, ...], atom: MemoryAtom
) -> None:
    """执行一次写入，把唯一约束的拒绝换成领域错误；错误中不带占用者的资料。"""
    try:
        conn.execute(sql, params)
    except sqlite3.IntegrityError as exc:
        message = str(exc)
        if "memories.alias" in message:
            raise MemoryAliasConflictError(
                details={"reason": "alias_occupied", "alias": atom.index.alias}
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


__all__ = ["MidTermMemoryStore"]
