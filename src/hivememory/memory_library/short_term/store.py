"""ShortTermMemoryStore：话题进展的持久化。

一个 SQLite 文件只保存进展条目，每条一行，以 ``(topic_id, entry_number)`` 定位，同一行记下所属
Workspace。没有进展的话题没有行，不另设话题表或进度表。话题标识在全库唯一，一个话题的进展属于
写下第一条时给出的 Workspace，之后的读写都先核对它，不符时拒绝，不当作没有进展。

每个操作都在一次同步调用内完成，中间不让出事件循环。追加在写事务里先读末条再插入，两次追加同一
末端只有一次成功。打开失败报告为 ``StorageOfflineError``，读取失败为 ``StorageReadError``，写入
失败为 ``StorageWriteError``，都不当作没有进展。
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from hivememory.core.errors import (
    StorageOfflineError,
    StorageReadError,
    StorageWriteError,
    TopicConflictError,
    WorkspaceMismatchError,
)
from hivememory.core.models import WorkspaceIdentity
from hivememory.memory_library.short_term.models import ProgressEntry
from hivememory.memory_library.topics.models import TopicInteraction

# 进展库的格式版本，记在数据库的 user_version 中。认不出的数据库不打开，也不改写。
_FORMAT_VERSION = 1

_SCHEMA = """
CREATE TABLE progress_entries (
    topic_id TEXT NOT NULL,
    entry_number INTEGER NOT NULL,
    owner_user_id TEXT NOT NULL,
    workspace_key TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    text TEXT NOT NULL,
    written_at REAL NOT NULL,
    first_position INTEGER NOT NULL,
    last_position INTEGER NOT NULL,
    from_interaction_id TEXT NOT NULL,
    to_interaction_id TEXT NOT NULL,
    to_event_seq INTEGER NOT NULL,
    PRIMARY KEY (topic_id, entry_number)
) WITHOUT ROWID
"""

_OWNER_COLUMNS = ("owner_user_id", "workspace_key", "workspace_id")

# 条目的字段，与 ProgressEntry 同名同序。
_ENTRY_COLUMNS = (
    "topic_id",
    "entry_number",
    "text",
    "written_at",
    "first_position",
    "last_position",
    "from_interaction_id",
    "to_interaction_id",
    "to_event_seq",
)

_SELECT_ENTRIES = (
    f"SELECT {', '.join(_OWNER_COLUMNS + _ENTRY_COLUMNS)} FROM progress_entries WHERE topic_id = ?"
)

_INSERT_ENTRY = (
    f"INSERT INTO progress_entries ({', '.join(_OWNER_COLUMNS + _ENTRY_COLUMNS)}) "
    f"VALUES ({', '.join('?' for _ in _OWNER_COLUMNS + _ENTRY_COLUMNS)})"
)


class ShortTermMemoryStore:
    """话题进展的编号、覆盖范围与读回；同一时间只由一个实例打开同一个数据库。"""

    def __init__(self, db_path: str | Path, *, clock: Callable[[], float] = time.time) -> None:
        self._path = Path(db_path)
        self._clock = clock
        self._conn: sqlite3.Connection | None = None

    # ---- 打开与关闭 ----

    def open(self) -> None:
        """打开数据库；新文件建好表，认不出的数据库拒绝打开。失败时不留下已经取得的连接。"""
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            # 同一个数据库只由这里打开，遇到占用立即报告，不在事件循环上等锁。
            conn = sqlite3.connect(self._path, isolation_level=None, timeout=0)
        except (OSError, sqlite3.Error) as exc:
            raise StorageOfflineError(details={"resource": "short_term", "stage": "open"}) from exc
        try:
            _prepare(conn)
        except BaseException:
            conn.close()
            raise
        self._conn = conn

    def close(self) -> None:
        """释放连接；没有打开或已经关闭时直接返回。"""
        conn, self._conn = self._conn, None
        if conn is not None:
            conn.close()

    # ---- 写入 ----

    def append_entry(
        self,
        workspace: WorkspaceIdentity,
        topic_id: str,
        rows: Sequence[TopicInteraction],
        *,
        text: str,
    ) -> ProgressEntry:
        """把覆盖这批整轮的一条进展追加为话题的下一条，返回写成的条目。

        ``rows`` 是同一话题从某一位置起连续的整轮，取自话题库已经交付的结果；``workspace`` 是取得
        它们时核对过的归属。材料为空、夹杂其他话题或不连续时以 ``ValueError`` 拒绝；不从已有进展的
        末轮之后接上时以 ``TopicConflictError``（``progress_not_contiguous``）拒绝，并带回当前覆盖到
        的位置。两种情况都不写入。
        """
        if not rows:
            raise ValueError("progress entry needs at least one interaction")
        first, last = rows[0], rows[-1]
        for position, row in enumerate(rows, start=first.position):
            if row.topic_id != topic_id or row.position != position:
                raise ValueError("progress material must be consecutive turns of one topic")

        with self._writing() as conn:
            # 取得写入权之后再看末条：写作期间别人可能已经接上了同一末端。
            tail = _tails(conn, workspace, [topic_id]).get(topic_id)
            number, covered = (0, 0) if tail is None else tail
            if first.position != covered + 1:
                raise TopicConflictError(
                    details={"reason": "progress_not_contiguous", "recorded_until": covered}
                )
            entry = ProgressEntry(
                topic_id=topic_id,
                entry_number=number + 1,
                text=text,
                written_at=self._clock(),
                first_position=first.position,
                last_position=last.position,
                from_interaction_id=first.interaction.interaction_id,
                to_interaction_id=last.interaction.interaction_id,
                to_event_seq=last.interaction.turn_events[-1].sequence,
            )
            conn.execute(
                _INSERT_ENTRY,
                (
                    workspace.owner_user_id,
                    workspace.workspace_key,
                    workspace.workspace_id,
                    *(getattr(entry, column) for column in _ENTRY_COLUMNS),
                ),
            )
        return entry

    # ---- 读取 ----

    def get_entry(
        self, workspace: WorkspaceIdentity, topic_id: str, entry_number: int
    ) -> ProgressEntry | None:
        """按编号取得一条；负数从末条向前数，``-1`` 是末条。没有这一条时返回 ``None``。"""
        entries = self._entries(workspace, topic_id, entry_number, entry_number)
        return entries[0] if entries else None

    def list_entries(
        self,
        workspace: WorkspaceIdentity,
        topic_id: str,
        *,
        first_entry: int | None = None,
        last_entry: int | None = None,
    ) -> tuple[ProgressEntry, ...]:
        """按编号的闭区间依次取得条目，省略的一端不设限。

        负数从这次读取看到的末条向前数，``-1`` 是末条；超出已有编号的部分落空，倒置的区间为空。
        任一端为 0 时以 ``ValueError`` 拒绝。
        """
        return self._entries(workspace, topic_id, first_entry, last_entry)

    def last_positions(
        self, workspace: WorkspaceIdentity, topic_ids: Collection[str]
    ) -> dict[str, int]:
        """各话题的进展已经覆盖到的位置；还没有进展的话题为 0，不能据此断言话题不存在。"""
        if not topic_ids:
            return {}
        with self._reading() as conn:
            tails = _tails(conn, workspace, topic_ids)
        return {topic_id: tails[topic_id][1] if topic_id in tails else 0 for topic_id in topic_ids}

    # ---- 内部 ----

    def _entries(
        self,
        workspace: WorkspaceIdentity,
        topic_id: str,
        first: int | None,
        last: int | None,
    ) -> tuple[ProgressEntry, ...]:
        if first == 0 or last == 0:
            raise ValueError("entry numbers start at 1; count back from the last entry with -1")
        with self._reading() as conn:
            if (first is not None and first < 0) or (last is not None and last < 0):
                # 两个负端点共用这一次读到的末条编号。
                tail = _tails(conn, workspace, [topic_id]).get(topic_id)
                count = 0 if tail is None else tail[0]
                first, last = _absolute(first, count), _absolute(last, count)
            sql = _SELECT_ENTRIES
            params: list[object] = [topic_id]
            if first is not None:
                sql = f"{sql} AND entry_number >= ?"
                params.append(first)
            if last is not None:
                sql = f"{sql} AND entry_number <= ?"
                params.append(last)
            rows = conn.execute(f"{sql} ORDER BY entry_number", params).fetchall()
        entries = []
        for row in rows:
            _require_owner(row[: len(_OWNER_COLUMNS)], workspace)
            values = row[len(_OWNER_COLUMNS) :]
            entries.append(
                ProgressEntry.model_validate(dict(zip(_ENTRY_COLUMNS, values, strict=True)))
            )
        return tuple(entries)

    def _connection(self) -> sqlite3.Connection:
        if self._conn is None:
            raise StorageOfflineError(details={"resource": "short_term", "reason": "not_open"})
        return self._conn

    @contextmanager
    def _reading(self) -> Iterator[sqlite3.Connection]:
        conn = self._connection()
        try:
            yield conn
        except sqlite3.Error as exc:
            raise StorageReadError(details={"resource": "short_term", "stage": "read"}) from exc

    @contextmanager
    def _writing(self) -> Iterator[sqlite3.Connection]:
        """一个写事务：正常结束才提交，其余情况都回滚，原样传出原因。"""
        conn = self._connection()
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
        except sqlite3.Error as exc:
            raise StorageWriteError(details={"resource": "short_term", "stage": "write"}) from exc


def _prepare(conn: sqlite3.Connection) -> None:
    """新数据库建表并记下格式版本；已有的数据库只接受同一版本。"""
    try:
        (version,) = conn.execute("PRAGMA user_version").fetchone()
        if version == 0:
            (tables,) = conn.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table'"
            ).fetchone()
            if tables == 0:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(_SCHEMA)
                conn.execute(f"PRAGMA user_version = {_FORMAT_VERSION}")
                conn.execute("COMMIT")
                return
        if version != _FORMAT_VERSION:
            raise StorageOfflineError(
                details={"resource": "short_term", "reason": "unknown_format", "version": version}
            )
    except sqlite3.Error as exc:
        raise StorageOfflineError(details={"resource": "short_term", "stage": "open"}) from exc


def _tails(
    conn: sqlite3.Connection, workspace: WorkspaceIdentity, topic_ids: Collection[str]
) -> dict[str, tuple[int, int]]:
    """各话题末条的编号与覆盖到的位置；核对归属之后才交付。"""
    placeholders = ", ".join("?" for _ in topic_ids)
    # 与 MAX 同在一行的列取自编号最大的那一行。
    rows = conn.execute(
        f"SELECT topic_id, {', '.join(_OWNER_COLUMNS)}, MAX(entry_number), last_position "
        f"FROM progress_entries WHERE topic_id IN ({placeholders}) GROUP BY topic_id",
        tuple(topic_ids),
    ).fetchall()
    tails = {}
    for topic_id, *owner, number, last_position in rows:
        _require_owner(owner, workspace)
        tails[topic_id] = (number, last_position)
    return tails


def _require_owner(owner: Sequence[str], workspace: WorkspaceIdentity) -> None:
    """错误中不带话题与进展：请求方不应由此得知另一个 Workspace 里有什么。"""
    if tuple(owner) != (workspace.owner_user_id, workspace.workspace_key, workspace.workspace_id):
        raise WorkspaceMismatchError(details={"resource": "progress"})


def _absolute(end: int | None, count: int) -> int | None:
    """区间一端的绝对编号：负数从末条编号 ``count`` 向前数。"""
    return count + 1 + end if end is not None and end < 0 else end


__all__ = ["ShortTermMemoryStore"]
