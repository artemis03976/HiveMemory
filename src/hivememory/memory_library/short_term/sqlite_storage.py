"""SQLiteShortTermStorage — ShortTermStoragePort 的 SQLite 实现

一个 SQLite 文件只保存进展条目，每条一行，以 (owner_user_id, workspace_id, topic_id,
entry_number) 定位。没有条目的话题不建行，也不另设话题表或进度表。

全部读写经 ``asyncio.to_thread`` 在一把线程锁内、同一个连接上执行：事务严格串行，不阻塞事件
循环。关库同样持锁，等已经交给线程的读写结束再释放连接。SQLite 的错误在打开时转为
``StorageOfflineError``（文件不可访问或不是可用的数据库），在读取时转为 ``StorageReadError``，在写入时
转为 ``StorageWriteError``。
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from hivememory.core.errors import (
    DomainError,
    StorageOfflineError,
    StorageReadError,
    StorageWriteError,
    TopicConflictError,
)
from hivememory.core.models import ProgressEntry, WorkspaceIdentity
from hivememory.memory_library.short_term.store import ShortTermStoragePort

# 不存 workspace_key：WorkspaceIdentity 要求它与 workspace_id 相同。
_DDL = """
CREATE TABLE IF NOT EXISTS progress_entries (
    owner_user_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    topic_id TEXT NOT NULL,
    entry_number INTEGER NOT NULL,
    text TEXT NOT NULL,
    written_at REAL NOT NULL,
    first_position INTEGER NOT NULL,
    last_position INTEGER NOT NULL,
    from_interaction_id TEXT NOT NULL,
    to_interaction_id TEXT NOT NULL,
    to_event_seq INTEGER NOT NULL,
    PRIMARY KEY (owner_user_id, workspace_id, topic_id, entry_number)
);
"""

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

_TOPIC_WHERE = "owner_user_id = ? AND workspace_id = ? AND topic_id = ?"

_SELECT_SQL = f"SELECT {', '.join(_ENTRY_COLUMNS)} FROM progress_entries WHERE {_TOPIC_WHERE}"

_INSERT_SQL = f"""
INSERT INTO progress_entries (owner_user_id, workspace_id, {", ".join(_ENTRY_COLUMNS)})
VALUES (?, ?, {", ".join("?" for _ in _ENTRY_COLUMNS)})
"""


class SQLiteShortTermStorage(ShortTermStoragePort):
    """短期库（SQLite 单文件，WAL 模式）。"""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._conn: sqlite3.Connection | None = None
        self._lock = threading.Lock()

    # ========== 生命周期 ==========

    async def initialize(self) -> None:
        try:
            await asyncio.to_thread(self._open)
        except (sqlite3.Error, OSError) as exc:
            raise StorageOfflineError(
                str(exc), details={"error_class": type(exc).__name__}
            ) from exc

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
                conn.execute("PRAGMA busy_timeout=5000")
                conn.executescript(_DDL)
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
            self._conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
            self._conn.close()
            self._conn = None

    # ========== 读写 ==========

    async def list_entries(
        self,
        belong_to: WorkspaceIdentity,
        topic_id: str,
        *,
        first_entry: int | None = None,
        last_entry: int | None = None,
    ) -> tuple[ProgressEntry, ...]:
        if first_entry == 0 or last_entry == 0:
            raise ValueError("entry numbers start at 1; count back from the last entry with -1")

        # 末条编号与所选条目在同一次加锁的调用中读出：所有读写都经这把锁在唯一的连接上依次执行，
        # 两条语句之间插不进追加。超出已有编号的部分由 BETWEEN 自然取不到，不必先截到第一条与末条之间。
        def read(conn: sqlite3.Connection) -> tuple[ProgressEntry, ...]:
            params = _topic_params(belong_to, topic_id)
            (last_number,) = conn.execute(
                f"SELECT COALESCE(MAX(entry_number), 0) FROM progress_entries WHERE {_TOPIC_WHERE}",
                params,
            ).fetchone()
            first = 1 if first_entry is None else _absolute(first_entry, last_number)
            last = last_number if last_entry is None else _absolute(last_entry, last_number)
            rows = conn.execute(
                f"{_SELECT_SQL} AND entry_number BETWEEN ? AND ? ORDER BY entry_number",
                (*params, first, last),
            ).fetchall()
            return tuple(_entry(row) for row in rows)

        return await self._run(read, StorageReadError)

    async def get_entry(
        self, belong_to: WorkspaceIdentity, topic_id: str, entry_number: int
    ) -> ProgressEntry | None:
        def read(conn: sqlite3.Connection) -> ProgressEntry | None:
            row = conn.execute(
                f"{_SELECT_SQL} AND entry_number = ?",
                (*_topic_params(belong_to, topic_id), entry_number),
            ).fetchone()
            return None if row is None else _entry(row)

        return await self._run(read, StorageReadError)

    async def last_positions(
        self, belong_to: WorkspaceIdentity, topic_ids: Sequence[str]
    ) -> dict[str, int]:
        # 条目首尾相接、编号与末轮一同递增，最大的末轮就是末条的末轮。
        def read(conn: sqlite3.Connection) -> dict[str, int]:
            placeholders = ", ".join("?" for _ in topic_ids)
            rows = conn.execute(
                "SELECT topic_id, MAX(last_position) FROM progress_entries "
                f"WHERE owner_user_id = ? AND workspace_id = ? AND topic_id IN ({placeholders}) "
                "GROUP BY topic_id",
                (belong_to.owner_user_id, belong_to.workspace_id, *topic_ids),
            ).fetchall()
            return {topic_id: last_position for topic_id, last_position in rows}

        return await self._run(read, StorageReadError)

    async def append_entry(self, belong_to: WorkspaceIdentity, entry: ProgressEntry) -> None:
        def write(conn: sqlite3.Connection) -> None:
            with _transaction(conn):
                last = conn.execute(
                    "SELECT entry_number, last_position FROM progress_entries "
                    f"WHERE {_TOPIC_WHERE} ORDER BY entry_number DESC LIMIT 1",
                    _topic_params(belong_to, entry.topic_id),
                ).fetchone()
                last_number, recorded_until = (0, 0) if last is None else last
                if (
                    entry.entry_number != last_number + 1
                    or entry.first_position != recorded_until + 1
                ):
                    raise TopicConflictError(
                        details={
                            "reason": "progress_not_contiguous",
                            "topic_id": entry.topic_id,
                            "recorded_until": recorded_until,
                        }
                    )
                conn.execute(
                    _INSERT_SQL,
                    (
                        belong_to.owner_user_id,
                        belong_to.workspace_id,
                        *(getattr(entry, column) for column in _ENTRY_COLUMNS),
                    ),
                )

        await self._run(write, StorageWriteError)

    # ========== 内部 ==========

    async def _run[T](self, fn: Callable[[sqlite3.Connection], T], failure: type[DomainError]) -> T:
        return await asyncio.to_thread(self._locked, fn, failure)

    def _locked[T](self, fn: Callable[[sqlite3.Connection], T], failure: type[DomainError]) -> T:
        with self._lock:
            if self._conn is None:
                raise RuntimeError("短期库尚未打开或已经关闭")
            try:
                return fn(self._conn)
            except sqlite3.Error as exc:
                raise failure(str(exc), details={"error_class": type(exc).__name__}) from exc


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


def _topic_params(belong_to: WorkspaceIdentity, topic_id: str) -> tuple[str, str, str]:
    return belong_to.owner_user_id, belong_to.workspace_id, topic_id


def _absolute(end: int, last_number: int) -> int:
    """范围一端的绝对编号：负数从末条编号 ``last_number`` 向前数，``-1`` 是末条。"""
    return last_number + 1 + end if end < 0 else end


def _entry(row: tuple[object, ...]) -> ProgressEntry:
    return ProgressEntry.model_validate(dict(zip(_ENTRY_COLUMNS, row, strict=True)))


__all__ = ["SQLiteShortTermStorage"]
