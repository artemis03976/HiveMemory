"""书库中以 SQLite 保存正式记录的库共用的打开、格式版本与事务。

正式库的数据库是唯一的记录，损坏或认不出时不能删掉重建：打开时只接受自己建的、同一格式版本的
数据库，否则拒绝打开，也不改写原文件。每个库有自己的 application_id，记在文件头里，几个库的
格式版本相同也不会把别的库的文件当作自己的。

同一个数据库只由一个实例打开，遇到占用立即报告，不在事件循环上等锁。打开失败报告为
``StorageOfflineError``，读取失败为 ``StorageReadError``，写入失败为 ``StorageWriteError``。
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from hivememory.core.errors import StorageOfflineError, StorageReadError, StorageWriteError


def open_database(
    path: Path, *, schema: Sequence[str], application_id: int, version: int, resource: str
) -> sqlite3.Connection:
    """打开数据库；新文件按 ``schema`` 建表，记下 ``application_id`` 与 user_version。

    已有的数据库只接受同一个库建的、同一版本的文件。失败时不留下已经取得的连接。
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, isolation_level=None, timeout=0)
    except (OSError, sqlite3.Error) as exc:
        raise StorageOfflineError(details={"resource": resource, "stage": "open"}) from exc
    try:
        _prepare(conn, schema, application_id, version, resource)
    except BaseException:
        conn.close()
        raise
    return conn


@contextmanager
def reading(conn: sqlite3.Connection, resource: str) -> Iterator[sqlite3.Connection]:
    try:
        yield conn
    except sqlite3.Error as exc:
        raise StorageReadError(details={"resource": resource, "stage": "read"}) from exc


@contextmanager
def writing(conn: sqlite3.Connection, resource: str) -> Iterator[sqlite3.Connection]:
    """一个写事务：正常结束才提交，其余情况都回滚，原样传出原因。"""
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
        raise StorageWriteError(details={"resource": resource, "stage": "write"}) from exc


def _prepare(
    conn: sqlite3.Connection,
    schema: Sequence[str],
    application_id: int,
    version: int,
    resource: str,
) -> None:
    try:
        (found_application,) = conn.execute("PRAGMA application_id").fetchone()
        (found,) = conn.execute("PRAGMA user_version").fetchone()
        if (found_application, found) == (0, 0):
            (tables,) = conn.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table'"
            ).fetchone()
            if tables == 0:
                conn.execute("BEGIN IMMEDIATE")
                for statement in schema:
                    conn.execute(statement)
                conn.execute(f"PRAGMA application_id = {application_id}")
                conn.execute(f"PRAGMA user_version = {version}")
                conn.execute("COMMIT")
                return
        if (found_application, found) != (application_id, version):
            raise StorageOfflineError(
                details={
                    "resource": resource,
                    "reason": "unknown_format",
                    "application_id": found_application,
                    "version": found,
                }
            )
    except sqlite3.Error as exc:
        raise StorageOfflineError(details={"resource": resource, "stage": "open"}) from exc


__all__ = ["open_database", "reading", "writing"]
