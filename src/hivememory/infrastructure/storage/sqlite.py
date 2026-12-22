"""SQLite 写事务。连接的创建、配置与关闭由各存储实现负责。"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[None]:
    """在 isolation_level=None 的连接上立即取得写锁，成功时提交，执行或提交失败时回滚。"""
    # 先取得写事务，开启失败时不能回滚调用方已有的事务。
    conn.execute("BEGIN IMMEDIATE")
    # 连接上下文也会处理 COMMIT 失败后仍然持有的事务。
    with conn:
        yield
