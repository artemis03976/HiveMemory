"""SQLite 写事务的加锁时机、错误传播与连接复用。"""

import sqlite3
from contextlib import closing

import pytest

from hivememory.infrastructure.storage.sqlite import transaction


def test_transaction_reserves_the_write_lock_before_the_first_statement(tmp_path):
    path = tmp_path / "records.db"
    with (
        closing(sqlite3.connect(path, isolation_level=None)) as writer,
        closing(sqlite3.connect(path, isolation_level=None, timeout=0)) as other,
    ):
        with transaction(writer):
            with pytest.raises(sqlite3.OperationalError) as error:
                other.execute("BEGIN IMMEDIATE")
            assert error.value.sqlite_errorcode == sqlite3.SQLITE_BUSY


def test_sqlite_automatic_rollback_preserves_the_original_error_and_connection():
    with closing(sqlite3.connect(":memory:", isolation_level=None)) as conn:
        conn.execute("CREATE TABLE records (id INTEGER PRIMARY KEY)")
        with pytest.raises(sqlite3.IntegrityError):
            with transaction(conn):
                conn.execute("INSERT INTO records VALUES (1)")
                conn.execute("INSERT OR ROLLBACK INTO records VALUES (1)")

        with transaction(conn):
            conn.execute("INSERT INTO records VALUES (2)")
        assert conn.execute("SELECT id FROM records").fetchall() == [(2,)]
