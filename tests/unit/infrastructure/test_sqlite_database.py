"""SQLite 记录文件：新文件建表并记下格式，认不出的文件拒绝打开且不改写；写事务只在正常结束时提交，SQLite 的失败报告为存储错误。

使用临时目录中的真实 SQLite 文件。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from hivememory.core.errors import StorageOfflineError, StorageReadError, StorageWriteError
from hivememory.infrastructure.sqlite_database import open_database, reading, writing

SCHEMA = ("CREATE TABLE notes (id INTEGER PRIMARY KEY, text TEXT NOT NULL)",)
APPLICATION_ID = 0x54455354
VERSION = 1


def _open(path: Path, *, application_id: int = APPLICATION_ID) -> sqlite3.Connection:
    return open_database(
        path, schema=SCHEMA, application_id=application_id, version=VERSION, resource="notes"
    )


@pytest.fixture
def db_path(tmp_path) -> Path:
    return tmp_path / "notes" / "notes.db"


def _notes(conn: sqlite3.Connection) -> list[str]:
    return [text for (text,) in conn.execute("SELECT text FROM notes ORDER BY id")]


def test_a_new_file_is_created_and_opened_again_with_its_records(db_path):
    conn = _open(db_path)
    with writing(conn, "notes"):
        conn.execute("INSERT INTO notes (text) VALUES ('第一条')")
    conn.close()

    again = _open(db_path)
    assert _notes(again) == ["第一条"]
    again.close()


def _foreign_tables(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE someone_else (id INTEGER)")
    conn.commit()
    conn.close()


def _other_version(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.execute(f"PRAGMA application_id = {APPLICATION_ID}")
    conn.execute("PRAGMA user_version = 99")
    conn.close()


def _other_application(path: Path) -> None:
    _open(path, application_id=APPLICATION_ID + 1).close()


@pytest.mark.parametrize(
    "prepare",
    [
        lambda path: path.write_bytes(b"not a database" * 100),
        _foreign_tables,
        _other_version,
        _other_application,
    ],
    ids=["not-a-database", "unknown-tables", "other-version", "other-application"],
)
def test_a_file_it_does_not_recognize_is_not_opened(db_path, prepare):
    """不是数据库、表不是它建的、格式版本不同或是另一种存储建的，都拒绝打开，原文件不变。"""
    db_path.parent.mkdir(parents=True)
    prepare(db_path)
    before = db_path.read_bytes()

    with pytest.raises(StorageOfflineError):
        _open(db_path)

    assert db_path.read_bytes() == before


def test_an_unusable_location_is_reported_as_offline(tmp_path):
    (tmp_path / "notes").write_text("这个位置不是目录", encoding="utf-8")

    with pytest.raises(StorageOfflineError):
        _open(tmp_path / "notes" / "notes.db")


def test_a_write_is_kept_only_when_its_block_completes(db_path):
    """块内抛出的原因原样传出，已经执行的语句随之撤销。"""
    conn = _open(db_path)

    with pytest.raises(LookupError, match="中途放弃"):
        with writing(conn, "notes"):
            conn.execute("INSERT INTO notes (text) VALUES ('不该留下')")
            raise LookupError("中途放弃")
    with writing(conn, "notes"):
        conn.execute("INSERT INTO notes (text) VALUES ('留下')")

    assert _notes(conn) == ["留下"]
    conn.close()


@pytest.mark.parametrize(
    ("block", "error"),
    [(reading, StorageReadError), (writing, StorageWriteError)],
    ids=["reading", "writing"],
)
def test_sqlite_failures_are_reported_as_storage_errors(db_path, block, error):
    conn = _open(db_path)

    with pytest.raises(error):
        with block(conn, "notes"):
            conn.execute("SELECT * FROM missing_table")

    assert not conn.in_transaction
    conn.close()
