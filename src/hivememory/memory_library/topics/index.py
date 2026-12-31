"""话题库的 SQLite 索引：只保存能由各话题文件恢复的定位信息，不保存原文。

话题行记录归属、末位，以及它的文件已经连续核对并纳入索引到哪个字节（``indexed_offset``）；
交互行记录一轮在所属文件中的位置。索引项与 ``indexed_offset`` 总在同一个事务中提交，因此索引
可以落后于原文，不会超前。

补读的行先登记到临时表，全部文件读完再一起判定冲突：两份原文同时声称收下同一轮时，结论不能取决
于先读到哪一份。
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

from hivememory.core.models import WorkspaceIdentity
from hivememory.memory_library.topics.models import Topic, TopicInteraction

logger = logging.getLogger(__name__)

INDEX_VERSION = 1

_SCHEMA = (
    """CREATE TABLE topics (
        topic_id TEXT PRIMARY KEY,
        owner_user_id TEXT NOT NULL,
        workspace_key TEXT NOT NULL,
        workspace_id TEXT NOT NULL,
        last_position INTEGER NOT NULL,
        indexed_offset INTEGER NOT NULL
    )""",
    """CREATE TABLE interactions (
        interaction_id TEXT PRIMARY KEY,
        topic_id TEXT NOT NULL,
        position INTEGER NOT NULL,
        received_at REAL NOT NULL,
        line_offset INTEGER NOT NULL,
        line_length INTEGER NOT NULL,
        UNIQUE (topic_id, position)
    )""",
)
# 只在一次补读的事务中存在；同一话题内重复的交互标识由唯一约束拒绝。
_PENDING_SCHEMA = """CREATE TEMP TABLE pending (
    interaction_id TEXT NOT NULL,
    topic_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    received_at REAL NOT NULL,
    line_offset INTEGER NOT NULL,
    line_length INTEGER NOT NULL,
    PRIMARY KEY (interaction_id, topic_id)
)"""
# 确认数据库文件自身损坏的错误码；锁、权限与读写故障不在其中。
_DAMAGED = {sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB}


class TopicRow(NamedTuple):
    workspace_identity: WorkspaceIdentity
    last_position: int
    indexed_offset: int


class InteractionRow(NamedTuple):
    """一轮在所属话题文件中的位置，偏移与长度以字节计，长度含行尾的 LF。"""

    interaction_id: str
    topic_id: str
    position: int
    received_at: float
    line_offset: int
    line_length: int


class Conflict(NamedTuple):
    """一个话题从 ``line_offset`` 起不能纳入索引，因为这一行的交互标识已归别处，或归属无法判明。"""

    topic_id: str
    line_offset: int
    # 这一行与它之后已经核对过、同样没有纳入索引的交互。
    interaction_ids: tuple[str, ...]


class TopicIndex:
    """索引的读写；连接处于自动提交模式，写入都在 ``transaction`` 中进行。"""

    def __init__(self, path: Path) -> None:
        # 目录由存储独占，索引仍被占用就是异常：立即报告，不在事件循环上等锁。
        self._connection = sqlite3.connect(path, isolation_level=None, timeout=0)

    @classmethod
    def create(cls, path: Path) -> TopicIndex:
        """新建一份空索引；同名的旧文件须先由调用方移除。"""
        index = cls(path)
        try:
            index._configure()
            with index.transaction():
                for statement in _SCHEMA:
                    index._connection.execute(statement)
                index._connection.execute(f"PRAGMA user_version = {INDEX_VERSION}")
        except BaseException:
            index.close()
            raise
        return index

    @classmethod
    def open(cls, path: Path) -> TopicIndex | None:
        """打开已有的索引；缺失、版本或表结构不符、确认损坏时返回 ``None``，由调用方重建。

        权限、锁与读写故障照常抛出：此时索引未必有问题，不能据此重建。
        """
        if not path.exists():
            return None
        index = cls(path)
        try:
            reason = index._unusable_reason()
            if reason is None:
                index._configure()
                return index
        except sqlite3.DatabaseError as exc:
            if not _is_damaged(exc):
                index.close()
                raise
            reason = "damaged"
        except BaseException:
            index.close()
            raise
        index.close()
        logger.warning("话题索引不可用: reason=%s", reason)
        return None

    def close(self) -> None:
        self._connection.close()

    def _configure(self) -> None:
        # 异常退出时可以少掉最近几笔提交，但每笔提交要么完整、要么不存在；少掉的部分由原文补回。
        self._connection.execute("PRAGMA journal_mode = WAL")
        self._connection.execute("PRAGMA synchronous = NORMAL")

    def _unusable_reason(self) -> str | None:
        """逐页检查只读索引自身，耗时随索引大小增长，与原文大小无关。"""
        [(version,)] = self._connection.execute("PRAGMA user_version")
        if version != INDEX_VERSION:
            return "version_mismatch"
        tables = self._connection.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL")
        if {sql for (sql,) in tables} != set(_SCHEMA):
            return "schema_mismatch"
        [(result,)] = self._connection.execute("PRAGMA quick_check(1)")
        return None if result == "ok" else "damaged"

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """立即取得写锁；正常结束时提交，否则回滚。"""
        self._connection.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._connection.execute("COMMIT")
        except BaseException:
            # 部分错误会让 SQLite 自行回滚，此时已经没有事务可以撤销。
            if self._connection.in_transaction:
                self._connection.execute("ROLLBACK")
            raise

    # ---- 查询 ----

    def indexed_offsets(self) -> dict[str, int]:
        """全部话题的 ``indexed_offset``，供开库时与文件长度比较。"""
        return dict(self._connection.execute("SELECT topic_id, indexed_offset FROM topics"))

    def topic(self, topic_id: str) -> TopicRow | None:
        row = self._connection.execute(
            "SELECT owner_user_id, workspace_key, workspace_id, last_position, indexed_offset"
            " FROM topics WHERE topic_id = ?",
            (topic_id,),
        ).fetchone()
        if row is None:
            return None
        owner_user_id, workspace_key, workspace_id, last_position, indexed_offset = row
        workspace = WorkspaceIdentity(
            owner_user_id=owner_user_id, workspace_key=workspace_key, workspace_id=workspace_id
        )
        return TopicRow(workspace, last_position, indexed_offset)

    def interaction(self, interaction_id: str) -> InteractionRow | None:
        row = self._connection.execute(
            "SELECT * FROM interactions WHERE interaction_id = ?", (interaction_id,)
        ).fetchone()
        return None if row is None else InteractionRow(*row)

    def interaction_at(self, topic_id: str, position: int) -> InteractionRow | None:
        row = self._connection.execute(
            "SELECT * FROM interactions WHERE topic_id = ? AND position = ?", (topic_id, position)
        ).fetchone()
        return None if row is None else InteractionRow(*row)

    def interactions_between(self, topic_id: str, first: int, last: int) -> list[InteractionRow]:
        """话题中位置在首末之间（都包含）的已索引交互，按位置排列；不保证没有缺位。"""
        rows = self._connection.execute(
            "SELECT * FROM interactions WHERE topic_id = ? AND position BETWEEN ? AND ?"
            " ORDER BY position",
            (topic_id, first, last),
        )
        return [InteractionRow(*row) for row in rows]

    def timeline_owners(self) -> tuple[WorkspaceIdentity, ...]:
        """有交互的话题所属的全部归属，每个归属一次；空话题不算。"""
        rows = self._connection.execute(
            "SELECT DISTINCT owner_user_id, workspace_key, workspace_id FROM topics"
            " WHERE last_position > 0"
        )
        return tuple(
            WorkspaceIdentity(owner_user_id=user, workspace_key=key, workspace_id=workspace)
            for user, key, workspace in rows
        )

    def timeline_positions(self, workspace: WorkspaceIdentity) -> dict[str, int]:
        """这一归属下有交互的话题及其末位；空话题不列出。"""
        rows = self._connection.execute(
            "SELECT topic_id, last_position FROM topics"
            " WHERE owner_user_id = ? AND workspace_key = ? AND workspace_id = ?"
            " AND last_position > 0",
            (workspace.owner_user_id, workspace.workspace_key, workspace.workspace_id),
        )
        return dict(rows)

    def timeline_ends(
        self, workspace: WorkspaceIdentity, *, after: int | None, include: tuple[str, ...]
    ) -> tuple[int, dict[str, int]]:
        """这一归属下有交互的话题及其末位，连同此刻交互行的上界。

        ``after`` 为空时列出全部；否则只列出 ``after`` 之后到上界之间新增过交互行的话题，以及
        ``include`` 中属于这一归属的话题。交互行只增不删，``rowid`` 随登记先后递增，只用来划分
        两次查询之间新增的行，与话题内的先后无关。
        """
        [(upper,)] = self._connection.execute("SELECT COALESCE(MAX(rowid), 0) FROM interactions")
        if after == upper and not include:
            return upper, {}
        query = (
            "SELECT topic_id, last_position FROM topics"
            " WHERE owner_user_id = ? AND workspace_key = ? AND workspace_id = ?"
            " AND last_position > 0"
        )
        params: list[str | int] = [
            workspace.owner_user_id,
            workspace.workspace_key,
            workspace.workspace_id,
        ]
        if after is not None:
            grown = "topic_id IN (SELECT topic_id FROM interactions WHERE rowid > ? AND rowid <= ?)"
            params += [after, upper]
            if include:
                listed = ", ".join("?" for _ in include)
                grown = f"({grown} OR topic_id IN ({listed}))"
                params += include
            query += f" AND {grown}"
        return upper, dict(self._connection.execute(query, params))

    # ---- 写入 ----

    def add_topic(self, topic: Topic, end: int) -> None:
        """登记一个空话题；``end`` 是建立行的 LF 之后的偏移。"""
        workspace = topic.workspace_identity
        self._connection.execute(
            "INSERT INTO topics VALUES (?, ?, ?, ?, 0, ?)",
            (
                topic.topic_id,
                workspace.owner_user_id,
                workspace.workspace_key,
                workspace.workspace_id,
                end,
            ),
        )

    def add_interaction(self, record: TopicInteraction, offset: int, length: int) -> None:
        """登记写成的一轮，并把话题的末位与 ``indexed_offset`` 推进到这一行之后。"""
        self._connection.execute(
            "INSERT INTO interactions VALUES (?, ?, ?, ?, ?, ?)", _row(record, offset, length)
        )
        self._advance(record.topic_id, record.position, offset + length)

    def _advance(self, topic_id: str, position: int, end: int) -> None:
        self._connection.execute(
            "UPDATE topics SET last_position = ?, indexed_offset = ? WHERE topic_id = ?",
            (position, end, topic_id),
        )

    # ---- 补读 ----

    def begin_pending(self) -> None:
        """在当前事务中开始一次补读。"""
        self._connection.execute(_PENDING_SCHEMA)

    def add_pending(self, record: TopicInteraction, offset: int, length: int) -> bool:
        """登记补读到的一轮；同一话题已经登记过这个交互标识时返回 ``False``。"""
        added = self._connection.execute(
            "INSERT OR IGNORE INTO pending VALUES (?, ?, ?, ?, ?, ?)", _row(record, offset, length)
        )
        return added.rowcount == 1

    def settle_pending(self) -> list[Conflict]:
        """把补读到的行并入索引，返回因为交互标识冲突而停下的话题。

        标识已在索引中时保留原归属，只停下补读的一方；几个话题在这次补读中同时声称收下它时全部停下。
        每个话题只并入第一处冲突之前的行。
        """
        stops = self._connection.execute("""
            SELECT topic_id, MIN(position), MIN(line_offset) FROM pending AS mine
            WHERE EXISTS (
                SELECT 1 FROM interactions WHERE interaction_id = mine.interaction_id
            ) OR EXISTS (
                SELECT 1 FROM pending AS other
                WHERE other.interaction_id = mine.interaction_id
                AND other.topic_id != mine.topic_id
            )
            GROUP BY topic_id
            """).fetchall()
        conflicts = []
        for topic_id, position, offset in stops:
            left_out = self._connection.execute(
                "DELETE FROM pending WHERE topic_id = ? AND position >= ? RETURNING interaction_id",
                (topic_id, position),
            ).fetchall()
            conflicts.append(Conflict(topic_id, offset, tuple(row[0] for row in left_out)))
        self._connection.execute("INSERT INTO interactions SELECT * FROM pending")
        ends = self._connection.execute(
            "SELECT topic_id, MAX(position), MAX(line_offset + line_length) FROM pending"
            " GROUP BY topic_id"
        ).fetchall()
        for topic_id, position, end in ends:
            self._advance(topic_id, position, end)
        self._connection.execute("DROP TABLE pending")
        return conflicts


def remove_index(path: Path) -> None:
    """移除索引文件，连同异常退出时可能留下的日志；旧日志不能套用到新建的索引上。"""
    for suffix in ("", "-wal", "-shm", "-journal"):
        path.with_name(path.name + suffix).unlink(missing_ok=True)


def _row(record: TopicInteraction, offset: int, length: int) -> InteractionRow:
    return InteractionRow(
        record.interaction.interaction_id,
        record.topic_id,
        record.position,
        record.received_at,
        offset,
        length,
    )


def _is_damaged(exc: sqlite3.DatabaseError) -> bool:
    # 低八位是主错误码，其余位区分同一类错误的具体位置。
    return getattr(exc, "sqlite_errorcode", 0) & 0xFF in _DAMAGED


__all__ = ["Conflict", "InteractionRow", "TopicIndex", "TopicRow", "remove_index"]
