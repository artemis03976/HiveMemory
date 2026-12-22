"""话题时间线的 SQLite 索引：由原始记录派生、可以随时重建的数据。

- 话题索引以 ``topic_id`` 为键，保存建立记录在原始文件中的位置与长度、建立时间、当前的标题与摘要，
  以及是否写过元信息更新；列出话题时不解析交互正文。
- 交互索引对 ``interaction_id`` 与 ``(topic_id, position)`` 分别保证唯一，保存首次接收时间、原文的
  估算 token 数与该行在原始文件中的起始偏移和含 LF 的长度；按话题取最大位置即得末轮。正文只在原始
  文件中，按范围取计量只读索引。估算量在加入一轮时由 ``estimate_turn_tokens`` 算出，正常追加、补读
  尾部与重建都经过这里，所以三者得到同样的值。另按起始偏移建一个辅助索引，用来找出最后追加的一轮和
  某一轮之后追加的交互；它只加快查找，缺少时查询结果不变，因此不参与判断索引能否接着使用。
- 索引进度记下已经连续完成索引的原始文件前缀长度 ``indexed_offset``、首条建立记录的哈希、进度
  之前至多 4 KiB 原始字节的哈希，以及已经索引的话题数与交互数，供打开时判断索引能否接着使用。首条
  建立记录含完整的 Workspace 归属，它的哈希相同即说明索引出自同一归属的原始记录。
- 近期话题表保存话题池按访问先后排列的话题标识，供重启后接着使用。它不来自原始记录：索引重建时
  随之清空，原文不受影响；它的读写不参与判断索引能否接着使用。

索引格式的版本写在 ``PRAGMA user_version``，独立于原始记录的版本。记录与索引的协调属于
``TopicDirectory``：本模块只保证加入的每条记录与已有的索引不矛盾。
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from hivememory.core.models import Topic, TopicInteraction, estimate_turn_tokens
from hivememory.memory_library.topics.records import TopicMetadataUpdate, TopicRecord

INDEX_VERSION = 3

_SCHEMA = (
    """
    CREATE TABLE progress (
        singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
        first_record_sha256 TEXT NOT NULL,
        indexed_offset INTEGER NOT NULL,
        tail_sha256 TEXT NOT NULL,
        topic_count INTEGER NOT NULL,
        interaction_count INTEGER NOT NULL
    )
    """,
    """
    CREATE TABLE topics (
        topic_id TEXT PRIMARY KEY,
        created_offset INTEGER NOT NULL UNIQUE,
        created_length INTEGER NOT NULL,
        created_at REAL NOT NULL,
        topic_title TEXT NOT NULL,
        topic_summary TEXT NOT NULL,
        named INTEGER NOT NULL DEFAULT 0
    )
    """,
    """
    CREATE TABLE interactions (
        interaction_id TEXT PRIMARY KEY,
        topic_id TEXT NOT NULL REFERENCES topics (topic_id),
        position INTEGER NOT NULL,
        received_at REAL NOT NULL,
        estimated_tokens INTEGER NOT NULL,
        record_offset INTEGER NOT NULL,
        record_length INTEGER NOT NULL,
        UNIQUE (topic_id, position)
    )
    """,
    """
    CREATE TABLE recent_topics (
        rank INTEGER PRIMARY KEY,
        topic_id TEXT NOT NULL UNIQUE
    )
    """,
    "CREATE INDEX interactions_by_offset ON interactions (record_offset)",
)
_TABLES = {"progress", "topics", "interactions", "recent_topics"}

# 话题行连同从末轮取得的轮数与末轮的首次接收时间；位置从 1 连续递增，末轮的位置即轮数。
_TOPIC_SELECT = """
    SELECT
        t.topic_id, t.created_offset, t.created_length, t.created_at, t.topic_title, t.topic_summary,
        t.named, last.position, last.received_at
    FROM topics AS t
    LEFT JOIN interactions AS last ON last.interaction_id = (
        SELECT i.interaction_id FROM interactions AS i
        WHERE i.topic_id = t.topic_id ORDER BY i.position DESC LIMIT 1
    )
"""
_INTERACTION_SELECT = """
    SELECT interaction_id, topic_id, position, received_at, estimated_tokens, record_offset,
        record_length
    FROM interactions
"""


@dataclass(frozen=True)
class IndexProgress:
    """索引进度：覆盖到原始文件的哪里，以及判断它还能否接着使用的两处哈希与两种行数。"""

    first_record_sha256: str
    indexed_offset: int
    tail_sha256: str
    topic_count: int
    interaction_count: int


@dataclass(frozen=True)
class TopicRow:
    """话题索引的一行；``interaction_count`` 与 ``last_received_at`` 取自时间线的末轮。

    ``named`` 表示写过元信息更新：命名写成过一次，标题与摘要就不再是建立时的初始值。
    """

    topic_id: str
    created_offset: int
    created_length: int
    created_at: float
    topic_title: str
    topic_summary: str
    named: bool
    interaction_count: int
    last_received_at: float | None


@dataclass(frozen=True)
class InteractionRow:
    """交互索引的一行：时间线赋予的归属、位置与首次接收时间，原文的估算 token 数，以及原文在文件中的
    位置。"""

    interaction_id: str
    topic_id: str
    position: int
    received_at: float
    estimated_tokens: int
    offset: int
    length: int


class TopicIndex:
    """``topics.db`` 的读写。连接处于自动提交模式，写入只在 ``transaction`` 中进行。"""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection

    @classmethod
    def create(cls, path: Path) -> TopicIndex:
        """在 ``path`` 新建一份空索引；进度在第一次 ``set_progress`` 时写入。"""
        index = cls(sqlite3.connect(path, isolation_level=None))
        with index.transaction():
            for statement in _SCHEMA:
                index._connection.execute(statement)
            index._connection.execute(f"PRAGMA user_version = {INDEX_VERSION}")
        return index

    @classmethod
    def open(cls, path: Path) -> TopicIndex | None:
        """打开已有的索引。

        文件不存在、版本或表结构不符、没有可读的进度或文件已经损坏时返回 ``None``，由调用方从原始
        记录重建；权限、空间与 I/O 等读写故障照常抛出 ``sqlite3.OperationalError``。
        """
        if not path.exists():
            return None
        index = cls(sqlite3.connect(path, isolation_level=None))
        try:
            usable = index._has_current_layout() and index.progress is not None
        except sqlite3.OperationalError:
            index.close()
            raise
        except sqlite3.DatabaseError:
            usable = False
        if not usable:
            index.close()
            return None
        return index

    def _has_current_layout(self) -> bool:
        (version,) = self._connection.execute("PRAGMA user_version").fetchone()
        tables = {
            name
            for (name,) in self._connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        return bool(version == INDEX_VERSION and tables == _TABLES)

    def close(self) -> None:
        self._connection.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """一个写事务：正常结束时提交，抛出异常时回滚。"""
        self._connection.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._connection.execute("ROLLBACK")
            raise
        self._connection.execute("COMMIT")

    @property
    def progress(self) -> IndexProgress | None:
        row = self._connection.execute(
            "SELECT first_record_sha256, indexed_offset, tail_sha256, topic_count, "
            "interaction_count FROM progress"
        ).fetchone()
        return None if row is None else IndexProgress(*row)

    def set_progress(self, progress: IndexProgress) -> None:
        """记下新的进度；与它覆盖的记录在同一个事务中提交。"""
        self._connection.execute(
            "INSERT OR REPLACE INTO progress VALUES (1, ?, ?, ?, ?, ?)",
            (
                progress.first_record_sha256,
                progress.indexed_offset,
                progress.tail_sha256,
                progress.topic_count,
                progress.interaction_count,
            ),
        )

    def row_counts(self) -> tuple[int, int]:
        """索引中实际的话题行数与交互行数。"""
        topics, interactions = self._connection.execute(
            "SELECT (SELECT COUNT(*) FROM topics), (SELECT COUNT(*) FROM interactions)"
        ).fetchone()
        return topics, interactions

    def add(self, record: TopicRecord, offset: int, length: int) -> None:
        """把从 ``offset`` 起、长 ``length`` 字节的一条记录加入索引。

        每个话题只建立一次，交互与元信息更新只指向已经建立的话题；交互标识不重复，各话题的位置从
        1 连续递增。记录与已有索引矛盾时抛出 ``ValueError``，不加入。
        """
        if isinstance(record, Topic):
            if self.topic(record.topic_id) is not None:
                raise ValueError("topic is created twice")
            self._connection.execute(
                "INSERT INTO topics VALUES (?, ?, ?, ?, ?, ?, 0)",
                (
                    record.topic_id,
                    offset,
                    length,
                    record.created_at,
                    record.topic_title,
                    record.topic_summary,
                ),
            )
        elif isinstance(record, TopicInteraction):
            topic = self.topic(record.topic_id)
            if topic is None:
                raise ValueError("interaction targets a topic that is not created")
            if self.interaction(record.interaction.interaction_id) is not None:
                raise ValueError("interaction is recorded twice")
            if record.position != topic.interaction_count + 1:
                raise ValueError("interaction positions must increase by one within a topic")
            self._connection.execute(
                "INSERT INTO interactions VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    record.interaction.interaction_id,
                    record.topic_id,
                    record.position,
                    record.received_at,
                    estimate_turn_tokens(record.interaction.turn_events),
                    offset,
                    length,
                ),
            )
        elif isinstance(record, TopicMetadataUpdate):
            updated = self._connection.execute(
                "UPDATE topics SET topic_title = ?, topic_summary = ?, named = 1 WHERE topic_id = ?",
                (record.topic_title, record.topic_summary, record.topic_id),
            )
            if updated.rowcount == 0:
                raise ValueError("metadata update targets a topic that is not created")

    def topic(self, topic_id: str) -> TopicRow | None:
        row = self._connection.execute(
            f"{_TOPIC_SELECT} WHERE t.topic_id = ?", (topic_id,)
        ).fetchone()
        return None if row is None else _topic_row(row)

    def topics(self) -> list[TopicRow]:
        """全部话题，按建立顺序（建立记录在原始文件中的先后）。"""
        rows = self._connection.execute(f"{_TOPIC_SELECT} ORDER BY t.created_offset")
        return [_topic_row(row) for row in rows]

    def interaction(self, interaction_id: str) -> InteractionRow | None:
        row = self._connection.execute(
            f"{_INTERACTION_SELECT} WHERE interaction_id = ?", (interaction_id,)
        ).fetchone()
        return None if row is None else InteractionRow(*row)

    def last_interaction_id(self) -> str | None:
        """原始文件中最后一条交互记录的交互标识；还没有交互时为 ``None``。"""
        row = self._connection.execute(
            "SELECT interaction_id FROM interactions ORDER BY record_offset DESC LIMIT 1"
        ).fetchone()
        return None if row is None else str(row[0])

    def topics_changed_after(self, after_offset: int) -> list[TopicRow]:
        """在原始文件中起始偏移大于 ``after_offset`` 的交互所属的话题，每个话题一行。

        按各话题在这段中最后一轮的先后排列；行中的轮数与末轮接收时间仍取话题当前的末轮。开销与偏移之后
        的交互数成正比，不随交互索引的总行数增长。
        """
        # 先单独取出偏移之后的交互再分组：直接在 interactions 上按 topic_id 分组时，查询规划会为了省去
        # 分组排序改用 (topic_id, position) 索引扫完整张表。MATERIALIZED 让这一步独立选用按偏移的索引；
        # 辅助索引缺少时退回扫描，结果不变。
        rows = self._connection.execute(
            "WITH added AS MATERIALIZED ("
            "SELECT topic_id, record_offset FROM interactions WHERE record_offset > ?"
            f") {_TOPIC_SELECT} JOIN ("
            "SELECT topic_id, MAX(record_offset) AS last_offset FROM added GROUP BY topic_id"
            ") AS changed ON changed.topic_id = t.topic_id ORDER BY changed.last_offset",
            (after_offset,),
        )
        return [_topic_row(row) for row in rows]

    def interactions(self, topic_id: str, first: int, last: int) -> list[InteractionRow]:
        """话题中位置在 ``first`` 到 ``last`` 之间（含两端）的交互，按位置递增。"""
        rows = self._connection.execute(
            f"{_INTERACTION_SELECT} WHERE topic_id = ? AND position BETWEEN ? AND ? "
            "ORDER BY position",
            (topic_id, first, last),
        )
        return [InteractionRow(*row) for row in rows]

    def recent_topic_ids(self) -> list[str]:
        """近期话题表中的话题标识，从最久未访问到最近访问。"""
        rows = self._connection.execute("SELECT topic_id FROM recent_topics ORDER BY rank")
        return [topic_id for (topic_id,) in rows]

    def replace_recent_topic_ids(self, topic_ids: Sequence[str]) -> None:
        """在一个事务中整体替换近期话题表，``topic_ids`` 从最久未访问到最近访问。"""
        with self.transaction():
            self._connection.execute("DELETE FROM recent_topics")
            self._connection.executemany(
                "INSERT INTO recent_topics VALUES (?, ?)", enumerate(topic_ids)
            )


def _topic_row(
    row: tuple[str, int, int, float, str, str, int, int | None, float | None],
) -> TopicRow:
    topic_id, created_offset, created_length, created_at, title, summary, named, last, received = (
        row
    )
    return TopicRow(
        topic_id=topic_id,
        created_offset=created_offset,
        created_length=created_length,
        created_at=created_at,
        topic_title=title,
        topic_summary=summary,
        named=bool(named),
        interaction_count=last or 0,
        last_received_at=received,
    )


__all__ = ["INDEX_VERSION", "IndexProgress", "InteractionRow", "TopicIndex", "TopicRow"]
