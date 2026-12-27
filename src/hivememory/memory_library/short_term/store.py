"""ShortTermMemoryStore：话题进展的持久化。

一个 SQLite 文件只保存进展条目，每条一行，以 ``(topic_id, entry_number)`` 定位，同一行记下所属
Workspace。没有进展的话题没有行，不另设话题表或进度表。话题标识在全库唯一，一个话题的进展属于
写下第一条时给出的 Workspace，之后的读写都先核对它，不符时拒绝，不当作没有进展。

每个操作都在一次同步调用内完成，中间不让出事件循环。追加在写事务里先读末条再插入，两次追加同一
末端只有一次成功。打开、读写失败照常报告存储错误，不当作没有进展。
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable, Collection, Sequence
from pathlib import Path

from hivememory.core.errors import StorageOfflineError, TopicConflictError, WorkspaceMismatchError
from hivememory.core.models import WorkspaceIdentity
from hivememory.infrastructure.sqlite_database import open_database, reading, writing
from hivememory.memory_library.short_term.models import ProgressEntry
from hivememory.memory_library.topics.models import TopicInteraction

_RESOURCE = "short_term"

# 进展库的格式版本，记在数据库的 user_version 中。认不出的数据库不打开，也不改写。
_FORMAT_VERSION = 1

# 文件头里认出这是进展库的标记（ASCII "HMst"）。
_APPLICATION_ID = 0x484D7374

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

_TAIL_COLUMNS = f"topic_id, {', '.join(_OWNER_COLUMNS)}, entry_number, last_position"

# 单个话题的末条：沿主键 (topic_id, entry_number) 从尾部取一条，不经过它的其余进展。
_SELECT_TAIL = (
    f"SELECT {_TAIL_COLUMNS} FROM progress_entries WHERE topic_id = ? "
    "ORDER BY entry_number DESC LIMIT 1"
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
        self._conn = open_database(
            self._path,
            schema=(_SCHEMA,),
            application_id=_APPLICATION_ID,
            version=_FORMAT_VERSION,
            resource=_RESOURCE,
        )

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

        with writing(self._connection(), _RESOURCE) as conn:
            # 取得写入权之后再看末条：写作期间别人可能已经接上了同一末端。
            tail = _tail(conn, workspace, topic_id)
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
        with reading(self._connection(), _RESOURCE) as conn:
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
        with reading(self._connection(), _RESOURCE) as conn:
            if (first is not None and first < 0) or (last is not None and last < 0):
                # 两个负端点共用这一次读到的末条编号，归属也在这里核对过。
                tail = _tail(conn, workspace, topic_id)
                if tail is None:
                    return ()
                first, last = _absolute(first, tail[0]), _absolute(last, tail[0])
                owner_checked = True
            else:
                owner_checked = False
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
            if not owner_checked:
                _require_owner(row[: len(_OWNER_COLUMNS)], workspace)
            values = row[len(_OWNER_COLUMNS) :]
            entries.append(
                ProgressEntry.model_validate(dict(zip(_ENTRY_COLUMNS, values, strict=True)))
            )
        return tuple(entries)

    def _connection(self) -> sqlite3.Connection:
        if self._conn is None:
            raise StorageOfflineError(details={"resource": _RESOURCE, "reason": "not_open"})
        return self._conn


def _tail(
    conn: sqlite3.Connection, workspace: WorkspaceIdentity, topic_id: str
) -> tuple[int, int] | None:
    """一个话题末条的编号与覆盖到的位置；核对归属之后才交付，没有进展时为 ``None``。"""
    row = conn.execute(_SELECT_TAIL, (topic_id,)).fetchone()
    if row is None:
        return None
    _, *owner, number, last_position = row
    _require_owner(owner, workspace)
    return number, last_position


def _tails(
    conn: sqlite3.Connection, workspace: WorkspaceIdentity, topic_ids: Collection[str]
) -> dict[str, tuple[int, int]]:
    """各话题末条的编号与覆盖到的位置，一次查询、每个话题定位一次末端；核对归属之后才交付。"""
    wanted = list(dict.fromkeys(topic_ids))
    if len(wanted) == 1:
        tail = _tail(conn, workspace, wanted[0])
        return {} if tail is None else {wanted[0]: tail}
    values = ", ".join("(?)" for _ in wanted)
    rows = conn.execute(
        f"WITH wanted(topic_id) AS (VALUES {values}) "
        f"SELECT {', '.join(f'p.{column}' for column in _TAIL_COLUMNS.split(', '))} "
        "FROM wanted AS w JOIN progress_entries AS p "
        "ON p.topic_id = w.topic_id AND p.entry_number = ("
        "SELECT e.entry_number FROM progress_entries AS e "
        "WHERE e.topic_id = w.topic_id ORDER BY e.entry_number DESC LIMIT 1)",
        wanted,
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
