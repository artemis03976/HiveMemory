"""一个 Workspace 的话题目录：原始记录与索引的协调，由文件存储在内部使用。

目录中有两份文件：只追加的原始记录 ``records.jsonl`` 是唯一的事实来源；SQLite 索引 ``topics.db`` 由
原始记录派生，缺失、损坏或不可信时从原始记录重建。``TopicDirectory`` 是两者唯一的读写入口，确认写入、恢复与
重建都在这里协调。写入的内容已经由调用方确定：它不判断重交、不分配位置，只保证写下的记录与已有的索引
不矛盾，并如实报告有没有写成。

索引中另有一张近期话题表，供话题池在重启后接着使用；它不是原始记录的一部分，索引重建时清空。

一次写入依次完成三步，每一步成功才进行下一步：

1. 向原始文件追加完整的一行并同步落盘；
2. 在同一个 SQLite 事务中更新索引项与索引进度；
3. 事务提交之后才向调用方确认成功。

原始记录同步成功之后，即使索引没有更新，这条记录仍然有效：下一次读写之前先从索引进度起补上原始
文件中尚未索引的完整记录，再回答，不把索引未命中当作从未写入，也不为回滚索引截掉完整的原文。只有文件
末尾没有 LF 的残行会被清除。

本模块沿用单机、单进程基线：同一时间只有一个 ``TopicDirectory`` 打开同一目录；它只在打开它的线程中使用
（SQLite 连接属于这个线程），读写因此依次进行。
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
import sys
from collections.abc import Callable, Sequence
from contextlib import closing
from pathlib import Path
from typing import BinaryIO, TypeVar

from hivememory.core.errors import (
    ResourceUnavailableError,
    StorageReadError,
    StorageWriteError,
    WorkspaceMismatchError,
)
from hivememory.core.models import (
    InteractionMeasure,
    Topic,
    TopicInteraction,
    TopicOverview,
    WorkspaceIdentity,
)
from hivememory.memory_library.topics.index import (
    IndexProgress,
    InteractionRow,
    TopicIndex,
    TopicRow,
)
from hivememory.memory_library.topics.records import (
    RecordFile,
    TopicRecord,
    decode_record,
    encode_record,
)
from hivememory.memory_library.topics.store import RECENT_TOPICS_STAGE

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

logger = logging.getLogger(__name__)

RECORDS_FILE = "records.jsonl"
INDEX_FILE = "topics.db"
# 重建在这个临时文件中进行，全部验证通过后才替换索引；中断留下的临时文件在下一次重建前删除。
_REBUILD_FILE = "topics.db.rebuild"
_LOCK_FILE = "store.lock"
# 索引进度之前参与哈希的原始字节数上限。
_TAIL_HASH_BYTES = 4096

_T = TypeVar("_T")
_R = TypeVar("_R", Topic, TopicInteraction)
# 原始文件的偏移从 0 起：严格大于它的就是全部记录。
_BEFORE_FIRST_RECORD = -1


class _IndexMismatchError(Exception):
    """索引指向的原文与索引不符：种类、标识、归属、位置或首次接收时间对不上，或位置缺失。"""


class TopicDirectory:
    """一个 Workspace 的原始记录与索引，以 ``create`` 建立或 ``open`` 打开，用完 ``close``。

    写入失败时抛出 ``StorageWriteError``，``details`` 写明失败的一步（``stage``：``append``、
    ``sync`` 或 ``index``）与记录是否可能已经写成（``record_may_be_written``）。
    """

    def __init__(
        self,
        path: Path,
        workspace: WorkspaceIdentity,
        lock: _DirectoryLock,
        records: RecordFile,
        first_line: bytes,
    ) -> None:
        self._path = path
        self._workspace = workspace
        self._lock = lock
        self._records = records
        self._first_record_sha256 = _sha256(first_line)
        # 为空表示上一次读写失败或尚未恢复：下一次读写之前先恢复索引。
        self._index: TopicIndex | None = None

    # ========== 打开与关闭 ==========

    @classmethod
    def create(cls, path: Path, topic: Topic) -> TopicDirectory:
        """在尚不存在的目录中建库，以 ``topic`` 为首条建立记录，它的归属就是这个目录的归属。

        首条记录写完之前失败时保留现场：报告说记录可能已经写成时，``open`` 之后即可读到这个话题。
        """
        path.mkdir(parents=True)
        lock = _DirectoryLock(path)
        records: RecordFile | None = None
        try:
            records = RecordFile(path / RECORDS_FILE, create=True)
            line = encode_record(topic)
            _append_synced(records, line)
            created = cls(path, topic.workspace_identity, lock, records, line)
            created._recover(rebuild=True)
        except BaseException:
            if records is not None:
                records.close()
            lock.release()
            raise
        return created

    @classmethod
    def open(
        cls, path: Path, workspace: WorkspaceIdentity, *, rebuild_index: bool = False
    ) -> TopicDirectory:
        """打开已有的目录。

        先从首条建立记录核对完整的 Workspace 归属，不符时拒绝打开，不修复、不返回内容；原始文件缺失
        或没有完整的首条建立记录时报告无法打开，不凭索引或目录名初始化空库。然后按索引进度直接
        使用索引、补上末尾未索引的记录或从原始记录重建；``rebuild_index`` 要求无论如何都重建。
        """
        if not (path / RECORDS_FILE).is_file():
            raise StorageReadError(details={"stage": "open", "reason": "records_missing"})
        lock = _DirectoryLock(path)
        records: RecordFile | None = None
        try:
            records = RecordFile(path / RECORDS_FILE)
            first, first_line = _first_record(records)
            if first.workspace_identity != workspace:
                raise WorkspaceMismatchError(details={"resource": "topic_store"})
            opened = cls(path, workspace, lock, records, first_line)
            opened._recover(rebuild=rebuild_index)
        except OSError as exc:
            if records is not None:
                records.close()
            lock.release()
            raise StorageReadError(details={"stage": "open"}) from exc
        except BaseException:
            if records is not None:
                records.close()
            lock.release()
            raise
        return opened

    @staticmethod
    def read_workspace(path: Path) -> WorkspaceIdentity:
        """不打开索引，只从首条建立记录读出这个目录的完整 Workspace 归属。

        读取期间和 ``open`` 一样独占目录，读完即释放；目录已被打开时报忙。原始文件缺失或没有完整的
        首条建立记录时报告无法读取，不凭目录名推断归属，也不改动原始记录。
        """
        if not (path / RECORDS_FILE).is_file():
            raise StorageReadError(details={"stage": "open", "reason": "records_missing"})
        lock = _DirectoryLock(path)
        try:
            with closing(RecordFile(path / RECORDS_FILE)) as records:
                first, _ = _first_record(records)
        except OSError as exc:
            raise StorageReadError(details={"stage": "open"}) from exc
        finally:
            lock.release()
        return first.workspace_identity

    def close(self) -> None:
        """释放索引连接、原始文件与目录的独占访问。"""
        self._drop_index()
        self._records.close()
        self._lock.release()

    # ========== 按领域数据读取 ==========

    def get_created_topic(self, topic_id: str) -> Topic | None:
        """话题的建立记录；话题不存在时为 ``None``。"""

        def read(index: TopicIndex) -> Topic | None:
            row = index.topic(topic_id)
            if row is None:
                return None
            created = self._load(Topic, row.created_offset, row.created_length)
            if created.topic_id != topic_id:
                raise _IndexMismatchError
            return created

        return self._read(read)

    def get_topics(self, topic_ids: Sequence[str]) -> tuple[TopicOverview, ...]:
        """按 ``topic_ids`` 的顺序给出话题的当前概况，跳过不存在的；不读原始记录。"""

        def read(index: TopicIndex) -> tuple[TopicOverview, ...]:
            rows = [index.topic(topic_id) for topic_id in topic_ids]
            return tuple(self._overview(row) for row in rows if row is not None)

        return self._read(read)

    def list_topics(self) -> tuple[tuple[TopicOverview, ...], str | None]:
        """按建立顺序给出全部话题的概况与最后追加的交互标识；不读原始记录。"""
        return self._read(
            lambda index: (
                tuple(self._overview(row) for row in index.topics()),
                index.last_interaction_id(),
            )
        )

    def list_topics_changed_after(
        self, interaction_id: str | None
    ) -> tuple[tuple[TopicOverview, ...], str | None]:
        """这一轮之后收到新交互的话题的概况与最后追加的交互标识；不读原始记录。

        先后按交互写进原始文件的顺序。起点是已经收下的交互，索引中找不到它就说明索引缺行。
        """

        def read(index: TopicIndex) -> tuple[tuple[TopicOverview, ...], str | None]:
            start = _BEFORE_FIRST_RECORD
            if interaction_id is not None:
                row = index.interaction(interaction_id)
                if row is None:
                    raise _IndexMismatchError
                start = row.offset
            changed = tuple(self._overview(row) for row in index.topics_changed_after(start))
            return changed, index.last_interaction_id()

        return self._read(read)

    def get_interaction(self, interaction_id: str) -> TopicInteraction | None:
        """按交互标识取回收下的一轮；没有收下时为 ``None``。"""

        def read(index: TopicIndex) -> TopicInteraction | None:
            row = index.interaction(interaction_id)
            return None if row is None else self._load_interaction(row)

        return self._read(read)

    def topic_of_interaction(self, interaction_id: str) -> str | None:
        """按交互标识只取它所在的话题，不读原始记录；没有收下时为 ``None``。

        回答只来自通过打开核对的索引，与 ``get_interaction`` 判断有没有收下依据同一份索引。
        """
        row = self._read(lambda index: index.interaction(interaction_id))
        return None if row is None else row.topic_id

    def read_interactions(
        self, topic_id: str, first: int, last: int
    ) -> tuple[TopicInteraction, ...]:
        """按位置递增取回已有的第 ``first``～``last`` 轮（闭区间）。"""
        return self._read(
            lambda index: tuple(
                self._load_interaction(row) for row in _range_rows(index, topic_id, first, last)
            )
        )

    def read_measures(self, topic_id: str, first: int, last: int) -> tuple[InteractionMeasure, ...]:
        """按位置递增给出已有的第 ``first``～``last`` 轮的计量（闭区间），不读原始记录。"""
        return self._read(
            lambda index: tuple(
                InteractionMeasure(row.position, row.received_at, row.estimated_tokens)
                for row in _range_rows(index, topic_id, first, last)
            )
        )

    # ========== 近期话题表 ==========

    def recent_topic_ids(self) -> tuple[str, ...]:
        """近期话题表中的话题标识，按写入时的顺序。

        索引恢复不了时照原样报告；索引可用、只有这张表读不出时，``stage`` 为 ``RECENT_TOPICS_STAGE``。
        """
        index = self._ready_index()
        try:
            return tuple(index.recent_topic_ids())
        except (sqlite3.Error, OSError) as exc:
            self._drop_index()
            raise StorageReadError(details={"stage": RECENT_TOPICS_STAGE}) from exc

    def save_recent_topic_ids(self, topic_ids: Sequence[str]) -> None:
        """整体替换近期话题表；它与原始记录无关，无论为什么没有写成，原文都不受影响。"""
        try:
            self._ready_index().replace_recent_topic_ids(topic_ids)
        except (StorageReadError, sqlite3.Error, OSError) as exc:
            raise StorageWriteError(
                details={"stage": RECENT_TOPICS_STAGE, "record_may_be_written": False}
            ) from exc

    @property
    def indexed_bytes(self) -> int:
        """索引已经连续覆盖的原始文件前缀的字节数。"""
        return self._read(lambda index: _progress(index).indexed_offset)

    # ========== 读取 ==========

    def _read(self, read: Callable[[TopicIndex], _T]) -> _T:
        """在可用的索引上执行一次读取。

        索引与原文不符时停止使用这份索引，从原始记录重建之后再读一次；重建之后仍不符，或读写出错
        时报告读取失败，下一次读写之前先恢复。
        """
        try:
            try:
                return read(self._ready_index())
            except _IndexMismatchError:
                logger.warning(
                    "话题索引与原始记录不符，重建之后再读: reason=topic_index_mismatch, "
                    "workspace_id=%s",
                    self._workspace.workspace_id,
                )
                self._drop_index()
                self._recover(rebuild=True)
                return read(self._ready_index())
        except _IndexMismatchError as exc:
            self._drop_index()
            raise StorageReadError(details={"stage": "read", "reason": "index_mismatch"}) from exc
        except (sqlite3.Error, OSError) as exc:
            self._drop_index()
            raise StorageReadError(details={"stage": "read"}) from exc

    def _load_interaction(self, row: InteractionRow) -> TopicInteraction:
        """读回索引指向的一轮，核对记录种类、交互标识、归属、位置与首次接收时间。"""
        record = self._load(TopicInteraction, row.offset, row.length)
        placed = (
            record.interaction.interaction_id,
            record.topic_id,
            record.position,
            record.received_at,
        )
        if placed != (row.interaction_id, row.topic_id, row.position, row.received_at):
            raise _IndexMismatchError
        return record

    def _load(self, kind: type[_R], offset: int, length: int) -> _R:
        """读取索引指向的一行；读不出这一种记录时说明索引与原文不符。"""
        try:
            record = decode_record(self._records.read_at(offset, length))
        except ValueError as exc:
            raise _IndexMismatchError from exc
        if not isinstance(record, kind):
            raise _IndexMismatchError
        return record

    def _overview(self, row: TopicRow) -> TopicOverview:
        topic = Topic(
            topic_id=row.topic_id,
            workspace_identity=self._workspace,
            created_at=row.created_at,
            topic_title=row.topic_title,
            topic_summary=row.topic_summary,
        )
        return TopicOverview(
            topic=topic,
            interaction_count=row.interaction_count,
            last_received_at=row.last_received_at,
            named=row.named,
        )

    # ========== 写入 ==========

    def write(self, record: TopicRecord) -> None:
        """追加一条记录并同步落盘，再在同一个事务中更新索引项与进度；全部成功才返回。"""
        index = self._ready_index()
        line = encode_record(record)
        try:
            offset = _append_synced(self._records, line)
            try:
                progress = _progress(index)
                counts = _counts_after((progress.topic_count, progress.interaction_count), record)
                with index.transaction():
                    index.add(record, offset, len(line))
                    index.set_progress(self._progress_at(offset + len(line), counts))
            except (sqlite3.Error, OSError) as exc:
                raise StorageWriteError(
                    details={"stage": "index", "record_may_be_written": True}
                ) from exc
        except BaseException:
            # 任何一步没有完成，原始文件与索引都可能不一致：下一次读写之前先恢复。
            self._drop_index()
            raise

    # ========== 恢复与重建 ==========

    def _ready_index(self) -> TopicIndex:
        if self._index is None:
            self._recover(rebuild=False)
        assert self._index is not None
        return self._index

    def _drop_index(self) -> None:
        if self._index is not None:
            self._index.close()
            self._index = None

    def _recover(self, *, rebuild: bool) -> None:
        """准备可用的索引：可信时补上原始文件末尾未索引的记录，否则（或要求重建时）从原始记录重建。

        原始记录中的坏行报告文件位置并停止恢复，保留原文；读写故障报告失败，不反复重建。
        """
        try:
            index = None if rebuild else self._open_trusted_index()
            if index is None:
                if not rebuild:
                    logger.warning(
                        "话题索引不可用，从原始记录重建: reason=topic_index_untrusted, "
                        "workspace_id=%s",
                        self._workspace.workspace_id,
                    )
                index = self._rebuild_index()
            else:
                try:
                    if _progress(index).indexed_offset < self._records.size:
                        self._index_records(index, _progress(index).indexed_offset)
                except BaseException:
                    index.close()
                    raise
        except (sqlite3.Error, OSError) as exc:
            raise StorageReadError(details={"stage": "recover"}) from exc
        self._index = index

    def _open_trusted_index(self) -> TopicIndex | None:
        """打开索引并核对进度，核对不通过时返回 ``None``。

        - 首条建立记录的哈希相同：首条建立记录含完整的 Workspace 归属，打开目录时已经与调用方核对过，
          哈希相同即说明索引出自同一归属的原始记录；
        - 进度落在文件内且紧跟 LF，进度之前至多 4 KiB 原始字节的哈希相同：仅文件长度相同不足以复用
          索引；
        - 话题行数与交互行数等于进度记下的数目：两种行都只插入、不修改，提交被撕开（进度与数据行不是
          同一次提交的结果，例如中断后日志文件没有随数据库一起保留）时行数必然不符。缺行的索引会把
          写过的话题或交互当作没有写过，让新记录与原文矛盾，因此不能用它决定写入。
        """
        index = TopicIndex.open(self._path / INDEX_FILE)
        if index is None:
            return None
        try:
            progress = _progress(index)
            offset = progress.indexed_offset
            trusted = (
                progress.first_record_sha256 == self._first_record_sha256
                and 0 < offset <= self._records.size
                and progress.tail_sha256 == self._tail_sha256(offset)
                and index.row_counts() == (progress.topic_count, progress.interaction_count)
            )
        except BaseException:
            index.close()
            raise
        if not trusted:
            index.close()
            return None
        return index

    def _rebuild_index(self) -> TopicIndex:
        """从头顺序读原始记录，在临时数据库中重建索引，全部验证通过后才替换原来的索引。"""
        path = self._path / INDEX_FILE
        temporary = self._path / _REBUILD_FILE
        _remove_database(temporary)
        index = TopicIndex.create(temporary)
        try:
            self._index_records(index, 0)
        except BaseException:
            index.close()
            _remove_database(temporary)
            raise
        index.close()
        _remove_database(path)
        temporary.replace(path)
        rebuilt = TopicIndex.open(path)
        if rebuilt is None:
            raise StorageReadError(details={"stage": "recover", "reason": "rebuilt_index_unusable"})
        logger.info(
            "从原始记录重建话题索引: workspace_id=%s, indexed_bytes=%d",
            self._workspace.workspace_id,
            _progress(rebuilt).indexed_offset,
        )
        return rebuilt

    def _index_records(self, index: TopicIndex, start: int) -> None:
        """从 ``start`` 起按文件顺序核对每条完整记录并加入索引，同步原始文件后推进进度。

        补索引与全量重建共用这一套核对：记录能解码、属于本 Workspace，且与已有索引不矛盾。文件末尾
        没有 LF 的残行在此前的记录全部通过核对之后清除；已有完整换行的坏记录报告它的位置，保留
        原文，停止恢复。
        """
        end = start
        # 新建的索引还没有进度，从零数起；补读时接着进度记下的数目。
        progress = index.progress
        counts = (0, 0) if progress is None else (progress.topic_count, progress.interaction_count)
        with index.transaction():
            with closing(self._records.iter_lines(start)) as lines:
                for offset, line in lines:
                    if not line.endswith(b"\n"):
                        break
                    counts = _counts_after(counts, self._index_line(index, offset, line))
                    end = offset + len(line)
            size = self._records.size
            if end < size:
                logger.warning(
                    "清除原始记录末尾没有 LF 的残行: reason=topic_records_partial_line, "
                    "workspace_id=%s, dropped_bytes=%d",
                    self._workspace.workspace_id,
                    size - end,
                )
                self._records.truncate(end)
            # 恢复出的记录可能来自没有确认同步的写入：同步成功之后才启用。
            self._records.sync()
            index.set_progress(self._progress_at(end, counts))

    def _index_line(self, index: TopicIndex, offset: int, line: bytes) -> TopicRecord:
        """核对一行并加入索引，返回解码出的记录。"""
        try:
            record = decode_record(line)
            if isinstance(record, Topic) and record.workspace_identity != self._workspace:
                raise ValueError("topic belongs to another workspace")
            index.add(record, offset, len(line))
        except ValueError as exc:
            raise StorageReadError(
                details={"stage": "recover", "reason": "invalid_record", "offset": offset}
            ) from exc
        return record

    def _progress_at(self, offset: int, counts: tuple[int, int]) -> IndexProgress:
        """覆盖到 ``offset`` 的进度；``counts`` 是此时索引中的话题数与交互数。"""
        return IndexProgress(
            first_record_sha256=self._first_record_sha256,
            indexed_offset=offset,
            tail_sha256=self._tail_sha256(offset),
            topic_count=counts[0],
            interaction_count=counts[1],
        )

    def _tail_sha256(self, offset: int) -> str:
        """``offset`` 之前至多 4 KiB 原始字节的哈希；这段字节不以 LF 结束时返回空串，不与任何进度相符。"""
        start = max(0, offset - _TAIL_HASH_BYTES)
        tail = self._records.read_at(start, offset - start)
        return _sha256(tail) if tail.endswith(b"\n") else ""


def _range_rows(index: TopicIndex, topic_id: str, first: int, last: int) -> list[InteractionRow]:
    """话题中 ``first`` 到 ``last`` 的交互行；范围由调用方按已有的轮数给出，缺行说明索引与原文不符。"""
    rows = index.interactions(topic_id, first, last)
    if [item.position for item in rows] != list(range(first, last + 1)):
        raise _IndexMismatchError
    return rows


def _first_record(records: RecordFile) -> tuple[Topic, bytes]:
    """原始文件的首条建立记录及其原始字节。"""
    line = records.read_line(0)
    if not line.endswith(b"\n"):
        raise StorageReadError(details={"stage": "open", "reason": "first_record_incomplete"})
    try:
        record = decode_record(line)
    except ValueError as exc:
        raise StorageReadError(
            details={"stage": "open", "reason": "invalid_record", "offset": 0}
        ) from exc
    if not isinstance(record, Topic):
        raise StorageReadError(details={"stage": "open", "reason": "invalid_record", "offset": 0})
    return record, line


def _append_synced(records: RecordFile, line: bytes) -> int:
    """向原始文件追加一行并同步落盘，返回这一行的起始偏移。

    失败时写明哪一步失败、记录是否可能已经写成：追加到一半失败只留下没有 LF 的残行，恢复时清除，
    不算写成；同步失败时完整的一行可能已经在文件中。
    """
    try:
        offset = records.size
        records.append(line)
    except OSError as exc:
        raise StorageWriteError(
            details={"stage": "append", "record_may_be_written": False}
        ) from exc
    try:
        records.sync()
    except OSError as exc:
        raise StorageWriteError(details={"stage": "sync", "record_may_be_written": True}) from exc
    return offset


def _counts_after(counts: tuple[int, int], record: TopicRecord) -> tuple[int, int]:
    """加入一条记录之后的话题数与交互数：建立记录多一个话题，交互记录多一轮，元信息更新不变。"""
    topics, interactions = counts
    return topics + isinstance(record, Topic), interactions + isinstance(record, TopicInteraction)


def _progress(index: TopicIndex) -> IndexProgress:
    progress = index.progress
    if progress is None:
        raise StorageReadError(details={"stage": "recover", "reason": "index_progress_missing"})
    return progress


def _remove_database(path: Path) -> None:
    """删除一份 SQLite 文件及其日志文件；替换索引之前删除，避免旧日志被套用到新文件上。"""
    for suffix in ("", "-journal", "-wal", "-shm"):
        path.with_name(path.name + suffix).unlink(missing_ok=True)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _DirectoryLock:
    """目录的独占访问：同一时间只有一个使用者打开同一目录；进程退出时由操作系统释放。"""

    def __init__(self, directory: Path) -> None:
        self._file: BinaryIO = open(directory / _LOCK_FILE, "a+b")
        try:
            _lock_file(self._file)
        except OSError as exc:
            self._file.close()
            raise ResourceUnavailableError(
                details={"resource": "topic_store", "reason": "busy"}
            ) from exc

    def release(self) -> None:
        if self._file.closed:
            return
        _unlock_file(self._file)
        self._file.close()


def _lock_file(file: BinaryIO) -> None:
    """取得文件的独占锁，已被占用时立即抛出 ``OSError``。"""
    if sys.platform == "win32":
        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_file(file: BinaryIO) -> None:
    if sys.platform == "win32":
        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(file.fileno(), fcntl.LOCK_UN)


__all__ = ["INDEX_FILE", "RECORDS_FILE", "TopicDirectory"]
