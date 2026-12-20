"""话题时间线的存储：话题可以先于第一轮交互建立，随后按给定归属追加已经封口的整轮交互。

一个打开的 Store 只服务一个 Workspace，它的目录中有两份文件：只追加的原始记录 ``records.jsonl``
是唯一的事实来源；SQLite 索引 ``topics.db`` 由原始记录派生，缺失、损坏或不可信时从原始记录重建。
Store 是两者唯一的读写入口，核对重交、分配位置、确认写入、恢复与重建都在这里协调。

时间线保证每轮交互只收下一次、只归入一个话题、位置一经确定不再变化，这些保证不依赖调用方先查重
或计算位置。重交按交互标识找到已经保存的一轮：内容相同时返回原来的归属、位置与首次接收时间，并
说明这次没有新增，内容不同时报告冲突，保留首次交付的记录。

索引中另有一张近期话题表，供话题池在重启后接着使用；它不是原始记录的一部分，索引重建时清空。

一次写入依次完成三步，每一步成功才进行下一步：

1. 向原始文件追加完整的一行并同步落盘；
2. 在同一个 SQLite 事务中更新索引项与索引进度；
3. 事务提交之后才向调用方确认成功。

原始记录同步成功之后，即使索引没有更新，这条记录仍然有效：下一次读写之前先从索引进度起补上原始
文件中尚未索引的完整记录，再按原标识核对，不把索引未命中当作从未写入，也不为回滚索引截掉完整的
原文。只有文件末尾没有 LF 的残行会被清除。

本模块沿用单机、单进程基线：同一时间只有一个 Store 打开同一目录；Store 只在打开它的线程中使用
（SQLite 连接属于这个线程），读写因此依次进行。
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
import sys
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import BinaryIO, TypeVar

from hivememory.core.errors import (
    ResourceNotFoundError,
    ResourceUnavailableError,
    StorageReadError,
    StorageWriteError,
    TopicConflictError,
    WorkspaceMismatchError,
)
from hivememory.core.models import (
    Interaction,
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
    TopicMetadataUpdate,
    TopicRecord,
    decode_record,
    encode_record,
)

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


class TopicStore:
    """一个 Workspace 的话题时间线，以 ``initialize`` 建库或 ``open`` 打开，用完 ``close``。

    写入失败时抛出 ``StorageWriteError``，``details`` 写明失败的一步（``stage``：``append``、
    ``sync`` 或 ``index``）与记录是否可能已经写成（``record_may_be_written``）；调用方以原标识或原
    元信息重试即可核对。
    """

    def __init__(
        self,
        directory: Path,
        workspace: WorkspaceIdentity,
        clock: Callable[[], float],
        lock: _DirectoryLock,
        records: RecordFile,
        first_line: bytes,
    ) -> None:
        self._directory = directory
        self._workspace = workspace
        self._clock = clock
        self._lock = lock
        self._records = records
        self._first_record_sha256 = _sha256(first_line)
        # 为空表示上一次读写失败或尚未恢复：下一次读写之前先恢复索引。
        self._index: TopicIndex | None = None

    # ========== 打开与关闭 ==========

    @classmethod
    def initialize(
        cls,
        directory: Path,
        workspace: WorkspaceIdentity,
        *,
        topic_id: str,
        initial_request: str,
        clock: Callable[[], float] = time.time,
    ) -> TopicStore:
        """在尚不存在的目录中建库，随第一个话题写下首条建立记录。

        首条记录写完之前失败时保留现场：报告说记录可能已经写成时，以同一话题标识 ``open`` 之后重复
        建立来核对；否则换一个新目录重试。
        """
        topic = Topic.create(
            topic_id, workspace, created_at=clock(), initial_request=initial_request
        )
        try:
            directory.mkdir(parents=True)
        except FileExistsError as exc:
            raise ValueError("topic store directory already exists") from exc
        lock = _DirectoryLock(directory)
        records: RecordFile | None = None
        try:
            records = RecordFile(directory / RECORDS_FILE, create=True)
            line = encode_record(topic)
            _append_synced(records, line)
            store = cls(directory, workspace, clock, lock, records, line)
            store._recover(rebuild=True)
        except BaseException:
            if records is not None:
                records.close()
            lock.release()
            raise
        return store

    @classmethod
    def open(
        cls,
        directory: Path,
        workspace: WorkspaceIdentity,
        *,
        clock: Callable[[], float] = time.time,
        rebuild_index: bool = False,
    ) -> TopicStore:
        """打开已有的目录。

        先从首条建立记录核对完整的 Workspace 归属，不符时拒绝打开，不修复、不返回内容；原始文件缺失
        或没有完整的首条建立记录时报告无法打开，不凭索引或目录名初始化空库。然后按索引进度直接
        使用索引、补上末尾未索引的记录或从原始记录重建；``rebuild_index`` 要求无论如何都重建。
        """
        if not (directory / RECORDS_FILE).is_file():
            raise StorageReadError(details={"stage": "open", "reason": "records_missing"})
        lock = _DirectoryLock(directory)
        records: RecordFile | None = None
        try:
            records = RecordFile(directory / RECORDS_FILE)
            first, first_line = _first_record(records)
            if first.workspace_identity != workspace:
                raise WorkspaceMismatchError(details={"resource": "topic_store"})
            store = cls(directory, workspace, clock, lock, records, first_line)
            store._recover(rebuild=rebuild_index)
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
        return store

    @staticmethod
    def read_workspace(directory: Path) -> WorkspaceIdentity:
        """不打开索引，只从首条建立记录读出这个目录的完整 Workspace 归属。

        读取期间和 ``open`` 一样独占目录，读完即释放；目录已被打开时报忙。原始文件缺失或没有完整的
        首条建立记录时报告无法读取，不凭目录名推断归属，也不改动原始记录。
        """
        if not (directory / RECORDS_FILE).is_file():
            raise StorageReadError(details={"stage": "open", "reason": "records_missing"})
        lock = _DirectoryLock(directory)
        try:
            with closing(RecordFile(directory / RECORDS_FILE)) as records:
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

    def __enter__(self) -> TopicStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ========== 话题 ==========

    def create_topic(self, topic_id: str, initial_request: str) -> Topic:
        """建立话题，Store 确定建立时间。

        话题已经建立时核对建立记录中的初始元信息：一致就返回当前的话题，不重置建立时间、标题或
        摘要；初始请求得出的标题与摘要不同时报告冲突。
        """
        existing = self._read(lambda index: self._created_topic(index, topic_id))
        if existing is not None:
            created, current = existing
            retried = Topic.create(
                topic_id,
                self._workspace,
                created_at=created.created_at,
                initial_request=initial_request,
            )
            if retried != created:
                raise TopicConflictError(
                    details={"reason": "initial_metadata_differs", "topic_id": topic_id}
                )
            return current
        topic = Topic.create(
            topic_id, self._workspace, created_at=self._clock(), initial_request=initial_request
        )
        self._write(topic)
        return topic

    def get_topic(self, topic_id: str) -> TopicOverview | None:
        """按标识取得当前的话题与时间线的长度，不加载交互正文；话题不存在时返回 ``None``。"""
        row = self._read(lambda index: index.topic(topic_id))
        return None if row is None else self._overview(row)

    def list_topics(self) -> list[TopicOverview]:
        """按建立顺序列出本 Workspace 的全部话题，包括空话题，不加载交互正文。"""
        rows = self._read(lambda index: index.topics())
        return [self._overview(row) for row in rows]

    def update_metadata(
        self,
        topic_id: str,
        *,
        seen_title: str,
        seen_summary: str,
        topic_title: str,
        topic_summary: str,
    ) -> Topic:
        """把标题与摘要作为一组更新，返回更新后的话题。

        当前值已经等于新值时直接成功；否则只在当前值仍是调用方上次读到的 ``seen_title`` 与
        ``seen_summary`` 时写入，过期的更新报告冲突，避免旧请求重试时覆盖后来的命名。更新不改变
        话题身份、归属、建立时间或任何交互，也不计作新交互。
        """
        row = self._read(lambda index: index.topic(topic_id))
        if row is None:
            raise ResourceNotFoundError(details={"resource": "topic", "topic_id": topic_id})
        current = (row.topic_title, row.topic_summary)
        if current != (topic_title, topic_summary):
            if current != (seen_title, seen_summary):
                raise TopicConflictError(
                    details={"reason": "metadata_changed", "topic_id": topic_id}
                )
            self._write(
                TopicMetadataUpdate(
                    topic_id=topic_id, topic_title=topic_title, topic_summary=topic_summary
                )
            )
        return Topic(
            topic_id=topic_id,
            workspace_identity=self._workspace,
            created_at=row.created_at,
            topic_title=topic_title,
            topic_summary=topic_summary,
        )

    # ========== 时间线 ==========

    def append(self, topic_id: str, interaction: Interaction) -> tuple[TopicInteraction, bool]:
        """把一轮交互追加到给定话题，返回它实际的归属、位置与首次接收时间，以及这次是否新增。

        先按交互标识核对已经收下的一轮：内容相同时返回原来的结果与 ``False``，不再追加，这次指定的
        话题不参与比较；内容不同时报告冲突。只有首次交付才要求目标话题存在，并分配该话题的下一
        位置，写成后返回 ``True``。追加不会隐式建立话题。
        """
        stored = self._read(
            lambda index: self._stored_interaction(index, interaction.interaction_id)
        )
        if stored is not None:
            if stored.interaction != interaction:
                raise TopicConflictError(
                    details={
                        "reason": "interaction_differs",
                        "interaction_id": interaction.interaction_id,
                        "topic_id": stored.topic_id,
                    }
                )
            return stored, False
        row = self._read(lambda index: index.topic(topic_id))
        if row is None:
            raise ResourceNotFoundError(details={"resource": "topic", "topic_id": topic_id})
        placed = TopicInteraction(
            topic_id=topic_id,
            position=row.interaction_count + 1,
            received_at=self._clock(),
            interaction=interaction,
        )
        self._write(placed)
        return placed, True

    def lookup(self, interaction_id: str) -> TopicInteraction | None:
        """按交互标识反查它所在的话题、位置与首次接收时间；没有收下时返回 ``None``。"""
        return self._read(lambda index: self._stored_interaction(index, interaction_id))

    def topic_of_interaction(self, interaction_id: str) -> str | None:
        """按交互标识只取它所在的话题，不读原始记录；没有收下时返回 ``None``。

        回答只来自通过打开核对的索引，与写入判断“是否已经写过”依据同一份索引；它不核对原文，
        不能证明重交的内容与收下的一轮相同，那由 ``append`` 完整比较。需要位置、接收时间或正文时
        用 ``lookup``。
        """
        row = self._read(lambda index: index.interaction(interaction_id))
        return None if row is None else row.topic_id

    def read(
        self, topic_id: str, first: int | None = None, last: int | None = None
    ) -> list[TopicInteraction]:
        """按位置递增读取话题中 ``first`` 到 ``last`` 的交互（闭区间）。

        省略首位置时从第 1 轮起，省略末位置时到读取开始时的末轮为止；空话题不指定范围时返回零轮。
        范围须满足 ``1 ≤ first ≤ last ≤ 当前轮数``，超界或倒序抛出 ``ValueError``，不把缩短的区间
        当作原范围；话题不存在时抛出 ``ResourceNotFoundError``。
        """
        return self._read(lambda index: self._read_range(index, topic_id, first, last))

    def read_measures(self, topic_id: str, first: int, last: int) -> list[InteractionMeasure]:
        """按位置递增给出话题中 ``first`` 到 ``last`` 各轮的计量（闭区间），只读索引、不读原始记录。

        范围规则与错误同 ``read``：须满足 ``1 ≤ first ≤ last ≤ 当前轮数``，否则 ``ValueError``；话题
        不存在时 ``ResourceNotFoundError``。
        """
        return self._read(
            lambda index: [
                InteractionMeasure(row.position, row.received_at, row.estimated_tokens)
                for row in _range_rows(index, topic_id, first, last)
            ]
        )

    def last_interaction_id(self) -> str | None:
        """本库最后追加的一轮的交互标识，按写进原始文件的先后；还没有交互时为 ``None``。不读原始记录。"""
        return self._read(lambda index: index.last_interaction_id())

    def list_topics_changed_after(self, interaction_id: str | None) -> list[TopicOverview]:
        """``interaction_id`` 之后收到新交互的话题的当前概况，按各话题最后一次追加的先后；不读原始记录。

        先后按交互写进原始文件的顺序，不按接收时间。结果覆盖到读取时的末端，概况中的轮数与末轮接收
        时间就是话题此刻的末轮。起点为 ``None`` 时从本库第一轮算起；起点不是本库已经收下的交互时
        抛出 ``ResourceNotFoundError``。建立话题、更新元信息与重交都不算新交互。
        """
        return self._read(lambda index: self._changed_after(index, interaction_id))

    def recent_topic_ids(self) -> list[str]:
        """近期话题表中的话题标识，从最久未访问到最近访问；不核对它们是否还在。"""
        return self._read(lambda index: index.recent_topic_ids())

    def save_recent_topic_ids(self, topic_ids: list[str]) -> None:
        """整体替换近期话题表。它与原始记录无关，失败时以 ``StorageWriteError`` 报告，原文不受影响。"""
        index = self._ready_index()
        try:
            index.replace_recent_topic_ids(topic_ids)
        except (sqlite3.Error, OSError) as exc:
            raise StorageWriteError(
                details={"stage": "recent_topics", "record_may_be_written": False}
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

    def _created_topic(self, index: TopicIndex, topic_id: str) -> tuple[Topic, Topic] | None:
        """话题的建立记录与当前的话题；话题不存在时为 ``None``。"""
        row = index.topic(topic_id)
        if row is None:
            return None
        created = self._load(Topic, row.created_offset, row.created_length)
        if created.topic_id != topic_id:
            raise _IndexMismatchError
        return created, self._overview(row).topic

    def _changed_after(self, index: TopicIndex, interaction_id: str | None) -> list[TopicOverview]:
        start = _BEFORE_FIRST_RECORD
        if interaction_id is not None:
            row = index.interaction(interaction_id)
            if row is None:
                raise ResourceNotFoundError(
                    details={"resource": "interaction", "interaction_id": interaction_id}
                )
            start = row.offset
        return [self._overview(row) for row in index.topics_changed_after(start)]

    def _stored_interaction(
        self, index: TopicIndex, interaction_id: str
    ) -> TopicInteraction | None:
        row = index.interaction(interaction_id)
        return None if row is None else self._load_interaction(row)

    def _read_range(
        self, index: TopicIndex, topic_id: str, first: int | None, last: int | None
    ) -> list[TopicInteraction]:
        return [self._load_interaction(row) for row in _range_rows(index, topic_id, first, last)]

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

    def _write(self, record: TopicRecord) -> None:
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
        index = TopicIndex.open(self._directory / INDEX_FILE)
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
        path = self._directory / INDEX_FILE
        temporary = self._directory / _REBUILD_FILE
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


def _range_rows(
    index: TopicIndex, topic_id: str, first: int | None, last: int | None
) -> list[InteractionRow]:
    """话题中 ``first`` 到 ``last`` 的交互行，核对范围与位置连续；省略的一端取第 1 轮或末轮。

    空话题不指定范围时为零行；范围越界或倒序时 ``ValueError``，话题不存在时
    ``ResourceNotFoundError``，索引缺行时 ``_IndexMismatchError``。
    """
    row = index.topic(topic_id)
    if row is None:
        raise ResourceNotFoundError(details={"resource": "topic", "topic_id": topic_id})
    count = row.interaction_count
    if first is None and last is None and count == 0:
        return []
    first = 1 if first is None else first
    last = count if last is None else last
    if not 1 <= first <= last <= count:
        raise ValueError(f"range {first}..{last} is outside the topic's positions 1..{count}")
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
    """目录的独占访问：同一时间只有一个 Store 打开同一目录；进程退出时由操作系统释放。"""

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


__all__ = ["INDEX_FILE", "RECORDS_FILE", "TopicStore"]
