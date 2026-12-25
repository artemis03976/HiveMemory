"""FileTopicStorage：每个话题保存成 ``<root_dir>`` 下的一份 JSON Lines 文件，全库共用一份索引。

``<topic_id>.jsonl`` 的首行是建立信息，之后每轮交互追加一行，单独打开就能读到完整的话题。
``index.db`` 只用来定位，内容都能由这些文件恢复。

写入先让原文落盘，再提交索引，因此索引只会落后于原文。中途失败时保留已经写完的一行，在下一次
调用开头补进索引，然后才回答，不会把已经收下的一轮说成从未收下。

原文缺失、缩短、不合格或与索引不符时，只停用这一个话题：不再交出或追加它的内容，也不覆盖它的
文件，其他话题照常读写。停用只记在内存里，恢复文件之后重新打开即可重新核对。

打开期间独占整个目录，原文只由这里追加。其他程序在打开期间改写文件不在支持范围内，只在读到或
追加时发现。
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
import sys
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, NamedTuple, NoReturn

from hivememory.core.errors import StorageOfflineError, StorageReadError, StorageWriteError
from hivememory.memory_library.topics.index import (
    InteractionRow,
    TopicIndex,
    TopicRow,
    remove_index,
)
from hivememory.memory_library.topics.models import Topic, TopicInteraction
from hivememory.memory_library.topics.records import (
    InvalidRecordError,
    TopicRecord,
    decode_record,
    encode_record,
)
from hivememory.memory_library.topics.store import TopicStoragePort

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

logger = logging.getLogger(__name__)

# 规范写法的 UUID：可以直接做文件名，也不会有两个标识在不区分大小写的文件系统上指向同一份文件。
_TOPIC_ID = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")
_SUFFIX = ".jsonl"


class _Fault(NamedTuple):
    """停用一个话题的原因，以及能定位时它在文件中的字节位置。

    文件本身：``file_missing``、``file_truncated``。单独一行就能判断：``invalid_record``、
    ``unknown_format_version``。与文件名、前文或索引对照：``topic_mismatch``（行属于别的话题）、
    ``out_of_order``（首行不是建立信息，或位置不相接）、``interaction_conflict``（交互标识已归
    别处，或归属无法判明）、``index_mismatch``（与索引记下的不是同一份记录）。
    """

    reason: str
    offset: int | None = None


class _Tail(NamedTuple):
    """补读一份文件的结果；``end`` 之前的行都已核对。"""

    topic_id: str
    # 从头读起时的建立信息；首行没有写完或不合格时为空。
    created: Topic | None
    created_end: int
    end: int
    # ``end`` 之后没有换行的字节数。
    unfinished: int
    fault: _Fault | None


class FileTopicStorage(TopicStoragePort):
    """话题文件与索引的读写；同一时间只能由一个实例打开同一个目录。"""

    def __init__(self, root_dir: str | Path) -> None:
        self._root = Path(root_dir)
        self._lock: BinaryIO | None = None
        self._index: TopicIndex | None = None
        self._disabled: dict[str, _Fault] = {}
        # 停用的话题声称收下、但没有纳入索引的交互；查到它们时不能回答从未收下。
        self._unplaced: dict[str, str] = {}
        # 上一次写入没有确认的话题，下一次调用先核对清楚。
        self._unconfirmed: set[str] = set()
        # 本次打开后已经核对过末行、可以追加的话题。
        self._appendable: set[str] = set()

    # ---- 打开与关闭 ----

    def open(self) -> None:
        with _reading("open"):
            self._root.mkdir(parents=True, exist_ok=True)
            lock = _lock_directory(self._root)
        self._lock = lock
        try:
            with _reading("open"):
                self._index = TopicIndex.open(self._index_path)
                if self._index is None:
                    self._rebuild_index()
                else:
                    self._reconcile(self._changed_files())
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        index, self._index = self._index, None
        lock, self._lock = self._lock, None
        self._disabled.clear()
        self._unplaced.clear()
        self._unconfirmed.clear()
        self._appendable.clear()
        try:
            if index is not None:
                index.close()
        finally:
            if lock is not None:
                # 关闭句柄即释放目录锁。
                lock.close()

    # ---- 读取 ----

    def read_topic(self, topic_id: str) -> Topic | None:
        index = self._ready_index()
        self._require_usable(topic_id)
        with _reading("read"):
            row = index.topic(topic_id)
            return None if row is None else self._load_topic(topic_id, row)

    def read_interaction(self, interaction_id: str) -> TopicInteraction | None:
        index = self._ready_index()
        with _reading("read"):
            row = index.interaction(interaction_id)
            if row is None:
                if interaction_id in self._unplaced:
                    self._require_usable(self._unplaced[interaction_id])
                return None
            self._require_usable(row.topic_id)
            return self._load_interaction(row)

    def last_position(self, topic_id: str) -> int:
        index = self._ready_index()
        self._require_usable(topic_id)
        with _reading("read"):
            row = index.topic(topic_id)
        if row is None:
            raise ValueError("topic does not exist")
        return row.last_position

    # ---- 写入 ----

    def insert_topic(self, topic: Topic) -> bool:
        topic_id = topic.topic_id
        path = self._path(topic_id)
        line = encode_record(topic)
        index = self._ready_index()
        self._require_usable(topic_id)
        with _reading("read"):
            if index.topic(topic_id) is None and path.exists():
                # 可能是没有建成的文件，也可能是打开之后才放进来的：先核对，不直接覆盖。
                self._reconcile([topic_id])
                self._require_usable(topic_id)
            if index.topic(topic_id) is not None:
                return False
            unfinished = path.exists()
        with self._confirming(topic_id) as step:
            # 走到这里仍然存在的文件里没有写完的首行，可以重写；否则必须由这次调用新建。
            with open(path, "r+b" if unfinished else "xb", buffering=0) as file:
                file.truncate(0)
                write_line(file, line)
                step("sync")
                os.fsync(file.fileno())
            _sync_directory(self._root)
            step("index")
            with index.transaction():
                index.add_topic(topic, len(line))
        return True

    def insert_interaction(self, record: TopicInteraction) -> None:
        topic_id = record.topic_id
        line = encode_record(record)
        if self.read_interaction(record.interaction.interaction_id) is not None:
            raise ValueError("interaction is already recorded")
        if record.position != self.last_position(topic_id) + 1:
            raise ValueError("interaction must take the next position of its topic")
        index = self._ready_index()
        end = self._verify_end(topic_id)
        with self._confirming(topic_id) as step:
            with open(self._path(topic_id), "r+b", buffering=0) as file:
                file.seek(end)
                write_line(file, line)
                step("sync")
                os.fsync(file.fileno())
            step("index")
            with index.transaction():
                index.add_interaction(record, end, len(line))

    @contextmanager
    def _confirming(self, topic_id: str) -> Iterator[Callable[[str], None]]:
        """写入一行的全过程；只有全部完成才算确认，否则留待下一次调用核对，不回滚写完的原文。

        交出的函数记下进行到哪一步，失败时随 ``StorageWriteError`` 报告。
        """
        stage = "append"

        def step(name: str) -> None:
            nonlocal stage
            stage = name

        self._unconfirmed.add(topic_id)
        try:
            yield step
        except (OSError, sqlite3.Error) as exc:
            raise StorageWriteError(
                details={"resource": "topic", "topic_id": topic_id, "stage": stage}
            ) from exc
        self._unconfirmed.discard(topic_id)

    def _verify_end(self, topic_id: str) -> int:
        """核对文件恰好止于索引认定的末行，返回追加的位置；末行的内容每次打开后只核对一次。"""
        index = self._ready_index()
        with _reading("read"):
            row = index.topic(topic_id)
            assert row is not None
            if self._file_size(topic_id) != row.indexed_offset:
                self._reconcile([topic_id])
                self._require_usable(topic_id)
                # 文件里多出的完整行已经补进索引，末位随之改变，这次追加的位置不再成立。
                raise StorageReadError(
                    details={"resource": "topic", "topic_id": topic_id, "reason": "file_changed"}
                )
            if topic_id not in self._appendable:
                last = index.interaction_at(topic_id, row.last_position)
                if last is None:
                    self._load_topic(topic_id, row)
                else:
                    self._load_interaction(last)
                self._appendable.add(topic_id)
        return row.indexed_offset

    # ---- 按索引读一行并核对 ----

    def _load_topic(self, topic_id: str, row: TopicRow) -> Topic:
        record = self._load(topic_id, 0, None)
        if (
            not isinstance(record, Topic)
            or record.topic_id != topic_id
            or record.workspace_identity != row.workspace_identity
        ):
            self._disable(topic_id, _Fault("index_mismatch", 0))
            self._reject(topic_id)
        return record

    def _load_interaction(self, row: InteractionRow) -> TopicInteraction:
        record = self._load(row.topic_id, row.line_offset, row.line_length)
        if not isinstance(record, TopicInteraction) or (
            record.interaction.interaction_id,
            record.topic_id,
            record.position,
            record.received_at,
        ) != (row.interaction_id, row.topic_id, row.position, row.received_at):
            self._disable(row.topic_id, _Fault("index_mismatch", row.line_offset))
            self._reject(row.topic_id)
        return record

    def _load(self, topic_id: str, offset: int, length: int | None) -> TopicRecord:
        """读出从 ``offset`` 开始的一行；``length`` 为空时读到行尾。读不出合格的一行就停用话题。"""
        try:
            with open(self._path(topic_id), "rb") as file:
                file.seek(offset)
                line = file.readline() if length is None else file.read(length)
                cut_short = not line.endswith(b"\n") and not file.read(1)
            if not cut_short:
                return decode_record(line)
            fault = _Fault("file_truncated", offset)
        except FileNotFoundError:
            fault = _Fault("file_missing")
        except InvalidRecordError as exc:
            fault = _Fault(exc.reason, offset)
        self._disable(topic_id, fault)
        self._reject(topic_id)

    # ---- 恢复 ----

    def _ready_index(self) -> TopicIndex:
        """可以据此回答的索引：每次调用先把没有确认的写入核对清楚。"""
        if self._index is None:
            raise StorageOfflineError(details={"resource": "topic", "reason": "not_open"})
        if self._unconfirmed:
            with _reading("recover"):
                self._reconcile(sorted(self._unconfirmed))
            self._unconfirmed.clear()
        return self._index

    def _rebuild_index(self) -> None:
        """在临时文件中从全部原文重建索引，核对完才启用；中断后下一次打开重新开始。"""
        path = self._index_path
        temporary = path.with_name(path.name + ".rebuild")
        remove_index(temporary)
        self._index = TopicIndex.create(temporary)
        files = self._list_files()
        self._reconcile(files)
        self._index.close()
        remove_index(path)
        os.replace(temporary, path)
        self._index = TopicIndex.open(path)
        if self._index is None:
            raise sqlite3.DatabaseError("rebuilt topic index is unusable")
        logger.info("已从话题文件重建索引: files=%d", len(files))

    def _changed_files(self) -> list[str]:
        """只列举一次目录，找出文件长度与索引不等的话题；不打开任何话题文件。"""
        assert self._index is not None
        files, indexed = self._list_files(), self._index.indexed_offsets()
        return [
            topic_id
            for topic_id in sorted(files.keys() | indexed.keys())
            if files.get(topic_id) != indexed.get(topic_id)
        ]

    def _reconcile(self, topic_ids: Iterable[str]) -> None:
        """使索引与这些话题的文件重新一致：补进新增的行，停用原文异常的话题，截掉没有写完的半行。

        先核对并同步全部新增的行，再一次提交索引，最后才截断；中途退出之后重做，结果相同。
        """
        index = self._index
        assert index is not None
        faults: dict[str, _Fault] = {}
        growing: list[tuple[str, TopicRow | None]] = []
        for topic_id in topic_ids:
            row, size = index.topic(topic_id), self._file_size(topic_id)
            if row is not None and size is None:
                faults[topic_id] = _Fault("file_missing")
            elif row is not None and size is not None and size < row.indexed_offset:
                faults[topic_id] = _Fault("file_truncated", size)
            elif size is not None and size > (0 if row is None else row.indexed_offset):
                growing.append((topic_id, row))
        with index.transaction():
            index.begin_pending()
            tails = [self._read_tail(index, topic_id, row) for topic_id, row in growing]
            for tail in tails:
                if tail.created is not None:
                    index.add_topic(tail.created, tail.created_end)
                if tail.fault is not None:
                    faults[tail.topic_id] = tail.fault
            conflicts = index.settle_pending()
        for conflict in conflicts:
            # 冲突的行在不合格的行之前，以它为准。
            faults[conflict.topic_id] = _Fault("interaction_conflict", conflict.line_offset)
            self._unplaced.update(dict.fromkeys(conflict.interaction_ids, conflict.topic_id))
        for topic_id, fault in faults.items():
            self._disable(topic_id, fault)
        for tail in tails:
            # 首行没有写完的文件不对应任何话题，原样留给同一标识的下一次建立。
            if tail.unfinished and tail.end and tail.topic_id not in faults:
                self._truncate(tail)

    def _read_tail(self, index: TopicIndex, topic_id: str, row: TopicRow | None) -> _Tail:
        """从索引认定的末端起逐行核对并登记，直到文件末尾、没有写完的半行或第一处不合格的行。"""
        end, position = (0, 0) if row is None else (row.indexed_offset, row.last_position)
        created, created_end, unfinished, fault = None, 0, 0, None
        with open(self._path(topic_id), "r+b") as file:
            file.seek(end)
            for line in file:
                if not line.endswith(b"\n"):
                    unfinished = len(line)
                    break
                try:
                    record = decode_record(line)
                except InvalidRecordError as exc:
                    fault = _Fault(exc.reason, end)
                    break
                if record.topic_id != topic_id:
                    fault = _Fault("topic_mismatch", end)
                elif isinstance(record, Topic) and end == 0:
                    created, created_end = record, len(line)
                elif (
                    not isinstance(record, TopicInteraction)
                    or end == 0
                    or record.position != position + 1
                ):
                    fault = _Fault("out_of_order", end)
                elif not index.add_pending(record, end, len(line)):
                    fault = _Fault("interaction_conflict", end)
                else:
                    position += 1
                if fault is not None:
                    break
                end += len(line)
            # 这些行可能来自没有确认落盘的写入，落盘之后才能纳入索引。
            os.fsync(file.fileno())
        if created is not None:
            _sync_directory(self._root)
        return _Tail(topic_id, created, created_end, end, unfinished, fault)

    def _truncate(self, tail: _Tail) -> None:
        with open(self._path(tail.topic_id), "r+b", buffering=0) as file:
            file.truncate(tail.end)
            os.fsync(file.fileno())
        logger.warning(
            "截掉话题文件末尾没有写完的一行: topic_id=%s, dropped_bytes=%d",
            tail.topic_id,
            tail.unfinished,
        )

    # ---- 停用 ----

    def _disable(self, topic_id: str, fault: _Fault) -> None:
        if topic_id in self._disabled:
            return
        self._disabled[topic_id] = fault
        logger.error(
            "话题原文异常，停用这个话题: topic_id=%s, reason=%s, offset=%s",
            topic_id,
            fault.reason,
            fault.offset,
        )

    def _require_usable(self, topic_id: str) -> None:
        if topic_id in self._disabled:
            self._reject(topic_id)

    def _reject(self, topic_id: str) -> NoReturn:
        """错误中不带话题标识与位置：按交互标识查找的一方可能属于另一个 Workspace，日志已经记下它们。"""
        raise StorageReadError(
            details={"resource": "topic", "reason": self._disabled[topic_id].reason}
        )

    # ---- 文件 ----

    @property
    def _index_path(self) -> Path:
        return self._root / "index.db"

    def _path(self, topic_id: str) -> Path:
        if _TOPIC_ID.fullmatch(topic_id) is None:
            raise ValueError("topic_id must be a UUID in canonical form")
        return self._root / f"{topic_id}{_SUFFIX}"

    def _file_size(self, topic_id: str) -> int | None:
        try:
            return self._path(topic_id).stat().st_size
        except FileNotFoundError:
            return None

    def _list_files(self) -> dict[str, int]:
        """目录中的话题文件与长度；文件名不是话题标识的不对应任何话题。"""
        with os.scandir(self._root) as entries:
            return {
                entry.name.removesuffix(_SUFFIX): entry.stat().st_size
                for entry in entries
                if entry.name.endswith(_SUFFIX)
                and _TOPIC_ID.fullmatch(entry.name.removesuffix(_SUFFIX))
            }


def write_line(file: BinaryIO, line: bytes) -> None:
    """从当前位置写完一行；不经缓冲的文件可能一次只写下一部分。"""
    rest = memoryview(line)
    while rest:
        rest = rest[file.write(rest) :]


@contextmanager
def _reading(stage: str) -> Iterator[None]:
    """把介质与索引的故障报告为读取失败，保留原有原因。"""
    try:
        yield
    except (OSError, sqlite3.Error) as exc:
        raise StorageReadError(details={"resource": "topic", "stage": stage}) from exc


def _lock_directory(root: Path) -> BinaryIO:
    """独占目录直到返回的文件关闭或进程退出；已被占用时抛出 ``StorageOfflineError``。"""
    file = open(root / "store.lock", "a+b")
    try:
        if sys.platform == "win32":
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        file.close()
        raise StorageOfflineError(details={"resource": "topic", "reason": "locked"}) from exc
    return file


def _sync_directory(root: Path) -> None:
    """让新建文件的目录项落盘；Windows 不支持同步目录句柄，由文件自身的同步负责。"""
    if sys.platform == "win32":
        return
    descriptor = os.open(root, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


__all__ = ["FileTopicStorage"]
