"""TopicStore：话题与交互原文的持久化，以及开馆期间尚未写回的交互归属。

每个话题保存成 ``<root_dir>`` 下的一份 JSON Lines 文件：首行是建立信息，之后每轮交互追加一行，
单独打开就能读到完整的话题。``index.db`` 只用来定位，内容都能由这些文件恢复。

所有 Workspace 共用一座话题库。``topic_id`` 与 ``interaction_id`` 全局唯一，归属记在话题上，交互
经它所在的话题继承归属；交付、比较或追加之前都先核对归属。

一轮交互的归属可以先于原文登记。登记只在开馆期间保存在内存里，不占时间线上的位置，闭馆即清空。
已经写成的一轮总是由时间线回答，优先于登记与这次的选择。

写入先让原文落盘，再提交索引，因此索引只会落后于原文。中途失败时保留已经写完的一行，在下一次
调用开头补进索引，然后才回答，不会把已经收下的一轮说成从未收下。

原文缺失、缩短、不合格或与索引不符时，只停用这一个话题：不再交出或追加它的内容，也不覆盖它的
文件，其他话题照常读写。停用只记在内存里，恢复文件之后重新打开即可重新核对。

打开期间独占整个目录，原文只由这里追加，其他程序在打开期间改写文件不在支持范围内，只在读到或
追加时发现。每个操作都在一次同步调用内完成：从查重、分配位置到写成之间不让出事件循环，也没有
其他写者，因此不需要锁。
"""

from __future__ import annotations

import logging
import os
import sqlite3
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from types import MappingProxyType
from typing import BinaryIO, NamedTuple, NoReturn, cast
from uuid import uuid4

from hivememory.core.constants import NEW_TOPIC
from hivememory.core.errors import (
    ResourceNotFoundError,
    StorageOfflineError,
    StorageReadError,
    StorageWriteError,
    TopicConflictError,
    WorkspaceMismatchError,
)
from hivememory.core.models import Interaction, WorkspaceIdentity
from hivememory.memory_library.topics.index import (
    InteractionRow,
    TopicIndex,
    TopicRow,
    remove_index,
)
from hivememory.memory_library.topics.models import Topic, TopicInteraction, is_topic_id
from hivememory.memory_library.topics.records import (
    InvalidRecordError,
    TopicRecord,
    decode_record,
    encode_record,
)

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

logger = logging.getLogger(__name__)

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


class TopicStore:
    """话题的建立、交互的唯一归属与话题内的追加顺序；同一时间只能由一个实例打开同一个目录。"""

    def __init__(self, root_dir: str | Path, *, clock: Callable[[], float] = time.time) -> None:
        self._root = Path(root_dir)
        self._clock = clock
        self._lock: BinaryIO | None = None
        self._index: TopicIndex | None = None
        self._disabled: dict[str, _Fault] = {}
        # 停用的话题声称收下、但没有纳入索引的交互；查到它们时不能回答从未收下。
        self._unplaced: dict[str, str] = {}
        # 上一次写入没有确认的话题，下一次调用先核对清楚。
        self._unconfirmed: set[str] = set()
        # 本次打开后已经核对过末行、可以追加的话题。
        self._appendable: set[str] = set()
        # 尚未写成的一轮已经确定的话题：提前登记的，或追加时存储出错、结果未明的。随闭馆清空。
        self._pending: dict[str, str] = {}

    # ---- 打开与关闭 ----

    def open(self) -> None:
        """取得目录的独占访问并完成必要的恢复；失败时不留下已经取得的资源。"""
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
        """释放全部资源并清空登记；没有打开或已经关闭时直接返回。"""
        index, self._index = self._index, None
        lock, self._lock = self._lock, None
        self._pending.clear()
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

    # ---- 话题 ----

    def create_topic(self, workspace: WorkspaceIdentity, *, summary: str = "") -> Topic:
        """建立一个空话题，返回实际保存的话题；标识由库生成，不需要交互。"""
        index = self._ready_index()
        topic, _ = self._create_entry(index, workspace, summary)
        return topic

    def get_topic(self, workspace: WorkspaceIdentity, topic_id: str) -> Topic:
        """取得一个话题。

        不存在时抛出 ``ResourceNotFoundError``，属于另一个 Workspace 时抛出
        ``WorkspaceMismatchError``，错误中都不带话题标识。
        """
        index = self._ready_index()
        topic, _ = self._read_entry(index, workspace, topic_id)
        return topic

    def list_workspaces(self) -> tuple[WorkspaceIdentity, ...]:
        """有非空时间线的全部归属，每个归属一次；只读索引，不打开话题文件。

        停用的话题仍按索引计入它的归属，由 ``timeline_positions`` 与 ``scan_timelines`` 报告它的末位
        为 ``None``。空话题与只登记了归属、原文还没有到达的一轮不计入。
        """
        index = self._ready_index()
        with _reading("read"):
            return index.timeline_owners()

    def timeline_positions(self, workspace: WorkspaceIdentity) -> Mapping[str, int | None]:
        """这一归属下各非空时间线此刻的末位；停用的话题在本次开馆期间保留，末位为 ``None``。

        每次交出这次查询新建的只读位置表，之后写成的轮次不改变它。建空话题、登记归属与原样重交都
        不占时间线上的位置。只读索引，不打开话题文件。
        """
        index = self._ready_index()
        with _reading("read"):
            ends = index.timeline_positions(workspace)
        return MappingProxyType(
            {
                topic_id: None if topic_id in self._disabled else end
                for topic_id, end in ends.items()
            }
        )

    def scan_timelines(
        self, workspace: WorkspaceIdentity, *, after: int | None = None
    ) -> tuple[int, dict[str, int | None]]:
        """这一归属下时间线增长过的话题及其末位，连同下一次扫描的游标。

        ``after`` 为空时列出全部非空时间线；否则只列出上一次扫描之后有交互写成或补进索引的话题。
        停用的话题在本次开馆期间每次都列出，末位为 ``None``。游标只对同一次开馆期间、同一归属的
        下一次扫描有效；其他归属的增长也会让它前进。只读索引，不打开话题文件。
        """
        index = self._ready_index()
        with _reading("read"):
            upper, ends = index.timeline_ends(workspace, after=after, include=tuple(self._disabled))
        return upper, {
            topic_id: None if topic_id in self._disabled else end for topic_id, end in ends.items()
        }

    # ---- 交互归属与原文 ----

    def topic_of(self, workspace: WorkspaceIdentity, interaction_id: str) -> str | None:
        """这一轮所在的话题：已经写成的优先，其次是开馆期间的登记；都没有时返回 ``None``。

        不读取交互正文。
        """
        saved = self._locate(workspace, interaction_id)
        if saved is not None:
            return saved.topic_id
        pending = self._pending.get(interaction_id)
        if pending is None:
            return None
        return self.get_topic(workspace, pending).topic_id

    def get_interaction(
        self, workspace: WorkspaceIdentity, interaction_id: str
    ) -> TopicInteraction | None:
        """按交互标识取得首次写成的一轮；尚未写成时返回 ``None``，即使已经登记。"""
        saved = self._locate(workspace, interaction_id)
        if saved is None:
            return None
        with _reading("read"):
            return self._load_interaction(saved)

    def get_interactions(
        self,
        workspace: WorkspaceIdentity,
        topic_id: str,
        first_position: int,
        last_position: int,
    ) -> tuple[TopicInteraction, ...]:
        """按位置取得一个话题中首末之间（都包含）的连续整轮，内容与逐轮按标识读取的相同。

        末位超出时间线时抛出 ``ResourceNotFoundError``。只交出完整的一段：索引缺位或原文与索引
        不符时停用话题，不交出其中能读到的部分。
        """
        if first_position < 1 or last_position < first_position:
            raise ValueError("invalid interaction range")
        index = self._ready_index()
        _, row = self._read_entry(index, workspace, topic_id)
        if last_position > row.last_position:
            raise ResourceNotFoundError(details={"resource": "interaction"})
        with _reading("read"):
            locations = index.interactions_between(topic_id, first_position, last_position)
            return self._load_interactions(topic_id, locations, first_position, last_position)

    def register_interaction(
        self,
        workspace: WorkspaceIdentity,
        interaction_id: str,
        target: str,
        summary: str = "",
    ) -> str:
        """在原文到达之前登记这一轮所在的话题，返回实际话题。

        已经写成或登记过的一轮沿用原来的话题，不看这次的选择。否则 ``target`` 是已有话题的标识，
        或以 ``NEW_TOPIC`` 新开一个以 ``summary`` 为摘要的话题。登记不占时间线上的位置。
        """
        if not interaction_id:
            raise ValueError("缺少交互标识")
        known = self.topic_of(workspace, interaction_id)
        if known is not None:
            return known

        if target == NEW_TOPIC:
            topic = self.create_topic(workspace, summary=summary)
        else:
            topic = self.get_topic(workspace, target)
        self._pending[interaction_id] = topic.topic_id
        return topic.topic_id

    def append_interaction(
        self,
        workspace: WorkspaceIdentity,
        interaction: Interaction,
        target: str,
        summary: str = "",
    ) -> tuple[TopicInteraction, bool]:
        """把一轮封口的交互写进它的话题末尾，返回时间线上的记录，以及这次是否新增。

        已经写成的一轮按交互标识认出，不看这次的选择：封口内容相同时返回首次的记录与 ``False``，
        不同时抛出 ``TopicConflictError``。尚未写成时，登记过的话题优先于 ``target``；``target``
        是已有话题的标识，或以 ``NEW_TOPIC`` 新开一个以 ``summary`` 为摘要的话题。追加时存储出错，
        保留已经确定的话题，同一次开馆内重交仍写进它。
        """
        key = interaction.interaction_id
        existing = self.get_interaction(workspace, key)
        if existing is not None:
            if existing.interaction != interaction:
                raise TopicConflictError(
                    details={"reason": "interaction_differs", "interaction_id": key}
                )
            return existing, False

        # get_interaction 已经取得可用的索引，同步写回期间没有闭馆的时机。
        index = cast(TopicIndex, self._index)
        actual = self._pending.get(key, target)
        if actual == NEW_TOPIC:
            topic, tail = self._create_entry(index, workspace, summary)
        else:
            topic, tail = self._read_entry(index, workspace, actual)

        record = TopicInteraction(
            topic_id=topic.topic_id,
            position=tail.last_position + 1,
            received_at=self._clock(),
            interaction=interaction,
        )
        try:
            self._write(index, record, tail)
        except (StorageReadError, StorageWriteError):
            self._pending[key] = topic.topic_id
            raise
        self._pending.pop(key, None)
        return record, True

    # ---- 定位、建题与取题 ----

    def _locate(self, workspace: WorkspaceIdentity, interaction_id: str) -> InteractionRow | None:
        """已经写成的一轮在索引中的位置；先完成恢复，再核对它所在话题的归属。"""
        index = self._ready_index()
        with _reading("read"):
            saved = index.interaction(interaction_id)
        if saved is None:
            if interaction_id in self._unplaced:
                self._require_usable(self._unplaced[interaction_id])
            return None

        self.get_topic(workspace, saved.topic_id)
        # 写成之后由时间线回答，留下的登记不再有用。
        self._pending.pop(interaction_id, None)
        return saved

    def _create_entry(
        self, index: TopicIndex, workspace: WorkspaceIdentity, summary: str
    ) -> tuple[Topic, TopicRow]:
        """写下新话题的首行，返回话题与它此刻的末位和末端。"""
        topic = Topic(
            topic_id=str(uuid4()),
            workspace_identity=workspace,
            created_at=self._clock(),
            topic_summary=summary,
        )
        end = self._write(index, topic)
        return topic, TopicRow(workspace, 0, end)

    def _read_entry(
        self, index: TopicIndex, workspace: WorkspaceIdentity, topic_id: str
    ) -> tuple[Topic, TopicRow]:
        """读出话题的首行并核对归属，返回话题与它此刻的末位和末端。"""
        self._require_usable(topic_id)
        with _reading("read"):
            row = index.topic(topic_id)
            if row is None:
                raise ResourceNotFoundError(details={"resource": "topic"})
            topic = self._load_topic(topic_id, row)
        _require_owner(topic, workspace)
        return topic, row

    # ---- 写入 ----

    def _write(self, index: TopicIndex, record: TopicRecord, tail: TopicRow | None = None) -> int:
        """写下一行原文并提交索引，返回这一行的字节数。

        ``tail`` 为空时写新话题的首行，文件必须由这次调用新建；否则在 ``tail`` 记下的末端之后追加
        一轮。
        """
        line = encode_record(record)
        key = record.topic_id
        if tail is not None:
            self._verify_end(index, key, tail)

        with self._confirming(key) as step:
            with open(self._path(key), "xb" if tail is None else "r+b", buffering=0) as file:
                if tail is not None:
                    file.seek(tail.indexed_offset)
                write_line(file, line)
                step("sync")
                os.fsync(file.fileno())
            if tail is None:
                _sync_directory(self._root)

            step("index")
            with index.transaction():
                if isinstance(record, Topic):
                    index.add_topic(record, len(line))
                else:
                    assert tail is not None
                    index.add_interaction(record, tail.indexed_offset, len(line))
        return len(line)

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

    def _verify_end(self, index: TopicIndex, topic_id: str, tail: TopicRow) -> None:
        """核对文件恰好止于 ``tail`` 记下的末端；末行的内容每次打开后只核对一次。

        空话题的末行就是刚刚读过或写下的首行，不再重读。
        """
        with _reading("read"):
            if self._file_size(topic_id) != tail.indexed_offset:
                self._reconcile([topic_id])
                self._require_usable(topic_id)
                # 文件里多出的完整行已经补进索引，末位随之改变，这次追加的位置不再成立。
                raise StorageReadError(
                    details={"resource": "topic", "topic_id": topic_id, "reason": "file_changed"}
                )
            if topic_id not in self._appendable:
                if tail.last_position:
                    last = index.interaction_at(topic_id, tail.last_position)
                    assert last is not None
                    self._load_interaction(last)
                self._appendable.add(topic_id)

    # ---- 按索引读一行并核对 ----

    def _load_topic(self, topic_id: str, row: TopicRow) -> Topic:
        with self._open_for_read(topic_id) as file:
            record = self._read_record(file, topic_id, 0, None)
        if (
            not isinstance(record, Topic)
            or record.topic_id != topic_id
            or record.workspace_identity != row.workspace_identity
        ):
            self._reject_index_mismatch(topic_id, 0)
        return record

    def _load_interaction(self, row: InteractionRow) -> TopicInteraction:
        with self._open_for_read(row.topic_id) as file:
            file.seek(row.line_offset)
            return self._read_indexed_interaction(file, row)

    def _load_interactions(
        self, topic_id: str, locations: list[InteractionRow], first: int, last: int
    ) -> tuple[TopicInteraction, ...]:
        """从第一行起顺读索引记下的各行。

        索引中同一话题的位置不重复，条数相符就说明从首到末一轮不缺；缺了就与话题的末位不符。
        """
        if len(locations) != last - first + 1:
            self._reject_index_mismatch(topic_id, None)
        with self._open_for_read(topic_id) as file:
            file.seek(locations[0].line_offset)
            return tuple(self._read_indexed_interaction(file, row) for row in locations)

    def _read_indexed_interaction(self, file: BinaryIO, row: InteractionRow) -> TopicInteraction:
        """在当前位置读出索引记下的一轮并逐项对照；当前位置不是这一行的开头也算不符。"""
        if file.tell() != row.line_offset:
            self._reject_index_mismatch(row.topic_id, row.line_offset)
        record = self._read_record(file, row.topic_id, row.line_offset, row.line_length)
        if not isinstance(record, TopicInteraction) or (
            record.interaction.interaction_id,
            record.topic_id,
            record.position,
            record.received_at,
        ) != (row.interaction_id, row.topic_id, row.position, row.received_at):
            self._reject_index_mismatch(row.topic_id, row.line_offset)
        return record

    @contextmanager
    def _open_for_read(self, topic_id: str) -> Iterator[BinaryIO]:
        """打开话题文件读取；文件不在了就停用话题。"""
        try:
            file = open(self._path(topic_id), "rb")
        except FileNotFoundError:
            self._disable(topic_id, _Fault("file_missing"))
            self._reject(topic_id)
        with file:
            yield file

    def _read_record(
        self, file: BinaryIO, topic_id: str, offset: int, length: int | None
    ) -> TopicRecord:
        """从当前位置 ``offset`` 读出一行；``length`` 为空时读到行尾。读不出合格的一行就停用话题。

        读完一行之后文件停在下一行的开头。
        """
        line = file.readline() if length is None else file.read(length)
        # 只在这一行没有换行时多读一个字节，判断文件是否到此为止；这时无论如何都不再往下读。
        cut_short = not line.endswith(b"\n") and not file.read(1)
        try:
            if not cut_short:
                return decode_record(line)
            fault = _Fault("file_truncated", offset)
        except InvalidRecordError as exc:
            fault = _Fault(exc.reason, offset)
        self._disable(topic_id, fault)
        self._reject(topic_id)

    def _reject_index_mismatch(self, topic_id: str, offset: int | None) -> NoReturn:
        self._disable(topic_id, _Fault("index_mismatch", offset))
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
            # 首行没有写完的文件不对应任何话题，原样留在目录。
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
        if not is_topic_id(topic_id):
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
                if entry.name.endswith(_SUFFIX) and is_topic_id(entry.name.removesuffix(_SUFFIX))
            }


def _require_owner(topic: Topic, workspace: WorkspaceIdentity) -> None:
    """错误中不带话题标识：请求方可能只给了交互标识，不应由此得知它在另一个 Workspace 的位置。"""
    if topic.workspace_identity != workspace:
        raise WorkspaceMismatchError(details={"resource": "topic"})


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


__all__ = ["TopicStore"]
