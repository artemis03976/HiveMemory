"""短期记忆库：进展条目的存储端口与 Store。

短期库只保存进展条目，交互原文由话题时间线保管。端口约定条目的存取与开闭语义，各种存储介质都须一致；
Store 开闭存储并记下是否打开，在一个 Workspace 下把正文与取回的整轮材料写成下一条进展。
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence

from hivememory.core.errors import StorageWriteError, TopicConflictError
from hivememory.core.models import ProgressEntry, TopicInteraction, WorkspaceIdentity

logger = logging.getLogger(__name__)


class ShortTermStoragePort(ABC):
    """短期库的存储端口：按 Workspace 与话题存取进展条目。

    条目以 Workspace、话题与编号定位。打不开时以 ``StorageOfflineError`` 报告；读取失败以
    ``StorageReadError`` 报告，不当作没有条目；写入未能确认成功时以 ``StorageWriteError`` 报告，这时
    条目可能已经写下。

    打开、读写与关闭一经开始执行就会做完：调用方取消等待时，等它真正结束再传播取消。
    """

    @abstractmethod
    async def initialize(self) -> None:
        """打开存储；已经打开时什么也不做，打不开时不改动已有的数据。"""

    @abstractmethod
    async def close(self) -> None:
        """关闭存储：等先于关闭交来的读写结束再释放，之后交来的读写不再执行。

        关闭途中出错时照样释放取得的资源，再报告最先的错误。没有打开时（还没初始化，或初始化失败）直接
        返回，可以重复调用：启动被取消或开库失败之后，调用方不论是否记下了打开成功，都交给这里释放实际
        取得的连接。
        """

    @abstractmethod
    async def list_entries(
        self,
        belong_to: WorkspaceIdentity,
        topic_id: str,
        *,
        first_entry: int | None = None,
        last_entry: int | None = None,
    ) -> tuple[ProgressEntry, ...]:
        """按编号递增返回指定话题第 ``first_entry``～``last_entry`` 条，首末都包含；尚无条目时为空。

        编号从 1 起。省略 ``first_entry`` 从第一条开始，省略 ``last_entry`` 读到末条。负数从末条向前数，
        ``-1`` 是末条：以这次读取看到的末条编号 ``N`` 换算，``k`` 对应 ``N + 1 + k``，没有条目时 ``N``
        为 0。换算后与 ``[1, N]`` 取交集，首末倒置或落在这个范围之外时为空。任一端为 0 时以
        ``ValueError`` 拒绝。

        确定末条与取回条目在一次一致的读取中完成：读取期间的追加整体落在这次读取之前或之后，不会出现
        按旧末条换算、却取回新条目的结果。
        """

    @abstractmethod
    async def get_entry(
        self, belong_to: WorkspaceIdentity, topic_id: str, entry_number: int
    ) -> ProgressEntry | None:
        """取回指定编号的条目；没有这一条时为 ``None``。"""

    @abstractmethod
    async def last_positions(
        self, belong_to: WorkspaceIdentity, topic_ids: Sequence[str]
    ) -> dict[str, int]:
        """一次给出各话题末条覆盖到的末轮位置，不加载正文；尚无条目的话题不在结果中。"""

    @abstractmethod
    async def append_entry(self, belong_to: WorkspaceIdentity, entry: ProgressEntry) -> None:
        """原子地核对已存的末条并追加 ``entry``。

        首条的编号与起始位置都是 1；此后编号比已存末条大 1，起始位置紧接末条的末轮。任一条件不
        满足时以 ``TopicConflictError`` 拒绝（``reason`` 为 ``progress_not_contiguous``），已存
        条目不变。
        """


class ShortTermMemoryStore:
    """在一个 Workspace 下把正文与整轮材料写成下一条进展，并按编号读回。

    材料是调用方从话题时间线取回的一段连续整轮，接续的依据是调用方取材时读到的末条：新条目的
    编号与起始位置都由它推出。范围、原文依据与写成时间由 Store 从材料与时钟确定，不由调用方
    给出。提交时端口原子地核对已存末条，另一个写作者已经接上时本次以冲突拒绝。
    """

    def __init__(
        self, storage: ShortTermStoragePort, *, clock: Callable[[], float] = time.time
    ) -> None:
        self._storage = storage
        self._clock = clock
        self._opened = False

    @property
    def opened(self) -> bool:
        """短期库是否已经打开、可以读写。"""
        return self._opened

    async def open(self) -> None:
        """打开短期库；打不开时以 ``StorageOfflineError`` 报告，``opened`` 保持为假。

        等待途中被取消时 ``opened`` 同样保持为假，存储却可能已经打开，仍须调用 ``close``。
        """
        await self._storage.initialize()
        self._opened = True

    async def close(self) -> None:
        """关闭短期库，不论是否记下了打开成功都交给存储释放；出错时照样记为没有打开。可以重复调用。"""
        try:
            await self._storage.close()
        finally:
            self._opened = False

    async def list_entries(
        self,
        belong_to: WorkspaceIdentity,
        topic_id: str,
        *,
        first_entry: int | None = None,
        last_entry: int | None = None,
    ) -> tuple[ProgressEntry, ...]:
        """按编号递增返回指定话题第 ``first_entry``～``last_entry`` 条进展，范围的写法同存储端口；
        省略两端时为全部进展，尚无进展时为空。"""
        return await self._storage.list_entries(
            belong_to, topic_id, first_entry=first_entry, last_entry=last_entry
        )

    async def get_entry(
        self, belong_to: WorkspaceIdentity, topic_id: str, entry_number: int
    ) -> ProgressEntry | None:
        """取回指定编号的进展；没有这一条时为 ``None``。"""
        return await self._storage.get_entry(belong_to, topic_id, entry_number)

    async def last_positions(
        self, belong_to: WorkspaceIdentity, topic_ids: Sequence[str]
    ) -> dict[str, int]:
        """各话题已写成到的末轮位置；尚无进展的话题为 0，不加载正文。"""
        if not topic_ids:
            return {}
        found = await self._storage.last_positions(belong_to, topic_ids)
        return {topic_id: found.get(topic_id, 0) for topic_id in topic_ids}

    async def append_entry(
        self,
        belong_to: WorkspaceIdentity,
        topic_id: str,
        *,
        previous: ProgressEntry | None,
        interactions: Sequence[TopicInteraction],
        text: str,
    ) -> ProgressEntry:
        """把 ``text`` 写成紧接 ``previous`` 的一条进展，返回写下的条目。

        ``previous`` 是取材时读到的末条，尚无进展时为 ``None``。``interactions`` 必须是
        ``topic_id`` 的一段非空、位置连续的整轮，正文去除首尾空白后非空，否则以 ``ValueError``
        拒绝。材料不从 ``previous`` 的末轮之后开始时以 ``TopicConflictError`` 拒绝。

        端口报告写入结果不明时按原编号回读：读到的正是这一条就算写成；没有这一条时原样报告写入
        失败；已是另一条时报告冲突。
        """
        entry = self._next_entry(topic_id, previous, interactions, text)
        try:
            await self._storage.append_entry(belong_to, entry)
        except StorageWriteError as error:
            logger.warning(
                "进展的写入结果不明，按编号回读核对: topic_id=%s, entry_number=%s",
                topic_id,
                entry.entry_number,
            )
            stored = await self._storage.get_entry(belong_to, topic_id, entry.entry_number)
            if stored is None:
                raise
            if stored != entry:
                raise TopicConflictError(
                    details={
                        "reason": "progress_not_contiguous",
                        "topic_id": topic_id,
                        "recorded_until": await self._recorded_until(belong_to, topic_id),
                    }
                ) from error
        logger.info(
            "写下一条进展: topic_id=%s, entry_number=%s, first_position=%s, last_position=%s",
            topic_id,
            entry.entry_number,
            entry.first_position,
            entry.last_position,
        )
        return entry

    def _next_entry(
        self,
        topic_id: str,
        previous: ProgressEntry | None,
        interactions: Sequence[TopicInteraction],
        text: str,
    ) -> ProgressEntry:
        """核对材料并构造紧接 ``previous`` 的条目，不访问存储。"""
        if not interactions:
            raise ValueError("progress entry needs at least one interaction")
        if previous is not None and previous.topic_id != topic_id:
            raise ValueError("previous progress entry belongs to another topic")
        first = interactions[0]
        for offset, item in enumerate(interactions):
            if item.topic_id != topic_id:
                raise ValueError("interactions must all belong to the topic")
            if item.position != first.position + offset:
                raise ValueError("interaction positions must be contiguous")
        recorded_until = 0 if previous is None else previous.last_position
        if first.position != recorded_until + 1:
            raise TopicConflictError(
                details={
                    "reason": "progress_not_contiguous",
                    "topic_id": topic_id,
                    "recorded_until": recorded_until,
                }
            )
        last = interactions[-1]
        return ProgressEntry(
            topic_id=topic_id,
            entry_number=1 if previous is None else previous.entry_number + 1,
            text=text,
            written_at=self._clock(),
            first_position=first.position,
            last_position=last.position,
            from_interaction_id=first.interaction.interaction_id,
            to_interaction_id=last.interaction.interaction_id,
            to_event_seq=last.interaction.turn_events[-1].sequence,
        )

    async def _recorded_until(self, belong_to: WorkspaceIdentity, topic_id: str) -> int:
        """已存末条的末轮位置，没有条目时为 0。"""
        entries = await self._storage.list_entries(belong_to, topic_id)
        return entries[-1].last_position if entries else 0


__all__ = ["ShortTermMemoryStore", "ShortTermStoragePort"]
