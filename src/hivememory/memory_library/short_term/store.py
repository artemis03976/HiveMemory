"""短期记忆的存储：每个话题一条只追加的日志，内存中放池中话题的读取值。

短期存储只记持久化事实；折叠、沉淀、退役与路由的策略和 lease 都不在本模块。
"""

from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from uuid import uuid4

from hivememory.core.models import (
    LogicalBlock,
    TopicData,
    TopicFold,
    WorkspaceAssetRef,
    WorkspaceIdentity,
)
from hivememory.engines.perception.models import TriggerReason
from hivememory.memory_library.models import StorageHealthComponent
from hivememory.memory_library.short_term.topic_log import (
    UNNAMED_TOPIC_TITLE,
    TopicCreatedRecord,
    TopicFoldRecord,
    TopicGeneratedMemoriesRecord,
    TopicInteractionRecord,
    TopicLogRecord,
    TopicNamedRecord,
    TopicProgressEntryRecord,
    TopicRetiredRecord,
    TopicSettledRecord,
    apply_fold,
    apply_generated_memories,
    apply_interaction,
    apply_named,
    apply_progress_entry,
    apply_settled,
    decode_topic_record,
    encode_topic_record,
    replay_topic_log,
    topic_from_created,
)

logger = logging.getLogger(__name__)


class ShortTermStoragePort(ABC):
    """
    短期存储 Port：每个话题一条只追加的日志，按话题 ID 存取。

    一行是一条已经编码的记录（不含换行），记录的含义与编解码属于 ``ShortTermMemoryStore``；
    Port 只保证一行要么完整写下、要么不留痕迹。话题 ID 全局唯一，Workspace 归属写在日志的
    第一条记录里。

    感知热路径使用同步接口，Port 也是同步契约：写入在返回之前交给操作系统，进程崩溃不丢；
    不保证断电耐久。

    实现：
        JsonlShortTermStorage（每个话题一个 JSON Lines 文件）
    """

    @abstractmethod
    def append(self, topic_id: str, line: bytes) -> None:
        """在话题日志末尾追加一行，日志不存在时新建。

        失败时日志回到追加之前的长度，错误照常传播。
        """

    @abstractmethod
    def read_all(self) -> dict[str, list[bytes]]:
        """读回全部话题日志的完整行，按话题 ID 分组；启动时调用。

        最后一行不完整（写入中途进程退出）时丢弃，并从日志中截掉。
        """

    @abstractmethod
    def reject(self, topic_id: str) -> str:
        """把读不回的话题日志移到一旁保留，返回它的新位置；之后不再读回它。"""

    @abstractmethod
    def delete(self, topic_id: str) -> bool:
        """删除话题日志；日志不存在时返回 ``False``。"""

    async def check_health(self) -> StorageHealthComponent:
        return StorageHealthComponent(name="short_term", healthy=True)


@dataclass(frozen=True)
class LoadedTopicLogs:
    """启动时读回话题日志的结果。

    ``topics`` 是没有退役、已经回到话题池的话题；``retired`` 是已经退役、最后一次沉淀没有
    完成的话题及其退役记录，日志保留，等待重新发起这次沉淀；``rejected_files`` 是读不回、
    移到一旁的日志。
    """

    topics: list[TopicData]
    retired: list[tuple[TopicData, TopicRetiredRecord]]
    rejected_files: list[str]


class ShortTermMemoryStore:
    """短期话题的存储：每个话题一条只追加的日志，内存中放池中话题的读取值。

    写入方法不检查话题状态：谁能写、何时写由 ``TopicWorkingSet`` 的 lease 保证，同一话题的写入
    一个接一个。每次写入在锁内套用记录算出新值（构造校验失败直接抛出，什么都不写）、经 Port 追加、
    再替换内存中的值：先落盘再改内存，追加失败时内存不变、错误照常传播。话题不存在时写入方法
    什么都不写，返回 ``None``。

    读取只读内存，原样返回 frozen 实例；磁盘只在写入时追加、在启动时由 :meth:`load` 读回。

    退役的话题离开话题池，日志保留到最后一次沉淀完成后删除；其间只有 :meth:`append_settled`、
    :meth:`append_generated_memories`、:meth:`get_generated_memories`、:meth:`append_fold`、
    :meth:`get_folds`、:meth:`topic_of_interaction` 与 :meth:`delete` 还能找到它。
    """

    def __init__(self, port: ShortTermStoragePort) -> None:
        self._port = port
        # 话题 ID 全局唯一，读取时再核对 Workspace 归属。
        self._topics: dict[str, TopicData] = {}
        self._retired: dict[str, TopicData] = {}
        # 交互标识 → 收下这一轮的话题，覆盖日志还在的话题（池中的与等最后一次沉淀的退役话题）。
        # 交互提交队列只在进程内，重启之后由这里回答一轮交互落在哪个话题；启动时从日志重建。
        self._interaction_topics: dict[str, str] = {}
        # 保护“读当前值 → 追加 → 替换”的原子性。
        self._lock = threading.RLock()

    # ========== 读取 ==========

    def get(self, belong_to: WorkspaceIdentity, topic_id: str) -> TopicData | None:
        """读取池中话题的读取值；访问追踪在 WorkingSet，不在此处。"""
        with self._lock:
            return _owned(self._topics.get(topic_id), belong_to)

    def list_by_workspace(
        self,
        belong_to: WorkspaceIdentity,
        *,
        include_empty: bool = True,
    ) -> list[TopicData]:
        """列出 Workspace 内池中的话题。"""
        with self._lock:
            return [
                topic
                for topic in self._topics.values()
                if topic.workspace_identity == belong_to and (include_empty or topic.has_content)
            ]

    def get_generated_memories(
        self, belong_to: WorkspaceIdentity, topic_id: str
    ) -> frozenset[str] | None:
        """本话题生成的记忆；退役话题的日志删除之前同样交出，话题不存在时返回 ``None``。"""
        topic = self._get_including_retired(belong_to, topic_id)
        return None if topic is None else topic.topic_generated_memory_ids

    def get_folds(
        self, belong_to: WorkspaceIdentity, topic_id: str
    ) -> tuple[TopicFold, ...] | None:
        """话题当前的折叠记录；退役话题的日志删除之前同样交出，话题不存在时返回 ``None``。"""
        topic = self._get_including_retired(belong_to, topic_id)
        return None if topic is None else topic.folds

    def topic_of_interaction(self, belong_to: WorkspaceIdentity, interaction_id: str) -> str | None:
        """收下这一轮交互的话题；只认日志还在、属于 ``belong_to`` 的话题，找不到时返回 ``None``。"""
        with self._lock:
            topic_id = self._interaction_topics.get(interaction_id)
            if topic_id is None or self._get_including_retired(belong_to, topic_id) is None:
                return None
            return topic_id

    def _get_including_retired(
        self, belong_to: WorkspaceIdentity, topic_id: str
    ) -> TopicData | None:
        """池中的话题，或日志还在的退役话题。"""
        with self._lock:
            topic = _owned(self._topics.get(topic_id), belong_to)
            if topic is None:
                topic = _owned(self._retired.get(topic_id), belong_to)
            return topic

    # ========== 写入 ==========

    def create(
        self,
        belong_to: WorkspaceIdentity,
        topic_title: str = UNNAMED_TOPIC_TITLE,
        topic_summary: str = "",
        *,
        topic_id: str | None = None,
    ) -> TopicData:
        """建立新话题，写下它的第一条记录，返回初始读取值。

        话题 ID 全局唯一：给出的 ID 已被任何 Workspace 的话题占用时以 ``ValueError`` 拒绝。
        """
        record = TopicCreatedRecord(
            at=_now(),
            workspace_identity=belong_to,
            topic_title=topic_title,
            topic_summary=topic_summary,
        )
        topic_id = topic_id or str(uuid4())
        with self._lock:
            if topic_id in self._topics or topic_id in self._retired:
                raise ValueError(f"topic '{topic_id}' already exists")
            topic = topic_from_created(topic_id, record)
            self._port.append(topic_id, encode_topic_record(record))
            self._topics[topic_id] = topic
            return topic

    def append_interaction(
        self,
        belong_to: WorkspaceIdentity,
        topic_id: str,
        *,
        block: LogicalBlock,
        asset_refs: tuple[WorkspaceAssetRef, ...] = (),
        interaction_id: str | None = None,
        model_used: str | None = None,
    ) -> TopicData | None:
        """话题接收一轮交互：追加到交互记录，并以 ``asset_id`` 幂等绑定这一轮的附件。"""
        record = TopicInteractionRecord(
            at=_now(),
            block=block,
            asset_refs=asset_refs,
            interaction_id=interaction_id,
            model_used=model_used,
        )
        with self._lock:
            written = self._append(belong_to, topic_id, record, apply_interaction)
            if written is not None and interaction_id is not None:
                self._interaction_topics[interaction_id] = topic_id
            return written

    def append_fold(
        self,
        belong_to: WorkspaceIdentity,
        topic_id: str,
        *,
        folded_block_ids: Sequence[str],
        summary: str,
    ) -> TopicData | None:
        """追加一次折叠；``folded_block_ids`` 不从当前折叠位置开始时构造校验失败。"""
        record = TopicFoldRecord(
            at=_now(),
            folded_block_ids=tuple(folded_block_ids),
            summary=summary,
            covers_earlier_folds=False,
        )
        return self._append(belong_to, topic_id, record, apply_fold, include_retired=True)

    def append_settled(
        self, belong_to: WorkspaceIdentity, topic_id: str, *, settled_until: int
    ) -> TopicData | None:
        """记下一次沉淀完成、覆盖到第几个交互；话题的 ``settled_until`` 只往前推进。"""
        record = TopicSettledRecord(at=_now(), interaction_count=settled_until)
        return self._append(belong_to, topic_id, record, apply_settled, include_retired=True)

    def append_generated_memories(
        self,
        belong_to: WorkspaceIdentity,
        topic_id: str,
        *,
        generated: Collection[str],
        absorbed_into: Mapping[str, str],
    ) -> TopicData | None:
        """记下本话题新写下的记忆与合并的改指；退役话题同样记下，随退役的最后一次沉淀要认得它们。"""
        record = TopicGeneratedMemoriesRecord(
            at=_now(), generated=frozenset(generated), absorbed_into=dict(absorbed_into)
        )
        return self._append(
            belong_to, topic_id, record, apply_generated_memories, include_retired=True
        )

    def append_progress_entry(
        self,
        belong_to: WorkspaceIdentity,
        topic_id: str,
        *,
        text: str,
        covered: Sequence[LogicalBlock],
        covered_until: int,
    ) -> TopicData | None:
        """在进展记录末尾追加一条，覆盖 ``covered`` 这几轮、到 ``covered_until`` 为止。

        不从当前覆盖到的位置开始时构造校验失败。只记到池中的话题（退役的不再有人读进展）。
        """
        last = covered[-1].turn
        record = TopicProgressEntryRecord(
            at=_now(),
            text=text,
            from_turn_id=covered[0].turn.turn_id,
            to_turn_id=last.turn_id,
            to_event_seq=last.turn_events[-1].sequence,
            covered_until=covered_until,
        )
        return self._append(belong_to, topic_id, record, apply_progress_entry)

    def append_named(
        self, belong_to: WorkspaceIdentity, topic_id: str, *, title: str, summary: str
    ) -> TopicData | None:
        """为话题写下命名，话题从此算已经命名。只记到池中的话题（退役的不再被路由读到）。"""
        record = TopicNamedRecord(at=_now(), topic_title=title, topic_summary=summary)
        return self._append(belong_to, topic_id, record, apply_named)

    def retire(
        self, belong_to: WorkspaceIdentity, topic_id: str, *, reason: TriggerReason
    ) -> TopicData | None:
        """话题退役：写下退役记录，读取值离开话题池，日志保留到最后一次沉淀完成。"""
        record = TopicRetiredRecord(at=_now(), reason=reason)
        with self._lock:
            topic = _owned(self._topics.get(topic_id), belong_to)
            if topic is None:
                return None
            self._port.append(topic_id, encode_topic_record(record))
            del self._topics[topic_id]
            self._retired[topic_id] = topic
            return topic

    def delete(self, belong_to: WorkspaceIdentity, topic_id: str) -> bool:
        """删除话题的日志与读取值（含退役的），不存在返回 ``False``；占用由调用方以 lease 检查。"""
        with self._lock:
            if (
                _owned(self._topics.get(topic_id), belong_to) is None
                and _owned(self._retired.get(topic_id), belong_to) is None
            ):
                return False
            self._port.delete(topic_id)
            self._topics.pop(topic_id, None)
            self._retired.pop(topic_id, None)
            self._interaction_topics = {
                interaction_id: owner
                for interaction_id, owner in self._interaction_topics.items()
                if owner != topic_id
            }
            return True

    def _append[R: TopicLogRecord](
        self,
        belong_to: WorkspaceIdentity,
        topic_id: str,
        record: R,
        apply: Callable[[TopicData, R], TopicData],
        *,
        include_retired: bool = False,
    ) -> TopicData | None:
        """套用 ``record``、追加到日志并替换读取值；话题不存在时什么都不写。

        ``include_retired`` 为真时，池中没有的话题再到日志还在的退役话题中找。
        """
        with self._lock:
            table = self._topics
            topic = _owned(table.get(topic_id), belong_to)
            if topic is None and include_retired:
                table = self._retired
                topic = _owned(table.get(topic_id), belong_to)
            if topic is None:
                return None
            updated = apply(topic, record)
            self._port.append(topic_id, encode_topic_record(record))
            table[topic_id] = updated
            return updated

    # ========== 启动时读回 ==========

    def load(self) -> LoadedTopicLogs:
        """读回全部话题日志并重放；启动时、接收交互之前调用一次。

        未退役的进入话题池；已退役、最后一次沉淀没完成的留着日志，等调用方重新发起；已退役、沉淀
        都已完成的（删日志前进程退出）删除日志。某一行读不回或重放时构造校验失败的日志整个移到
        一旁（rejected），不读回。
        """
        topics: list[TopicData] = []
        retired: list[tuple[TopicData, TopicRetiredRecord]] = []
        rejected: list[str] = []
        interaction_topics: dict[str, str] = {}
        for topic_id, lines in self._port.read_all().items():
            try:
                records = [decode_topic_record(line) for line in lines]
                topic, retired_record = replay_topic_log(topic_id, records)
            except ValueError:
                rejected_file = self._port.reject(topic_id)
                logger.error(
                    "话题日志无法读回: reason=topic_log_unreadable, topic_id=%s, rejected_file=%s",
                    topic_id,
                    rejected_file,
                    exc_info=True,
                )
                rejected.append(rejected_file)
                continue
            if retired_record is None:
                topics.append(topic)
            elif topic.has_unsettled_interactions:
                retired.append((topic, retired_record))
            else:
                self._port.delete(topic_id)
                continue
            interaction_topics.update(
                (record.interaction_id, topic_id)
                for record in records
                if isinstance(record, TopicInteractionRecord) and record.interaction_id is not None
            )
        with self._lock:
            self._topics.update((topic.topic_id, topic) for topic in topics)
            self._retired.update((topic.topic_id, topic) for topic, _ in retired)
            self._interaction_topics.update(interaction_topics)
        return LoadedTopicLogs(topics=topics, retired=retired, rejected_files=rejected)

    async def check_health(self) -> StorageHealthComponent:
        return await self._port.check_health()


def _owned(topic: TopicData | None, belong_to: WorkspaceIdentity) -> TopicData | None:
    """话题属于 ``belong_to`` 时原样返回；另一个 Workspace 的同名话题按不存在处理。"""
    if topic is None or topic.workspace_identity != belong_to:
        return None
    return topic


def _now() -> float:
    return datetime.now().timestamp()


__all__ = ["LoadedTopicLogs", "ShortTermMemoryStore", "ShortTermStoragePort"]
