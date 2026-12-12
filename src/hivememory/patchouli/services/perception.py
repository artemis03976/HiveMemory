"""Patchouli 感知使魔：话题的接入与读取，以及话题扫描。

话题（topic，即短期记忆）是一段讨论或一项工作接收到的全部交互。内容在 ``ShortTermMemoryStore``
（每个话题一条只追加、随时落盘的日志），驻留记录与占用在 ``TopicWorkingSet``，算法在
``MemoryPerceptionEngine``。话题的机制分在三处，共用同一份存储与驻留记录，都不另存话题状态：感知
接收交互、为写入预先确定话题、把生成一侧的结果记回话题并交出查询，按时扫描话题池；
``TopicLifecycle`` 负责沉淀、退役、为新话题腾位置与删除；``TopicMaintenance`` 负责写进展记录与命名。

话题的位置
==========

每个位置都是“处理到第几轮”，即覆盖到的交互数。日志里四个，是 ``TopicData`` 的属性：
``interaction_count``（接收交互）、``folded_until``（一次性沉淀的折叠）、``recorded_until``（写进展
记录）、``settled_until``（沉淀到达终态）；进程内两个在驻留记录上：``settling_until``（在途沉淀）与
``progress_failed_until``（写进展记录失败）。它们各自推进，都不切分材料：沉淀总是冻结全部交互与
折叠记录。感知从不自己触发折叠，``folded_until`` 只由一次性沉淀的折叠推进。

触发表
======

每个触发写四项：看什么、做什么、推进哪个位置、失败与关闭时怎样。

接收一轮交互（``receive_interaction``，交互提交队列调用）
    看什么：目标是不是新话题；新话题时池是否已满。
    做什么：池满先由话题的生命周期腾位置，再建立新话题；取 lease 追加这一轮，刷新访问时间；还没有
        命名时开始一次命名（话题的维护）。
    推进：``interaction_count``。
    失败：这一轮没有写入。确定目标话题超过时限时以超时失败，排队等 lease 不计入；池满且全部被占用
        时 ``TopicBusyError``，提交队列稍后重试；目标不在池中（含排队期间被退役或删除）时
        ``ResourceNotFoundError``，提交方可以重新路由。已经建立的空新话题由话题扫描退役。

话题扫描（``scan_topics_once``，维护调度器按时调用）
    看什么：每个没有被占用的驻留话题。
    做什么：先问话题的维护该不该写进展记录（开始一件，不等它写完），再问话题的生命周期该不该沉淀；
        两者以同一条规则判断，各自的条件见它们的触发表。
    推进：感知不推进，由两边各自推进。
    失败：两边各自处理，扫描不向上抛出接纳失败。

一次性沉淀的折叠（``fold``，一次性沉淀的生成任务准备请求时经本地路由调用）
    看什么：冻结的交互中，话题当前最后一次折叠之后的原文是否超过折叠阈值。
    做什么：不取 lease；超过时为除最近几轮之外的轮次写摘要并追加到日志，退役话题的日志删除之前同样
        追加（随退役执行的最后一次沉淀可能还排在后面）；交还这次生成要用的全部折叠记录。
    推进：``folded_until``。
    失败：模型写不成时摘要只有标题与代码取出的部分；磁盘写不下时话题不变，记日志与失败事件；两种
        情况都照常折叠，不抛给生成任务。

lease
=====

lease 是同一话题的占用权（``TopicWorkingSet``）。接收交互排队等（先来先到），保证这一轮的追加不与
同一话题的沉淀、删除或腾位置交错。感知中另外两项写入不取 lease，都只往后追加：

- 一次性沉淀的折叠：读当前折叠与写回之间只有同一话题的另一次沉淀会追加折叠，而同一话题的沉淀在
  生成队列中依次执行；新到的交互不改变折叠位置。
- 记下本话题生成的记忆：这个集合与交互、折叠和沉淀位置都不相交。

它们与沉淀的接纳交错时，存储总在最新的读取值上套用，谁也不覆盖谁；存储自己的锁只在每一次读写内
持有、不跨 await，与 lease 是两把锁。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal

from hivememory.components.events.bus import NullRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.core.contracts.runtime_events import RuntimeEventType
from hivememory.core.errors import ResourceNotFoundError
from hivememory.core.models import (
    ActorIdentity,
    LogicalBlock,
    TopicData,
    TopicFold,
    WorkspaceAssetRef,
    WorkspaceIdentity,
    topic_excerpt,
)
from hivememory.core.protocol.models import InteractionPayload
from hivememory.engines.perception.memory_perception_engine import MemoryPerceptionEngine
from hivememory.patchouli.services.topic_lifecycle import TopicLifecycle
from hivememory.patchouli.services.topic_maintenance import TopicMaintenance
from hivememory.patchouli.services.topic_working_set import TopicWorkingSet

if TYPE_CHECKING:
    from hivememory.memory_library.short_term.store import ShortTermMemoryStore

logger = logging.getLogger(__name__)


class PerceptionFamiliar:
    """感知业务门面：话题的接入与读取、话题扫描，规则见模块说明的触发表。

    话题的建立与写回折叠各发一个 ``topic.*`` 事件，写回折叠失败时也发；事件只是旁路观测，发布
    失败不影响话题的存储。
    """

    def __init__(
        self,
        *,
        engine: MemoryPerceptionEngine,
        store: ShortTermMemoryStore,
        working_set: TopicWorkingSet,
        lifecycle: TopicLifecycle,
        maintenance: TopicMaintenance,
        runtime_events: RuntimeEventPublisher | None = None,
        apply_timeout_seconds: float = 30.0,
    ) -> None:
        if apply_timeout_seconds <= 0:
            raise ValueError("apply_timeout_seconds must be greater than 0")
        self._engine = engine
        self._store = store
        self._working_set = working_set
        self._lifecycle = lifecycle
        self._maintenance = maintenance
        self._events = (runtime_events or RuntimeEventPublisher(NullRuntimeEventSink())).scoped(
            subsystem="patchouli", component="perception"
        )
        # 接收一轮交互时确定目标话题（含腾位置）的时限，不含排队等 lease。
        self._apply_timeout_seconds = apply_timeout_seconds

    # ========== 接收交互 ==========

    async def receive_interaction(
        self,
        payload: InteractionPayload,
        *,
        belong_to: WorkspaceIdentity,
        from_actor: ActorIdentity,
        target_topic_id: str = "NEW_TOPIC",
        interaction_id: str | None = None,
        asset_refs: tuple[WorkspaceAssetRef, ...] = (),
    ) -> str:
        """把这一轮与首次使用的附件绑定追加到目标话题，返回真实 topic_id；规则见触发表。

        追加必须是最后一个可能失败的步骤：提交队列只让没有成功的交互重新提交，追加之后再有可能
        失败的步骤，同一轮就会写入两次。
        """
        logger.debug(
            "PerceptionFamiliar 接收一轮交互: interaction_id=%s target_topic_id=%s",
            interaction_id,
            target_topic_id,
        )
        block = self._engine.build_block(payload, from_actor)
        async with asyncio.timeout(self._apply_timeout_seconds):
            topic_id = await self._ensure_topic(
                belong_to,
                target_topic_id,
                created_by="interaction",
                user_message=block.user_message,
            )

        # 排队等 lease 不计入上面的时限，上限由占着话题的那件事自己的时限决定。
        lease = await self._working_set.acquire_waiting(belong_to, topic_id)
        try:
            written = self._store.append_interaction(
                belong_to,
                topic_id,
                block=block,
                asset_refs=asset_refs,
                interaction_id=interaction_id,
                model_used=payload.model_used,
            )
            self._require_leased_topic(written, topic_id)
        finally:
            self._working_set.release(lease)

        self._working_set.touch(belong_to, topic_id)
        self._maintenance.start_naming_if_needed(belong_to, topic_id)
        return topic_id

    async def prepare_topic(
        self,
        target_topic_id: str,
        user_message: str,
        belong_to: WorkspaceIdentity,
    ) -> str:
        """为写入预先确定话题：确保它存在并刷新访问时间，返回真实 topic_id。

        ``user_message`` 是这一轮的用户消息，建新话题时用作摘要。
        """
        topic_id = await self._ensure_topic(
            belong_to,
            target_topic_id,
            created_by="prepare",
            user_message=user_message,
        )
        self._working_set.touch(belong_to, topic_id)
        return topic_id

    # ========== 生成一侧记回话题与查询：本话题生成的记忆、收下交互的话题、折叠 ==========

    async def record_generated_memories(
        self,
        topic_id: str,
        *,
        belong_to: WorkspaceIdentity,
        generated: frozenset[str],
        absorbed_into: Mapping[str, str],
    ) -> None:
        """把一次生成后本话题新生成的记忆与合并改指记到话题上；不取 lease。

        退役话题的日志删除之前照样记：随退役执行的最后一次沉淀要认得排在前面的同话题沉淀写下的
        记忆。话题或日志已经删除时不记。
        """
        self._store.append_generated_memories(
            belong_to, topic_id, generated=generated, absorbed_into=absorbed_into
        )

    async def get_generated_memories(
        self, topic_id: str, *, belong_to: WorkspaceIdentity
    ) -> frozenset[str] | None:
        """本话题生成的记忆，退役话题的日志删除之前同样交出；话题不存在时为 ``None``。"""
        return self._store.get_generated_memories(belong_to, topic_id)

    async def topic_of_interaction(
        self, interaction_id: str, *, belong_to: WorkspaceIdentity
    ) -> str | None:
        """收下这一轮交互的话题；话题日志记着每一轮的交互标识，进程重启之后同样查得到。"""
        return self._store.topic_of_interaction(belong_to, interaction_id)

    async def fold(
        self,
        topic_id: str,
        *,
        belong_to: WorkspaceIdentity,
        interactions: tuple[LogicalBlock, ...],
        folds: tuple[TopicFold, ...],
    ) -> tuple[TopicFold, ...]:
        """为一次性沉淀折叠，交回这次生成要用的全部折叠记录，写没写回都一样；规则见触发表。

        ``interactions`` 与 ``folds`` 是这次沉淀冻结的交互与折叠记录。日志还在时改用话题当前的
        折叠记录，接着排在前面的沉淀往后折、不重折：同一话题的沉淀依次执行，当前的折叠只来自排在
        前面的沉淀，它们冻结的交互是这次的开头，折过的轮次因此也是这次冻结的交互的开头。
        """
        current = self._store.get_folds(belong_to, topic_id)
        base = folds if current is None else current
        started = time.monotonic()
        fold = await self._engine.fold(interactions, base)
        if fold is None:
            return base
        logger.info(
            "一次性沉淀的材料超过折叠阈值，折叠: topic_id=%s, folded_turns=%s",
            topic_id,
            len(fold.folded_block_ids),
        )
        self._write_back_fold(
            belong_to, topic_id, fold, duration_ms=round((time.monotonic() - started) * 1000)
        )
        return (*base, fold)

    def _write_back_fold(
        self, belong_to: WorkspaceIdentity, topic_id: str, fold: TopicFold, *, duration_ms: int
    ) -> None:
        """把这一次的折叠追加到话题的日志；话题已经删除时不写，写不下时只记日志与事件、不抛出。"""
        try:
            written = self._store.append_fold(
                belong_to, topic_id, folded_block_ids=fold.folded_block_ids, summary=fold.summary
            )
        except OSError as error:
            logger.warning(
                "折叠没有写回话题，话题保持原样，这次生成照常以折叠后的材料进行: "
                "reason=topic_fold_failed, topic_id=%s",
                topic_id,
                exc_info=error,
            )
            self._topic_events(belong_to, topic_id).emit(
                RuntimeEventType.TOPIC_FOLDED,
                status="failed",
                severity="warning",
                reason="topic_fold_failed",
                data={"duration_ms": duration_ms, "error_class": type(error).__name__},
            )
            return
        if written is None:
            logger.info("话题已经删除，折叠不写回: topic_id=%s", topic_id)
            return
        logger.info("写回一次折叠: topic_id=%s, folded_until=%s", topic_id, written.folded_until)
        self._topic_events(belong_to, topic_id).emit(
            RuntimeEventType.TOPIC_FOLDED, status="completed", data={"duration_ms": duration_ms}
        )

    # ========== 话题扫描 ==========

    async def scan_topics_once(self) -> list[str]:
        """话题扫描，返回这一轮开始写进展记录、被沉淀或退役的话题；规则见触发表。

        每个没有被占用的驻留话题先看写进展记录（开始一件维护，不等它写完），再看沉淀。
        """
        touched: list[str] = []
        for belong_to, topic_id, idle_seconds in self._working_set.list_unleased():
            started = self._maintenance.start_progress_entry_if_due(
                belong_to, topic_id, idle_seconds
            )
            settled = await self._lifecycle.settle_if_due(belong_to, topic_id, idle_seconds)
            if started or settled:
                touched.append(topic_id)
        return touched

    # ========== 内部实现 ==========

    async def _ensure_topic(
        self,
        belong_to: WorkspaceIdentity,
        target_topic_id: str,
        *,
        created_by: Literal["interaction", "prepare"],
        user_message: str,
    ) -> str:
        """确保目标话题存在并返回真实 topic_id，接收交互与为写入预先确定话题共用。

        已有话题不在池中时抛出 :class:`ResourceNotFoundError`；``NEW_TOPIC`` 时池满先腾位置，再
        建立话题并登记驻留。新话题的标题是“新建话题”，摘要是这一轮的用户消息压成一行、截到话题池
        节选的长度：路由凭标题与摘要认出候选话题，这是建立时对它仅有的描述。命名在第一轮交互应用
        之后替换这两项，为写入预先建立的话题在此之前读到的都是它们。``created_by`` 只用于事件。
        """
        if target_topic_id != "NEW_TOPIC":
            if self._store.get(belong_to, target_topic_id) is None:
                raise ResourceNotFoundError(
                    details={"resource": "topic", "topic_id": target_topic_id}
                )
            return target_topic_id
        await self._lifecycle.retire_lru_for_new_topic(belong_to)
        topic = self._store.create(
            belong_to, topic_summary=topic_excerpt(" ".join(user_message.split()))
        )
        # 创建即入池：避免 Store 有记录而 WorkingSet 不可见的孤儿窗口。
        self._working_set.touch(belong_to, topic.topic_id)
        self._topic_events(belong_to, topic.topic_id).emit(
            RuntimeEventType.TOPIC_CREATED, data={"created_by": created_by}
        )
        return topic.topic_id

    @staticmethod
    def _require_leased_topic(written: TopicData | None, topic_id: str) -> None:
        """持有 lease 时的写入找不到话题时，以“目标话题不存在”失败。

        话题只在持有 lease 时删除或退役，持有期间不会离开；但排队等 lease 的期间，前一个持有者
        可能已经让它退役或删除了它。
        """
        if written is None:
            raise ResourceNotFoundError(details={"resource": "topic", "topic_id": topic_id})

    def _topic_events(self, belong_to: WorkspaceIdentity, topic_id: str) -> RuntimeEventPublisher:
        return self._events.bind(topic_id=topic_id, workspace_id=belong_to.workspace_id)


__all__ = ["PerceptionFamiliar"]
