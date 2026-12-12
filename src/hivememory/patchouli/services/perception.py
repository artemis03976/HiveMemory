"""Patchouli 感知使魔：维护话题池中的话题。

话题（topic，即短期记忆）是一段讨论或一项工作接收到的全部交互。内容在 ``ShortTermMemoryStore``
（每个话题一条只追加、随时落盘的日志），驻留记录与占用在 ``TopicWorkingSet``，算法在
``MemoryPerceptionEngine``；本服务编排它们，不另存状态。

退役先沉淀还没有沉淀的交互、再离开话题池，日志保留到最后一次沉淀完成；删除不沉淀，日志立即删除。
沉淀把交互交给记忆生成，话题留在池中。话题停下只沉淀、不退役：用户会断断续续地回到同一件事，停下
就退役会把连续的工作切成几个话题。

话题的位置
==========

每个位置都是“处理到第几轮”，即覆盖到的交互数。日志里四个，是 ``TopicData`` 的属性：
``interaction_count``、``folded_until``、``recorded_until``、``settled_until``；进程内两个在驻留
记录上：``settling_until``（在途沉淀）与 ``progress_failed_until``（写进展记录失败）。它们各自推进，
都不切分材料：沉淀总是冻结全部交互与折叠记录。感知从不自己触发折叠，``folded_until`` 只由一次性
沉淀的折叠推进。

触发表
======

每个触发写四项：看什么、做什么、推进哪个位置、失败与关闭时怎样。写进展记录与沉淀由同一个话题扫描
以同一条规则（``_advance_reason``）判断，从不停下的话题因此也会写进展记录、也会沉淀；两组阈值
（``progress_record_after_*``、``settle_after_*``）建议让写进展记录的更小，加载时不校验。

写进展记录与命名是话题的维护：没有模型时不做；不取 lease、不刷新访问时间，写完才追加；同一话题
至多一件在做；期间话题离开话题池时不记；维护关闭之后不再开始，进行中的被取消，什么也不写。

接收一轮交互（``receive_interaction``，交互提交队列调用）
    看什么：目标是不是新话题；新话题时池是否已满。
    做什么：池满先腾位置再建立新话题；取 lease 追加这一轮，刷新访问时间；还没有命名时开始命名。
    推进：``interaction_count``。
    失败：这一轮没有写入。确定目标话题超过时限时以超时失败，排队等 lease 不计入；池满且全部被占用
        时 ``TopicBusyError``，提交队列稍后重试；目标不在池中（含排队期间被退役或删除）时
        ``ResourceNotFoundError``，提交方可以重新路由。已经建立的空新话题由话题扫描退役。

写进展记录（话题扫描开始一件维护，``write_progress_entry`` 执行）
    看什么：``progress_failed_until`` 小于 ``interaction_count``；``recorded_until`` 该往前推。
    做什么：以旧进展记录与 ``recorded_until`` 之后的全部原文写一条，不读折叠摘要。
    推进：``recorded_until``，推进到生成开始时的 ``interaction_count``。
    失败：记下 ``progress_failed_until``，有新交互之前不再写，免得提供商故障时每一轮都再写一次。

命名（``name_topic``，接收一轮交互之后作为话题的维护开始）
    看什么：话题还没有命名（``TopicData.named`` 为假）。
    做什么：以最先几轮写标题与一句话摘要；只命名一次，之后不随进展改写。
    推进：没有位置，话题从此算已经命名。
    失败：不写，保持建立时的标题与摘要；下一轮交互应用之后再做，不另做重试，扫描也不补做。

沉淀（话题扫描）
    看什么：``settled_until`` 与 ``settling_until`` 中较远的那个该往前推；空话题只看停下够不够久。
    做什么：取 lease，冻结全部交互与折叠记录交给生成队列，话题留在池中、访问时间不变，同一段停下
        因此不会反复沉淀；空话题（为写入预先建立、这一轮却没有交互）退役，日志直接删除。
    推进：``settling_until``；生成队列没有为它建任务时直接推进 ``settled_until``。
    失败：接纳失败（任何异常）时只记日志，话题原样保留，下一轮再看；正被占用时这一轮跳过。

池满时为新话题腾位置（``_retire_lru_for_new_topic``）、
手动沉淀并退役（``settle_and_retire_topic``）
    看什么：较远的沉淀位置之后有没有交互；池满时选最久没用、没有被占用的话题。
    做什么：取 lease，有新交互先沉淀，然后退役：没有未沉淀的交互时直接删除日志，否则写退役记录；
        池满时一直退役到池有空位。
    推进：进程内的两个位置随驻留记录删除；生成队列没有为它建任务时先推进 ``settled_until``。
    失败：接纳失败时话题原样保留、错误交给调用方：池满时这一轮交互或话题准备失败，手动时队列已满
        或已停止报为 ``TopicSettleAdmissionError``。全部候选或手动的目标正被占用时
        ``TopicBusyError``；手动的目标不存在时 ``ResourceNotFoundError``。

一次性沉淀的折叠（``fold``，一次性沉淀的生成任务准备请求时经本地路由调用）
    看什么：冻结的交互中，话题当前最后一次折叠之后的原文是否超过折叠阈值。
    做什么：不取 lease；超过时为除最近几轮之外的轮次写摘要并追加到日志，退役话题的日志删除之前同样
        追加（随退役执行的最后一次沉淀可能还排在后面）；交还这次生成要用的全部折叠记录。
    推进：``folded_until``。
    失败：模型写不成时摘要只有标题与代码取出的部分；磁盘写不下时话题不变，记日志与失败事件；两种
        情况都照常折叠，不抛给生成任务。

沉淀到达终态（``record_settled``，生成控制器经本地路由调用）
    看什么：话题在池中还是已经退役。
    做什么：记下这次沉淀覆盖到第几轮；话题已经退役、再没有未沉淀的交互时删除日志。
    推进：``settled_until``（只往前），清除不超过它的 ``settling_until``。
    失败：成功、失败与用户取消都记，关闭时丢弃的不记（由生成控制器判断）；话题已被删除时不记；记不下
        时位置不推进，这段交互以后会再沉淀一次。

删除（``delete_topic``）
    看什么：话题是否正被占用。
    做什么：取 lease，删除日志与驻留记录，不沉淀；已经接纳的沉淀照常执行，完成时不再记下。
    推进：没有，话题不在了。
    失败：正被占用或不存在时报告没有删除（``removed=False``）。

启动（``ShortTermMemoryStore.load``、``restore_topics``、``resettle_retired_topics``）
    看什么：日志。
    做什么：重放日志读回话题池并登记驻留，超过容量的也读回、之后建新话题时逐个退役；删除已经退役、
        沉淀都已完成的日志；生成队列启动之后，重新发起退役话题没有完成的最后一次沉淀。
    推进：日志里的四个位置照原样读回，进程内的两个从 0 开始，访问时间从读回时算起。
    失败：读不回的日志移进 rejected 文件，话题不读回；最后一次沉淀没被接纳时日志保留到下次启动。

关闭、崩溃
    看什么：无。
    做什么：关闭时依次停掉话题扫描、关闭话题维护、排空交互提交队列；生成队列丢弃还没开始写入记忆的
        沉淀，已经开始的写完并记下位置；话题不沉淀、不另外保存。崩溃时进程内的一切同样丢失。
    推进：日志停在上一次记下的位置。
    失败：重启后池中的话题由话题扫描重新沉淀，退役的话题在启动时重新发起最后一次沉淀。

lease
=====

lease 是同一话题的占用权（``TopicWorkingSet``）：接收交互排队等（先来先到），沉淀、删除与腾位置只试
一次。它保护先读话题、跨 await 等待、再按读到的内容写回的操作，不与同一话题的另一个这类操作或交互
的追加交错：沉淀在等待接纳期间一直持有它，写回时读到的前提（冻结的交互数、退役时没有漏掉的交互）
因此仍然成立。不取 lease 的几项都只往后追加或只往前推：

- 写进展记录与命名：同一话题至多一件维护；写进展记录必须从 ``recorded_until`` 开始（存储追加时
  校验），只有它推进这个位置；命名只读已经收到的轮次。
- 一次性沉淀的折叠：读当前折叠与写回之间只有同一话题的另一次沉淀会追加折叠，而同一话题的沉淀在
  生成队列中依次执行；新到的交互不改变折叠位置。
- 记下本话题生成的记忆：这个集合与交互、折叠和沉淀位置都不相交。
- 记下沉淀完成：``settled_until`` 只往前推进。

后三项与沉淀的接纳交错时，存储总在最新的读取值上套用，谁也不覆盖谁；存储自己的锁只在每一次读写内
持有、不跨 await，与 lease 是两把锁。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal

from hivememory.components.events.bus import NullRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.components.work_queue import WorkQueueCapacityError, WorkQueueStoppedError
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
from hivememory.engines.perception.models import TopicSettleMaterial, TriggerReason
from hivememory.engines.perception.topic_writer import TopicWriter
from hivememory.infrastructure.llm.base import ModelUsageTally, tally_model_usage
from hivememory.patchouli.contracts.errors import TopicBusyError, TopicSettleAdmissionError
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.contracts.topic_management import TopicDeleteResult, TopicSettleResult
from hivememory.patchouli.control.memory_generation.models import MemoryGenerationTask
from hivememory.patchouli.runtime.bus import PatchouliBus
from hivememory.patchouli.services.topic_working_set import TopicWorkingSet

if TYPE_CHECKING:
    from hivememory.config.patchouli import MemoryPerceptionConfig
    from hivememory.memory_library.short_term.store import ShortTermMemoryStore
    from hivememory.memory_library.short_term.topic_log import TopicRetiredRecord

logger = logging.getLogger(__name__)


def _elapsed_ms(started: float) -> int:
    return round((time.monotonic() - started) * 1000)


def _model_usage_data(model_usage: ModelUsageTally) -> dict[str, object]:
    """维护结局事件中的用量一项；没有调用模型时为空，事件不带这一项。"""
    usage = model_usage.as_event_data()
    return {"model_usage": usage} if usage else {}


# 每种话题维护的事件类型与失败时的原因码；开始、写下与失败发的是同一类事件，结局在 status。
_MAINTENANCE_EVENTS: dict[str, tuple[RuntimeEventType, str]] = {
    "progress_entry": (RuntimeEventType.TOPIC_PROGRESS_RECORDED, "progress_record_failed"),
    "naming": (RuntimeEventType.TOPIC_NAMED, "topic_naming_failed"),
}


class PerceptionFamiliar:
    """感知业务门面：编排话题的存储、驻留记录与算法，规则见模块说明的触发表。

    ``topic_writer`` 为 ``None`` 表示没有写进展记录与命名的模型。话题的建立、沉淀或退役、删除、
    写回折叠、写下进展记录与命名各发一个 ``topic.*`` 事件，后三项失败时也发；事件只是旁路观测，
    发布失败不影响话题的存储与沉淀。
    """

    def __init__(
        self,
        *,
        engine: MemoryPerceptionEngine,
        topic_writer: TopicWriter | None,
        store: ShortTermMemoryStore,
        working_set: TopicWorkingSet,
        bus: PatchouliBus,
        config: MemoryPerceptionConfig,
        runtime_events: RuntimeEventPublisher | None = None,
        apply_timeout_seconds: float = 30.0,
    ) -> None:
        if apply_timeout_seconds <= 0:
            raise ValueError("apply_timeout_seconds must be greater than 0")
        self._engine = engine
        self._topic_writer = topic_writer
        self._store = store
        self._working_set = working_set
        self._bus = bus
        # 扫描的阈值每次扫描时读取，配置对象被原地改写后下一次扫描即按新值判断。
        self._config = config
        self._events = (runtime_events or RuntimeEventPublisher(NullRuntimeEventSink())).scoped(
            subsystem="patchouli", component="perception"
        )
        # 接收一轮交互时确定目标话题（含腾位置）的时限，不含排队等 lease。
        self._apply_timeout_seconds = apply_timeout_seconds
        # 每个话题至多一件在做的维护（写一条进展记录或命名）。
        self._maintenance: dict[tuple[WorkspaceIdentity, str], asyncio.Task[None]] = {}
        self._maintenance_closed = False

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
        self._start_naming_if_needed(belong_to, topic_id)
        return topic_id

    def _start_naming_if_needed(self, belong_to: WorkspaceIdentity, topic_id: str) -> None:
        """话题还没有命名时开始一次命名，不等它。"""
        if self._topic_writer is None:
            return
        topic = self._store.get(belong_to, topic_id)
        if topic is not None and not topic.named:
            self._start_maintenance(belong_to, topic_id, "naming")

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

    # ========== 沉淀 ==========

    async def _settle_topic(
        self,
        belong_to: WorkspaceIdentity,
        topic_id: str,
        *,
        reason: TriggerReason,
        retire: bool,
        raise_on_admission_failure: bool,
    ) -> tuple[bool, MemoryGenerationTask | None]:
        """取 lease → 冻结材料 → 等待接纳 → 记下在途或退役；沉淀、腾位置与手动沉淀并退役共用。

        ``retire`` 决定接纳之后是否退役；``raise_on_admission_failure`` 为假时接纳失败只记日志、
        返回未完成；``reason`` 只是材料的 provenance 标签，不驱动分支。返回 (这次沉淀或退役是否
        完成, 已接纳的生成任务或 None)。
        """
        lease = self._working_set.acquire(belong_to, topic_id)
        if lease is None:
            raise TopicBusyError(f"topic '{topic_id}' 正忙，无法开始沉淀")
        try:
            topic = self._store.get(belong_to, topic_id)
            if topic is None:
                self._working_set.remove(belong_to, topic_id)  # 清理陈旧驻留条目
                return False, None
            material = TopicSettleMaterial.from_topic_data(
                topic,
                belong_to=belong_to,
                reason=reason,
                retires_topic=retire,
                settled_until=self._settled_or_settling_until(belong_to, topic),
            )
            if material is None:  # 已沉淀与在途的沉淀覆盖了全部交互，不触发生成
                if not retire:
                    return False, None
                self._retire_topic(belong_to, topic_id, reason)
                self._emit_topic_settled(
                    belong_to, topic_id, reason, generation_submitted=False, retired=True
                )
                return True, None

            # 等待接纳的整个期间持有 lease，同一话题的交互、删除与另一次沉淀都进不来。
            try:
                generation_task = await self._bus.request(
                    PatchouliLocalRoutes.GENERATION_SUBMIT_SETTLEMENT, material
                )
            except Exception:
                if raise_on_admission_failure:
                    raise
                logger.warning(
                    "沉淀材料没有被生成队列接纳，话题保留: topic_id=%s, reason=%s",
                    topic_id,
                    reason.value,
                    exc_info=True,
                )
                return False, None

            # lease 持有期间交互记录不会变化，冻结的交互数就是这次沉淀覆盖到的位置。
            settling_until = len(material.interactions)
            if generation_task is None:
                self._store.append_settled(belong_to, topic_id, settled_until=settling_until)
            else:
                self._working_set.mark_settling(belong_to, topic_id, settling_until)
            if retire:
                self._retire_topic(belong_to, topic_id, reason)
            self._emit_topic_settled(
                belong_to, topic_id, reason, generation_submitted=True, retired=retire
            )
            return True, generation_task
        finally:
            self._working_set.release(lease)

    def _retire_topic(
        self, belong_to: WorkspaceIdentity, topic_id: str, reason: TriggerReason
    ) -> None:
        """让话题退役：有未沉淀的交互时写退役记录、保留日志，否则直接删除日志；调用方持有 lease。

        ``has_unsettled_interactions`` 只认日志里的 ``settled_until``：在途的沉淀算作没有完成，
        日志因此保留到它到达终态。
        """
        topic = self._store.get(belong_to, topic_id)
        if topic is not None and topic.has_unsettled_interactions:
            self._store.retire(belong_to, topic_id, reason=reason)
        else:
            self._store.delete(belong_to, topic_id)
        self._working_set.remove(belong_to, topic_id)

    async def settle_and_retire_topic(
        self, belong_to: WorkspaceIdentity, topic_id: str
    ) -> TopicSettleResult:
        """手动沉淀并退役指定话题，规则见触发表；没有新交互、直接退役时 ``generation_task_id``
        为空。
        """
        if self._store.get(belong_to, topic_id) is None:
            raise ResourceNotFoundError(details={"resource": "topic", "topic_id": topic_id})
        try:
            completed, task = await self._settle_topic(
                belong_to,
                topic_id,
                reason=TriggerReason.MANUAL_SETTLE,
                retire=True,
                raise_on_admission_failure=True,
            )
        except (WorkQueueCapacityError, WorkQueueStoppedError) as exc:
            raise TopicSettleAdmissionError(
                f"沉淀材料接纳失败，话题内容已保留，可重试: {topic_id}"
            ) from exc
        if not completed:
            raise ResourceNotFoundError(details={"resource": "topic", "topic_id": topic_id})
        return TopicSettleResult(
            topic_id=topic_id, generation_task_id=task.task_id if task else None
        )

    # ========== 进展记录 ==========

    async def write_progress_entry(self, belong_to: WorkspaceIdentity, topic_id: str) -> bool:
        """写一条进展记录，返回是否写下了；规则见触发表。

        生成失败时先记下失败的位置再照常抛出，让这次维护以失败结束。
        """
        writer = self._topic_writer
        if writer is None:
            return False
        topic = self._store.get(belong_to, topic_id)
        if topic is None:
            return False
        start = topic.recorded_until
        covered = topic.interactions[start:]
        if not covered:
            return False
        covered_until = topic.interaction_count
        try:
            text = await writer.write_progress_entry(
                topic.progress_record, covered, first_turn_number=start + 1
            )
        except Exception:
            self._working_set.mark_progress_failed(belong_to, topic_id, covered_until)
            raise
        written = self._store.append_progress_entry(
            belong_to, topic_id, text=text, covered=covered, covered_until=covered_until
        )
        if written is None:
            logger.info(
                "话题在写进展记录期间离开了话题池，这一条不记: topic_id=%s, covered_until=%s",
                topic_id,
                covered_until,
            )
            return False
        logger.info(
            "写下一条进展记录: topic_id=%s, covered_turns=%s, covered_until=%s, chars=%s",
            topic_id,
            len(covered),
            covered_until,
            len(text),
        )
        return True

    # ========== 命名 ==========

    async def name_topic(self, belong_to: WorkspaceIdentity, topic_id: str) -> bool:
        """为话题命名，返回是否写下了；规则见触发表。"""
        writer = self._topic_writer
        if writer is None:
            return False
        topic = self._store.get(belong_to, topic_id)
        if topic is None or topic.named:
            return False
        title, summary = await writer.write_name(topic.interactions)
        written = self._store.append_named(belong_to, topic_id, title=title, summary=summary)
        if written is None:
            logger.info("话题在命名期间离开了话题池，命名不记: topic_id=%s", topic_id)
            return False
        logger.info(
            "话题已命名: topic_id=%s, interaction_count=%s", topic_id, topic.interaction_count
        )
        return True

    # ========== 话题的维护：写进展记录与命名的执行 ==========

    def _start_maintenance(
        self,
        belong_to: WorkspaceIdentity,
        topic_id: str,
        task: Literal["progress_entry", "naming"],
    ) -> bool:
        """开始一件话题维护，不等它结束；同一话题已有一件在做、或维护已关闭时不开始，留到下一次
        判断。返回是否开始了。

        开始时同步发出结局为 ``started`` 的事件，外面据此知道一件维护还在做；接收交互时开始的维护
        因此先于这一轮的结果发出。没有写下东西的维护（关闭时被取消、期间话题离开话题池）只有这一个
        事件。
        """
        key = (belong_to, topic_id)
        if self._maintenance_closed or key in self._maintenance:
            return False
        running = asyncio.create_task(
            self._run_maintenance(belong_to, topic_id, task), name=f"topic_{task}:{topic_id}"
        )
        self._maintenance[key] = running
        running.add_done_callback(lambda _done: self._maintenance.pop(key, None))
        event_type, _ = _MAINTENANCE_EVENTS[task]
        self._topic_events(belong_to, topic_id).emit(event_type, status="started")
        return True

    async def _run_maintenance(
        self,
        belong_to: WorkspaceIdentity,
        topic_id: str,
        task: Literal["progress_entry", "naming"],
    ) -> None:
        """执行一件话题维护；失败只记日志与事件，话题保持原样。

        取消照常传播、不发结局事件：维护只在模型返回之后才写回，取消时什么也没写。结局事件带上
        这件维护调用模型的用量（``model_usage``，没有调用模型时没有这一项），失败时是失败之前已经
        完成的调用。
        """
        event_type, failure_reason = _MAINTENANCE_EVENTS[task]
        started = time.monotonic()
        model_usage = ModelUsageTally()
        try:
            with tally_model_usage(model_usage):
                if task == "progress_entry":
                    written = await self.write_progress_entry(belong_to, topic_id)
                else:
                    written = await self.name_topic(belong_to, topic_id)
        except Exception as error:
            logger.warning(
                "话题维护失败，话题保持原样: reason=%s, topic_id=%s",
                failure_reason,
                topic_id,
                exc_info=error,
            )
            self._topic_events(belong_to, topic_id).emit(
                event_type,
                status="failed",
                severity="warning",
                reason=failure_reason,
                data={
                    "duration_ms": _elapsed_ms(started),
                    "error_class": type(error).__name__,
                    **_model_usage_data(model_usage),
                },
            )
            return
        if written:
            self._topic_events(belong_to, topic_id).emit(
                event_type,
                status="completed",
                data={"duration_ms": _elapsed_ms(started), **_model_usage_data(model_usage)},
            )

    async def close_maintenance(self) -> None:
        """关闭话题维护：不再开始新的，进行中的取消并等它们结束；系统停止时在排空交互之前调用。"""
        self._maintenance_closed = True
        running = list(self._maintenance.values())
        for task in running:
            task.cancel()
        await asyncio.gather(*running, return_exceptions=True)

    # ========== 生成一侧记回话题：本话题生成的记忆、折叠与沉淀完成 ==========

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

    async def record_settled(
        self, topic_id: str, *, belong_to: WorkspaceIdentity, settled_until: int
    ) -> None:
        """记下一次沉淀到达终态，``settled_until`` 是它覆盖到的位置；规则见触发表。

        话题不在池中是已经退役或已被删除；已被删除时 ``append_settled`` 返回 ``None``，什么都不记。
        """
        self._working_set.clear_settling(belong_to, topic_id, settled_until=settled_until)
        retired = self._store.get(belong_to, topic_id) is None
        topic = self._store.append_settled(belong_to, topic_id, settled_until=settled_until)
        if topic is not None and retired and not topic.has_unsettled_interactions:
            self._store.delete(belong_to, topic_id)

    # ========== 退役与删除 ==========

    async def _retire_lru_for_new_topic(self, belong_to: WorkspaceIdentity) -> None:
        """池满时让最久没用的话题逐个退役，直到池有空位；规则见触发表。

        通常只退役一个；驻留容量在两次运行之间调小、读回的话题超出容量时会退役多个。
        """
        attempted: set[str] = set()
        while self._working_set.needs_eviction(belong_to):
            lru_topic_id = self._working_set.select_lru_candidate(belong_to, exclude=attempted)
            if lru_topic_id is None:  # 池满但全部候选正被占用，无法安全退役
                raise TopicBusyError("话题池已满且全部话题正被占用，稍后重试")
            try:
                completed, _ = await self._settle_topic(
                    belong_to,
                    lru_topic_id,
                    reason=TriggerReason.LRU_EVICTION,
                    retire=True,
                    raise_on_admission_failure=True,
                )
            except TopicBusyError:  # 候选在选择后进入 busy，改选其他话题
                attempted.add(lru_topic_id)
                continue
            if not completed:  # 候选已被其他生命周期操作移除，重查容量后改选
                attempted.add(lru_topic_id)

    async def delete_topic(self, belong_to: WorkspaceIdentity, topic_id: str) -> TopicDeleteResult:
        """话题池的手动删除，返回是否删除；规则见触发表。"""
        lease = self._working_set.acquire(belong_to, topic_id)
        if lease is None:
            return TopicDeleteResult(topic_id=topic_id, removed=False)
        try:
            removed = self._store.delete(belong_to, topic_id)
            if removed:
                self._working_set.remove(belong_to, topic_id)
                self._topic_events(belong_to, topic_id).emit(RuntimeEventType.TOPIC_DELETED)
            return TopicDeleteResult(topic_id=topic_id, removed=removed)
        finally:
            self._working_set.release(lease)

    # ========== 扫描与启动时读回 ==========

    async def scan_topics_once(self) -> list[str]:
        """话题扫描，返回这一轮开始写进展记录、被沉淀或退役的话题；规则见触发表。

        每个没有被占用的驻留话题先看写进展记录（开始一件维护，不等它写完），再看沉淀。
        """
        touched: list[str] = []
        for belong_to, topic_id, idle_seconds in self._working_set.list_unleased():
            started = self._start_progress_entry_if_due(belong_to, topic_id, idle_seconds)
            settled = await self._settle_if_due(belong_to, topic_id, idle_seconds)
            if started or settled:
                touched.append(topic_id)
        return touched

    def _start_progress_entry_if_due(
        self, belong_to: WorkspaceIdentity, topic_id: str, idle_seconds: float
    ) -> bool:
        """话题扫描中写进展记录的一步，返回是否开始了。"""
        if self._topic_writer is None:
            return False
        topic = self._store.get(belong_to, topic_id)
        if topic is None:
            return False
        if self._working_set.progress_failed_until(belong_to, topic_id) >= topic.interaction_count:
            return False
        reason = self._advance_reason(
            topic,
            topic.recorded_until,
            idle_seconds,
            after_seconds=self._config.progress_record_after_seconds,
            after_tokens=self._config.progress_record_after_tokens,
        )
        if reason is None:
            return False
        return self._start_maintenance(belong_to, topic_id, "progress_entry")

    async def _settle_if_due(
        self, belong_to: WorkspaceIdentity, topic_id: str, idle_seconds: float
    ) -> bool:
        """话题扫描中沉淀的一步，返回是否沉淀或退役了。"""
        topic = self._store.get(belong_to, topic_id)
        if topic is None or topic.is_empty:
            # 存储里已经没有的话题与空话题没有材料：停下够久时清掉陈旧的驻留记录或退役。
            if idle_seconds <= self._config.settle_after_seconds:
                return False
            reason: TriggerReason | None = TriggerReason.IDLE_TIMEOUT
        else:
            reason = self._advance_reason(
                topic,
                self._settled_or_settling_until(belong_to, topic),
                idle_seconds,
                after_seconds=self._config.settle_after_seconds,
                after_tokens=self._config.settle_after_tokens,
            )
        if reason is None:
            return False
        logger.debug("话题到了沉淀的时候: topic_id=%s, reason=%s", topic_id, reason.value)
        # 读取与 _settle_topic 取得 lease 之间没有 await，判断时的空话题在 lease 内仍为空。
        retire = topic is not None and topic.is_empty
        try:
            completed, _ = await self._settle_topic(
                belong_to,
                topic_id,
                reason=reason,
                retire=retire,
                raise_on_admission_failure=False,
            )
        except TopicBusyError:  # 列出候选之后才被占用，留给下一轮
            return False
        return completed

    def restore_topics(self, topics: Sequence[TopicData]) -> None:
        """为从日志读回的话题登记驻留，在接收交互之前、驻留记录为空时调用。

        按 ``last_update`` 从旧到新登记，最久没有写入的是第一个退役候选：访问时间不写进日志，
        最近写入的时间是上次运行访问顺序的近似。
        """
        for topic in sorted(topics, key=lambda topic: topic.last_update):
            self._working_set.touch(topic.workspace_identity, topic.topic_id)

    async def resettle_retired_topics(
        self, retired: Sequence[tuple[TopicData, TopicRetiredRecord]]
    ) -> int:
        """在生成队列启动之后重新发起退役话题没有完成的最后一次沉淀，返回发起的数量。

        材料带着原来的退役原因；生成队列没有为它建任务时直接经 :meth:`record_settled` 记下。
        """
        resubmitted = 0
        for topic, retired_record in retired:
            belong_to = topic.workspace_identity
            material = TopicSettleMaterial.from_topic_data(
                topic,
                belong_to=belong_to,
                reason=retired_record.reason,
                retires_topic=True,
                settled_until=topic.settled_until,
            )
            assert material is not None  # 读回时只交来还有未沉淀交互的话题
            try:
                generation_task = await self._bus.request(
                    PatchouliLocalRoutes.GENERATION_SUBMIT_SETTLEMENT, material
                )
            except (WorkQueueCapacityError, WorkQueueStoppedError):
                logger.warning(
                    "退役话题的最后一次沉淀没有被接纳，日志保留到下次启动: "
                    "reason=topic_resettle_rejected, topic_id=%s",
                    topic.topic_id,
                    exc_info=True,
                )
                continue
            if generation_task is None:
                await self.record_settled(
                    topic.topic_id, belong_to=belong_to, settled_until=len(material.interactions)
                )
            resubmitted += 1
        return resubmitted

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
        await self._retire_lru_for_new_topic(belong_to)
        topic = self._store.create(
            belong_to, topic_summary=topic_excerpt(" ".join(user_message.split()))
        )
        # 创建即入池：避免 Store 有记录而 WorkingSet 不可见的孤儿窗口。
        self._working_set.touch(belong_to, topic.topic_id)
        self._topic_events(belong_to, topic.topic_id).emit(
            RuntimeEventType.TOPIC_CREATED, data={"created_by": created_by}
        )
        return topic.topic_id

    def _settled_or_settling_until(self, belong_to: WorkspaceIdentity, topic: TopicData) -> int:
        """已经完成与仍在途的沉淀中较远的那个覆盖到第几轮（在途的只记在进程内）；按量判断与冻结
        材料都从这里算起，刚沉淀过的一段因此不会再沉淀一次。
        """
        return max(topic.settled_until, self._working_set.settling_until(belong_to, topic.topic_id))

    @classmethod
    def _advance_reason(
        cls,
        topic: TopicData,
        position: int,
        idle_seconds: float,
        *,
        after_seconds: float,
        after_tokens: int,
    ) -> TriggerReason | None:
        """写进展记录与沉淀共用的规则：第 ``position`` 轮之后有交互，并且话题停下超过
        ``after_seconds``（按驻留记录的访问时间）或这些交互积了超过 ``after_tokens``，就该往前推。

        停下够久时返回 ``IDLE_TIMEOUT``（同时积够了也一样），只是积够了时返回 ``VOLUME_THRESHOLD``，
        不该推时返回 ``None``。两个维度推进的是同一个位置，同一段不会因另一个维度再生成一次。
        """
        if position >= topic.interaction_count:
            return None
        if idle_seconds > after_seconds:
            return TriggerReason.IDLE_TIMEOUT
        if cls._tokens_after(topic, position) > after_tokens:
            return TriggerReason.VOLUME_THRESHOLD
        return None

    @staticmethod
    def _tokens_after(topic: TopicData, position: int) -> int:
        """第 ``position`` 轮之后各轮写入时的 token 估算之和，已经折叠的轮次也算。"""
        return sum(block.total_tokens for block in topic.interactions[position:])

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

    def _emit_topic_settled(
        self,
        belong_to: WorkspaceIdentity,
        topic_id: str,
        reason: TriggerReason,
        *,
        generation_submitted: bool,
        retired: bool,
    ) -> None:
        """发出 ``topic.settled``：沉淀被生成队列接纳，或话题没有新交互直接退役。

        在接纳时发出、不等终态，与沉淀到达终态时日志写下的 ``settled`` 记录不是一件事，
        ``settled_until`` 只由后者推进。
        """
        self._topic_events(belong_to, topic_id).emit(
            RuntimeEventType.TOPIC_SETTLED,
            data={
                "reason": reason.value,
                "generation_submitted": generation_submitted,
                "retired": retired,
            },
        )


__all__ = ["PerceptionFamiliar"]
