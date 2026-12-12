"""话题的生命周期：沉淀、退役、为新话题腾位置、删除，以及启动时读回话题池。

退役先沉淀还没有沉淀的交互、再离开话题池，日志保留到最后一次沉淀完成；删除不沉淀，日志立即删除。
沉淀把交互交给记忆生成，话题留在池中。话题停下只沉淀、不退役：用户会断断续续地回到同一件事，停下
就退役会把连续的工作切成几个话题。

触发表
======

每个触发写四项：看什么、做什么、推进哪个位置、失败与关闭时怎样。

沉淀（话题扫描调用 ``settle_if_due``）
    看什么：``settled_until`` 与 ``settling_until`` 中较远的那个该往前推；空话题只看停下够不够久。
    做什么：取 lease，冻结全部交互与折叠记录交给生成队列，话题留在池中、访问时间不变，同一段停下
        因此不会反复沉淀；空话题（为写入预先建立、这一轮却没有交互）退役，日志直接删除。
    推进：``settling_until``；生成队列没有为它建任务时直接推进 ``settled_until``。
    失败：接纳失败（任何异常）时只记日志，话题原样保留，下一轮再看；正被占用时这一轮跳过。

池满时为新话题腾位置（``retire_lru_for_new_topic``，感知建立新话题之前调用）、
手动沉淀并退役（``settle_and_retire_topic``）
    看什么：较远的沉淀位置之后有没有交互；池满时选最久没用、没有被占用的话题。
    做什么：取 lease，有新交互先沉淀，然后退役：没有未沉淀的交互时直接删除日志，否则写退役记录；
        池满时一直退役到池有空位。
    推进：进程内的两个位置随驻留记录删除；生成队列没有为它建任务时先推进 ``settled_until``。
    失败：接纳失败时话题原样保留、错误交给调用方：池满时这一轮交互或话题准备失败，手动时队列已满
        或已停止报为 ``TopicSettleAdmissionError``。全部候选或手动的目标正被占用时
        ``TopicBusyError``；手动的目标不存在时 ``ResourceNotFoundError``。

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

沉淀、删除与腾位置都取 lease（``TopicWorkingSet`` 中同一话题的占用权），只试一次，正被占用时跳过或
报正忙。lease 保护先读话题、跨 await 等待、再按读到的内容写回的操作，不与同一话题的另一个这类操作或
交互的追加交错：沉淀在等待接纳期间一直持有它，写回时读到的前提（冻结的交互数、退役时没有漏掉的
交互）因此仍然成立。记下沉淀完成不取 lease：``settled_until`` 只往前推进，与沉淀的接纳交错时存储
总在最新的读取值上套用，谁也不覆盖谁。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

from hivememory.components.events.bus import NullRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.components.work_queue import WorkQueueCapacityError, WorkQueueStoppedError
from hivememory.core.contracts.runtime_events import RuntimeEventType
from hivememory.core.errors import ResourceNotFoundError
from hivememory.core.models import TopicData, WorkspaceIdentity
from hivememory.engines.perception.models import (
    TopicSettleMaterial,
    TriggerReason,
    advance_reason,
)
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


class TopicLifecycle:
    """话题的沉淀、退役、腾位置与删除，规则见模块说明的触发表。

    沉淀或退役、删除各发一个 ``topic.*`` 事件；事件只是旁路观测，发布失败不影响话题的存储与沉淀。
    """

    def __init__(
        self,
        *,
        store: ShortTermMemoryStore,
        working_set: TopicWorkingSet,
        bus: PatchouliBus,
        config: MemoryPerceptionConfig,
        runtime_events: RuntimeEventPublisher | None = None,
    ) -> None:
        self._store = store
        self._working_set = working_set
        self._bus = bus
        # 沉淀的阈值每次扫描时读取，配置对象被原地改写后下一次扫描即按新值判断。
        self._config = config
        # 感知、话题的生命周期与话题的维护发出的事件同属感知组件。
        self._events = (runtime_events or RuntimeEventPublisher(NullRuntimeEventSink())).scoped(
            subsystem="patchouli", component="perception"
        )

    # ========== 沉淀 ==========

    async def settle_if_due(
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
            reason = advance_reason(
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

    async def retire_lru_for_new_topic(self, belong_to: WorkspaceIdentity) -> None:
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

    # ========== 启动时读回 ==========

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

    def _settled_or_settling_until(self, belong_to: WorkspaceIdentity, topic: TopicData) -> int:
        """已经完成与仍在途的沉淀中较远的那个覆盖到第几轮（在途的只记在进程内）；按量判断与冻结
        材料都从这里算起，刚沉淀过的一段因此不会再沉淀一次。
        """
        return max(topic.settled_until, self._working_set.settling_until(belong_to, topic.topic_id))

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


__all__ = ["TopicLifecycle"]
