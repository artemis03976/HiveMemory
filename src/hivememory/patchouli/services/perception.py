"""PerceptionFamiliar：观测话题时间线，按题划分要写成进展的范围，由周期检查把结束的段交给短期。"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

from hivememory.components.bus.async_bus import AsyncSystemBus
from hivememory.core.errors import DomainError, TopicConflictError
from hivememory.core.models import WorkspaceIdentity
from hivememory.engines.perception import MemoryPerceptionEngine, PendingProgress, ProgressPlan
from hivememory.memory_library.topics.models import TimelineObservation, TopicInteraction
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes as R
from hivememory.patchouli.contracts.progress_tasks import ProgressTask


class PerceptionFamiliar:
    """经局部总线读取话题库与短期，为每个 Workspace 保存上次采用的观测与当时各题的残余。

    观测、规划与推进分开：``observe_timelines`` 取得一次观测，``plan_progress_tasks`` 按它算出各题的
    划分，两者都不改变保存的状态；``advance_progress`` 采用一次观测，并只从相应的划分中留下残余。
    已经结束、交出去的段不在这里保存，由短期负责。周期检查 ``scan`` 依次调用这三步，把结束的段交给
    进展的接纳。

    状态只在开馆期间有效，闭馆时清空；没有上次观测时按短期的已安排位置补读，旧残余一并丢弃。没有划分
    引擎时不挂载规划入口，清空照常可以调用。处理链只有同步的存储读取、内存计算与接纳，一次规划或检查
    从头到尾不让出事件循环。
    """

    def __init__(
        self,
        *,
        bus: AsyncSystemBus,
        engine: MemoryPerceptionEngine | None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._bus = bus
        # 没有开启进展规划时为空。
        self._engine = engine
        self._clock = clock
        self._observations: dict[
            WorkspaceIdentity, tuple[TimelineObservation, dict[str, PendingProgress]]
        ] = {}

    def clear(self) -> None:
        """忘掉全部观测与残余；闭馆时调用。"""
        self._observations.clear()

    async def observe_timelines(self, *, belong_to: WorkspaceIdentity) -> TimelineObservation:
        """先记下时刻，再读出这一归属下各非空时间线的末位；读取原文的耗时不算停顿。"""
        now = self._clock()
        positions = await self._bus.request(R.TOPIC_GET_TIMELINE_POSITIONS, belong_to=belong_to)
        return TimelineObservation(belong_to, now, positions)

    async def plan_progress_tasks(
        self, *, observation: TimelineObservation
    ) -> dict[str, ProgressPlan]:
        """按这次观测划分各题，返回有原文要读或有旧残余的话题的划分；不改变保存的观测与残余。

        有上次采用的观测时，只读两次观测之间新增的轮次，接着旧残余计量。没有时查一次短期的已安排
        位置，从它之后补读到这次观测的末位，不带旧残余；已安排位置越过末位时以
        ``TopicConflictError``（``progress_timeline_mismatch``）拒绝，不截短进展也不补造原文。只有
        残余的话题以空原文交给引擎，按观测时刻检查停顿。停用的话题不参加计算。观测不可比较、读不到
        原文或查不到位置时传出原来的错误。
        """
        engine = self._engine
        assert engine is not None
        owner = observation.belong_to
        previous, pending = self._observations.get(owner, (None, {}))
        if previous is not None:
            spans = observation.diff(previous)
        else:
            spans = await self._unscheduled_spans(observation)

        plans: dict[str, ProgressPlan] = {}
        # 按观测的顺序逐题处理；旧残余的话题都在上次观测里，也就都在这次观测里。
        for topic_id, end in observation.positions.items():
            if end is None or (topic_id not in spans and topic_id not in pending):
                continue
            rows: tuple[TopicInteraction, ...] = ()
            if topic_id in spans:
                first, last = spans[topic_id]
                rows = await self._bus.request(
                    R.TOPIC_GET_INTERACTIONS,
                    belong_to=owner,
                    topic_id=topic_id,
                    first_position=first,
                    last_position=last,
                )
            plans[topic_id] = engine.plan_progress_ranges(
                rows, pending=pending.get(topic_id), observed_at=observation.observed_at
            )
        return plans

    def advance_progress(
        self, observation: TimelineObservation, plans: dict[str, ProgressPlan]
    ) -> None:
        """采用这次观测，只从这次的划分中留下残余；停用或没有残余的话题不再保存残余。"""
        self._observations[observation.belong_to] = (
            observation,
            {
                topic_id: plan.pending
                for topic_id, plan in plans.items()
                if plan.pending is not None
            },
        )

    async def scan(self) -> int:
        """观测、规划有原文的全部归属，把各题结束的段整批交给进展的接纳，返回接纳的批数。

        一个话题的各段按位置组成一批，接纳之后排在这个话题已有的任务后面。一个归属的各题都交接之后
        才推进它，没有任务时也推进，留下已经计量的尾段。列不出归属时整次失败。一个归属观测或规划失败
        时保留它原来的观测与残余，照常检查其他归属，最后传出第一个失败。交接中途失败或被取消时清掉这个
        归属的观测与残余并立即传出：已经接纳的段不撤回，下次按已安排位置补读，只重交没有接纳的部分。
        """
        owners = await self._bus.request(R.TOPIC_LIST_WORKSPACES)
        accepted = 0
        failure: DomainError | None = None
        for owner in owners:
            try:
                observation = await self.observe_timelines(belong_to=owner)
                plans = await self.plan_progress_tasks(observation=observation)
            except DomainError as error:
                # 一个归属读不到时，其他归属仍有这一次检查的机会。
                if failure is None:
                    failure = error
                continue
            try:
                for topic_id, plan in plans.items():
                    if not plan.ranges:
                        continue
                    tasks = tuple(
                        ProgressTask(owner, topic_id, span.first_position, span.last_position)
                        for span in plan.ranges
                    )
                    await self._bus.request(R.PROGRESS_ACCEPT, tasks=tasks)
                    accepted += 1
                self.advance_progress(observation, plans)
            except (Exception, asyncio.CancelledError):
                self._observations.pop(owner, None)
                raise
        if failure is not None:
            raise failure
        return accepted

    async def _unscheduled_spans(
        self, observation: TimelineObservation
    ) -> dict[str, tuple[int, int]]:
        """没有上次观测时各题要补读的范围：短期已安排位置之后，到这次观测的末位为止。"""
        ends = {topic_id: end for topic_id, end in observation.positions.items() if end is not None}
        if not ends:
            return {}
        scheduled = await self._bus.request(
            R.SHORT_TERM_GET_SCHEDULED_UNTIL,
            belong_to=observation.belong_to,
            topic_ids=tuple(ends),
        )
        spans: dict[str, tuple[int, int]] = {}
        for topic_id, end in ends.items():
            covered = scheduled[topic_id]
            if covered > end:
                raise TopicConflictError(details={"reason": "progress_timeline_mismatch"})
            if covered < end:
                spans[topic_id] = (covered + 1, end)
        return spans


__all__ = ["PerceptionFamiliar"]
