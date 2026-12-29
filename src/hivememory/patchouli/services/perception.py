"""PerceptionFamiliar：按需发现话题中新增的原文，对照已写的进展，组装现在可以写的进展生成任务。"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import cast

from hivememory.components.bus.async_bus import AsyncSystemBus
from hivememory.core.errors import DomainError, TopicConflictError
from hivememory.core.models import WorkspaceIdentity
from hivememory.engines.perception import MemoryPerceptionEngine, ProgressPlan
from hivememory.memory_library.topics.models import TopicInteraction
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes as R
from hivememory.patchouli.contracts.progress_tasks import ProgressTask


class PerceptionFamiliar:
    """经局部总线读取话题库与进展库，按 Workspace 归属保存扫描游标与仍有未写原文的话题的划分。

    只读两座库，不写进展，也不接纳、排队或记住交出过的任务：原文、已写位置与观察条件相同时，重复
    调用得到同样的任务。观察只在开馆期间有效，闭馆时清空，重新开馆后从首次扫描开始。没有划分引擎
    时不挂载规划入口，清空照常可以调用。周期检查 ``scan`` 把规划出的任务交给进展的接纳，接纳与否
    由接纳方决定。

    处理链只有同步的存储读取、内存计算与接纳，一次规划或检查从头到尾不让出事件循环。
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
        self._observations: dict[WorkspaceIdentity, tuple[int, dict[str, ProgressPlan]]] = {}

    def clear(self) -> None:
        """忘掉全部观察；闭馆时调用。"""
        self._observations.clear()

    async def scan(self) -> int:
        """检查有原文的全部归属，把各归属现在可以写的任务按话题整批交给进展的接纳，返回接纳的批数。

        每个归属单独规划，同一话题的任务按交出的先后组成一批。这个话题已有一批在途时整批不接纳。
        列不出归属时整次失败。一个归属规划失败时保留它原来的观察，照常检查其他归属，最后传出第一个
        失败；已经接纳的工作不受影响。
        """
        owners = await self._bus.request(R.TOPIC_LIST_WORKSPACES)
        accepted = 0
        failure: DomainError | None = None
        for owner in owners:
            try:
                tasks = await self.plan_progress_tasks(belong_to=owner)
            except DomainError as error:
                # 一个归属读不到时，其他归属仍有这一次检查的机会。
                if failure is None:
                    failure = error
                continue
            groups: dict[str, list[ProgressTask]] = {}
            for task in tasks:
                groups.setdefault(task.topic_id, []).append(task)
            for group in groups.values():
                if await self._bus.request(R.PROGRESS_ACCEPT, tasks=tuple(group)):
                    accepted += 1
        if failure is not None:
            raise failure
        return accepted

    async def plan_progress_tasks(
        self, *, belong_to: WorkspaceIdentity
    ) -> tuple[ProgressTask, ...]:
        """这一归属下现在可以写成进展的各段。

        先记下观察时刻再扫描，读取原文的耗时不算停顿。上一次之后增长过的话题与仍有未写原文的话题
        一起批量查一次已写位置：写满的话题移出候选，写到旧段内部的话题从已写位置之后重新计量。
        已写位置越过话题末轮时以 ``TopicConflictError``（``progress_timeline_mismatch``）拒绝，不截短
        进展也不补造原文。扫描、查进度或读原文失败时传出原来的错误，这次观察不记下。
        """
        engine = self._engine
        assert engine is not None
        cursor, old = self._observations.get(belong_to, (None, {}))
        now = self._clock()
        upper, changed = await self._bus.request(
            R.TOPIC_SCAN_TIMELINES, belong_to=belong_to, after=cursor
        )
        # 候选总是计量到当时的末轮，末轮一定存在。
        ends = {topic_id: cast(int, plan.last_position) for topic_id, plan in old.items()}
        for topic_id, end in changed.items():
            if end is None:  # 同一次开馆期间这个话题已经停用。
                ends.pop(topic_id, None)
            else:
                ends[topic_id] = end
        written: dict[str, int] = {}
        if ends:
            written = await self._bus.request(
                R.SHORT_TERM_LAST_POSITIONS, belong_to=belong_to, topic_ids=tuple(ends)
            )

        candidates: dict[str, ProgressPlan] = {}
        tasks: list[ProgressTask] = []
        for topic_id, end in ends.items():
            covered = written[topic_id]
            if covered == end:
                continue
            if covered > end:
                raise TopicConflictError(details={"reason": "progress_timeline_mismatch"})

            previous = old.get(topic_id, ProgressPlan()).remaining_after(covered)
            first = (previous.last_position or covered) + 1
            rows: tuple[TopicInteraction, ...] = ()
            if first <= end:
                rows = await self._bus.request(
                    R.TOPIC_GET_INTERACTIONS,
                    belong_to=belong_to,
                    topic_id=topic_id,
                    first_position=first,
                    last_position=end,
                )

            plan, ready = engine.plan_progress_ranges(rows, previous=previous, observed_at=now)
            candidates[topic_id] = plan
            tasks.extend(
                ProgressTask(
                    belong_to=belong_to,
                    topic_id=topic_id,
                    first_position=span.first_position,
                    last_position=span.last_position,
                )
                for span in ready
            )

        # 这一次取得的新末位都已经计入，之后才能从新游标继续。
        self._observations[belong_to] = upper, candidates
        return tuple(tasks)


__all__ = ["PerceptionFamiliar"]
