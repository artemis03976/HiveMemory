"""PerceptionFamiliar：感知的使魔，检查话题的新增交互，划出要写进展的范围，交给短期记忆。

感知是进展任务唯一的提交方。它不持有话题系统或短期记忆的使魔、运行时与库，只经局部总线向短期记忆问
已经安排到哪一轮、提交任务，向话题系统取逐轮计量；是否止住一段、止在哪里由感知引擎判断。

一次检查针对一个 Workspace 中调用方给出的几个话题，以及调用方确认的各自末轮与观察时刻：调用方在查询
话题概况之前记下观察时刻，与这次概况中的末轮配对，查询、取材与排队花掉的时间都不计入停顿。检查先一次
取得这些话题的已安排位置，再逐题取已安排位置之后到末轮的计量、划批，把一次划出的各段按位置排成一批
提交。两个阈值在每次检查开始时从感知配置读取。
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING

from hivememory.core.errors import DomainError, ResourceUnavailableError
from hivememory.core.models import ProgressTask, WorkspaceIdentity
from hivememory.patchouli.contracts.local_routes import (
    PatchouliLocalRoutes,
    read_topic_interactions,
)

if TYPE_CHECKING:
    from hivememory.config.patchouli import MemoryPerceptionConfig
    from hivememory.engines.perception import MemoryPerceptionEngine
    from hivememory.patchouli.runtime.bus import PatchouliBus

logger = logging.getLogger(__name__)


class PerceptionFamiliar:
    """感知的使魔：检查话题，划出接下来要写的进展范围，并整批交给短期记忆。"""

    def __init__(
        self,
        *,
        bus: PatchouliBus,
        engine: MemoryPerceptionEngine,
        perception: MemoryPerceptionConfig,
    ) -> None:
        self._bus = bus
        self._engine = engine
        self._perception = perception

    async def check_topics(
        self, belong_to: WorkspaceIdentity, ends: Mapping[str, int], *, observed_at: float
    ) -> frozenset[str]:
        """检查 ``ends`` 中的话题，交回已经不需要再检查的话题。

        ``ends`` 是各话题在观察时确认的末轮，``observed_at`` 是同一次观察的时刻。对每个话题：

        - 已安排位置等于末轮时，没有待检查的材料，不再需要检查；
        - 已安排位置超过末轮时，短期库与话题时间线不一致，记下 ``progress_timeline_mismatch``，不改写
          任何一侧，留待下次检查；
        - 否则取已安排位置之后到末轮的计量交给感知引擎划批。没有划出范围时留待下次检查；划出时整批提交，
          接纳后覆盖到末轮的话题不再需要检查，还有余段的留待下次。

        这个话题已经暂停接纳时（``progress_paused``）也不再需要检查：暂停持续到本次运行结束。取已安排
        位置失败时这次一个话题都不检查；单个话题取计量或提交失败只留下这个话题，不阻止其他话题。程序错误
        与取消照常传出。
        """
        try:
            scheduled = await self._bus.request(
                PatchouliLocalRoutes.SHORT_TERM_GET_SCHEDULED_UNTIL,
                tuple(ends),
                belong_to=belong_to,
            )
        except DomainError as error:
            logger.warning(
                "取不到已安排位置，这次不检查: reason=progress_schedule_unavailable, "
                "workspace_id=%s, topics=%s, error_class=%s",
                belong_to.workspace_id,
                len(ends),
                type(error).__name__,
            )
            return frozenset()
        after_seconds = self._perception.progress_record_after_seconds
        after_tokens = self._perception.progress_record_after_tokens
        done: set[str] = set()
        for topic_id, end in ends.items():
            covered = await self._check_topic(
                belong_to,
                topic_id,
                scheduled[topic_id],
                end,
                observed_at=observed_at,
                after_seconds=after_seconds,
                after_tokens=after_tokens,
            )
            if covered:
                done.add(topic_id)
        return frozenset(done)

    async def _check_topic(
        self,
        belong_to: WorkspaceIdentity,
        topic_id: str,
        scheduled: int,
        end: int,
        *,
        observed_at: float,
        after_seconds: float,
        after_tokens: int,
    ) -> bool:
        """检查一个话题；交回这个话题是否不再需要检查。"""
        if scheduled == end:
            return True
        if scheduled > end:
            logger.warning(
                "短期已安排位置超过时间线末轮，不改写任何一侧: reason=progress_timeline_mismatch, "
                "workspace_id=%s, topic_id=%s, scheduled_until=%s, last_position=%s",
                belong_to.workspace_id,
                topic_id,
                scheduled,
                end,
            )
            return False
        try:
            measures = await read_topic_interactions(
                self._bus, ((topic_id, scheduled + 1, end),), belong_to=belong_to, view="measure"
            )
        except DomainError as error:
            logger.warning(
                "取不到待检查的计量，留待下次: reason=progress_measure_unavailable, "
                "workspace_id=%s, topic_id=%s, first_position=%s, last_position=%s, "
                "error_class=%s",
                belong_to.workspace_id,
                topic_id,
                scheduled + 1,
                end,
                type(error).__name__,
            )
            return False
        ranges = self._engine.plan_progress_ranges(
            measures,
            observed_at=observed_at,
            after_seconds=after_seconds,
            after_tokens=after_tokens,
        )
        if not ranges:
            return False
        tasks = tuple(
            ProgressTask(
                belong_to=belong_to,
                topic_id=topic_id,
                first_position=item.first_position,
                last_position=item.last_position,
            )
            for item in ranges
        )
        try:
            await self._bus.request(PatchouliLocalRoutes.SHORT_TERM_SUBMIT_PROGRESS_TASKS, tasks)
        except ResourceUnavailableError as error:
            if error.details.get("reason") == "progress_paused":
                return True
            self._log_rejected(tasks, error)
            return False
        except DomainError as error:
            self._log_rejected(tasks, error)
            return False
        return ranges[-1].last_position == end

    @staticmethod
    def _log_rejected(tasks: tuple[ProgressTask, ...], error: DomainError) -> None:
        logger.warning(
            "进展任务没有被接纳，留待下次: reason=progress_tasks_rejected, workspace_id=%s, "
            "topic_id=%s, first_position=%s, last_position=%s, rejection=%s, error_class=%s",
            tasks[0].belong_to.workspace_id,
            tasks[0].topic_id,
            tasks[0].first_position,
            tasks[-1].last_position,
            error.details.get("reason"),
            type(error).__name__,
        )


__all__ = ["PerceptionFamiliar"]
