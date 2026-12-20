"""PerceptionFamiliar：感知的使魔，检查话题的新增交互，划出要写进展的范围，交给短期记忆。

感知是进展任务唯一的提交方。它不持有话题系统或短期记忆的使魔、运行时与库，只经局部总线向短期记忆问
已经安排到哪一轮、提交任务，向话题系统取逐轮计量；是否止住一段、止在哪里由感知引擎判断。

一次检查针对一个 Workspace 中的几个话题，以及确认的各自末轮与观察时刻：观察时刻在查询话题概况之前
记下，与这次概况中的末轮配对，查询、取材与排队花掉的时间都不计入停顿。检查先一次取得这些话题的已安排
位置，再逐题取已安排位置之后到末轮的计量、划批，把一次划出的各段按位置排成一批提交。两个阈值在每次
检查开始时从感知配置读取。

周期检查（``scan``，由全局维护调度器按周期调用、不重入）在话题池之外发现新增的交互：

- **发现游标**：每个话题库记着已经登记的最后一轮交互标识。第一次遇到一个库时取全部概况与同一次读取的
  末端，之后从游标取这之后收到交互的话题。只有时间线实际追加了交互才算新增；空话题不登记。一个库的变化
  全部登记之后才推进它的游标；拉取失败时保留游标与候选，跳过这个库这一次的检查，下次从原位置重查。
- **候选**：每个库还没交给短期记忆的话题与已经发现的末轮，重复发现取较大的位置。每次检查都复查全部候选，
  即使这次没有新增：等停顿的尾段要靠观察时刻向后推移才能止住。检查交回不再需要检查的话题（已覆盖到末轮
  或已经暂停）时把它移出候选，之后再收到交互时重新登记。

游标与候选只在内存中：重启后第一次检查取全部概况，按短期记忆实际承担的范围重新找回缺口。检查在任一
``await`` 处被取消都不留下需要收拾的状态：候选只在检查返回之后移出，游标只在登记之后推进。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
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
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._bus = bus
        self._engine = engine
        self._perception = perception
        # 观察时刻与交互的首次接收时间同为 Unix 秒。
        self._clock = clock
        # 已经核对过的库才有游标；核对过的空库，末端为 None。
        self._cursors: dict[WorkspaceIdentity, str | None] = {}
        self._candidates: dict[WorkspaceIdentity, dict[str, int]] = {}

    async def scan(self) -> list[str]:
        """周期检查：逐个话题库登记新增交互，检查候选，交回这次移出候选的话题标识。

        取不到话题库的清单时这次什么都不做，保留已有的游标与候选。取消照常传出。
        """
        try:
            workspaces = await self._bus.request(PatchouliLocalRoutes.TOPIC_LIST_WORKSPACES)
        except DomainError as error:
            logger.warning(
                "取不到话题库的清单，这次不检查: reason=perception_workspaces_unavailable, "
                "error_class=%s",
                type(error).__name__,
            )
            return []
        settled: list[str] = []
        for workspace in workspaces:
            observed_at = self._clock()
            if not await self._discover(workspace):
                continue
            candidates = self._candidates.get(workspace)
            if not candidates:
                continue
            done = await self.check_topics(workspace, dict(candidates), observed_at=observed_at)
            for topic_id in done:
                del candidates[topic_id]
            settled.extend(sorted(done))
        return settled

    async def _discover(self, workspace: WorkspaceIdentity) -> bool:
        """登记一个库自游标以来的新增交互并推进游标；拉取失败时什么都不改，交回假。"""
        try:
            if workspace in self._cursors:
                overviews, end = await self._bus.request(
                    PatchouliLocalRoutes.TOPIC_LIST_OVERVIEWS,
                    "changed",
                    belong_to=workspace,
                    after_interaction_id=self._cursors[workspace],
                )
            else:
                overviews, end = await self._bus.request(
                    PatchouliLocalRoutes.TOPIC_LIST_OVERVIEWS, "all", belong_to=workspace
                )
        except DomainError as error:
            logger.warning(
                "取不到话题库的新增交互，这次跳过这个库: reason=perception_changes_unavailable, "
                "workspace_id=%s, error_class=%s",
                workspace.workspace_id,
                type(error).__name__,
            )
            return False
        candidates = self._candidates.setdefault(workspace, {})
        for overview in overviews:
            if overview.interaction_count:
                topic_id = overview.topic.topic_id
                candidates[topic_id] = max(candidates.get(topic_id, 0), overview.interaction_count)
        self._cursors[workspace] = end
        return True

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
