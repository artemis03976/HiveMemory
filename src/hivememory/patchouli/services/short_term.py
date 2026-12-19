"""ShortTermFamiliar：短期记忆的加工入口，划出进展的范围，并写成短期运行时排到的一项。

调用方只说要不要整理、整理到哪里，不推算起点、不读短期库、不查队列。原文由话题系统保管，使魔经局部
总线向它取材；短期库只保存进展；排队、调度、重试与关闭归短期运行时。

- **一次检查。** 在调用话题概况之前记下观察时刻，与这次概况中的末轮配对：查询、排队与读原文的耗时都不
  算进停顿。从已安排的末项之后、没有待办时从短期库末条之后开始，分页读取还没安排的原文，每页交给划批
  算法后释放，只留下划出的范围；读到配对的末轮时才检查尾段的停顿。阈值在每次检查开始时一次取定。
- **写成一项。** 核对短期库的末条：它就是这一项（上次的提交其实写成了）时核对原文依据后按已写成处理，
  不再生成；否则它的末轮必须恰在这一项之前。之后一次取材（有末条时连同它的末轮，用来核对依据）、调用
  一次模型、以读到的末条为依据提交。失败时以 ``ProgressAttemptError`` 说明环节与能否再试：话题线程暂时
  满载、模型超时、提供商失败与输出不合格可以再试；原文缺失、接续冲突、读库失败、超窗与输出截断不再试；
  提交一旦开始，任何失败都不自动重放生成。

写作不改变话题池、不刷新话题的访问时间，也不等待命名；模型调用期间不占用话题线程或短期库的事务，这时
话题收到新的一轮、被换出或改名，都不改变已经取到的材料。已经开始的提交不因取消或关闭而撤回，提交结束后
才传播取消。
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

from hivememory.components.cancellation import join_shielded
from hivememory.core.errors import (
    DomainError,
    ModelContextWindowExceededError,
    ModelOutputTruncatedError,
    ModelProviderError,
    ResourceNotFoundError,
    ResourceUnavailableError,
    TopicConflictError,
)
from hivememory.core.models import ProgressEntry, TopicInteraction, WorkspaceIdentity
from hivememory.engines.perception.progress_ranges import ProgressRangeScan
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.short_term.runtime import ProgressAttemptError, ProgressTask
from hivememory.utils.json_parser import JSONParseError

if TYPE_CHECKING:
    from hivememory.config.patchouli import MemoryPerceptionConfig
    from hivememory.engines.perception import TopicWriter
    from hivememory.memory_library.short_term import ShortTermMemoryStore
    from hivememory.patchouli.runtime.bus import PatchouliBus
    from hivememory.patchouli.short_term.runtime import ShortTermRuntime

# 检查时每次向话题系统读这么多轮原文，计量之后就释放。
_PAGE_TURNS = 20


def check_progress_request(force_through: int | str | None, retry_failed: bool) -> None:
    """不读话题就能判断的参数错误，以 ``ValueError`` 拒绝：明确重试不能同时给截止位置，截止位置是
    ``"latest"`` 或从 1 起的轮次。"""
    if retry_failed and force_through is not None:
        raise ValueError("retry_failed cannot be combined with force_through")
    if isinstance(force_through, str) and force_through != "latest":
        raise ValueError("force_through must be 'latest' or a position")
    if isinstance(force_through, int) and force_through < 1:
        raise ValueError("force_through must be a position starting from 1")


class ShortTermFamiliar:
    """短期记忆的加工入口：一次检查划出要写的范围交给短期运行时，再由运行时排到时写成其中一项。"""

    def __init__(
        self,
        *,
        runtime: ShortTermRuntime,
        store: ShortTermMemoryStore,
        topic_writer: TopicWriter,
        bus: PatchouliBus,
        perception: MemoryPerceptionConfig,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._runtime = runtime
        self._store = store
        self._topic_writer = topic_writer
        self._bus = bus
        self._perception = perception
        self._clock = clock

    async def request_progress(
        self,
        topic_id: str,
        *,
        belong_to: WorkspaceIdentity,
        force_through: int | Literal["latest"] | None = None,
        retry_failed: bool = False,
    ) -> tuple[tuple[int, int], ...]:
        """为话题安排进展的写作，交回本次接纳的整轮闭区间；只确认接纳，写成以短期库为准。

        普通检查只按停顿与积量划分；``force_through`` 把本次确认的末轮（``"latest"``）或第 N 轮作为明确
        截止，此前的自然边界不变，N 越过末轮时以 ``ValueError`` 拒绝。``retry_failed`` 只唤醒停止了自动
        尝试的首项。话题不存在时 ``ResourceNotFoundError``；已安排或已写成的位置越过话题末轮时以
        ``TopicConflictError``（``progress_timeline_mismatch``）拒绝。
        """
        check_progress_request(force_through, retry_failed)
        if retry_failed:
            return await self._runtime.retry_failed(belong_to, topic_id)
        return await self._runtime.accept(
            belong_to,
            topic_id,
            lambda scheduled_until: self._plan(topic_id, belong_to, scheduled_until, force_through),
        )

    async def write_task(self, task: ProgressTask) -> None:
        """写成一项：核对接续处、取材、调用一次模型、提交，确认写成才返回。"""
        entries, material = await self._prepare(task)
        if material is None:
            return
        text = await self._generate(entries, material)
        await self._commit(task, entries, material, text)

    # ---------------------------------------------------------------- 检查

    async def _plan(
        self,
        topic_id: str,
        belong_to: WorkspaceIdentity,
        scheduled_until: int | None,
        force_through: int | Literal["latest"] | None,
    ) -> tuple[tuple[int, int], ...]:
        """从已安排或已写成的位置之后划出新的范围。"""
        after_seconds = self._perception.progress_record_after_seconds
        after_tokens = self._perception.progress_record_after_tokens
        observed_at = self._clock()
        overviews, _ = await self._bus.request(
            PatchouliLocalRoutes.TOPIC_LIST_OVERVIEWS,
            "by_id",
            belong_to=belong_to,
            topic_id=topic_id,
        )
        if not overviews:
            raise ResourceNotFoundError(details={"resource": "topic", "topic_id": topic_id})
        latest = overviews[0].interaction_count
        through = latest if force_through == "latest" else force_through
        if isinstance(through, int) and through > latest:
            raise ValueError("force_through is beyond the topic's last turn")
        if scheduled_until is None:
            entries = await self._store.list_entries(belong_to, topic_id)
            scheduled_until = entries[-1].last_position if entries else 0
        if scheduled_until > latest:
            raise TopicConflictError(
                details={
                    "reason": "progress_timeline_mismatch",
                    "topic_id": topic_id,
                    "position": scheduled_until,
                }
            )
        last = latest if through is None else through
        if last <= scheduled_until:
            return ()
        scan = ProgressRangeScan(
            scheduled_until + 1,
            after_seconds=after_seconds,
            after_tokens=after_tokens,
            through=through,
        )
        for first in range(scheduled_until + 1, last + 1, _PAGE_TURNS):
            page = await self._bus.request(
                PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS,
                ((topic_id, first, min(first + _PAGE_TURNS - 1, last)),),
                belong_to=belong_to,
            )
            scan.add(page)
        # 读到的是观察时确认的末轮时才检查尾段；只读到截止位置时，余段已经止于截止位置。
        ranges = scan.finish(observed_at if last == latest else None)
        return tuple((item.first_position, item.last_position) for item in ranges)

    # ---------------------------------------------------------------- 写成一项

    async def _prepare(
        self, task: ProgressTask
    ) -> tuple[tuple[ProgressEntry, ...], tuple[TopicInteraction, ...] | None]:
        """读已有进展并取材；这一项已经写成时材料为 None。"""
        try:
            entries = tuple(await self._store.list_entries(task.belong_to, task.topic_id))
            previous = entries[-1] if entries else None
            if previous is not None and (previous.first_position, previous.last_position) == (
                task.first_position,
                task.last_position,
            ):
                await self._check_written(task, previous)
                return entries, None
            recorded_until = 0 if previous is None else previous.last_position
            if task.first_position != recorded_until + 1:
                raise TopicConflictError(
                    details={
                        "reason": "progress_not_contiguous",
                        "topic_id": task.topic_id,
                        "recorded_until": recorded_until,
                    }
                )
            return entries, await self._read_material(task, previous)
        except ResourceUnavailableError as error:
            raise ProgressAttemptError("material", retriable=True) from error
        except (DomainError, ValueError) as error:
            raise ProgressAttemptError("material", retriable=False) from error

    async def _generate(
        self, entries: tuple[ProgressEntry, ...], material: tuple[TopicInteraction, ...]
    ) -> str:
        """调用一次模型写出正文；什么时候再试由短期运行时决定，所以不叠加调用级重试。"""
        try:
            return await self._topic_writer.write_progress_entry(
                entries, material, provider_retry=False
            )
        except (ModelContextWindowExceededError, ModelOutputTruncatedError) as error:
            raise ProgressAttemptError("generation", retriable=False) from error
        except (TimeoutError, ModelProviderError, JSONParseError, ValueError) as error:
            raise ProgressAttemptError("generation", retriable=True) from error

    async def _commit(
        self,
        task: ProgressTask,
        entries: tuple[ProgressEntry, ...],
        material: tuple[TopicInteraction, ...],
        text: str,
    ) -> None:
        """以读到的末条为依据提交；提交在自己的任务中进行，取消要等它结束才传播。"""
        commit = self._store.append_entry(
            task.belong_to,
            task.topic_id,
            previous=entries[-1] if entries else None,
            interactions=material,
            text=text,
        )
        try:
            await join_shielded(asyncio.create_task(commit))
        except (DomainError, ValueError) as error:
            raise ProgressAttemptError("commit", retriable=False) from error

    async def _check_written(self, task: ProgressTask, written: ProgressEntry) -> None:
        """短期库的末条正好是这一项：它记下的末轮依据与时间线相符才算已经写成。"""
        (anchor,) = await self._bus.request(
            PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS,
            ((task.topic_id, written.last_position, written.last_position),),
            belong_to=task.belong_to,
        )
        _check_basis(task.topic_id, written, anchor)

    async def _read_material(
        self, task: ProgressTask, previous: ProgressEntry | None
    ) -> tuple[TopicInteraction, ...]:
        """一次取回这一项的原文；有末条时连同它的末轮一起读，核对接续处之后只交回这一项的原文。"""
        requested = (task.topic_id, task.first_position, task.last_position)
        if previous is None:
            return await self._bus.request(
                PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS,
                (requested,),
                belong_to=task.belong_to,
            )
        anchor_range = (task.topic_id, previous.last_position, previous.last_position)
        anchor, *material = await self._bus.request(
            PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS,
            (anchor_range, requested),
            belong_to=task.belong_to,
        )
        _check_basis(task.topic_id, previous, anchor)
        return tuple(material)


def _check_basis(topic_id: str, entry: ProgressEntry, anchor: TopicInteraction) -> None:
    """时间线上这一轮的交互标识与末事件序号必须与条目记下的依据相同，否则以冲突拒绝。"""
    basis = (anchor.interaction.interaction_id, anchor.interaction.turn_events[-1].sequence)
    if basis != (entry.to_interaction_id, entry.to_event_seq):
        raise TopicConflictError(
            details={
                "reason": "progress_timeline_mismatch",
                "topic_id": topic_id,
                "position": entry.last_position,
            }
        )


__all__ = ["ShortTermFamiliar", "check_progress_request"]
