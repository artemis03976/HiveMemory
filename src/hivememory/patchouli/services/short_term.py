"""ShortTermFamiliar：短期记忆的使魔，接纳感知划定的范围，并写成短期运行时排到的一项。

短期记忆不解释停顿、积量或外部要求，何时写、写哪几轮由感知决定。原文由话题系统保管，使魔经局部总线
向它取材；短期库只保存进展；排队、调度、重试与关闭归短期运行时。

- **加工进度。** 已安排到的位置是待办末项的末轮，没有待办时是短期库末条的末轮，什么都没有时是 0。
- **接纳。** 范围必须非空、每段首末位置从 1 起且首不大于末、段与段首尾相接，否则以 ``ValueError`` 拒绝；
  第一段必须紧接当前已安排到的位置，否则整批以 ``TopicConflictError``（``progress_not_contiguous``）拒绝，
  不裁剪、不跳段、不重划。感知取得起点之后队列可能已经清空，这时以短期库的末条重新确认。核对与整批入队
  之间不等待。
- **明确重试。** 只唤醒停止了自动尝试的首项，不追加任务，也不直接调用模型。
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
from collections.abc import Sequence
from typing import TYPE_CHECKING

from hivememory.components.cancellation import join_shielded
from hivememory.core.errors import (
    DomainError,
    ModelContextWindowExceededError,
    ModelOutputTruncatedError,
    ModelProviderError,
    ResourceUnavailableError,
    TopicConflictError,
)
from hivememory.core.models import ProgressEntry, TopicInteraction, WorkspaceIdentity
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.short_term.runtime import ProgressAttemptError, ProgressTask
from hivememory.utils.json_parser import JSONParseError

if TYPE_CHECKING:
    from hivememory.engines.perception import TopicWriter
    from hivememory.patchouli.runtime.bus import PatchouliBus
    from hivememory.patchouli.short_term.runtime import ShortTermRuntime


def check_progress_ranges(ranges: Sequence[tuple[int, int]]) -> None:
    """不读库就能判断的范围错误，以 ``ValueError`` 拒绝：序列非空，每段首末位置从 1 起且首不大于末，
    段与段首尾相接。"""
    if not ranges:
        raise ValueError("progress ranges must not be empty")
    for first, last in ranges:
        if not 1 <= first <= last:
            raise ValueError("each progress range must satisfy 1 <= first <= last")
    for (_, previous_last), (next_first, _) in zip(ranges, ranges[1:], strict=False):
        if next_first != previous_last + 1:
            raise ValueError("progress ranges must be contiguous")


class ShortTermFamiliar:
    """短期记忆的使魔：交出加工进度，接纳感知划定的范围，恢复停止的首项，写成运行时排到的一项。"""

    def __init__(
        self,
        *,
        runtime: ShortTermRuntime,
        topic_writer: TopicWriter,
        bus: PatchouliBus,
    ) -> None:
        self._runtime = runtime
        self._store = runtime.store
        self._topic_writer = topic_writer
        self._bus = bus

    async def get_scheduled_until(self, topic_id: str, *, belong_to: WorkspaceIdentity) -> int:
        """话题已安排到的末轮：待办末项的末轮，没有待办时短期库末条的末轮，都没有时为 0。

        正在关闭或首项在等明确重试时以 ``ResourceUnavailableError`` 拒绝；读库失败原样报告。
        """
        scheduled = self._runtime.scheduled_until(belong_to, topic_id)
        if scheduled is not None:
            return scheduled
        return await self._recorded_until(belong_to, topic_id)

    async def submit_progress_tasks(
        self,
        topic_id: str,
        ranges: tuple[tuple[int, int], ...],
        *,
        belong_to: WorkspaceIdentity,
    ) -> None:
        """核对感知划定的范围并整批交给短期运行时；任何一项不成立时一项都不接纳。"""
        check_progress_ranges(ranges)
        scheduled = self._runtime.scheduled_until(belong_to, topic_id)
        if scheduled is None:
            recorded_until = await self._recorded_until(belong_to, topic_id)
            # 读库期间运行时的状态可能已经变化（关闭、首项停止）；再核对一次，之后不再等待。
            scheduled = self._runtime.scheduled_until(belong_to, topic_id)
            if scheduled is None:
                scheduled = recorded_until
        if ranges[0][0] != scheduled + 1:
            raise TopicConflictError(
                details={
                    "reason": "progress_not_contiguous",
                    "topic_id": topic_id,
                    "scheduled_until": scheduled,
                }
            )
        self._runtime.accept(belong_to, topic_id, ranges)

    async def retry_failed_progress(
        self, topic_id: str, *, belong_to: WorkspaceIdentity
    ) -> tuple[tuple[int, int], ...]:
        """恢复停止了自动尝试的首项，交回它的范围；没有需要恢复的首项时交回空元组。"""
        return self._runtime.retry_failed(belong_to, topic_id)

    async def write_progress_entry(self, task: ProgressTask) -> None:
        """写成一项：核对接续处、取材、调用一次模型、提交，确认写成才返回。"""
        entries, material = await self._prepare(task)
        if material is None:
            return
        text = await self._generate(entries, material)
        await self._commit(task, entries, material, text)

    async def _recorded_until(self, belong_to: WorkspaceIdentity, topic_id: str) -> int:
        entries = await self._store.list_entries(belong_to, topic_id)
        return entries[-1].last_position if entries else 0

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


__all__ = ["ShortTermFamiliar", "check_progress_ranges"]
