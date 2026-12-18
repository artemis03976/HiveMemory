"""ShortTermFamiliar：按调用方指定的整轮范围，为话题写下一条进展。

何时写、一次写哪几轮由调用方决定。原文由话题系统保管，使魔经局部总线向它取一次材料；短期库只保存
进展。写作不改变话题池、不刷新话题的访问时间，也不等待命名；模型调用期间不占用话题线程或短期库的
事务，这时话题收到新的一轮、被换出或改名，都不改变已经取到的材料。

写作在短期运行时的保护下执行：能不能开始、同一话题的互斥与关闭都由运行时决定。没有装配短期记忆时
没有运行时，写作以 ``short_term_disabled`` 拒绝。已经开始的提交不因调用方离开或关闭而撤回，提交结束后
才传播取消。
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from hivememory.components.cancellation import join_shielded
from hivememory.core.errors import ResourceUnavailableError, TopicConflictError
from hivememory.core.models import ProgressEntry, TopicInteraction, WorkspaceIdentity
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes

if TYPE_CHECKING:
    from hivememory.engines.perception import TopicWriter
    from hivememory.memory_library.short_term import ShortTermMemoryStore
    from hivememory.patchouli.runtime.bus import PatchouliBus
    from hivememory.patchouli.short_term.runtime import ShortTermRuntime

logger = logging.getLogger(__name__)


class ShortTermFamiliar:
    """短期记忆的写作入口：核对范围、取材、写正文、追加，任何一步失败都不改动已有进展。"""

    def __init__(self, *, runtime: ShortTermRuntime | None, bus: PatchouliBus) -> None:
        self._runtime = runtime
        self._bus = bus

    async def write_progress_entry(
        self,
        topic_id: str,
        first_position: int,
        last_position: int,
        *,
        belong_to: WorkspaceIdentity,
    ) -> ProgressEntry:
        """为话题第 ``first_position``～``last_position`` 轮写下一条进展，返回已提交的条目。

        1. 读已有进展。范围为空时以 ``ValueError`` 拒绝；不从末条的末轮之后开始时以
           ``TopicConflictError``（``progress_not_contiguous``）拒绝，带回已整理到的位置。两者都在
           取材与调用模型之前。
        2. 一次取材。有末条时连同它的末轮一起读，用这一轮的交互标识与末事件序号核对末条记下的依据，
           不符时以 ``TopicConflictError``（``progress_timeline_mismatch``）拒绝。末轮只用于核对，不
           进入写作材料。话题不存在或范围越过末轮时，话题系统的错误原样传出。
        3. 写作者只拿到已有进展与本段原文。
        4. 以取材时读到的末条为依据追加；另一个写作者已经接上时以冲突拒绝。

        短期记忆没有装配、短期运行时不能开始这次写作时以 ``ResourceUnavailableError`` 拒绝。
        """
        if last_position < first_position:
            raise ValueError("progress range must not be empty")
        if self._runtime is None:
            raise ResourceUnavailableError(
                details={"resource": "short_term", "reason": "short_term_disabled"}
            )
        return await self._runtime.run(
            belong_to,
            topic_id,
            lambda store, writer: self._write(
                store, writer, topic_id, first_position, last_position, belong_to=belong_to
            ),
        )

    async def _write(
        self,
        store: ShortTermMemoryStore,
        writer: TopicWriter,
        topic_id: str,
        first_position: int,
        last_position: int,
        *,
        belong_to: WorkspaceIdentity,
    ) -> ProgressEntry:
        """写作的四步；提交在自己的任务中进行，取消要等它结束才传播。"""
        entries = await store.list_entries(belong_to, topic_id)
        previous = entries[-1] if entries else None
        recorded_until = 0 if previous is None else previous.last_position
        if first_position != recorded_until + 1:
            raise TopicConflictError(
                details={
                    "reason": "progress_not_contiguous",
                    "topic_id": topic_id,
                    "recorded_until": recorded_until,
                }
            )

        material = await self._read_material(
            topic_id, first_position, last_position, previous, belong_to=belong_to
        )
        text = await writer.write_progress_entry(entries, material)
        commit = store.append_entry(
            belong_to, topic_id, previous=previous, interactions=material, text=text
        )
        return await join_shielded(asyncio.create_task(commit))

    async def _read_material(
        self,
        topic_id: str,
        first_position: int,
        last_position: int,
        previous: ProgressEntry | None,
        *,
        belong_to: WorkspaceIdentity,
    ) -> tuple[TopicInteraction, ...]:
        """一次取回本段原文；有末条时连同它的末轮一起读，核对接续处之后只交回本段。"""
        requested = (topic_id, first_position, last_position)
        if previous is None:
            return await self._bus.request(
                PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS, (requested,), belong_to=belong_to
            )
        anchor_range = (topic_id, previous.last_position, previous.last_position)
        anchor, *material = await self._bus.request(
            PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS,
            (anchor_range, requested),
            belong_to=belong_to,
        )
        anchor_basis = (
            anchor.interaction.interaction_id,
            anchor.interaction.turn_events[-1].sequence,
        )
        if anchor_basis != (previous.to_interaction_id, previous.to_event_seq):
            logger.warning(
                "接续处的原文与上一条进展的依据不符，拒绝写作: "
                "reason=progress_timeline_mismatch, topic_id=%s, position=%s",
                topic_id,
                previous.last_position,
            )
            raise TopicConflictError(
                details={
                    "reason": "progress_timeline_mismatch",
                    "topic_id": topic_id,
                    "position": previous.last_position,
                }
            )
        return tuple(material)


__all__ = ["ShortTermFamiliar"]
