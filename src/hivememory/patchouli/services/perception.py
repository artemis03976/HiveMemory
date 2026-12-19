"""PerceptionFamiliar：感知的使魔，检查调用方指定的话题，判断何时写、写哪几轮进展，交给短期记忆。

感知是新进展任务唯一的派发方。它不查短期记忆的队列，也不持有话题系统或短期记忆的使魔、运行时与库，只经
局部总线向短期记忆问已经安排到哪一轮，向话题系统问原文到了哪一轮并取原文，再把划出的范围一次交给短期
记忆。短期记忆不可用时，问已安排位置这一步就以它的原因拒绝，不读话题。

- **一次检查。** 同一归属的同一话题的检查经按键串行门依次进行，从取得起点一直保护到交付返回；后一个同题
  请求进门后重新取得起点，不同话题可以同时检查。进门后一次取定两个阈值，向短期记忆取得已安排到的位置，
  再在查询话题概况之前记下观察时刻，与这次概况中的末轮配对：查询、排队与读原文的耗时都不算进停顿。从
  已安排位置的下一轮起每页读 20 轮原文，交给划批算法后释放，读到配对的末轮时才检查尾段的停顿；全部页读完
  之后把非空的范围一次交给短期记忆，没有新范围时不交付。
- **明确截止。** ``"latest"`` 固定为这次确认的末轮，正整数 N 固定为第 N 轮，此前的自然边界不变；已安排到
  截止位置或更远时没有新范围。
- **关闭。** 拒绝新的检查（``shutting_down``），取消进行中的检查（包括在等串行门或正在读原文的）并等它们
  退出。检查在交付之前被取消或读页失败时，短期记忆一项都没有接纳。
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

from hivememory.components.serial_gate import KeyedSerialGate
from hivememory.core.errors import (
    ResourceNotFoundError,
    ResourceUnavailableError,
    TopicConflictError,
)
from hivememory.core.models import WorkspaceIdentity
from hivememory.engines.perception.progress_ranges import ProgressRangeScan
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes

if TYPE_CHECKING:
    from hivememory.config.patchouli import MemoryPerceptionConfig
    from hivememory.patchouli.runtime.bus import PatchouliBus

# 检查时每次向话题系统读这么多轮原文，计量之后就释放。
_PAGE_TURNS = 20


def check_force_through(force_through: int | str | None) -> None:
    """截止位置只能是 ``"latest"`` 或从 1 起的轮次，否则以 ``ValueError`` 拒绝。"""
    if isinstance(force_through, str) and force_through != "latest":
        raise ValueError("force_through must be 'latest' or a position")
    if isinstance(force_through, int) and force_through < 1:
        raise ValueError("force_through must be a position starting from 1")


class PerceptionFamiliar:
    """感知的使魔：检查一个话题，划出接下来要写的进展范围，并交给短期记忆。"""

    def __init__(
        self,
        *,
        bus: PatchouliBus,
        perception: MemoryPerceptionConfig,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._bus = bus
        self._perception = perception
        self._clock = clock
        self._gate: KeyedSerialGate[tuple[WorkspaceIdentity, str]] = KeyedSerialGate()
        self._checks: set[asyncio.Task[Any]] = set()
        self._closing = False

    async def schedule_progress(
        self,
        topic_id: str,
        *,
        belong_to: WorkspaceIdentity,
        force_through: int | Literal["latest"] | None = None,
    ) -> tuple[tuple[int, int], ...]:
        """检查话题并把划出的范围交给短期记忆，交回本次新安排的整轮闭区间；没有要写的时交回空元组。

        截止位置不成立或越过话题末轮时 ``ValueError``；话题不存在时 ``ResourceNotFoundError``；已安排到的
        位置越过话题末轮时 ``TopicConflictError``（``progress_timeline_mismatch``）；短期记忆拒绝时原样报告。
        """
        check_force_through(force_through)
        if self._closing:
            raise ResourceUnavailableError(
                details={"resource": "perception", "reason": "shutting_down"}
            )
        check = asyncio.create_task(self._check(topic_id, belong_to, force_through))
        self._checks.add(check)
        check.add_done_callback(self._checks.discard)
        return await check

    async def close(self) -> None:
        """拒绝新的检查，取消进行中的检查并等它们退出。"""
        self._closing = True
        checks = list(self._checks)
        for check in checks:
            check.cancel()
        await asyncio.gather(*checks, return_exceptions=True)

    async def _check(
        self,
        topic_id: str,
        belong_to: WorkspaceIdentity,
        force_through: int | Literal["latest"] | None,
    ) -> tuple[tuple[int, int], ...]:
        async with self._gate.hold((belong_to, topic_id)):
            after_seconds = self._perception.progress_record_after_seconds
            after_tokens = self._perception.progress_record_after_tokens
            scheduled = await self._bus.request(
                PatchouliLocalRoutes.SHORT_TERM_GET_SCHEDULED_UNTIL, topic_id, belong_to=belong_to
            )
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
            if scheduled > latest:
                raise TopicConflictError(
                    details={
                        "reason": "progress_timeline_mismatch",
                        "topic_id": topic_id,
                        "position": scheduled,
                    }
                )
            through = latest if force_through == "latest" else force_through
            if isinstance(through, int) and through > latest:
                raise ValueError("force_through is beyond the topic's last turn")
            last = latest if through is None else through
            if last <= scheduled:
                return ()
            scan = ProgressRangeScan(
                scheduled + 1,
                after_seconds=after_seconds,
                after_tokens=after_tokens,
                through=through,
            )
            for first in range(scheduled + 1, last + 1, _PAGE_TURNS):
                page = await self._bus.request(
                    PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS,
                    ((topic_id, first, min(first + _PAGE_TURNS - 1, last)),),
                    belong_to=belong_to,
                )
                scan.add(page)
            # 读到的是观察时确认的末轮时才检查尾段；只读到截止位置时，余段已经止于截止位置。
            finished = scan.finish(observed_at if last == latest else None)
            ranges = tuple((item.first_position, item.last_position) for item in finished)
            if ranges:
                await self._bus.request(
                    PatchouliLocalRoutes.SHORT_TERM_ENQUEUE_PROGRESS,
                    topic_id,
                    ranges,
                    belong_to=belong_to,
                )
            return ranges


__all__ = ["PerceptionFamiliar", "check_force_through"]
