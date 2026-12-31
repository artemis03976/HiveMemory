"""ProgressGenerationController：整批接纳进展生成任务，逐项交给短期使魔写成，决定失败之后同一话题能否继续。"""

from __future__ import annotations

import asyncio
import logging
import time
import traceback
from collections.abc import Callable

from hivememory.components.bus.async_bus import AsyncSystemBus
from hivememory.components.cancellation import join_shielded
from hivememory.components.work_queue import Work, WorkQueue, WorkQueueClosedError
from hivememory.core.errors import (
    DomainError,
    ModelContextWindowExceededError,
    ModelProviderError,
    StorageReadError,
)
from hivememory.core.models import WorkspaceIdentity
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes as R
from hivememory.patchouli.contracts.progress_tasks import ProgressTask
from hivememory.utils.json_parser import JSONParseError

logger = logging.getLogger(__name__)

# 写入之前的暂时失败：第一次失败后等 30 秒再试，第二次失败后等 300 秒，第三次失败就暂停这个话题。
_RETRY_DELAYS = (30, 300)


class ProgressGenerationController:
    """进展写作的唯一调用方：每次开馆一份队列与一个消费者。

    同一话题的任务按位置逐项写，不同话题轮流写；一项写成就交还，同话题的下一项不必等下一次检查。
    写入之前的暂时失败（超时、提供商失败、回复不合格、读不到存储）按间隔重试，原范围重新取材与生成；
    次数用尽、超窗、接续冲突、写入结果不明、写作被单独取消与其他失败都暂停这个话题直到这次运行结束，
    后项不越过它，新的一批也不追加。实际写到哪里以进展库为准，队列不另记进度；已经安排到哪里由队尾
    回答，队里没有任务时就是已写的位置。

    队列、尝试次数与暂停只属于一次运行，停止时一并丢弃；下次开馆由感知按实际写成的位置重新规划。
    """

    def __init__(self, *, bus: AsyncSystemBus, clock: Callable[[], float] = time.monotonic) -> None:
        self._bus = bus
        # 队列计算重试时刻用的单调时钟。
        self._clock = clock
        self._queue: WorkQueue[ProgressTask] | None = None
        self._consumer: asyncio.Task[None] | None = None

    def start(self) -> None:
        """为这一次运行建立新的队列，启动消费者。"""
        queue = WorkQueue[ProgressTask](clock=self._clock)
        self._queue = queue
        self._consumer = asyncio.create_task(self._consume(queue))

    async def stop(self) -> None:
        """拒绝新的接纳，丢弃没有领取的任务，等已领取的一项写完、消费者退出；没有运行时直接返回。

        暂停与延迟的任务一并丢弃，不挡住退出。停止的调用方在等待中被取消时，仍等消费者退出才传出取消。
        """
        consumer, queue = self._consumer, self._queue
        if consumer is None or queue is None:
            return
        self._consumer = None
        queue.close()
        await join_shielded(consumer)

    async def accept(self, *, tasks: tuple[ProgressTask, ...]) -> bool:
        """整批接纳同一话题、已按位置排列的一组任务；这个话题已有一批没有移除时整组不接纳。

        等待、领取中、延迟与暂停的任务都占着这个话题。消费者没有运行时以 ``WorkQueueClosedError``
        拒绝。从检查到加入队列不让出事件循环，同一话题不会并存两批。
        """
        queue = self._queue
        if self._consumer is None or self._consumer.done() or queue is None:
            raise WorkQueueClosedError("Progress consumer is not running")
        head = tasks[0]
        key = (head.belong_to, head.topic_id)
        if queue.has_pending(key):
            return False
        queue.submit_many(tasks, key=key)
        return True

    async def scheduled_until(
        self, *, belong_to: WorkspaceIdentity, topic_ids: tuple[str, ...]
    ) -> dict[str, int]:
        """各话题的已安排位置：队里有这个话题的任务时取队尾的末轮，否则取进展已经写到的位置。

        等待、领取中、延迟重试与暂停的任务都算已安排。没有队尾的话题合查一次进展库，还没有进展的
        为 0；全部都有队尾时不查库。启动之前与停止之后队里没有任务，全部按已写的位置回答。
        """
        queue = self._queue
        positions: dict[str, int] = {}
        missing: list[str] = []
        for topic_id in topic_ids:
            tail = queue.peek_last((belong_to, topic_id)) if queue is not None else None
            if tail is None:
                missing.append(topic_id)
            else:
                positions[topic_id] = tail.last_position
        if missing:
            written = await self._bus.request(
                R.SHORT_TERM_LAST_POSITIONS, belong_to=belong_to, topic_ids=tuple(missing)
            )
            positions.update(written)
        return positions

    async def _consume(self, queue: WorkQueue[ProgressTask]) -> None:
        while True:
            async with queue.take() as work:
                if work is None:
                    return
                try:
                    await self._bus.request(R.SHORT_TERM_WRITE_PROGRESS, task=work.item)
                except asyncio.CancelledError:
                    consumer = asyncio.current_task()
                    if consumer is not None and consumer.cancelling():
                        raise
                    # 写作的依赖被单独取消，消费者自己没有被取消。
                    _hold(work, "cancelled", None)
                except ModelContextWindowExceededError as error:
                    # 是提供商失败的一种，必须先于它判断：同一份材料再试也必然超窗。
                    _hold(work, "context_window_exceeded", error)
                except (
                    TimeoutError,
                    ModelProviderError,
                    JSONParseError,
                    StorageReadError,
                ) as error:
                    if work.attempt <= len(_RETRY_DELAYS):
                        _retry(work, _RETRY_DELAYS[work.attempt - 1], error)
                    else:
                        _hold(work, "retries_exhausted", error)
                except Exception as error:
                    # 接续冲突、写入结果不明（StorageWriteError 不保证没有生效）与其他失败。
                    _hold(work, "failed", error)


def _retry(work: Work[ProgressTask], delay: float, error: Exception) -> None:
    work.retry_after(delay)
    task = work.item
    logger.warning(
        "进展写作失败，稍后重试: reason=transient, attempt=%d, retry_after_seconds=%s, "
        "workspace_id=%s, topic_id=%s, first_position=%d, last_position=%d, error_class=%s",
        work.attempt,
        delay,
        task.belong_to.workspace_id,
        task.topic_id,
        task.first_position,
        task.last_position,
        type(error).__name__,
    )


def _hold(work: Work[ProgressTask], reason: str, error: Exception | None) -> None:
    work.hold()
    task = work.item
    # 异常正文和原因链可能含模型回复。意外错误只保留堆栈位置，不把异常对象交给日志处理器。
    diagnostic = ""
    if isinstance(error, DomainError):
        diagnostic = f", error_code={error.code}"
    elif reason == "failed" and error is not None:
        diagnostic = "".join(
            f"\n  {frame.f_code.co_filename}:{line} in {frame.f_code.co_name}"
            for frame, line in traceback.walk_tb(error.__traceback__)
        )
    logger.error(
        "进展写作失败，暂停这个话题到本次运行结束: reason=%s, attempt=%d, "
        "workspace_id=%s, topic_id=%s, first_position=%d, last_position=%d, error_class=%s%s",
        reason,
        work.attempt,
        task.belong_to.workspace_id,
        task.topic_id,
        task.first_position,
        task.last_position,
        "CancelledError" if error is None else type(error).__name__,
        diagnostic,
    )


__all__ = ["ProgressGenerationController"]
