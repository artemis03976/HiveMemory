"""短期运行时：一个实例的短期库的生命周期，按话题排队的进展任务，以及依次写成它们的唯一消费者。

运行时只管理实际资源和进行中的工作：短期库、每个话题的待办与关闭标记。它不持有写作者、话题总线或
提示词，不构造任务，也不核对任务能否接续：接续由写作使魔在交给 ``accept`` 之前核对，写成一项由写作
使魔完成，它经 ``serve`` 交来写成一项的方法。停用、库打不开与没有写作者时由短期使魔拒绝；读取进展由
短期使魔直接访问 ``store``，只受关闭限制（``reject_if_closing``），不受消费者与待办的状态影响。

- **启动。** 把短期库的初始化作为独立任务，以 ``join_shielded`` 等它真正结束才返回或抛出：启动方被取消时，
  工作线程可能还在建立连接，等它结束之后由关闭交给存储释放。库打不开（``StorageOfflineError``）时只记下
  启动错误，``opened`` 保持为假，库文件保留原样，不清空、不改名重建，也不自动重试；启动被取消时照样传出
  取消，不转成库打不开。其余错误照常传出。
- **待办。** 每个有待办的话题（按 ``(WorkspaceIdentity, topic_id)`` 区分）一列冻结的任务，按接纳的先后
  排列，并记着首项失败的次数与下次可以尝试的单调时刻。首项是下一条要写的进展，末项给出已经安排到的
  位置；一列写空就移除这个话题，已安排位置改由短期库的末条给出。待办只在内存中，关闭时丢弃。
- **接纳。** 查询队尾与整批登记之前都先检查是否正在关闭（``shutting_down``）、消费者是否已经意外结束
  （``consumer_stopped``）；登记时这个话题的首项已经失败、暂停接纳时整批拒绝（``progress_paused``），都以
  ``ResourceUnavailableError`` 报告（``resource`` 为 ``short_term``）。检查、整批登记与唤醒消费者之间
  没有 ``await``，取消只会落在登记之前，不会只登记半批；登记之后调用方离开也不撤回。
- **消费者。** 一个实例一个，由 ``serve`` 在开库成功之后启动一次；再次启动、库没有打开或已经开始关闭时
  ``serve`` 以 ``RuntimeError`` 拒绝，不会出现第二个消费者，也不会在库关着时启动。它只在关闭取消它时
  退出；不在关闭中却结束（循环本身的程序错误）时记下错误日志，之后的接纳与查询队尾都拒绝，不把任务排进
  没有人执行的队列，也不自动重启。一次执行一项。各话题按就绪的先后轮转：取一个可以执行的话题的首项
  尝试一次，然后把这个话题排到最后，新工作因此不必等另一个话题的积压全部写完。确认写成才移除首项，队尾转回库中
  末条时已安排位置不会倒退。没有可以执行的首项时等待唤醒，有等待再试的首项时最多等到最近的到期时刻；
  新任务与关闭都会提前唤醒它，醒来后重新挑选。
- **失败。** 写成一项失败时首项留在原位、失败次数加一，后项不越过它，其他话题照常。写作使魔以
  ``ProgressAttemptError`` 说明失败的环节与能否再试：可以再试时第一次失败后等 30 秒、第二次之后等 5 分钟
  再试，第三次失败后停止自动尝试；不能再试的失败与意外的程序错误直接停止。写作中传出的取消如果不是冲着
  消费者来的（消费者没有被取消，取消来自写作所等待的依赖），按这一项的意外错误处理，不让消费者退出。
  等待再试期间这个话题照常接纳新批次；停止自动尝试之后拒绝接纳，停到本次运行结束，重启后由感知按短期库
  末条重新找回缺口。延迟按单调时钟计。
- **关闭。** 拒绝新的接纳、查询与读取，取消消费者（已经开始的提交由写作使魔屏蔽取消，提交结束后才传播），不等
  再试到期，丢弃待办，再把关闭交给存储。启动没有记下开库成功时也交给存储：没有打开时直接返回，打开了就等已经交给线程
  的读写结束后释放连接。可以重复关闭。
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from hivememory.components.cancellation import join_shielded
from hivememory.core.errors import ResourceUnavailableError, StorageOfflineError
from hivememory.memory_library.short_term import ShortTermMemoryStore

if TYPE_CHECKING:
    from hivememory.core.models import ProgressTask, WorkspaceIdentity
    from hivememory.memory_library.short_term import ShortTermStoragePort

logger = logging.getLogger(__name__)

# 写成一项进展的方法：成功返回即确认这一条已经写进短期库。
type WriteProgressEntry = Callable[[ProgressTask], Awaitable[None]]

# 可以再试的失败之后等多久再试（秒）：第一次失败后、第二次失败后；再失败就停止自动尝试。
RETRY_DELAYS = (30.0, 300.0)


class ProgressAttemptError(Exception):
    """写成一项的一次尝试失败：``stage`` 是失败的环节，``retriable`` 表示同一项稍后可以再试；原始错误在
    cause 链中。"""

    def __init__(self, stage: str, *, retriable: bool) -> None:
        super().__init__(stage)
        self.stage = stage
        self.retriable = retriable


@dataclass
class _TopicQueue:
    """一个话题的待办：按接纳先后排列的任务，首项已经失败的次数，以及下次可以尝试的单调时刻。"""

    tasks: deque[ProgressTask] = field(default_factory=deque)
    failures: int = 0
    retry_at: float | None = None

    @property
    def paused(self) -> bool:
        """首项已经失败并且没有下次尝试的时刻：停止了自动尝试。"""
        return self.failures > 0 and self.retry_at is None

    def runnable(self, now: float) -> bool:
        return not self.paused and (self.retry_at is None or self.retry_at <= now)


class ShortTermRuntime:
    """一个实例的短期运行时：短期库、按话题排队的任务、唯一的消费者与关闭标记。"""

    def __init__(
        self, storage: ShortTermStoragePort, *, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._storage = storage
        self._clock = clock
        self.store = ShortTermMemoryStore(storage)
        self._opened = False
        self._closing = False
        # 插入顺序就是轮转顺序：尝试过一次的话题移到最后。
        self._queues: dict[tuple[WorkspaceIdentity, str], _TopicQueue] = {}
        self._wake = asyncio.Event()
        self._write: WriteProgressEntry | None = None
        self._consumer: asyncio.Task[None] | None = None

    @property
    def opened(self) -> bool:
        """启动是否打开了短期库。"""
        return self._opened

    async def start(self) -> None:
        """打开短期库，等初始化真正结束才返回；库打不开时记下启动错误，``opened`` 保持为假。"""
        try:
            await join_shielded(asyncio.create_task(self._storage.initialize()))
        except StorageOfflineError as error:
            logger.error(
                "短期库打不开，本次运行拒绝短期写作，库文件保持原样: "
                "reason=short_term_storage_unavailable, error_class=%s",
                error.details.get("error_class", type(error).__name__),
                exc_info=error,
            )
            return
        self._opened = True

    def serve(self, write: WriteProgressEntry) -> None:
        """以 ``write`` 写成每一项，启动唯一的消费者；须在运行中的事件循环里调用。

        消费者已经启动过、短期库没有打开或已经开始关闭时以 ``RuntimeError`` 拒绝：这些都是启动顺序的
        错误，拒绝而不忽略，免得留下第二个或关闭时收不回的消费者。
        """
        if self._consumer is not None:
            raise RuntimeError("short-term consumer is already started")
        if not self._opened or self._closing:
            raise RuntimeError("short-term consumer needs an open store that is not closing")
        self._write = write
        self._consumer = asyncio.create_task(self._consume(), name="short-term-consumer")
        self._consumer.add_done_callback(self._consumer_ended)

    def scheduled_tail(self, belong_to: WorkspaceIdentity, topic_id: str) -> int | None:
        """话题待办的末项覆盖到的末轮；没有待办时为 ``None``。正在关闭或消费者已经意外结束时拒绝。"""
        self._reject_if_unavailable()
        queue = self._queues.get((belong_to, topic_id))
        return None if queue is None else queue.tasks[-1].last_position

    def accept(self, tasks: Sequence[ProgressTask]) -> None:
        """把同一话题已经核对过接续的一批任务整批登记到队尾，并唤醒消费者。

        正在关闭、消费者已经意外结束或这个话题已经暂停时整批拒绝，不登记任何一项。检查与登记之间没有
        ``await``。
        """
        self._reject_if_unavailable()
        key = (tasks[0].belong_to, tasks[0].topic_id)
        queue = self._queues.get(key)
        if queue is not None and queue.paused:
            raise ResourceUnavailableError(
                details={
                    "resource": "short_term",
                    "reason": "progress_paused",
                    "topic_id": key[1],
                }
            )
        if queue is None:
            queue = self._queues[key] = _TopicQueue()
        queue.tasks.extend(tasks)
        self._wake.set()

    def reject_if_closing(self) -> None:
        """已经开始关闭时以 ``ResourceUnavailableError``（``shutting_down``）拒绝新的请求。

        关闭结束时库已记为没有打开，调用方须先做这项检查，关闭之后的请求才不会被当成开库失败。已经交给
        存储的读写不受影响，由存储等它们结束再释放连接。
        """
        if self._closing:
            raise ResourceUnavailableError(
                details={"resource": "short_term", "reason": "shutting_down"}
            )

    async def close(self) -> None:
        """拒绝新的接纳、查询与读取，取消消费者并等它退出，丢弃待办，再把关闭交给存储。"""
        self._closing = True
        if self._consumer is not None:
            self._consumer.cancel()
            await asyncio.gather(self._consumer, return_exceptions=True)
            self._consumer = None
        self._queues.clear()
        await self._storage.close()
        self._opened = False

    async def _consume(self) -> None:
        while True:
            key = self._next_runnable()
            if key is not None:
                await self._attempt(key)
                continue
            self._wake.clear()
            due = min(
                (queue.retry_at for queue in self._queues.values() if queue.retry_at is not None),
                default=None,
            )
            if due is None:
                await self._wake.wait()
            else:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._wake.wait(), timeout=max(0.0, due - self._clock()))

    def _next_runnable(self) -> tuple[WorkspaceIdentity, str] | None:
        """轮转顺序中第一个首项此刻可以执行的话题；没有时为 ``None``。"""
        now = self._clock()
        return next((key for key, queue in self._queues.items() if queue.runnable(now)), None)

    async def _attempt(self, key: tuple[WorkspaceIdentity, str]) -> None:
        """尝试写成一个话题的首项一次：写成则移除，失败则安排再试或停止；之后把它排到轮转的最后。"""
        assert self._write is not None
        queue = self._queues[key]
        task = queue.tasks[0]
        try:
            await self._write(task)
        except asyncio.CancelledError as error:
            # 只有关闭取消消费者本身时才退出；消费者没有被取消时，取消来自写作所等待的依赖，
            # 按这一项的意外错误处理，免得一次泄漏的取消停住所有话题。
            consumer = asyncio.current_task()
            assert consumer is not None
            if consumer.cancelling():
                raise
            self._failed(queue, task, "unexpected", retriable=False, error=error)
        except ProgressAttemptError as error:
            self._failed(queue, task, error.stage, retriable=error.retriable, error=error)
        except Exception as error:
            self._failed(queue, task, "unexpected", retriable=False, error=error)
        else:
            queue.tasks.popleft()
            queue.failures = 0
            queue.retry_at = None
        del self._queues[key]
        if queue.tasks:
            self._queues[key] = queue

    def _failed(
        self,
        queue: _TopicQueue,
        task: ProgressTask,
        stage: str,
        *,
        retriable: bool,
        error: BaseException,
    ) -> None:
        """记下首项的一次失败：还能再试时安排下次尝试的时刻，否则停止自动尝试。"""
        queue.failures += 1
        cause = error.__cause__ if isinstance(error, ProgressAttemptError) else error
        error_class = type(cause or error).__name__
        if retriable and queue.failures <= len(RETRY_DELAYS):
            delay = RETRY_DELAYS[queue.failures - 1]
            queue.retry_at = self._clock() + delay
            logger.warning(
                "进展没有写成，稍后再试: reason=progress_write_failed, workspace_id=%s, "
                "topic_id=%s, first_position=%s, last_position=%s, stage=%s, attempts=%s, "
                "retry_in_seconds=%s, error_class=%s",
                task.belong_to.workspace_id,
                task.topic_id,
                task.first_position,
                task.last_position,
                stage,
                queue.failures,
                delay,
                error_class,
            )
            return
        queue.retry_at = None
        logger.warning(
            "进展没有写成，停止自动尝试，这个话题暂停到本次运行结束: "
            "reason=progress_write_stopped, workspace_id=%s, topic_id=%s, first_position=%s, "
            "last_position=%s, stage=%s, attempts=%s, error_class=%s",
            task.belong_to.workspace_id,
            task.topic_id,
            task.first_position,
            task.last_position,
            stage,
            queue.failures,
            error_class,
            exc_info=error if stage == "unexpected" else None,
        )

    def _consumer_ended(self, consumer: asyncio.Task[None]) -> None:
        """消费者结束时调用：不在关闭中却结束了就记下错误；拒绝由 ``_reject_if_unavailable`` 负责。"""
        if self._closing:
            return
        error = None if consumer.cancelled() else consumer.exception()
        logger.error(
            "短期消费者意外结束，本次运行不再写进展，拒绝新的接纳: "
            "reason=short_term_consumer_stopped, error_class=%s",
            type(error).__name__ if error is not None else "CancelledError",
            exc_info=error,
        )

    def _reject_if_unavailable(self) -> None:
        self.reject_if_closing()
        if self._consumer is not None and self._consumer.done():
            raise ResourceUnavailableError(
                details={"resource": "short_term", "reason": "consumer_stopped"}
            )


__all__ = ["RETRY_DELAYS", "ProgressAttemptError", "ShortTermRuntime", "WriteProgressEntry"]
