"""短期运行时：一个实例的短期库的生命周期，按话题排队的进展任务，以及依次写成它们的唯一消费者。

运行时只管理实际资源和进行中的工作：短期库、每个话题的待办与关闭标记。它不持有写作者、话题总线或
提示词，不构造任务，也不核对任务能否接续：接续由写作使魔在交给 ``accept`` 之前核对，写成一项由写作
使魔完成，它经 ``serve`` 交来写成一项的方法。停用、库打不开与没有写作者时由局部路由绑定拒绝。

- **启动。** 把短期库的初始化作为独立任务，以 ``join_shielded`` 等它真正结束才返回或抛出：启动方被取消时，
  工作线程可能还在建立连接，等它结束之后由关闭交给存储释放。库打不开（``StorageOfflineError``）时只记下
  启动错误，``opened`` 保持为假，库文件保留原样，不清空、不改名重建，也不自动重试；启动被取消时照样传出
  取消，不转成库打不开。其余错误照常传出。
- **待办。** 每个有待办的话题（按 ``(WorkspaceIdentity, topic_id)`` 区分）一列冻结的任务，按接纳的先后
  排列，并记着首项失败的次数。首项是下一条要写的进展，末项给出已经安排到的位置；一列写空就移除这个
  话题，已安排位置改由短期库的末条给出。待办只在内存中，关闭时丢弃。
- **接纳。** 查询队尾与整批登记之前都先检查是否正在关闭（``shutting_down``）；登记时这个话题的首项已经
  失败、暂停接纳时整批拒绝（``progress_paused``），都以 ``ResourceUnavailableError`` 报告（``resource``
  为 ``short_term``）。检查、整批登记与唤醒消费者之间没有 ``await``，取消只会落在登记之前，不会只登记
  半批；登记之后调用方离开也不撤回。
- **消费者。** 一个实例一个，一次执行一项。各话题按就绪的先后轮转：取一个可以执行的话题的首项尝试一次，
  然后把这个话题排到最后，新工作因此不必等另一个话题的积压全部写完。确认写成才移除首项，队尾转回库中
  末条时已安排位置不会倒退。没有可以执行的首项时等待唤醒，新任务与关闭都会唤醒它。
- **失败。** 写成一项失败时首项留在原位、失败次数加一，这个话题停止执行与接纳，后项不越过它，其他话题
  照常；停到本次运行结束，重启后由感知按短期库末条重新找回缺口。
- **关闭。** 拒绝新的接纳与查询，取消消费者（已经开始的提交由写作使魔屏蔽取消，提交结束后才传播），丢弃
  待办，再把关闭交给存储。启动没有记下开库成功时也交给存储：没有打开时直接返回，打开了就等已经交给线程
  的读写结束后释放连接。可以重复关闭。
"""

from __future__ import annotations

import asyncio
import logging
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


@dataclass
class _TopicQueue:
    """一个话题的待办：按接纳先后排列的任务，与首项已经失败的次数。"""

    tasks: deque[ProgressTask] = field(default_factory=deque)
    failures: int = 0

    @property
    def paused(self) -> bool:
        return self.failures > 0


class ShortTermRuntime:
    """一个实例的短期运行时：短期库、按话题排队的任务、唯一的消费者与关闭标记。"""

    def __init__(self, storage: ShortTermStoragePort) -> None:
        self._storage = storage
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
        """以 ``write`` 写成每一项，启动唯一的消费者；在运行中的事件循环里、开库成功之后调用一次。"""
        self._write = write
        self._consumer = asyncio.create_task(self._consume(), name="short-term-consumer")

    def scheduled_tail(self, belong_to: WorkspaceIdentity, topic_id: str) -> int | None:
        """话题待办的末项覆盖到的末轮；没有待办时为 ``None``。正在关闭时以 ``shutting_down`` 拒绝。"""
        self._reject_if_closing()
        queue = self._queues.get((belong_to, topic_id))
        return None if queue is None else queue.tasks[-1].last_position

    def accept(self, tasks: Sequence[ProgressTask]) -> None:
        """把同一话题已经核对过接续的一批任务整批登记到队尾，并唤醒消费者。

        正在关闭或这个话题已经暂停时整批拒绝，不登记任何一项。检查与登记之间没有 ``await``。
        """
        self._reject_if_closing()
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

    async def close(self) -> None:
        """拒绝新的接纳与查询，取消消费者并等它退出，丢弃待办，再把关闭交给存储。"""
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
            if key is None:
                self._wake.clear()
                await self._wake.wait()
                continue
            await self._attempt(key)

    def _next_runnable(self) -> tuple[WorkspaceIdentity, str] | None:
        """轮转顺序中第一个首项可以执行的话题；都暂停或没有待办时为 ``None``。"""
        return next((key for key, queue in self._queues.items() if not queue.paused), None)

    async def _attempt(self, key: tuple[WorkspaceIdentity, str]) -> None:
        """尝试写成一个话题的首项：写成则移除，失败则暂停这个话题；之后把它排到轮转的最后。"""
        assert self._write is not None
        queue = self._queues[key]
        task = queue.tasks[0]
        try:
            await self._write(task)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            queue.failures += 1
            logger.warning(
                "进展没有写成，暂停这个话题到本次运行结束: reason=progress_write_failed, "
                "workspace_id=%s, topic_id=%s, first_position=%s, last_position=%s, "
                "attempts=%s, error_class=%s",
                key[0].workspace_id,
                key[1],
                task.first_position,
                task.last_position,
                queue.failures,
                type(error).__name__,
                exc_info=error,
            )
        else:
            queue.tasks.popleft()
            queue.failures = 0
        del self._queues[key]
        if queue.tasks:
            self._queues[key] = queue

    def _reject_if_closing(self) -> None:
        if self._closing:
            raise ResourceUnavailableError(
                details={"resource": "short_term", "reason": "shutting_down"}
            )


__all__ = ["ShortTermRuntime", "WriteProgressEntry"]
