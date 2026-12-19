"""短期运行时：一个实例的短期库的生命周期、按话题冻结的进展任务，以及依次写成它们的消费者。

运行时只管理实际资源和进行中的工作，不持有写作者，也不决定能不能写进展：停用、库打不开与没有写作者时
由局部路由绑定拒绝。划出范围与写成一项都由写作使魔完成：使魔经 ``serve`` 交来写成一项的方法，经
``accept`` 交来一次划分的结果。

- **启动。** 把短期库的初始化作为独立任务，以 ``join_shielded`` 等它真正结束才返回或抛出：启动方被取消时，
  工作线程可能还在建立连接，等它结束之后由关闭交给存储释放。库打不开（``StorageOfflineError``）时只记下
  启动错误，``opened`` 保持为假，库文件保留原样，不清空、不改名重建，也不自动重试；启动被取消时照样传出
  取消，不转成库打不开。其余错误照常传出。
- **待办。** 每个有待办的话题一列冻结的任务，按接纳的先后；还记着首项已经失败的次数与下次可以尝试的
  时刻。首项是下一条要写的进展，末项给出已安排到的位置，短期库的末条给出已写成的位置；序列清空就移除
  这个话题。待办只在内存中，关闭时丢弃。
- **接纳。** 同一归属的同一话题的接纳经按键串行门依次进行，消费者写作不占用这道门。划分前后各检查一次：
  正在关闭（``shutting_down``）或话题的首项在等明确重试（``progress_retry_required``）时，以
  ``ResourceUnavailableError`` 拒绝（``resource`` 为 ``short_term``）。划分从已安排的末项之后开始，没有待办时
  由使魔从短期库的末条之后开始；划分期间末项已经写成、序列随之清空时，重读短期库核对起点，接不上时以
  ``TopicConflictError``（``progress_not_contiguous``）拒绝。最后一次检查与整批入队之间不等待；划分失败或在
  入队之前被取消，这次一项都不接纳；入队之后调用方离开也不撤回。
- **消费者。** 一个实例至多一个。每次在可以执行的首项中选最早接纳的一项，用使魔的方法写成它，确认写成
  才移除首项并清零失败次数。没有可以执行的首项时等最近一次重试到期，新任务、明确重试与关闭都会提前唤醒
  它；既没有可执行项也没有到期时刻时退出，检查与退出之间不等待，之后有新任务或明确重试时再启动一个。
- **失败。** 一次尝试失败时首项留在原位，同题的后项都不越过它，其他话题照常。可以再试的失败第一次之后
  等 30 秒、第二次之后等 5 分钟，第三次失败后停止自动尝试；不可再试的失败与未预期的程序错误直接停止。
  停止自动尝试的首项等调用方明确重试（``retry_failed``），它只重置次数与等待时间，不直接调用模型。延迟按
  单调时钟计。
- **关闭。** 拒绝新的接纳，取消进行中的接纳与消费者（已经开始的提交由使魔屏蔽取消，提交与核对结束后才
  传播），丢弃待办，再把关闭交给存储。启动没有记下开库成功时也交给存储：没有打开时直接返回，打开了就等
  已经交给线程的读写结束后释放连接。可以重复关闭。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from collections.abc import Awaitable, Callable, Coroutine, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from hivememory.components.cancellation import join_shielded
from hivememory.components.serial_gate import KeyedSerialGate
from hivememory.core.errors import (
    DomainError,
    ResourceUnavailableError,
    StorageOfflineError,
    TopicConflictError,
)
from hivememory.memory_library.short_term import ShortTermMemoryStore

if TYPE_CHECKING:
    from hivememory.core.models import WorkspaceIdentity
    from hivememory.memory_library.short_term import ShortTermStoragePort

logger = logging.getLogger(__name__)

# 可以再试的失败之后等多久再试（秒）：第 k 次失败之后等第 k 项，用完之后停止自动尝试。
RETRY_DELAYS_SECONDS = (30.0, 300.0)

type _Key = tuple[WorkspaceIdentity, str]


@dataclass(frozen=True)
class ProgressTask:
    """冻结的一项：把一个归属下一个话题的第 ``first_position``～``last_position`` 轮写成一条进展。"""

    belong_to: WorkspaceIdentity
    topic_id: str
    first_position: int
    last_position: int


class ProgressAttemptError(Exception):
    """写一项的一次尝试失败：``stage`` 是失败的环节，``retriable`` 表示同一项稍后可以再试；原始错误在
    cause 链中。"""

    def __init__(self, stage: str, *, retriable: bool) -> None:
        super().__init__(stage)
        self.stage = stage
        self.retriable = retriable


@dataclass
class _Pending:
    """一个话题的待办：带接纳序号的任务，首项已经失败的次数，以及下次可以尝试的单调时刻。"""

    tasks: deque[tuple[int, ProgressTask]] = field(default_factory=deque)
    failures: int = 0
    retry_at: float | None = None

    @property
    def awaits_explicit_retry(self) -> bool:
        """首项已经失败并且没有下次尝试的时刻：停止了自动尝试，等明确重试。"""
        return self.failures > 0 and self.retry_at is None


class ShortTermRuntime:
    """一个实例的短期运行时：短期库、按话题冻结的进展任务、唯一的消费者与关闭标记。"""

    def __init__(
        self,
        storage: ShortTermStoragePort,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._storage = storage
        self.store = ShortTermMemoryStore(storage)
        self._clock = clock
        self._sleep = sleep
        self._opened = False
        self._closing = False
        self._gate: KeyedSerialGate[_Key] = KeyedSerialGate()
        self._pending: dict[_Key, _Pending] = {}
        self._accepted = 0
        self._admissions: set[asyncio.Task[Any]] = set()
        self._write_task: Callable[[ProgressTask], Awaitable[None]] | None = None
        self._consumer: asyncio.Task[None] | None = None
        self._wake = asyncio.Event()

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

    def serve(self, write_task: Callable[[ProgressTask], Awaitable[None]]) -> None:
        """此后由 ``write_task`` 写成排队的任务；写作使魔在绑定局部路由时交来，之前不会有任务。

        ``write_task`` 确认写成才正常返回；失败时以 ``ProgressAttemptError`` 说明环节与能否再试。
        """
        self._write_task = write_task

    async def accept(
        self,
        belong_to: WorkspaceIdentity,
        topic_id: str,
        plan: Callable[[int | None], Awaitable[Sequence[tuple[int, int]]]],
    ) -> tuple[tuple[int, int], ...]:
        """为话题接纳一次划分的结果，交回本次入队的整轮闭区间。

        ``plan`` 收到已安排到的末轮，没有待办时收到 None，这时由它从短期库的末条之后划分；它交回接着划出
        的范围，按位置排列。
        """
        key = (belong_to, topic_id)
        return await self._admit(lambda: self._accept(key, plan))

    async def retry_failed(
        self, belong_to: WorkspaceIdentity, topic_id: str
    ) -> tuple[tuple[int, int], ...]:
        """唤醒停止了自动尝试的首项，交回它的范围；没有这样的首项（包括正在执行或等待到期）时交回
        空元组，不重置次数，也不提前执行。"""
        key = (belong_to, topic_id)
        return await self._admit(lambda: self._retry(key))

    async def close(self) -> None:
        """拒绝新的接纳，取消进行中的接纳与消费者，丢弃待办，再把关闭交给存储。"""
        self._closing = True
        running = list(self._admissions)
        if self._consumer is not None:
            running.append(self._consumer)
        for task in running:
            task.cancel()
        await asyncio.gather(*running, return_exceptions=True)
        self._pending.clear()
        await self._storage.close()
        self._opened = False

    # ---------------------------------------------------------------- 接纳

    async def _admit[T](self, make_admission: Callable[[], Coroutine[Any, Any, T]]) -> T:
        """在运行时持有的任务中做一次接纳：关闭时取消它，调用方被取消时它也随之取消。"""
        if self._closing:
            raise _shutting_down()
        task = asyncio.create_task(make_admission())
        self._admissions.add(task)
        task.add_done_callback(self._admissions.discard)
        return await task

    async def _accept(
        self,
        key: _Key,
        plan: Callable[[int | None], Awaitable[Sequence[tuple[int, int]]]],
    ) -> tuple[tuple[int, int], ...]:
        async with self._gate.hold(key):
            self._check_admission(key)
            pending = self._pending.get(key)
            scheduled = pending.tasks[-1][1] if pending is not None else None
            ranges = tuple(await plan(None if scheduled is None else scheduled.last_position))
            if scheduled is not None and key not in self._pending:
                # 划分期间末项已经写成、序列随之清空：起点改由短期库确认。
                entries = await self.store.list_entries(*key)
                recorded_until = entries[-1].last_position if entries else 0
                if recorded_until != scheduled.last_position:
                    raise TopicConflictError(
                        details={
                            "reason": "progress_not_contiguous",
                            "topic_id": key[1],
                            "recorded_until": recorded_until,
                        }
                    )
            self._check_admission(key)
            if not ranges:
                return ()
            pending = self._pending.setdefault(key, _Pending())
            for first, last in ranges:
                self._accepted += 1
                pending.tasks.append((self._accepted, ProgressTask(*key, first, last)))
            self._wake_consumer()
            return ranges

    async def _retry(self, key: _Key) -> tuple[tuple[int, int], ...]:
        async with self._gate.hold(key):
            if self._closing:
                raise _shutting_down()
            pending = self._pending.get(key)
            if pending is None or not pending.awaits_explicit_retry:
                return ()
            pending.failures = 0
            self._wake_consumer()
            head = pending.tasks[0][1]
            return ((head.first_position, head.last_position),)

    def _check_admission(self, key: _Key) -> None:
        if self._closing:
            raise _shutting_down()
        pending = self._pending.get(key)
        if pending is not None and pending.awaits_explicit_retry:
            raise ResourceUnavailableError(
                details={
                    "resource": "short_term",
                    "reason": "progress_retry_required",
                    "topic_id": key[1],
                }
            )

    # ---------------------------------------------------------------- 消费者

    def _wake_consumer(self) -> None:
        self._wake.set()
        if self._consumer is None and self._write_task is not None:
            self._consumer = asyncio.create_task(self._consume())

    async def _consume(self) -> None:
        """依次写成可以执行的首项，直到既没有可执行项也没有到期时刻。"""
        try:
            while True:
                self._wake.clear()
                key = self._next_writable()
                if key is not None:
                    await self._write_head(key)
                    continue
                retry_at = min(
                    (p.retry_at for p in self._pending.values() if p.retry_at is not None),
                    default=None,
                )
                if retry_at is None:
                    return
                await self._wait(retry_at - self._clock())
        finally:
            self._consumer = None

    def _next_writable(self) -> _Key | None:
        """可以执行的首项中最早接纳的那一项所在的话题。"""
        now = self._clock()
        ready = [
            (pending.tasks[0][0], key)
            for key, pending in self._pending.items()
            if pending.failures == 0 or (pending.retry_at is not None and pending.retry_at <= now)
        ]
        if not ready:
            return None
        return min(ready, key=lambda item: item[0])[1]

    async def _wait(self, delay: float) -> None:
        """等到被唤醒，或 ``delay`` 秒之后。"""
        woken = asyncio.ensure_future(self._wake.wait())
        timer = asyncio.ensure_future(self._sleep(max(0.0, delay)))
        try:
            await asyncio.wait((woken, timer), return_when=asyncio.FIRST_COMPLETED)
        finally:
            woken.cancel()
            timer.cancel()
            await asyncio.gather(woken, timer, return_exceptions=True)

    async def _write_head(self, key: _Key) -> None:
        """尝试写成话题的首项：写成就移除它，失败就按能否再试安排下次尝试或停止自动尝试。"""
        pending = self._pending[key]
        task = pending.tasks[0][1]
        assert self._write_task is not None
        try:
            await self._write_task(task)
        except ProgressAttemptError as error:
            self._record_failure(pending, task, error)
            return
        except Exception as error:
            pending.failures += 1
            pending.retry_at = None
            logger.error(
                "写一条进展时出现未预期的错误，停止这个话题的自动尝试: "
                "reason=progress_write_unexpected_error, workspace_id=%s, topic_id=%s, "
                "first_position=%s, last_position=%s",
                task.belong_to.workspace_id,
                task.topic_id,
                task.first_position,
                task.last_position,
                exc_info=error,
            )
            return
        pending.tasks.popleft()
        pending.failures = 0
        pending.retry_at = None
        if not pending.tasks:
            del self._pending[key]

    def _record_failure(
        self, pending: _Pending, task: ProgressTask, error: ProgressAttemptError
    ) -> None:
        pending.failures += 1
        retry_in = (
            RETRY_DELAYS_SECONDS[pending.failures - 1]
            if error.retriable and pending.failures <= len(RETRY_DELAYS_SECONDS)
            else None
        )
        pending.retry_at = None if retry_in is None else self._clock() + retry_in
        cause = error.__cause__
        log = logger.warning if retry_in is not None else logger.error
        log(
            "写一条进展失败，首项留在原位: reason=progress_write_failed, workspace_id=%s, "
            "topic_id=%s, first_position=%s, last_position=%s, stage=%s, error_class=%s, "
            "error_reason=%s, attempts=%s, retry_in_seconds=%s",
            task.belong_to.workspace_id,
            task.topic_id,
            task.first_position,
            task.last_position,
            error.stage,
            type(cause).__name__,
            cause.details.get("reason") if isinstance(cause, DomainError) else None,
            pending.failures,
            retry_in,
        )


def _shutting_down() -> ResourceUnavailableError:
    return ResourceUnavailableError(details={"resource": "short_term", "reason": "shutting_down"})


__all__ = ["RETRY_DELAYS_SECONDS", "ProgressAttemptError", "ProgressTask", "ShortTermRuntime"]
