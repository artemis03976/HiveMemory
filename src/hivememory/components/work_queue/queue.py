"""进程内由消费者主动领取的类型化工作队列。"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections import OrderedDict, deque
from collections.abc import AsyncIterator, Callable, Hashable
from contextlib import asynccontextmanager


class WorkQueueCapacityError(RuntimeError):
    """整批提交超出剩余容量，这一批都没有接纳。"""


class WorkQueueClosedError(RuntimeError):
    """队列已经关闭，不再接纳提交。"""


class Work[T]:
    """一项已接纳的工作及其调度状态，只在一次领取范围内交给消费者。

    消费者读取 ``item`` 与 ``attempt``（第几次领取，从 1 开始），交还前可以选择延迟重试或暂停这个键；
    什么都不选即正常交还，这一项随即移除。队列不据此判断业务是否成功。
    """

    def __init__(self, item: T, clock: Callable[[], float]) -> None:
        self.item = item
        self.attempt = 0
        self._clock = clock
        self._taken = False
        self._held = False
        self._retry_at: float | None = None

    def retry_after(self, seconds: float) -> None:
        """交还后保留这一项，从现在起至少 ``seconds`` 秒后才能再次领取；同键后项继续等它。"""
        self._retry_at = self._clock() + seconds

    def hold(self) -> None:
        """交还后暂停这个键：这一项留在队首直到被撤下或队列关闭，同键后项不再可取，其他键照常轮转。"""
        self._held = True
        self._retry_at = None


class WorkQueue[T]:
    """按键保序、异键轮转的进程内工作队列，消费者主动领取。

    同一键的各项按提交顺序逐项交付：首项交还之前，后项不可取；不同键互不等待，按最近一次交还的先后
    轮流交付。队列只决定哪一项现在可取，不注册处理者、不创建执行任务、不保存执行结果。业务成败、
    失败后重试还是暂停，都由消费者在交还前决定。

    容量与等空都按尚未移除的项计，已领取、延迟与暂停的项都占位。只在同一事件循环内使用：提交、撤下、
    交还与关闭都是同步的，检查、登记与唤醒之间不让出事件循环。
    """

    def __init__(
        self,
        *,
        capacity: int | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._capacity = capacity
        self._clock = clock
        # 每个键一列，只保存非空的列；遍历顺序就是轮转顺序。
        self._groups: OrderedDict[Hashable, deque[Work[T]]] = OrderedDict()
        self._count = 0
        self._closed = False
        self._wake = asyncio.Event()
        self._empty = asyncio.Event()
        self._empty.set()

    def submit(self, item: T, *, key: Hashable | None = None) -> None:
        """提交一项。不给键时自成一列，与其他提交互不等待。"""
        self.submit_many((item,), key=object() if key is None else key)

    def submit_many(self, items: tuple[T, ...], *, key: Hashable) -> None:
        """整批排到这个键的队尾，要么全部接纳，要么一项也不接纳。

        已关闭时以 ``WorkQueueClosedError``、超出剩余容量时以 ``WorkQueueCapacityError`` 拒绝。
        这个键已有在途的项时照样追加，是否独占由调用方先用 ``has_pending`` 决定。
        """
        if not items:
            # 空列会让这个键永远在途，又没有首项可取。
            raise ValueError("work batch must not be empty")
        if self._closed:
            raise WorkQueueClosedError("Work queue is closed")
        if self._capacity is not None and self._count + len(items) > self._capacity:
            raise WorkQueueCapacityError(
                f"Work queue capacity {self._capacity} cannot take {len(items)} more items"
            )
        self._groups.setdefault(key, deque()).extend(Work(item, self._clock) for item in items)
        self._count += len(items)
        self._empty.clear()
        self._wake.set()

    def has_pending(self, key: Hashable) -> bool:
        """这个键还有没移除的项，包括已领取、延迟与暂停的项。"""
        return key in self._groups

    def peek_last(self, key: Hashable) -> T | None:
        """这个键最后提交、还没移除的一项，可能正被领取、延迟或暂停；这个键没有项时为 ``None``。

        只读，不改变任何项的状态。
        """
        group = self._groups.get(key)
        return group[-1].item if group else None

    @asynccontextmanager
    async def take(self) -> AsyncIterator[Work[T] | None]:
        """领取一项可执行的工作，在范围内交给消费者；队列关闭时给出 ``None``。

        没有可取的项时等待新提交、交还、撤下或最近一次重试到期。离开范围即交还：没有选择延迟或暂停
        就移除这一项。异常逃出范围时按暂停处理，后项不会越过它，异常照常传出。已关闭时交还的项一律移除。
        """
        claimed = await self._claim()
        if claimed is None:
            yield None
            return
        key, work = claimed
        try:
            yield work
        except BaseException:
            # 没有正常交还：不知道这一项是否已经生效，保留队首并暂停这个键。
            work.hold()
            raise
        finally:
            work._taken = False
            if self._closed or (not work._held and work._retry_at is None):
                self._remove(key, work)
            if key in self._groups:
                self._groups.move_to_end(key)
            self._wake.set()

    def withdraw(self, item: T) -> bool:
        """撤下首个与 ``item`` 相等且未领取的项，包括延迟与暂停的项，返回是否撤下。

        撤下即移除并让出容量，之后不会再交付。已领取的项撤不下，仍由消费者交还；返回 ``False`` 只说明
        没有撤下，不说明工作是否完成。按值逐项查找，调用方要撤的项需能与其他项区分。
        """
        for key, group in self._groups.items():
            for work in group:
                if not work._taken and work.item == item:
                    self._remove(key, work)
                    # 移除之后立即返回，不再继续遍历。撤下的可能是首项，同键后项也许已经可取。
                    self._wake.set()
                    return True
        return False

    async def join(self) -> None:
        """等到队内没有未移除的项。

        不停止接纳，暂停的项在关闭之前一直占位；关闭之后仍等已领取的项交还。取消等待不影响队内工作。
        """
        await self._empty.wait()

    def close(self) -> None:
        """拒绝新提交、停止领取，丢弃全部未领取的项（包括延迟与暂停的项），唤醒空等的领取者。

        已领取的项仍由消费者交还，交还时直接移除，不再延迟或暂停。重复调用没有额外效果。
        """
        self._closed = True
        for key, group in tuple(self._groups.items()):
            for work in tuple(group):
                if not work._taken:
                    self._remove(key, work)
        self._wake.set()

    async def _claim(self) -> tuple[Hashable, Work[T]] | None:
        while not self._closed:
            now, due = self._clock(), None
            for key, group in self._groups.items():
                head = group[0]
                if head._taken or head._held:
                    continue
                if head._retry_at is not None and head._retry_at > now:
                    due = head._retry_at if due is None else min(due, head._retry_at)
                    continue
                head._taken = True
                head._retry_at = None
                head.attempt += 1
                return key, head
            # 扫描与清除信号之间没有让出事件循环，不会漏掉这期间的提交或交还。
            self._wake.clear()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), None if due is None else due - now)
        return None

    def _remove(self, key: Hashable, work: Work[T]) -> None:
        group = self._groups[key]
        group.remove(work)  # Work 不定义相等，按对象身份移除。
        if not group:
            del self._groups[key]
        self._count -= 1
        if self._count == 0:
            self._empty.set()


__all__ = ["Work", "WorkQueue", "WorkQueueCapacityError", "WorkQueueClosedError"]
