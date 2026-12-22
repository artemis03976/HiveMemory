"""话题运行时：Patchouli 话题系统的有序执行、运行状态与启停，全部 Workspace 的话题读写都在一个话题线程上。

话题时间线的 Store 是同步的，并且只能在打开它的线程上使用（SQLite 连接属于这个线程）。运行时为全部
Workspace 只开一个话题线程，使魔把一次确认、接收或查询写成一个绑定了 Workspace 与输入的同步操作交来，在
这个线程上一次执行到底。同一轮的请求因此总是依次进入，查询归属、建题、访问话题池与追加之间不会插入另一次
操作。

运行时不解释操作做什么：什么算一次访问、是否发布建题事件、是否开始命名都由使魔决定。它保管操作需要的东西
（``stores`` 到 ``visit_topic``），只在操作之中使用，操作只交回结果：

- **话题库管理。** 物理上怎样分库由它决定，运行时不知道目录在哪里。装配方给出打开它的方法，启动时在话题
  线程上调用：线上得到按 Workspace 分库的 ``TopicStores``，根目录下留有旧版本的话题日志时启动失败。
- **待写回登记。** 已经确认归属、尚未写成的轮次，按 Workspace 与交互标识记着它的话题。不落盘，进程退出即
  丢失；话题换出池外不影响它。
- **话题池。** 每个 Workspace 近期的注意范围，只有话题标识，按访问先后排列，最久未访问的在前，超出容量时
  移出最前的一个。换出只缩小近期候选的范围，不删除话题。每次访问之后写进话题库的近期话题表，第一次用到时
  从那里读回，只留仍然存在的话题；读不到或写不进只告警，池从空开始或保持内存中的样子。

事件循环负责交接、等待与收尾：

- **有界交接。** 已交给线程、还没结束的存储操作（等待执行的与执行中的）至多 ``operation_limit`` 个，
  查询、确认、接收与命名的读写共用这些名额。名额已满、还没启动或正在关闭时立即以
  ``ResourceUnavailableError`` 拒绝（``resource`` 为 ``topic_thread``，原因 ``capacity_rejected`` 或
  ``shutting_down``），不另设等待名单；操作结束才归还名额，调用方先离开也一样。检查、提交与登记在途
  工作之间没有 ``await``，被拒绝的交接不占名额。
- **等待与执行分开。** 交出的操作一定执行到底：调用方超时或被取消只结束自己的等待，取消向上传播，
  不取消已交给线程、甚至还没开始执行的操作。操作的异常原样交回仍在等待的调用方。
- **确认与接收的收尾。** 运行时在自己持有的任务中先等存储结果，再在事件循环上以使魔给出的处理函数
  处理它；调用方离开之后这一步照常完成，没有人取的结果与异常由运行时取走。
- **命名。** 命名做什么由使魔给出，运行时持有它的任务，同一话题同时至多一个。命名的取材与写回经
  ``run_internal`` 交接，模型调用不占用话题线程，也不占名额。

关闭按次序进行：

1. 拒绝新的外部操作（经使魔交来的确认、接收与查询），等已接纳的确认与接收处理完结果，包括调用方已经
   离开的；这时仍会发布建题事件、作出命名判断。
2. 取消并等候在途的命名，此后不会再有新的命名。还在等模型的命名就此放弃；已经交出的写回照常执行到底。
   这两步期间命名的读写照常接纳，满额时仍拒绝。
3. 等剩余的存储操作结束，在线程上关闭全部话题库、释放目录锁，最后退出线程。关闭本身不占用名额，磁盘
   慢时也等它们写完。
"""

from __future__ import annotations

import asyncio
import logging
from collections import OrderedDict
from collections.abc import Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol

from hivememory.core.errors import ResourceUnavailableError, StorageReadError, StorageWriteError
from hivememory.core.models import WorkspaceIdentity
from hivememory.memory_library.topics import TopicStore

logger = logging.getLogger(__name__)

# 已交给话题线程、还没结束的存储操作数的上限。
DEFAULT_OPERATION_LIMIT = 256


class TopicStoreManager(Protocol):
    """话题库管理：按完整的 Workspace 交出话题库，线上是 ``TopicStores``。只在话题线程上使用。"""

    def open(self, workspace: WorkspaceIdentity) -> TopicStore | None:
        """这个 Workspace 的话题库；还没有建立过话题时为空，什么也不建。"""

    def create(
        self, workspace: WorkspaceIdentity, topic_id: str, initial_request: str
    ) -> TopicStore:
        """为还没有库的 Workspace 建库，以这个话题为首条建立记录。"""

    def list_workspaces(self) -> tuple[WorkspaceIdentity, ...]:
        """建过话题库的 Workspace。"""

    def close(self) -> None:
        """关闭全部已经打开的话题库，释放目录。"""


class TopicRuntime:
    """Patchouli 的话题运行时：一个话题线程执行全部话题读写，保管运行状态，管理在途工作、命名与启停。

    ``open_stores`` 打开话题库管理，启动时在话题线程上调用一次；每个 Workspace 的话题池容量为
    ``pool_capacity``。各部分的规则见模块说明。
    """

    def __init__(
        self,
        open_stores: Callable[[], TopicStoreManager],
        *,
        pool_capacity: int,
        operation_limit: int = DEFAULT_OPERATION_LIMIT,
    ) -> None:
        if pool_capacity < 1:
            raise ValueError("topic pool capacity must be >= 1")
        if operation_limit < 1:
            raise ValueError("operation_limit must be >= 1")
        self._open_stores = open_stores
        self._pool_capacity = pool_capacity
        self._operation_limit = operation_limit
        self._executor: ThreadPoolExecutor | None = None
        # 以下三项只在话题线程上读写。
        self._stores: TopicStoreManager | None = None
        # 待写回登记：Workspace 与交互标识 -> 话题标识。
        self._pending: dict[tuple[WorkspaceIdentity, str], str] = {}
        # 话题池只用键表达成员与访问先后，队首最久未访问。
        self._pools: dict[WorkspaceIdentity, OrderedDict[str, None]] = {}
        # 以下只在事件循环上读写。
        self._outstanding = 0
        self._idle = asyncio.Event()
        self._idle.set()
        self._closing = False
        self._finishing: set[asyncio.Task[Any]] = set()
        self._naming: dict[tuple[WorkspaceIdentity, str], asyncio.Task[None]] = {}

    # ========== 启停 ==========

    async def start(self) -> None:
        """开启话题线程，在线程上打开话题库管理；打开失败或等待被取消时，关闭已经打开的库并退出线程。"""
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="patchouli-topics")
        try:
            await asyncio.wrap_future(self._executor.submit(self._load_stores))
        except BaseException:
            # 等待被取消时线程上的打开可能照常完成；关闭排在它后面，不留下没有人关的库。
            self._executor.submit(self._close_stores)
            self._executor.shutdown(wait=True)
            self._executor = None
            self._closing = True
            raise

    async def close(self) -> None:
        """按模块说明的三步关闭：收尾已接纳的确认与接收，停止命名，再关闭各话题库并退出线程。"""
        self._closing = True
        await asyncio.gather(*self._finishing, return_exceptions=True)
        # 命名只由确认与接收的收尾发起，它们都已结束，这里取到的就是最后一批。
        naming = list(self._naming.values())
        for task in naming:
            task.cancel()
        await asyncio.gather(*naming, return_exceptions=True)
        executor, self._executor = self._executor, None
        if executor is None:
            return
        await self._idle.wait()
        try:
            await asyncio.wrap_future(executor.submit(self._close_stores))
        finally:
            executor.shutdown(wait=True)

    # ========== 交接 ==========

    async def run[T](self, operation: Callable[[], T]) -> T:
        """把一次查询交给话题线程并等待结果；拒绝、等待与取消的规则见模块说明。"""
        return await asyncio.shield(self._submit(operation, external=True))

    async def run_detached[R, T](self, operation: Callable[[], R], finish: Callable[[R], T]) -> T:
        """交出一次确认或接收，在运行时持有的任务中等它的存储结果，再以 ``finish`` 处理并交回。

        调用方离开只结束自己的等待：存储操作与 ``finish`` 照常完成，正常关闭也等它们。``finish`` 在
        事件循环上执行，只在存储操作成功时调用；存储操作与 ``finish`` 的异常原样交回仍在等待的调用方。
        """
        stored = self._submit(operation, external=True)
        task = asyncio.create_task(_finish(stored, finish))
        self._finishing.add(task)
        task.add_done_callback(self._forget)
        return await asyncio.shield(task)

    async def run_internal[T](self, operation: Callable[[], T]) -> T:
        """命名的取材与写回的交接：关闭的前两步照常接纳，其余规则同 ``run``。"""
        return await asyncio.shield(self._submit(operation, external=False))

    def start_naming(
        self,
        workspace: WorkspaceIdentity,
        topic_id: str,
        name_topic: Callable[[WorkspaceIdentity, str], Coroutine[Any, Any, None]],
    ) -> None:
        """开始为一个话题命名并持有这个任务，不等它完成；同一话题已有一次在做时不再开始。

        只在 ``run_detached`` 的 ``finish`` 中调用：关闭先等它们全部结束，再停止命名。
        """
        key = (workspace, topic_id)
        if key in self._naming:
            return
        task = asyncio.create_task(name_topic(workspace, topic_id), name=f"topic_naming:{topic_id}")
        self._naming[key] = task
        task.add_done_callback(lambda _done: self._naming.pop(key, None))

    # ========== 操作在话题线程上使用的状态 ==========

    @property
    def stores(self) -> TopicStoreManager:
        """话题库管理；打开与关闭由运行时负责。"""
        assert self._stores is not None
        return self._stores

    def pending_topic(self, workspace: WorkspaceIdentity, interaction_id: str) -> str | None:
        """一轮登记着的话题；没有登记时为空，它可能还没确认，也可能已经写成。"""
        return self._pending.get((workspace, interaction_id))

    def add_pending(self, workspace: WorkspaceIdentity, interaction_id: str, topic_id: str) -> None:
        """登记一轮已经确认、还没写成的归属。"""
        self._pending[workspace, interaction_id] = topic_id

    def remove_pending(self, workspace: WorkspaceIdentity, interaction_id: str) -> None:
        """一轮确认写成之后移除登记，此后由时间线回答；没有登记时不做什么。"""
        self._pending.pop((workspace, interaction_id), None)

    def recent_topic_ids(self, workspace: WorkspaceIdentity) -> tuple[str, ...]:
        """话题池中的话题，从最久未访问到最近访问；不算访问。"""
        return tuple(self._pool(workspace))

    def visit_topic(self, workspace: WorkspaceIdentity, topic_id: str) -> None:
        """访问一个已经存在的话题：移到或加入话题池的末尾，超出容量时移出最久未访问的一个。"""
        pool = self._pool(workspace)
        pool[topic_id] = None
        pool.move_to_end(topic_id)
        if len(pool) > self._pool_capacity:
            pool.popitem(last=False)
        store = self.stores.open(workspace)
        # 话题已经存在，它的库就一定已经建立。
        assert store is not None
        try:
            store.save_recent_topic_ids(list(pool))
        except (StorageReadError, StorageWriteError) as error:
            # 近期话题表只帮重启后接着用，写不进不改变这次访问。
            logger.warning(
                "话题池没有写进近期话题表: reason=topic_pool_save_failed, error_class=%s",
                type(error).__name__,
            )

    # ========== 内部 ==========

    def _submit[T](self, operation: Callable[[], T], *, external: bool) -> asyncio.Future[T]:
        """检查运行状态与名额，交给话题线程并登记在途；三步之间没有 ``await``。"""
        if self._executor is None or (external and self._closing):
            raise ResourceUnavailableError(
                details={"resource": "topic_thread", "reason": "shutting_down"}
            )
        if self._outstanding >= self._operation_limit:
            raise ResourceUnavailableError(
                details={"resource": "topic_thread", "reason": "capacity_rejected"}
            )
        future = asyncio.wrap_future(self._executor.submit(operation))
        self._outstanding += 1
        self._idle.clear()
        future.add_done_callback(self._release)
        return future

    def _release(self, future: asyncio.Future[Any]) -> None:
        if not future.cancelled():
            # 调用方已经离开的操作，结果与异常没有人取；在这里标记为已取，避免无人处理的告警。
            future.exception()
        self._outstanding -= 1
        if self._outstanding == 0:
            self._idle.set()

    def _forget(self, task: asyncio.Task[Any]) -> None:
        self._finishing.discard(task)
        if not task.cancelled():
            # 调用方已经离开时，异常不再有人取走；在这里取走，免得事件循环报告“从未取走的异常”。
            task.exception()

    def _load_stores(self) -> None:
        self._stores = self._open_stores()

    def _close_stores(self) -> None:
        stores, self._stores = self._stores, None
        if stores is not None:
            stores.close()

    def _pool(self, workspace: WorkspaceIdentity) -> OrderedDict[str, None]:
        pool = self._pools.get(workspace)
        if pool is None:
            pool = OrderedDict((topic_id, None) for topic_id in self._restore_pool(workspace))
            self._pools[workspace] = pool
        return pool

    def _restore_pool(self, workspace: WorkspaceIdentity) -> list[str]:
        """读回近期话题表，只留仍然存在的话题，至多池容量个；读不到或还没有库时从空池开始。

        库本身打不开时照常失败，不当作空池：下一次用到时再读。
        """
        store = self.stores.open(workspace)
        if store is None:
            return []
        try:
            saved = store.recent_topic_ids()
            existing = [topic_id for topic_id in saved if store.get_topic(topic_id)]
        except StorageReadError as error:
            logger.warning(
                "近期话题表读不回，话题池从空开始: reason=topic_pool_restore_failed, "
                "error_class=%s",
                type(error).__name__,
            )
            return []
        return list(dict.fromkeys(existing))[-self._pool_capacity :]


async def _finish[R, T](stored: asyncio.Future[R], finish: Callable[[R], T]) -> T:
    # shield：这个任务即使被取消，交出的存储操作也照常执行到底。
    return finish(await asyncio.shield(stored))


__all__ = ["DEFAULT_OPERATION_LIMIT", "TopicRuntime", "TopicStoreManager"]
