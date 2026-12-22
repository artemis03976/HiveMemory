"""话题运行时：Patchouli 话题系统的执行与启停，全部 Workspace 的话题读写都交给它的一个话题线程。

话题时间线的 Store 与话题状态都是同步的，并且只能在打开它们的线程上使用（SQLite 连接属于这个线程）。
运行时为全部 Workspace 只开一个话题线程：每个 Workspace 在第一次被访问时取得自己的话题状态
（``TopicState``），之后的打开、读取、确认、追加、恢复与关闭都在这个线程上依次执行。一次确认或接收
作为一个完整操作交给线程，不把查询、建题与刷新拆到不同的时刻，所以同一轮的请求总是依次进入。

运行时只管让操作执行到底、按次序收尾；一次操作的业务结果（是否发布建题事件、是否开始命名、交回什么）
由调用方给出的处理函数决定。事件循环负责交接、等待与收尾：

- **有界交接。** 已交给线程、还没结束的存储操作（等待执行的与执行中的）至多 ``operation_limit`` 个，
  查询、确认、接收与命名的读写共用这些名额。名额已满、还没启动或正在关闭时立即以
  ``ResourceUnavailableError`` 拒绝（``resource`` 为 ``topic_thread``，原因 ``capacity_rejected`` 或
  ``shutting_down``），不另设等待名单；操作结束才归还名额，调用方先离开也一样。检查、提交与登记在途
  工作之间没有 ``await``，被拒绝的交接不占名额。
- **等待与执行分开。** 交出的操作一定执行到底：调用方超时或被取消只结束自己的等待，取消向上传播，
  不取消已交给线程、甚至还没开始执行的操作。操作的异常原样交回仍在等待的调用方。
- **确认与接收的收尾。** 运行时在自己持有的任务中先等存储结果，再在事件循环上以调用方给出的处理函数
  处理它；调用方离开之后这一步照常完成，没有人取的结果与异常由运行时取走。
- **命名。** 运行时持有话题命名（``TopicNaming``），命名的取材与写回经运行时内部的交接执行，模型调用
  不占用话题线程，也不占名额。

关闭按次序进行：

1. 拒绝新的外部操作（经使魔交来的确认、接收与查询），等已接纳的确认与接收处理完结果，包括调用方已经
   离开的；这时仍会发布建题事件、作出命名判断。
2. 停止开始新的命名，取消并等候在途的命名。还在等模型的命名就此放弃；已经交出的写回照常执行到底。
   这两步期间命名的读写照常接纳，满额时仍拒绝。
3. 等剩余的存储操作结束，在线程上关闭全部话题库、释放目录锁，最后退出线程。关闭本身不占用名额，磁盘
   慢时也等它们写完。

物理上怎样分库由话题库管理决定，运行时不知道目录在哪里。装配方给出打开它的方法，运行时启动时在话题线程
上调用：线上得到按 Workspace 分库的 ``TopicStores``，根目录下留有旧版本的话题日志时启动失败。之后
Workspace 只是话题状态的分区键：一个 Workspace 的话题状态还没有库时，向话题库管理要这个 Workspace 的库，
并把绑定了这个 Workspace 的建库入口交给话题状态，第一次真正新开时由确认本身随首条建立记录建库。列出建过
的库与关闭全部的库也都交给它。
"""

from __future__ import annotations

import asyncio
import functools
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Protocol

from hivememory.core.errors import ResourceUnavailableError
from hivememory.core.models import WorkspaceIdentity
from hivememory.memory_library.topics import TopicStore
from hivememory.patchouli.topics.naming import TopicNaming
from hivememory.patchouli.topics.state import TopicState

if TYPE_CHECKING:
    from hivememory.components.events.publisher import RuntimeEventPublisher
    from hivememory.engines.perception.topic_writer import TopicWriter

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
    """Patchouli 的话题运行时：一个话题线程执行全部话题读写，管理在途工作、命名与启停。

    ``open_stores`` 打开话题库管理，启动时在话题线程上调用一次；每个 Workspace 的话题池容量为
    ``pool_capacity``。交接、等待、收尾与关闭的规则见模块说明。没有 ``topic_writer`` 时不命名。
    """

    def __init__(
        self,
        open_stores: Callable[[], TopicStoreManager],
        *,
        pool_capacity: int,
        topic_writer: TopicWriter | None = None,
        runtime_events: RuntimeEventPublisher | None = None,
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
        # 以下两项只在话题线程上读写。
        self._stores: TopicStoreManager | None = None
        self._states: dict[WorkspaceIdentity, TopicState] = {}
        # 以下只在事件循环上读写。
        self._outstanding = 0
        self._idle = asyncio.Event()
        self._idle.set()
        self._closing = False
        self._finishing: set[asyncio.Task[Any]] = set()
        self._naming = TopicNaming(
            runtime=self, topic_writer=topic_writer, runtime_events=runtime_events
        )

    async def start(self) -> None:
        """开启话题线程，在线程上打开话题库管理；打开失败或等待被取消时，关闭已经打开的库并退出线程。"""
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="patchouli-topics")
        try:
            await asyncio.wrap_future(self._executor.submit(self._load_stores))
        except BaseException:
            # 等待被取消时线程上的打开可能照常完成；关闭排在它后面，不留下没有人关的库。
            self._executor.submit(self._close_all)
            self._executor.shutdown(wait=True)
            self._executor = None
            self._closing = True
            raise

    async def run[T](self, workspace: WorkspaceIdentity, operation: Callable[[TopicState], T]) -> T:
        """把一次查询交给话题线程并等待结果；拒绝、等待与取消的规则见模块说明。"""
        return await asyncio.shield(self._submit_to(workspace, operation, external=True))

    async def list_workspaces(self) -> tuple[WorkspaceIdentity, ...]:
        """已经建过话题库的 Workspace，按目录名排列；检查规则见模块说明，交接规则同 ``run``。"""
        return await asyncio.shield(self._submit(self._list_workspaces, external=True))

    async def run_detached[R, T](
        self,
        workspace: WorkspaceIdentity,
        operation: Callable[[TopicState], R],
        finish: Callable[[R], T],
    ) -> T:
        """交出一次确认或接收，在运行时持有的任务中等它的存储结果，再以 ``finish`` 处理并交回。

        调用方离开只结束自己的等待：存储操作与 ``finish`` 照常完成，正常关闭也等它们。``finish`` 在
        事件循环上执行，只在存储操作成功时调用；存储操作与 ``finish`` 的异常原样交回仍在等待的调用方。
        """
        stored = self._submit_to(workspace, operation, external=True)
        task = asyncio.create_task(_finish(stored, finish))
        self._finishing.add(task)
        task.add_done_callback(self._forget)
        return await asyncio.shield(task)

    async def run_internal[T](
        self, workspace: WorkspaceIdentity, operation: Callable[[TopicState], T]
    ) -> T:
        """运行时内部（命名的取材与写回）的交接：关闭的前两步照常接纳，其余规则同 ``run``。"""
        return await asyncio.shield(self._submit_to(workspace, operation, external=False))

    def start_naming(self, workspace: WorkspaceIdentity, topic_id: str) -> None:
        """一轮实际新增到话题之后调用；是否开始命名由话题命名判断，调用方不等它完成。"""
        self._naming.start_if_needed(workspace, topic_id)

    async def close(self) -> None:
        """按模块说明的三步关闭：收尾已接纳的确认与接收，停止命名，再关闭各话题库并退出线程。"""
        self._closing = True
        await asyncio.gather(*self._finishing, return_exceptions=True)
        await self._naming.close()
        executor, self._executor = self._executor, None
        if executor is None:
            return
        await self._idle.wait()
        try:
            await asyncio.wrap_future(executor.submit(self._close_all))
        finally:
            executor.shutdown(wait=True)

    def _submit_to[T](
        self,
        workspace: WorkspaceIdentity,
        operation: Callable[[TopicState], T],
        *,
        external: bool,
    ) -> asyncio.Future[T]:
        """把一次对这个 Workspace 话题状态的操作交给话题线程。"""
        return self._submit(
            functools.partial(self._execute, workspace, operation), external=external
        )

    def _submit[T](self, call: Callable[[], T], *, external: bool) -> asyncio.Future[T]:
        """检查运行状态与名额，交给话题线程并登记在途；三步之间没有 ``await``。"""
        if self._executor is None or (external and self._closing):
            raise ResourceUnavailableError(
                details={"resource": "topic_thread", "reason": "shutting_down"}
            )
        if self._outstanding >= self._operation_limit:
            raise ResourceUnavailableError(
                details={"resource": "topic_thread", "reason": "capacity_rejected"}
            )
        future = asyncio.wrap_future(self._executor.submit(call))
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

    def _execute[T](self, workspace: WorkspaceIdentity, operation: Callable[[TopicState], T]) -> T:
        stores = self._stores
        assert stores is not None
        state = self._states.get(workspace)
        # 还没有库的状态没有待交付登记，话题池也是空的，换掉它不丢东西；每次都向话题库管理要库，首次建库
        # 失败留下的目录也由它按已有目录打开。打开失败时保留原来的状态，下一次访问再要。
        if state is None or state.store is None:
            state = TopicState(
                stores.open(workspace),
                capacity=self._pool_capacity,
                create_store=functools.partial(stores.create, workspace),
            )
            self._states[workspace] = state
        return operation(state)

    def _list_workspaces(self) -> tuple[WorkspaceIdentity, ...]:
        stores = self._stores
        assert stores is not None
        return stores.list_workspaces()

    def _close_all(self) -> None:
        stores, self._stores = self._stores, None
        self._states = {}
        if stores is not None:
            stores.close()


async def _finish[R, T](stored: asyncio.Future[R], finish: Callable[[R], T]) -> T:
    # shield：这个任务即使被取消，交出的存储操作也照常执行到底。
    return finish(await asyncio.shield(stored))


__all__ = ["DEFAULT_OPERATION_LIMIT", "TopicRuntime", "TopicStoreManager"]
