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
3. 等剩余的存储操作结束，在线程上逐库关闭话题库、释放目录锁，最后退出线程。关闭本身不占用名额，磁盘
   慢时也等它们写完。

Workspace 只用作分区键：目录名取完整归属的摘要，目录存在就在第一次访问时打开它的话题库；还没有建立过
话题时没有自己的目录，话题状态按空回答，第一次真正新开时由确认本身随首条建立记录建库。首次建库失败而
留下目录时，下一次访问按已有目录打开：首条建立记录已经写成就接着用，没有写成就以存储错误报告，不再尝试
建库，也不覆盖这个目录。话题根目录下直接留有旧版本按话题保存的日志时，启动失败，不把它当作空库，也不
读取、移动或改写这些文件。

列出已经建过话题库的 Workspace 时，每次都在话题线程上重新检查根目录，不缓存结果：已经打开的库由它的
话题状态回答，其余目录不打开索引，只读首条建立记录取得归属，并核对目录名正是这个归属的摘要。任何一个
目录核对不了时整次失败，不交出缺了它的清单；已经知道归属的库仍可单独访问。
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import logging
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hivememory.core.errors import (
    ResourceUnavailableError,
    StorageReadError,
    WorkspaceMismatchError,
)
from hivememory.core.models import WorkspaceIdentity
from hivememory.memory_library.topics import TopicStore
from hivememory.memory_library.topics.store import RECORDS_FILE
from hivememory.patchouli.topics.naming import TopicNaming
from hivememory.patchouli.topics.state import TopicState

if TYPE_CHECKING:
    from hivememory.components.events.publisher import RuntimeEventPublisher
    from hivememory.engines.perception.topic_writer import TopicWriter

logger = logging.getLogger(__name__)

# 已交给话题线程、还没结束的存储操作数的上限。
DEFAULT_OPERATION_LIMIT = 256
# 旧版本在话题根目录下按话题保存的日志的后缀。
_LEGACY_LOG_SUFFIX = ".jsonl"
_DIRECTORY_NAME = re.compile(r"[0-9a-f]{32}")


def workspace_directory_name(workspace: WorkspaceIdentity) -> str:
    """一个 Workspace 的话题目录名：完整归属的摘要，打开时再以首条建立记录核对归属。"""
    identity = "\0".join((workspace.owner_user_id, workspace.workspace_key, workspace.workspace_id))
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]


def _is_library_directory(path: Path) -> bool:
    """根目录下的话题库目录：名字形如归属摘要，或者其中有原始记录，被改过名的库也不漏掉。"""
    return path.is_dir() and (
        _DIRECTORY_NAME.fullmatch(path.name) is not None or (path / RECORDS_FILE).is_file()
    )


def _verified_workspace(directory: Path) -> WorkspaceIdentity:
    """还没打开的库：从首条建立记录读出归属，并核对目录名正是它的摘要；目录名只用来定位。"""
    try:
        workspace = TopicStore.read_workspace(directory)
        if workspace_directory_name(workspace) != directory.name:
            raise WorkspaceMismatchError(
                details={"resource": "topic_store", "reason": "directory_name_mismatch"}
            )
    except (StorageReadError, WorkspaceMismatchError, ResourceUnavailableError) as error:
        logger.warning(
            "话题库目录核对不了归属，本次枚举失败: reason=topic_directory_unverified, "
            "directory=%s, error_class=%s",
            directory.name,
            type(error).__name__,
        )
        raise
    return workspace


class TopicRuntime:
    """Patchouli 的话题运行时：一个话题线程执行全部话题读写，管理在途工作、命名与启停。

    交接、等待、收尾与关闭的规则见模块说明。没有 ``topic_writer`` 时不命名。
    """

    def __init__(
        self,
        root: Path,
        *,
        pool_capacity: int,
        topic_writer: TopicWriter | None = None,
        runtime_events: RuntimeEventPublisher | None = None,
        operation_limit: int = DEFAULT_OPERATION_LIMIT,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if operation_limit < 1:
            raise ValueError("operation_limit must be >= 1")
        self._root = root
        self._pool_capacity = pool_capacity
        self._operation_limit = operation_limit
        self._clock = clock
        self._executor: ThreadPoolExecutor | None = None
        # 只在话题线程上读写。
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
        """开启话题线程，并检查根目录下有没有旧版本的话题日志；有就失败，线程随之关闭。"""
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="patchouli-topics")
        try:
            await asyncio.wrap_future(self._executor.submit(self._check_legacy_logs))
        except BaseException:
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

    def _execute[T](self, workspace: WorkspaceIdentity, operation: Callable[[TopicState], T]) -> T:
        directory = self._root / workspace_directory_name(workspace)
        state = self._states.get(workspace)
        # 还没有库的状态在首次建库失败、留下目录之后就过时了，改按已有目录打开。这样的状态没有待交付
        # 登记，话题池也是空的，替换它不丢东西；打开失败时保留它，下一次访问再打开。
        if state is None or (state.store is None and directory.exists()):
            state = self._open(workspace, directory)
            self._states[workspace] = state
        return operation(state)

    def _open(self, workspace: WorkspaceIdentity, directory: Path) -> TopicState:
        """一个 Workspace 的话题状态：目录存在就打开它的话题库，否则留给第一次新开时建库。"""
        store = None
        if directory.exists():
            # 目录残缺或归属不符时 open 明确失败，不覆盖原目录，下次访问再试。
            store = TopicStore.open(directory, workspace, clock=self._clock)

        def create_store(topic_id: str, initial_request: str) -> TopicStore:
            return TopicStore.initialize(
                directory,
                workspace,
                topic_id=topic_id,
                initial_request=initial_request,
                clock=self._clock,
            )

        return TopicState(store, capacity=self._pool_capacity, create_store=create_store)

    def _list_workspaces(self) -> tuple[WorkspaceIdentity, ...]:
        if not self._root.is_dir():
            return ()
        opened = {
            workspace_directory_name(workspace): workspace
            for workspace, state in self._states.items()
            if state.store is not None
        }
        workspaces = []
        for directory in sorted(self._root.iterdir()):
            if not _is_library_directory(directory):
                continue
            workspace = opened.get(directory.name)
            if workspace is None:
                workspace = _verified_workspace(directory)
            workspaces.append(workspace)
        return tuple(workspaces)

    def _check_legacy_logs(self) -> None:
        if not self._root.is_dir():
            return
        legacy = [
            path.name
            for path in self._root.iterdir()
            if path.is_file() and path.suffix == _LEGACY_LOG_SUFFIX
        ]
        if legacy:
            logger.error(
                "话题根目录下留有旧版本的话题日志，拒绝按空库启动: "
                "reason=legacy_topic_logs, directory=%s, files=%d",
                self._root,
                len(legacy),
            )
            raise StorageReadError(
                details={
                    "stage": "open",
                    "reason": "legacy_topic_logs",
                    "directory": str(self._root),
                }
            )

    def _close_all(self) -> None:
        states, self._states = self._states, {}
        for state in states.values():
            try:
                state.close()
            except Exception:
                logger.warning("关闭话题库失败", exc_info=True)


async def _finish[R, T](stored: asyncio.Future[R], finish: Callable[[R], T]) -> T:
    # shield：这个任务即使被取消，交出的存储操作也照常执行到底。
    return finish(await asyncio.shield(stored))


__all__ = [
    "DEFAULT_OPERATION_LIMIT",
    "TopicRuntime",
    "workspace_directory_name",
]
