"""话题线程：Patchouli 读写话题时间线的唯一线程。

话题时间线的 Store 与话题状态都是同步的，并且只能在打开它们的线程上使用（SQLite 连接属于这个线程）。
Patchouli 为全部 Workspace 只开一个话题线程：每个 Workspace 在第一次被访问时取得自己的话题状态
（``TopicState``），之后的打开、读取、确认、追加、恢复与关闭都在这个线程上依次执行。一次确认或接收
作为一个完整操作交给线程，不把查询、建题与刷新拆到不同的时刻，所以同一轮的请求总是依次进入。

事件循环只负责交接与等待：

- **有界交接。** 已交给线程、还没结束的操作（等待执行的与执行中的）至多 ``operation_limit`` 个。
  交接时名额已满或线程已经关闭，立即以 ``ResourceUnavailableError`` 拒绝（``resource`` 为
  ``topic_thread``，原因 ``capacity_rejected`` 或 ``shutting_down``），不另设等待名单；操作结束
  才归还名额，调用方先离开也一样。
- **等待与执行分开。** 交出的操作一定执行到底：调用方超时或被取消只结束自己的等待，取消向上传播，
  不取消已交给线程、甚至还没开始执行的操作。操作的异常原样交回仍在等待的调用方。
- **关闭。** 先拒绝新的交接，等全部已交出的操作结束（包括调用方已经离开的），再在线程上关闭各
  Store、释放目录锁，最后退出线程。关闭本身不占用名额。

Workspace 只用作分区键：目录名取完整归属的摘要，目录存在就在第一次访问时打开它的话题库；还没有
建立过话题时没有自己的目录，话题状态按空回答，第一次真正新开时由确认本身随首条建立记录建库。话题根
目录下直接留有旧版本按话题保存的日志时，启动失败，不把它当作空库，也不读取、移动或改写这些文件。
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

from hivememory.core.errors import ResourceUnavailableError, StorageReadError
from hivememory.core.models import WorkspaceIdentity
from hivememory.memory_library.topics import TopicStore
from hivememory.patchouli.topics.state import TopicState

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

# 已交给话题线程、还没结束的操作数的上限。
DEFAULT_OPERATION_LIMIT = 256
# 旧版本在话题根目录下按话题保存的日志的后缀。
_LEGACY_LOG_SUFFIX = ".jsonl"


def workspace_directory_name(workspace: WorkspaceIdentity) -> str:
    """一个 Workspace 的话题目录名：完整归属的摘要，打开时再以首条建立记录核对归属。"""
    identity = "\0".join((workspace.owner_user_id, workspace.workspace_key, workspace.workspace_id))
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]


class TopicThread:
    """Patchouli 的话题线程：按 Workspace 持有话题，交接、等待与关闭的规则见模块说明。"""

    def __init__(
        self,
        root: Path,
        *,
        pool_capacity: int,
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
        self._closed = False

    async def start(self) -> None:
        """开启线程，并检查根目录下有没有旧版本的话题日志；有就失败，线程随之关闭。"""
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="patchouli-topics")
        try:
            await asyncio.wrap_future(self._executor.submit(self._check_legacy_logs))
        except BaseException:
            self._executor.shutdown(wait=True)
            self._executor = None
            self._closed = True
            raise

    async def run(self, workspace: WorkspaceIdentity, operation: Callable[[TopicState], _T]) -> _T:
        """把一个操作交给话题线程并等待它的结果；拒绝、等待与取消的规则见模块说明。"""
        if self._closed or self._executor is None:
            raise ResourceUnavailableError(
                details={"resource": "topic_thread", "reason": "shutting_down"}
            )
        if self._outstanding >= self._operation_limit:
            raise ResourceUnavailableError(
                details={"resource": "topic_thread", "reason": "capacity_rejected"}
            )
        future = asyncio.wrap_future(self._executor.submit(self._execute, workspace, operation))
        self._outstanding += 1
        self._idle.clear()
        future.add_done_callback(self._release)
        # shield 让调用方的取消只结束自己的等待，交出的操作照常执行到底。
        return await asyncio.shield(future)

    async def close(self) -> None:
        """拒绝新的交接，等已交出的操作全部结束，再在线程上关闭各 Store 并退出线程。"""
        self._closed = True
        executor, self._executor = self._executor, None
        if executor is None:
            return
        await self._idle.wait()
        try:
            await asyncio.wrap_future(executor.submit(self._close_all))
        finally:
            executor.shutdown(wait=True)

    def _release(self, future: asyncio.Future[Any]) -> None:
        if not future.cancelled():
            # 调用方已经离开的操作，结果与异常没有人取；在这里标记为已取，避免无人处理的告警。
            future.exception()
        self._outstanding -= 1
        if self._outstanding == 0:
            self._idle.set()

    def _execute(self, workspace: WorkspaceIdentity, operation: Callable[[TopicState], _T]) -> _T:
        state = self._states.get(workspace)
        if state is None:
            state = self._open(workspace)
            self._states[workspace] = state
        return operation(state)

    def _open(self, workspace: WorkspaceIdentity) -> TopicState:
        """一个 Workspace 的话题状态：目录存在就打开它的话题库，否则留给第一次新开时建库。"""
        directory = self._root / workspace_directory_name(workspace)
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


__all__ = [
    "DEFAULT_OPERATION_LIMIT",
    "TopicThread",
    "workspace_directory_name",
]
