"""短期运行时：一个实例的短期库的生命周期，以及进行中的写作。

运行时只管理实际资源和进行中的工作：短期库、按 ``(WorkspaceIdentity, topic_id)`` 登记的写作与关闭标记。
它不持有写作者，也不决定能不能写进展；停用、库打不开与没有写作者时由局部路由绑定拒绝。

- **启动。** 把短期库的初始化作为独立任务，以 ``join_shielded`` 等它真正结束才返回或抛出：启动方被取消时，
  工作线程可能还在建立连接，等它结束之后由关闭交给存储释放。库打不开（``StorageOfflineError``）时只记下
  启动错误，``opened`` 保持为假，库文件保留原样，不清空、不改名重建，也不自动重试；启动被取消时照样传出
  取消，不转成库打不开。其余错误照常传出。
- **写作。** 开始之前只检查是否正在关闭（``shutting_down``）、同一归属的同一话题是否已有写作
  （``short_term_busy``），都以 ``ResourceUnavailableError`` 拒绝（``resource`` 为 ``short_term``），不排队、
  不合并、不等待。检查在第一次 ``await`` 之前完成，通过后才创建并登记写作任务；任务结束时（成功、失败或
  取消，包括还没开始就被取消）以完成回调解除登记，调用方拿到结果时登记已经解除。调用方被取消时任务随之
  取消；已经开始的提交由写作自己屏蔽取消，提交结束后才传播。
- **关闭。** 拒绝新的写作，取消在途的写作并等它们退出，再把关闭交给存储。启动没有记下开库成功时也交给
  存储：没有打开时直接返回，打开了就等已经交给线程的读写结束后释放连接。可以重复关闭。
"""

from __future__ import annotations

import asyncio
import functools
import logging
from collections.abc import Callable, Coroutine
from typing import TYPE_CHECKING, Any

from hivememory.components.cancellation import join_shielded
from hivememory.core.errors import ResourceUnavailableError, StorageOfflineError
from hivememory.memory_library.short_term import ShortTermMemoryStore

if TYPE_CHECKING:
    from hivememory.core.models import WorkspaceIdentity
    from hivememory.memory_library.short_term import ShortTermStoragePort

logger = logging.getLogger(__name__)


class ShortTermRuntime:
    """一个实例的短期运行时：短期库、进行中的写作与关闭标记。"""

    def __init__(self, storage: ShortTermStoragePort) -> None:
        self._storage = storage
        self.store = ShortTermMemoryStore(storage)
        self._opened = False
        self._closing = False
        self._writes: dict[tuple[WorkspaceIdentity, str], asyncio.Task[Any]] = {}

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

    async def run[T](
        self,
        belong_to: WorkspaceIdentity,
        topic_id: str,
        make_write: Callable[[], Coroutine[Any, Any, T]],
    ) -> T:
        """在运行时持有的任务中执行一次写作，交回它的结果；不能开始时以 ``ResourceUnavailableError``
        拒绝。``make_write`` 在检查通过之后才调用。"""
        if self._closing:
            raise ResourceUnavailableError(
                details={"resource": "short_term", "reason": "shutting_down"}
            )
        key = (belong_to, topic_id)
        if key in self._writes:
            raise ResourceUnavailableError(
                details={
                    "resource": "short_term",
                    "reason": "short_term_busy",
                    "topic_id": topic_id,
                }
            )
        task: asyncio.Task[T] = asyncio.create_task(make_write())
        self._writes[key] = task
        task.add_done_callback(functools.partial(self._release, key))
        return await task

    async def close(self) -> None:
        """拒绝新的写作，取消在途的写作并等它们退出，再把关闭交给存储。"""
        self._closing = True
        writes = list(self._writes.values())
        for task in writes:
            task.cancel()
        await asyncio.gather(*writes, return_exceptions=True)
        await self._storage.close()
        self._opened = False

    def _release(self, key: tuple[WorkspaceIdentity, str], _task: asyncio.Task[Any]) -> None:
        del self._writes[key]


__all__ = ["ShortTermRuntime"]
