"""短期运行时：一个实例的短期记忆写作的执行与启停。

运行时持有短期库与话题写作者，登记按 ``(WorkspaceIdentity, topic_id)`` 进行中的写作，并管理关闭标记。
一次写作的业务步骤由调用方给出（``ShortTermFamiliar``），运行时只决定它能不能开始、在哪个任务里执行、
关闭时怎样收尾：

- **能不能开始。** 正在关闭时拒绝（``shutting_down``）；短期库没有打开时拒绝
  （``short_term_storage_unavailable``）；没有写作者时拒绝（``short_term_writer_unavailable``）；同一
  归属下的同一话题已有写作时立即拒绝（``short_term_busy``），不排队、不合并、不等待。拒绝都是
  ``ResourceUnavailableError``，``resource`` 为 ``short_term``。不同话题、不同归属下的同名话题可以并行。
- **在哪里执行。** 检查与登记在第一次 ``await`` 之前完成；写作在运行时持有的任务中执行，任务结束时
  （成功、失败或取消，包括还没开始就被取消）以完成回调解除登记，调用方拿到结果时登记已经解除。调用方
  等待这个任务：调用方被取消时任务随之取消，取材与等待模型的写作就此放弃；
  已经开始的提交由写作自己屏蔽取消，提交结束后才传播。
- **启动。** 打开短期库；库打不开（``StorageOfflineError``）时只记下启动错误，本次运行拒绝短期操作，
  实例照常启动。库文件保留原样，不清空、不改名重建，也不自动重试。其余错误照常传出。
- **关闭。** 先拒绝新的写作，取消在途的写作并等它们退出，再关闭短期库。关库等已经交给线程的读写结束，
  所以被取消的写作留在线程中的那次读写仍在可用的连接上完成。
"""

from __future__ import annotations

import asyncio
import functools
import logging
from collections.abc import Callable, Coroutine
from typing import TYPE_CHECKING, Any

from hivememory.core.errors import ResourceUnavailableError, StorageOfflineError
from hivememory.memory_library.short_term import ShortTermMemoryStore

if TYPE_CHECKING:
    from hivememory.core.models import WorkspaceIdentity
    from hivememory.engines.perception.topic_writer import TopicWriter
    from hivememory.memory_library.short_term import ShortTermStoragePort

logger = logging.getLogger(__name__)

# 一次写作的业务步骤：拿到短期库与写作者，交回写作的结果。
type ShortTermWork[T] = Callable[[ShortTermMemoryStore, TopicWriter], Coroutine[Any, Any, T]]


class ShortTermRuntime:
    """一个实例的短期运行时：短期库、写作者、进行中的写作与关闭标记。"""

    def __init__(self, storage: ShortTermStoragePort, *, topic_writer: TopicWriter | None) -> None:
        self._storage = storage
        self._store = ShortTermMemoryStore(storage)
        self._topic_writer = topic_writer
        self._storage_open = False
        self._closing = False
        self._writes: dict[tuple[WorkspaceIdentity, str], asyncio.Task[Any]] = {}

    async def start(self) -> None:
        """打开短期库；打不开时记下启动错误，本次运行拒绝短期操作。"""
        try:
            await self._storage.initialize()
        except StorageOfflineError as error:
            logger.error(
                "短期库打不开，本次运行拒绝短期操作，库文件保持原样: "
                "reason=short_term_storage_unavailable, error_class=%s",
                error.details.get("error_class", type(error).__name__),
                exc_info=error,
            )
            return
        self._storage_open = True

    async def run[T](
        self, belong_to: WorkspaceIdentity, topic_id: str, work: ShortTermWork[T]
    ) -> T:
        """在运行时持有的任务中执行一次写作，交回它的结果；不能开始时以 ``ResourceUnavailableError``
        拒绝。"""
        reason = self._unavailable_reason()
        if reason is not None:
            raise ResourceUnavailableError(details={"resource": "short_term", "reason": reason})
        key = (belong_to, topic_id)
        if key in self._writes:
            raise ResourceUnavailableError(
                details={
                    "resource": "short_term",
                    "reason": "short_term_busy",
                    "topic_id": topic_id,
                }
            )
        assert self._topic_writer is not None  # 没有写作者时上面已经拒绝
        task: asyncio.Task[T] = asyncio.create_task(work(self._store, self._topic_writer))
        self._writes[key] = task
        task.add_done_callback(functools.partial(self._release, key))
        return await task

    async def close(self) -> None:
        """拒绝新的写作，取消在途的写作并等它们退出，再关闭短期库。"""
        self._closing = True
        writes = list(self._writes.values())
        for task in writes:
            task.cancel()
        await asyncio.gather(*writes, return_exceptions=True)
        if self._storage_open:
            await self._storage.close()
            self._storage_open = False

    def _unavailable_reason(self) -> str | None:
        if self._closing:
            return "shutting_down"
        if not self._storage_open:
            return "short_term_storage_unavailable"
        if self._topic_writer is None:
            return "short_term_writer_unavailable"
        return None

    def _release(self, key: tuple[WorkspaceIdentity, str], _task: asyncio.Task[Any]) -> None:
        del self._writes[key]


__all__ = ["ShortTermRuntime"]
