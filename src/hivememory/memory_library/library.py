"""
MemoryLibrary — 记忆存储协调层（书库）

按需装配各个 Store，交给使用方共享，并统一开馆与闭馆。没有装配的存储不访问。
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from pathlib import Path

from hivememory.core.errors import StorageOfflineError
from hivememory.memory_library.agent_profiles import AgentProfileStore
from hivememory.memory_library.models import StorageHealthReport
from hivememory.memory_library.short_term import ShortTermMemoryStore, SQLiteShortTermStorage
from hivememory.memory_library.topics import FileTopicStorage, TopicStore

logger = logging.getLogger(__name__)

# 在话题库所属的线程上执行一个同步操作，等它完成；操作的异常原样传出。
type TopicThreadExecutor = Callable[[Callable[[], None]], Awaitable[None]]


class MemoryLibrary:
    """持有已装配的 Store，统一管理开闭与健康检查；构造不访问磁盘。

    话题库只能在同一个线程上打开、读写与关闭。这个线程由使用话题库的一方持有，书库不建立线程，开闭时借调用方
    给出的 ``on_topic_thread`` 在那里执行；没有装配话题库时不需要它。短期库自己安排读写与开闭的先后，不使用
    这个线程；它是否已经打开以 ``short_term.opened`` 为准。
    """

    def __init__(
        self,
        *,
        agent_profiles: AgentProfileStore | None = None,
        topics: TopicStore | None = None,
        short_term: ShortTermMemoryStore | None = None,
    ) -> None:
        self.agent_profiles = agent_profiles
        self.topics = topics
        self.short_term = short_term
        # 在打开之前置位，失败或等待被取消时也不撤回：话题库可能已经取得需要关闭的资源。
        self._topics_opened = False
        logger.info("MemoryLibrary 初始化完成")

    async def open(self, *, on_topic_thread: TopicThreadExecutor | None = None) -> None:
        """先打开话题库，成功后再打开短期库。文件式 Profile 在实际读写时访问目录，开馆无须预读。

        短期库打不开（``StorageOfflineError``）时只记下错误，库文件保留原样，不清空、不改名重建，也不自动
        重试，其余存储照常可用；其他错误照常传出。失败或等待被取消之后仍须调用 ``close``：已经开始的打开
        可能照常完成。
        """
        if self.topics is not None:
            assert on_topic_thread is not None
            self._topics_opened = True
            await on_topic_thread(self.topics.open)
        if self.short_term is not None:
            try:
                await self.short_term.open()
            except StorageOfflineError as error:
                logger.error(
                    "短期库打不开，本次运行没有短期记忆，库文件保持原样: "
                    "reason=short_term_storage_unavailable, error_class=%s",
                    error.details.get("error_class", type(error).__name__),
                    exc_info=error,
                )

    async def close(self, *, on_topic_thread: TopicThreadExecutor | None = None) -> None:
        """先关闭短期库，等它在途的读写结束，再关闭话题库；没有打开的部分直接略过，可以重复调用。

        短期库关闭出错时照样关闭话题库，再传出短期库的错误。文件式 Profile 没有常驻连接需要释放。
        """
        try:
            if self.short_term is not None:
                await self.short_term.close()
        except BaseException:
            # 传出的是短期库的错误，话题库又出错时只能在这里留下记录。
            try:
                await self._close_topics(on_topic_thread)
            except Exception as error:
                logger.error(
                    "短期库关闭出错之后，话题库的关闭也出错: "
                    "reason=topic_store_close_failed, error_class=%s",
                    type(error).__name__,
                    exc_info=error,
                )
            raise
        await self._close_topics(on_topic_thread)

    async def _close_topics(self, on_topic_thread: TopicThreadExecutor | None) -> None:
        if self.topics is None or not self._topics_opened:
            return
        assert on_topic_thread is not None
        self._topics_opened = False
        await on_topic_thread(self.topics.close)

    async def check_storage_health(self) -> StorageHealthReport:
        return StorageHealthReport(components=())


def build_memory_library(
    *,
    agent_profiles_dir: Path | None = None,
    topic_dir: Path | None = None,
    short_term_path: Path | None = None,
) -> MemoryLibrary:
    """按给出的路径装配：Profile 与话题用文件式存储，短期库用一个 SQLite 文件；省略的一项不装配。"""
    profiles = AgentProfileStore(agent_profiles_dir) if agent_profiles_dir is not None else None
    topics = TopicStore(FileTopicStorage(topic_dir)) if topic_dir is not None else None
    short_term = (
        ShortTermMemoryStore(SQLiteShortTermStorage(short_term_path))
        if short_term_path is not None
        else None
    )
    return MemoryLibrary(agent_profiles=profiles, topics=topics, short_term=short_term)


__all__ = ["MemoryLibrary", "TopicThreadExecutor", "build_memory_library"]
