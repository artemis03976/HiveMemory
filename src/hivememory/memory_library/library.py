"""
MemoryLibrary — 记忆存储协调层（书库）

按需装配各个 Store，交给使用方共享，并统一开馆与闭馆。没有装配的存储不访问。短期记忆由 Patchouli 运行时
单独装配。
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from pathlib import Path

from hivememory.memory_library.agent_profiles import AgentProfileStore
from hivememory.memory_library.models import StorageHealthReport
from hivememory.memory_library.topics import FileTopicStorage, TopicStore

logger = logging.getLogger(__name__)

# 在话题库所属的线程上执行一个同步操作，等它完成；操作的异常原样传出。
type TopicThreadExecutor = Callable[[Callable[[], None]], Awaitable[None]]


class MemoryLibrary:
    """持有已装配的 Store，统一管理开闭与健康检查；构造不访问磁盘。

    话题库只能在同一个线程上打开、读写与关闭。这个线程由使用话题库的一方持有，书库不建立线程，开闭时借调用方
    给出的 ``on_topic_thread`` 在那里执行；没有装配话题库时不需要它。
    """

    def __init__(
        self,
        *,
        agent_profiles: AgentProfileStore | None = None,
        topics: TopicStore | None = None,
    ) -> None:
        self.agent_profiles = agent_profiles
        self.topics = topics
        # 在打开之前置位，失败或等待被取消时也不撤回：话题库可能已经取得需要关闭的资源。
        self._topics_opened = False
        logger.info("MemoryLibrary 初始化完成")

    async def open(self, *, on_topic_thread: TopicThreadExecutor | None = None) -> None:
        """打开话题库。文件式 Profile 在实际读写时访问目录，开馆无须预读。

        失败或等待被取消之后仍须调用 ``close``：线程上的打开可能照常完成。
        """
        if self.topics is None:
            return
        assert on_topic_thread is not None
        self._topics_opened = True
        await on_topic_thread(self.topics.open)

    async def close(self, *, on_topic_thread: TopicThreadExecutor | None = None) -> None:
        """关闭话题库；没有开过馆或已经闭馆时直接返回。文件式 Profile 没有常驻连接需要释放。"""
        if self.topics is None or not self._topics_opened:
            return
        assert on_topic_thread is not None
        self._topics_opened = False
        await on_topic_thread(self.topics.close)

    async def check_storage_health(self) -> StorageHealthReport:
        return StorageHealthReport(components=())


def build_memory_library(
    *, agent_profiles_dir: Path | None = None, topic_dir: Path | None = None
) -> MemoryLibrary:
    """按给出的目录装配文件式存储；省略的一项不装配。"""
    profiles = AgentProfileStore(agent_profiles_dir) if agent_profiles_dir is not None else None
    topics = TopicStore(FileTopicStorage(topic_dir)) if topic_dir is not None else None
    return MemoryLibrary(agent_profiles=profiles, topics=topics)


__all__ = ["MemoryLibrary", "TopicThreadExecutor", "build_memory_library"]
