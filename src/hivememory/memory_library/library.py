"""MemoryLibrary：装配并持有各个 Store、统一管理它们开闭的书库。"""

from __future__ import annotations

from contextlib import AsyncExitStack
from pathlib import Path

from hivememory.config.patchouli import MemoryLibraryConfig, QdrantConfig
from hivememory.config.shared import EmbeddingConfig
from hivememory.memory_library.agent_profiles.file_storage import FileAgentProfileStorage
from hivememory.memory_library.agent_profiles.store import AgentProfileStore
from hivememory.memory_library.mid_term.store import MidTermMemoryStore
from hivememory.memory_library.short_term.store import ShortTermMemoryStore
from hivememory.memory_library.topics.store import TopicStore


class MemoryLibrary:
    """Patchouli 的书库；构造出来时没有 Store，由装配者按启用的业务逐项添加。

    配置给出每个库的位置，是否添加由调用方决定。添加只在装配期间进行，同一种 Store 只有一个
    实例，重复添加是装配错误。

    图纸按次读写文件，没有需要保持打开的资源。话题库在开馆期间独占它的目录，开馆时完成恢复；
    短期进展库与中期记录库在开馆期间各自持有自己的数据库连接。没有添加的库不接触它的位置。
    开馆失败或被取消之后同样要闭馆，闭馆可以重复调用。
    """

    def __init__(self, config: MemoryLibraryConfig) -> None:
        # 位置配置在构造后仍可修改。按装配时的值核对路径，之后只持有已确定的位置。
        locations = MemoryLibraryConfig.model_validate(config)
        root = Path.cwd()
        self._profiles_dir = root / locations.agent_profiles.root_dir
        self._topics_dir = root / locations.topics.root_dir
        self._short_term_path = root / locations.short_term.db_path
        self._mid_term_path = root / locations.mid_term.db_path
        self._agent_profiles: AgentProfileStore | None = None
        self._topics: TopicStore | None = None
        self._short_term: ShortTermMemoryStore | None = None
        self._mid_term: MidTermMemoryStore | None = None
        self._opened = False

    @property
    def empty(self) -> bool:
        """书库里还没有添加任何库。"""
        return all(
            store is None
            for store in (self._agent_profiles, self._topics, self._short_term, self._mid_term)
        )

    def add_agent_profiles(self) -> AgentProfileStore:
        """添加图纸库，图纸保存在配置给出的目录；这里不访问目录。"""
        if self._agent_profiles is not None or self._opened:
            raise RuntimeError("Agent Profile 库只能在开馆之前添加一次")
        self._agent_profiles = AgentProfileStore(FileAgentProfileStorage(self._profiles_dir))
        return self._agent_profiles

    def add_topics(self) -> TopicStore:
        """添加话题库，话题保存在配置给出的目录；这里不访问目录，开馆之后才能读写。"""
        if self._topics is not None or self._opened:
            raise RuntimeError("话题库只能在开馆之前添加一次")
        self._topics = TopicStore(self._topics_dir)
        return self._topics

    def add_short_term(self) -> ShortTermMemoryStore:
        """添加短期进展库，数据库在配置给出的位置；这里不访问它，开馆之后才能读写。"""
        if self._short_term is not None or self._opened:
            raise RuntimeError("短期进展库只能在开馆之前添加一次")
        self._short_term = ShortTermMemoryStore(self._short_term_path)
        return self._short_term

    def add_mid_term(
        self, *, qdrant: QdrantConfig | None = None, embedding: EmbeddingConfig | None = None
    ) -> MidTermMemoryStore:
        """添加中期记录库，数据库在配置给出的位置；这里不访问它，开馆之后才能读写。

        同时给出 Qdrant 与嵌入配置时装配检索索引；只给一项是装配错误。
        """
        if self._mid_term is not None or self._opened:
            raise RuntimeError("中期记录库只能在开馆之前添加一次")
        if (qdrant is None) != (embedding is None):
            raise ValueError("中期检索索引需要同时给出 Qdrant 与嵌入配置")
        index = None
        if qdrant is not None and embedding is not None:
            # 只在选中时导入索引实现，不装配索引的书库不加载向量检索的依赖。
            from hivememory.memory_library.mid_term.index import QdrantIndex

            index = QdrantIndex(qdrant, embedding)
        self._mid_term = MidTermMemoryStore(self._mid_term_path, index=index)
        return self._mid_term

    async def open(self) -> None:
        """开馆；完成之后存储才可以使用。"""
        self._opened = True
        if self._topics is not None:
            self._topics.open()
        if self._short_term is not None:
            self._short_term.open()
        if self._mid_term is not None:
            await self._mid_term.open()

    async def close(self) -> None:
        """闭馆，按开馆的逆序关闭；某个库关闭出错时仍关闭其余的库，再传出这个错误。

        调用前须先停止接收会使用存储的请求。
        """
        try:
            # 按开馆顺序登记，退出时逆序调用；前一个出错，其余的仍会调用。
            async with AsyncExitStack() as closing:
                if self._topics is not None:
                    closing.callback(self._topics.close)
                if self._short_term is not None:
                    closing.callback(self._short_term.close)
                if self._mid_term is not None:
                    closing.push_async_callback(self._mid_term.close)
        finally:
            self._opened = False


__all__ = ["MemoryLibrary"]
