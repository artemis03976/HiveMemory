"""
MemoryLibrary — 记忆存储协调层（书库）

书库负责存储装配、开馆与闭馆、健康汇总。引擎与服务直接使用各自需要的 Store。
话题时间线和短期记忆由 Patchouli 运行时单独装配。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from hivememory.memory_library.agent_profiles import AgentProfileStore
from hivememory.memory_library.artifacts.store import ArtifactStore
from hivememory.memory_library.mid_term.migration import migrate_legacy_memories
from hivememory.memory_library.mid_term.ports import MemoryChangePublisherPort
from hivememory.memory_library.mid_term.qdrant_vector_index import QdrantVectorIndex
from hivememory.memory_library.mid_term.sqlite_record_store import SQLiteMemoryRecordStore
from hivememory.memory_library.mid_term.store import MidTermMemoryStore
from hivememory.memory_library.models import StorageHealthComponent, StorageHealthReport

if TYPE_CHECKING:
    from hivememory.infrastructure.storage import QdrantMemoryStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LibraryStorage:
    """书库开馆与闭馆时要操作的底层存储，由 :func:`build_memory_library` 装配。

    向量索引所在的 Qdrant、中期记忆的记录系统与它的派生索引；旧版本冷归档的位置只在第一次
    开馆时读一次。
    """

    qdrant_store: QdrantMemoryStore
    record_store: SQLiteMemoryRecordStore
    vector_index: QdrantVectorIndex
    legacy_archive_dir: Path


class MemoryLibrary:
    """
    记忆书库。

    图书馆隐喻:
        mid_term    — 主书库（记录系统为真相，向量索引供检索；低活跃记忆在库中休眠）
        agent_profiles — 人偶图纸柜（每个 Agent Profile 一个文件，不是记忆）

    由 :func:`build_memory_library` 装配时带有开闭馆需要的底层存储。
    直接传入现成的 Store 时，由调用方管理其开闭。
    """

    def __init__(
        self,
        mid_term: MidTermMemoryStore,
        agent_profiles: AgentProfileStore,
        artifact_store: ArtifactStore | None = None,
        *,
        storage: LibraryStorage | None = None,
    ) -> None:
        self.mid_term = mid_term
        self.agent_profiles = agent_profiles
        self.artifact_store = artifact_store
        self._storage = storage
        logger.info("MemoryLibrary 初始化完成")

    # ========== 开馆与闭馆 ==========

    async def open(self) -> None:
        """开馆：准备好各层存储；只做与记忆条数无关的工作，一次性存量迁移除外。

        先等 Qdrant 就绪：连不上时开馆失败，不会把“连不上”当成“没有存量数据”。然后打开
        记录系统、迁入旧存储的记忆（只在第一次），最后检查向量索引是否与当前嵌入模型一致。
        迁移必须在检查模型之前：第一次开馆时还没有登记模型，先检查会把存量向量所在的集合
        当成别的模型建的而删掉重建。全量对账由中期存储另行执行。
        """
        storage = self._require_storage()
        await storage.qdrant_store.ensure_ready()
        await storage.record_store.initialize()
        await migrate_legacy_memories(
            storage.record_store,
            storage.qdrant_store,
            storage.vector_index,
            storage.legacy_archive_dir,
        )
        await self.mid_term.prepare_index()

    async def close(self) -> None:
        """闭馆：合并 WAL 并关闭记录系统；在不再有写入之后调用。"""
        await self._require_storage().record_store.close()

    def _require_storage(self) -> LibraryStorage:
        if self._storage is None:
            raise RuntimeError("书库不是经 build_memory_library 装配的，不能开馆或闭馆")
        return self._storage

    async def check_storage_health(self) -> StorageHealthReport:
        """返回完整记忆存储系统的健康报告。"""
        components = list(await self.mid_term.check_health())
        if self.artifact_store is None:
            components.append(
                StorageHealthComponent(
                    name="artifact",
                    healthy=True,
                    required=False,
                    detail="disabled",
                )
            )
        else:
            components.append(await self.artifact_store.check_health())
        return StorageHealthReport(components=tuple(components))


def build_memory_library(
    *,
    record_store_path: Path,
    legacy_archive_dir: Path,
    agent_profiles_dir: Path,
    artifact_store: ArtifactStore | None,
    qdrant_store: QdrantMemoryStore,
    change_publisher: MemoryChangePublisherPort,
) -> MemoryLibrary:
    """装配书库：中期记录系统与派生向量索引、Artifact 仓库与 Agent Profile。

    记录系统的数据库与向量索引在 :meth:`MemoryLibrary.open` 时才打开。Qdrant 存储由调用方
    持有并传入：它的嵌入服务同时由调用方管理加载与卸载。
    """
    record_store = SQLiteMemoryRecordStore(record_store_path)
    vector_index = QdrantVectorIndex(qdrant_store)
    return MemoryLibrary(
        mid_term=MidTermMemoryStore(record_store, vector_index, change_publisher=change_publisher),
        agent_profiles=AgentProfileStore(agent_profiles_dir),
        artifact_store=artifact_store,
        storage=LibraryStorage(
            qdrant_store=qdrant_store,
            record_store=record_store,
            vector_index=vector_index,
            legacy_archive_dir=legacy_archive_dir,
        ),
    )


__all__ = ["LibraryStorage", "MemoryLibrary", "build_memory_library"]
