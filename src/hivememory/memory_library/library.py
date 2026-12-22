"""按需装配书库，协调所选 Store 的开闭和健康检查。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from hivememory.memory_library.agent_profiles import AgentProfileStore
from hivememory.memory_library.artifacts.filesystem import FilesystemArtifactStorageAdapter
from hivememory.memory_library.artifacts.store import ArtifactStore
from hivememory.memory_library.mid_term.migration import LegacyMemorySource
from hivememory.memory_library.mid_term.ports import MemoryChangePublisherPort
from hivememory.memory_library.mid_term.qdrant_vector_index import QdrantVectorIndex
from hivememory.memory_library.mid_term.sqlite_record_store import SQLiteMemoryRecordStore
from hivememory.memory_library.mid_term.store import MidTermMemoryStore
from hivememory.memory_library.models import StorageHealthComponent, StorageHealthReport

if TYPE_CHECKING:
    from hivememory.config.patchouli import ArtifactConfig
    from hivememory.infrastructure.storage import QdrantMemoryStore


@dataclass(frozen=True)
class MemoryLibrary:
    """书库只持有所选的 Store。Profile 和 Artifact 按次访问文件，无须常驻连接。"""

    mid_term: MidTermMemoryStore | None = None
    agent_profiles: AgentProfileStore | None = None
    artifact_store: ArtifactStore | None = None

    async def open(self) -> None:
        if self.mid_term is not None:
            await self.mid_term.open()

    async def close(self) -> None:
        if self.mid_term is not None:
            await self.mid_term.close()

    async def check_storage_health(self) -> StorageHealthReport:
        """汇总已装配的检查。Profile 文件错误在读取该文件时报告。"""
        components: list[StorageHealthComponent] = []
        if self.mid_term is not None:
            components.extend(await self.mid_term.check_health())
        if self.artifact_store is not None:
            components.append(await self.artifact_store.check_health())
        elif self.mid_term is not None:
            components.append(
                StorageHealthComponent("artifact", True, required=False, detail="disabled")
            )
        return StorageHealthReport(components=tuple(components))


def build_memory_library(
    *,
    agent_profiles_dir: Path | None = None,
    artifact_config: ArtifactConfig | None = None,
    record_store_path: Path | None = None,
    legacy_archive_dir: Path | None = None,
    qdrant_store: QdrantMemoryStore | None = None,
    change_publisher: MemoryChangePublisherPort | None = None,
) -> MemoryLibrary:
    """只构造选中的存储。提供任一中期依赖时，装配前就要给齐其余依赖。"""
    mid_term = None
    if record_store_path is None:
        if any(arg is not None for arg in (legacy_archive_dir, qdrant_store, change_publisher)):
            raise ValueError("装配中期记忆缺少 record_store_path")
    else:
        if legacy_archive_dir is None:
            raise ValueError("装配中期记忆缺少 legacy_archive_dir")
        if qdrant_store is None:
            raise ValueError("装配中期记忆缺少 qdrant_store")
        if change_publisher is None:
            raise ValueError("装配中期记忆缺少 change_publisher")
        mid_term = MidTermMemoryStore(
            SQLiteMemoryRecordStore(record_store_path),
            QdrantVectorIndex(qdrant_store),
            legacy_source=LegacyMemorySource(qdrant_store, legacy_archive_dir),
            change_publisher=change_publisher,
        )

    artifact_store = None
    if artifact_config is not None and artifact_config.enabled:
        artifact_store = ArtifactStore(
            FilesystemArtifactStorageAdapter(
                root_dir=artifact_config.root_dir,
                max_inline_summary_chars=artifact_config.max_inline_summary_chars,
            )
        )

    return MemoryLibrary(
        mid_term=mid_term,
        agent_profiles=(
            AgentProfileStore(agent_profiles_dir) if agent_profiles_dir is not None else None
        ),
        artifact_store=artifact_store,
    )


__all__ = ["MemoryLibrary", "build_memory_library"]
