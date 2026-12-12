"""Artifact 附属资产仓库：只追加的持久化存储，与它的 Port。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from hivememory.core.models import WorkspaceIdentity
from hivememory.core.models.artifact import ArtifactRef, ArtifactType, BaseArtifact
from hivememory.memory_library.models import StorageHealthComponent


@dataclass
class ArtifactIntegrityResult:
    artifact_id: str
    ok: bool
    stored_hash: str | None = None
    actual_hash: str | None = None


class ArtifactStoragePort(ABC):
    """
    Artifact 记忆附属资产仓库 Port — append-only 持久化存储。

    实现：
        FilesystemArtifactStorageAdapter
        SQLArtifactStorageAdapter（future）
    """

    @abstractmethod
    async def put(self, artifact: BaseArtifact) -> ArtifactRef: ...

    @abstractmethod
    async def get(
        self,
        belong_to: WorkspaceIdentity,
        ref_or_id: ArtifactRef | str,
    ) -> dict[str, Any]: ...

    @abstractmethod
    async def exists(
        self,
        belong_to: WorkspaceIdentity,
        artifact_id: str,
    ) -> bool: ...

    @abstractmethod
    async def list_by_memory(
        self,
        belong_to: WorkspaceIdentity,
        memory_id: str,
        artifact_type: ArtifactType | None = None,
    ) -> list[ArtifactRef]: ...

    @abstractmethod
    async def verify(
        self,
        belong_to: WorkspaceIdentity,
        ref: ArtifactRef,
    ) -> ArtifactIntegrityResult: ...

    async def check_health(self) -> StorageHealthComponent:
        return StorageHealthComponent(name="artifact", healthy=True, required=False)


class ArtifactStore:
    """Artifact 附属资产仓库。"""

    def __init__(self, port: ArtifactStoragePort) -> None:
        self._port = port

    async def put(self, artifact) -> ArtifactRef:
        return await self._port.put(artifact)

    async def get(self, belong_to: WorkspaceIdentity, ref_or_id) -> dict:
        return await self._port.get(belong_to, ref_or_id)

    async def exists(self, belong_to: WorkspaceIdentity, artifact_id: str) -> bool:
        return await self._port.exists(belong_to, artifact_id)

    async def list_by_memory(
        self,
        belong_to: WorkspaceIdentity,
        memory_id: str,
        artifact_type=None,
    ) -> list:
        return await self._port.list_by_memory(
            belong_to,
            memory_id,
            artifact_type,
        )

    async def verify(self, belong_to: WorkspaceIdentity, ref) -> ArtifactIntegrityResult:
        return await self._port.verify(belong_to, ref)

    async def check_health(self) -> StorageHealthComponent:
        return await self._port.check_health()


__all__ = ["ArtifactIntegrityResult", "ArtifactStore", "ArtifactStoragePort"]
