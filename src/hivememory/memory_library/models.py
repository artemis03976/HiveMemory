"""MemoryLibrary 各存储共用的读模型。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StorageHealthComponent:
    name: str
    healthy: bool
    required: bool = True
    detail: str | None = None


@dataclass(frozen=True)
class StorageHealthReport:
    components: tuple[StorageHealthComponent, ...]

    @property
    def healthy(self) -> bool:
        return all(component.healthy for component in self.components if component.required)


__all__ = [
    "StorageHealthComponent",
    "StorageHealthReport",
]
