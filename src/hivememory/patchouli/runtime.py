"""PatchouliRuntime：Patchouli 的内部装配。"""

from __future__ import annotations

from hivememory.components.bus.async_bus import AsyncSystemBus
from hivememory.memory_library.library import MemoryLibrary


class PatchouliRuntime:
    """构造并持有局部总线与书库；只装配，启停的先后由 PatchouliSystem 决定。

    局部总线目前没有处理者。
    """

    def __init__(self) -> None:
        self.local_bus = AsyncSystemBus()
        self.memory_library = MemoryLibrary()


__all__ = ["PatchouliRuntime"]
