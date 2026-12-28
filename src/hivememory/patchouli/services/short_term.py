"""ShortTermFamiliar：在局部总线上交付短期进展库的读取。"""

from __future__ import annotations

from hivememory.core.models import WorkspaceIdentity
from hivememory.memory_library.short_term.store import ShortTermMemoryStore


class ShortTermFamiliar:
    """短期进展库在局部总线上的入口；归属核对与没有进展时的回答都沿用库的语义。"""

    def __init__(self, store: ShortTermMemoryStore | None) -> None:
        # 没有装配进展库时为空，这时不挂载这里的任何入口。
        self._store = store

    async def last_positions(
        self, *, belong_to: WorkspaceIdentity, topic_ids: tuple[str, ...]
    ) -> dict[str, int]:
        """各话题的进展已经覆盖到的位置，一次批量读出；还没有进展的话题为 0。"""
        assert self._store is not None
        return self._store.last_positions(belong_to, topic_ids)


__all__ = ["ShortTermFamiliar"]
