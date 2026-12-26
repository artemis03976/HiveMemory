"""正式记忆冷读端口。缓存未命中时只有已装配的记忆库才能回答。"""

from __future__ import annotations

from typing import Protocol
from uuid import UUID

from hivememory.core.models import (
    IdentityScope,
    MemoryAtom,
)
from hivememory.core.protocol.models import RetrievalRequest


class CanonicalReadBackend(Protocol):
    """正式记忆的点读、别名读取与检索。

    不可达或路由缺失时抛出 ``ResourceUnavailableError``；存储错误按原结构化
    错误传播；未知与不可见资源同样返回 ``None`` 或不出现在列表中，不泄露资源是否存在。
    """

    async def read(
        self,
        memory_id: UUID,
        *,
        scope: IdentityScope,
    ) -> MemoryAtom | None:
        """Actor-visible 的 UUID 点读。"""
        ...

    async def retrieve_by_aliases(
        self,
        aliases: list[str],
        *,
        scope: IdentityScope,
    ) -> list[MemoryAtom]:
        """按 alias 批量读取实际可读的完整原子。"""
        ...

    async def retrieve(
        self,
        request: RetrievalRequest,
    ) -> list[MemoryAtom]:
        """语义检索，按领域排序返回完整原子列表。"""
        ...


__all__ = ["CanonicalReadBackend"]
