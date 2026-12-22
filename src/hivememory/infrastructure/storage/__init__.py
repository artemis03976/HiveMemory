"""存储基础设施。只使用 SQLite 时无需加载向量检索依赖。"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from hivememory.infrastructure.storage.vector_store import QdrantMemoryStore

__all__ = ["QdrantMemoryStore"]


def __getattr__(name: str) -> Any:
    if name == "QdrantMemoryStore":
        from hivememory.infrastructure.storage.vector_store import QdrantMemoryStore

        return QdrantMemoryStore
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
