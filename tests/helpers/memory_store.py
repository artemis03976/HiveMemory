"""中期记忆存储的测试装配：真实的 SQLite 记录系统加内存中的向量索引替身。

记录系统是真相所在的被测边界，一律使用真实实现（数据库文件放在测试的临时目录）；向量索引
是外部服务，用 :class:`InMemoryVectorIndex` 替身。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Distance, VectorParams

from hivememory.core.memory_access import memory_belongs_to_workspace
from hivememory.core.models import (
    ActorIdentity,
    MemoryAtom,
    WorkspaceIdentity,
    WorkspaceMemoryKey,
)
from hivememory.core.models.query import QueryFilters
from hivememory.infrastructure.storage import QdrantMemoryStore
from hivememory.memory_library import (
    IndexSignature,
    MidTermMemoryStore,
    QdrantVectorIndex,
    SQLiteMemoryRecordStore,
    StorageHealthComponent,
    VectorIndexPort,
)
from hivememory.memory_library.mid_term.ports import MemoryChangePublisherPort


class InMemoryVectorIndex(VectorIndexPort):
    """向量索引的内存替身。

    签名按替身自己的规则从原子算出：向量输入取标题、摘要、标签与类型，投影取读取策略、置信度
    与来源。``points`` 是每个点当前的投影视图；``vectorized`` 是点上向量所对应的那一版原子，
    只在写向量时更新。检索不模拟向量相似度：``search_matches`` 把查询文本映射到要命中的 alias（按给出的
    顺序，分数 1.0）；没有登记的查询命中 Workspace 内全部点。预过滤只按归属执行，读取策略由
    被测的 MidTermMemoryStore 以真实谓词复核。``fail_with`` 设定后，所有读写都抛出它，
    模拟索引离线。
    """

    def __init__(self, model_id: str = "test-embedding") -> None:
        self._model_id = model_id
        self.points: dict[WorkspaceMemoryKey, tuple[MemoryAtom, IndexSignature]] = {}
        self.vectorized: dict[WorkspaceMemoryKey, MemoryAtom] = {}
        self.search_matches: dict[str, tuple[str, ...]] = {}
        self.fail_with: Exception | None = None
        self.vector_writes = 0
        self.recreated = 0

    @property
    def model_id(self) -> str:
        return self._model_id

    def signature(self, memory: MemoryAtom) -> IndexSignature:
        index = memory.index
        meta = memory.meta
        return IndexSignature(
            vector_input_hash=f"{index.title}|{index.summary}|{index.tags}|{index.memory_type}",
            projection_hash=(
                f"{meta.access_policy.model_dump_json()}|{meta.lifecycle.confidence_score}|"
                f"{meta.provenance.model_dump_json()}"
            ),
        )

    async def stored_signature(self, key: WorkspaceMemoryKey) -> IndexSignature | None:
        self._raise_if_failing()
        point = self.points.get(key)
        return None if point is None else point[1]

    async def stored_signatures(self) -> dict[WorkspaceMemoryKey, IndexSignature]:
        self._raise_if_failing()
        return {key: signature for key, (_, signature) in self.points.items()}

    async def write_with_vectors(self, memory: MemoryAtom, signature: IndexSignature) -> None:
        self._raise_if_failing()
        self.vector_writes += 1
        self.points[_key_of(memory)] = (memory.model_copy(deep=True), signature)
        self.vectorized[_key_of(memory)] = memory.model_copy(deep=True)

    async def write_projection(self, memory: MemoryAtom, signature: IndexSignature) -> None:
        self._raise_if_failing()
        self.points[_key_of(memory)] = (memory.model_copy(deep=True), signature)

    async def delete(self, key: WorkspaceMemoryKey) -> None:
        self._raise_if_failing()
        self.points.pop(key, None)
        self.vectorized.pop(key, None)

    async def search_keys(
        self,
        belong_to: WorkspaceIdentity,
        query: str,
        top_k: int,
        filters: QueryFilters,
        mode: str,
        score_threshold: float,
        *,
        from_actor: ActorIdentity,
        enforce_actor_visibility: bool,
    ) -> list[tuple[UUID, float]]:
        self._raise_if_failing()
        owned = [
            memory
            for memory, _ in self.points.values()
            if memory_belongs_to_workspace(memory, belong_to)
        ]
        if query in self.search_matches:
            by_alias = {memory.index.alias: memory for memory in owned}
            owned = [by_alias[alias] for alias in self.search_matches[query] if alias in by_alias]
        return [(memory.id, 1.0) for memory in owned[:top_k]]

    async def recreate(self) -> None:
        self._raise_if_failing()
        self.recreated += 1
        self.points.clear()
        self.vectorized.clear()

    async def count(self) -> int:
        self._raise_if_failing()
        return len(self.points)

    async def check_health(self) -> StorageHealthComponent:
        if self.fail_with is not None:
            return StorageHealthComponent(name="vector_index", healthy=False, detail="offline")
        return StorageHealthComponent(name="vector_index", healthy=True)

    def _raise_if_failing(self) -> None:
        if self.fail_with is not None:
            raise self.fail_with


@dataclass
class MidTermStack:
    """一组真实的中期存储与它的记录系统、索引替身。"""

    store: MidTermMemoryStore
    records: SQLiteMemoryRecordStore
    index: InMemoryVectorIndex


@asynccontextmanager
async def open_mid_term(
    directory: Path,
    *,
    index: InMemoryVectorIndex | None = None,
    change_publisher: MemoryChangePublisherPort | None = None,
) -> AsyncIterator[MidTermStack]:
    """在 ``directory`` 下打开一个记录系统并装配中期存储，退出时关闭数据库。"""
    records = SQLiteMemoryRecordStore(directory / "memory.db")
    await records.initialize()
    index = index or InMemoryVectorIndex()
    try:
        yield MidTermStack(
            store=MidTermMemoryStore(records, index, change_publisher=change_publisher),
            records=records,
            index=index,
        )
    finally:
        await records.close()


class _DeterministicEmbedding:
    """进程外嵌入模型的确定性替身：每段文本都编码为同一个二维稠密向量。"""

    model_name = "deterministic-embedding"
    dimension = 2

    async def encode(self, *, dense_texts, sparse_texts=None):
        return [0.25, 0.75]


async def _dense_only(dense_text: str, sparse_text: str | None) -> dict:
    """本地内存模式不计算 BM25：只写稠密向量。"""
    return {"dense_text": [0.25, 0.75]}


@asynccontextmanager
async def open_local_qdrant_mid_term(
    directory: Path,
    *,
    collection_name: str = "test_memories",
    change_publisher: MemoryChangePublisherPort | None = None,
) -> AsyncIterator[MidTermStack]:
    """真实记录系统加 Qdrant 本地内存模式的向量索引，验证投影与过滤语法在真实 Qdrant 上成立。

    嵌入是确定性替身（所有文本同一个二维向量），集合只有稠密向量；返回的 ``index`` 为 None。
    """
    qdrant = QdrantMemoryStore.__new__(QdrantMemoryStore)
    qdrant.client = AsyncQdrantClient(location=":memory:")
    qdrant.collection_name = collection_name
    qdrant.embedding_service = _DeterministicEmbedding()  # type: ignore[assignment]
    qdrant.encode = _dense_only  # type: ignore[method-assign]
    await qdrant.client.create_collection(
        collection_name=collection_name,
        vectors_config={"dense_text": VectorParams(size=2, distance=Distance.COSINE)},
    )
    records = SQLiteMemoryRecordStore(directory / "memory.db")
    await records.initialize()
    try:
        yield MidTermStack(
            store=MidTermMemoryStore(
                records, QdrantVectorIndex(qdrant), change_publisher=change_publisher
            ),
            records=records,
            index=None,  # type: ignore[arg-type]
        )
    finally:
        await records.close()
        await qdrant.client.close()


def _key_of(memory: MemoryAtom) -> WorkspaceMemoryKey:
    return WorkspaceMemoryKey(workspace_identity=memory.workspace_identity, memory_id=memory.id)
