"""
QdrantVectorIndex — VectorIndexPort 的 Qdrant 实现

点上只存向量、预过滤所需的最小投影与两个签名哈希；记忆正文、Artifact 与生命周期计数都在
记录系统中。投影沿用记忆原子的嵌套路径键名，``QdrantFilterConverter`` 的过滤语法不变。
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any
from uuid import UUID

from hivememory.core.models import (
    ActorIdentity,
    MemoryAtom,
    WorkspaceIdentity,
    WorkspaceMemoryKey,
)
from hivememory.core.models.query import QueryFilters
from hivememory.engines.memory_compiler import MemoryCompiler, MemoryCompileTarget
from hivememory.engines.retrieval.filter_adapter import QdrantFilterConverter
from hivememory.memory_library.mid_term.ports import IndexSignature, VectorIndexPort
from hivememory.memory_library.models import StorageHealthComponent

if TYPE_CHECKING:
    from hivememory.infrastructure.storage import QdrantMemoryStore

_VECTOR_INPUT_HASH = "vector_input_hash"
_PROJECTION_HASH = "projection_hash"

# 对账读取的顶层字段：键所需的 id 与 meta（投影中的 meta 很小），以及两个哈希。
_SIGNATURE_FIELDS = ["id", "meta", _VECTOR_INPUT_HASH, _PROJECTION_HASH]

_SCROLL_PAGE_SIZE = 256

_compiler = MemoryCompiler()


class QdrantVectorIndex(VectorIndexPort):
    """Qdrant 派生热检索索引。"""

    def __init__(self, store: QdrantMemoryStore) -> None:
        self._store = store
        self._filter_converter = QdrantFilterConverter()

    @property
    def model_id(self) -> str:
        return self._store.embedding_model_id

    def signature(self, memory: MemoryAtom) -> IndexSignature:
        dense_text, sparse_text = _compiled_texts(memory)
        return IndexSignature(
            vector_input_hash=_digest(f"{dense_text}\x1f{sparse_text}"),
            projection_hash=_digest(json.dumps(_projection(memory), sort_keys=True)),
        )

    async def stored_signature(self, key: WorkspaceMemoryKey) -> IndexSignature | None:
        payload = await self._store.retrieve_payload(key, [_VECTOR_INPUT_HASH, _PROJECTION_HASH])
        return None if payload is None else _signature_in(payload)

    async def stored_signatures(self) -> dict[WorkspaceMemoryKey, IndexSignature]:
        signatures: dict[WorkspaceMemoryKey, IndexSignature] = {}
        offset: str | None = None
        while True:
            payloads, offset = await self._store.scroll_payloads(
                fields=_SIGNATURE_FIELDS, limit=_SCROLL_PAGE_SIZE, offset=offset
            )
            for payload in payloads:
                signatures[_key_in(payload)] = _signature_in(payload)
            if offset is None:
                return signatures

    async def write_with_vectors(self, memory: MemoryAtom, signature: IndexSignature) -> None:
        dense_text, sparse_text = _compiled_texts(memory)
        vectors = await self._store.encode(dense_text, sparse_text)
        await self._store.upsert_point(_key_of(memory), vectors, _payload(memory, signature))

    async def write_projection(self, memory: MemoryAtom, signature: IndexSignature) -> None:
        await self._store.overwrite_payload(_key_of(memory), _payload(memory, signature))

    async def delete(self, key: WorkspaceMemoryKey) -> None:
        await self._store.delete_point(key)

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
        hits = await self._store.search_points(
            query,
            top_k=top_k,
            score_threshold=score_threshold,
            filters=self._filter_converter.convert(
                filters,
                belong_to,
                from_actor=from_actor,
                enforce_actor_visibility=enforce_actor_visibility,
            ),
            mode=mode,
            fields=["id"],
        )
        return [(UUID(str(payload["id"])), score) for payload, score in hits]

    async def recreate(self) -> None:
        await self._store.create_collection(recreate=True)

    async def count(self) -> int:
        return await self._store.count_points()

    async def check_health(self) -> StorageHealthComponent:
        try:
            await self._store.client.get_collections()
            return StorageHealthComponent(name="vector_index", healthy=True)
        except Exception as exc:
            return StorageHealthComponent(name="vector_index", healthy=False, detail=str(exc))


def _key_of(memory: MemoryAtom) -> WorkspaceMemoryKey:
    return WorkspaceMemoryKey(workspace_identity=memory.workspace_identity, memory_id=memory.id)


def _compiled_texts(memory: MemoryAtom) -> tuple[str, str]:
    """向量的两份输入：dense 与 sparse（BM25）编译文本。"""
    dense = _compiler.compile(memory, MemoryCompileTarget.DENSE_EMBEDDING).text
    sparse = _compiler.compile(memory, MemoryCompileTarget.SPARSE_EMBEDDING).text
    return dense, sparse


def _projection(memory: MemoryAtom) -> dict[str, Any]:
    """预过滤与键定位所需的最小投影，键名与 QdrantFilterConverter 的过滤路径一致。"""
    workspace = memory.workspace_identity
    meta = memory.meta
    return {
        "id": str(memory.id),
        "index": {"memory_type": memory.index.memory_type.value},
        "meta": {
            "owner_user_id": workspace.owner_user_id,
            "workspace_key": workspace.workspace_key,
            "workspace_id": workspace.workspace_id,
            "access_policy": meta.access_policy.model_dump(mode="json"),
            "provenance": {
                "source_agent_id": meta.provenance.source_agent_id,
                "contributing_agent_ids": list(meta.provenance.contributing_agent_ids),
            },
            "lifecycle": {"confidence_score": meta.lifecycle.confidence_score},
        },
    }


def _payload(memory: MemoryAtom, signature: IndexSignature) -> dict[str, Any]:
    return {
        **_projection(memory),
        _VECTOR_INPUT_HASH: signature.vector_input_hash,
        _PROJECTION_HASH: signature.projection_hash,
    }


def _signature_in(payload: dict[str, Any]) -> IndexSignature:
    """点上的签名；没有签名的点（未经改写的存量点）按空签名处理，与任何记忆都不一致。"""
    return IndexSignature(
        vector_input_hash=str(payload.get(_VECTOR_INPUT_HASH, "")),
        projection_hash=str(payload.get(_PROJECTION_HASH, "")),
    )


def _key_in(payload: dict[str, Any]) -> WorkspaceMemoryKey:
    meta = payload["meta"]
    return WorkspaceMemoryKey(
        workspace_identity=WorkspaceIdentity(
            owner_user_id=meta["owner_user_id"],
            workspace_key=meta["workspace_key"],
            workspace_id=meta["workspace_id"],
        ),
        memory_id=UUID(str(payload["id"])),
    )


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


__all__ = ["QdrantVectorIndex"]
