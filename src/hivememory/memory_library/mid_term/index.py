"""QdrantIndex：中期记忆的派生检索索引。

一个点以正式 ``memory_id`` 定位，点上只有召回用的两种向量、预过滤所需的最小投影、本库的索引
标识，以及向量输入与投影两个签名，不保存可以交付的正文。签名决定一次对齐是重新编码、只改投影
还是什么都不做。稀疏向量由 Qdrant 按 BM25 从原文计算，稠密向量由进程内共用的 BGE-M3 服务编码。

集合由它所属的记录库认领：认领时记下的索引标识写进每个点，盘点时逐点核对，有不属于本库的点就
整批不写不删。签名、投影与编码都只在这里，使用方只交来记忆与标识。连接、读写、模型加载与编码的
已知故障都报告为 ``StorageOfflineError``。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    Document,
    FieldCondition,
    Filter,
    Fusion,
    FusionQuery,
    MatchAny,
    MatchValue,
    Modifier,
    OptimizersConfigDiff,
    PointIdsList,
    PointStruct,
    Prefetch,
    Range,
    SparseVectorParams,
    VectorParams,
)

from hivememory.config.patchouli import QdrantConfig
from hivememory.config.shared import EmbeddingConfig
from hivememory.core.errors import StorageOfflineError
from hivememory.core.models import (
    ActorIdentity,
    MemoryAccessPolicy,
    MemoryAtom,
    MetaData,
    WorkspaceIdentity,
)
from hivememory.core.models.query import QueryFilters
from hivememory.engines.memory_compiler import MemoryCompiler, MemoryCompileTarget
from hivememory.infrastructure.embedding import (
    BGE_M3_DIMENSION,
    BGE_M3_MODEL,
    BGEM3EmbeddingService,
    is_embedding_failure,
)
from hivememory.infrastructure.qdrant import create_client, qdrant_call, qdrant_write

SearchMode = Literal["dense", "sparse", "hybrid"]

_DENSE = "dense_text"
_SPARSE = "sparse_text"
_SPARSE_MODEL = "qdrant/bm25"

_INDEX_ID = "index_id"
_VECTOR_SIGNATURE = "vector_signature"
_PROJECTION_SIGNATURE = "projection_signature"

_SCROLL_PAGE_SIZE = 256

# 集合按一个 segment 优化。Qdrant 缺省按 CPU 核数分 segment，每个 segment 为稠密向量、稀疏向量与
# payload 各预分配 32 MB；个人规模的记忆量用不上多个 segment 的并行检索。
_SEGMENT_NUMBER = 1

_compiler = MemoryCompiler()


@dataclass(frozen=True)
class Signatures:
    """点上记下的两个签名：向量输入（含模型）与投影。"""

    vector: str
    projection: str


class QdrantIndex:
    """按记录对齐点、按条件召回键；构造只接收配置，``open`` 之后才取得客户端。"""

    def __init__(self, qdrant: QdrantConfig, embedding: EmbeddingConfig) -> None:
        # 认领、盘点和后续读写使用同一份装配参数，调用方可继续修改自己的配置。
        self._qdrant = qdrant.model_copy()
        self._embedding = embedding.model_copy()
        self._client: AsyncQdrantClient | None = None
        self._service: BGEM3EmbeddingService | None = None
        self._index_id: str | None = None

    @property
    def target(self) -> str:
        """索引写入的集合。"""
        return self._qdrant.collection_name

    @property
    def model_id(self) -> str:
        return BGE_M3_MODEL

    def open(self) -> None:
        """取得客户端；不等服务应答，服务是否可用要到第一次调用才知道。"""
        self._client = create_client(self._qdrant)

    async def close(self) -> None:
        """关闭客户端，归还嵌入服务；可以重复调用。"""
        client, self._client = self._client, None
        service, self._service = self._service, None
        self._index_id = None
        try:
            if client is not None:
                await client.close()
        finally:
            if service is not None:
                await service.release()

    # ---- 认领与核对 ----

    async def require_new(self) -> None:
        """还没有记录库认领时，集合必须不存在；已经存在的不接管。"""
        if await self._exists():
            raise StorageOfflineError(
                details={"resource": "qdrant", "reason": "collection_not_bound"}
            )

    async def align_all(self, index_id: str, atoms: Iterable[MemoryAtom], *, first: bool) -> None:
        """按全部记录对齐集合：补上缺失与过期的点，最后删掉没有记录的点。

        ``first`` 表示刚刚认领，集合已确认不存在，直接新建。已认领的集合确实不存在时按同一标识
        新建；存在时先核对全部点都属于 ``index_id``，有一个不符就报告不可用，不改动任何点。
        """
        if first or not await self._exists():
            await self._create_collection()
            stored: dict[UUID, Signatures] = {}
        else:
            stored = await self._verified_signatures(index_id)
        self._index_id = index_id
        for atom in atoms:
            await self._align(atom, stored.pop(atom.id, None))
        for orphan in stored:
            await self.delete(orphan)

    def affects_projection(self, before: MetaData, after: MetaData) -> bool:
        """元数据更新前后的元数据是否改变了点上的投影。"""
        return _mutable_projection(before) != _mutable_projection(after)

    async def _verified_signatures(self, index_id: str) -> dict[UUID, Signatures]:
        signatures: dict[UUID, Signatures] = {}
        client = self._connected()
        offset: Any = None
        while True:
            with qdrant_call("scroll"):
                points, offset = await client.scroll(
                    self.target,
                    limit=_SCROLL_PAGE_SIZE,
                    offset=offset,
                    with_payload=[_INDEX_ID, _VECTOR_SIGNATURE, _PROJECTION_SIGNATURE],
                    with_vectors=False,
                )
            for point in points:
                payload = point.payload or {}
                if payload.get(_INDEX_ID) != index_id:
                    raise StorageOfflineError(
                        details={"resource": "qdrant", "reason": "collection_not_bound"}
                    )
                signatures[UUID(str(point.id))] = _signatures_in(payload)
            if offset is None:
                return signatures

    # ---- 点的读写 ----

    async def add(self, atom: MemoryAtom) -> None:
        """为一条新记录完整写点。"""
        await self._align(atom, None)

    async def update(self, atom: MemoryAtom) -> None:
        """让已有记录的点与它一致；点已经缺失时完整补写。"""
        await self._align(atom, await self._signature(atom.id))

    async def _signature(self, memory_id: UUID) -> Signatures | None:
        with qdrant_call("retrieve"):
            points = await self._connected().retrieve(
                self.target,
                ids=[str(memory_id)],
                with_payload=[_VECTOR_SIGNATURE, _PROJECTION_SIGNATURE],
                with_vectors=False,
            )
        return _signatures_in(points[0].payload or {}) if points else None

    async def _align(self, atom: MemoryAtom, known: Signatures | None) -> None:
        """``known`` 是点现有的签名：向量输入变了才重新编码，只有投影变了只改投影，``None`` 时完整写点。"""
        dense, sparse = _compiled_inputs(atom)
        projection = _projection(atom)
        wanted = Signatures(
            vector=_digest(self.model_id, _SPARSE_MODEL, dense, sparse),
            projection=_digest(json.dumps(projection, sort_keys=True)),
        )
        payload = {
            **projection,
            _INDEX_ID: self._bound_id(),
            _VECTOR_SIGNATURE: wanted.vector,
            _PROJECTION_SIGNATURE: wanted.projection,
        }
        client = self._connected()
        if known is None or known.vector != wanted.vector:
            vectors = await self._point_vectors(dense, sparse)
            await qdrant_write(
                "upsert",
                client.upsert(
                    self.target,
                    points=[PointStruct(id=str(atom.id), vector=vectors, payload=payload)],
                ),
            )
        elif known.projection != wanted.projection:
            await qdrant_write(
                "overwrite_payload",
                client.overwrite_payload(self.target, payload=payload, points=[str(atom.id)]),
            )

    async def delete(self, memory_id: UUID) -> None:
        """删除一个点；点不存在时已符合目标。"""
        await qdrant_write(
            "delete",
            self._connected().delete(
                self.target, points_selector=PointIdsList(points=[str(memory_id)])
            ),
        )

    async def search_keys(
        self,
        workspace: WorkspaceIdentity,
        query: str,
        filters: QueryFilters,
        *,
        actor: ActorIdentity,
        mode: SearchMode,
        limit: int,
    ) -> list[tuple[UUID, float]]:
        """按分数从高到低返回命中的标识；归属、读取策略与业务条件先在索引中缩小候选。"""
        condition = _filter(workspace, filters, actor)
        client = self._connected()
        if mode == "hybrid":
            prefetch = [
                Prefetch(
                    query=await self._query_vector(query, using),
                    using=using,
                    filter=condition,
                    limit=limit,
                )
                for using in (_DENSE, _SPARSE)
            ]
            with qdrant_call("query_points"):
                response = await client.query_points(
                    self.target,
                    prefetch=prefetch,
                    query=FusionQuery(fusion=Fusion.RRF),
                    query_filter=condition,
                    limit=limit,
                    with_payload=False,
                )
        else:
            using = _DENSE if mode == "dense" else _SPARSE
            vector = await self._query_vector(query, using)
            with qdrant_call("query_points"):
                response = await client.query_points(
                    self.target,
                    query=vector,
                    using=using,
                    query_filter=condition,
                    limit=limit,
                    with_payload=False,
                )
        return [(UUID(str(point.id)), point.score) for point in response.points]

    # ---- 向量 ----

    async def _point_vectors(self, dense: str, sparse: str) -> dict[str, Any]:
        return {_DENSE: await self._encode(dense), _SPARSE: _sparse(sparse)}

    async def _query_vector(self, text: str, using: str) -> Any:
        return await self._encode(text) if using == _DENSE else _sparse(text)

    async def _encode(self, text: str) -> list[float]:
        """第一次编码时才取得共用的嵌入服务，闭馆时归还。"""
        if self._service is None:
            service = BGEM3EmbeddingService(BGE_M3_MODEL, self._embedding)
            service.acquire()
            self._service = service
        try:
            return await self._service.encode(text)
        except Exception as error:
            if not is_embedding_failure(error):
                raise
            raise StorageOfflineError(
                details={"resource": "embedding", "operation": "encode"}
            ) from error

    # ---- 内部 ----

    async def _exists(self) -> bool:
        with qdrant_call("collection_exists"):
            return await self._connected().collection_exists(self.target)

    async def _create_collection(self) -> None:
        """新建集合；同名集合已经存在时创建失败，不接管。"""
        await qdrant_write(
            "create_collection",
            self._connected().create_collection(
                self.target,
                vectors_config={
                    _DENSE: VectorParams(
                        size=BGE_M3_DIMENSION,
                        distance=Distance[self._qdrant.distance_metric.upper()],
                    )
                },
                sparse_vectors_config={_SPARSE: SparseVectorParams(modifier=Modifier.IDF)},
                on_disk_payload=self._qdrant.on_disk_payload,
                optimizers_config=OptimizersConfigDiff(default_segment_number=_SEGMENT_NUMBER),
            ),
        )

    def _connected(self) -> AsyncQdrantClient:
        if self._client is None:
            raise StorageOfflineError(details={"resource": "qdrant", "reason": "not_open"})
        return self._client

    def _bound_id(self) -> str:
        if self._index_id is None:
            raise RuntimeError("index is used before its collection is verified")
        return self._index_id


def _sparse(text: str) -> Any:
    """稀疏向量交给 Qdrant 按 BM25 从原文计算。"""
    return Document(text=text, model=_SPARSE_MODEL)


def _compiled_inputs(atom: MemoryAtom) -> tuple[str, str]:
    dense = _compiler.compile(atom, MemoryCompileTarget.DENSE_EMBEDDING).text
    sparse = _compiler.compile(atom, MemoryCompileTarget.SPARSE_EMBEDDING).text
    return dense, sparse


def _mutable_projection(meta: MetaData) -> tuple[MemoryAccessPolicy, float]:
    """投影中可以经元数据更新改变的值。"""
    return meta.access_policy, meta.lifecycle.confidence_score


def _projection(atom: MemoryAtom) -> dict[str, Any]:
    """预过滤所需的最小投影；键的路径与 ``_filter`` 的条件一致。"""
    workspace = atom.workspace_identity
    meta = atom.meta
    policy, confidence = _mutable_projection(meta)
    return {
        "index": {"memory_type": atom.index.memory_type.value},
        "meta": {
            "owner_user_id": workspace.owner_user_id,
            "workspace_key": workspace.workspace_key,
            "workspace_id": workspace.workspace_id,
            "access_policy": policy.model_dump(mode="json"),
            "provenance": {
                "source_agent_id": meta.provenance.source_agent_id,
                "contributing_agent_ids": list(meta.provenance.contributing_agent_ids),
            },
            "lifecycle": {"confidence_score": confidence},
        },
    }


def _filter(workspace: WorkspaceIdentity, filters: QueryFilters, actor: ActorIdentity) -> Filter:
    """归属是硬边界，再叠加读取策略与业务条件。索引的预过滤不是授权事实，交付前另行判断。"""
    must: list[Any] = [
        _match("meta.owner_user_id", workspace.owner_user_id),
        _match("meta.workspace_key", workspace.workspace_key),
        _match("meta.workspace_id", workspace.workspace_id),
        _readable_by(actor),
    ]
    if filters.memory_type is not None:
        must.append(_match("index.memory_type", filters.memory_type.value))
    if filters.source_agent_id is not None:
        must.append(
            Filter(
                should=[
                    _match("meta.provenance.contributing_agent_ids", filters.source_agent_id),
                    _match("meta.provenance.source_agent_id", filters.source_agent_id),
                ]
            )
        )
    if filters.min_confidence > 0:
        must.append(
            FieldCondition(
                key="meta.lifecycle.confidence_score", range=Range(gte=filters.min_confidence)
            )
        )
    must_not: list[Any] = []
    if filters.exclude_memory_types:
        must_not.append(
            FieldCondition(
                key="index.memory_type",
                match=MatchAny(any=[value.value for value in filters.exclude_memory_types]),
            )
        )
    return Filter(must=must, must_not=must_not or None)


def _readable_by(actor: ActorIdentity) -> Filter:
    branches: list[Any] = [Filter(must=[_match("meta.access_policy.visibility", "PUBLIC")])]
    if actor.agent_id:
        branches.append(
            Filter(
                must=[
                    _match("meta.access_policy.visibility", "PRIVATE"),
                    _match("meta.access_policy.target_agent_id", actor.agent_id),
                ]
            )
        )
    if actor.team_id:
        branches.append(
            Filter(
                must=[
                    _match("meta.access_policy.visibility", "TEAM"),
                    _match("meta.access_policy.target_team_id", actor.team_id),
                ]
            )
        )
    return Filter(should=branches)


def _match(key: str, value: str) -> FieldCondition:
    return FieldCondition(key=key, match=MatchValue(value=value))


def _signatures_in(payload: dict[str, Any]) -> Signatures:
    return Signatures(
        vector=str(payload.get(_VECTOR_SIGNATURE, "")),
        projection=str(payload.get(_PROJECTION_SIGNATURE, "")),
    )


def _digest(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


__all__ = ["QdrantIndex", "SearchMode"]
