"""
Qdrant 向量检索索引的存储层封装

只负责集合的生命周期与点的读写：向量由调用方给出的编译文本计算，payload 由调用方构造。
记忆的真相在记录系统中，这里不解码、也不构造记忆原子。
"""

import logging
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from qdrant_client.models import (
    Distance,
    Document,
    Filter,
    Modifier,
    OptimizersConfigDiff,
    PointStruct,
    SparseVectorParams,
    VectorParams,
)

from hivememory.config.patchouli import QdrantConfig
from hivememory.config.shared import EmbeddingConfig
from hivememory.core.models import WorkspaceMemoryKey
from hivememory.infrastructure.embedding import get_bge_m3_service
from hivememory.infrastructure.storage._errors import storage_operation
from hivememory.infrastructure.storage.qdrant_client import (
    create_async_qdrant_client,
    wait_for_qdrant_ready,
)

logger = logging.getLogger(__name__)

#: 集合按一个 segment 优化。Qdrant 缺省按 CPU 核数分 segment，每个 segment 为稠密向量、稀疏向量与
#: payload 各预分配 32 MB：475 条记忆在 24 核的机器上分成 8 个 segment、占 865 MB 磁盘，一个 segment
#: 约 160 MB。个人规模的记忆量用不上多个 segment 的并行检索。
_SEGMENT_NUMBER = 1

#: 稀疏向量由 Qdrant 按 BM25 从原文计算。
_SPARSE_MODEL = "qdrant/bm25"


class QdrantMemoryStore:
    """
    Qdrant 向量索引管理器 (async-native)

    职责:
    1. 管理向量集合生命周期（维度取自嵌入服务）
    2. 按复合键读写点：向量与 payload 由调用方决定
    3. 相似度检索，返回命中点的 payload 与分数
    """

    def __init__(
        self,
        qdrant_config: QdrantConfig,
        embedding_config: EmbeddingConfig,
    ):
        self.qdrant_config = qdrant_config
        self.embedding_config = embedding_config

        self.client = create_async_qdrant_client(self.qdrant_config)

        logger.info("加载 BGE-M3 Embedding 服务")

        self.embedding_service = get_bge_m3_service(config=self.embedding_config)

        self.collection_name = self.qdrant_config.collection_name

    @property
    def embedding_model_id(self) -> str:
        """写入向量所用嵌入模型的标识；索引按它判断是否需要重建。"""
        return self.embedding_service.model_name

    async def ensure_ready(self) -> None:
        await wait_for_qdrant_ready(
            self.client,
            timeout_seconds=self.qdrant_config.startup_timeout_seconds,
        )
        await self.create_collection(recreate=False)

    async def create_collection(self, recreate: bool = False) -> None:
        """读取集合状态后按需创建；读取与变更失败保留各自的操作类别。"""
        with storage_operation("get_collections"):
            response = await self.client.get_collections()
        collection_exists = any(col.name == self.collection_name for col in response.collections)

        if collection_exists:
            if recreate:
                logger.warning("删除已存在的集合: %s", self.collection_name)
                with storage_operation("delete_collection", write=True):
                    await self.client.delete_collection(self.collection_name)
            else:
                logger.info("集合已存在且有稀疏向量配置: %s", self.collection_name)
                await self._ensure_segment_number()
                return

        vectors_config = {
            "dense_text": VectorParams(
                size=self.embedding_service.dimension,
                distance=getattr(Distance, self.qdrant_config.distance_metric.upper()),
            ),
        }
        sparse_config = {"sparse_text": SparseVectorParams(modifier=Modifier.IDF)}
        with storage_operation("create_collection", write=True):
            await self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=vectors_config,
                sparse_vectors_config=sparse_config,
                on_disk_payload=self.qdrant_config.on_disk_payload,
                optimizers_config=OptimizersConfigDiff(default_segment_number=_SEGMENT_NUMBER),
            )

        logger.info("✓ 成功创建集合: %s (Dense + Sparse)", self.collection_name)

    async def _ensure_segment_number(self) -> None:
        """按 Qdrant 缺省配置建立的已有集合改为一个 segment，由 Qdrant 的优化器在后台合并。"""
        with storage_operation("get_collection"):
            info = await self.client.get_collection(self.collection_name)
        if info.config.optimizer_config.default_segment_number == _SEGMENT_NUMBER:
            return
        with storage_operation("update_collection", write=True):
            await self.client.update_collection(
                collection_name=self.collection_name,
                optimizers_config=OptimizersConfigDiff(default_segment_number=_SEGMENT_NUMBER),
            )
        logger.info(
            "集合改为按 %d 个 segment 优化: collection=%s", _SEGMENT_NUMBER, self.collection_name
        )

    async def encode(self, dense_text: str, sparse_text: str | None) -> dict[str, Any]:
        """把编译好的文本编码为命名向量：dense 必有，``sparse_text`` 给出时附 BM25 文本。"""
        if sparse_text is None:
            return {"dense_text": await self.embedding_service.encode(dense_texts=dense_text)}
        vectors = await self.embedding_service.encode(
            dense_texts=dense_text, sparse_texts=sparse_text
        )
        return {
            "dense_text": vectors["dense"],
            "sparse_text": Document(text=vectors["sparse_text"], model=_SPARSE_MODEL),
        }

    async def upsert_point(
        self, key: WorkspaceMemoryKey, vectors: dict[str, Any], payload: dict[str, Any]
    ) -> None:
        """写入一个点的向量与整份 payload，已有的点整体替换。"""
        with storage_operation("upsert_point", write=True):
            await self.client.upsert(
                collection_name=self.collection_name,
                points=[PointStruct(id=self.point_id(key), vector=vectors, payload=payload)],
            )

    async def overwrite_payload(self, key: WorkspaceMemoryKey, payload: dict[str, Any]) -> None:
        """整份替换一个点的 payload，向量不动；点不存在时由 Qdrant 报错。"""
        with storage_operation("overwrite_payload", write=True):
            await self.client.overwrite_payload(
                collection_name=self.collection_name,
                payload=payload,
                points=[self.point_id(key)],
            )

    async def retrieve_payload(
        self, key: WorkspaceMemoryKey, fields: list[str]
    ) -> dict[str, Any] | None:
        """读取一个点 payload 中的指定顶层字段；点不存在时返回 None。"""
        with storage_operation("retrieve_payload"):
            points = await self.client.retrieve(
                collection_name=self.collection_name,
                ids=[self.point_id(key)],
                with_payload=fields,
                with_vectors=False,
            )
        if not points:
            return None
        return points[0].payload or {}

    async def scroll_payloads(
        self,
        *,
        fields: list[str] | bool,
        limit: int,
        offset: str | None = None,
    ) -> tuple[list[dict[str, Any]], str | None]:
        """按点 ID 顺序读取一页 payload（不含向量）与下一页起点；取完时起点为 None。"""
        with storage_operation("scroll_payloads"):
            points, next_offset = await self.client.scroll(
                collection_name=self.collection_name,
                limit=limit,
                offset=offset,
                with_payload=fields,
                with_vectors=False,
            )
        payloads = [point.payload or {} for point in points]
        return payloads, None if next_offset is None else str(next_offset)

    async def delete_point(self, key: WorkspaceMemoryKey) -> None:
        """删除复合键对应的点；点不存在时不报错。"""
        with storage_operation("delete_point", write=True):
            await self.client.delete(
                collection_name=self.collection_name,
                points_selector=[self.point_id(key)],
            )

    async def search_points(
        self,
        query_text: str,
        *,
        top_k: int,
        score_threshold: float,
        filters: Filter,
        mode: str,
        fields: list[str],
    ) -> list[tuple[dict[str, Any], float]]:
        """
        语义检索（稠密或稀疏），返回命中点 payload 的指定字段与分数，按分数降序。

        Args:
            query_text: 查询文本
            top_k: 返回Top K结果
            score_threshold: 最低相似度阈值（仅稠密检索使用）
            filters: 已构造的元数据过滤条件，必须包含 Workspace ownership 边界
            mode: "sparse" 使用稀疏向量，其余使用稠密向量
            fields: 命中点要带回的 payload 顶层字段
        """
        if mode == "sparse":
            query: Any = Document(text=query_text, model=_SPARSE_MODEL)
            using, threshold = "sparse_text", None
        else:
            query = await self.embedding_service.encode(dense_texts=query_text)
            using, threshold = "dense_text", score_threshold
        with storage_operation("search_points"):
            response = await self.client.query_points(
                collection_name=self.collection_name,
                query=query,
                using=using,
                query_filter=filters,
                limit=top_k,
                score_threshold=threshold,
                with_payload=fields,
            )
        logger.debug("✓ %s 检索到 %d 个点", using, len(response.points))
        return [(hit.payload or {}, hit.score) for hit in response.points]

    async def count_points(self) -> int:
        """集合中的点数。"""
        with storage_operation("count_points"):
            result = await self.client.count(collection_name=self.collection_name, exact=True)
        return result.count

    @staticmethod
    def point_id(key: WorkspaceMemoryKey) -> str:
        """将复合资源键稳定映射为 Qdrant 支持的 UUID point id。"""
        workspace = key.workspace_identity
        canonical = (
            f"hivememory-memory:{workspace.owner_user_id}:"
            f"{workspace.workspace_id}:{key.memory_id}"
        )
        return str(uuid5(NAMESPACE_URL, canonical))
