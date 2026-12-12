"""
Qdrant 向量存储层封装

提供:
- 集合管理(创建、删除)
- 记忆原子的 CRUD 操作
- 混合检索(向量 + 元数据过滤)
"""

import logging
from collections.abc import Iterable
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

from qdrant_client.models import (
    Distance,
    Document,
    FieldCondition,
    Filter,
    MatchValue,
    Modifier,
    OptimizersConfigDiff,
    PointStruct,
    SparseVectorParams,
    VectorParams,
)

from hivememory.config.patchouli import QdrantConfig
from hivememory.config.shared import EmbeddingConfig
from hivememory.core.errors import (
    MemoryAliasConflictError,
)
from hivememory.core.models import MemoryAtom, WorkspaceMemoryKey
from hivememory.engines.memory_compiler import MemoryCompiler, MemoryCompileTarget
from hivememory.engines.retrieval.memory_codec import MemoryDecodeError, decode_memory_payload
from hivememory.infrastructure.embedding import BGE_M3_DIMENSION, get_bge_m3_service
from hivememory.infrastructure.storage._errors import storage_operation
from hivememory.infrastructure.storage.qdrant_client import (
    create_async_qdrant_client,
    wait_for_qdrant_ready,
)

logger = logging.getLogger(__name__)

_compiler = MemoryCompiler()


def _key_of(memory: MemoryAtom) -> WorkspaceMemoryKey:
    return WorkspaceMemoryKey(workspace_identity=memory.workspace_identity, memory_id=memory.id)


#: 集合按一个 segment 优化。Qdrant 缺省按 CPU 核数分 segment，每个 segment 为稠密向量、稀疏向量与
#: payload 各预分配 32 MB：475 条记忆在 24 核的机器上分成 8 个 segment、占 865 MB 磁盘，一个 segment
#: 约 160 MB。个人规模的记忆量用不上多个 segment 的并行检索。
_SEGMENT_NUMBER = 1

#: 稀疏向量由 Qdrant 按 BM25 从原文计算。
_SPARSE_MODEL = "qdrant/bm25"


class QdrantMemoryStore:
    """
    Qdrant 向量存储管理器 (async-native)

    职责:
    1. 管理向量集合生命周期
    2. 记忆原子的存储与检索
    3. Embedding 向量生成
    """

    def __init__(
        self,
        qdrant_config: QdrantConfig,
        embedding_config: EmbeddingConfig,
    ):
        """
        初始化存储管理器

        Args:
            qdrant_config: Qdrant 配置
            embedding_config: Embedding 配置

        注意: 直接实例化配置类会自动从环境变量读取值
        """
        # 使用默认配置（直接实例化会读取环境变量）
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
                size=BGE_M3_DIMENSION,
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

    async def upsert_memory(
        self, memory: MemoryAtom, use_sparse: bool = True, recompute_vectors: bool = True
    ) -> None:
        """
        插入或更新记忆原子

        Args:
            memory: 记忆原子对象
            use_sparse: 是否同时存储稀疏向量
            recompute_vectors: 是否重算 embedding；``False`` 用于 embedding
                输入未变化的完整内容提交（如仅修改正文或关系），
                通过整份 payload 局部更新保留既有向量

        Raises:
            StorageOfflineError / StorageWriteError: 写入失败
        """
        point_id = self._point_id(_key_of(memory))
        payload = memory.to_qdrant_payload()
        points = (
            [
                PointStruct(
                    id=point_id,
                    vector=await self._encode_vectors(memory, use_sparse=use_sparse),
                    payload=payload,
                )
            ]
            if recompute_vectors
            else []
        )
        with storage_operation("upsert_memory", write=True):
            if not recompute_vectors:
                # embedding 输入未变化：set_payload 只替换 payload 顶层键，向量原样保留。
                await self.client.set_payload(
                    collection_name=self.collection_name,
                    payload=payload,
                    points=[point_id],
                )
                logger.debug("✓ 已保留向量并替换 payload: memory_id=%s", memory.id)
                return

            await self.client.upsert(
                collection_name=self.collection_name,
                points=points,
            )
            logger.debug("✓ 成功存储记忆: memory_id=%s", memory.id)

    async def _encode_vectors(self, memory: MemoryAtom, *, use_sparse: bool) -> dict[str, Any]:
        """编译 embedding 输入并生成命名向量：dense 必有，sparse 为 BM25 文本。"""
        dense_text = _compiler.compile(memory, MemoryCompileTarget.DENSE_EMBEDDING).text
        if not use_sparse:
            return {"dense_text": await self.embedding_service.encode(dense_texts=dense_text)}
        sparse_text = _compiler.compile(memory, MemoryCompileTarget.SPARSE_EMBEDDING).text
        vectors = await self.embedding_service.encode(
            dense_texts=dense_text, sparse_texts=sparse_text
        )
        return {
            "dense_text": vectors["dense"],
            "sparse_text": Document(text=vectors["sparse_text"], model="qdrant/bm25"),
        }

    async def patch_memory_payload(
        self,
        key: WorkspaceMemoryKey,
        *,
        lifecycle: dict[str, Any] | None = None,
        access_policy: dict[str, Any] | None = None,
    ) -> None:
        """对单个点做受限局部 payload 更新，向量与未提交字段不动。

        仅允许两个嵌套键：``meta.lifecycle``（整块替换）与
        ``meta.access_policy``（整体替换）；由 adapter 的字段白名单保证调用
        方无法触达其他路径。
        """
        with storage_operation("patch_memory_payload", write=True):
            point_id = self._point_id(key)
            if lifecycle is not None:
                await self.client.set_payload(
                    collection_name=self.collection_name,
                    payload=lifecycle,
                    points=[point_id],
                    key="meta.lifecycle",
                )
            if access_policy is not None:
                await self.client.set_payload(
                    collection_name=self.collection_name,
                    payload=access_policy,
                    points=[point_id],
                    key="meta.access_policy",
                )

    async def get_memory(self, key: WorkspaceMemoryKey) -> MemoryAtom | None:
        """按复合键读取单条 Memory；记录无法安全解码时整体失败。"""
        with storage_operation("get_memory", write=False):
            points = await self.client.retrieve(
                collection_name=self.collection_name,
                ids=[self._point_id(key)],
                with_payload=True,
                with_vectors=False,
            )
        if not points:
            return None
        return decode_memory_payload(points[0].payload or {})

    async def get_memory_by_alias(
        self,
        alias: str,
        *,
        query_filter: Filter,
    ) -> MemoryAtom | None:
        """
        根据别名精确匹配检索记忆（L2 冷读）

        使用 scroll API + FieldCondition 精确匹配 index.alias 字段。

        Args:
            alias: 语义化别名 (e.g. "code_quicksort_impl")
            query_filter: 已构造的过滤条件，必须包含 Workspace ownership 边界

        Returns:
            MemoryAtom 对象，未找到返回 None

        Raises:
            MemoryAliasConflictError: 过滤范围内命中多条（alias 唯一性被破坏）。
                精确查询不按存储顺序任取其一，读取 fail closed。
        """
        alias_filter = FieldCondition(key="index.alias", match=MatchValue(value=alias))
        with storage_operation("get_memory_by_alias", write=False):
            # 取两条即可判定多义：唯一性成立时至多一条命中。
            points, _ = await self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=Filter(must=[query_filter, alias_filter]),
                limit=2,
                with_payload=True,
                with_vectors=False,
            )
        if not points:
            return None
        if len(points) > 1:
            raise MemoryAliasConflictError(
                "alias 精确查询命中多条 Memory，解析结果不唯一",
                details={"alias": alias, "reason": "ambiguous_alias"},
            )
        return decode_memory_payload(points[0].payload or {})

    async def get_memory_ids_by_alias(
        self,
        alias: str,
        *,
        query_filter: Filter,
        limit: int,
    ) -> list[UUID]:
        """按 alias 精确匹配返回占用者的 memory_id，最多 ``limit`` 条。

        只读取 payload 中的 ``id``，不解码完整原子；供 alias 唯一性校验使用，
        ``query_filter`` 由调用方给出 Workspace 所有权边界。
        """
        alias_filter = FieldCondition(key="index.alias", match=MatchValue(value=alias))
        with storage_operation("get_memory_ids_by_alias", write=False):
            points, _ = await self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=Filter(must=[query_filter, alias_filter]),
                limit=limit,
                with_payload=["id"],
                with_vectors=False,
            )
        return [UUID(str((point.payload or {})["id"])) for point in points]

    async def search_memories(
        self,
        query_text: str,
        top_k: int = 5,
        score_threshold: float = 0.0,
        filters: Filter | None = None,
        mode: str = "dense",
    ) -> list[dict[str, Any]]:
        """
        语义检索记忆 (支持稠密和稀疏向量检索)

        Args:
            query_text: 查询文本
            top_k: 返回Top K结果
            score_threshold: 最低相似度阈值（仅稠密检索使用）
            filters: 已构造的元数据过滤条件，必须包含 Workspace ownership 边界
            mode: 检索模式，"dense" 使用稠密向量，"sparse" 使用稀疏向量

        Returns:
            检索结果列表: [{"memory": MemoryAtom, "score": float, "id": point_id}, ...]
        """
        if mode == "sparse":
            query: Any = Document(text=query_text, model="qdrant/bm25")
            using, threshold = "sparse_text", None
        else:
            query = await self.embedding_service.encode(dense_texts=query_text)
            using, threshold = "dense_text", score_threshold
        with storage_operation("search_memories", write=False):
            response = await self.client.query_points(
                collection_name=self.collection_name,
                query=query,
                using=using,
                query_filter=filters,
                limit=top_k,
                score_threshold=threshold,
                with_payload=True,
            )
        logger.debug("✓ %s 检索到 %d 条记忆", using, len(response.points))

        return [
            {"memory": memory, "score": hit.score, "id": hit.id}
            for hit, memory in self._decode_points(response.points, operation="search_memories")
        ]

    async def delete_memory(self, key: WorkspaceMemoryKey) -> bool:
        """删除复合键对应的点；失败以结构化错误传播，不返回 False 掩盖。"""
        with storage_operation("delete_memory", write=True):
            await self.client.delete(
                collection_name=self.collection_name,
                points_selector=[self._point_id(key)],
            )
        logger.debug("✓ 成功删除记忆: memory_id=%s", key.memory_id)
        return True

    async def get_memories_page(
        self,
        *,
        filters: Filter,
        limit: int = 100,
        offset: str | None = None,
    ) -> tuple[list[MemoryAtom], str | None]:
        """
        按过滤条件 scroll 一页记忆（按 point ID 顺序，不做相似度排序）。

        Args:
            filters: 已构造的过滤条件，必须包含 Workspace ownership 边界
            limit: 本页最多返回多少条（默认100）
            offset: 上一页返回的下一页起点；为 None 时从头开始

        Returns:
            本页的 MemoryAtom 列表，以及下一页的起点；已经取完时起点为 None
        """
        points, next_offset = await self._scroll(
            filters, limit=limit, offset=offset, operation="get_memories_page"
        )
        memories = [
            memory for _, memory in self._decode_points(points, operation="get_memories_page")
        ]
        return memories, None if next_offset is None else str(next_offset)

    async def count_memories(self, *, filters: Filter) -> int:
        """按过滤条件精确计数；过滤条件必须包含 Workspace ownership 边界。"""
        with storage_operation("count_memories", write=False):
            result = await self.client.count(
                collection_name=self.collection_name,
                count_filter=filters,
                exact=True,
            )
        return result.count

    async def get_all_memories_for_maintenance(
        self,
        *,
        limit: int = 10000,
    ) -> list[MemoryAtom]:
        """进程级维护遍历（不限 Workspace）；无法解码的记录跳过并告警。"""
        points, _ = await self._scroll(
            None, limit=limit, operation="get_all_memories_for_maintenance"
        )
        return [
            memory
            for _, memory in self._decode_points(
                points, operation="get_all_memories_for_maintenance"
            )
        ]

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
                points=[PointStruct(id=self._point_id(key), vector=vectors, payload=payload)],
            )

    async def overwrite_payload(self, key: WorkspaceMemoryKey, payload: dict[str, Any]) -> None:
        """整份替换一个点的 payload，向量不动；点不存在时由 Qdrant 报错。"""
        with storage_operation("overwrite_payload", write=True):
            await self.client.overwrite_payload(
                collection_name=self.collection_name,
                payload=payload,
                points=[self._point_id(key)],
            )

    async def retrieve_payload(
        self, key: WorkspaceMemoryKey, fields: list[str]
    ) -> dict[str, Any] | None:
        """读取一个点 payload 中的指定顶层字段；点不存在时返回 None。"""
        with storage_operation("retrieve_payload"):
            points = await self.client.retrieve(
                collection_name=self.collection_name,
                ids=[self._point_id(key)],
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
                points_selector=[self._point_id(key)],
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

    # ========== 内部辅助方法 ==========

    async def _scroll(
        self,
        filters: Filter | None,
        *,
        limit: int,
        operation: str,
        offset: str | None = None,
    ) -> tuple[list[Any], Any]:
        """读取一页 payload（不含向量）与下一页起点；失败以结构化读取错误传播。"""
        with storage_operation(operation, write=False):
            points, next_offset = await self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=filters,
                limit=limit,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
        return points, next_offset

    @staticmethod
    def _decode_points(points: Iterable[Any], *, operation: str) -> list[tuple[Any, MemoryAtom]]:
        """逐点解码；无法安全解码的记录 fail closed 跳过并告警，不中断整批。"""
        decoded = []
        for point in points:
            try:
                decoded.append((point, decode_memory_payload(point.payload or {})))
            except MemoryDecodeError as exc:
                logger.warning(
                    "%s 跳过无法安全解码的 Memory: point_id=%s, error=%s",
                    operation,
                    point.id,
                    exc,
                )
        return decoded

    @staticmethod
    def _point_id(key: WorkspaceMemoryKey) -> str:
        """将复合资源键稳定映射为 Qdrant 支持的 UUID point id。"""
        workspace = key.workspace_identity
        canonical = (
            f"hivememory-memory:{workspace.owner_user_id}:"
            f"{workspace.workspace_id}:{key.memory_id}"
        )
        return str(uuid5(NAMESPACE_URL, canonical))
