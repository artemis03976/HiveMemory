import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import httpx
import pytest
from grpc import StatusCode
from grpc.aio import AioRpcError, Metadata
from pydantic import ValidationError
from qdrant_client.common.client_exceptions import ResourceExhaustedResponse
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from qdrant_client.models import Document

from hivememory.config.patchouli import QdrantConfig
from hivememory.config.shared import EmbeddingConfig
from hivememory.core.errors import StorageOfflineError, StorageReadError, StorageWriteError
from hivememory.core.models import WorkspaceMemoryKey
from hivememory.core.models.query import QueryFilters
from hivememory.engines.retrieval.filter_adapter import QdrantFilterConverter
from hivememory.infrastructure.storage import QdrantMemoryStore
from hivememory.infrastructure.storage.qdrant_client import wait_for_qdrant_ready
from tests.helpers.workspace import make_identity_scope


def _identity_scope(user_id: str = "user1", agent_id: str = "agent1"):
    return make_identity_scope(user_id=user_id, agent_id=agent_id)


def _workspace_filter():
    scope = _identity_scope()
    return QdrantFilterConverter().convert(
        QueryFilters(), scope.workspace_identity, from_actor=scope.actor_identity
    )


def _sdk_rejection():
    """SDK 已收到错误响应，与本地代码的 RuntimeError 区分。"""
    return UnexpectedResponse(500, "Internal Server Error", b"storage failure", httpx.Headers())


class TestQdrantMemoryStore:
    @pytest.fixture
    def mock_qdrant_client(self):
        with patch("hivememory.infrastructure.storage.qdrant_client.AsyncQdrantClient") as mock:
            yield mock

    @pytest.fixture
    def mock_embedding_service(self):
        with patch("hivememory.infrastructure.storage.vector_store.get_bge_m3_service") as mock:
            yield mock

    @pytest.fixture
    def storage(self, mock_qdrant_client, mock_embedding_service):
        q_config = QdrantConfig(host="localhost", port=6333, collection_name="test")
        e_config = EmbeddingConfig()
        store = QdrantMemoryStore(qdrant_config=q_config, embedding_config=e_config)

        # Mock embedding service 的 encode 方法行为
        def side_effect(dense_texts=None, sparse_texts=None):
            if sparse_texts:
                return {"dense": [0.1] * 1024, "sparse_text": sparse_texts}
            else:
                # 仅 Dense
                return [0.1] * 1024

        store.embedding_service.encode = AsyncMock(side_effect=side_effect)
        store.embedding_service.dimension = 1024

        return store

    def test_qdrant_client_uses_configured_transport(
        self, mock_qdrant_client, mock_embedding_service
    ):
        q_config = QdrantConfig(
            host="127.0.0.1",
            port=6333,
            grpc_port=6334,
            prefer_grpc=True,
            timeout=42,
            collection_name="test",
        )
        e_config = EmbeddingConfig()

        QdrantMemoryStore(qdrant_config=q_config, embedding_config=e_config)

        mock_qdrant_client.assert_called_once_with(
            host="127.0.0.1",
            port=6333,
            grpc_port=6334,
            prefer_grpc=True,
            timeout=42,
            api_key=None,
        )

    @pytest.mark.parametrize(
        ("configured_key", "sent_key"),
        [("   ", None), ("secret-key", "secret-key")],
    )
    def test_qdrant_client_sends_api_key_only_when_non_blank(
        self, mock_qdrant_client, mock_embedding_service, configured_key, sent_key
    ):
        q_config = QdrantConfig(collection_name="test", api_key=configured_key)

        QdrantMemoryStore(qdrant_config=q_config, embedding_config=EmbeddingConfig())

        assert mock_qdrant_client.call_args.kwargs["api_key"] == sent_key

    @pytest.mark.asyncio
    async def test_ensure_ready_creates_missing_collection(self, storage):
        """新集合的稠密向量维度取自嵌入服务，不假设固定的模型。"""
        storage.embedding_service.dimension = 768
        storage.client.info = AsyncMock(return_value=MagicMock())
        storage.client.get_collections = AsyncMock(return_value=MagicMock(collections=[]))
        storage.client.create_collection = AsyncMock()

        await storage.ensure_ready()

        storage.client.create_collection.assert_awaited_once()
        call_kwargs = storage.client.create_collection.call_args.kwargs
        assert call_kwargs["collection_name"] == "test"
        assert call_kwargs["vectors_config"]["dense_text"].size == 768
        # 缺省按 CPU 核数分 segment，每个 segment 预分配上百 MB；新集合只用一个。
        assert call_kwargs["optimizers_config"].default_segment_number == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("configured", "updated"), [(0, True), (1, False)])
    async def test_ensure_ready_moves_an_existing_collection_to_one_segment(
        self, storage, configured, updated
    ):
        """按缺省配置建立的已有集合改为一个 segment，已经是一个时不再改动。"""
        storage.client.info = AsyncMock(return_value=MagicMock())
        storage.client.get_collections = AsyncMock(
            return_value=MagicMock(collections=[MagicMock(name="collection")])
        )
        storage.client.get_collections.return_value.collections[0].name = "test"
        info = MagicMock()
        info.config.optimizer_config.default_segment_number = configured
        storage.client.get_collection = AsyncMock(return_value=info)
        storage.client.update_collection = AsyncMock()
        storage.client.create_collection = AsyncMock()

        await storage.ensure_ready()

        storage.client.create_collection.assert_not_awaited()
        if updated:
            kwargs = storage.client.update_collection.call_args.kwargs
            assert kwargs["collection_name"] == "test"
            assert kwargs["optimizers_config"].default_segment_number == 1
        else:
            storage.client.update_collection.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_encode_returns_dense_vector_and_bm25_document(self, storage):
        """两份编译文本分别编码为稠密向量与交给 Qdrant 计算的 BM25 文档。"""
        vectors = await storage.encode("dense text", "sparse text")

        assert len(vectors["dense_text"]) == 1024
        assert isinstance(vectors["sparse_text"], Document)
        assert (vectors["sparse_text"].text, vectors["sparse_text"].model) == (
            "sparse text",
            "qdrant/bm25",
        )

    @pytest.mark.asyncio
    async def test_upsert_point_writes_vectors_and_payload_at_the_stable_point_id(self, storage):
        storage.client.upsert = AsyncMock()
        key = self._key()

        await storage.upsert_point(key, {"dense_text": [0.1]}, {"id": "m"})

        [point] = storage.client.upsert.call_args.kwargs["points"]
        assert (point.id, point.vector, point.payload) == (
            QdrantMemoryStore.point_id(key),
            {"dense_text": [0.1]},
            {"id": "m"},
        )

    @pytest.mark.asyncio
    async def test_overwrite_payload_replaces_payload_without_touching_vectors(self, storage):
        storage.client.overwrite_payload = AsyncMock()
        storage.client.upsert = AsyncMock()
        key = self._key()

        await storage.overwrite_payload(key, {"id": "m"})

        storage.client.overwrite_payload.assert_awaited_once_with(
            collection_name="test", payload={"id": "m"}, points=[QdrantMemoryStore.point_id(key)]
        )
        storage.client.upsert.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_search_points_sparse_uses_bm25_document_query(self, storage):
        hit = MagicMock(payload={"id": "m1"}, score=0.42)
        storage.client.query_points = AsyncMock(return_value=MagicMock(points=[hit]))

        results = await storage.search_points(
            "red braised lamb recipe",
            top_k=3,
            score_threshold=0.5,
            filters=_workspace_filter(),
            mode="sparse",
            fields=["id"],
        )

        assert results == [({"id": "m1"}, 0.42)]
        call_args = storage.client.query_points.call_args.kwargs
        assert call_args["using"] == "sparse_text"
        assert (call_args["query"].text, call_args["query"].model) == (
            "red braised lamb recipe",
            "qdrant/bm25",
        )
        # 分数阈值只作用于稠密检索。
        assert call_args["score_threshold"] is None

    @pytest.mark.asyncio
    async def test_search_points_dense_uses_dense_vector_query(self, storage):
        hit = MagicMock(payload={"id": "m2"}, score=0.88)
        storage.client.query_points = AsyncMock(return_value=MagicMock(points=[hit]))

        results = await storage.search_points(
            "dense query",
            top_k=2,
            score_threshold=0.5,
            filters=_workspace_filter(),
            mode="dense",
            fields=["id"],
        )

        assert results == [({"id": "m2"}, 0.88)]
        call_args = storage.client.query_points.call_args.kwargs
        assert call_args["using"] == "dense_text"
        assert len(call_args["query"]) == 1024
        assert call_args["score_threshold"] == 0.5

    @pytest.mark.asyncio
    async def test_scroll_payloads_returns_next_offset_as_string(self, storage):
        storage.client.scroll = AsyncMock(
            return_value=([MagicMock(payload={"id": "m"})], "next-point")
        )

        payloads, offset = await storage.scroll_payloads(fields=["id"], limit=1)

        assert (payloads, offset) == ([{"id": "m"}], "next-point")

    # ========== 存储失败传播 ==========

    @staticmethod
    def _key() -> WorkspaceMemoryKey:
        return WorkspaceMemoryKey(
            workspace_identity=_identity_scope().workspace_identity, memory_id=uuid4()
        )

    @pytest.mark.asyncio
    async def test_delete_failure_raises_storage_write_error(self, storage):
        """删除失败必须传播，不能让调用方误判为已处理。"""
        storage.client.delete = AsyncMock(side_effect=_sdk_rejection())

        with pytest.raises(StorageWriteError):
            await storage.delete_point(self._key())

    @pytest.mark.asyncio
    async def test_delete_connection_failure_raises_storage_offline(self, storage):
        """连接类异常归类为离线，与写入本身失败区分。"""
        storage.client.delete = AsyncMock(side_effect=ConnectionError("refused"))

        with pytest.raises(StorageOfflineError):
            await storage.delete_point(self._key())

    @pytest.mark.parametrize(
        "write_call",
        [
            lambda store, key: store.upsert_point(key, {"dense_text": [0.1]}, {}),
            lambda store, key: store.overwrite_payload(key, {}),
        ],
        ids=["upsert_point", "overwrite_payload"],
    )
    @pytest.mark.asyncio
    async def test_write_failure_raises_storage_write_error(self, storage, write_call):
        """写入与 payload 替换失败以结构化写入错误传播，不泄漏 Qdrant 客户端异常类型。"""
        failure = AsyncMock(side_effect=_sdk_rejection())
        storage.client.upsert = failure
        storage.client.overwrite_payload = failure

        with pytest.raises(StorageWriteError):
            await write_call(storage, self._key())

    @pytest.mark.parametrize(
        "read_call",
        [
            lambda store: store.scroll_payloads(fields=["id"], limit=10),
            lambda store: store.count_points(),
        ],
        ids=["scroll_payloads", "count_points"],
    )
    @pytest.mark.asyncio
    async def test_read_failure_raises_storage_read_error_instead_of_empty(
        self, storage, read_call
    ):
        """读取与计数失败不能伪装成"没有点"的空列表或零。"""
        storage.client.scroll = AsyncMock(side_effect=_sdk_rejection())
        storage.client.count = AsyncMock(side_effect=_sdk_rejection())

        with pytest.raises(StorageReadError):
            await read_call(storage)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("failure", "expected_type"),
        [
            (ResponseHandlingException(httpx.ConnectError("refused")), StorageOfflineError),
            (httpx.ReadTimeout("timed out"), StorageOfflineError),
            (AioRpcError(StatusCode.UNAVAILABLE, Metadata(), Metadata()), StorageOfflineError),
            (
                AioRpcError(StatusCode.DEADLINE_EXCEEDED, Metadata(), Metadata()),
                StorageOfflineError,
            ),
            (AioRpcError(StatusCode.PERMISSION_DENIED, Metadata(), Metadata()), StorageReadError),
            (ResourceExhaustedResponse("busy", 1), StorageReadError),
            (
                ResponseHandlingException(
                    ValidationError.from_exception_data(
                        "response", [{"type": "missing", "loc": ("result",), "input": {}}]
                    )
                ),
                StorageReadError,
            ),
        ],
    )
    async def test_sdk_failures_preserve_operation_and_cause(self, storage, failure, expected_type):
        """HTTP、gRPC 与响应校验失败按真实 SDK 形态分类，并保留内部因果链。"""
        storage.client.retrieve = AsyncMock(side_effect=failure)

        with pytest.raises(expected_type) as caught:
            await storage.retrieve_payload(self._key(), ["id"])

        assert caught.value.details == {"operation": "retrieve_payload"}
        assert caught.value.__cause__ is failure

    @pytest.mark.asyncio
    @pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "sdk-wrapper"])
    async def test_programming_error_is_not_reclassified_as_storage_failure(self, storage, wrapped):
        """SDK 包装器也可能包含程序错误，不能让它变成可恢复的存储故障。"""
        error = KeyError("invalid client state")
        storage.client.retrieve = AsyncMock(
            side_effect=ResponseHandlingException(error) if wrapped else error
        )

        with pytest.raises(KeyError) as caught:
            await storage.retrieve_payload(self._key(), ["id"])

        assert caught.value is error

    @pytest.mark.asyncio
    async def test_embedding_failure_is_not_reclassified_as_storage_failure(self, storage):
        """Embedding 不可达不等于 Qdrant 离线：编码在存储调用边界之外，原样传播。"""
        storage.embedding_service.encode.side_effect = OSError("embedding unavailable")

        with pytest.raises(OSError, match="embedding unavailable"):
            await storage.encode("dense", "sparse")

    @pytest.mark.asyncio
    async def test_cancelled_write_propagates_cancellation(self, storage):
        """调用方取消仍是原生取消，不包装成写入失败。"""
        storage.client.delete = AsyncMock(side_effect=asyncio.CancelledError())

        with pytest.raises(asyncio.CancelledError):
            await storage.delete_point(self._key())

    @pytest.mark.asyncio
    async def test_readiness_timeout_reports_offline_with_sdk_cause(self, storage):
        """就绪期限耗尽保留连接失败原因，不把失败当作就绪成功。"""
        failure = ResponseHandlingException(httpx.ConnectError("refused"))
        storage.client.info = AsyncMock(side_effect=failure)

        with pytest.raises(StorageOfflineError) as caught:
            await wait_for_qdrant_ready(storage.client, timeout_seconds=0)

        assert caught.value.details == {"operation": "info"}
        assert caught.value.__cause__.__cause__ is failure

    @pytest.mark.asyncio
    async def test_readiness_programming_error_fails_immediately(self, storage):
        """就绪检查遇到接线错误不重试至超时，也不改判离线。"""
        storage.client.info = AsyncMock(side_effect=TypeError("invalid client"))

        with pytest.raises(TypeError, match="invalid client"):
            await wait_for_qdrant_ready(storage.client)

        storage.client.info.assert_awaited_once()
