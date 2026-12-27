"""真实 Qdrant 上的中期检索索引：服务端计算 BM25、点的读写与召回、集合丢失后按记录重建。

需要独立的 Qdrant 服务。默认连接开发实例 ``http://127.0.0.1:6343``，可用 ``HIVEMEMORY_TEST_QDRANT_URL``
覆盖；不可达时整个文件跳过。每个用例使用随机命名的临时集合，结束时删除，不触碰其他集合。

稠密向量用确定性编码代替模型。真实 BGE-M3 的编码单列在最后一个用例，需要
``HIVEMEMORY_TEST_MODEL_CACHE`` 指向已经下载了模型的缓存目录，否则跳过，不触发下载。
"""

from __future__ import annotations

import math
import os
import socket
from collections.abc import AsyncIterator, Iterator
from urllib.parse import urlparse
from uuid import uuid4

import pytest
import pytest_asyncio
from qdrant_client import AsyncQdrantClient

from hivememory.config.patchouli import QdrantConfig
from hivememory.config.shared import EmbeddingConfig
from hivememory.core.models import ActorIdentity, IndexLayer, MemoryAtom, MemoryType, PayloadLayer
from hivememory.core.models.query import QueryFilters
from hivememory.infrastructure.embedding import (
    BGE_M3_DIMENSION,
    BGE_M3_MODEL,
    BGEM3EmbeddingService,
)
from hivememory.memory_library.mid_term.index import QdrantIndex
from hivememory.memory_library.mid_term.store import MidTermMemoryStore
from tests.helpers.memory import make_memory_metadata
from tests.helpers.mid_term_index import FakeEncoder
from tests.helpers.workspace import make_workspace_identity

QDRANT_URL = urlparse(os.environ.get("HIVEMEMORY_TEST_QDRANT_URL", "http://127.0.0.1:6343"))
MODEL_CACHE = os.environ.get("HIVEMEMORY_TEST_MODEL_CACHE")

HERE = make_workspace_identity()
READER = ActorIdentity(user_id=HERE.owner_user_id, agent_id="reader")


def _reachable() -> bool:
    try:
        with socket.create_connection((QDRANT_URL.hostname, QDRANT_URL.port), timeout=1.0):
            return True
    except OSError:
        return False


pytestmark = [
    pytest.mark.real_infra,
    pytest.mark.skipif(not _reachable(), reason=f"独立 Qdrant 服务不可达: {QDRANT_URL.geturl()}"),
]


@pytest.fixture
def qdrant_config() -> Iterator[QdrantConfig]:
    yield QdrantConfig(
        host=QDRANT_URL.hostname,
        port=QDRANT_URL.port,
        prefer_grpc=False,
        collection_name=f"hivememory_test_{uuid4().hex}",
    )


@pytest_asyncio.fixture
async def admin(qdrant_config) -> AsyncIterator[AsyncQdrantClient]:
    client = AsyncQdrantClient(host=qdrant_config.host, port=qdrant_config.port, prefer_grpc=False)
    yield client
    await client.delete_collection(qdrant_config.collection_name)
    await client.close()


@pytest.fixture
def dense(monkeypatch) -> FakeEncoder:
    """只代替稠密编码；稀疏向量照常以 BM25 文档交给服务端。"""
    encoder = FakeEncoder()
    monkeypatch.setattr(BGEM3EmbeddingService, "encode", encoder.dense)
    return encoder


def _memory(title: str) -> MemoryAtom:
    return MemoryAtom(
        meta=make_memory_metadata(source_agent_id="writer", user_id=HERE.owner_user_id),
        index=IndexLayer(title=title, memory_type=MemoryType.FACT),
        payload=PayloadLayer(content=title),
    )


@pytest.mark.asyncio
async def test_points_are_written_recalled_and_rebuilt_on_a_real_service(
    tmp_path, qdrant_config, admin, dense
):
    store = MidTermMemoryStore(
        tmp_path / "memories.db", index=QdrantIndex(qdrant_config, EmbeddingConfig())
    )
    await store.open()
    try:
        cache = await store.create(HERE, _memory("evaluation cache location"))
        await store.create(HERE, _memory("deployment checklist"))

        found = await store.search(
            HERE, "evaluation cache", QueryFilters(), actor=READER, mode="sparse", limit=5
        )
        assert [memory.id for memory, _ in found] == [cache.id]

        await admin.delete_collection(qdrant_config.collection_name)
        await store.reconcile()
        found = await store.search(
            HERE, "evaluation cache", QueryFilters(), actor=READER, mode="hybrid", limit=5
        )
        assert found[0][0].id == cache.id
        assert (await admin.count(qdrant_config.collection_name, exact=True)).count == 2
    finally:
        await store.close()


@pytest.mark.skipif(MODEL_CACHE is None, reason="没有给出已下载 BGE-M3 的缓存目录")
@pytest.mark.asyncio
async def test_the_real_model_encodes_a_normalized_vector():
    service = BGEM3EmbeddingService(BGE_M3_MODEL, EmbeddingConfig(cache_dir=MODEL_CACHE))
    service.acquire()
    try:
        vector = await service.encode("evaluation cache location")
    finally:
        await service.release()

    assert len(vector) == BGE_M3_DIMENSION
    assert math.isclose(math.sqrt(sum(value * value for value in vector)), 1.0, rel_tol=1e-3)
