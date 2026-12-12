"""真实 Qdrant 服务上的派生索引写入：哪些修改保留向量、点上存什么。

需要独立 Qdrant 服务（开发环境经 ``scripts/hivememory-dev.sh start`` 拉起，
默认 ``http://127.0.0.1:6333``；可用 ``HIVEMEMORY_TEST_QDRANT_URL`` 覆盖）。
服务不可达时整文件跳过，不影响 CI。

锁定契约：
- 只改投影字段（读取策略、置信度）时整份替换 payload，向量逐位一致；
- 只改正文时点不动；
- 点上只有最小投影与两个签名哈希，没有正文。
"""

import os
import socket
from datetime import UTC, datetime
from uuid import uuid4

import pytest
import pytest_asyncio
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Distance, VectorParams

from hivememory.core.models import (
    IndexLayer,
    MemoryAccessPolicy,
    MemoryAtom,
    MemoryType,
    MemoryVisibility,
    PayloadLayer,
    WorkspaceMemoryKey,
)
from hivememory.infrastructure.storage.vector_store import QdrantMemoryStore
from hivememory.memory_library import (
    MidTermMemoryStore,
    QdrantVectorIndex,
    SQLiteMemoryRecordStore,
)
from tests.helpers.memory import make_memory_metadata

QDRANT_URL = os.environ.get("HIVEMEMORY_TEST_QDRANT_URL", "http://127.0.0.1:6333")
FIXED_NOW = datetime(2026, 9, 1, 12, 0, 0, tzinfo=UTC)


def _service_reachable(url: str) -> bool:
    """快速探测 Qdrant HTTP 端口；不可达时跳过真实基础设施用例。"""
    host = url.split("//")[-1].split(":")[0]
    port = int(url.rsplit(":", 1)[-1].rstrip("/"))
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


pytestmark = [
    pytest.mark.real_infra,
    pytest.mark.skipif(
        not _service_reachable(QDRANT_URL),
        reason=f"独立 Qdrant 服务不可达: {QDRANT_URL}",
    ),
]


class _DeterministicEmbedding:
    """测试边界外的确定性 embedding provider（2 维，便于断言逐位一致）。"""

    model_name = "deterministic-embedding"
    dimension = 2

    async def encode(self, *, dense_texts, sparse_texts=None):
        return [0.25, 0.75]


async def _dense_only(dense_text, sparse_text):
    # 集合只配置稠密向量：不写 BM25 文档。
    return {"dense_text": [0.25, 0.75]}


@pytest_asyncio.fixture
async def store(tmp_path):
    qdrant = QdrantMemoryStore.__new__(QdrantMemoryStore)
    qdrant.client = AsyncQdrantClient(url=QDRANT_URL, timeout=30)
    # 每个测试独占一个集合：并行执行时同名集合会在创建时冲突。
    qdrant.collection_name = f"a2p_real_infra_local_mutation_{uuid4().hex}"
    qdrant.embedding_service = _DeterministicEmbedding()
    qdrant.encode = _dense_only
    await qdrant.client.create_collection(
        collection_name=qdrant.collection_name,
        vectors_config={
            "dense_text": VectorParams(size=2, distance=Distance.COSINE),
        },
    )
    records = SQLiteMemoryRecordStore(tmp_path / "memory.db")
    await records.initialize()
    try:
        yield MidTermMemoryStore(records, QdrantVectorIndex(qdrant)), qdrant
    finally:
        await records.close()
        await qdrant.client.delete_collection(collection_name=qdrant.collection_name)
        await qdrant.client.close()


def _memory(content: str) -> MemoryAtom:
    return MemoryAtom(
        id=uuid4(),
        meta=make_memory_metadata(source_agent_id="a1", user_id="u1"),
        index=IndexLayer(
            title="Real infra memory",
            summary="Verifies derived index writes on a standalone Qdrant.",
            tags=["t1"],
            memory_type=MemoryType.FACT,
            alias="real_infra_memory",
        ),
        payload=PayloadLayer(content=content),
    )


def _key(memory: MemoryAtom) -> WorkspaceMemoryKey:
    return WorkspaceMemoryKey(workspace_identity=memory.workspace_identity, memory_id=memory.id)


async def _point(qdrant: QdrantMemoryStore, memory: MemoryAtom):
    points = await qdrant.client.retrieve(
        collection_name=qdrant.collection_name,
        ids=[qdrant.point_id(_key(memory))],
        with_payload=True,
        with_vectors=True,
    )
    assert points, "point 未写入"
    return points[0].vector["dense_text"], points[0].payload


@pytest.mark.asyncio
async def test_projection_change_replaces_payload_and_preserves_vectors(store):
    """读取策略改变：点的投影整份替换为新策略，向量与向量输入哈希逐位一致。"""
    mid_term, qdrant = store
    atom = _memory("content")
    await mid_term.upsert(atom)
    vectors_before, payload_before = await _point(qdrant, atom)
    policy = MemoryAccessPolicy(visibility=MemoryVisibility.PRIVATE, target_agent_id="a1")

    await mid_term.patch_payload(_key(atom), {"meta.access_policy": policy})

    vectors_after, payload_after = await _point(qdrant, atom)
    assert vectors_after == vectors_before
    assert payload_after["meta"]["access_policy"]["visibility"] == "PRIVATE"
    assert payload_after["vector_input_hash"] == payload_before["vector_input_hash"]
    assert payload_after["projection_hash"] != payload_before["projection_hash"]


@pytest.mark.asyncio
async def test_content_only_edit_leaves_the_point_untouched(store):
    """只改正文：签名不变，点的向量与 payload 都不动；点上没有正文。"""
    mid_term, qdrant = store
    atom = _memory("content before edit")
    await mid_term.upsert(atom)
    before = await _point(qdrant, atom)

    atom.payload.content = "content after edit"
    atom.meta.version += 1
    await mid_term.upsert(atom)

    after = await _point(qdrant, atom)
    assert after == before
    assert "payload" not in after[1]
