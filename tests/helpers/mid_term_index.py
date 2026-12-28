"""中期检索索引的离线替身：进程内的 Qdrant 服务与确定性的编码。

``FakeQdrantService`` 用 Qdrant 客户端的内存模式代替独立服务，同一个测试里每次开馆都连到同一份
数据；``offline`` 为真时每次调用都以真实的传输错误失败，代表服务不可达。``FakeEncoder`` 代替
BGE-M3 与 BM25：按词计数得到向量，词重合越多越相近；可以让编码失败或停在编码中途，并记下编码了
多少次。
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from typing import Any

import httpx
import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import SparseVector

from hivememory.infrastructure.embedding import BGE_M3_DIMENSION, BGEM3EmbeddingService
from hivememory.memory_library.mid_term import index as index_module

_SPARSE_SPACE = 1 << 20


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _slot(token: str, size: int) -> int:
    return int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], "big") % size


class FakeEncoder:
    def __init__(self) -> None:
        self.failing = False
        # 为真时稠密向量全都一样，不带任何信息，召回的区分只能来自稀疏向量。
        self.flat = False
        self.encodings = 0
        # 设置后，下一次编码先报到 entered，再等 gate 放行。
        self.gate: asyncio.Event | None = None
        self.entered = asyncio.Event()

    async def dense(self, text: str) -> list[float]:
        """作为已绑定的方法装到服务类上，调用时不再收到服务实例。"""
        if self.gate is not None:
            gate, self.gate = self.gate, None
            self.entered.set()
            await gate.wait()
        if self.failing:
            raise RuntimeError("embedding model is unavailable")
        self.encodings += 1
        vector = [0.0] * BGE_M3_DIMENSION
        for token in [] if self.flat else _tokens(text):
            vector[_slot(token, BGE_M3_DIMENSION)] += 1.0
        # 全空的输入也要能写进余弦距离的集合。
        vector[0] += 0.01
        return vector

    @staticmethod
    def sparse(text: str) -> SparseVector:
        counts: dict[int, float] = {}
        for token in _tokens(text):
            slot = _slot(token, _SPARSE_SPACE)
            counts[slot] = counts.get(slot, 0.0) + 1.0
        return SparseVector(indices=list(counts), values=list(counts.values()))


class _Connection:
    """转发到共用的内存客户端；关闭连接不清掉服务里的数据。"""

    def __init__(self, service: FakeQdrantService) -> None:
        self._service = service

    async def close(self) -> None:
        return None

    def __getattr__(self, name: str) -> Any:
        method = getattr(self._service.client, name)

        async def call(*args: Any, **kwargs: Any) -> Any:
            if self._service.offline:
                raise httpx.ConnectError("qdrant is offline")
            return await method(*args, **kwargs)

        return call


class FakeQdrantService:
    def __init__(self) -> None:
        self.client = AsyncQdrantClient(location=":memory:")
        self.offline = False
        self.connections = 0

    def connect(self, _config: Any) -> _Connection:
        self.connections += 1
        return _Connection(self)

    async def point_count(self, collection: str) -> int:
        return (await self.client.count(collection, exact=True)).count


def install_index_fakes(monkeypatch: pytest.MonkeyPatch) -> tuple[FakeQdrantService, FakeEncoder]:
    """让之后开馆的检索索引连到进程内的 Qdrant，并用确定性编码代替模型。"""
    service = FakeQdrantService()
    encoder = FakeEncoder()
    monkeypatch.setattr(index_module, "create_client", service.connect)
    monkeypatch.setattr(BGEM3EmbeddingService, "encode", encoder.dense)
    monkeypatch.setattr(index_module, "_sparse", encoder.sparse)
    return service, encoder


__all__ = ["FakeEncoder", "FakeQdrantService", "install_index_fakes"]
