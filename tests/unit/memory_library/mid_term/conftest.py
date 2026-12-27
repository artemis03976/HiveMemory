"""中期库测试共用的检索索引替身。"""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
import pytest_asyncio

from tests.helpers.mid_term_index import FakeEncoder, FakeQdrantService, install_index_fakes


@pytest_asyncio.fixture
async def index_fakes(monkeypatch) -> AsyncIterator[tuple[FakeQdrantService, FakeEncoder]]:
    service, encoder = install_index_fakes(monkeypatch)
    yield service, encoder
    await service.client.close()


@pytest.fixture
def qdrant(index_fakes) -> FakeQdrantService:
    return index_fakes[0]


@pytest.fixture
def encoder(index_fakes) -> FakeEncoder:
    return index_fakes[1]
