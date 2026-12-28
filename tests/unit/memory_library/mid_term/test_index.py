"""QdrantIndex：按记录写点时只做必要的编码与改写；认领集合、核对点的归属并按全部记录对齐；召回前按归属、策略与条件缩小候选。

Qdrant 用客户端的内存模式代替独立服务，模型用确定性编码代替（见 ``tests.helpers.mid_term_index``）。
点的变化直接从服务里读出。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from json import JSONDecodeError
from typing import Any
from unittest.mock import AsyncMock
from uuid import UUID

import pytest
import pytest_asyncio
from qdrant_client.models import PointStruct, UpdateResult, UpdateStatus

from hivememory.config.patchouli import QdrantConfig
from hivememory.config.shared import EmbeddingConfig
from hivememory.core.errors import StorageOfflineError
from hivememory.core.models import (
    ActorIdentity,
    IndexLayer,
    MemoryAccessPolicy,
    MemoryAtom,
    MemoryType,
    MemoryVisibility,
    PayloadLayer,
)
from hivememory.core.models.query import QueryFilters
from hivememory.memory_library.mid_term import index as index_module
from hivememory.memory_library.mid_term.index import QdrantIndex
from tests.helpers.memory import make_memory_metadata
from tests.helpers.workspace import make_workspace_identity

HERE = make_workspace_identity()
ELSEWHERE = make_workspace_identity(workspace_id="other_workspace")
READER = ActorIdentity(user_id="test_user", agent_id="reader", team_id="team-a")
COLLECTION = "test_memories"


def _index() -> QdrantIndex:
    index = QdrantIndex(QdrantConfig(collection_name=COLLECTION), EmbeddingConfig())
    index.open()
    return index


@pytest_asyncio.fixture
async def index(qdrant, encoder) -> AsyncIterator[QdrantIndex]:
    index = _index()
    await index.align_all("library-a", [], first=True)
    yield index
    await index.close()


def _memory(
    title: str,
    *,
    summary: str = "",
    policy: MemoryAccessPolicy | None = None,
    memory_type: MemoryType = MemoryType.FACT,
    confidence: float = 0.6,
    source: str = "writer",
    workspace=HERE,
    memory_id: UUID | None = None,
) -> MemoryAtom:
    atom = MemoryAtom(
        meta=make_memory_metadata(
            source_agent_id=source,
            user_id=workspace.owner_user_id,
            workspace_id=workspace.workspace_id,
            access_policy=policy or MemoryAccessPolicy.public(),
            confidence_score=confidence,
        ),
        index=IndexLayer(title=title, summary=summary, memory_type=memory_type),
        payload=PayloadLayer(content=f"{title} body"),
    )
    if memory_id is not None:
        atom.id = memory_id
    return atom


async def _point(qdrant, memory_id: UUID) -> Any:
    """服务里这个点的向量与投影；点不存在时为 ``None``。"""
    points = await qdrant.client.retrieve(
        COLLECTION, ids=[str(memory_id)], with_payload=True, with_vectors=True
    )
    return points[0] if points else None


async def _keys(index: QdrantIndex, query: str, filters=QueryFilters(), **kwargs: Any) -> list:
    hits = await index.search_keys(
        HERE,
        query,
        filters,
        actor=kwargs.pop("actor", READER),
        mode=kwargs.pop("mode", "dense"),
        limit=10,
    )
    return [memory_id for memory_id, _ in hits]


PRIVATE_TO_SOMEONE = MemoryAccessPolicy(
    visibility=MemoryVisibility.PRIVATE, target_agent_id="someone"
)


# ---- 写点 ----


def _content_only(atom: MemoryAtom) -> None:
    atom.payload.content = "rewritten body that is not compiled into vectors"


def _policy(atom: MemoryAtom) -> None:
    atom.meta.access_policy = PRIVATE_TO_SOMEONE


def _title(atom: MemoryAtom) -> None:
    atom.index.title = "evaluation cache location"


@pytest.mark.parametrize(
    ("change", "encodes", "payload_changes", "vector_changes"),
    [
        (_content_only, 0, False, False),
        (_policy, 0, True, False),
        (_title, 1, True, True),
    ],
    ids=["content-only", "projection-only", "vector-input"],
)
@pytest.mark.asyncio
async def test_an_update_rewrites_only_what_changed(
    index, qdrant, encoder, change, encodes, payload_changes, vector_changes
):
    """正文不进向量输入时点不动；只改投影时不重新编码、向量不变；向量输入变了才重新编码。"""
    atom = _memory("evaluation cache")
    await index.add(atom)
    before = await _point(qdrant, atom.id)
    encoded = encoder.encodings

    change(atom)
    await index.update(atom)
    after = await _point(qdrant, atom.id)

    assert encoder.encodings - encoded == encodes
    assert (after.payload != before.payload) is payload_changes
    assert (after.vector != before.vector) is vector_changes


@pytest.mark.asyncio
async def test_a_projection_change_reaches_the_prefilter(index):
    atom = _memory("evaluation cache")
    await index.add(atom)

    _policy(atom)
    await index.update(atom)

    assert await _keys(index, "evaluation cache") == []


@pytest.mark.asyncio
async def test_an_update_writes_a_missing_point_in_full(index, qdrant):
    """点已经不在时，只改了投影也要完整写点。"""
    atom = _memory("evaluation cache")
    await index.add(atom)
    await index.delete(atom.id)

    _policy(atom)
    await index.update(atom)

    assert (await _point(qdrant, atom.id)).vector is not None
    someone = ActorIdentity(user_id="test_user", agent_id="someone")
    assert await _keys(index, "evaluation cache", actor=someone) == [atom.id]


@pytest.mark.asyncio
async def test_a_different_model_reencodes_existing_points(index, encoder, monkeypatch):
    atom = _memory("evaluation cache")
    await index.add(atom)
    encoded = encoder.encodings

    monkeypatch.setattr(QdrantIndex, "model_id", property(lambda self: "another-model"))
    await index.update(atom)

    assert encoder.encodings == encoded + 1


@pytest.mark.asyncio
async def test_deleting_a_missing_point_is_not_an_error(index, qdrant):
    atom = _memory("evaluation cache")

    await index.delete(atom.id)

    assert await _point(qdrant, atom.id) is None


@pytest.mark.parametrize(
    ("changes", "affects"),
    [
        ({"access_policy": PRIVATE_TO_SOMEONE}, True),
        ({"lifecycle": {"confidence_score": 0.9}}, True),
        ({"lifecycle": {"access_count": 3}}, False),
    ],
    ids=["policy", "confidence", "access-count"],
)
def test_only_policy_and_confidence_changes_affect_the_projection(changes, affects):
    before = _memory("evaluation cache").meta
    lifecycle = before.lifecycle.model_copy(update=changes.get("lifecycle", {}))
    after = before.model_copy(
        update={
            "access_policy": changes.get("access_policy", before.access_policy),
            "lifecycle": lifecycle,
        }
    )

    index = QdrantIndex(QdrantConfig(collection_name=COLLECTION), EmbeddingConfig())

    assert index.affects_projection(before, after) is affects


# ---- 认领与盘点 ----


@pytest.mark.asyncio
async def test_a_first_claim_creates_the_collection_and_writes_every_record(qdrant, encoder):
    index = _index()
    atoms = [_memory("evaluation cache"), _memory("deployment checklist")]

    await index.require_new()
    await index.align_all("library-a", atoms, first=True)
    await index.close()

    assert await qdrant.point_count(COLLECTION) == 2
    assert encoder.encodings == 2


@pytest.mark.asyncio
async def test_reusing_the_config_does_not_redirect_writes(index, qdrant):
    config = QdrantConfig(collection_name="other")
    other = QdrantIndex(config, EmbeddingConfig())
    other.open()
    try:
        await other.align_all("library-b", [], first=True)
        config.collection_name = index.target
        await other.add(_memory("deployment checklist"))
        assert await qdrant.point_count("other") == 1
        assert await qdrant.point_count(COLLECTION) == 0
    finally:
        await other.close()


@pytest.mark.asyncio
async def test_a_collection_of_another_library_is_left_untouched(index, qdrant):
    """另一座库认领的集合：未认领时不接管，换一个标识盘点时整批拒绝，点保持原样。"""
    atom = _memory("evaluation cache")
    await index.add(atom)
    before = await _point(qdrant, atom.id)
    other = _index()

    with pytest.raises(StorageOfflineError):
        await other.require_new()
    with pytest.raises(StorageOfflineError):
        await other.align_all("library-b", [], first=False)
    await other.close()

    assert await qdrant.point_count(COLLECTION) == 1
    assert await _point(qdrant, atom.id) == before


@pytest.mark.asyncio
async def test_reopening_reuses_unchanged_points_and_fixes_the_rest(index, qdrant, encoder):
    """同一标识重开：没变的点不编码，改过的与新增的才编码，没有记录的点删掉。"""
    kept = _memory("evaluation cache")
    changed = _memory("deployment notes")
    orphan = _memory("release notes")
    for atom in (kept, changed, orphan):
        await index.add(atom)
    await index.close()
    changed.index.title = "deployment checklist"
    added = _memory("incident review")
    encoded = encoder.encodings

    reopened = _index()
    await reopened.align_all("library-a", [kept, changed, added], first=False)
    await reopened.close()

    assert encoder.encodings - encoded == 2
    assert await _point(qdrant, orphan.id) is None
    for atom in (kept, changed, added):
        assert await _point(qdrant, atom.id) is not None


@pytest.mark.asyncio
async def test_a_lost_collection_is_recreated_for_the_same_binding(index, qdrant):
    atom = _memory("evaluation cache")
    await index.add(atom)
    await qdrant.client.delete_collection(COLLECTION)

    await index.align_all("library-a", [atom], first=False)

    assert await qdrant.point_count(COLLECTION) == 1
    assert await _keys(index, "evaluation cache") == [atom.id]


@pytest.mark.asyncio
async def test_a_foreign_point_on_a_later_page_stops_alignment_before_any_change(
    index, qdrant, monkeypatch
):
    """所有页核对完之前不改点：后面一页有别的库的点时，前面过期的点与孤点都保持原样。"""
    stale = _memory("evaluation notes", memory_id=UUID(int=1))
    orphan = _memory("release notes", memory_id=UUID(int=2))
    await index.add(stale)
    await index.add(orphan)
    template = await _point(qdrant, orphan.id)
    await qdrant.client.upsert(
        COLLECTION,
        points=[
            PointStruct(
                id=str(UUID(int=3)),
                vector=template.vector,
                payload={**template.payload, "index_id": "library-b"},
            )
        ],
    )
    before = {memory.id: await _point(qdrant, memory.id) for memory in (stale, orphan)}
    monkeypatch.setattr(index_module, "_SCROLL_PAGE_SIZE", 1)
    stale.index.title = "evaluation cache location"

    with pytest.raises(StorageOfflineError):
        await index.align_all("library-a", [stale], first=False)

    assert {memory_id: await _point(qdrant, memory_id) for memory_id in before} == before


# ---- 召回 ----


@pytest.mark.parametrize("mode", ["dense", "sparse", "hybrid"])
@pytest.mark.asyncio
async def test_search_ranks_matches_within_the_workspace_and_readable_policy(index, mode):
    best = _memory("evaluation cache location", summary="where the evaluation cache lives")
    weaker = _memory("evaluation notes")
    unrelated = _memory("deployment checklist")
    elsewhere = _memory("evaluation cache location", workspace=ELSEWHERE)
    hidden = _memory(
        "evaluation cache location",
        policy=MemoryAccessPolicy(visibility=MemoryVisibility.PRIVATE, target_agent_id="x"),
    )
    for atom in (best, weaker, unrelated, elsewhere, hidden):
        await index.add(atom)

    keys = await _keys(index, "evaluation cache location", mode=mode)

    assert keys[:2] == [best.id, weaker.id]
    assert {elsewhere.id, hidden.id}.isdisjoint(keys)


@pytest.mark.asyncio
async def test_hybrid_search_ranks_by_the_sparse_recall_too(index, encoder):
    """稠密向量不区分各条记忆时，混合召回仍按词命中把匹配的一条排在前面。"""
    encoder.flat = True
    match = _memory("evaluation cache location")
    others = [_memory("deployment checklist"), _memory("release notes")]
    # 匹配的一条先写：稠密分数相同时它不会因为写入顺序排到前面。
    for atom in (match, *others):
        await index.add(atom)

    hits = await index.search_keys(
        HERE, "cache location", QueryFilters(), actor=READER, mode="hybrid", limit=10
    )

    assert hits[0][0] == match.id
    assert hits[0][1] > hits[1][1]


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        (QueryFilters(memory_type=MemoryType.REFLECTION), {"reflection"}),
        (QueryFilters(exclude_memory_types=[MemoryType.FACT]), {"reflection", "resource"}),
        (QueryFilters(min_confidence=0.7), {"reflection", "resource"}),
        (QueryFilters(source_agent_id="reviewer"), {"resource"}),
    ],
    ids=["type", "excluded-types", "confidence", "source-agent"],
)
@pytest.mark.asyncio
async def test_search_conditions_narrow_the_candidates(index, filters, expected):
    atoms = {
        "fact": _memory("cache fact", confidence=0.5),
        "reflection": _memory(
            "cache reflection", memory_type=MemoryType.REFLECTION, confidence=0.9
        ),
        "resource": _memory(
            "cache resource", memory_type=MemoryType.RESOURCE, confidence=0.8, source="reviewer"
        ),
    }
    for atom in atoms.values():
        await index.add(atom)

    keys = set(await _keys(index, "cache", filters))

    assert keys == {atoms[name].id for name in expected}


# ---- 故障 ----


def _qdrant_offline(qdrant, encoder) -> None:
    qdrant.offline = True


def _model_unavailable(qdrant, encoder) -> None:
    encoder.failing = True


@pytest.mark.asyncio
async def test_an_invalid_response_cannot_confirm_a_collection_is_absent(
    index, qdrant, monkeypatch
):
    failure = JSONDecodeError("invalid response", "<html>", 0)
    monkeypatch.setattr(qdrant.client, "collection_exists", AsyncMock(side_effect=failure))

    with pytest.raises(StorageOfflineError) as caught:
        await index.require_new()
    assert caught.value.__cause__ is failure


@pytest.mark.asyncio
async def test_a_declined_collection_creation_fails_even_for_an_empty_library(qdrant, monkeypatch):
    monkeypatch.setattr(qdrant.client, "create_collection", AsyncMock(return_value=False))
    index = _index()
    try:
        with pytest.raises(StorageOfflineError) as caught:
            await index.align_all("library-a", [], first=True)
        assert caught.value.details["operation"] == "create_collection"
    finally:
        await index.close()


@pytest.mark.parametrize("operation", ["upsert", "overwrite_payload", "delete"])
@pytest.mark.asyncio
async def test_a_write_timeout_is_not_a_completed_sync(index, qdrant, monkeypatch, operation):
    atom = _memory("evaluation cache")
    await index.add(atom)
    _policy(atom)
    write = {
        "upsert": lambda: index.add(atom),
        "overwrite_payload": lambda: index.update(atom),
        "delete": lambda: index.delete(atom.id),
    }
    result = UpdateResult(status=UpdateStatus.WAIT_TIMEOUT)
    monkeypatch.setattr(qdrant.client, operation, AsyncMock(return_value=result))

    with pytest.raises(StorageOfflineError) as caught:
        await write[operation]()
    assert caught.value.details["operation"] == operation


@pytest.mark.parametrize(
    ("outage", "resource"),
    [(_qdrant_offline, "qdrant"), (_model_unavailable, "embedding")],
    ids=["qdrant-offline", "model-unavailable"],
)
@pytest.mark.asyncio
async def test_service_failures_are_reported_as_an_unavailable_index(
    index, qdrant, encoder, outage, resource
):
    outage(qdrant, encoder)

    with pytest.raises(StorageOfflineError) as caught:
        await index.add(_memory("evaluation cache"))

    assert caught.value.details["resource"] == resource
