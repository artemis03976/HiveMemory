"""QdrantIndex：按签名决定重新编码、只改投影还是不写；认领集合并核对点的归属；召回前按归属、策略与条件缩小候选。

Qdrant 用客户端的内存模式代替独立服务，模型用确定性编码代替（见 ``tests.helpers.mid_term_index``）。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest
import pytest_asyncio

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
from hivememory.memory_library.mid_term.index import QdrantIndex
from tests.helpers.memory import make_memory_metadata
from tests.helpers.workspace import make_workspace_identity

HERE = make_workspace_identity()
ELSEWHERE = make_workspace_identity(workspace_id="other_workspace")
READER = ActorIdentity(user_id="test_user", agent_id="reader", team_id="team-a")
OUTSIDER = ActorIdentity(user_id="test_user", agent_id="outsider")
COLLECTION = "test_memories"


def _index() -> QdrantIndex:
    return QdrantIndex(QdrantConfig(collection_name=COLLECTION), EmbeddingConfig())


@pytest_asyncio.fixture
async def index(qdrant, encoder) -> AsyncIterator[QdrantIndex]:
    index = _index()
    index.open()
    await index.verified_signatures("library-a")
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
) -> MemoryAtom:
    return MemoryAtom(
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


# ---- 对齐 ----


def _content_only(atom: MemoryAtom) -> None:
    atom.payload.content = "rewritten body that is not compiled into vectors"


def _policy(atom: MemoryAtom) -> None:
    atom.meta.access_policy = MemoryAccessPolicy(
        visibility=MemoryVisibility.PRIVATE, target_agent_id="someone"
    )


def _title(atom: MemoryAtom) -> None:
    atom.index.title = "evaluation cache location"


@pytest.mark.parametrize(
    ("change", "encodes", "projection_changes"),
    [(_content_only, 0, False), (_policy, 0, True), (_title, 1, False)],
    ids=["content-only", "projection-only", "vector-input"],
)
@pytest.mark.asyncio
async def test_alignment_rewrites_only_what_the_signatures_say_changed(
    index, encoder, change, encodes, projection_changes
):
    """正文不进向量输入时点不动；只改投影时不重新编码；向量输入变了才重新编码。"""
    atom = _memory("evaluation cache")
    await index.align(atom, None)
    before = await index.signature(atom.id)
    encoded = encoder.encodings

    change(atom)
    await index.align(atom, before)
    after = await index.signature(atom.id)

    assert encoder.encodings - encoded == encodes
    assert (after.projection != before.projection) is projection_changes
    assert (after.vector != before.vector) is bool(encodes)


@pytest.mark.asyncio
async def test_a_projection_change_reaches_the_prefilter(index):
    atom = _memory("evaluation cache")
    await index.align(atom, None)
    known = await index.signature(atom.id)

    _policy(atom)
    await index.align(atom, known)

    assert await _keys(index, "evaluation cache") == []


@pytest.mark.asyncio
async def test_a_missing_point_is_written_in_full(index, encoder):
    """点已经不在时，只改了投影也要完整写点。"""
    atom = _memory("evaluation cache")
    await index.align(atom, None)
    await index.delete(atom.id)

    _policy(atom)
    await index.align(atom, await index.signature(atom.id))

    assert await index.signature(atom.id) is not None
    assert await _keys(
        index, "evaluation cache", actor=ActorIdentity(user_id="test_user", agent_id="someone")
    ) == [atom.id]


@pytest.mark.asyncio
async def test_a_different_model_reencodes_points_with_the_old_signature(
    index, encoder, monkeypatch
):
    atom = _memory("evaluation cache")
    await index.align(atom, None)
    known = await index.signature(atom.id)
    encoded = encoder.encodings

    monkeypatch.setattr(QdrantIndex, "model_id", property(lambda self: "another-model"))
    await index.align(atom, known)

    assert encoder.encodings == encoded + 1
    assert (await index.signature(atom.id)).vector != known.vector


@pytest.mark.asyncio
async def test_deleting_a_missing_point_is_not_an_error(index):
    atom = _memory("evaluation cache")

    await index.delete(atom.id)

    assert await index.signature(atom.id) is None


# ---- 认领与核对 ----


@pytest.mark.asyncio
async def test_a_collection_of_another_library_is_left_untouched(index, qdrant):
    """另一座库认领的集合：未认领时不接管，换一个标识核对时整批拒绝，点保持原样。"""
    atom = _memory("evaluation cache")
    await index.align(atom, None)
    before = await index.signature(atom.id)
    other = _index()
    other.open()

    with pytest.raises(StorageOfflineError):
        await other.require_new()
    with pytest.raises(StorageOfflineError):
        await other.verified_signatures("library-b")
    await other.close()

    assert await qdrant.point_count(COLLECTION) == 1
    assert await index.signature(atom.id) == before


@pytest.mark.asyncio
async def test_a_lost_collection_is_recreated_for_the_same_binding(qdrant, encoder):
    index = _index()
    index.open()
    await index.require_new()

    assert await index.verified_signatures("library-a") == {}
    atom = _memory("evaluation cache")
    await index.align(atom, None)
    assert (await index.verified_signatures("library-a")).keys() == {atom.id}
    await index.close()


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
        await index.align(atom, None)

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
        await index.align(atom, None)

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
        await index.align(atom, None)

    keys = set(await _keys(index, "cache", filters))

    assert keys == {atoms[name].id for name in expected}


# ---- 故障 ----


def _qdrant_offline(qdrant, encoder) -> None:
    qdrant.offline = True


def _model_unavailable(qdrant, encoder) -> None:
    encoder.failing = True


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
        await index.align(_memory("evaluation cache"), None)

    assert caught.value.details["resource"] == resource
