"""针对 Patchouli 记忆边界上生命周期组件的集成测试。"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import pytest
import pytest_asyncio

from hivememory.config.patchouli import (
    GarbageCollectorConfig,
    ReinforcementEngineConfig,
    VitalityCalculatorConfig,
)
from hivememory.core.models import (
    IndexLayer,
    MemoryAtom,
    MemoryType,
    PayloadLayer,
    WorkspaceMemoryKey,
)
from hivememory.engines.lifecycle.engine import MemoryLifecycleEngine
from hivememory.engines.lifecycle.garbage_collector import PeriodicGarbageCollector
from hivememory.engines.lifecycle.models import EventType, MemoryEvent
from hivememory.engines.lifecycle.reinforcement import DynamicReinforcementEngine
from hivememory.engines.lifecycle.vitality import VitalityCalculator
from hivememory.memory_library import MemoryLibrary, ShortTermMemoryStore
from hivememory.memory_library.agent_profiles import AgentProfileStore
from hivememory.memory_library.short_term.jsonl_storage import JsonlShortTermStorage
from tests.helpers.memory import make_memory_metadata
from tests.helpers.memory_store import open_mid_term
from tests.helpers.workspace import make_identity_scope


def _identity_scope():
    return make_identity_scope(user_id="user1", agent_id="agent1")


def _key(memory: MemoryAtom) -> WorkspaceMemoryKey:
    return WorkspaceMemoryKey(
        workspace_identity=memory.workspace_identity,
        memory_id=memory.id,
    )


def _make_memory(title: str = "Test", vitality_score: float = 50.0) -> MemoryAtom:
    return MemoryAtom(
        id=uuid4(),
        meta=make_memory_metadata(
            source_agent_id="agent1",
            user_id="user1",
            confidence_score=0.8,
            vitality_score=vitality_score,
        ),
        index=IndexLayer(
            title=title,
            summary=f"Summary for {title} with enough length",
            tags=["test"],
            memory_type=MemoryType.FACT,
        ),
        payload=PayloadLayer(content="content"),
    )


@pytest_asyncio.fixture
async def lifecycle_stack(tmp_path):
    """真实中期存储（记录系统 + 内存索引替身）上的生命周期引擎；记录 patch 的字段集合。"""
    async with open_mid_term(tmp_path) as stack:
        mid_term = stack.store
        patch_calls: list[tuple[WorkspaceMemoryKey, dict[str, Any]]] = []
        real_patch = mid_term.patch_payload

        async def recording_patch(key, patch):
            patch_calls.append((key, dict(patch)))
            return await real_patch(key, patch)

        mid_term.patch_payload = recording_patch  # type: ignore[method-assign]
        memory_library = MemoryLibrary(
            agent_profiles=AgentProfileStore(tmp_path / "agent_profiles"),
            short_term=ShortTermMemoryStore(JsonlShortTermStorage(tmp_path / "topics")),
            mid_term=mid_term,
        )

        vitality = VitalityCalculator(VitalityCalculatorConfig())
        reinforcement = DynamicReinforcementEngine(
            mid_term=mid_term,
            vitality_calculator=vitality,
            config=ReinforcementEngineConfig(enable_event_history=True),
        )
        garbage_collector = PeriodicGarbageCollector(
            memory_library=memory_library,
            config=GarbageCollectorConfig(low_watermark=20.0, batch_size=10),
        )
        engine = MemoryLifecycleEngine(
            mid_term=mid_term,
            vitality_calculator=vitality,
            reinforcement_engine=reinforcement,
            garbage_collector=garbage_collector,
        )
        yield engine, memory_library, patch_calls


@pytest.mark.asyncio
async def test_reinforcement_updates_mid_term_memory(lifecycle_stack):
    engine, memory_library, patch_calls = lifecycle_stack
    memory = _make_memory()
    await memory_library.mid_term.upsert(memory)

    result = await engine.record_citation(
        _identity_scope().workspace_identity, memory.id, source="integration"
    )
    updated = await memory_library.mid_term.get(
        _identity_scope().workspace_identity, memory.id, from_actor=_identity_scope().actor_identity
    )

    assert result.event_type == EventType.CITATION
    assert updated.meta.lifecycle.access_count == 1
    assert updated.meta.lifecycle.vitality_score >= result.previous_vitality
    # CITATION 经受限 patch 持久化，只提交本事件授权的 lifecycle 字段
    assert len(patch_calls) == 1
    key, patch = patch_calls[0]
    assert key == _key(memory)
    assert set(patch) == {
        "meta.lifecycle.access_count",
        "meta.lifecycle.last_accessed_at",
        "meta.lifecycle.event_vitality_boost",
        "meta.lifecycle.vitality_score",
        "meta.lifecycle.decay_anchor_at",
    }
    assert patch["meta.lifecycle.access_count"] == 1


@pytest.mark.asyncio
async def test_memory_library_archive_and_revive_switch_memory_state(lifecycle_stack):
    """归档使记忆休眠、读不到；复活后回到活跃且内容完整。"""
    _, memory_library, _ = lifecycle_stack
    memory = _make_memory(vitality_score=10.0)
    await memory_library.mid_term.upsert(memory)

    await memory_library.archive(_key(memory))

    assert (
        await memory_library.mid_term.get(
            _identity_scope().workspace_identity,
            memory.id,
            from_actor=_identity_scope().actor_identity,
        )
        is None
    )
    assert await memory_library.is_archived(_key(memory)) is True

    await memory_library.revive(_identity_scope().workspace_identity, memory.id)

    revived = await memory_library.mid_term.get(
        _identity_scope().workspace_identity,
        memory.id,
        from_actor=_identity_scope().actor_identity,
    )
    assert (revived.index.title, revived.index.tags, revived.payload.content) == (
        "Test",
        ["test"],
        "content",
    )
    assert await memory_library.is_archived(_key(memory)) is False


@pytest.mark.asyncio
async def test_garbage_collection_archives_low_vitality_memory(lifecycle_stack):
    engine, memory_library, _ = lifecycle_stack
    low = _make_memory("low", vitality_score=5.0)
    high = _make_memory("high", vitality_score=90.0)
    await memory_library.mid_term.upsert(low)
    await memory_library.mid_term.upsert(high)
    engine.vitality_calculator.calculate = lambda memory: (5.0 if memory.id == low.id else 90.0)

    archived = await engine.run_garbage_collection(force=True)

    assert archived == 1
    assert await memory_library.is_archived(_key(low)) is True
    assert (
        await memory_library.mid_term.get(
            _identity_scope().workspace_identity,
            high.id,
            from_actor=_identity_scope().actor_identity,
        )
        is not None
    )


@pytest.mark.asyncio
async def test_event_history_is_exposed(lifecycle_stack):
    engine, memory_library, _ = lifecycle_stack
    memory = _make_memory()
    await memory_library.mid_term.upsert(memory)

    await engine.record_event(
        _identity_scope().workspace_identity,
        MemoryEvent(event_type=EventType.CITATION, memory_id=memory.id, source="integration"),
    )

    history = engine.get_event_history(memory.id)
    assert len(history) == 1
    assert history[0].event_type == EventType.CITATION
