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
from hivememory.core.errors import StorageOfflineError
from hivememory.core.models import (
    IndexLayer,
    MemoryAtom,
    MemoryType,
    PayloadLayer,
    WorkspaceMemoryKey,
)
from hivememory.engines.lifecycle.engine import MemoryLifecycleEngine
from hivememory.engines.lifecycle.garbage_collector import create_garbage_collector
from hivememory.engines.lifecycle.models import EventType, MemoryEvent
from hivememory.engines.lifecycle.reinforcement import DynamicReinforcementEngine
from hivememory.engines.lifecycle.vitality import VitalityCalculator
from hivememory.patchouli.services.lifecycle import LifecycleFamiliar
from tests.helpers.memory import make_memory_metadata
from tests.helpers.memory_store import open_mid_term
from tests.helpers.workspace import make_identity_scope, make_workspace_identity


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

        vitality = VitalityCalculator(VitalityCalculatorConfig())
        reinforcement = DynamicReinforcementEngine(
            mid_term=mid_term,
            vitality_calculator=vitality,
            config=ReinforcementEngineConfig(enable_event_history=True),
        )
        garbage_collector = create_garbage_collector(
            mid_term=mid_term,
            config=GarbageCollectorConfig(low_watermark=20.0, batch_size=10),
        )
        engine = MemoryLifecycleEngine(
            mid_term=mid_term,
            vitality_calculator=vitality,
            reinforcement_engine=reinforcement,
            garbage_collector=garbage_collector,
        )
        yield engine, stack, patch_calls


@pytest.mark.asyncio
async def test_reinforcement_updates_mid_term_memory(lifecycle_stack):
    engine, stack, patch_calls = lifecycle_stack
    memory = _make_memory()
    await stack.store.upsert(memory)

    result = await engine.record_citation(
        _identity_scope().workspace_identity, memory.id, source="integration"
    )
    updated = await stack.store.get(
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
async def test_revive_memory_uses_the_supplied_workspace_and_string_id(lifecycle_stack):
    """相同 ID 在另一个 Workspace 无法复活，指定正确归属后可读回完整内容。"""
    engine, stack, _ = lifecycle_stack
    familiar = LifecycleFamiliar(lifecycle_engine=engine, mid_term=stack.store)
    memory = _make_memory(vitality_score=10.0)
    await stack.store.upsert(memory)
    await stack.store.archive(_key(memory))

    other = make_workspace_identity(owner_user_id="user1", workspace_id="other")
    with pytest.raises(ValueError, match="not found among dormant memories"):
        await familiar.revive_memory(str(memory.id), belong_to=other)
    assert await stack.store.is_archived(_key(memory)) is True

    await familiar.revive_memory(str(memory.id), belong_to=memory.workspace_identity)

    revived = await stack.store.get_by_key(_key(memory))
    assert (revived.index.title, revived.index.tags, revived.payload.content) == (
        "Test",
        ["test"],
        "content",
    )
    assert await stack.store.is_archived(_key(memory)) is False


@pytest.mark.asyncio
async def test_gardening_archives_low_vitality_memory_even_when_index_offline(lifecycle_stack):
    """对账失败仍能完成回收，休眠与保留的记忆都以同一份记录系统为准。"""
    engine, stack, _ = lifecycle_stack
    familiar = LifecycleFamiliar(lifecycle_engine=engine, mid_term=stack.store)
    low = _make_memory("low", vitality_score=5.0)
    high = _make_memory("high", vitality_score=90.0)
    await stack.store.upsert(low)
    await stack.store.upsert(high)
    engine.vitality_calculator.calculate = lambda memory: (5.0 if memory.id == low.id else 90.0)
    stack.index.fail_with = StorageOfflineError(details={"operation": "test"})

    result = await familiar.run_gardening_once()

    assert result["archived_count"] == 1
    assert await stack.store.is_archived(_key(low)) is True
    assert [atom.id for atom in await stack.store.list_all_for_maintenance()] == [high.id]


@pytest.mark.asyncio
async def test_event_history_is_exposed(lifecycle_stack):
    engine, stack, _ = lifecycle_stack
    memory = _make_memory()
    await stack.store.upsert(memory)

    await engine.record_event(
        _identity_scope().workspace_identity,
        MemoryEvent(event_type=EventType.CITATION, memory_id=memory.id, source="integration"),
    )

    history = engine.get_event_history(memory.id)
    assert len(history) == 1
    assert history[0].event_type == EventType.CITATION
