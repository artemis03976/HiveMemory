"""生命周期垃圾回收器的单元测试。"""

from unittest.mock import Mock
from uuid import uuid4

import pytest

from hivememory.config.patchouli import GarbageCollectorConfig
from hivememory.core.models import (
    IndexLayer,
    MemoryAtom,
    MemoryType,
    PayloadLayer,
    WorkspaceMemoryKey,
)
from hivememory.engines.lifecycle.garbage_collector import PeriodicGarbageCollector
from tests.helpers.memory import make_memory_metadata


def _make_memory(
    title: str,
    vitality_score: float | None,
    memory_type: MemoryType = MemoryType.FACT,
) -> MemoryAtom:
    return MemoryAtom(
        id=uuid4(),
        meta=make_memory_metadata(
            source_agent_id="a",
            user_id="u",
            vitality_score=vitality_score,
            confidence_score=0.8,
        ),
        index=IndexLayer(
            title=title,
            summary=f"summary for {title}",
            tags=[],
            memory_type=memory_type,
        ),
        payload=PayloadLayer(content="content"),
    )


def _key(memory: MemoryAtom) -> WorkspaceMemoryKey:
    return WorkspaceMemoryKey(
        workspace_identity=memory.workspace_identity,
        memory_id=memory.id,
    )


class _MidTerm:
    """按归档顺序记录进入休眠的记忆，保留重复归档以便识别漏掉的检查。"""

    def __init__(self):
        self.archived: list[WorkspaceMemoryKey] = []

    async def is_archived(self, key: WorkspaceMemoryKey) -> bool:
        return key in self.archived

    async def archive(self, key: WorkspaceMemoryKey) -> None:
        self.archived.append(key)


class TestPeriodicGarbageCollector:
    def setup_method(self):
        self.mid_term = _MidTerm()
        self.config = GarbageCollectorConfig(
            low_watermark=20.0,
            batch_size=10,
        )
        self.gc = PeriodicGarbageCollector(
            mid_term=self.mid_term,
            config=self.config,
        )
        self.low_vitality_memory = _make_memory("Low", 10.0)
        self.high_vitality_memory = _make_memory("High", 90.0)

    def test_scan_candidates(self):
        candidates = self.gc.scan_candidates(
            [self.low_vitality_memory, self.high_vitality_memory],
            vitality_threshold=20.0,
        )

        assert candidates == [_key(self.low_vitality_memory)]

    def test_scan_candidates_uses_default_threshold(self):
        candidates = self.gc.scan_candidates([self.low_vitality_memory])

        assert candidates == [_key(self.low_vitality_memory)]

    def test_scan_candidates_sorts_lowest_first(self):
        lower = _make_memory("Lower", 5.0)
        higher = _make_memory("Higher", 15.0)

        candidates = self.gc.scan_candidates([higher, lower])

        assert candidates == [_key(lower), _key(higher)]

    def test_scan_candidates_never_selects_user_profile_memories(self):
        profile = _make_memory("Profile", 5.0, memory_type=MemoryType.USER_PROFILE)

        candidates = self.gc.scan_candidates([profile, self.low_vitality_memory])

        assert candidates == [_key(self.low_vitality_memory)]

    def test_scan_candidates_skips_missing_vitality(self):
        missing = Mock()
        missing.id = uuid4()
        missing.meta.lifecycle.vitality_score = None

        candidates = self.gc.scan_candidates([missing])

        assert candidates == []

    @pytest.mark.asyncio
    async def test_collect_archives_candidates(self):
        archived = await self.gc.collect([self.low_vitality_memory])

        assert archived == 1
        assert self.mid_term.archived == [_key(self.low_vitality_memory)]

    @pytest.mark.asyncio
    async def test_collect_skips_already_archived(self):
        key = _key(self.low_vitality_memory)
        await self.mid_term.archive(key)

        archived = await self.gc.collect([self.low_vitality_memory])

        assert archived == 0
        assert self.mid_term.archived == [key]
        assert self.gc.get_stats()["total_skipped"] == 1

    @pytest.mark.asyncio
    async def test_collect_respects_batch_size(self):
        memories = [_make_memory(f"M{i}", 15.0) for i in range(20)]

        archived = await self.gc.collect(memories, batch_size=10)

        assert archived == 10

    @pytest.mark.asyncio
    async def test_collect_no_candidates(self):
        archived = await self.gc.collect([])

        assert archived == 0

    def test_get_stats(self):
        stats = self.gc.get_stats()

        assert "last_run" in stats
        assert "total_scanned" in stats
        assert "total_archived" in stats
        assert "total_skipped" in stats
        assert "runs_count" in stats

    @pytest.mark.asyncio
    async def test_reset_stats(self):
        await self.gc.collect([self.low_vitality_memory])
        assert self.gc.get_stats()["total_scanned"] == 1

        self.gc.reset_stats()

        stats = self.gc.get_stats()
        assert stats["total_scanned"] == 0
        assert stats["total_archived"] == 0
        assert stats["runs_count"] == 0

    @pytest.mark.asyncio
    async def test_collect_updates_stats(self):
        await self.gc.collect([self.low_vitality_memory, self.high_vitality_memory])

        stats = self.gc.get_stats()
        assert isinstance(stats["last_run"], str)
        assert stats["total_scanned"] == 2
        assert stats["total_archived"] == 1
        assert stats["runs_count"] == 1

    @pytest.mark.asyncio
    async def test_collect_with_custom_threshold(self):
        medium_vitality_memory = _make_memory("Medium", 30.0)

        archived = await self.gc.collect(
            [medium_vitality_memory],
            batch_size=10,
            vitality_threshold=50.0,
        )

        assert archived == 1
