"""
LifecycleFamiliar 单元测试

测试覆盖:
- run_gardening_once: 全局维护调度器入口（先对账向量索引、编排合约 + 失败交给调度器）
- record_hit: 字符串 ID 归一化为 UUID
"""

from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

import pytest

from hivememory.core.errors import StorageOfflineError
from hivememory.core.models import (
    IndexLayer,
    MemoryAtom,
    MemoryType,
    PayloadLayer,
    WorkspaceMemoryKey,
)
from hivememory.memory_library import MemoryLibrary
from hivememory.patchouli.services.lifecycle import LifecycleFamiliar
from tests.helpers.memory import make_memory_metadata
from tests.helpers.memory_store import open_mid_term
from tests.helpers.workspace import make_identity_scope


class TestLifecycleFamiliar:
    """LifecycleFamiliar 完整测试套件"""

    def _make_familiar(self, lifecycle=None, memory_lib=None):
        lifecycle = lifecycle or Mock()
        if memory_lib is None:
            memory_lib = Mock()
            memory_lib.reconcile_index = AsyncMock()
        return LifecycleFamiliar(
            lifecycle_engine=lifecycle,
            memory_library=memory_lib,
        )

    @pytest.mark.asyncio
    async def test_run_gardening_once_delegates_to_lifecycle_engine(self):
        lifecycle = Mock()
        lifecycle.run_garbage_collection = AsyncMock(return_value=3)
        familiar = self._make_familiar(lifecycle=lifecycle)

        result = await familiar.run_gardening_once()

        assert result["archived_count"] == 3
        lifecycle.run_garbage_collection.assert_awaited_once_with(force=False)

    @pytest.mark.asyncio
    async def test_run_gardening_once_reconciles_the_vector_index_first(self, tmp_path):
        """运行期索引同步失败留下的缺口在下一次维护时补齐。"""
        lifecycle = Mock()
        lifecycle.run_garbage_collection = AsyncMock(return_value=0)
        memory = MemoryAtom(
            meta=make_memory_metadata(source_agent_id="a1", user_id="u1"),
            index=IndexLayer(title="t", summary="summary", memory_type=MemoryType.FACT),
            payload=PayloadLayer(content="c"),
        )
        key = WorkspaceMemoryKey(workspace_identity=memory.workspace_identity, memory_id=memory.id)
        async with open_mid_term(tmp_path) as stack:
            stack.index.fail_with = StorageOfflineError(details={"operation": "test"})
            await stack.store.upsert(memory)
            stack.index.fail_with = None
            familiar = self._make_familiar(
                lifecycle=lifecycle,
                memory_lib=MemoryLibrary(
                    short_term=Mock(), mid_term=stack.store, agent_profiles=Mock()
                ),
            )

            await familiar.run_gardening_once()

            assert key in stack.index.points

    @pytest.mark.asyncio
    async def test_run_gardening_once_propagates_failure_to_scheduler(self):
        """整理失败不能被吞成成功结果，否则调度器只会发出 completed。"""
        lifecycle = Mock()
        lifecycle.run_garbage_collection = AsyncMock(side_effect=RuntimeError("GC failed"))
        familiar = self._make_familiar(lifecycle=lifecycle)

        with pytest.raises(RuntimeError, match="GC failed"):
            await familiar.run_gardening_once()

    @pytest.mark.asyncio
    async def test_normalize_uuid_converts_string_to_uuid(self):
        lifecycle = Mock()
        lifecycle.record_hit = AsyncMock()
        familiar = self._make_familiar(lifecycle=lifecycle)
        uuid_obj = uuid4()
        str_id = str(uuid_obj)

        await familiar.record_hit(
            str_id,
            belong_to=make_identity_scope(user_id="u1", agent_id="a1").workspace_identity,
        )

        call_args = lifecycle.record_hit.call_args
        assert call_args[0][0].workspace_id == "main_workspace"
        assert isinstance(call_args[0][1], UUID)
        assert str(call_args[0][1]) == str_id
