"""Patchouli 局部路由绑定：当前挂载的绑定与保留的中期记忆、记忆生成绑定合起来，覆盖除旧话题路由
之外每条声明的局部路由；旧话题路由的实现随话题系统接入不再装配，没有绑定。"""

from unittest.mock import Mock

import pytest

from hivememory.core.models import IndexLayer, MemoryAtom, MemoryType, PayloadLayer
from hivememory.memory_library import MidTermMemoryStore
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.runtime.route_bindings import (
    build_memory_route_bindings,
    build_patchouli_route_bindings,
)
from tests.helpers.memory import make_memory_metadata
from tests.helpers.memory_store import open_mid_term
from tests.helpers.workspace import make_workspace_identity

_UNBOUND_TOPIC_ROUTES = {
    PatchouliLocalRoutes.TOPIC_GET,
    PatchouliLocalRoutes.TOPIC_GET_GENERATED_MEMORIES,
    PatchouliLocalRoutes.TOPIC_RECORD_GENERATED_MEMORIES,
    PatchouliLocalRoutes.TOPIC_FOLD,
    PatchouliLocalRoutes.TOPIC_RECORD_SETTLED,
    PatchouliLocalRoutes.TOPIC_SETTLE_AND_RETIRE,
    PatchouliLocalRoutes.TOPIC_DELETE,
}


def test_bindings_cover_every_declared_route_except_the_unbound_topic_routes():
    runtime = Mock()

    mounted = {route for route, _handler in build_patchouli_route_bindings(runtime, Mock())}
    bindings = build_memory_route_bindings(runtime, mid_term=Mock(spec=MidTermMemoryStore))
    memory = {route for route, _handler in bindings}

    assert mounted | memory == set(PatchouliLocalRoutes.ALL) - _UNBOUND_TOPIC_ROUTES


@pytest.mark.asyncio
async def test_memory_delete_removes_only_the_target_workspace_record(tmp_path):
    """删除路由按传入的归属定位记忆，返回记录系统实际删除的结果。"""
    memory = MemoryAtom(
        meta=make_memory_metadata(user_id="u1", workspace_id="research", source_agent_id="a1"),
        index=IndexLayer(title="Test", summary="Summary", memory_type=MemoryType.FACT),
        payload=PayloadLayer(content="content"),
    )
    other = make_workspace_identity(owner_user_id="u1", workspace_id="other")
    async with open_mid_term(tmp_path) as stack:
        await stack.store.upsert(memory)
        runtime = Mock()
        bindings = build_memory_route_bindings(runtime, mid_term=stack.store)
        delete = dict(bindings)[PatchouliLocalRoutes.MEMORY_DELETE]

        assert await delete(other, memory.id) is False
        assert await delete(memory.workspace_identity, memory.id) is True
        assert await delete(memory.workspace_identity, memory.id) is False
        assert await stack.store.list_all_for_maintenance() == []
