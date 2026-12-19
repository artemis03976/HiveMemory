"""Patchouli 局部路由绑定：当前挂载的绑定与保留的中期记忆、记忆生成绑定合起来，覆盖除旧话题路由
之外每条声明的局部路由；旧话题路由的实现随话题系统接入不再装配，没有绑定。短期记忆的三条路由在四种
启动结果下选出的绑定（真实方法或拒绝函数）都按路由声明检查参数类型；范围序列为空、首末位置不成立或
段与段不相接时都先报 ``ValueError``。"""

from unittest.mock import Mock

import pytest

from hivememory.components.bus.arguments import RouteArgumentError
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.runtime.bus import PatchouliBus
from hivememory.patchouli.runtime.route_bindings import (
    build_memory_route_bindings,
    build_patchouli_route_bindings,
    build_short_term_route_bindings,
)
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
    memory = {route for route, _handler in build_memory_route_bindings(runtime)}

    assert mounted | memory == set(PatchouliLocalRoutes.ALL) - _UNBOUND_TOPIC_ROUTES


def _assembled(state: str) -> Mock:
    """按启动结果给出运行时替身：没有装配、库没有打开、没有写作者，或可以写作。"""
    short_term = Mock(opened=state != "storage-unavailable")
    return Mock(
        short_term_runtime=None if state == "disabled" else short_term,
        topic_writer=None if state == "writer-unavailable" else Mock(),
        local_bus=Mock(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state", ["disabled", "storage-unavailable", "writer-unavailable", "writable"]
)
async def test_short_term_bindings_keep_the_declared_arguments(state):
    bus = PatchouliBus()
    for bound_route, handler in build_short_term_route_bindings(_assembled(state)):
        bus.register(bound_route, handler)
    workspace = make_workspace_identity()

    for route in (
        PatchouliLocalRoutes.SHORT_TERM_GET_SCHEDULED_UNTIL,
        PatchouliLocalRoutes.SHORT_TERM_RETRY_FAILED_PROGRESS,
    ):
        with pytest.raises(RouteArgumentError):
            await bus.request(route, "A", belong_to="main_workspace")
    enqueue = PatchouliLocalRoutes.SHORT_TERM_ENQUEUE_PROGRESS
    with pytest.raises(RouteArgumentError):
        await bus.request(enqueue, "A", [(1, 3)], belong_to=workspace)
    for ranges in ((), ((0, 3),), ((5, 3),), ((1, 3), (5, 6))):
        with pytest.raises(ValueError):
            await bus.request(enqueue, "A", ranges, belong_to=workspace)
