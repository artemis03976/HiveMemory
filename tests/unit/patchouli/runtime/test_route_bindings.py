"""Patchouli 局部路由绑定：当前挂载的绑定与保留的中期记忆、记忆生成绑定合起来，覆盖除旧话题路由
之外每条声明的局部路由；旧话题路由的实现随话题系统接入不再装配，没有绑定。短期记忆按运行时给出的
不可用原因选出的绑定（运行时装配的短期使魔的方法，或按原因拒绝的函数）都按路由声明检查参数类型。"""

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
from hivememory.patchouli.services.short_term import ShortTermFamiliar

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


def _assembled(writable: bool) -> Mock:
    """运行时替身：能写时带装配好的短期使魔，不能写时带不可用原因。"""
    if not writable:
        return Mock(short_term_unavailable_reason="short_term_disabled", short_term=None)
    familiar = ShortTermFamiliar(runtime=Mock(), store=Mock(), topic_writer=Mock(), bus=Mock())
    return Mock(short_term_unavailable_reason=None, short_term=familiar)


@pytest.mark.asyncio
@pytest.mark.parametrize("writable", [False, True], ids=["rejected", "writable"])
async def test_short_term_bindings_keep_the_declared_arguments(writable):
    bus = PatchouliBus()
    for bound_route, handler in build_short_term_route_bindings(_assembled(writable)):
        bus.register(bound_route, handler)

    with pytest.raises(RouteArgumentError):
        await bus.request(
            PatchouliLocalRoutes.SHORT_TERM_GET_SCHEDULED_UNTIL, "A", belong_to="main_workspace"
        )
    with pytest.raises(RouteArgumentError):
        await bus.request(PatchouliLocalRoutes.SHORT_TERM_SUBMIT_PROGRESS_TASKS, [])
