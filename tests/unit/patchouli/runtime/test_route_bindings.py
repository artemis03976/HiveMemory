"""Patchouli 局部路由绑定：当前挂载的绑定、短期记忆写作的绑定与保留的中期记忆、记忆生成绑定合起来，
覆盖除旧话题路由之外每条声明的局部路由；旧话题路由的实现随话题系统接入不再装配，没有绑定。"""

from unittest.mock import Mock

from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.runtime.route_bindings import (
    build_memory_route_bindings,
    build_patchouli_route_bindings,
    build_short_term_route_bindings,
)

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
    short_term = {route for route, _handler in build_short_term_route_bindings(Mock())}
    memory = {route for route, _handler in build_memory_route_bindings(runtime)}

    assert mounted | short_term | memory == set(PatchouliLocalRoutes.ALL) - _UNBOUND_TOPIC_ROUTES
