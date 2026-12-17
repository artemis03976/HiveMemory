"""一轮交互的重发：root 提交入口与 Patchouli 的话题服务经全局总线协作，Gateway 以计数替身代替。

被测对象：``RootInteractionService`` 与 Patchouli 的交互提交、话题管理服务（经本地总线连到真实的话题
使魔与话题线程，话题时间线在临时目录中），访问登记按生产方式认证系统的 root 工作 actor。“重启”
关闭话题线程后在同一目录重新打开。
保护的契约：
- 已经知道归属的一轮不再路由：重启之后原样重发返回原来的话题，不再新增，Gateway 只调用过一次；
- 同一标识同时提交只新增一次，两次都得到同一个话题；
- 重发时路由建议不同不算冲突，仍返回原来的话题；已经写成之后改了交互内容报告冲突，首次的记录保留；
- 另一个 Workspace 查不到这一轮的归属，以同一标识提交也只写进自己的 Workspace。
"""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack

import pytest

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.core.constants import SYSTEM_AGENT_ID
from hivememory.core.errors import TopicConflictError
from hivememory.core.models import ActorIdentity
from hivememory.core.protocol.gateway import (
    GatewayDecision,
    GatewayDecisionOutcome,
    IntentType,
    RetrievalPlan,
)
from hivememory.gateway.contracts import GatewayPublicRoutes
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.workspace.capability.root.interaction import RootInteractionService
from hivememory.workspace.capability.root.passive_routing import PassiveTurnRouting
from tests.helpers.sessions import make_interaction_payload
from tests.helpers.topics import open_topic_services
from tests.helpers.workspace import (
    make_access_composition,
    make_actor_access_record,
    make_identity_scope,
    make_workspace_identity,
)

_PARTICIPANT = ActorIdentity(user_id="u1", agent_id="claude_code")
_MAIN = make_workspace_identity(owner_user_id="u1", workspace_id="main_workspace")
_OTHER = make_workspace_identity(owner_user_id="u1", workspace_id="other_workspace")


class _CountingGateway:
    """PASSIVE_MEMORY 路由替身：总是选择新开，记下被调用的次数。"""

    def __init__(self) -> None:
        self.calls = 0

    async def process(self, **_kwargs):
        self.calls += 1
        return GatewayDecisionOutcome(
            decision=GatewayDecision(
                target_topic_id="NEW_TOPIC",
                rewritten_query="",
                intent_type=IntentType.CHAT,
                retrieval_plan=RetrievalPlan(),
            )
        )


@pytest.fixture
def composition():
    return make_access_composition(
        [
            make_actor_access_record(owner_user_id="u1", agent_id=SYSTEM_AGENT_ID),
            make_actor_access_record(
                owner_user_id="u1", workspace_id="other_workspace", agent_id=SYSTEM_AGENT_ID
            ),
        ],
        default_workspace=_MAIN,
    )


async def _start(tmp_path, bus: GlobalSystemBus) -> AsyncExitStack:
    """在全局总线上挂出 Patchouli 的话题公开路由；返回的栈关闭时卸下路由并关闭话题线程。"""
    stack = AsyncExitStack()
    services = await stack.enter_async_context(open_topic_services(tmp_path / "topics"))
    routes = {
        PatchouliRoutes.INTERACTION_SUBMIT: services.submissions.submit_interaction,
        PatchouliRoutes.TOPIC_OF_INTERACTION: services.topics.topic_of_interaction,
        PatchouliRoutes.PREPARE_TOPIC: services.topics.prepare_topic,
        PatchouliRoutes.TOPIC_GET_DATA: services.topics.get_topic_data,
    }
    for route, handler in routes.items():
        bus.register(route, handler)
        stack.callback(bus.unregister, route)
    return stack


async def _submit(
    composition, root, *, interaction_id="I1", message="比较两套方案", topic=None, workspace=_MAIN
):
    actor = await composition.authenticate_system(workspace=workspace)
    return await root.submit_interaction(
        target_workspace=workspace,
        participant=_PARTICIPANT,
        payload=make_interaction_payload(message, "回答"),
        interaction_id=interaction_id,
        session_id="session-1",
        origin="import_bus",
        topic=topic if topic is not None else PassiveTurnRouting(message=message),
        actor=actor,
    )


def _root(bus: GlobalSystemBus, composition) -> RootInteractionService:
    return RootInteractionService(
        bus, operation_authorizer=composition.authorizer, gateway_request_timeout_ms=1000
    )


@pytest.mark.asyncio
async def test_a_resend_after_restart_is_not_routed_again(tmp_path, composition):
    bus = GlobalSystemBus()
    gateway = _CountingGateway()
    bus.register(GatewayPublicRoutes.PROCESS, gateway.process)
    root = _root(bus, composition)

    system = await _start(tmp_path, bus)
    try:
        first = await _submit(composition, root)
    finally:
        await system.aclose()
    system = await _start(tmp_path, bus)
    try:
        resent = await _submit(composition, root)
    finally:
        await system.aclose()

    assert (first.appended, first.new_topic) == (True, True)
    assert (resent.topic_id, resent.appended, resent.new_topic) == (first.topic_id, False, False)
    assert gateway.calls == 1


@pytest.mark.asyncio
async def test_concurrent_submissions_of_one_turn_add_it_once(tmp_path, composition):
    bus = GlobalSystemBus()
    bus.register(GatewayPublicRoutes.PROCESS, _CountingGateway().process)
    root = _root(bus, composition)
    system = await _start(tmp_path, bus)
    try:
        results = await asyncio.gather(_submit(composition, root), _submit(composition, root))
    finally:
        await system.aclose()

    assert len({result.topic_id for result in results}) == 1
    assert sorted(result.appended for result in results) == [False, True]


@pytest.mark.asyncio
async def test_a_different_route_is_not_a_conflict_but_different_content_is(tmp_path, composition):
    bus = GlobalSystemBus()
    bus.register(GatewayPublicRoutes.PROCESS, _CountingGateway().process)
    root = _root(bus, composition)
    system = await _start(tmp_path, bus)
    try:
        first = await _submit(composition, root)
        rerouted = await _submit(composition, root, topic="some-other-topic")
        with pytest.raises(TopicConflictError) as conflict:
            await _submit(composition, root, message="改过的问题")
        kept = await bus.request(
            PatchouliRoutes.TOPIC_GET_DATA,
            identity_scope=make_identity_scope(user_id="u1", agent_id=SYSTEM_AGENT_ID),
            topic_id=first.topic_id,
            recent_limit=5,
        )
    finally:
        await system.aclose()

    assert (rerouted.topic_id, rerouted.appended) == (first.topic_id, False)
    assert conflict.value.details["reason"] == "interaction_differs"
    assert [p.interaction.interaction_id for p in kept.interactions] == ["I1"]
    assert kept.interactions[0].interaction.turn_events[0].content == "比较两套方案"


@pytest.mark.asyncio
async def test_another_workspace_neither_sees_nor_shares_the_turn(tmp_path, composition):
    bus = GlobalSystemBus()
    bus.register(GatewayPublicRoutes.PROCESS, _CountingGateway().process)
    root = _root(bus, composition)
    system = await _start(tmp_path, bus)
    try:
        main = await _submit(composition, root)
        other_scope = make_identity_scope(
            user_id="u1", agent_id=SYSTEM_AGENT_ID, workspace_id="other_workspace"
        )
        unseen = await bus.request(
            PatchouliRoutes.TOPIC_OF_INTERACTION, identity_scope=other_scope, interaction_id="I1"
        )
        other = await _submit(composition, root, workspace=_OTHER)
    finally:
        await system.aclose()

    assert (main.appended, unseen) == (True, None)
    # 另一个 Workspace 里这一轮是第一次收下，写进它自己的话题。
    assert (other.appended, other.new_topic) == (True, True)
