"""TopicPublicApi：谁可以交付一轮交互，以及交给使魔的归属。"""

from __future__ import annotations

import pytest

from hivememory.components.bus.async_bus import AsyncSystemBus
from hivememory.core.constants import SYSTEM_AGENT_ID
from hivememory.core.errors import OperationDeniedError
from hivememory.core.models import ActorIdentity, IdentityScope, Interaction, WorkspaceIdentity
from hivememory.patchouli.application.topics import TopicPublicApi
from hivememory.patchouli.contracts import InteractionReceipt
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from tests.helpers.topics import TOPIC_A, make_interaction
from tests.helpers.workspace import make_workspace_identity

WORKSPACE = make_workspace_identity(owner_user_id="owner")


class _Familiar:
    """记下收到的归属。"""

    def __init__(self) -> None:
        self.received_for: list[WorkspaceIdentity] = []

    async def receive(
        self, *, belong_to: WorkspaceIdentity, requested_topic_id: str, interaction: Interaction
    ) -> InteractionReceipt:
        self.received_for.append(belong_to)
        return InteractionReceipt(interaction.interaction_id, requested_topic_id, 1, 10.0, True)


@pytest.fixture
def familiar() -> _Familiar:
    return _Familiar()


@pytest.fixture
def api(familiar) -> TopicPublicApi:
    bus = AsyncSystemBus()
    bus.register(PatchouliLocalRoutes.TOPIC_RECEIVE, familiar.receive)
    return TopicPublicApi(bus)


@pytest.mark.asyncio
async def test_turn_belongs_to_the_workspace_of_the_operation(api, familiar):
    """归属取自这次操作，与交互中参与者的用户无关。"""
    receipt = await api.receive_interaction(
        identity_scope=IdentityScope(
            actor_identity=ActorIdentity(user_id="owner", agent_id=SYSTEM_AGENT_ID),
            workspace_identity=WORKSPACE,
        ),
        requested_topic_id=TOPIC_A,
        interaction=make_interaction("i1"),
    )

    assert receipt == InteractionReceipt("i1", TOPIC_A, 1, 10.0, True)
    assert familiar.received_for == [WORKSPACE]


@pytest.mark.parametrize(
    "actor",
    [
        ActorIdentity(user_id="owner", agent_id="reviewer"),
        ActorIdentity(user_id="someone", agent_id=SYSTEM_AGENT_ID),
    ],
    ids=["participating-agent", "system-of-another-user"],
)
@pytest.mark.asyncio
async def test_only_the_system_of_the_owner_may_deliver(api, familiar, actor):
    """参与这一轮的 Agent 也不能自己交付；拒绝之后使魔没有收到请求。"""
    with pytest.raises(OperationDeniedError) as caught:
        await api.receive_interaction(
            identity_scope=IdentityScope(actor_identity=actor, workspace_identity=WORKSPACE),
            requested_topic_id=TOPIC_A,
            interaction=make_interaction("i1"),
        )

    assert caught.value.details == {"reason": "root_required"}
    assert familiar.received_for == []
