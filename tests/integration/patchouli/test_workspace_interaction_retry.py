"""交互提交队列在真实感知链路中的集成测试：retry。

测试驱动 InteractionSubmissionQueue、真实 InteractionSubmissionHandler 与
PerceptionFamiliar（Engine + WorkingSet + Store）。retry 在调用感知之前注入确定性
的瞬态错误。
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from hivememory.components.work_queue import (
    QueuePolicy,
    WorkState,
)
from hivememory.config.patchouli import PerceptionEngineConfig
from hivememory.core.protocol.models import InteractionPayload
from hivememory.engines.perception.memory_perception_engine import MemoryPerceptionEngine
from hivememory.memory_library.short_term.jsonl_storage import JsonlShortTermStorage
from hivememory.memory_library.short_term.store import ShortTermMemoryStore
from hivememory.patchouli.contracts.errors import TopicBusyError
from hivememory.patchouli.control.interaction_submission import (
    InteractionSubmission,
    InteractionSubmissionQueue,
)
from hivememory.patchouli.services.perception import PerceptionFamiliar
from hivememory.patchouli.services.topic_working_set import TopicWorkingSet
from tests.helpers.sessions import make_interaction_payload
from tests.helpers.topics import make_topic_services
from tests.helpers.workspace import make_identity_scope


def _payload(message: str = "retry question") -> InteractionPayload:
    """构造不可变的结构化交互载荷。"""
    return make_interaction_payload(message, f"answer:{message}")


def _build_familiar(store: ShortTermMemoryStore) -> PerceptionFamiliar:
    """真实感知编排，不写进展记录、也不命名。"""
    return make_topic_services(
        engine=MemoryPerceptionEngine(config=PerceptionEngineConfig()),
        store=store,
        working_set=TopicWorkingSet(max_resident=4),
        bus=Mock(request=AsyncMock(return_value=None)),
        config=SimpleNamespace(settle_after_seconds=900),
    ).perception


def _queue_policy() -> QueuePolicy:
    """为 retry 场景提供短而确定的队列策略。"""
    return QueuePolicy(
        capacity=4,
        max_concurrency=1,
        ordered_by_key=True,
        cancellable=False,
        timeout_seconds=1,
        max_attempts=2,
        terminal_retention=8,
    )


@pytest.mark.asyncio
async def test_interaction_retry_preserves_workspace_and_applies_block_once(tmp_path):
    """捕获 retry 丢失 scope、写错 Workspace 或重复写入 block 的缺陷。"""
    store = ShortTermMemoryStore(JsonlShortTermStorage(tmp_path / "topics"))
    familiar = _build_familiar(store)

    scope = make_identity_scope(
        user_id="u-retry",
        agent_id="agent-a",
        workspace_id="isolation_workspace",
    )
    other_scope = make_identity_scope(
        user_id="u-retry",
        agent_id="agent-a",
        workspace_id="main_workspace",
    )
    attempts: list[tuple[int, object]] = []

    async def submit_with_one_transient_failure(
        payload,
        *,
        belong_to,
        from_actor,
        target_topic_id,
        interaction_id,
        asset_refs=(),
    ):
        attempts.append((len(attempts) + 1, belong_to))
        if len(attempts) == 1:
            raise TopicBusyError("retry once")
        return await familiar.receive_interaction(
            payload,
            belong_to=belong_to,
            from_actor=from_actor,
            target_topic_id=target_topic_id,
            interaction_id=interaction_id,
        )

    queue = InteractionSubmissionQueue(
        submit_with_one_transient_failure,
        policy=_queue_policy(),
    )
    submission = InteractionSubmission(
        belong_to=scope.workspace_identity,
        from_actor=scope.actor_identity,
        interaction_id="interaction-workspace-retry",
        payload=_payload(),
        requested_topic_id="NEW_TOPIC",
        ordering_key="topic:workspace-retry",
        origin="active_chat",
        correlation={"turn_id": "turn-workspace-retry"},
    )

    try:
        await queue.start()
        receipt = await queue.submit(submission)
        outcome = await queue.wait(receipt, timeout=2)
    finally:
        await queue.stop()

    assert outcome.state is WorkState.SUCCEEDED
    assert isinstance(outcome.topic_id, str)
    assert [attempt for attempt, _ in attempts] == [1, 2]
    assert [attempt_scope for _, attempt_scope in attempts] == [scope.workspace_identity] * 2

    stored = store.get(scope.workspace_identity, outcome.topic_id)
    assert stored.topic_id == outcome.topic_id
    assert [block.user_message for block in stored.interactions] == ["retry question"]
    assert store.list_by_workspace(other_scope.workspace_identity) == []
