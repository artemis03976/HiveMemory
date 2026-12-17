"""InteractionSubmissionService / MemoryIntentSubmissionService 的单元测试。

被测对象：两个公开提交 API 的载荷语义（行为授权在 workspace 能力层完成，本层只接收
调用方传入的 ``IdentityScope``）：
- ``submit_interaction`` 经本地路由把一轮交给话题，归属取 scope，返回路由给出的结果；接收的语义
  （归属、重交、建题、命名）由话题使魔负责，本层只把失败交给调用方：没有交给话题线程（已满或
  正在停止接收）时以 ``InteractionAdmissionUnavailableError`` 拒绝，等待到期或话题存储没能确认
  写成时以 ``InteractionApplyUnavailableError`` 交回（存储故障带异常类名），冲突与目标不存在
  原样传出；
- ``submit_memory_intent`` 把中立意图转换为内部生成任务（出站载荷契约），
  确定性 alias 支持重试幂等；接纳后只携带独立归属与发起者。

本地总线是真实的 ``PatchouliBus``，话题路由由按场景构造的处理器回应。
"""

from __future__ import annotations

import asyncio

import pytest

from hivememory.core.constants import SYSTEM_AGENT_ID
from hivememory.core.errors import (
    ResourceNotFoundError,
    ResourceUnavailableError,
    StorageReadError,
    StorageWriteError,
    TopicConflictError,
)
from hivememory.core.models import IdentityScope
from hivememory.core.models.pending import UpdateFocus, WriteFocus
from hivememory.patchouli.application import (
    InteractionSubmissionService,
    MemoryIntentSubmissionService,
)
from hivememory.patchouli.contracts.errors import (
    InteractionAdmissionUnavailableError,
    InteractionApplyUnavailableError,
)
from hivememory.patchouli.contracts.interaction_submission import InteractionSubmitResult
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.contracts.memory_intent import MemoryIntent
from hivememory.patchouli.contracts.memory_tasks import (
    MemoryGenerationAdmission,
    MemoryGenerationAdmissionStatus,
    MemoryGenerationSource,
    MemoryGenerationTask,
)
from hivememory.patchouli.runtime.bus import PatchouliBus
from tests.helpers.sessions import make_interaction
from tests.helpers.workspace import make_identity_scope


def _run(coro):
    return asyncio.run(coro)


def _scope(workspace_id: str = "main_workspace") -> IdentityScope:
    return make_identity_scope(user_id="u1", agent_id="a1", workspace_id=workspace_id)


def _root_scope(workspace_id: str = "main_workspace") -> IdentityScope:
    """交互提交是系统级操作：授权点以 system 的 root 授权组装 scope。"""
    return make_identity_scope(user_id="u1", agent_id=SYSTEM_AGENT_ID, workspace_id=workspace_id)


# ---- 交互提交 ----


def _service_answering(handler) -> InteractionSubmissionService:
    bus = PatchouliBus()
    bus.register(PatchouliLocalRoutes.TOPIC_RECEIVE_INTERACTION, handler)
    return InteractionSubmissionService(bus=bus)


async def _submit(service: InteractionSubmissionService, **kwargs):
    return await service.submit_interaction(
        identity_scope=_root_scope(kwargs.pop("workspace_id", "other_workspace")),
        interaction=make_interaction("I1", "比较两套方案"),
        target_topic_id="NEW_TOPIC",
        origin="import_bus",
        **kwargs,
    )


def _raising(error: Exception):
    async def receive(interaction, target_topic_id, *, belong_to):
        raise error

    return receive


def test_the_turn_is_handed_to_the_scope_workspace_and_the_route_result_returned():
    received = []

    async def receive(interaction, target_topic_id, *, belong_to):
        received.append((interaction.interaction_id, target_topic_id, belong_to.workspace_id))
        return InteractionSubmitResult(
            interaction_id=interaction.interaction_id,
            topic_id="topic-real",
            appended=True,
            new_topic=True,
        )

    result = _run(_submit(_service_answering(receive)))

    assert received == [("I1", "NEW_TOPIC", "other_workspace")]
    assert (result.topic_id, result.appended, result.new_topic) == ("topic-real", True, True)


@pytest.mark.parametrize("reason", ["capacity_rejected", "shutting_down"])
def test_a_refused_handoff_is_reported_as_admission_unavailable(reason):
    refused = ResourceUnavailableError(details={"resource": "topic_thread", "reason": reason})

    with pytest.raises(InteractionAdmissionUnavailableError) as rejected:
        _run(_submit(_service_answering(_raising(refused))))

    assert rejected.value.details["reason"] == reason


def test_a_wait_that_runs_out_is_reported_as_apply_unavailable():
    async def receive(interaction, target_topic_id, *, belong_to):
        await asyncio.Event().wait()

    with pytest.raises(InteractionApplyUnavailableError) as unavailable:
        _run(_submit(_service_answering(receive), timeout_seconds=0.01))

    assert unavailable.value.details["reason"] == "wait_timeout"


@pytest.mark.parametrize(
    "error",
    [
        StorageWriteError("disk full", details={"stage": "append"}),
        StorageReadError("unreadable", details={"stage": "read"}),
        OSError("device lost"),
        ResourceUnavailableError(details={"resource": "topic_store", "reason": "busy"}),
    ],
    ids=["write", "read", "os", "store-busy"],
)
def test_storage_failures_are_reported_as_apply_unavailable_with_their_class(error):
    with pytest.raises(InteractionApplyUnavailableError) as unavailable:
        _run(_submit(_service_answering(_raising(error))))

    assert unavailable.value.details["reason"] == "storage_unavailable"
    assert unavailable.value.details["error_class"] == type(error).__name__


@pytest.mark.parametrize(
    "error",
    [
        TopicConflictError(details={"reason": "interaction_differs"}),
        ResourceNotFoundError(details={"resource": "topic"}),
    ],
    ids=["conflict", "missing-target"],
)
def test_conflicts_and_missing_targets_reach_the_caller_unchanged(error):
    with pytest.raises(type(error)) as raised:
        _run(_submit(_service_answering(_raising(error))))

    assert raised.value is error


# ---- 意图提交 ----


def _write_intent(**overrides) -> MemoryIntent:
    fields = {
        "kind": "write",
        "topic_id": "topic_1",
        "intent_id": "intent_registered",
        "pending_alias": "draft_registered_ab12",
        "content": "remember this",
        "title": "My Note",
    }
    fields.update(overrides)
    return MemoryIntent(**fields)


def _accepted_admission(task):
    return MemoryGenerationAdmission.accepted(
        MemoryGenerationTask(
            task_id=f"active:{task.intent_id}",
            topic_id="topic_1",
            label=task.pending_alias,
            source=MemoryGenerationSource.WRITE,
            from_actor=task.from_actor,
            belong_to=task.belong_to,
            pending_alias=task.pending_alias,
        )
    )


def test_submit_memory_intent_uses_registered_alias_and_intent_id():
    """write 意图原样使用登记的别名与 intent_id，focus 与坐标逐项对应。"""
    bus = PatchouliBus()
    captured = {}

    async def _submit_active(task, topic_id, *, belong_to):
        captured["task"] = task
        captured["topic_id"] = topic_id
        return _accepted_admission(task)

    bus.register(PatchouliLocalRoutes.GENERATION_SUBMIT_ACTIVE, _submit_active)
    service = MemoryIntentSubmissionService(bus=bus)
    scope = _scope()

    result = _run(service.submit_memory_intent(identity_scope=scope, intent=_write_intent()))

    assert result.status is MemoryGenerationAdmissionStatus.ACCEPTED
    assert result.task_id == "active:intent_registered"
    task = captured["task"]
    assert task.pending_alias == "draft_registered_ab12"
    assert task.intent_id == "intent_registered"
    assert task.source_verb == "WRITE"
    assert isinstance(task.focus, WriteFocus)
    assert task.focus.content == "remember this"
    assert task.belong_to == scope.workspace_identity
    assert task.from_actor == scope.actor_identity
    assert captured["topic_id"] == "topic_1"


def test_submit_memory_intent_update_maps_update_focus():
    """update 意图映射 UPDATE focus：base 坐标与指令逐项对应。"""
    bus = PatchouliBus()
    captured = {}

    async def _submit_active(task, topic_id, *, belong_to):
        captured["task"] = task
        return MemoryGenerationAdmission.rejected()

    bus.register(PatchouliLocalRoutes.GENERATION_SUBMIT_ACTIVE, _submit_active)
    service = MemoryIntentSubmissionService(bus=bus)

    _run(
        service.submit_memory_intent(
            identity_scope=_scope(),
            intent=MemoryIntent(
                kind="update",
                topic_id="topic_1",
                intent_id="intent_update",
                pending_alias="rev_fact_base_cd34",
                instruction="merge this",
                content="new content",
                base_alias="fact_base",
                base_uuid="00000000-0000-0000-0000-000000000001",
                base_version=4,
            ),
        )
    )

    task = captured["task"]
    assert task.source_verb == "UPDATE"
    assert task.pending_alias == "rev_fact_base_cd34"
    assert isinstance(task.focus, UpdateFocus)
    assert task.focus.base_alias == "fact_base"
    assert task.focus.base_version == 4


@pytest.mark.parametrize(
    "admission",
    [MemoryGenerationAdmission.rejected(), MemoryGenerationAdmission.unknown()],
    ids=["rejected", "unknown"],
)
def test_unaccepted_submission_reports_status_without_task(admission):
    """拒绝与结果未知分开报告，都不携带任务标识。"""
    bus = PatchouliBus()

    async def _submit_active(task, topic_id, *, belong_to):
        return admission

    bus.register(PatchouliLocalRoutes.GENERATION_SUBMIT_ACTIVE, _submit_active)
    service = MemoryIntentSubmissionService(bus=bus)

    result = _run(service.submit_memory_intent(identity_scope=_scope(), intent=_write_intent()))

    assert result.status is admission.status
    assert result.accepted is False
    assert result.task_id is None


@pytest.mark.parametrize("field", ["intent_id", "pending_alias", "topic_id"])
def test_memory_intent_requires_registered_identifiers(field):
    """意图必须携带登记产生的标识与目标话题，Patchouli 不再自行派生。"""
    with pytest.raises(ValueError, match=field):
        _write_intent(**{field: " "})
