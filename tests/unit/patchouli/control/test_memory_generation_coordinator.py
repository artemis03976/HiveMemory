from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from hivememory.core.constants import SYSTEM_AGENT_ID
from hivememory.core.models import (
    ActorIdentity,
    IndexLayer,
    MemoryAtom,
    MemoryType,
    PayloadLayer,
    TopicData,
    TopicFold,
)
from hivememory.core.models.pending import (
    PendingAtomMaterializeTask,
    UpdateFocus,
    WriteFocus,
)
from hivememory.engines.perception.models import TopicSettleMaterial
from hivememory.patchouli.contracts.local_events import PatchouliLocalEvents
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.contracts.memory_tasks import (
    MemoryGenerationAdmission,
    MemoryGenerationAdmissionStatus,
)
from hivememory.patchouli.control.memory_generation.coordinator import (
    MemoryGenerationCoordinator,
)
from hivememory.patchouli.control.memory_generation.models import (
    MemoryGenerationSource,
    MemoryGenerationTask,
)
from tests.helpers.memory import make_memory_metadata
from tests.helpers.sessions import make_logical_block, make_topic_data
from tests.helpers.workspace import make_identity_scope


def _identity_scope():
    return make_identity_scope(user_id="test_user", agent_id="test_agent")


def _task_handle(
    *,
    task_id="j1",
    topic_id="t1",
    source=MemoryGenerationSource.SETTLE,
):
    return MemoryGenerationTask(
        task_id=task_id,
        topic_id=topic_id,
        label=topic_id,
        source=source,
        belong_to=_identity_scope().workspace_identity,
        from_actor=_identity_scope().actor_identity,
    )


def _write_task(alias="draft_001"):
    return PendingAtomMaterializeTask(
        pending_alias=alias,
        intent_id=f"intent_{alias}",
        source_verb="WRITE",
        belong_to=_identity_scope().workspace_identity,
        from_actor=_identity_scope().actor_identity,
        focus=WriteFocus(content="test content"),
    )


def _update_task(base_uuid: str, alias="draft_update"):
    return PendingAtomMaterializeTask(
        pending_alias=alias,
        intent_id=f"intent_{alias}",
        source_verb="UPDATE",
        belong_to=_identity_scope().workspace_identity,
        from_actor=_identity_scope().actor_identity,
        focus=UpdateFocus(
            instruction="merge update",
            content="new content",
            base_uuid=base_uuid,
            base_alias="memory_alias",
            base_version=1,
        ),
    )


def _topic_block(query: str = "q"):
    return make_logical_block(query, "a")


def _fold(*blocks, summary: str) -> TopicFold:
    return TopicFold(
        folded_block_ids=tuple(block.block_id for block in blocks),
        summary=summary,
        folded_at=0.0,
    )


def _folded_settlement_with_progress_record() -> TopicSettleMaterial:
    """三轮的话题沉淀：前两轮已经折叠，进展记录的一条覆盖前两轮。"""
    topic = make_topic_data(
        workspace_identity=_identity_scope().workspace_identity,
        turns=[_topic_block(f"q{index}") for index in range(3)],
        progress=[("讨论了部署", 2)],
    )
    return TopicSettleMaterial(
        topic_id="t1",
        topic_title="title",
        topic_summary="summary",
        interactions=topic.interactions,
        folds=(_fold(*topic.interactions[:2], summary="state"),),
        progress_record=topic.progress_record,
        belong_to=_identity_scope().workspace_identity,
        retires_topic=True,
    )


def _accepted(task_id="j1", source=MemoryGenerationSource.WRITE):
    return MemoryGenerationAdmission.accepted(_task_handle(task_id=task_id, source=source))


ACCEPTED = MemoryGenerationAdmissionStatus.ACCEPTED
REJECTED = MemoryGenerationAdmissionStatus.REJECTED
UNKNOWN = MemoryGenerationAdmissionStatus.UNKNOWN


def _memory_atom(memory_id) -> MemoryAtom:
    return MemoryAtom(
        id=memory_id,
        meta=make_memory_metadata(source_agent_id="agent-1", user_id="test_user"),
        index=IndexLayer(
            title="memory title",
            summary="summary text",
            tags=[],
            memory_type=MemoryType.FACT,
            alias="memory_alias",
        ),
        payload=PayloadLayer(content="content"),
    )


class TestMemoryGenerationCoordinator:
    @pytest.mark.asyncio
    async def test_submit_active_returns_controller_admission_without_settling(self):
        """接纳结果由 Controller 分类并结算；协调层原样返回，不重复发布失败事件。"""
        topic_data = Mock()
        topic_data.recent_blocks.return_value = [_topic_block()]
        topic_data.fold_summary = "state"
        topic_data.topic_title = "title"
        topic_data.topic_summary = "summary"
        bus = Mock()

        async def request(route, *args, **kwargs):
            if route == PatchouliLocalRoutes.TOPIC_GET:
                return topic_data
            if route == PatchouliLocalRoutes.MEMORY_TASK_ADMIT_GENERATION:
                assert args[0].pending_alias == "draft_rejected"
                return MemoryGenerationAdmission.rejected()
            raise AssertionError(route)

        bus.request = AsyncMock(side_effect=request)
        bus.publish = AsyncMock()
        coordinator = MemoryGenerationCoordinator(bus=bus, recent_block_limit=5)

        result = await coordinator.submit_active(
            _write_task("draft_rejected"),
            "t1",
            belong_to=_identity_scope().workspace_identity,
        )

        assert result.status == REJECTED
        bus.publish.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_submit_active_keeps_ambiguous_admission_pending(self):
        topic_data = Mock()
        topic_data.recent_blocks.return_value = [_topic_block()]
        topic_data.fold_summary = "state"
        topic_data.topic_title = "title"
        topic_data.topic_summary = "summary"
        bus = Mock()

        async def request(route, *args, **kwargs):
            if route == PatchouliLocalRoutes.TOPIC_GET:
                return topic_data
            if route == PatchouliLocalRoutes.MEMORY_TASK_ADMIT_GENERATION:
                raise ConnectionError("admission response lost")
            raise AssertionError(route)

        bus.request = AsyncMock(side_effect=request)
        bus.publish = AsyncMock()
        coordinator = MemoryGenerationCoordinator(bus=bus, recent_block_limit=5)

        result = await coordinator.submit_active(
            _write_task("draft_unknown"),
            "t1",
            belong_to=_identity_scope().workspace_identity,
        )

        assert result.status == UNKNOWN
        bus.publish.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_submit_settlement_builds_settle_spec(self):
        """不按目录读取时生成材料是工作视图，不带进展记录；来源记录携带全部交互（包括已折叠的
        轮次）与折叠记录。"""
        bus = Mock()
        bus.request = AsyncMock(return_value=_task_handle())
        coordinator = MemoryGenerationCoordinator(bus=bus, recent_block_limit=5)
        payload = _folded_settlement_with_progress_record()
        blocks = payload.interactions
        fold = payload.folds[0]

        task = await coordinator.submit_settlement(payload)

        assert isinstance(task, MemoryGenerationTask)
        route, spec = bus.request.await_args.args
        assert route == PatchouliLocalRoutes.MEMORY_TASK_SUBMIT_GENERATION
        assert spec.topic_id == "t1"
        assert spec.source == MemoryGenerationSource.SETTLE
        # 沉淀材料不携带访问者：manual/idle/LRU/shutdown 都以归属对应的 system 发起，
        # 最后访问者或驱逐触发者不能成为沉淀发起者。
        assert spec.belong_to == _identity_scope().workspace_identity
        assert spec.from_actor == ActorIdentity(
            user_id="test_user", agent_id=SYSTEM_AGENT_ID, team_id=None
        )
        assert spec.request.context.fold_summary == "state"
        assert [turn.user_message for turn in spec.request.context.turns] == ["q2"]
        assert spec.request.progress_record == ()
        assert spec.interaction_input.topic_title == "title"
        assert spec.interaction_input.interactions == blocks
        assert spec.interaction_input.folds == (fold,)
        assert spec.retires_topic is True

    @pytest.mark.asyncio
    async def test_settlement_read_through_the_toc_carries_every_turn_and_the_progress_record(
        self,
    ):
        """按目录读取时生成材料是全部交互，不带折叠摘要，请求带上进展记录；来源记录不变。"""
        bus = Mock()
        bus.request = AsyncMock(return_value=_task_handle())
        coordinator = MemoryGenerationCoordinator(
            bus=bus, recent_block_limit=5, settle_reads_toc=True
        )
        payload = _folded_settlement_with_progress_record()

        await coordinator.submit_settlement(payload)

        spec = bus.request.await_args.args[1]
        assert spec.request.context.fold_summary == ""
        assert [turn.user_message for turn in spec.request.context.turns] == ["q0", "q1", "q2"]
        assert spec.request.progress_record == payload.progress_record
        assert spec.interaction_input.interactions == payload.interactions
        assert spec.interaction_input.folds == payload.folds

    @pytest.mark.asyncio
    async def test_submit_settlement_skips_empty_generation_context(self):
        bus = Mock()
        bus.request = AsyncMock()
        coordinator = MemoryGenerationCoordinator(bus=bus, recent_block_limit=5)
        payload = TopicSettleMaterial(
            topic_id="empty",
            topic_title="empty",
            belong_to=_identity_scope().workspace_identity,
            retires_topic=True,
        )

        task = await coordinator.submit_settlement(payload)

        assert task is None
        bus.request.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_submit_active_builds_write_specs_from_topic_context(self):
        topic_data = Mock()
        topic_data.recent_blocks.return_value = [_topic_block()]
        topic_data.fold_summary = "state"
        topic_data.topic_title = "title"
        topic_data.topic_summary = "summary"
        bus = Mock()

        async def request(route, *args, **kwargs):
            if route == PatchouliLocalRoutes.TOPIC_GET:
                return topic_data
            if route == PatchouliLocalRoutes.MEMORY_TASK_ADMIT_GENERATION:
                return _accepted()
            raise AssertionError(route)

        bus.request = AsyncMock(side_effect=request)
        coordinator = MemoryGenerationCoordinator(bus=bus, recent_block_limit=5)

        result = await coordinator.submit_active(
            _write_task("draft_1"),
            "t1",
            belong_to=_identity_scope().workspace_identity,
        )

        assert result.status == ACCEPTED
        spec = bus.request.await_args_list[-1].args[1]
        assert spec.source == MemoryGenerationSource.WRITE
        assert spec.pending_alias == "draft_1"
        assert spec.request.is_write is True
        assert spec.from_actor.user_id == "test_user"
        assert spec.interaction_input.topic_title == "title"

    @pytest.mark.asyncio
    async def test_submit_active_update_fetches_existing_memory(self):
        memory_id = uuid4()
        existing = _memory_atom(memory_id)
        topic_data = Mock()
        topic_data.recent_blocks.return_value = [_topic_block()]
        topic_data.fold_summary = "state"
        topic_data.topic_title = "title"
        topic_data.topic_summary = "summary"
        bus = Mock()

        async def request(route, *args, **kwargs):
            if route == PatchouliLocalRoutes.TOPIC_GET:
                return topic_data
            if route == PatchouliLocalRoutes.MEMORY_GET:
                return existing
            if route == PatchouliLocalRoutes.MEMORY_TASK_ADMIT_GENERATION:
                return _accepted(source=MemoryGenerationSource.UPDATE)
            raise AssertionError(route)

        bus.request = AsyncMock(side_effect=request)
        coordinator = MemoryGenerationCoordinator(bus=bus, recent_block_limit=5)

        result = await coordinator.submit_active(
            _update_task(str(memory_id), "draft_update"),
            "t1",
            belong_to=_identity_scope().workspace_identity,
        )

        assert result.status == ACCEPTED
        memory_get_call = bus.request.await_args_list[1]
        assert memory_get_call.args == (PatchouliLocalRoutes.MEMORY_GET, memory_id)
        assert memory_get_call.kwargs == {
            "belong_to": _identity_scope().workspace_identity,
            "from_actor": _identity_scope().actor_identity,
        }
        spec = bus.request.await_args_list[-1].args[1]
        assert spec.source == MemoryGenerationSource.UPDATE
        assert spec.request.is_update is True
        assert spec.request.existing_memory is existing

    @pytest.mark.asyncio
    async def test_submit_active_update_target_missing_marks_pending_failed(self):
        memory_id = uuid4()
        topic_data = Mock()
        topic_data.recent_blocks.return_value = [_topic_block()]
        topic_data.fold_summary = "state"
        topic_data.topic_title = "title"
        topic_data.topic_summary = "summary"
        bus = Mock()

        async def request(route, *args, **kwargs):
            if route == PatchouliLocalRoutes.TOPIC_GET:
                return topic_data
            if route == PatchouliLocalRoutes.MEMORY_GET:
                return None
            raise AssertionError(route)

        bus.request = AsyncMock(side_effect=request)
        bus.publish = AsyncMock()
        coordinator = MemoryGenerationCoordinator(bus=bus, recent_block_limit=5)

        result = await coordinator.submit_active(
            _update_task(str(memory_id), "draft_update"),
            "t1",
            belong_to=_identity_scope().workspace_identity,
        )

        assert result.status == REJECTED
        requested_routes = [call.args[0] for call in bus.request.await_args_list]
        assert PatchouliLocalRoutes.MEMORY_TASK_ADMIT_GENERATION not in requested_routes
        bus.publish.assert_awaited_once_with(
            PatchouliLocalEvents.PENDING_ATOM_FAILED,
            pending_alias="draft_update",
            intent_id="intent_draft_update",
            reason=None,
        )

    @pytest.mark.asyncio
    async def test_submit_active_keeps_intent_pending_when_spec_build_outcome_unknown(self):
        """UPDATE 基础读取的存储异常不是确定性拒绝：返回结果未知，不提交也不结算。"""
        memory_id = uuid4()
        topic_data = Mock()
        topic_data.recent_blocks.return_value = [_topic_block()]
        topic_data.fold_summary = "state"
        topic_data.topic_title = "title"
        topic_data.topic_summary = "summary"
        bus = Mock()

        async def request(route, *args, **kwargs):
            if route == PatchouliLocalRoutes.TOPIC_GET:
                return topic_data
            if route == PatchouliLocalRoutes.MEMORY_GET:
                raise RuntimeError("memory store unavailable")
            raise AssertionError(route)

        bus.request = AsyncMock(side_effect=request)
        bus.publish = AsyncMock()
        coordinator = MemoryGenerationCoordinator(bus=bus, recent_block_limit=5)

        result = await coordinator.submit_active(
            _update_task(str(memory_id), "draft_update"),
            "t1",
            belong_to=_identity_scope().workspace_identity,
        )

        assert result.status == UNKNOWN
        requested_routes = [call.args[0] for call in bus.request.await_args_list]
        assert PatchouliLocalRoutes.MEMORY_TASK_ADMIT_GENERATION not in requested_routes
        bus.publish.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_submit_active_invalid_update_uuid_marks_pending_failed(self):
        topic_data = Mock()
        topic_data.recent_blocks.return_value = [_topic_block()]
        topic_data.fold_summary = "state"
        topic_data.topic_title = "title"
        topic_data.topic_summary = "summary"
        bus = Mock()

        async def request(route, *args, **kwargs):
            if route == PatchouliLocalRoutes.TOPIC_GET:
                return topic_data
            raise AssertionError(route)

        bus.request = AsyncMock(side_effect=request)
        bus.publish = AsyncMock()
        coordinator = MemoryGenerationCoordinator(bus=bus, recent_block_limit=5)

        result = await coordinator.submit_active(
            _update_task("not-a-uuid", "draft_update"),
            "t1",
            belong_to=_identity_scope().workspace_identity,
        )

        assert result.status == REJECTED
        requested_routes = [call.args[0] for call in bus.request.await_args_list]
        assert PatchouliLocalRoutes.MEMORY_GET not in requested_routes
        assert PatchouliLocalRoutes.MEMORY_TASK_ADMIT_GENERATION not in requested_routes
        bus.publish.assert_awaited_once_with(
            PatchouliLocalEvents.PENDING_ATOM_FAILED,
            pending_alias="draft_update",
            intent_id="intent_draft_update",
            reason=None,
        )

    @pytest.mark.asyncio
    async def test_submit_active_uses_configured_number_of_recent_blocks(self):
        """材料只取工作视图最近 recent_block_limit 个 block 并带上 fold_summary，不带折叠记录。"""
        interactions = tuple(_topic_block(f"q{index}") for index in range(6))
        topic = TopicData(
            topic_id="t1",
            workspace_identity=_identity_scope().workspace_identity,
            topic_title="title",
            interactions=interactions,
            folds=(_fold(interactions[0], summary="state"),),
            last_update=0.0,
        )
        bus = Mock()

        async def request(route, *args, **kwargs):
            if route == PatchouliLocalRoutes.TOPIC_GET:
                return topic
            if route == PatchouliLocalRoutes.MEMORY_TASK_ADMIT_GENERATION:
                return _accepted()
            raise AssertionError(route)

        bus.request = AsyncMock(side_effect=request)
        coordinator = MemoryGenerationCoordinator(bus=bus, recent_block_limit=2)

        await coordinator.submit_active(
            _write_task("draft_1"),
            "t1",
            belong_to=_identity_scope().workspace_identity,
        )

        spec = bus.request.await_args_list[-1].args[1]
        assert [turn.user_message for turn in spec.request.context.turns] == ["q4", "q5"]
        assert spec.request.context.fold_summary == "state"
        assert [block.user_message for block in spec.interaction_input.interactions] == ["q4", "q5"]
        assert spec.interaction_input.folds == ()

    @pytest.mark.asyncio
    async def test_submit_active_rejects_intent_when_topic_read_fails(self):
        """读取材料失败时意图没有进入队列：结算为失败并返回拒绝。"""
        bus = Mock()

        async def request(route, *args, **kwargs):
            if route == PatchouliLocalRoutes.TOPIC_GET:
                raise RuntimeError("topic store unavailable")
            raise AssertionError(route)

        bus.request = AsyncMock(side_effect=request)
        bus.publish = AsyncMock()
        coordinator = MemoryGenerationCoordinator(bus=bus, recent_block_limit=5)

        result = await coordinator.submit_active(
            _write_task("draft_a"),
            "t1",
            belong_to=_identity_scope().workspace_identity,
        )

        assert result.status == REJECTED
        bus.publish.assert_awaited_once_with(
            PatchouliLocalEvents.PENDING_ATOM_FAILED,
            pending_alias="draft_a",
            intent_id="intent_draft_a",
            reason=None,
        )

    def test_negative_recent_block_limit_is_rejected(self):
        with pytest.raises(ValueError, match="recent_block_limit"):
            MemoryGenerationCoordinator(bus=Mock(), recent_block_limit=-1)
