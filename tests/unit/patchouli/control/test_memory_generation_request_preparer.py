"""生成队列执行任务时准备生成请求：按任务来源组装沉淀材料、并入本话题生成的记忆或原样通过。"""

import pytest

from hivememory.core.models import TopicFold, system_actor_for_workspace
from hivememory.core.models.pending import UpdateFocus, WriteFocus
from hivememory.engines.generation.models import GenerationContext, GenerationRequest, MergeFocus
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.control.memory_generation.models import (
    InteractionArtifactInput,
    MemoryGenerationSource,
    MemoryGenerationTaskSpec,
)
from tests.helpers.generation_bus import make_generation_bus, make_request_preparer
from tests.helpers.sessions import make_logical_block, make_topic_data
from tests.helpers.workspace import make_identity_scope

_SCOPE = make_identity_scope(user_id="test_user", agent_id="test_agent")
_WORKSPACE = _SCOPE.workspace_identity


def _settlement(generated=frozenset()) -> MemoryGenerationTaskSpec:
    """与接纳时冻结的一样的沉淀：四轮，第一轮已经折叠；请求只带进展记录（一条，覆盖前两轮）与冻结
    时本话题生成的记忆，还没有材料。"""
    topic = make_topic_data(
        workspace_identity=_WORKSPACE,
        topic_id="t1",
        turns=[make_logical_block(f"q{index}", "a") for index in range(1, 5)],
        progress=[("讨论了部署", 2)],
    )
    earlier = TopicFold(
        folded_block_ids=(topic.interactions[0].block_id,), summary="较早的摘要", folded_at=0.0
    )
    return MemoryGenerationTaskSpec(
        belong_to=_WORKSPACE,
        from_actor=system_actor_for_workspace(_WORKSPACE),
        topic_id="t1",
        label="t1",
        source=MemoryGenerationSource.SETTLE,
        request=GenerationRequest(
            topic_generated_memory_ids=generated, progress_record=topic.progress_record
        ),
        interaction_input=InteractionArtifactInput(
            topic_id="t1", interactions=topic.interactions, folds=(earlier,)
        ),
    )


def _task(source: MemoryGenerationSource, request: GenerationRequest) -> MemoryGenerationTaskSpec:
    """话题 t1 上的写入、更新或合并任务：写入与更新带着意图，合并与生产中一样不带。"""
    carries_intent = source != MemoryGenerationSource.MERGE
    return MemoryGenerationTaskSpec(
        belong_to=_WORKSPACE,
        from_actor=_SCOPE.actor_identity,
        topic_id="t1",
        label="draft",
        source=source,
        request=request,
        intent_id="intent_draft" if carries_intent else None,
        pending_alias="draft" if carries_intent else None,
    )


def _topics_recording(*memory_ids):
    """话题表：话题 t1 上记着这些本话题生成的记忆。"""
    topic = make_topic_data(workspace_identity=_WORKSPACE, topic_id="t1")
    return {"t1": topic.model_copy(update={"topic_generated_memory_ids": frozenset(memory_ids)})}


def _fold_requests(bus):
    """经总线请感知折叠的各次调用的关键字参数。"""
    return [
        call.kwargs
        for call in bus.request.await_args_list
        if call.args[0] == PatchouliLocalRoutes.TOPIC_FOLD
    ]


class TestSettlementMaterial:
    """沉淀的生成材料在执行时按沉淀方式组装，一次性生成需要折叠时经路由请感知折叠。"""

    @pytest.mark.asyncio
    async def test_librarian_material_is_every_interaction_with_the_progress_record(self):
        """按目录读取时材料是全部交互，不带折叠摘要，请求保留进展记录；不请求折叠。"""
        bus = make_generation_bus()
        spec = _settlement()

        prepared = await make_request_preparer(bus, settle_reads_toc=True).prepare(spec)

        context = prepared.request.context
        assert [turn.user_message for turn in context.turns] == ["q1", "q2", "q3", "q4"]
        assert context.fold_summary == ""
        assert prepared.request.progress_record == spec.request.progress_record
        assert _fold_requests(bus) == []

    @pytest.mark.asyncio
    async def test_one_shot_material_uses_the_folds_perception_returns(self):
        """一次性生成需要折叠：把冻结的交互与折叠记录交给感知，以交回的全部折叠记录组装材料，材料
        是各次折叠的摘要加最后一次折叠之后的原文，不带进展记录，冻结的折叠记录不变。"""
        spec = _settlement()
        frozen = spec.interaction_input
        fold = TopicFold(
            folded_block_ids=tuple(block.block_id for block in frozen.interactions[1:3]),
            summary="这一次的摘要",
            folded_at=1.0,
        )
        bus = make_generation_bus(folds=(*frozen.folds, fold))

        prepared = await make_request_preparer(bus, settlement_folds=True).prepare(spec)

        assert _fold_requests(bus) == [
            {
                "belong_to": _WORKSPACE,
                "interactions": frozen.interactions,
                "folds": frozen.folds,
            }
        ]
        context = prepared.request.context
        assert [turn.user_message for turn in context.turns] == ["q4"]
        assert context.fold_summary == "较早的摘要\n\n这一次的摘要"
        assert prepared.request.progress_record == ()
        assert prepared.interaction_input == frozen

    @pytest.mark.asyncio
    async def test_one_shot_material_without_folding_is_the_text_after_the_last_fold(self):
        """不折叠（提取器关闭）时不请求折叠，材料照样是已有折叠的摘要加之后的原文，不带进展记录。"""
        bus = make_generation_bus()

        prepared = await make_request_preparer(bus, settlement_folds=False).prepare(_settlement())

        context = prepared.request.context
        assert [turn.user_message for turn in context.turns] == ["q2", "q3", "q4"]
        assert context.fold_summary == "较早的摘要"
        assert prepared.request.progress_record == ()
        assert _fold_requests(bus) == []


class TestTopicGeneratedMemories:
    """沉淀与写入在执行时并入话题当前生成的记忆；更新与合并原样通过。"""

    @pytest.mark.asyncio
    async def test_settlement_adds_the_topics_current_record_to_its_frozen_one(self):
        topics = _topics_recording("earlier")

        prepared = await make_request_preparer(make_generation_bus(topics=topics)).prepare(
            _settlement(generated=frozenset({"frozen"}))
        )

        assert prepared.request.topic_generated_memory_ids == {"frozen", "earlier"}

    @pytest.mark.asyncio
    async def test_write_adds_the_topics_current_record_and_keeps_its_material(self):
        """写入的材料在接纳时已经构造，执行时只并入话题当前生成的记忆。"""
        topics = _topics_recording("earlier")
        context = GenerationContext(fold_summary="接纳时的背景")
        spec = _task(
            MemoryGenerationSource.WRITE,
            GenerationRequest(context=context, write_focus=WriteFocus(content="c")),
        )

        prepared = await make_request_preparer(make_generation_bus(topics=topics)).prepare(spec)

        assert prepared.request.topic_generated_memory_ids == {"earlier"}
        assert prepared.request.context == context

    @pytest.mark.parametrize(
        ("source", "request_"),
        [
            pytest.param(
                MemoryGenerationSource.UPDATE,
                GenerationRequest(
                    update_focus=UpdateFocus(
                        instruction="i",
                        content="c",
                        base_uuid="00000000-0000-0000-0000-000000000001",
                        base_alias="memory_alias",
                        base_version=1,
                    )
                ),
                id="update",
            ),
            pytest.param(
                MemoryGenerationSource.MERGE,
                GenerationRequest(
                    merge_focus=MergeFocus(retained_memory_id="kept", absorbed_memory_id="gone")
                ),
                id="merge",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_update_and_merge_pass_through_unchanged(self, source, request_):
        topics = _topics_recording("earlier")
        spec = _task(source, request_)

        prepared = await make_request_preparer(make_generation_bus(topics=topics)).prepare(spec)

        assert prepared == spec
