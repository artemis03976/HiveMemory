"""独立 TopicRouterEngine 测试：候选话题的排布与渲染、输出校验与失败分类。"""

from __future__ import annotations

import asyncio

import pytest

from hivememory.config.gateway import TopicRouterConfig
from hivememory.core.errors import ModelProviderError
from hivememory.core.models import TopicProgressEntry, TopicSnapshot, TopicTurnExcerpt
from hivememory.core.protocol.gateway import GatewaySessionTurn
from hivememory.engines.gateway.models import TopicRoutingResult
from hivememory.engines.gateway.topic_router import (
    TopicRouterEngine,
    TopicRouterError,
)
from hivememory.infrastructure.llm.base import LLMCompletion, LLMUsage
from tests.helpers.llm import DEFAULT_LLM_PARAMS, ScriptedLLMService, ScriptedResult
from tests.helpers.workspace import make_identity_scope

WORKSPACE = make_identity_scope(user_id="u1").workspace_identity


def _snapshot(topic_id: str, title: str = "话题") -> TopicSnapshot:
    return TopicSnapshot(
        last_update=1_700_000_000.0,
        topic_id=topic_id,
        topic_title=title,
        workspace_identity=WORKSPACE,
    )


def _router(*payloads: ScriptedResult) -> tuple[TopicRouterEngine, ScriptedLLMService]:
    llm = ScriptedLLMService(*payloads)
    router = TopicRouterEngine(
        config=TopicRouterConfig(), llm_service=llm, llm_params=DEFAULT_LLM_PARAMS
    )
    return router, llm


@pytest.mark.asyncio
async def test_topic_router_selects_a_listed_topic() -> None:
    """选中候选中的话题，并带回提供商报告的这次调用的用量。"""
    usage = LLMUsage(total_tokens=1230, prompt_tokens=1200, cached_prompt_tokens=1024)
    router, llm = _router(
        LLMCompletion(text='{"intent":"continue","target_topic":"topic-1"}', usage=usage)
    )

    result = await router.route("继续实现", topic_snapshots=(_snapshot("topic-1"),))

    assert result == TopicRoutingResult(topic_id="topic-1", usage=usage)
    # 组件参数原样沿用，只追加 JSON 输出要求。
    assert llm.calls[-1].params == DEFAULT_LLM_PARAMS.model_copy(update={"json_output": True})


def _progress_entry(text: str, covered_until: int) -> TopicProgressEntry:
    return TopicProgressEntry(
        text=text,
        from_turn_id="turn-a",
        to_turn_id="turn-b",
        to_event_seq=1,
        covered_until=covered_until,
        written_at=1_700_000_000.0,
    )


@pytest.mark.asyncio
async def test_candidate_topics_render_as_topic_elements_with_latest_progress_and_last_turn():
    """候选话题渲染为 <topic>：标识与标题在属性里，属性中的引号转义；写过进展记录时带最近一条的
    节选（截到 200 个字符，截掉了内容时写上截断提示），收到过交互时带最后一轮的节选；都没有时只有
    话题摘要。"""
    router, llm = _router('{"intent":"open","target_topic":"topic-1"}')

    await router.route(
        "继续",
        topic_snapshots=(
            TopicSnapshot(
                last_update=1_700_000_000.0,
                topic_id="topic-1",
                topic_title='Gateway "拆分"',
                topic_summary="拆分话题路由",
                workspace_identity=WORKSPACE,
                progress_record=(
                    _progress_entry("讨论了拆分方式", 2),
                    _progress_entry("定" * 250, 4),
                ),
                last_turn_excerpt=TopicTurnExcerpt(
                    turn_number=5, user="继续拆", assistant="已拆出路由"
                ),
            ),
            TopicSnapshot(
                last_update=1_700_000_000.0,
                topic_id="topic-2",
                topic_title="部署",
                topic_summary="发布流程",
                workspace_identity=WORKSPACE,
            ),
        ),
    )

    user_prompt = llm.calls[-1].messages[1]["content"]
    assert (
        "<other_topics>\n"
        '<topic id="topic-1" title="Gateway &quot;拆分&quot;">\n'
        "<summary>拆分话题路由</summary>\n"
        "<latest_progress>" + "定" * 200 + "(已截断)</latest_progress>\n"
        "<last_turn>\n<user>继续拆</user>\n<assistant>已拆出路由</assistant>\n</last_turn>\n"
        "</topic>\n"
        '<topic id="topic-2" title="部署">\n<summary>发布流程</summary>\n</topic>\n'
        "</other_topics>"
    ) in user_prompt
    assert "讨论了拆分方式" not in user_prompt


@pytest.mark.asyncio
async def test_previous_topic_is_listed_on_its_own_and_other_topics_are_sorted_by_id():
    """会话最近一轮所在的话题在候选中时单列为 <session_prev_topic>，不再出现在其余候选中；其余候选
    不按交来的先后，而按话题标识排序。"""
    router, llm = _router('{"intent":"continue","target_topic":"topic-b"}')

    await router.route(
        "打个新包",
        topic_snapshots=(_snapshot("topic-c"), _snapshot("topic-b", "打包"), _snapshot("topic-a")),
        session_turns=(GatewaySessionTurn(user_message="改完了吗", topic_id="topic-b"),),
    )

    user_prompt = llm.calls[-1].messages[1]["content"]
    assert (
        "<other_topics>\n"
        '<topic id="topic-a" title="话题">\n<summary></summary>\n</topic>\n'
        '<topic id="topic-c" title="话题">\n<summary></summary>\n</topic>\n'
        "</other_topics>\n\n"
        '<session_prev_topic id="topic-b" title="打包">\n<summary></summary>\n</session_prev_topic>\n'
    ) in user_prompt


@pytest.mark.asyncio
async def test_previous_topic_outside_the_candidates_is_not_listed():
    """会话最近一轮所在的话题已不在候选中（退役或删除）时，没有 <session_prev_topic>。"""
    router, llm = _router('{"intent":"open","target_topic":"NEW_TOPIC"}')

    await router.route(
        "继续",
        topic_snapshots=(_snapshot("topic-a"),),
        session_turns=(GatewaySessionTurn(user_message="改完了吗", topic_id="topic-gone"),),
    )

    assert "<session_prev_topic" not in llm.calls[-1].messages[1]["content"]


@pytest.mark.asyncio
async def test_system_prompt_does_not_change_with_candidates_session_turns_or_input():
    """每轮都变的材料只进 user 消息：system 提示词在不同的候选、会话轮次与输入下相同，提供商的
    前缀缓存才能命中它。"""
    router, llm = _router(
        '{"intent":"open","target_topic":"NEW_TOPIC"}',
        '{"intent":"continue","target_topic":"topic-a"}',
    )

    await router.route("第一件事", topic_snapshots=())
    await router.route(
        "接着做",
        topic_snapshots=(_snapshot("topic-a"),),
        session_turns=(GatewaySessionTurn(user_message="第一件事", topic_id="topic-a"),),
    )

    first, second = (call.messages[0]["content"] for call in llm.calls)
    assert first == second


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        # 不合法的 intent 不影响选择。
        '{"intent":"jump","target_topic":"NEW_TOPIC"}',
        # 没有 intent、多出旧输出的字段时都忽略，不算路由失败。
        '{"target_topic":"NEW_TOPIC","new_topic_title":"新问题","reason":"无候选匹配"}',
    ],
)
async def test_topic_router_reads_only_the_target_topic(payload: str) -> None:
    """选择只读 target_topic：intent 只是让模型先写出判断，新话题的标题与摘要也不由路由写。"""
    router, _ = _router(payload)

    result = await router.route("新问题", topic_snapshots=())

    assert result == TopicRoutingResult(topic_id="NEW_TOPIC")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        '{"intent":"continue","target_topic":"not-visible"}',
        "not-json",
        "[]",
    ],
)
async def test_topic_router_converts_invalid_output_to_recoverable_error(
    payload: str,
) -> None:
    router, _ = _router(payload)

    with pytest.raises(TopicRouterError):
        await router.route("问题", topic_snapshots=())


@pytest.mark.asyncio
async def test_topic_router_reports_missing_capability() -> None:
    router = TopicRouterEngine(
        config=TopicRouterConfig(), llm_service=None, llm_params=DEFAULT_LLM_PARAMS
    )

    with pytest.raises(TopicRouterError, match="未配置"):
        await router.route("问题", topic_snapshots=())


@pytest.mark.asyncio
async def test_topic_router_classifies_provider_failure():
    """保留提供商失败作为根因，但能力错误不复制其正文。"""
    failure = ModelProviderError("private")
    router, _ = _router(failure)
    with pytest.raises(TopicRouterError, match="提供商调用失败") as caught:
        await router.route("问题", topic_snapshots=())
    assert caught.value.__cause__ is failure
    assert "private" not in str(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [TypeError("broken adapter"), asyncio.CancelledError()])
async def test_topic_router_propagates_program_errors_and_cancellation(failure):
    """程序缺陷与取消不能伪装为模型格式无效。"""
    router, _ = _router(failure)
    with pytest.raises(type(failure)) as caught:
        await router.route("问题", topic_snapshots=())
    assert caught.value is failure
