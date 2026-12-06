"""QueryUnderstandingEngine 单元测试。"""

from __future__ import annotations

import asyncio
import time

import pytest

from hivememory.config.gateway import UserQueryAnalysisConfig
from hivememory.core.errors import ModelProviderError
from hivememory.core.models import (
    ActorIdentity,
    LogicalBlock,
    TopicData,
    TopicFold,
    TopicProgressEntry,
    TurnEvent,
)
from hivememory.core.protocol.gateway import IntentType
from hivememory.engines.gateway.query_understanding import (
    QueryUnderstandingEngine,
    QueryUnderstandingError,
)
from tests.helpers.llm import DEFAULT_LLM_PARAMS, ScriptedLLMService
from tests.helpers.sessions import make_logical_block
from tests.helpers.workspace import make_identity_scope


def _progress_entry(text: str, *covered: LogicalBlock, covered_until: int) -> TopicProgressEntry:
    last = covered[-1].turn
    return TopicProgressEntry(
        text=text,
        from_turn_id=covered[0].turn.turn_id,
        to_turn_id=last.turn_id,
        to_event_seq=last.turn_events[-1].sequence,
        covered_until=covered_until,
        written_at=time.time(),
    )


def _build_topic_data() -> TopicData:
    """一个折叠过、写过两条进展记录的话题：只有最近一轮没有折叠，它的回复有两条助手正文。"""
    now = time.time()
    identity = ActorIdentity(agent_id="omni_doll", user_id="u1")
    folded = make_logical_block("容器启动就退出", "看一下日志", identity=identity)
    latest = make_logical_block(
        turn_events=[
            TurnEvent(kind="user_message", sequence=0, content="那个报错怎么修？"),
            TurnEvent(kind="assistant_message", sequence=1, content="先查一下日志"),
            TurnEvent(kind="assistant_message", sequence=2, content="可以增加内存限制"),
        ],
        identity=identity,
    )
    return TopicData(
        topic_id="topic-1",
        workspace_identity=make_identity_scope(user_id="u1").workspace_identity,
        topic_title="Docker 部署",
        topic_summary="排查 Docker 部署问题",
        interactions=(folded, latest),
        folds=(
            TopicFold(
                folded_block_ids=(folded.block_id,), summary="已定位到内存溢出", folded_at=now
            ),
        ),
        progress_record=(
            _progress_entry("定位到容器内存溢出", folded, covered_until=1),
            _progress_entry("决定把内存限制提高到 2G", latest, covered_until=2),
        ),
        last_update=now,
    )


@pytest.mark.asyncio
async def test_analyze_parses_shared_result_and_renders_context() -> None:
    llm = ScriptedLLMService(
        '{"intent_type":"RAG",'
        '"rewritten_query":"Docker OOM 内存溢出报错的排查原因与修复方案",'
        '"search_keywords":["Docker","OOM","内存溢出"],'
        '"sub_intents":[],'
        '"reason":"技术问答"}'
    )
    engine = QueryUnderstandingEngine(
        config=UserQueryAnalysisConfig(), llm_service=llm, llm_params=DEFAULT_LLM_PARAMS
    )

    result = await engine.analyze("那个报错怎么修？", topic_data=_build_topic_data())

    assert result.intent_type == IntentType.RAG
    assert result.rewritten_query == "Docker OOM 内存溢出报错的排查原因与修复方案"
    assert result.search_keywords == ("Docker", "OOM", "内存溢出")
    assert result.sub_intents == ()

    messages = llm.calls[-1].messages
    system_prompt = messages[0]["content"]
    assert "Docker 部署" in system_prompt
    assert "那个报错怎么修？" in system_prompt
    assert messages[1] == {"role": "user", "content": "那个报错怎么修？"}
    # 组件参数原样沿用，只追加 JSON 输出要求。
    assert llm.calls[-1].params == DEFAULT_LLM_PARAMS.model_copy(update={"json_output": True})


@pytest.mark.asyncio
async def test_topic_context_has_the_latest_progress_entry_and_no_fold_summary() -> None:
    """话题背景是 <routed_topic> 中的话题元素：标识与标题在属性里，子元素依次是话题摘要、最近
    一条进展记录与交互记录最近几轮，正文都按 context_text_limit 从开头截断，回复只取最后一条
    助手消息，截掉了内容的地方写上截断提示；折叠摘要与更早的进展记录不在其中。"""
    llm = ScriptedLLMService('{"intent_type":"RAG","rewritten_query":"重写结果"}')
    engine = QueryUnderstandingEngine(
        config=UserQueryAnalysisConfig(context_block_limit=1, context_text_limit=6),
        llm_service=llm,
        llm_params=DEFAULT_LLM_PARAMS,
    )

    await engine.analyze("那个报错怎么修？", topic_data=_build_topic_data())

    system_prompt = llm.calls[-1].messages[0]["content"]
    assert (
        "<routed_topic>\n"
        '<topic id="topic-1" title="Docker 部署">\n'
        "<summary>排查 Docker 部署问题</summary>\n"
        "<latest_progress>决定把内存限(已截断)</latest_progress>\n"
        "<recent_turns>\n"
        '<turn n="1">\n'
        "<user>那个报错怎么(已截断)</user>\n<assistant>可以增加内存(已截断)</assistant>\n"
        "</turn>\n"
        "</recent_turns>\n"
        "</topic>\n"
        "</routed_topic>"
    ) in system_prompt
    assert "已定位到内存溢出" not in system_prompt
    assert "定位到容器内存溢出" not in system_prompt


@pytest.mark.asyncio
async def test_recent_turns_come_from_the_interaction_record_including_folded_ones() -> None:
    """最近几轮取自交互记录：话题折叠过时，被折叠的那一轮仍在其中，按先后排在最新一轮之前。"""
    llm = ScriptedLLMService('{"intent_type":"RAG","rewritten_query":"重写结果"}')
    engine = QueryUnderstandingEngine(
        config=UserQueryAnalysisConfig(context_block_limit=2),
        llm_service=llm,
        llm_params=DEFAULT_LLM_PARAMS,
    )

    await engine.analyze("那个报错怎么修？", topic_data=_build_topic_data())

    system_prompt = llm.calls[-1].messages[0]["content"]
    assert (
        "<recent_turns>\n"
        '<turn n="1">\n<user>容器启动就退出</user>\n<assistant>看一下日志</assistant>\n</turn>\n'
        '<turn n="2">\n<user>那个报错怎么修？</user>\n<assistant>可以增加内存限制</assistant>\n'
        "</turn>\n"
        "</recent_turns>"
    ) in system_prompt


@pytest.mark.asyncio
async def test_analyze_without_topic_data_uses_empty_context() -> None:
    llm = ScriptedLLMService(
        '{"intent_type":"WRITE","rewritten_query":"用户偏好少盐饮食",'
        '"search_keywords":["少盐"],'
        '"sub_intents":[],"reason":"偏好陈述"}'
    )
    engine = QueryUnderstandingEngine(
        config=UserQueryAnalysisConfig(), llm_service=llm, llm_params=DEFAULT_LLM_PARAMS
    )

    result = await engine.analyze("以后做菜少放盐", topic_data=None)

    assert result.intent_type == IntentType.WRITE
    messages = llm.calls[-1].messages
    assert "{topic_context}" not in messages[0]["content"]


@pytest.mark.asyncio
async def test_analyze_applies_lenient_defaults_for_optional_fields() -> None:
    llm = ScriptedLLMService(
        '{"intent_type":"NOT_A_REAL_INTENT","rewritten_query":"重写结果",'
        '"search_keywords":"not-a-list",'
        '"sub_intents":null}'
    )
    engine = QueryUnderstandingEngine(
        config=UserQueryAnalysisConfig(), llm_service=llm, llm_params=DEFAULT_LLM_PARAMS
    )

    result = await engine.analyze("查询", topic_data=None)

    assert result.intent_type == IntentType.RAG
    assert result.search_keywords == ()
    assert result.sub_intents == ()


@pytest.mark.asyncio
async def test_analyze_respects_configurable_context_limits() -> None:
    payload = (
        '{"intent_type":"RAG","rewritten_query":"重写结果",'
        '"search_keywords":[],'
        '"sub_intents":[],"reason":""}'
    )
    llm = ScriptedLLMService(payload, payload)
    engine = QueryUnderstandingEngine(
        config=UserQueryAnalysisConfig(context_block_limit=0, context_text_limit=4),
        llm_service=llm,
        llm_params=DEFAULT_LLM_PARAMS,
    )

    await engine.analyze("查询", topic_data=_build_topic_data())

    system_prompt = llm.calls[-1].messages[0]["content"]
    # block_limit=0 时不渲染任何历史轮次，标题与摘要仍渲染
    assert "<recent_turns>" not in system_prompt
    assert '<topic id="topic-1" title="Docker 部署">' in system_prompt

    engine = QueryUnderstandingEngine(
        config=UserQueryAnalysisConfig(context_block_limit=1, context_text_limit=4),
        llm_service=llm,
        llm_params=DEFAULT_LLM_PARAMS,
    )

    now = time.time()
    topic_data = TopicData(
        topic_id="topic-1",
        workspace_identity=make_identity_scope(user_id="u1").workspace_identity,
        topic_title="三餐推荐",
        interactions=(
            make_logical_block(
                "上一轮用户输入的很长内容",
                "",
                identity=ActorIdentity(agent_id="omni_doll", user_id="u1"),
            ),
        ),
        last_update=now,
    )

    await engine.analyze("查询", topic_data=topic_data)

    system_prompt = llm.calls[-1].messages[0]["content"]
    # text_limit=4 时历史文本被截断
    assert "<user>上一轮用(已截断)</user>" in system_prompt
    assert "上一轮用户输入的很长内容" not in system_prompt


@pytest.mark.asyncio
async def test_analyze_raises_without_llm_service() -> None:
    engine = QueryUnderstandingEngine(
        config=UserQueryAnalysisConfig(), llm_service=None, llm_params=DEFAULT_LLM_PARAMS
    )

    with pytest.raises(QueryUnderstandingError):
        await engine.analyze("查询", topic_data=None)


@pytest.mark.asyncio
async def test_analyze_raises_on_missing_rewritten_query() -> None:
    llm = ScriptedLLMService('{"intent_type":"RAG","rewritten_query":"  "}')
    engine = QueryUnderstandingEngine(
        config=UserQueryAnalysisConfig(), llm_service=llm, llm_params=DEFAULT_LLM_PARAMS
    )

    with pytest.raises(QueryUnderstandingError):
        await engine.analyze("查询", topic_data=None)


@pytest.mark.asyncio
async def test_analyze_wraps_llm_failure() -> None:
    failure = ModelProviderError("provider-private")
    llm = ScriptedLLMService(failure)
    engine = QueryUnderstandingEngine(
        config=UserQueryAnalysisConfig(), llm_service=llm, llm_params=DEFAULT_LLM_PARAMS
    )

    with pytest.raises(QueryUnderstandingError, match="提供商调用失败") as caught:
        await engine.analyze("查询", topic_data=None)
    assert caught.value.__cause__ is failure
    assert "provider-private" not in str(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [TypeError("broken projection"), asyncio.CancelledError()])
async def test_analyze_propagates_program_errors_and_cancellation(failure):
    """未知故障与取消不得成为可降级的能力失败。"""
    llm = ScriptedLLMService(failure)
    engine = QueryUnderstandingEngine(
        config=UserQueryAnalysisConfig(), llm_service=llm, llm_params=DEFAULT_LLM_PARAMS
    )
    with pytest.raises(type(failure)) as caught:
        await engine.analyze("查询")
    assert caught.value is failure


@pytest.mark.asyncio
async def test_analyze_classifies_invalid_model_json():
    """模型格式无效是预期输出失败，仍可由 Gateway 保守降级。"""
    llm = ScriptedLLMService("not json")
    engine = QueryUnderstandingEngine(
        config=UserQueryAnalysisConfig(), llm_service=llm, llm_params=DEFAULT_LLM_PARAMS
    )
    with pytest.raises(QueryUnderstandingError, match="无效 JSON"):
        await engine.analyze("查询")
