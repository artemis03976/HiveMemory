"""TopicWriter 的单元测试：写一条进展与为话题命名的模型输入与输出校验。

被测对象：``engines.perception.topic_writer.TopicWriter``，模型是边界外的替身。
保护的契约：
- 写一条进展的输入是已有进展的正文与指定的整轮原文，每一轮标上它在话题时间线上的位置，未完成的
  轮次在轮首注明；提示词只有一份：还没有进展时，那一节写“暂无”；
- 命名的材料是话题最先 3 轮，每轮只给用户消息与这一轮的回复，各截到 2,000 个字符（回复从最后一条
  助手正文开始往前取），不渲染工具调用；交回的标题截到 50 个字符、摘要截到 200 个字符；截掉了内容
  的地方都写上截断提示；
- 两件事都请求 JSON 输出，各带自己的输出上限，其余参数沿用基础参数：不是 JSON、形状不对或内容为空时
  抛出；提供商报告输出被截断时以截断错误抛出，不解析也不再调用；模型调用超过时限时抛出，不回退。
"""

import asyncio

import pytest

from hivememory.config.patchouli import GenerationTranscriptConfig
from hivememory.core.errors import ModelOutputTruncatedError
from hivememory.core.models import ProgressEntry, TopicInteraction, TurnEvent
from hivememory.engines.perception.topic_writer import (
    NAMING_MAX_TOKENS,
    PROGRESS_ENTRY_MAX_TOKENS,
    TopicWriter,
)
from hivememory.i18n import get_progress_record_prompt_text, get_topic_naming_prompt_text
from hivememory.infrastructure.llm.base import LLMCompletion
from hivememory.utils.json_parser import JSONParseError
from tests.helpers.llm import DEFAULT_LLM_PARAMS, CallbackLLMService, ScriptedLLMService
from tests.helpers.sessions import make_interaction, text_turn_events


def _writer(llm, *, timeout_seconds: float = 60) -> TopicWriter:
    return TopicWriter(
        llm,
        DEFAULT_LLM_PARAMS,
        timeout_seconds=timeout_seconds,
        transcript_config=GenerationTranscriptConfig(),
    )


def _entry(entry_number: int, text: str, first: int, last: int) -> ProgressEntry:
    return ProgressEntry(
        topic_id="t1",
        entry_number=entry_number,
        text=text,
        written_at=1.0,
        first_position=first,
        last_position=last,
        from_interaction_id=f"i-{first}",
        to_interaction_id=f"i-{last}",
        to_event_seq=1,
    )


def _turn(position: int, user_message: str, reply: str, **fields) -> TopicInteraction:
    return TopicInteraction(
        topic_id="t1",
        position=position,
        received_at=float(position),
        interaction=make_interaction(f"i-{position}", user_message, reply, **fields),
    )


# ========== 写进展记录的一条 ==========


@pytest.mark.asyncio
async def test_input_is_the_previous_entries_and_the_given_turns_numbered_by_position():
    """已有进展逐条列出；指定的各轮以时间线上的位置编号，未完成的轮次在轮首注明。"""
    llm = ScriptedLLMService('{"entry": "  定下了发布顺序  "}')
    turns = [
        _turn(9, "先发 staging 吗", "先发 staging"),
        _turn(10, "那就这样", "好", outcome="cancelled"),
    ]

    text = await _writer(llm).write_progress_entry(
        [_entry(1, "开始评测", 1, 3), _entry(2, "讨论了发布流程", 4, 8)], turns
    )

    assert text == "定下了发布顺序"
    [call] = llm.calls
    assert call.params.json_output is True
    system, user = (message["content"] for message in call.messages)
    assert system == get_progress_record_prompt_text("system_prompt")
    assert user == (
        "[旧进展记录]\n- 开始评测\n\n- 讨论了发布流程\n\n[新交互记录原文]\n"
        "[Turn 9]\n[User]: 先发 staging 吗\n[Assistant]: 先发 staging\n\n"
        "[Turn 10]\n[Outcome: cancelled] This turn did not complete normally.\n"
        "[User]: 那就这样\n[Assistant]: 好"
    )


@pytest.mark.asyncio
async def test_first_entry_writes_none_for_the_previous_record():
    """还没有写过一条：提示词不变，旧进展记录一节写“暂无”。"""
    llm = ScriptedLLMService('{"entry": "开始讨论发布流程"}')

    await _writer(llm).write_progress_entry([], [_turn(1, "怎么发布", "分两步")])

    system, user = (message["content"] for message in llm.calls[0].messages)
    assert system == get_progress_record_prompt_text("system_prompt")
    assert user == (
        "[旧进展记录]\n暂无\n\n" "[新交互记录原文]\n[Turn 1]\n[User]: 怎么发布\n[Assistant]: 分两步"
    )


# ========== 为话题命名 ==========


@pytest.mark.asyncio
async def test_naming_material_is_the_first_three_turns_with_user_message_and_reply_clipped():
    """只读最先 3 轮的事件；每轮的用户消息与最后一条助手消息各从开头截到 2,000 个字符，之前的过程
    播报与工具调用不进材料；没有用户消息的一轮（例如后台唤醒）照样列出，用户消息为空。标题与摘要
    去掉首尾空白后交回。"""
    llm = ScriptedLLMService('{"title": " 修复失败的测试 ", "summary": " 排查并修复单元测试 "}')
    first = [
        TurnEvent(kind="user_message", sequence=0, content="问" * 2500),
        TurnEvent(kind="assistant_message", sequence=1, content="先看测试"),
        TurnEvent(
            kind="tool_call",
            sequence=2,
            content="",
            action_id="toolu-1",
            tool_name="Bash",
            tool_args={"command": "pytest -q"},
            status="error",
            result="1 failed",
        ),
        TurnEvent(kind="assistant_message", sequence=3, content="答" * 2500),
    ]
    turns = [
        first,
        [TurnEvent(kind="assistant_message", sequence=0, content="后台任务完成了")],
        text_turn_events("第三轮", "好"),
        text_turn_events("第四轮", "不读"),
    ]

    named = await _writer(llm).write_name(turns)

    assert named == ("修复失败的测试", "排查并修复单元测试")
    [call] = llm.calls
    assert call.params.json_output is True
    system, user = (message["content"] for message in call.messages)
    assert system == get_topic_naming_prompt_text("system_prompt")
    assert user == (
        "[话题最先的几轮交互]\n"
        "[Turn 1]\n[User]: " + "问" * 2000 + "(已截断)\n"
        "[Assistant]: " + "答" * 2000 + "(已截断)\n\n"
        "[Turn 2]\n[User]: \n[Assistant]: 后台任务完成了\n\n"
        "[Turn 3]\n[User]: 第三轮\n[Assistant]: 好"
    )


@pytest.mark.asyncio
async def test_long_title_and_summary_are_clipped():
    """模型写长了：标题截到 50 个字符、摘要截到 200 个字符，各写上截断提示，路由菜单与话题列表
    不跟着变长。"""
    llm = ScriptedLLMService(f'{{"title": "{"题" * 60}", "summary": "{"摘" * 250}"}}')

    named = await _writer(llm).write_name([text_turn_events("q", "a")])

    assert named == ("题" * 50 + "(已截断)", "摘" * 200 + "(已截断)")


# ========== 两件事共用的调用 ==========


def _write_entry(writer: TopicWriter):
    return writer.write_progress_entry([], [_turn(1, "q", "a")])


def _write_name(writer: TopicWriter):
    return writer.write_name([text_turn_events("q", "a")])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("write", "output", "error"),
    [
        (_write_entry, "这一段讨论了发布", JSONParseError),
        (_write_entry, '{"entry": "  "}', ValueError),
        (_write_name, '{"title": "修复失败的测试"}', JSONParseError),
        (_write_name, '{"title": "  ", "summary": "排查并修复单元测试"}', ValueError),
    ],
    ids=["not_json", "blank_entry", "naming_missing_summary", "blank_title"],
)
async def test_unacceptable_output_raises(write, output, error):
    llm = ScriptedLLMService(output)

    with pytest.raises(error):
        await write(_writer(llm))


@pytest.mark.asyncio
async def test_model_call_past_the_time_limit_raises():
    async def never_returns(messages, params):
        await asyncio.Event().wait()

    llm = CallbackLLMService(complete=never_returns)

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(_write_entry(_writer(llm, timeout_seconds=0.01)), timeout=2)


@pytest.mark.asyncio
async def test_each_task_requests_its_own_output_limit_on_the_shared_base():
    llm = ScriptedLLMService(
        '{"entry": "讨论了发布顺序"}', '{"title": "发布顺序", "summary": "讨论发布顺序"}'
    )
    writer = _writer(llm)

    await _write_entry(writer)
    await _write_name(writer)

    entry_params, naming_params = (call.params for call in llm.calls)
    assert (entry_params.max_tokens, naming_params.max_tokens) == (
        PROGRESS_ENTRY_MAX_TOKENS,
        NAMING_MAX_TOKENS,
    )
    for params in (entry_params, naming_params):
        assert params.json_output
        assert (params.model, params.temperature) == (
            DEFAULT_LLM_PARAMS.model,
            DEFAULT_LLM_PARAMS.temperature,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("write", "output"),
    [
        (_write_entry, '{"entry": "讨论了发布顺序"}'),
        (_write_name, '{"title": "发布顺序", "summary": "讨论发布顺序"}'),
    ],
    ids=["progress_entry", "naming"],
)
async def test_truncated_output_raises_without_another_call(write, output):
    llm = ScriptedLLMService(LLMCompletion(text=output, finish_reason="length"))

    with pytest.raises(ModelOutputTruncatedError):
        await write(_writer(llm))
    assert len(llm.calls) == 1
