"""TopicNamingWriter 的单元测试：为话题命名的模型输入与输出校验。

被测对象：``engines.perception.topic_naming.TopicNamingWriter``，模型是边界外的替身。
保护的契约：
- 材料是话题最先 3 轮，每轮只给用户消息与这一轮全部的回复，各截到 2,000 个字符，不渲染工具调用；
- 输出必须是带非空标题与摘要的 JSON 对象，否则抛出；模型调用超过时限时抛出。
"""

import asyncio

import pytest

from hivememory.core.models import TurnEvent
from hivememory.engines.perception.topic_naming import TopicNamingWriter
from hivememory.i18n import get_topic_naming_prompt_text
from hivememory.utils.json_parser import JSONParseError
from tests.helpers.llm import DEFAULT_LLM_PARAMS, CallbackLLMService, ScriptedLLMService
from tests.helpers.sessions import make_logical_block


def _writer(llm, *, timeout_seconds: float = 60) -> TopicNamingWriter:
    return TopicNamingWriter(llm, DEFAULT_LLM_PARAMS, timeout_seconds=timeout_seconds)


@pytest.mark.asyncio
async def test_material_is_the_first_three_turns_with_user_message_and_reply_clipped():
    """只读最先 3 轮；每轮的用户消息与全部回复各截到 2,000 个字符，工具调用不进材料；用户消息
    为空的一轮照样列出。标题与摘要去掉首尾空白后交回。"""
    llm = ScriptedLLMService('{"title": " 修复失败的测试 ", "summary": " 排查并修复单元测试 "}')
    first = make_logical_block(
        turn_events=[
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
    )
    blocks = [
        first,
        make_logical_block("", "后台任务完成了"),
        make_logical_block("第三轮", "好"),
        make_logical_block("第四轮", "不读"),
    ]

    named = await _writer(llm).write_name(blocks)

    assert named == ("修复失败的测试", "排查并修复单元测试")
    [call] = llm.calls
    assert call.params.json_output is True
    system, user = (message["content"] for message in call.messages)
    assert system == get_topic_naming_prompt_text("system_prompt")
    assert user == (
        "[话题最先的几轮交互]\n"
        "[Turn 1]\n[User]: " + "问" * 2000 + "\n[Assistant]: 先看测试\n\n" + "答" * 1994 + "\n\n"
        "[Turn 2]\n[User]: \n[Assistant]: 后台任务完成了\n\n"
        "[Turn 3]\n[User]: 第三轮\n[Assistant]: 好"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("output", "error"),
    [
        ("修复失败的测试", JSONParseError),
        ('{"title": "修复失败的测试"}', JSONParseError),
        ('{"title": "  ", "summary": "排查并修复单元测试"}', ValueError),
    ],
    ids=["not_json", "missing_summary", "blank_title"],
)
async def test_unacceptable_output_raises(output, error):
    llm = ScriptedLLMService(output)

    with pytest.raises(error):
        await _writer(llm).write_name([make_logical_block("q", "a")])


@pytest.mark.asyncio
async def test_model_call_past_the_time_limit_raises():
    async def never_returns(messages, params):
        await asyncio.Event().wait()

    llm = CallbackLLMService(complete=never_returns)

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(
            _writer(llm, timeout_seconds=0.01).write_name([make_logical_block("q", "a")]),
            timeout=2,
        )
