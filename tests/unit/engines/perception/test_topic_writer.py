"""TopicWriter 的单元测试：写进展记录一条与为话题命名的模型输入与输出校验。

被测对象：``engines.perception.topic_writer.TopicWriter``，模型是边界外的替身。
保护的契约：
- 写进展记录的输入是旧进展记录、还没整理的轮次中已经被折叠的那部分的摘要，与其后的交互原文，
  每一轮标上它在话题中的轮次号；提示词只有一份：第一条没有旧进展记录时，那一节写“暂无”；没有被
  折叠的轮次时，折叠摘要一节写“无”；
- 命名的材料是话题最先 3 轮，每轮只给用户消息与这一轮的回复，各截到 2,000 个字符（回复从最后一条
  助手正文开始往前取），不渲染工具调用；交回的标题截到 50 个字符、摘要截到 200 个字符；截掉了内容
  的地方都写上截断提示；
- 两件事都请求 JSON 输出：不是 JSON、形状不对或内容为空时抛出；模型调用超过时限时抛出，不回退。
"""

import asyncio

import pytest

from hivememory.config.patchouli import GenerationTranscriptConfig
from hivememory.core.models import TopicProgressEntry, TurnEvent
from hivememory.engines.perception.topic_writer import TopicWriter
from hivememory.i18n import get_progress_record_prompt_text, get_topic_naming_prompt_text
from hivememory.utils.json_parser import JSONParseError
from tests.helpers.llm import DEFAULT_LLM_PARAMS, CallbackLLMService, ScriptedLLMService
from tests.helpers.sessions import make_logical_block


def _writer(llm, *, timeout_seconds: float = 60) -> TopicWriter:
    return TopicWriter(
        llm,
        DEFAULT_LLM_PARAMS,
        timeout_seconds=timeout_seconds,
        transcript_config=GenerationTranscriptConfig(),
    )


def _entry(text: str, covered_until: int) -> TopicProgressEntry:
    return TopicProgressEntry(
        text=text,
        from_turn_id="t-from",
        to_turn_id="t-to",
        to_event_seq=1,
        covered_until=covered_until,
        written_at=1.0,
    )


# ========== 写进展记录的一条 ==========


@pytest.mark.asyncio
async def test_input_is_the_previous_record_and_the_unrecorded_turns_with_their_numbers():
    """旧进展记录逐条列出；新交互从话题中的轮次号接着编号，未完成的轮次在轮首注明。"""
    llm = ScriptedLLMService('{"entry": "  定下了发布顺序  "}')
    blocks = [
        make_logical_block("先发 staging 吗", "先发 staging"),
        make_logical_block("那就这样", "好", outcome="cancelled"),
    ]

    text = await _writer(llm).write_progress_entry(
        [_entry("讨论了发布流程", 2)], blocks, first_turn_number=3
    )

    assert text == "定下了发布顺序"
    [call] = llm.calls
    assert call.params.json_output is True
    system, user = (message["content"] for message in call.messages)
    assert system == get_progress_record_prompt_text("system_prompt")
    assert user == (
        "[旧进展记录]\n- 讨论了发布流程\n\n[已折叠轮次的摘要]\n无\n\n[新交互记录原文]\n"
        "[Turn 3]\n[User]: 先发 staging 吗\n[Assistant]: 先发 staging\n\n"
        "[Turn 4]\n[Outcome: cancelled] This turn did not complete normally.\n"
        "[User]: 那就这样\n[Assistant]: 好"
    )


@pytest.mark.asyncio
async def test_first_entry_writes_none_for_the_previous_record():
    """还没有写过一条：提示词不变，旧进展记录一节写“暂无”。"""
    llm = ScriptedLLMService('{"entry": "开始讨论发布流程"}')

    await _writer(llm).write_progress_entry(
        [], [make_logical_block("怎么发布", "分两步")], first_turn_number=1
    )

    system, user = (message["content"] for message in llm.calls[0].messages)
    assert system == get_progress_record_prompt_text("system_prompt")
    assert user == (
        "[旧进展记录]\n暂无\n\n[已折叠轮次的摘要]\n无\n\n"
        "[新交互记录原文]\n[Turn 1]\n[User]: 怎么发布\n[Assistant]: 分两步"
    )


@pytest.mark.asyncio
async def test_folded_part_of_the_unrecorded_turns_is_given_as_its_fold_summaries():
    """已经被折叠的轮次只给折叠记录的摘要，按折叠顺序；原文从折叠之后的轮次接着编号。"""
    llm = ScriptedLLMService('{"entry": "定下了发布顺序"}')

    await _writer(llm).write_progress_entry(
        [_entry("讨论了发布流程", 2)],
        [make_logical_block("那就这样", "好")],
        first_turn_number=6,
        folded_summaries=["## 第 1–3 轮\n较早的摘要", "## 第 4–5 轮\n较近的摘要"],
    )

    user = llm.calls[0].messages[1]["content"]
    assert user == (
        "[旧进展记录]\n- 讨论了发布流程\n\n"
        "[已折叠轮次的摘要]\n## 第 1–3 轮\n较早的摘要\n\n## 第 4–5 轮\n较近的摘要\n\n"
        "[新交互记录原文]\n[Turn 6]\n[User]: 那就这样\n[Assistant]: 好"
    )


# ========== 为话题命名 ==========


@pytest.mark.asyncio
async def test_naming_material_is_the_first_three_turns_with_user_message_and_reply_clipped():
    """只读最先 3 轮；每轮的用户消息从开头截到 2,000 个字符，回复从最后一条助手正文开始往前取，
    这里最后一条本身就超过上限，之前的过程播报不进材料；工具调用不进材料；用户消息为空的一轮照样
    列出。标题与摘要去掉首尾空白后交回。"""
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
        "[Turn 1]\n[User]: " + "问" * 2000 + "(已截断)\n"
        "[Assistant]: (已截断)\n\n" + "答" * 2000 + "(已截断)\n\n"
        "[Turn 2]\n[User]: \n[Assistant]: 后台任务完成了\n\n"
        "[Turn 3]\n[User]: 第三轮\n[Assistant]: 好"
    )


@pytest.mark.asyncio
async def test_long_title_and_summary_are_clipped():
    """模型写长了：标题截到 50 个字符、摘要截到 200 个字符，各写上截断提示，路由菜单与话题列表
    不跟着变长。"""
    llm = ScriptedLLMService(f'{{"title": "{"题" * 60}", "summary": "{"摘" * 250}"}}')

    named = await _writer(llm).write_name([make_logical_block("q", "a")])

    assert named == ("题" * 50 + "(已截断)", "摘" * 200 + "(已截断)")


# ========== 两件事共用的调用 ==========


def _write_entry(writer: TopicWriter):
    return writer.write_progress_entry([], [make_logical_block("q", "a")], first_turn_number=1)


def _write_name(writer: TopicWriter):
    return writer.write_name([make_logical_block("q", "a")])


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
