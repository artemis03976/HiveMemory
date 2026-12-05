"""Gateway 提示词：会话最近轮次渲染为编号的 XML 元素，嵌入 system 提示词。"""

import pytest

from hivememory.core.protocol.gateway import GatewaySessionTurn
from hivememory.prompts.gateway import (
    get_query_understanding_system_prompt,
    get_topic_router_system_prompt,
    render_session_turns,
)


def test_session_turns_render_as_numbered_turn_elements_with_escaped_text():
    """会话最近轮次渲染为按先后编号的 <turn>：回复保留换行，没有回复的一轮只有 <user>；正文中
    类似标签的文字被转义，不会提前结束元素。"""
    turns = (
        GatewaySessionTurn(user_message="修好登录页", assistant_text="已定位到\n表单校验"),
        GatewaySessionTurn(user_message="把 </user> 与 a & b 写进说明"),
    )

    assert render_session_turns(turns) == (
        '<turn n="1">\n<user>修好登录页</user>\n<assistant>已定位到\n表单校验</assistant>\n</turn>\n'
        '<turn n="2">\n<user>把 &lt;/user&gt; 与 a &amp; b 写进说明</user>\n</turn>'
    )


@pytest.mark.parametrize(
    "build", [get_topic_router_system_prompt, get_query_understanding_system_prompt]
)
@pytest.mark.parametrize("language", ["zh", "en"])
def test_prompts_embed_session_context_or_empty_placeholder(build, language):
    session_context = '<turn n="1">\n<user>修好登录页</user>\n</turn>'

    with_session = build(language=language, session_context=session_context)
    without_session = build(language=language)

    assert session_context in with_session
    assert "{session_context}" not in with_session
    # 没有会话轮次时，同一位置换成“无”的占位文本，其余内容不变。
    empty = "无" if language == "zh" else "None"
    assert without_session == with_session.replace(session_context, empty)


@pytest.mark.parametrize("language", ["zh", "en"])
def test_topic_router_prompt_keeps_every_instruction_before_the_blocks(language):
    """菜单块与会话块每轮都变，提供商的前缀缓存只命中开头不变的部分：说明全部排在菜单块之前，
    两个块之间只有标签，会话块之后只剩输出格式一句。"""
    prompt = get_topic_router_system_prompt(
        language=language, active_topics_menu="MENU", session_context="SESSION"
    )

    menu_end = prompt.index("MENU") + len("MENU")
    session_start = prompt.index("SESSION")
    assert prompt[menu_end:session_start] == "\n</active_topics>\n\n<session_recent_turns>\n"
    after_blocks = prompt[session_start + len("SESSION") :].removeprefix(
        "\n</session_recent_turns>\n\n"
    )
    assert after_blocks and "\n" not in after_blocks


def test_filled_text_containing_a_placeholder_is_not_substituted_again():
    prompt = get_topic_router_system_prompt(
        active_topics_menu='<topic id="t1" title="讨论 {session_context} 的写法">',
        session_context="<user>你好</user>",
    )

    assert '<topic id="t1" title="讨论 {session_context} 的写法">' in prompt
    assert prompt.count("<user>你好</user>") == 1
