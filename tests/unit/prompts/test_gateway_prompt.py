"""Gateway 提示词：会话最近轮次与本轮输入的渲染，以及话题路由 user 消息的排布。"""

import pytest

from hivememory.core.protocol.gateway import GatewaySessionTurn
from hivememory.prompts.gateway import (
    get_query_understanding_system_prompt,
    get_topic_router_user_prompt,
    render_current_input,
    render_session_turns,
)


def test_session_turns_render_as_numbered_turn_elements_with_escaped_text():
    """会话最近轮次渲染为按先后编号的 <turn>：回复保留换行，没有回复的一轮只有 <user>；正文中
    类似标签的文字被转义，不会提前结束元素。"""
    turns = (
        GatewaySessionTurn(user_message="修好登录页", assistant_text="已定位到\n表单校验"),
        GatewaySessionTurn(user_message="把 </user> 与 a & b 写进说明"),
    )

    assert render_session_turns(turns, latest_chars=100, earlier_chars=100) == (
        '<turn n="1">\n<user>修好登录页</user>\n<assistant>已定位到\n表单校验</assistant>\n</turn>\n'
        '<turn n="2">\n<user>把 &lt;/user&gt; 与 a &amp; b 写进说明</user>\n</turn>'
    )


def test_session_turns_cut_the_latest_turn_and_earlier_turns_to_their_own_lengths():
    """最近一轮的用户消息与回复各截到 latest_chars，更早的轮次截到 earlier_chars；截掉内容时在结尾
    写服务端的截断提示。"""
    turns = (
        GatewaySessionTurn(user_message="早" * 10, assistant_text="答" * 10),
        GatewaySessionTurn(user_message="近" * 10, assistant_text="回" * 10),
    )

    assert render_session_turns(turns, latest_chars=5, earlier_chars=3) == (
        '<turn n="1">\n<user>早早早(已截断)</user>\n<assistant>答答答(已截断)</assistant>\n</turn>\n'
        '<turn n="2">\n<user>近近近近近(已截断)</user>\n'
        "<assistant>回回回回回(已截断)</assistant>\n</turn>"
    )


def test_long_current_input_keeps_its_head_and_tail_with_an_omission_line():
    """本轮输入超过 800 字时只留开头 500 字与结尾 250 字，中间写一行省略提示；截完再转义。"""
    message = "<" + "头" * 499 + "中" * 100 + "尾" * 250

    assert render_current_input(message, "zh") == (
        "&lt;" + "头" * 499 + "\n…[已省略中间内容]…\n" + "尾" * 250
    )


def test_topic_router_user_prompt_puts_the_previous_topic_between_other_topics_and_session_turns():
    """user 消息依次是其余候选、本会话上一轮所在的话题、会话最近几轮与本轮输入，块之间空一行。"""
    prompt = get_topic_router_user_prompt(
        "zh",
        other_topics_menu='<topic id="t2" title="B">\n</topic>',
        session_prev_topic='<session_prev_topic id="t1" title="A">\n</session_prev_topic>',
        session_context='<turn n="1">\n<user>继续</user>\n</turn>',
        current_input="打个新包",
    )

    assert prompt == (
        '<other_topics>\n<topic id="t2" title="B">\n</topic>\n</other_topics>\n\n'
        '<session_prev_topic id="t1" title="A">\n</session_prev_topic>\n\n'
        '<session_recent_turns>\n<turn n="1">\n<user>继续</user>\n</turn>\n</session_recent_turns>\n\n'
        "<current_input>\n打个新包\n</current_input>"
    )


@pytest.mark.parametrize(("language", "empty"), [("zh", "无"), ("en", "None")])
def test_topic_router_user_prompt_without_previous_topic_omits_the_block(language, empty):
    """没有上一轮所在的话题时整块省去；其余候选与会话轮次为空时写“无”。"""
    prompt = get_topic_router_user_prompt(
        language,
        other_topics_menu="",
        session_prev_topic=None,
        session_context="",
        current_input="你好",
    )

    assert prompt == (
        f"<other_topics>\n{empty}\n</other_topics>\n\n"
        f"<session_recent_turns>\n{empty}\n</session_recent_turns>\n\n"
        "<current_input>\n你好\n</current_input>"
    )


@pytest.mark.parametrize("language", ["zh", "en"])
def test_query_understanding_prompt_embeds_materials_or_empty_placeholders(language):
    """话题背景与会话轮次各在自己的外层元素中；没有时同一位置换成“无”，与其他块的写法一致。"""
    topic_context = '<topic id="t1" title="登录页">\n<summary>修登录页</summary>\n</topic>'
    session_context = '<turn n="1">\n<user>修好登录页</user>\n</turn>'

    with_materials = get_query_understanding_system_prompt(
        language=language, topic_context=topic_context, session_context=session_context
    )
    without_materials = get_query_understanding_system_prompt(language=language)

    assert f"<routed_topic>\n{topic_context}\n</routed_topic>" in with_materials
    assert f"<session_recent_turns>\n{session_context}\n</session_recent_turns>" in with_materials
    empty = "无" if language == "zh" else "None"
    assert without_materials == (
        with_materials.replace(topic_context, empty).replace(session_context, empty)
    )


def test_filled_text_containing_a_placeholder_is_not_substituted_again():
    prompt = get_topic_router_user_prompt(
        other_topics_menu='<topic id="t1" title="讨论 {session_context} 的写法">',
        session_prev_topic=None,
        session_context="<user>你好</user>",
        current_input="继续",
    )

    assert '<topic id="t1" title="讨论 {session_context} 的写法">' in prompt
    assert prompt.count("<user>你好</user>") == 1
