"""Gateway Topic Router 与查询分析提示词。

交给模型的材料用 XML 元素分块，外层元素写在提示词模板里，这里只渲染其中的元素。Topic Router
的 system 提示词只有固定的说明；每轮都变的其余候选话题、本会话上一轮所在的话题、会话最近轮次与
本轮输入写在 user 消息里，固定的部分因此能命中提供商的前缀缓存。正文转义 ``&``、``<``、``>``，
会话内容里类似标签的文字不会提前结束一个元素。
"""

import html
import re
from collections.abc import Sequence

from hivememory.core.models import truncate_text
from hivememory.core.protocol.gateway import GatewaySessionTurn
from hivememory.i18n import get_gateway_prompt_text

# 本轮输入超过这么多字符时，只留开头与结尾，中间写一行省略提示：粘贴大段日志或文档的输入，开头
# 说明要做什么，结尾常是对它的要求，中间的正文对选择话题没有帮助。
CURRENT_INPUT_MAX_CHARS = 800
CURRENT_INPUT_HEAD_CHARS = 500
CURRENT_INPUT_TAIL_CHARS = 250


def get_topic_router_system_prompt(language: str = "zh") -> str:
    """Topic Router 的 system 提示词：只有固定的说明，不含每轮都变的内容。"""

    return get_gateway_prompt_text("topic_router_prompt", language)


def get_topic_router_user_prompt(
    language: str = "zh",
    *,
    other_topics_menu: str,
    session_prev_topic: str | None,
    session_context: str,
    current_input: str,
) -> str:
    """Topic Router 的 user 消息：其余候选话题、本会话上一轮所在的话题、会话最近轮次与本轮输入。

    没有上一轮所在的话题时整块省去；其余候选或会话轮次为空时写“无”。
    """

    template = get_gateway_prompt_text("topic_router_user_template", language)
    return _fill(
        template,
        other_topics_menu=other_topics_menu
        or get_gateway_prompt_text("active_topics_empty", language),
        session_prev_topic_block=f"\n{session_prev_topic}\n" if session_prev_topic else "",
        session_context=session_context
        or get_gateway_prompt_text("session_context_empty", language),
        current_input=current_input,
    )


def render_current_input(message: str, language: str = "zh") -> str:
    """本轮输入，正文转义；超过 ``CURRENT_INPUT_MAX_CHARS`` 时只留开头与结尾，中间写省略提示。"""

    if len(message) > CURRENT_INPUT_MAX_CHARS:
        omitted = get_gateway_prompt_text("current_input_omitted", language)
        message = (
            message[:CURRENT_INPUT_HEAD_CHARS]
            + f"\n{omitted}\n"
            + message[-CURRENT_INPUT_TAIL_CHARS:]
        )
    return html.escape(message, quote=False)


def get_query_understanding_system_prompt(
    language: str = "zh",
    topic_context: str | None = None,
    session_context: str | None = None,
) -> str:
    """获取路由后共享查询分析（意图/重写/关键词）的 prompt。"""

    template = get_gateway_prompt_text("query_understanding_prompt", language)
    return _fill(
        template,
        topic_context=topic_context or get_gateway_prompt_text("topic_context_empty", language),
        session_context=session_context
        or get_gateway_prompt_text("session_context_empty", language),
    )


def render_session_turns(
    turns: Sequence[GatewaySessionTurn],
    *,
    latest_chars: int,
    earlier_chars: int,
) -> str:
    """把当前会话最近轮次渲染为按先后编号的 ``<turn>`` 元素。

    交来的轮次没有截过，长度由各个提示词自己决定：最近一轮的用户消息与回复各从开头截到
    ``latest_chars``，更早的轮次截到 ``earlier_chars``，截掉内容时结尾写截断提示。

    会话文本只作参考材料，不作为对话消息发送：以对话消息提供时，模型会接着对话回答用户，
    而不是完成路由或分析，JSON 输出随之为空。
    """
    elements: list[str] = []
    for index, turn in enumerate(turns, 1):
        limit = latest_chars if index == len(turns) else earlier_chars
        body = render_turn_body(
            truncate_text(turn.user_message, limit),
            truncate_text(turn.assistant_text, limit),
        )
        elements.append(f'<turn n="{index}">\n{body}\n</turn>')
    return "\n".join(elements)


def render_turn_body(user_message: str, assistant_text: str) -> str:
    """一轮的 ``<user>`` 与 ``<assistant>`` 元素，正文转义；没有回复时只有 ``<user>``。

    会话最近轮次与候选话题的最后一轮都用它，同一轮在两处的写法相同。
    """
    lines = [f"<user>{html.escape(user_message, quote=False)}</user>"]
    if assistant_text:
        lines.append(f"<assistant>{html.escape(assistant_text, quote=False)}</assistant>")
    return "\n".join(lines)


def _fill(template: str, **values: str) -> str:
    """一次替换全部占位符；填入的话题或会话文本里出现占位符写法时不会被再次替换。"""
    pattern = re.compile("|".join(re.escape("{" + key + "}") for key in values))
    return pattern.sub(lambda match: values[match.group(0)[1:-1]], template)


__all__ = [
    "get_query_understanding_system_prompt",
    "get_topic_router_system_prompt",
    "get_topic_router_user_prompt",
    "render_current_input",
    "render_session_turns",
    "render_turn_body",
]
