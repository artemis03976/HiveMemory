"""Gateway Topic Router 与查询分析提示词。

交给模型的材料用 XML 元素分块：候选话题在 ``<active_topics>`` 中，当前会话最近轮次在
``<session_recent_turns>`` 中，两个外层元素写在提示词模板里，这里只渲染其中的元素。正文转义
``&``、``<``、``>``，会话内容里类似标签的文字不会提前结束一个元素。
"""

import html
import re
from collections.abc import Sequence

from hivememory.core.protocol.gateway import GatewaySessionTurn
from hivememory.i18n import get_gateway_prompt_text


def get_topic_router_system_prompt(
    language: str = "zh",
    active_topics_menu: str | None = None,
    session_context: str | None = None,
) -> str:
    """获取只包含话题选择职责的 Topic Router prompt。"""

    template = get_gateway_prompt_text("topic_router_prompt", language)
    return _fill(
        template,
        active_topics_menu=active_topics_menu
        or get_gateway_prompt_text("active_topics_empty", language),
        session_context=session_context
        or get_gateway_prompt_text("session_context_empty", language),
    )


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


def render_session_turns(turns: Sequence[GatewaySessionTurn]) -> str:
    """把当前会话最近轮次渲染为按先后编号的 ``<turn>`` 元素，嵌入 system 提示词。

    会话文本只作参考材料，不作为对话消息发送：以对话消息提供时，模型会接着对话回答用户，
    而不是完成路由或分析，JSON 输出随之为空。
    """
    return "\n".join(
        f'<turn n="{index}">\n{render_turn_body(turn.user_message, turn.assistant_text)}\n</turn>'
        for index, turn in enumerate(turns, 1)
    )


def render_turn_body(user_message: str, assistant_text: str) -> str:
    """一轮的 ``<user>`` 与 ``<assistant>`` 元素，正文转义；没有回复时只有 ``<user>``。

    会话最近轮次与候选话题的最后一轮都用它，同一轮在两处的写法相同，模型由此认出本会话所在的
    话题。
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
    "render_session_turns",
    "render_turn_body",
]
