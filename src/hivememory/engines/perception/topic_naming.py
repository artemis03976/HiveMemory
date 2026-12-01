"""为话题命名：以话题最先几轮的用户消息与回复，写出标题与一句话摘要。

话题建立时标题是“新建话题”，摘要是第一轮的用户消息；话题路由凭候选话题的标题与摘要认出它，
用户消息为空、或只是一句含糊的请求时，路由认不出这个话题。命名在话题收到交互之后读回复，
写出描述这个话题的标题与摘要。

材料是话题最先 ``NAMING_TURN_LIMIT`` 轮，每轮只给用户消息与这一轮全部的回复，各截到
``NAMING_TEXT_LIMIT`` 个字符，与连接器为话题路由补上最近几轮时的截法相同；不渲染工具调用与
思考。标签与感知层的材料相同（``[Turn n]``、``[User]:``、``[Assistant]:``）。提示词中英两份，
按语言设置选用。

输出是一个 JSON 对象 ``{"title": "...", "summary": "..."}``；不是这个形状、或任一项为空时抛出
异常，调用方不写。
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import TYPE_CHECKING

from pydantic import BaseModel

from hivememory.core.models import LogicalBlock
from hivememory.engines.perception.material import format_turn_material
from hivememory.i18n import get_topic_naming_prompt_text
from hivememory.infrastructure.llm.base import complete_with_provider_retry
from hivememory.utils.json_parser import parse_llm_json

if TYPE_CHECKING:
    from hivememory.infrastructure.llm.base import BaseLLMService, LLMRequestParams

# 命名读话题最先这么多轮。
NAMING_TURN_LIMIT = 3
# 每轮的用户消息与回复各截到这么多字符。
NAMING_TEXT_LIMIT = 2000


class _NamingOutput(BaseModel):
    title: str
    summary: str


class TopicNamingWriter:
    """以模型为话题写出标题与一句话摘要；无状态，不读写话题。"""

    def __init__(
        self,
        llm_service: BaseLLMService,
        llm_params: LLMRequestParams,
        *,
        timeout_seconds: float,
    ) -> None:
        self._llm_service = llm_service
        # 输出只有一个 JSON 对象；提供商不支持 JSON 输出时退回普通补全，照样按文本解析。
        self._llm_params = llm_params.model_copy(update={"json_output": True})
        self._timeout_seconds = timeout_seconds

    async def write_name(self, interactions: Sequence[LogicalBlock]) -> tuple[str, str]:
        """以话题的交互记录写出 ``(标题, 摘要)``，只读最先 ``NAMING_TURN_LIMIT`` 轮。

        超过时限抛出 ``TimeoutError``，提供商失败抛出 ``ModelProviderError``，输出不合格抛出
        ``JSONParseError`` 或 ``ValueError``。
        """
        messages = self._build_messages(interactions[:NAMING_TURN_LIMIT])
        async with asyncio.timeout(self._timeout_seconds):
            completion = await complete_with_provider_retry(
                self._llm_service, messages, self._llm_params
            )
        output = parse_llm_json(completion.text, as_model=_NamingOutput)
        title, summary = output.title.strip(), output.summary.strip()
        if not title or not summary:
            raise ValueError("话题的标题或摘要为空")
        return title, summary

    @staticmethod
    def _build_messages(blocks: Sequence[LogicalBlock]) -> list[dict[str, str]]:
        """组装一次调用的消息：系统提示词，与列出这几轮的用户提示词。"""
        interactions = "\n\n".join(
            _render_turn(number, block) for number, block in enumerate(blocks, start=1)
        )
        user_prompt = get_topic_naming_prompt_text("user_prompt").format(interactions=interactions)
        return [
            {"role": "system", "content": get_topic_naming_prompt_text("system_prompt")},
            {"role": "user", "content": user_prompt},
        ]


def _render_turn(number: int, block: LogicalBlock) -> str:
    """一轮的用户消息与全部回复，各截到 ``NAMING_TEXT_LIMIT`` 个字符，前面标上轮次号。"""
    reply = f"[Assistant]: {block.reply_text[:NAMING_TEXT_LIMIT]}"
    material = format_turn_material(block.user_message[:NAMING_TEXT_LIMIT], [reply])
    return f"[Turn {number}]\n{material}"


__all__ = ["TopicNamingWriter"]
