"""话题的写作者：以模型为话题写进展记录的一条，以及为话题命名。

两件事都是感知以话题已经收到的交互、调用同一个模型写下的文字，共用一次调用的做法：请求 JSON
输出，在时限内调用（提供商失败重试一次），按各自的输出模型解析，内容为空时抛出异常，调用方不写。
二者的提示词、材料与校验各自独立。

**写进展记录的一条**：以旧进展记录与还没整理的交互，生成这一段新交互带来的进展。输入有三部分：
话题此前写下的进展记录（只作上下文）；还没整理的轮次中已经被折叠的那部分，只有覆盖它们的折叠
记录的摘要；以及折叠之后的交互原文。原文按感知层唯一的材料渲染，每一轮标上它在话题中的轮次号；
结局不是 completed 的轮次在轮首注明，与记忆生成视图相同。提示词只有一份，话题还没有写过一条时
旧进展记录一节写“暂无”，还没整理的轮次都没有被折叠时折叠摘要一节写“无”。输出是
``{"entry": "..."}``。

**为话题命名**：以话题最先几轮的用户消息与回复，写出标题与一句话摘要。话题建立时标题是“新建
话题”，摘要是第一轮的用户消息；话题路由凭候选话题的标题与摘要认出它，用户消息为空、或只是一句
含糊的请求时，路由认不出这个话题。命名在话题收到交互之后读回复，写出描述这个话题的标题与摘要。
材料是话题最先 ``NAMING_TURN_LIMIT`` 轮，每轮只给用户消息与这一轮的回复，各截到
``TURN_TEXT_MAX_CHARS`` 个字符：用户消息从开头截，回复从最后一条助手正文开始往前取，与交给
话题路由的最近几轮截法相同；不渲染工具调用与思考。标签与感知层的材料相同（``[Turn n]``、
``[User]:``、``[Assistant]:``）。截掉了内容的地方写上截断提示。提示词中英两份，按语言设置选用。
输出是 ``{"title": "...", "summary": "..."}``，交回之前截断：标题截到 ``NAMING_TITLE_MAX_CHARS``
个字符，摘要截到话题池节选的长度，与命名之前的摘要相同，超过时都写上截断提示。路由菜单的一行与
话题列表都直接展示这两项，模型写长了不能让它们跟着变长。
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import TYPE_CHECKING

from pydantic import BaseModel

from hivememory.core.models import (
    TURN_TEXT_MAX_CHARS,
    LogicalBlock,
    TopicProgressEntry,
    topic_excerpt,
    truncate_text,
    truncate_turn_reply,
)
from hivememory.engines.perception.material import format_turn_material, render_numbered_turn
from hivememory.i18n import get_progress_record_prompt_text, get_topic_naming_prompt_text
from hivememory.infrastructure.llm.base import complete_with_provider_retry
from hivememory.utils.json_parser import parse_llm_json

if TYPE_CHECKING:
    from hivememory.config.patchouli import GenerationTranscriptConfig
    from hivememory.infrastructure.llm.base import BaseLLMService, LLMRequestParams

# 命名读话题最先这么多轮。
NAMING_TURN_LIMIT = 3
# 命名写下的标题截到这么多字符。
NAMING_TITLE_MAX_CHARS = 50


class _EntryOutput(BaseModel):
    entry: str


class _NamingOutput(BaseModel):
    title: str
    summary: str


class TopicWriter:
    """以模型为话题写进展记录的一条与命名；无状态，不读写话题。"""

    def __init__(
        self,
        llm_service: BaseLLMService,
        llm_params: LLMRequestParams,
        *,
        timeout_seconds: float,
        transcript_config: GenerationTranscriptConfig,
    ) -> None:
        self._llm_service = llm_service
        # 输出只有一个 JSON 对象；提供商不支持 JSON 输出时退回普通补全，照样按文本解析。
        self._llm_params = llm_params.model_copy(update={"json_output": True})
        self._timeout_seconds = timeout_seconds
        self._transcript_config = transcript_config

    async def write_progress_entry(
        self,
        previous_record: Sequence[TopicProgressEntry],
        blocks: Sequence[LogicalBlock],
        *,
        first_turn_number: int,
        folded_summaries: Sequence[str] = (),
    ) -> str:
        """写出进展记录新的一条的正文。

        ``folded_summaries`` 是还没整理的轮次中已经被折叠的那部分的摘要，按折叠顺序；``blocks``
        是其后的交互原文，``first_turn_number`` 是其中第一轮在话题中的轮次号（从 1 开始）。超过
        时限抛出 ``TimeoutError``，提供商失败抛出 ``ModelProviderError``，输出不合格抛出
        ``JSONParseError`` 或 ``ValueError``。
        """
        messages = self._progress_entry_messages(
            previous_record, folded_summaries, blocks, first_turn_number=first_turn_number
        )
        output = await self._complete_json(messages, _EntryOutput)
        text = output.entry.strip()
        if not text:
            raise ValueError("进展记录的正文为空")
        return text

    async def write_name(self, interactions: Sequence[LogicalBlock]) -> tuple[str, str]:
        """以话题的交互记录写出 ``(标题, 摘要)``，只读最先 ``NAMING_TURN_LIMIT`` 轮；交回的两项
        已经截断。

        超过时限抛出 ``TimeoutError``，提供商失败抛出 ``ModelProviderError``，输出不合格抛出
        ``JSONParseError`` 或 ``ValueError``。
        """
        messages = self._naming_messages(interactions[:NAMING_TURN_LIMIT])
        output = await self._complete_json(messages, _NamingOutput)
        title, summary = output.title.strip(), output.summary.strip()
        if not title or not summary:
            raise ValueError("话题的标题或摘要为空")
        return truncate_text(title, NAMING_TITLE_MAX_CHARS), topic_excerpt(summary)

    async def _complete_json[T: BaseModel](
        self, messages: list[dict[str, str]], output_model: type[T]
    ) -> T:
        """在时限内调用一次模型，把回复按 ``output_model`` 解析；两件事共用这一段。"""
        async with asyncio.timeout(self._timeout_seconds):
            completion = await complete_with_provider_retry(
                self._llm_service, messages, self._llm_params
            )
        return parse_llm_json(completion.text, as_model=output_model)

    def _progress_entry_messages(
        self,
        previous_record: Sequence[TopicProgressEntry],
        folded_summaries: Sequence[str],
        blocks: Sequence[LogicalBlock],
        *,
        first_turn_number: int,
    ) -> list[dict[str, str]]:
        """写进展记录一次调用的消息：系统提示词与用户提示词；空的一节写各自的占位说明。"""
        interactions = "\n\n".join(
            render_numbered_turn(number, block, self._transcript_config)
            for number, block in enumerate(blocks, start=first_turn_number)
        )
        rendered_record = "\n\n".join(f"- {entry.text}" for entry in previous_record)
        user_prompt = get_progress_record_prompt_text("user_prompt").format(
            previous_record=rendered_record
            or get_progress_record_prompt_text("previous_record_empty"),
            folded_summaries="\n\n".join(folded_summaries)
            or get_progress_record_prompt_text("folded_summaries_empty"),
            interactions=interactions,
        )
        return [
            {"role": "system", "content": get_progress_record_prompt_text("system_prompt")},
            {"role": "user", "content": user_prompt},
        ]

    @staticmethod
    def _naming_messages(blocks: Sequence[LogicalBlock]) -> list[dict[str, str]]:
        """命名一次调用的消息：系统提示词，与列出这几轮的用户提示词。"""
        interactions = "\n\n".join(
            _render_naming_turn(number, block) for number, block in enumerate(blocks, start=1)
        )
        user_prompt = get_topic_naming_prompt_text("user_prompt").format(interactions=interactions)
        return [
            {"role": "system", "content": get_topic_naming_prompt_text("system_prompt")},
            {"role": "user", "content": user_prompt},
        ]


def _render_naming_turn(number: int, block: LogicalBlock) -> str:
    """命名材料中的一轮：截断之后的用户消息与回复，前面标上轮次号。"""
    reply = f"[Assistant]: {truncate_turn_reply(block.turn_events, TURN_TEXT_MAX_CHARS)}"
    material = format_turn_material(truncate_text(block.user_message, TURN_TEXT_MAX_CHARS), [reply])
    return f"[Turn {number}]\n{material}"


__all__ = ["TopicWriter"]
