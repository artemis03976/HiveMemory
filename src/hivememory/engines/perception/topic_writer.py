"""话题的写作者：以模型为话题写一条进展，以及为话题命名。

两件事共用一次调用的做法：请求 JSON 输出，在时限内调用，按各自的输出模型解析，内容为空时抛出
异常、调用方不写；提示词、材料与校验各自独立。命名在提供商失败时重试一次；写一条进展每次只调用一次
模型，什么时候再试由短期记忆的队列决定，不叠加调用级重试。

写一条进展：材料是已有进展的正文（只作上下文，不重复整理它们覆盖的原文）与调用方指定的一段整轮
原文，按感知层的材料渲染，轮次号取各轮在话题时间线上的位置。范围由调用方决定，不读折叠摘要；话题的
标题与摘要可能仍描述早期工作，也不加入材料。写作者只写出这一段的变化，编号、范围与原文依据由短期库
确定。

命名：话题建立时标题是“新建话题”、摘要是第一轮的用户消息，用户消息为空或含糊时话题路由认不出
它。命名读最先几轮的用户消息与每轮最后一条助手消息（各从开头截，不含工具调用与思考），写出标题与
一句话摘要；两项交回前截断，因为路由菜单与话题列表直接展示它们。命名只读每轮的事件：一轮可以由
后台唤醒等引发，没有用户消息时这一项为空。
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import TYPE_CHECKING

from pydantic import BaseModel

from hivememory.core.models import (
    TURN_TEXT_MAX_CHARS,
    ProgressEntry,
    TopicInteraction,
    TurnEvent,
    final_assistant_message,
    topic_excerpt,
    truncate_text,
)
from hivememory.engines.perception.material import format_turn_material, render_numbered_turn
from hivememory.i18n import get_progress_record_prompt_text, get_topic_naming_prompt_text
from hivememory.infrastructure.llm.base import complete_with_provider_retry
from hivememory.utils.json_parser import JSONParseError, parse_llm_json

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
    """以模型为话题写一条进展与命名；无状态，不读写话题与短期库。

    两个写方法超过时限抛出 ``TimeoutError``，提供商失败抛出 ``ModelProviderError``（超窗是它的子类
    ``ModelContextWindowExceededError``）。写进展的输出不合格（解析不了、不合输出模型或正文为空）都抛出
    ``JSONParseError``；命名的输出解析不了时抛出 ``JSONParseError``，标题或摘要为空时抛出 ``ValueError``。
    """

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
        self, entries: Sequence[ProgressEntry], interactions: Sequence[TopicInteraction]
    ) -> str:
        """写出新一条进展的正文，只调用一次模型。

        ``entries`` 是已有进展，按编号排列；``interactions`` 是这一条要整理的整轮原文，按位置排列。
        """
        messages = self._progress_entry_messages(entries, interactions)
        output = await self._complete_json(messages, _EntryOutput, provider_retry=False)
        text = output.entry.strip()
        if not text:
            raise JSONParseError("进展记录的正文为空")
        return text

    async def write_name(self, turns: Sequence[Sequence[TurnEvent]]) -> tuple[str, str]:
        """以话题最先 ``NAMING_TURN_LIMIT`` 轮的事件写出 ``(标题, 摘要)``，交回的两项已经截断。"""
        messages = self._naming_messages(turns[:NAMING_TURN_LIMIT])
        output = await self._complete_json(messages, _NamingOutput, provider_retry=True)
        title, summary = output.title.strip(), output.summary.strip()
        if not title or not summary:
            raise ValueError("话题的标题或摘要为空")
        return truncate_text(title, NAMING_TITLE_MAX_CHARS), topic_excerpt(summary)

    async def _complete_json[T: BaseModel](
        self, messages: list[dict[str, str]], output_model: type[T], *, provider_retry: bool
    ) -> T:
        """在时限内调用模型，把回复按 ``output_model`` 解析；``provider_retry`` 时提供商失败重试一次，
        时限覆盖全部尝试。两件事共用这一段。"""
        async with asyncio.timeout(self._timeout_seconds):
            if provider_retry:
                completion = await complete_with_provider_retry(
                    self._llm_service, messages, self._llm_params
                )
            else:
                completion = await self._llm_service.complete(messages, self._llm_params)
        return parse_llm_json(completion.text, as_model=output_model)

    def _progress_entry_messages(
        self, entries: Sequence[ProgressEntry], interactions: Sequence[TopicInteraction]
    ) -> list[dict[str, str]]:
        """写一条进展一次调用的消息：系统提示词与用户提示词；还没有进展时写占位说明。"""
        rendered_turns = "\n\n".join(
            render_numbered_turn(
                item.position,
                item.interaction.outcome,
                item.interaction.turn_events,
                self._transcript_config,
            )
            for item in interactions
        )
        rendered_entries = "\n\n".join(f"- {entry.text}" for entry in entries)
        user_prompt = get_progress_record_prompt_text("user_prompt").format(
            previous_record=rendered_entries
            or get_progress_record_prompt_text("previous_record_empty"),
            interactions=rendered_turns,
        )
        return [
            {"role": "system", "content": get_progress_record_prompt_text("system_prompt")},
            {"role": "user", "content": user_prompt},
        ]

    @staticmethod
    def _naming_messages(turns: Sequence[Sequence[TurnEvent]]) -> list[dict[str, str]]:
        """命名一次调用的消息：系统提示词，与列出这几轮的用户提示词。"""
        interactions = "\n\n".join(
            _render_naming_turn(number, events) for number, events in enumerate(turns, start=1)
        )
        user_prompt = get_topic_naming_prompt_text("user_prompt").format(interactions=interactions)
        return [
            {"role": "system", "content": get_topic_naming_prompt_text("system_prompt")},
            {"role": "user", "content": user_prompt},
        ]


def _render_naming_turn(number: int, events: Sequence[TurnEvent]) -> str:
    """命名材料中的一轮：截断之后的用户消息与最后一条助手消息，前面标上轮次号。"""
    user_message = next((event.content for event in events if event.kind == "user_message"), "")
    last_message = final_assistant_message(events)
    reply = f"[Assistant]: {truncate_text(last_message, TURN_TEXT_MAX_CHARS)}"
    material = format_turn_material(truncate_text(user_message, TURN_TEXT_MAX_CHARS), [reply])
    return f"[Turn {number}]\n{material}"


__all__ = ["TopicWriter"]
