"""Librarian：Patchouli 中需要模型写作的业务共用的单步生成。

调用方交来已经渲染好的消息、这次的请求参数、输出结构与时限；这里只调用一次模型，把回复解析成
输出结构。不认识话题、队列或任何库，也不保留这次的材料；什么时候再试由调用方决定。
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from hivememory.utils.json_parser import LLMJSONParser

if TYPE_CHECKING:
    from hivememory.infrastructure.llm.base import BaseLLMService, LLMRequestParams

# 解析失败只交回异常，不写调试日志：校验错误的文本会带出模型回复的字段。
_OUTPUT_PARSER = LLMJSONParser(log_errors=False)


class Librarian:
    """持有共享的模型服务，每次生成在时限内调用一次 ``complete``，不做提供商重试。"""

    def __init__(self, llm: BaseLLMService) -> None:
        self._llm = llm

    async def generate[T: BaseModel](
        self,
        messages: list[dict[str, Any]],
        *,
        params: LLMRequestParams,
        output: type[T],
        timeout: float,
    ) -> T:
        """按 ``output`` 解析的回复。

        超过时限抛出 ``TimeoutError``；提供商的失败原样传出（超窗是 ``ModelProviderError`` 的子类
        ``ModelContextWindowExceededError``）。回复解析不了或不合 ``output`` 时抛出 ``JSONParseError``，
        不给默认值。
        """
        async with asyncio.timeout(timeout):
            reply = await self._llm.complete(messages, params)
        return _OUTPUT_PARSER.parse(reply.text, as_model=output)


__all__ = ["Librarian"]
