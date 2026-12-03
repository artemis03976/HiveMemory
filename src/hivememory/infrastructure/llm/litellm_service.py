"""
HiveMemory LiteLLM 服务实现

``BaseLLMService`` 的唯一实现：SDK 参数构造、响应解析、流的迭代与关闭、
异常转换与 JSON 模式回退。服务无状态，不读取配置、不持有默认模型，可被
全部使用方共享。
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
from collections.abc import AsyncGenerator, Iterator
from contextlib import contextmanager
from typing import Any

# litellm 在缺省的 DEV 模式下导入时，会把它从安装目录往上找到的 .env 写进进程环境；HiveMemory
# 自己按工作目录读 .env，不导出到进程环境，所以在导入之前关掉这一步。
os.environ.setdefault("LITELLM_MODE", "PRODUCTION")

import litellm  # noqa: E402

from hivememory.core.errors import ModelContextWindowExceededError, ModelProviderError
from hivememory.infrastructure.llm.base import (
    BaseLLMService,
    LLMCompletion,
    LLMRequestParams,
    LLMStreamChunk,
    LLMToolCall,
    LLMUsage,
)

logger = logging.getLogger(__name__)

# 每次调用由本服务自己记录；SDK 逐次调用的 INFO 日志与之重复，只保留它的警告与错误。
logging.getLogger("LiteLLM").setLevel(logging.WARNING)

# SDK 确认的提供商失败；程序异常不属于提供商失败，不在此列。
_PROVIDER_ERRORS = (
    litellm.APIError,
    litellm.OpenAIError,
    litellm.BadGatewayError,
    litellm.APIConnectionError,
    litellm.APIResponseValidationError,
    litellm.BadRequestError,
    litellm.AuthenticationError,
    litellm.PermissionDeniedError,
    litellm.NotFoundError,
    litellm.RateLimitError,
    litellm.Timeout,
    litellm.UnprocessableEntityError,
    litellm.InternalServerError,
    litellm.ServiceUnavailableError,
    litellm.BudgetExceededError,
)

_JSON_RESPONSE_FORMAT = {"type": "json_object"}


@contextmanager
def _translate_provider_errors() -> Iterator[None]:
    """把 SDK 的超窗与提供商失败转换为中立错误；其他异常与取消原样传播。

    超窗在 SDK 中是请求错误的子类，必须先于提供商失败判断。
    """
    try:
        yield
    except litellm.ContextWindowExceededError as error:
        raise ModelContextWindowExceededError("Model context window exceeded.") from error
    except _PROVIDER_ERRORS as error:
        raise ModelProviderError("Model provider request failed.") from error


def _sdk_arguments(messages: list[dict[str, Any]], params: LLMRequestParams) -> dict[str, Any]:
    """按请求参数逐项构造 SDK 参数，不补入请求未携带的项。

    工具按 OpenAI 的 function 形态交给 SDK，由它转换成各提供商的格式。
    """
    arguments: dict[str, Any] = {"model": params.model, "messages": messages}
    optional = {
        "api_key": params.api_key,
        "api_base": params.api_base,
        "temperature": params.temperature,
        "top_p": params.top_p,
        "max_tokens": params.max_tokens,
        "reasoning_effort": params.reasoning_effort,
    }
    arguments.update({key: value for key, value in optional.items() if value is not None})
    if params.stop:
        arguments["stop"] = list(params.stop)
    if params.tools:
        arguments["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in params.tools
        ]
        arguments["tool_choice"] = "auto"
    return arguments


async def _request(arguments: dict[str, Any], *, json_output: bool) -> Any:
    """发出一次 SDK 请求；JSON 模式只在 SDK 明确不支持该参数时退回普通补全。"""
    if json_output:
        try:
            return await litellm.acompletion(**arguments, response_format=_JSON_RESPONSE_FORMAT)
        except litellm.UnsupportedParamsError:
            logger.warning("LLM JSON 参数不受支持，回退为提示词 JSON: model=%s", arguments["model"])
    return await litellm.acompletion(**arguments)


def _usage(response: Any) -> LLMUsage | None:
    """读出 token 用量。litellm 把各提供商报告的缓存命中（DeepSeek 的
    ``prompt_cache_hit_tokens``、OpenAI 的 ``cached_tokens``）统一放在
    ``prompt_tokens_details.cached_tokens``。"""
    usage = getattr(response, "usage", None)
    total_tokens = getattr(usage, "total_tokens", None) if usage else None
    if not isinstance(total_tokens, int):
        return None
    prompt_tokens = getattr(usage, "prompt_tokens", None)
    details = getattr(usage, "prompt_tokens_details", None)
    cached_tokens = getattr(details, "cached_tokens", None) if details else None
    return LLMUsage(
        total_tokens=total_tokens,
        prompt_tokens=prompt_tokens if isinstance(prompt_tokens, int) else 0,
        cached_prompt_tokens=cached_tokens if isinstance(cached_tokens, int) else 0,
    )


async def _close_response(response: Any) -> None:
    """关闭底层流式响应；关闭失败只记录日志，不替换正在传播的异常或取消。"""
    close = getattr(response, "aclose", None)
    if not callable(close):
        return
    try:
        close_result = close()
        if inspect.isawaitable(close_result):
            await close_result
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.warning("关闭 LLM 流式响应失败", exc_info=True)


class LiteLLMService(BaseLLMService):
    """
    LiteLLM 服务实现

    使用 litellm 库统一调用各种 LLM 提供商；组合根创建的同一实例由各使用方
    共享，每次调用的模型与采样参数都来自请求参数。
    """

    async def _complete(
        self,
        messages: list[dict[str, Any]],
        params: LLMRequestParams,
    ) -> LLMCompletion:
        """执行一次完整调用；提供商既没有返回文本也没有返回工具调用时以提供商失败结束。

        assistant 消息取 SDK 归一之后的消息原样，提供商附带的字段（如 DeepSeek 的
        ``reasoning_content``）随之交给调用方，调用方追加进对话即可原样传回。
        """
        logger.debug("调用 LLM: %s, 消息数: %s", params.model, len(messages))
        with _translate_provider_errors():
            response = await _request(
                _sdk_arguments(messages, params), json_output=params.json_output
            )

        choice = response.choices[0] if response.choices else None
        if choice is None or not (
            isinstance(choice.message.content, str) or choice.message.tool_calls
        ):
            logger.warning("LLM 响应既没有文本也没有工具调用 (model=%s)", params.model)
            raise ModelProviderError("Model provider returned no text or tool calls.")

        message = choice.message
        completion = LLMCompletion(
            text=message.content if isinstance(message.content, str) else "",
            tool_calls=tuple(
                LLMToolCall(id=call.id, name=call.function.name, arguments=call.function.arguments)
                for call in message.tool_calls or ()
            ),
            assistant_message=message.model_dump(),
            finish_reason=choice.finish_reason or None,
            usage=_usage(response),
        )
        logger.debug(
            "LLM 调用成功 (model=%s, tokens=%s, tool_calls=%d, finish_reason=%s)",
            params.model,
            completion.usage.total_tokens if completion.usage else None,
            len(completion.tool_calls),
            completion.finish_reason,
        )
        return completion

    async def _stream(
        self,
        messages: list[dict[str, Any]],
        params: LLMRequestParams,
    ) -> AsyncGenerator[LLMStreamChunk, None]:
        """流式调用；建立请求与每次拉取采用与完整调用相同的异常转换。"""
        arguments = {**_sdk_arguments(messages, params), "stream": True}
        with _translate_provider_errors():
            response = await _request(arguments, json_output=params.json_output)

        finish_reason: str | None = None
        try:
            chunks = response.__aiter__()
            while True:
                try:
                    with _translate_provider_errors():
                        chunk = await anext(chunks)
                except StopAsyncIteration:
                    break
                choice = chunk.choices[0] if chunk.choices else None
                if choice is None:
                    continue
                if choice.finish_reason:
                    finish_reason = choice.finish_reason
                delta = choice.delta.content or ""
                if delta:
                    yield LLMStreamChunk(delta=delta)
            yield LLMStreamChunk(finish_reason=finish_reason)
        finally:
            await _close_response(response)


__all__ = ["LiteLLMService"]
