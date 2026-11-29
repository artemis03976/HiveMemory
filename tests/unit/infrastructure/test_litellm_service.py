"""LiteLLMService：请求参数透传、两种调用形态、工具调用、异常转换与流的关闭；SDK 使用确定性替身。"""

import asyncio
from types import SimpleNamespace

import litellm
import pytest
from litellm.types.utils import Message, Usage
from pydantic import ValidationError

from hivememory.core.errors import ModelContextWindowExceededError, ModelProviderError
from hivememory.infrastructure.llm.base import (
    LLMRequestParams,
    LLMStreamChunk,
    LLMTool,
    LLMToolCall,
    LLMUsage,
)
from hivememory.infrastructure.llm.litellm_service import LiteLLMService


class _RecordingSDK:
    """按顺序返回或抛出预置结果，并记录每次发给 SDK 的参数。"""

    def __init__(self, *results) -> None:
        self.calls: list[dict] = []
        self._results = list(results)

    async def acompletion(self, **kwargs):
        self.calls.append(kwargs)
        result = self._results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


_BLOCK = object()


class _FakeStreamResponse:
    """模拟 SDK 的流式响应：逐项产出、抛出或阻塞，并记录关闭次数。"""

    def __init__(self, items, *, close_error: Exception | None = None) -> None:
        self._items = list(items)
        self._close_error = close_error
        self.pull_blocked = asyncio.Event()
        self.close_calls = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._items:
            raise StopAsyncIteration
        item = self._items.pop(0)
        if item is _BLOCK:
            self.pull_blocked.set()
            await asyncio.Event().wait()
        if isinstance(item, BaseException):
            raise item
        return item

    async def aclose(self) -> None:
        self.close_calls += 1
        if self._close_error is not None:
            raise self._close_error


def _completion_response(
    content, finish_reason="stop", total_tokens=None, **message_fields
) -> SimpleNamespace:
    """SDK 的完整调用响应；消息是 SDK 归一之后的消息类型，提供商附带的字段经它保留。"""
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=Message(content=content, **message_fields), finish_reason=finish_reason
            )
        ],
        usage=SimpleNamespace(total_tokens=total_tokens) if total_tokens is not None else None,
    )


def _stream_chunk(content=None, finish_reason=None) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(delta=SimpleNamespace(content=content), finish_reason=finish_reason)
        ]
    )


def _install(monkeypatch, sdk: _RecordingSDK) -> None:
    monkeypatch.setattr(
        "hivememory.infrastructure.llm.litellm_service.litellm.acompletion", sdk.acompletion
    )


_MESSAGES = [{"role": "user", "content": "hi"}]
_FULL_PARAMS = LLMRequestParams(
    model="mock-model",
    api_key="test-key",
    api_base="https://example.invalid",
    temperature=0.2,
    top_p=0.9,
    max_tokens=64,
    reasoning_effort="none",
    stop=("⟫",),
)
_FULL_SDK_ARGUMENTS = {
    "model": "mock-model",
    "messages": _MESSAGES,
    "api_key": "test-key",
    "api_base": "https://example.invalid",
    "temperature": 0.2,
    "top_p": 0.9,
    "max_tokens": 64,
    "reasoning_effort": "none",
    "stop": ["⟫"],
}


_SEARCH_TOOL = LLMTool(
    name="search",
    description="Search the library.",
    parameters={"type": "object", "properties": {"query": {"type": "string"}}},
)


def _provider_error(error_type):
    return error_type(message="private provider detail", model="mock-model", llm_provider="openai")


async def _drain(stream) -> list[LLMStreamChunk]:
    return [chunk async for chunk in stream]


class TestComplete:
    """完整调用：参数逐项透传、响应与工具调用的解析、JSON 模式。"""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("params", "expected"),
        [
            (_FULL_PARAMS, _FULL_SDK_ARGUMENTS),
            (LLMRequestParams(model="mock-model"), {"model": "mock-model", "messages": _MESSAGES}),
            (
                LLMRequestParams(model="mock-model", tools=(_SEARCH_TOOL,)),
                {
                    "model": "mock-model",
                    "messages": _MESSAGES,
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "search",
                                "description": "Search the library.",
                                "parameters": _SEARCH_TOOL.parameters,
                            },
                        }
                    ],
                    "tool_choice": "auto",
                },
            ),
        ],
        ids=["all-params", "model-only", "tools"],
    )
    async def test_sdk_receives_exactly_the_params_the_request_carries(
        self, monkeypatch, params, expected
    ):
        """请求携带的参数逐项传给 SDK，未携带的项不由实现补入默认值；带工具时以 function 形态
        传入，tool_choice 固定为 auto。"""
        sdk = _RecordingSDK(_completion_response("ok"))
        _install(monkeypatch, sdk)

        await LiteLLMService().complete(_MESSAGES, params)

        assert sdk.calls == [expected]

    @pytest.mark.asyncio
    async def test_returns_text_finish_reason_and_usage(self, monkeypatch):
        _install(
            monkeypatch,
            _RecordingSDK(_completion_response("回复", finish_reason="length", total_tokens=42)),
        )

        completion = await LiteLLMService().complete(_MESSAGES, _FULL_PARAMS)

        assert (completion.text, completion.finish_reason, completion.usage) == (
            "回复",
            "length",
            LLMUsage(total_tokens=42),
        )

    @pytest.mark.asyncio
    async def test_tool_calls_and_the_assistant_message_are_returned(self, monkeypatch):
        """只有工具调用、没有文本时不报错：工具调用按顺序读出，assistant 消息原样交回，其中
        提供商附带的思考内容保留，调用方追加进对话即可传回。"""
        response = _completion_response(
            None,
            finish_reason="tool_calls",
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "search", "arguments": '{"query": "部署"}'},
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "finish", "arguments": "{"},
                },
            ],
            reasoning_content="先检索部署相关的记忆",
        )
        _install(monkeypatch, _RecordingSDK(response))

        completion = await LiteLLMService().complete(
            _MESSAGES, LLMRequestParams(model="mock-model", tools=(_SEARCH_TOOL,))
        )

        assert (completion.text, completion.tool_calls) == (
            "",
            (
                LLMToolCall(id="call_1", name="search", arguments='{"query": "部署"}'),
                LLMToolCall(id="call_2", name="finish", arguments="{"),
            ),
        )
        assert completion.assistant_message["reasoning_content"] == "先检索部署相关的记忆"
        assert [call["id"] for call in completion.assistant_message["tool_calls"]] == [
            "call_1",
            "call_2",
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "usage",
        [
            Usage(
                prompt_tokens=100,
                completion_tokens=5,
                total_tokens=105,
                prompt_cache_hit_tokens=80,
                prompt_cache_miss_tokens=20,
            ),
            Usage(
                prompt_tokens=100,
                completion_tokens=5,
                total_tokens=105,
                prompt_tokens_details={"cached_tokens": 80},
            ),
        ],
        ids=["deepseek", "openai"],
    )
    async def test_usage_separates_prompt_tokens_that_hit_the_provider_cache(
        self, monkeypatch, usage
    ):
        """各提供商报告缓存命中的字段不同，经 litellm 归一后都读成同一个命中数。"""
        response = _completion_response("回复")
        response.usage = usage
        _install(monkeypatch, _RecordingSDK(response))

        completion = await LiteLLMService().complete(_MESSAGES, _FULL_PARAMS)

        assert completion.usage == LLMUsage(
            total_tokens=105, prompt_tokens=100, cached_prompt_tokens=80
        )

    @pytest.mark.asyncio
    async def test_missing_text_and_tool_calls_is_a_provider_failure(self, monkeypatch):
        """提供商既没有返回文本也没有返回工具调用时显式失败，不把缺失伪装成空文本。"""
        _install(monkeypatch, _RecordingSDK(_completion_response(None)))

        with pytest.raises(ModelProviderError, match="returned no text or tool calls"):
            await LiteLLMService().complete(_MESSAGES, _FULL_PARAMS)

    def test_tools_cannot_be_requested_together_with_json_output(self):
        """工具调用与 JSON 对象输出是互斥的作答方式，同时给出时构造请求参数失败。"""
        with pytest.raises(ValidationError, match="tools and json_output"):
            LLMRequestParams(model="mock-model", tools=(_SEARCH_TOOL,), json_output=True)

    @pytest.mark.asyncio
    async def test_json_output_requests_json_object_format(self, monkeypatch):
        sdk = _RecordingSDK(_completion_response('{"ok": true}'))
        _install(monkeypatch, sdk)

        completion = await LiteLLMService().complete(
            _MESSAGES, LLMRequestParams(model="mock-model", json_output=True)
        )

        assert completion.text == '{"ok": true}'
        assert [call.get("response_format") for call in sdk.calls] == [{"type": "json_object"}]

    @pytest.mark.asyncio
    async def test_json_output_falls_back_only_when_sdk_rejects_the_parameter(self, monkeypatch):
        sdk = _RecordingSDK(
            litellm.UnsupportedParamsError(
                "unsupported response_format", model="mock-model", llm_provider="test"
            ),
            _completion_response('{"ok": true}'),
        )
        _install(monkeypatch, sdk)

        completion = await LiteLLMService().complete(
            _MESSAGES, LLMRequestParams(model="mock-model", json_output=True)
        )

        assert completion.text == '{"ok": true}'
        assert [call.get("response_format") for call in sdk.calls] == [
            {"type": "json_object"},
            None,
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("failure", "expected_type"),
        [
            (TypeError("adapter bug"), TypeError),
            (_provider_error(litellm.ServiceUnavailableError), ModelProviderError),
            (asyncio.CancelledError(), asyncio.CancelledError),
        ],
        ids=["program-error", "provider-error", "cancelled"],
    )
    async def test_json_output_does_not_repeat_unrelated_failures(
        self, monkeypatch, failure, expected_type
    ):
        """只有明确的参数不受支持才允许第二次请求；故障和取消不重发。"""
        sdk = _RecordingSDK(failure)
        _install(monkeypatch, sdk)

        with pytest.raises(expected_type):
            await LiteLLMService().complete(
                _MESSAGES, LLMRequestParams(model="mock-model", json_output=True)
            )

        assert len(sdk.calls) == 1


class TestStream:
    """流式调用：延迟请求、分块语义、底层响应的关闭，以及不支持工具。"""

    def test_streaming_with_tools_is_rejected_before_any_request(self, monkeypatch):
        """流式调用不支持工具：带工具时构造流就失败，不发出请求。"""
        sdk = _RecordingSDK()
        _install(monkeypatch, sdk)

        with pytest.raises(ValueError, match="do not support tools"):
            LiteLLMService().complete(
                _MESSAGES, LLMRequestParams(model="mock-model", tools=(_SEARCH_TOOL,)), stream=True
            )

        assert sdk.calls == []

    @pytest.mark.asyncio
    async def test_stream_requests_on_first_pull_and_yields_deltas_then_finish_reason(
        self, monkeypatch
    ):
        response = _FakeStreamResponse(
            [
                _stream_chunk("你好"),
                SimpleNamespace(choices=[]),
                _stream_chunk(None),
                _stream_chunk("世界", finish_reason="stop"),
            ]
        )
        sdk = _RecordingSDK(response)
        _install(monkeypatch, sdk)

        stream = LiteLLMService().complete(_MESSAGES, _FULL_PARAMS, stream=True)
        assert sdk.calls == []
        chunks = await _drain(stream)

        assert chunks == [
            LLMStreamChunk(delta="你好"),
            LLMStreamChunk(delta="世界"),
            LLMStreamChunk(finish_reason="stop"),
        ]
        assert sdk.calls == [{**_FULL_SDK_ARGUMENTS, "stream": True}]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("ending", ["exhausted", "closed_by_caller", "cancelled_during_pull"])
    async def test_underlying_response_is_closed_however_the_stream_ends(self, monkeypatch, ending):
        tail = [] if ending == "exhausted" else [_BLOCK]
        response = _FakeStreamResponse([_stream_chunk("a"), *tail])
        _install(monkeypatch, _RecordingSDK(response))
        stream = LiteLLMService().complete(_MESSAGES, _FULL_PARAMS, stream=True)

        if ending == "exhausted":
            await _drain(stream)
        elif ending == "closed_by_caller":
            assert await anext(stream) == LLMStreamChunk(delta="a")
            await stream.aclose()
        else:
            assert await anext(stream) == LLMStreamChunk(delta="a")
            pull = asyncio.create_task(anext(stream))
            await response.pull_blocked.wait()
            pull.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pull

        assert response.close_calls == 1

    @pytest.mark.asyncio
    async def test_close_failure_does_not_replace_cancellation(self, monkeypatch):
        response = _FakeStreamResponse([_BLOCK], close_error=RuntimeError("close failed"))
        _install(monkeypatch, _RecordingSDK(response))
        stream = LiteLLMService().complete(_MESSAGES, _FULL_PARAMS, stream=True)

        pull = asyncio.create_task(anext(stream))
        await response.pull_blocked.wait()
        pull.cancel()

        with pytest.raises(asyncio.CancelledError):
            await pull
        assert response.close_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["complete", "stream_start", "stream_pull"])
@pytest.mark.parametrize(
    ("provider_type", "error_type", "public_message"),
    [
        (
            litellm.ContextWindowExceededError,
            ModelContextWindowExceededError,
            "Model context window exceeded.",
        ),
        (litellm.RateLimitError, ModelProviderError, "Model provider request failed."),
    ],
)
async def test_provider_errors_are_translated_at_every_boundary(
    monkeypatch, path, provider_type, error_type, public_message
):
    """完整调用、流式启动与拉取分别转换超窗和提供商失败，并保留原因链。"""
    provider_error = _provider_error(provider_type)
    response = _FakeStreamResponse([provider_error])
    sdk = _RecordingSDK(response if path == "stream_pull" else provider_error)
    _install(monkeypatch, sdk)
    service = LiteLLMService()

    with pytest.raises(error_type) as raised:
        if path == "complete":
            await service.complete(_MESSAGES, _FULL_PARAMS)
        else:
            await _drain(service.complete(_MESSAGES, _FULL_PARAMS, stream=True))

    assert type(raised.value) is error_type
    assert str(raised.value) == public_message
    assert raised.value.__cause__ is provider_error
    assert len(sdk.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "failure"),
    [
        ("complete", asyncio.CancelledError()),
        ("stream_start", TypeError("bad wiring")),
        ("stream_pull", TypeError("bad wiring")),
    ],
)
async def test_unclassified_failures_propagate_unchanged(monkeypatch, path, failure):
    """取消与程序错误保持原异常，不能降格成可保守处理的提供商失败。"""
    response = _FakeStreamResponse([failure])
    _install(monkeypatch, _RecordingSDK(response if path == "stream_pull" else failure))
    service = LiteLLMService()

    with pytest.raises(type(failure)) as raised:
        if path == "complete":
            await service.complete(_MESSAGES, _FULL_PARAMS)
        else:
            await _drain(service.complete(_MESSAGES, _FULL_PARAMS, stream=True))

    assert raised.value is failure
