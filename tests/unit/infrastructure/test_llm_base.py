"""LLM 接口模块：带重试的完整调用只对提供商失败重试一次，超窗与程序错误不重试；工具调用的
参数按约定解析为 JSON 对象；完整调用的用量记入当前任务的用量合计。"""

import asyncio

import pytest

from hivememory.core.errors import ModelContextWindowExceededError, ModelProviderError
from hivememory.infrastructure.llm.base import (
    LLMCompletion,
    LLMRequestParams,
    LLMToolCall,
    LLMUsage,
    ModelUsageTally,
    complete_with_provider_retry,
    tally_model_usage,
)
from tests.helpers.llm import ScriptedLLMService, text_completion


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ('{"query": "部署", "mode": "dense"}', {"query": "部署", "mode": "dense"}),
        ('{"query": "部署"', None),
        ('["部署"]', None),
    ],
    ids=["object", "malformed", "json-not-an-object"],
)
def test_tool_call_arguments_parse_only_to_a_json_object(arguments, expected):
    """参数原文是 JSON 对象时解析出来；不合法、或顶层不是对象时为 None，由调用方当作参数错误。"""
    call = LLMToolCall(id="call_1", name="search_memories", arguments=arguments)

    assert call.parsed_arguments() == expected


MESSAGES = [{"role": "user", "content": "Hi"}]
PARAMS = LLMRequestParams(model="test-model")


@pytest.mark.asyncio
async def test_provider_failure_is_retried_once_with_the_same_request():
    llm = ScriptedLLMService(ModelProviderError("transient"), "answer")

    completion = await complete_with_provider_retry(llm, MESSAGES, PARAMS)

    assert completion.text == "answer"
    assert [(call.messages, call.params) for call in llm.calls] == [(MESSAGES, PARAMS)] * 2


@pytest.mark.asyncio
async def test_exhausted_retries_raise_the_last_provider_failure():
    """第二次仍是提供商失败时抛出它，调用方据此按失败收尾，而不是当作没有输出。"""
    last_failure = ModelProviderError("still failing")
    llm = ScriptedLLMService(ModelProviderError("transient"), last_failure)

    with pytest.raises(ModelProviderError) as raised:
        await complete_with_provider_retry(llm, MESSAGES, PARAMS)

    assert raised.value is last_failure
    assert len(llm.calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [ModelContextWindowExceededError("too long"), TypeError("broken prompt wiring")],
    ids=["context-window", "program-error"],
)
async def test_non_retryable_failures_propagate_after_one_attempt(failure):
    """超窗时同一请求必然再次失败，程序错误不属于提供商失败；两者都不重试。"""
    llm = ScriptedLLMService(failure, "answer")

    with pytest.raises(type(failure)) as raised:
        await complete_with_provider_retry(llm, MESSAGES, PARAMS)

    assert raised.value is failure
    assert len(llm.calls) == 1


def _reported(prompt_tokens: int, cached_prompt_tokens: int, total_tokens: int) -> LLMCompletion:
    """提供商报告了用量的一次完整调用结果。"""
    return LLMCompletion(
        text="answer",
        usage=LLMUsage(
            prompt_tokens=prompt_tokens,
            cached_prompt_tokens=cached_prompt_tokens,
            total_tokens=total_tokens,
        ),
    )


@pytest.mark.asyncio
async def test_tally_holds_the_reported_usage_of_calls_made_inside_it():
    """范围内的完整调用按模型分开累加；没有报告用量的调用与离开范围之后的调用不记入。"""
    llm = ScriptedLLMService(
        _reported(100, 80, 110),
        _reported(200, 150, 230),
        _reported(50, 0, 60),
        text_completion("no usage reported"),
        _reported(999, 999, 999),
    )
    flash = LLMRequestParams(model="deepseek/deepseek-flash")
    pro = LLMRequestParams(model="deepseek/deepseek-v4-pro")
    tally = ModelUsageTally()

    with tally_model_usage(tally):
        await llm.complete(MESSAGES, flash)
        await llm.complete(MESSAGES, flash)
        await llm.complete(MESSAGES, pro)
        await llm.complete(MESSAGES, flash)
    await llm.complete(MESSAGES, flash)

    assert tally.as_event_data() == {
        "deepseek/deepseek-flash": {
            "calls": 2,
            "prompt_tokens": 300,
            "cached_prompt_tokens": 230,
            "total_tokens": 340,
        },
        "deepseek/deepseek-v4-pro": {
            "calls": 1,
            "prompt_tokens": 50,
            "cached_prompt_tokens": 0,
            "total_tokens": 60,
        },
    }


@pytest.mark.asyncio
async def test_concurrent_tasks_keep_their_own_tallies():
    """两个并发的任务各自设当前的合计，交错完成的调用只记入发起它的任务的合计。"""
    llm = ScriptedLLMService(_reported(10, 0, 11), _reported(20, 0, 22), _reported(30, 0, 33))
    first_called = asyncio.Event()
    second_called = asyncio.Event()

    async def first_task(tally: ModelUsageTally) -> None:
        with tally_model_usage(tally):
            await llm.complete(MESSAGES, PARAMS)
            first_called.set()
            await second_called.wait()
            await llm.complete(MESSAGES, PARAMS)

    async def second_task(tally: ModelUsageTally) -> None:
        await first_called.wait()
        with tally_model_usage(tally):
            await llm.complete(MESSAGES, PARAMS)
            second_called.set()

    first, second = ModelUsageTally(), ModelUsageTally()
    await asyncio.gather(first_task(first), second_task(second))

    assert (first.as_event_data(), second.as_event_data()) == (
        {
            "test-model": {
                "calls": 2,
                "prompt_tokens": 40,
                "cached_prompt_tokens": 0,
                "total_tokens": 44,
            }
        },
        {
            "test-model": {
                "calls": 1,
                "prompt_tokens": 20,
                "cached_prompt_tokens": 0,
                "total_tokens": 22,
            }
        },
    )
