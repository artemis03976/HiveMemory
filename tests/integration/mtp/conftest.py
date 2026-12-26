"""
MTP 链路集成测试共享 Fixtures。

KoakumaRuntime 通过提交函数进入真实 workspace 操作入口、读取视图与授权。
只有读取视图的 backing 端口是内存替身，parser、handler、compiler、
alias resolver 与 syscall 执行器仍使用生产实现。
"""

import asyncio

import pytest

from hivememory.agent_runtime.frame import FrameExecutionPolicy
from hivememory.agent_runtime.mtp.context import MTPExecutionResult
from hivememory.config.alice import KoakumaConfig
from hivememory.core.mtp import MTP_LEFT_DELIMITER, MTP_RIGHT_DELIMITER
from hivememory.prompts.mtp import MTPPromptBuilder
from tests.helpers.operations import HarnessKoakumaRuntime
from tests.helpers.workspace import make_runtime_scope


def make_koakuma_runtime(config=None) -> HarnessKoakumaRuntime:
    return HarnessKoakumaRuntime(config=config or KoakumaConfig())


def normalize_worker_agent_mtp_output(text: str) -> str:
    """模拟 WorkerAgent 在检测到 MTP 指令后补全右定界符的输出。"""
    last_open = text.rfind(MTP_LEFT_DELIMITER)
    if last_open == -1:
        return text
    if MTP_RIGHT_DELIMITER in text[last_open:]:
        return text
    return text.rstrip() + " " + MTP_RIGHT_DELIMITER


def simulate_loop_single(koakuma: HarnessKoakumaRuntime, agent_text: str) -> MTPExecutionResult:
    result = asyncio.run(
        koakuma.intercept_and_execute(
            normalize_worker_agent_mtp_output(agent_text),
            context=asyncio.run(
                koakuma.make_context(
                    execution_policy=FrameExecutionPolicy.from_verbs(
                        {"SEARCH", "READ", "RUN", "WRITE", "UPDATE", "CALL"}
                    ),
                    runtime_scope=make_runtime_scope(),
                )
            ),
        )
    )
    assert result is not None, f"执行循环未检测到 MTP 指令。Agent 文本: {agent_text!r}"
    return result


def build_resumed_history(agent_prefix: str, mtp_result: MTPExecutionResult) -> str:
    return agent_prefix + mtp_result.formatted_response


@pytest.fixture
def koakuma() -> HarnessKoakumaRuntime:
    return make_koakuma_runtime(KoakumaConfig())


@pytest.fixture
def mtp_prompt_en() -> str:
    return MTPPromptBuilder(language="en").build()


@pytest.fixture
def mtp_prompt_zh() -> str:
    return MTPPromptBuilder(language="zh").build()
