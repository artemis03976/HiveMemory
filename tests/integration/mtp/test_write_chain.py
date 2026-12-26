"""Koakuma WRITE 指令链路集成测试。

真实 parser、handler、workspace 操作入口、授权与读取视图协作；只有存储边界为替身。
"""

import asyncio

import pytest

from hivememory.agent_runtime.frame import FrameExecutionPolicy
from hivememory.config.alice import KoakumaConfig
from tests.helpers.operations import HarnessKoakumaRuntime
from tests.helpers.workspace import make_runtime_scope

from .conftest import (
    make_koakuma_runtime,
    normalize_worker_agent_mtp_output,
)


async def _intercept_and_execute(koakuma: HarnessKoakumaRuntime, assistant_text: str, context=None):
    return await koakuma.intercept_and_execute(
        normalize_worker_agent_mtp_output(assistant_text),
        context=context,
    )


class TestKoakumaWriteChain:
    """通过 MTP 指令验证 Koakuma WRITE 完整链路"""

    @pytest.fixture
    def write_koakuma(self) -> HarnessKoakumaRuntime:
        koakuma = make_koakuma_runtime(KoakumaConfig())
        koakuma.context = asyncio.run(
            koakuma.make_context(
                execution_policy=FrameExecutionPolicy.from_verbs(
                    {"SEARCH", "READ", "RUN", "WRITE", "UPDATE", "CALL"}
                ),
                runtime_scope=make_runtime_scope(),
            )
        )
        return koakuma

    @pytest.mark.asyncio
    async def test_write_missing_content(self, write_koakuma):
        agent_text = '⟪ WRITE | * | reason="no content"'
        result = await _intercept_and_execute(
            write_koakuma, agent_text, context=write_koakuma.context
        )

        assert result is not None
        assert result.pending_alias is None

    @pytest.mark.asyncio
    async def test_unavailable_write_does_not_register_an_intent(self, write_koakuma):
        result = await _intercept_and_execute(
            write_koakuma, '⟪ WRITE | * | content="记录"', context=write_koakuma.context
        )
        assert not result.success
        assert 'code="mtp.system.service_unavailable"' in result.formatted_response
        assert result.pending_alias is None
        assert write_koakuma.registry.size == 0
