"""Koakuma UPDATE 指令链路集成测试。

真实 parser、handler、workspace 操作入口、授权与读取视图协作；只有存储边界为替身。
"""

import asyncio
from uuid import uuid4

import pytest

from hivememory.agent_runtime.frame import FrameExecutionPolicy
from hivememory.config.alice import KoakumaConfig
from hivememory.core.models import (
    IndexLayer,
    MemoryAtom,
    MemoryType,
    PayloadLayer,
)
from tests.helpers.memory import make_memory_metadata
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


class TestKoakumaUpdateValidation:
    """UPDATE 指令校验: alias 不存在、instruction 缺失等"""

    @pytest.fixture
    def validation_koakuma(self) -> HarnessKoakumaRuntime:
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
    async def test_missing_instruction(self, validation_koakuma):
        # 注册 alias 但不提供 instruction
        validation_koakuma.memories[
            MemoryAtom(
                id=uuid4(),
                meta=make_memory_metadata(user_id="test_user", source_agent_id="test"),
                index=IndexLayer(
                    title="API Port Config",
                    summary="API port configuration fact",
                    memory_type=MemoryType.FACT,
                    alias="fact_api_port",
                ),
                payload=PayloadLayer(content="port = 8080"),
            ).get_alias()
        ] = MemoryAtom(
            id=uuid4(),
            meta=make_memory_metadata(user_id="test_user", source_agent_id="test"),
            index=IndexLayer(
                title="API Port Config",
                summary="API port configuration fact",
                memory_type=MemoryType.FACT,
                alias="fact_api_port",
            ),
            payload=PayloadLayer(content="port = 8080"),
        )
        agent_text = '⟪ UPDATE | fact_api_port | content="some content"'
        result = await _intercept_and_execute(
            validation_koakuma, agent_text, context=validation_koakuma.context
        )

        assert result is not None
        assert (
            "instruction" in result.formatted_response.lower()
            or "error" in result.formatted_response.lower()
        )
        assert result.pending_alias is None

    @pytest.mark.asyncio
    async def test_unavailable_update_does_not_register_an_intent(self, validation_koakuma):
        result = await _intercept_and_execute(
            validation_koakuma,
            '⟪ UPDATE | base | instruction="修正"',
            context=validation_koakuma.context,
        )
        assert not result.success
        assert 'code="mtp.system.service_unavailable"' in result.formatted_response
        assert result.pending_alias is None
        assert validation_koakuma.registry.size == 0
