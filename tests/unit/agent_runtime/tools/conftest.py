"""syscalls 测试共享 fixture 与 helper。"""

import pytest

from hivememory.prompts.mtp import MTPPromptBuilder


@pytest.fixture
def mtp_prompt_en() -> str:
    return MTPPromptBuilder(language="en").build()


@pytest.fixture
def mtp_prompt_zh() -> str:
    return MTPPromptBuilder(language="zh").build()
