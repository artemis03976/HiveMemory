"""读取结果（``READ_RESULT``）的渲染：正式原子全文、重定向、在途句柄、终态，以及话题句柄的
进展记录索引、条目全文与原文、话题句柄过期的提示。"""

import pytest

from hivememory.engines.memory_compiler.handlers.read import compile_read_result
from hivememory.engines.memory_compiler.ir import (
    MemoryContentIR,
    MemoryIdentityIR,
    MemoryStatusIR,
    MemoryUnitIR,
)
from hivememory.engines.memory_compiler.models import MemoryCompileOptions, MemoryCompileTarget
from hivememory.i18n import set_language


@pytest.fixture(autouse=True)
def reset_language():
    set_language("en")
    yield
    set_language("zh")


def test_compile_read_result_delivers_full_atom_content_beyond_content_limit():
    """读取是取得正文全文的唯一途径：正式原子不按编译选项的正文上限截断。"""
    content = "Deploy step. " * 100
    unit = MemoryUnitIR(
        identity=MemoryIdentityIR(source_kind="atom", alias="fact_deploy"),
        content=MemoryContentIR(title="Deploy", content=content),
        status=MemoryStatusIR(),
    )

    artifact = compile_read_result(
        unit,
        MemoryCompileTarget.READ_RESULT,
        MemoryCompileOptions(language="en", max_content_length=100),
    )

    assert content in artifact.text
    assert "content truncated" not in artifact.text


def test_compile_read_result_renders_redirect():
    unit = MemoryUnitIR(
        identity=MemoryIdentityIR(
            source_kind="resolve_result",
            alias="fact_api",
            redirected_from="draft_old",
        ),
        content=MemoryContentIR(content="Canonical content"),
        status=MemoryStatusIR(is_redirect=True),
    )

    artifact = compile_read_result(
        unit,
        MemoryCompileTarget.READ_RESULT,
        MemoryCompileOptions(language="en"),
    )

    assert artifact.status == "redirect"
    assert "Alias Redirected" in artifact.text
    assert "draft_old" in artifact.text
    assert "fact_api" in artifact.text
    assert "Canonical content" in artifact.text


def test_compile_read_result_renders_pending_update():
    unit = MemoryUnitIR(
        identity=MemoryIdentityIR(source_kind="pending", alias="rev_1"),
        content=MemoryContentIR(instruction="Revise title", content="Updated content"),
        status=MemoryStatusIR(source_state="materializing", source_verb="UPDATE"),
        metadata={"base_alias": "fact_api"},
    )

    artifact = compile_read_result(
        unit,
        MemoryCompileTarget.READ_RESULT,
        MemoryCompileOptions(language="en"),
    )

    assert artifact.source_kind == "pending"
    assert "rev_1" in artifact.text
    assert "fact_api" in artifact.text
    assert "Revise title" in artifact.text
    assert "Updated content" in artifact.text


def test_compile_read_result_renders_failed_terminal_result():
    unit = MemoryUnitIR(
        identity=MemoryIdentityIR(source_kind="resolve_result", alias="draft_failed"),
        content=MemoryContentIR(),
        status=MemoryStatusIR(is_terminal=True, error="generation failed"),
    )

    artifact = compile_read_result(
        unit,
        MemoryCompileTarget.READ_RESULT,
        MemoryCompileOptions(language="en"),
    )

    assert artifact.status == "failed"
    assert "generation failed" in artifact.text
    assert "draft_failed" in artifact.text


def test_compile_read_result_rejects_unknown_source_kind():
    unit = MemoryUnitIR(
        identity=MemoryIdentityIR(source_kind="pending", alias="draft_1"),
        content=MemoryContentIR(),
        status=MemoryStatusIR(source_state="materializing", source_verb=None),
    )
    unit.identity.source_kind = "unknown"

    with pytest.raises(ValueError, match="Unsupported source"):
        compile_read_result(
            unit, MemoryCompileTarget.READ_RESULT, MemoryCompileOptions(language="en")
        )
