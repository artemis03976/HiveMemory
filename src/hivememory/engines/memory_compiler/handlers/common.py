"""target 优先记忆编译处理器的共享辅助函数。"""

from __future__ import annotations

from hivememory.core.errors import MemoryUpdateBaseChangedError
from hivememory.core.models import TOPIC_HANDLE_PREFIX
from hivememory.engines.memory_compiler.ir import MemoryUnitIR
from hivememory.engines.memory_compiler.models import (
    CompiledMemoryArtifact,
    MemoryCompileOptions,
    MemoryCompileTarget,
)
from hivememory.i18n.memory_compiler import (
    get_memory_atom_text,
    get_resolve_result_text,
)


def build_artifact(
    unit: MemoryUnitIR,
    target: MemoryCompileTarget,
    text: str,
    options: MemoryCompileOptions,
) -> CompiledMemoryArtifact:
    metadata = {}
    if unit.identity.source_kind == "atom":
        metadata = {
            "requested_alias": options.requested_alias,
            "canonical_alias": options.canonical_alias or unit.identity.alias,
        }
    elif unit.identity.source_kind == "pending":
        metadata = {
            "requested_alias": options.requested_alias,
            "canonical_alias": options.canonical_alias,
        }

    return CompiledMemoryArtifact(
        target=target,
        text=text,
        source_kind=unit.identity.source_kind,
        alias=unit.identity.alias,
        memory_id=unit.identity.memory_id,
        status=artifact_status(unit),
        metadata=metadata,
    )


def artifact_status(unit: MemoryUnitIR) -> str | None:
    if unit.status.is_redirect:
        return "redirect"
    if unit.status.is_discarded:
        return "discarded"
    if is_resolve_terminal(unit):
        # 全局失败事件只有 alias，不能用可选 error 字段反推生命周期状态。
        if unit.status.source_state in {"failed", "expired"}:
            return unit.status.source_state
        return "failed" if unit.status.error is not None else "expired"
    return unit.status.source_state


def is_resolve_terminal(unit: MemoryUnitIR) -> bool:
    return unit.identity.source_kind == "resolve_result" and unit.status.is_terminal


def render_resolve_terminal(unit: MemoryUnitIR, options: MemoryCompileOptions) -> str:
    status = unit.status
    alias = format_optional_field(unit.identity.alias or options.requested_alias, options.language)

    if status.is_discarded:
        return (
            _resolve_text("resolve_discarded", options.language)
            .format(
                requested_alias=alias,
                message=format_optional_field(status.message, options.language),
                reason=format_optional_field(status.reason, options.language),
            )
            .rstrip()
        )

    if status.source_state == "failed" or status.error is not None:
        # 基础在排队期间被修改的 UPDATE 要先重新读取再更新，不是原样重新提交。
        key = (
            "resolve_failed_base_changed"
            if status.reason == MemoryUpdateBaseChangedError.code
            else "resolve_failed"
        )
        return (
            _resolve_text(key, options.language)
            .format(
                requested_alias=alias,
                error=format_optional_field(status.error, options.language),
                message=format_optional_field(status.message, options.language),
                reason=format_optional_field(status.reason, options.language),
            )
            .rstrip()
        )

    # 话题与写入句柄读不到的原因不同：话题只说明当前无法读取，不透露它是否存在；写入句柄超出了
    # 保留期。
    requested = unit.identity.alias or options.requested_alias or ""
    key = (
        "resolve_topic_expired"
        if requested.strip().startswith(TOPIC_HANDLE_PREFIX)
        else "resolve_expired"
    )
    return _resolve_text(key, options.language).format(requested_alias=alias)


def _resolve_text(key: str, language: str | None = None) -> str:
    return get_resolve_result_text(key, language)


def format_optional_field(value: object, language: str | None = None) -> str:
    if value is None:
        return get_memory_atom_text("memory_field_empty", language)
    text = str(value)
    return text if text else get_memory_atom_text("memory_field_empty", language)
