"""MemoryCompiler 统一的记忆到文本编译层。"""

from __future__ import annotations

from hivememory.engines.memory_compiler.compiler import (
    MemoryCompiler,
    compile_read_results,
    readable_source,
)
from hivememory.engines.memory_compiler.handlers.topic import describe_unread_topic_target
from hivememory.engines.memory_compiler.models import (
    CompiledMemory,
    CompiledMemoryArtifact,
    CompiledMemoryEnvelope,
    MemoryCompileOptions,
    MemoryCompileTarget,
    MemoryEnvelopeSection,
    MemoryEnvelopeTarget,
)

__all__ = [
    "MemoryCompiler",
    "MemoryCompileTarget",
    "MemoryEnvelopeTarget",
    "CompiledMemory",
    "CompiledMemoryArtifact",
    "CompiledMemoryEnvelope",
    "MemoryEnvelopeSection",
    "MemoryCompileOptions",
    "compile_read_results",
    "describe_unread_topic_target",
    "readable_source",
]
