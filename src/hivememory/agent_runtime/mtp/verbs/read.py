"""READ 指令的语义处理。"""

from __future__ import annotations

from hivememory.agent_runtime.mtp.context import MTPExecutionContext
from hivememory.core.mtp import (
    MTPCommand,
    MTPResponse,
    MTPResponseStatus,
    MTPWarningInfo,
)
from hivememory.core.mtp.exceptions import (
    AliasNotFoundError,
    InvalidArgumentError,
)
from hivememory.engines.memory_compiler import (
    MemoryCompiler,
    compile_read_results,
    describe_unread_topic_target,
)
from hivememory.workspace.contracts import (
    ResolveReferencesRequest,
)


async def handle_read(
    command: MTPCommand,
    context: MTPExecutionContext,
    *,
    compiler: MemoryCompiler,
) -> MTPResponse:
    """
    处理 READ 指令

    获取记忆原子的 Payload 内容，或话题的历史。支持列表批量读取。

    Type A 数据类响应

    Args:
        command: READ 指令 (target=alias 或 [alias1, alias2])

    Returns:
        MTPResponse: 记忆内容
    """
    if command.target.is_wildcard:
        raise InvalidArgumentError(message_key="mtp.read.wildcard_not_supported")

    aliases = command.target.aliases
    if not aliases:
        raise InvalidArgumentError(message_key="mtp.read.missing_alias")

    results = await context.submit_operation(ResolveReferencesRequest(aliases=tuple(aliases)))
    # 按请求顺序一起编译，输出与 agent 列出的 alias 顺序一致。
    blocks, unresolved = compile_read_results(compiler, results)

    # 全部无效：直接返回错误，话题目标附上纠错提示
    if not blocks:
        raise AliasNotFoundError(
            message_key="mtp.read.alias_not_found",
            params={"aliases": "\n".join(_unresolved_line(aliases[i]) for i in unresolved)},
        )

    # 局部未解析的 alias 交给 warnings 渲染
    warnings = [_unresolved_warning(aliases[i]) for i in unresolved]

    # 正式原子的引用记录已由能力层在交付前完成，协议层只负责输出。
    return MTPResponse(
        status=MTPResponseStatus.SUCCESS,
        content="\n".join(blocks),
        warnings=warnings,
    )


def _unresolved_line(alias: str) -> str:
    hint = describe_unread_topic_target(alias, None)
    return f"  {alias}" if hint is None else f"  {alias}: {hint}"


def _unresolved_warning(alias: str) -> MTPWarningInfo:
    """未解析项的提示：话题目标说明为什么没有读到，其余按 alias 未找到。"""
    hint = describe_unread_topic_target(alias, None)
    if hint is not None:
        return MTPWarningInfo(
            message_key="mtp.read.topic_target_unread", params={"alias": alias, "hint": hint}
        )
    return MTPWarningInfo(message_key="mtp.read.partial_alias_not_found", params={"alias": alias})
