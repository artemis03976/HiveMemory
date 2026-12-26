"""MCP 入口的检索与读取。调用方身份仅取自本次请求的认证结果。

每次调用经操作入口提交，不创建进程或派生线程。
"""

import logging
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING, Annotated

from mcp.server.mcpserver import Context, MCPServer
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import Field

from hivememory import __version__
from hivememory.components.trace_context import (
    generate_trace_id,
    reset_trace_context,
    set_trace_context,
)
from hivememory.core.access import WorkingActor
from hivememory.core.errors import ResourceNotFoundError
from hivememory.core.models import (
    MemoryAtom,
    PendingAtom,
    ReferenceResolution,
)
from hivememory.engines.memory_compiler import (
    MemoryCompileOptions,
    MemoryCompiler,
    MemoryCompileTarget,
    MemoryEnvelopeTarget,
    readable_source,
)
from hivememory.i18n import Language
from hivememory.i18n.mcp import get_mcp_text
from hivememory.server.deps import (
    RequestIdentitySelection,
    authenticate_request_actor,
    bearer_credential,
    resolve_principal_claim,
    resolve_request_identity_claims,
)
from hivememory.server.error_handlers import project_error
from hivememory.system.access import MCP_ADAPTER
from hivememory.system.services.import_bus.models import InFlightTurn
from hivememory.workspace.contracts import (
    OperationRequest,
    ResolveReferencesRequest,
    RetrieveRequest,
)

if TYPE_CHECKING:
    from starlette.applications import Starlette

    from hivememory.config.memory_compiler import RetrievalContextStrategyConfig
    from hivememory.system import HiveMemorySystem

logger = logging.getLogger(__name__)

# 检索与读取不改变记忆内容。
_READ_ONLY = ToolAnnotations(read_only_hint=True)


def create_mcp_server(
    get_system: Callable[[], "HiveMemorySystem"], language: Language
) -> MCPServer:
    """构造提供检索和读取的 MCP 服务；门面在每次调用时取得，服务可以先于系统装配。

    服务说明、工具与参数描述和结果文本按 ``language``（HiveMemory 的语言设置）给出，构造后不变。
    """

    def text(key: str) -> str:
        return get_mcp_text(key, language)

    server = _new_server(text("instructions"))
    compiler = MemoryCompiler()

    @server.tool(
        name="memory_search",
        description=text("search_description"),
        annotations=_READ_ONLY,
        structured_output=False,
    )
    async def memory_search(
        query: Annotated[str, Field(min_length=1, description=text("query_description"))],
        ctx: Context,
    ) -> CallToolResult:
        started = time.monotonic()
        headers = ctx.headers or {}
        with _call_trace("memory_search"):
            try:
                system = get_system()
                memories = await _submit(system, headers, RetrieveRequest(semantic_query=query))
                result = _search_text(
                    compiler,
                    memories,
                    system.config.memory_compiler.retrieval_context.strategy,
                    language,
                )
            except Exception as error:
                return _failed("memory_search", headers, started, error)
            _log_call("memory_search", headers, started, f"results={len(memories)}")
            return _text_result(result)

    # Claude Code 连接器按参数名把 aliases 归一化为 READ 的作用对象；改名时同步修改它的识别表。
    # 连接器的工具参数表里读取仍可带 turn，这里照旧接收；读取不确定话题，不使用它。
    @server.tool(
        name="memory_read",
        description=text("read_description"),
        annotations=_READ_ONLY,
        structured_output=False,
    )
    async def memory_read(
        aliases: Annotated[list[str], Field(min_length=1, description=text("aliases_description"))],
        ctx: Context,
        turn: Annotated[InFlightTurn | None, Field(description=text("turn_description"))] = None,
    ) -> CallToolResult:
        started = time.monotonic()
        headers = ctx.headers or {}
        with _call_trace("memory_read"):
            try:
                system = get_system()
                results = await _submit(
                    system, headers, ResolveReferencesRequest(aliases=tuple(aliases))
                )
                result, unresolved = _read_text(compiler, aliases, results, language)
            except Exception as error:
                return _failed("memory_read", headers, started, error)
            _log_call("memory_read", headers, started, f"unresolved={len(unresolved)}")
            return _text_result(result)

    return server


def create_http_app(server: MCPServer) -> "Starlette":
    """无状态、JSON 响应的 streamable HTTP 应用，端点路径为 ``/mcp``。

    每个 HTTP 请求独立处理，不保存 MCP 会话。保留 SDK 默认的 Host 与 Origin
    检查（只接受本机地址），防止 DNS 重绑定。调用之后 ``server.session_manager``
    才存在；挂进宿主应用后 SDK 自己的 lifespan 不会执行，宿主的 lifespan 必须
    运行会话管理器，否则每个请求都会失败。
    """
    return server.streamable_http_app(stateless_http=True, json_response=True)


def _new_server(instructions: str) -> MCPServer:
    """SDK 构造时以 ``logging.basicConfig`` 给根 logger 装自己的输出。

    根 logger 已有 handler 时 ``basicConfig`` 不生效：server 在配置日志之后才构造本服务，
    日志配置总会在根 logger 上装 handler，所以不会多出一份输出。
    """
    # 不提供 subscriptions/listen：工具与资源在运行时不变，没有可推送的变更。该请求的
    # 响应是一条一直打开的流，只在会话管理器退出时结束，而 uvicorn 要等所有连接结束后
    # 才执行宿主的 lifespan 关闭，任何在线的客户端都会让服务停不下来。
    return MCPServer(
        name="hivememory",
        instructions=instructions,
        version=__version__,
        subscriptions=False,
    )


@contextmanager
def _call_trace(tool: str) -> Iterator[None]:
    """一次工具调用在自己的 trace 中进行。

    actor 操作、写入与读当前话题时确定话题引起的 Gateway 被动路由与新建话题的事件
    都继承它，归为同一次运行；日志也带上它。外部 agent 在等待结果，按前台工作呈现。
    """
    tokens = set_trace_context(generate_trace_id("mcp"), tool, "foreground")
    try:
        yield
    finally:
        reset_trace_context(tokens)


async def _authenticate(system: "HiveMemorySystem", headers: Mapping[str, str]) -> WorkingActor:
    """以请求头的声明经统一认证网关认证一次，返回本次调用的工作 actor。

    principal 与凭据由网关核对，用户、Workspace 与 Agent 声明经 server 唯一的
    声明解析与默认回退；声明不合法时在认证前拒绝。工作 actor 不离开本次调用。
    """
    principal_id = resolve_principal_claim(headers.get("x-principal-id"))
    claims = resolve_request_identity_claims(
        RequestIdentitySelection(
            user_id=headers.get("x-user-id"), workspace_id=headers.get("x-workspace-id")
        ),
        require_agent=True,
        agent_id=headers.get("x-agent-id"),
    )
    return await authenticate_request_actor(
        claims,
        gateway=system.access_gateway,
        principal_id=principal_id,
        adapter=MCP_ADAPTER,
        credential=bearer_credential(headers.get("authorization")),
    )


async def _submit[R](
    system: "HiveMemorySystem", headers: Mapping[str, str], request: OperationRequest[R]
) -> R:
    """检索与读取：认证后经请求级提交分派。"""
    actor = await _authenticate(system, headers)
    return await system.operation_entry.execute_request(request, actor=actor)


def _search_text(
    compiler: MemoryCompiler,
    memories: list[MemoryAtom],
    strategy: "RetrievalContextStrategyConfig",
    language: Language,
) -> str:
    """与 Alice 的检索使用同一检索上下文信封与配置的策略。

    信封头尾是提示词中预检索上下文的引导，不适用于工具结果，因此关闭。
    """
    if not memories:
        return get_mcp_text("no_results", language)
    return compiler.compile(
        memories,
        MemoryEnvelopeTarget.RETRIEVAL_CONTEXT,
        MemoryCompileOptions(include_header_footer=False, retrieval_strategy_config=strategy),
    ).text


def _read_text(
    compiler: MemoryCompiler,
    aliases: list[str],
    results: list[ReferenceResolution],
    language: Language,
) -> tuple[str, list[str]]:
    """按请求顺序逐项编译，未解析的 alias 列在末尾；全部未解析时以资源不存在拒绝。

    哪些解析结果可以交付与 MTP READ 共用 ``readable_source``。
    """
    blocks: list[str] = []
    unresolved: list[str] = []
    for alias, result in zip(aliases, results, strict=True):
        source = readable_source(result)
        if source is None:
            unresolved.append(alias)
            continue
        # pending 句柄自带 alias；其余结果按请求的 alias 呈现，redirect 才能标出原名。
        requested_alias = None if isinstance(source, PendingAtom) else alias
        options = MemoryCompileOptions(requested_alias=requested_alias)
        blocks.append(compiler.compile(source, MemoryCompileTarget.READ_RESULT, options).text)
    if not blocks:
        raise ResourceNotFoundError(details={"aliases": unresolved})
    if unresolved:
        blocks.append(get_mcp_text("unresolved", language).format(aliases=", ".join(unresolved)))
    return "\n".join(blocks), unresolved


def _text_result(text: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)])


def _failed(
    tool: str, headers: Mapping[str, str], started: float, error: Exception
) -> CallToolResult:
    """复用 HTTP 出口的错误投影，写入 ``isError`` 的工具结果。

    投影与 HTTP 响应体相同：错误码、安全说明与白名单内的 reason，异常正文
    不公开。服务端错误像 HTTP 入口一样在本次调用边界记录一次完整异常栈。
    """
    status, payload = project_error(error)
    _log_call(
        tool,
        headers,
        started,
        f"error={payload.error}",
        level=logging.ERROR if status >= 500 else logging.WARNING,
        exc_info=error if status >= 500 else None,
    )
    return CallToolResult(
        content=[TextContent(type="text", text=payload.model_dump_json(exclude_none=True))],
        is_error=True,
    )


def _log_call(
    tool: str,
    headers: Mapping[str, str],
    started: float,
    outcome: str,
    *,
    level: int = logging.DEBUG,
    exc_info: Exception | None = None,
) -> None:
    """每次工具调用一行：工具、声明的 principal 与 Agent、结果与耗时。

    成功的调用在 debug 级别记录，经过由操作入口的 ``actor.operation`` 事件记录；失败在
    warning 或 error 级别记录，认证在操作之前被拒绝时这一行是唯一的记录。不记录查询、
    记忆正文与凭据；principal 与 Agent 是请求中的声明，按 ``%r`` 记录，使请求方提供的
    文本保持在一行。
    """
    logger.log(
        level,
        "MCP tool call: tool=%s principal=%r agent=%r %s elapsed_ms=%.0f",
        tool,
        headers.get("x-principal-id"),
        headers.get("x-agent-id"),
        outcome,
        (time.monotonic() - started) * 1000,
        exc_info=exc_info,
    )
