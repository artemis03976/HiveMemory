"""MCP 入口的认证、授权、读取和追踪，使用真实的请求级操作入口。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import yaml

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.components.events.bus import RuntimeEventBus
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.config.access import SystemPrincipalsFile, file_digest
from hivememory.config.app import HiveMemoryConfig
from hivememory.core.access import WorkspaceOperation
from hivememory.core.constants import SYSTEM_AGENT_ID
from hivememory.core.contracts.runtime_events import RuntimeEventType
from hivememory.core.models import IndexLayer, MemoryAtom, MemoryType, PayloadLayer
from hivememory.i18n import Language
from hivememory.mcp_server import create_mcp_server
from hivememory.system.access import (
    SYSTEM_PRINCIPAL_ID,
    SystemActorAccessEntry,
    SystemActorAccessRegistry,
    SystemPrincipalAuthenticator,
)
from hivememory.workspace import WorkspaceActorAccessRegistry
from hivememory.workspace.authentication import ActorAuthenticationGateway, WorkspaceAuthenticator
from hivememory.workspace.authorization import WorkspaceOperationAuthorizer
from hivememory.workspace.capability.actor.agent_profiles import ActorAgentService
from hivememory.workspace.capability.actor.memory import ActorMemoryService
from hivememory.workspace.capability.backing import BusCanonicalReadBackend
from hivememory.workspace.capability.operations import WorkspaceOperationEntry
from hivememory.workspace.process.table import ProcessTable
from hivememory.workspace.process.threads import ProcessThreads
from hivememory.workspace.read_view import WorkspaceReadView
from tests.helpers.mcp import serve_mcp, tool_error, tool_text
from tests.helpers.memory import make_memory_metadata
from tests.helpers.operations import MemoryBackend
from tests.helpers.workspace import INTENT_RECORD_FILE, INTENT_RETENTION, make_actor_access_record

_TOKEN = "token-1"
_HEADERS = {
    "X-Principal-ID": "harness:claude-code",
    "Authorization": f"Bearer {_TOKEN}",
    "X-User-ID": "u1",
    "X-Agent-ID": "claude_code",
}


def _compose(
    allowed_operations: frozenset[WorkspaceOperation],
    principals: SystemActorAccessRegistry | None = None,
    *,
    backing=None,
):
    """与组合根同构地装配接入登记、认证网关、授权者、操作入口、actor API。

    ``principals`` 缺省时使用以环境变量凭据登记 Claude Code 的接入登记。
    """
    principals = principals or SystemActorAccessRegistry(
        [
            SystemActorAccessEntry(
                principal_id="harness:claude-code",
                kind="harness",
                adapters=frozenset({"mcp", "import"}),
                credential_env="HIVEMEMORY_CLAUDE_CODE_TOKEN",
                credential=_TOKEN,
            ),
            SystemActorAccessEntry(
                principal_id="hivememory:http-server",
                adapters=frozenset({"http"}),
                allow_system_actor=True,
            ),
            SystemActorAccessEntry(
                principal_id=SYSTEM_PRINCIPAL_ID,
                adapters=frozenset({"local"}),
                allow_system_actor=True,
            ),
        ]
    )
    actors = WorkspaceActorAccessRegistry(
        [
            make_actor_access_record(
                owner_user_id="u1", agent_id="claude_code", allowed_operations=allowed_operations
            ),
            make_actor_access_record(owner_user_id="u1", agent_id=SYSTEM_AGENT_ID),
        ]
    )
    authorizer = WorkspaceOperationAuthorizer(actors)
    gateway = ActorAuthenticationGateway(
        principals=SystemPrincipalAuthenticator(principals),
        authenticator=WorkspaceAuthenticator(actors),
    )
    bus = GlobalSystemBus()
    read_view = WorkspaceReadView(
        memory_backend=backing,
        backing=BusCanonicalReadBackend(bus),
        atom_capacity=16,
        intent_record_file=INTENT_RECORD_FILE,
        intent_retention=INTENT_RETENTION,
    )
    threads = ProcessThreads(ProcessTable(), admission=gateway, authorizer=authorizer)
    # 真实事件总线：它在发布时从 contextvars 补上 trace。
    runtime_events = RuntimeEventBus()
    entry = WorkspaceOperationEntry(
        ActorMemoryService(operation_authorizer=authorizer, memory_reader=read_view.memory),
        agent=ActorAgentService(operation_authorizer=authorizer, profile_reader=read_view.profiles),
        threads=threads,
        runtime_events=RuntimeEventPublisher(runtime_events),
    )
    system = SimpleNamespace(
        access_gateway=gateway,
        operation_entry=entry,
        config=HiveMemoryConfig(),
        runtime_events=runtime_events,
    )
    return system


_READ_AND_SEARCH = frozenset({WorkspaceOperation.MEMORY_READ, WorkspaceOperation.MEMORY_SEARCH})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("headers", "allowed_operations", "close_gateway", "reason"),
    [
        (
            {**_HEADERS, "Authorization": "Bearer wrong"},
            _READ_AND_SEARCH,
            False,
            "invalid_credential",
        ),
        (_HEADERS, frozenset({WorkspaceOperation.MEMORY_READ}), False, "operation_not_allowed"),
        (_HEADERS, _READ_AND_SEARCH, True, "authentication_gateway_closed"),
        # 没有凭据的 server principal 只能经进程内 adapter 接入，外部请求不能借用它。
        (
            {**_HEADERS, "X-Principal-ID": "hivememory:http-server"},
            _READ_AND_SEARCH,
            False,
            "adapter_mismatch",
        ),
    ],
    ids=["wrong-credential", "operation-not-allowed", "gateway-closed", "server-principal"],
)
async def test_rejected_search_does_not_reach_patchouli(
    headers, allowed_operations, close_gateway, reason
):
    """认证或授权失败时工具返回带 reason 的错误，不读取任何记忆。"""
    system = _compose(allowed_operations)
    if close_gateway:
        system.access_gateway.close()

    async with serve_mcp(create_mcp_server(lambda: system, Language.ZH), headers) as session:
        result = await session.call_tool("memory_search", {"query": "怎么部署"})

    assert tool_error(result)["reason"] == reason


def _memory(alias: str, title: str, content: str) -> MemoryAtom:
    return MemoryAtom(
        meta=make_memory_metadata(user_id="u1", source_agent_id="omni_doll"),
        index=IndexLayer(alias=alias, title=title, summary=title, memory_type=MemoryType.FACT),
        payload=PayloadLayer(content=content),
    )


@pytest.mark.asyncio
async def test_search_then_read_delivers_committed_memory_from_cache():
    """检索得到 alias，再按 alias 读到全文，检索已预热读取缓存。"""
    backing = MemoryBackend()
    backing.memories["deploy_flow"] = _memory(
        "deploy_flow", "部署", "合并到 master 后由 CI 自动部署。"
    )
    system = _compose(_READ_AND_SEARCH, backing=backing)

    async with serve_mcp(create_mcp_server(lambda: system, Language.ZH), _HEADERS) as session:
        found = await session.call_tool("memory_search", {"query": "怎么部署"})
        read = await session.call_tool("memory_read", {"aliases": ["deploy_flow"]})

    assert 'alias="deploy_flow"' in tool_text(found)
    assert "合并到 master 后由 CI 自动部署。" in tool_text(read)
    assert backing.reads == ["retrieve"]


@pytest.mark.asyncio
async def test_each_tool_call_runs_in_its_own_trace_without_a_process():
    """未装配记忆库时真实请求报告不可用，失败事件仍携带各自的 trace。"""
    system = _compose(_READ_AND_SEARCH)

    async with serve_mcp(create_mcp_server(lambda: system, Language.ZH), _HEADERS) as session:
        for name, args in [
            ("memory_search", {"query": "怎么部署"}),
            ("memory_read", {"aliases": ["deploy_flow"]}),
        ]:
            result = await session.call_tool(name, args)
            assert tool_error(result)["error"] == "workspace.resource.unavailable"

    search, read = [
        event
        for event in system.runtime_events.buffer_snapshot
        if event.event_type == RuntimeEventType.ACTOR_OPERATION
    ]
    assert (search.data["operation"], read.data["operation"]) == ("memory.search", "memory.read")
    assert {search.data["entry"], read.data["entry"]} == {"request"}
    assert {search.process_id, read.process_id} == {None}
    assert search.trace_id.startswith("mcp-")
    assert read.trace_id.startswith("mcp-")
    assert search.trace_id != read.trace_id


@pytest.mark.asyncio
async def test_runtime_registered_harness_searches_until_its_credential_rotates(tmp_path):
    """运行时登记得到的凭据可以经 MCP 检索记忆；轮换之后旧凭据被拒，新凭据照常。"""
    path = tmp_path / "system_principals.yaml"
    path.write_text(
        "principals:\n"
        '  - principal_id: "hivememory:system"\n'
        '    adapters: ["local"]\n'
        "    allow_system_actor: true\n",
        encoding="utf-8",
    )
    principals = SystemActorAccessRegistry.from_config(
        SystemPrincipalsFile.model_validate(yaml.safe_load(path.read_text(encoding="utf-8"))),
        file_path=path,
        file_digest=file_digest(path),
        credentials_path=tmp_path / "principals.secrets.yaml",
    )
    _, old = principals.register(
        "harness:claude-code",
        adapters=frozenset({"mcp", "import"}),
        allowed_agent_ids=frozenset({"claude_code"}),
    )
    backing = MemoryBackend()
    backing.memories["deploy_flow"] = _memory(
        "deploy_flow", "部署", "合并到 master 后由 CI 自动部署。"
    )
    system = _compose(_READ_AND_SEARCH, principals=principals, backing=backing)

    async def search(credential: str):
        headers = {**_HEADERS, "Authorization": f"Bearer {credential}"}
        async with serve_mcp(create_mcp_server(lambda: system, Language.ZH), headers) as session:
            return await session.call_tool("memory_search", {"query": "怎么部署"})

    assert 'alias="deploy_flow"' in tool_text(await search(old))

    _, new = principals.rotate_credential("harness:claude-code")

    assert tool_error(await search(old))["reason"] == "invalid_credential"
    assert 'alias="deploy_flow"' in tool_text(await search(new))
