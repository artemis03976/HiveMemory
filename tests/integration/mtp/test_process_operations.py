"""MTP 与真实 workspace 操作入口协作，验证跨轮句柄和结构化拒绝。"""

import pytest

from hivememory.agent_runtime.frame import FrameExecutionPolicy
from hivememory.agent_runtime.mtp.context import MTPExecutionContext
from hivememory.agent_runtime.mtp.runtime import KoakumaRuntime
from hivememory.core.access import WorkspaceOperation
from hivememory.core.models import (
    IndexLayer,
    MemoryAtom,
    MemoryType,
    PayloadLayer,
)
from tests.helpers.memory import make_memory_metadata
from tests.helpers.operations import OperationsHarness
from tests.helpers.workspace import make_identity_scope, make_runtime_scope


@pytest.mark.asyncio
async def test_ended_thread_returns_mtp_system_fault_without_registering():
    """线程结束后不能留下新意图，Alice 仍回填现有结构化系统错误。"""
    harness = OperationsHarness()
    scope = make_runtime_scope()
    submit_operation = await harness.submitter(make_identity_scope())
    harness.close_process("test_run")
    context = MTPExecutionContext(
        execution_policy=FrameExecutionPolicy.from_verbs(
            {"SEARCH", "READ", "RUN", "WRITE", "UPDATE", "CALL"}
        ),
        runtime_scope=scope,
        submit_operation=submit_operation,
        language="zh",
    )
    result = await KoakumaRuntime().execute_mtp('⟪ WRITE | * | content="关闭后不能写入" ⟫', context)
    assert result.response_status == "error"
    assert 'code="mtp.system.fault"' in result.formatted_response
    assert harness.registry.size == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    [
        '⟪ WRITE | * | content="未授权写入" ⟫',
        "⟪ READ | missing | ⟫",
    ],
)
async def test_operation_denial_maps_to_mtp_permission_error(command):
    """操作授权拒绝保持 MTP 权限错误，且不会触发登记或冷读副作用。"""
    harness = OperationsHarness()
    scope = make_runtime_scope()
    context = MTPExecutionContext(
        execution_policy=FrameExecutionPolicy.from_verbs(
            {"SEARCH", "READ", "RUN", "WRITE", "UPDATE", "CALL"}
        ),
        runtime_scope=scope,
        submit_operation=await harness.submitter(make_identity_scope(), allowed_operations=[]),
        language="zh",
    )
    result = await KoakumaRuntime().execute_mtp(command, context)
    assert result.response_status == "error"
    assert 'code="mtp.permission.denied"' in result.formatted_response
    assert harness.registry.size == 0
    assert len(harness.backing.reads) == 0


@pytest.mark.asyncio
async def test_search_without_memory_search_grant_does_not_deliver_or_warm_memories():
    """READ 授权不能代替 SEARCH 授权，拒绝后不交付内容或预热共享缓存。"""
    harness = OperationsHarness()
    atom = MemoryAtom(
        meta=make_memory_metadata(user_id="test_user", source_agent_id="test_agent"),
        index=IndexLayer(
            title="未获检索授权的记忆",
            summary="隐私边界",
            alias="fact_guarded",
            memory_type=MemoryType.FACT,
        ),
        payload=PayloadLayer(content="只读授权不能开启检索"),
    )
    harness.memories[atom.get_alias()] = atom
    scope = make_runtime_scope()
    context = MTPExecutionContext(
        execution_policy=FrameExecutionPolicy.from_verbs(
            {"SEARCH", "READ", "RUN", "WRITE", "UPDATE", "CALL"}
        ),
        runtime_scope=scope,
        submit_operation=await harness.submitter(
            make_identity_scope(), allowed_operations=[WorkspaceOperation.MEMORY_READ]
        ),
        language="zh",
    )

    result = await KoakumaRuntime().execute_mtp('⟪ SEARCH | * | query="记忆" ⟫', context)

    assert result.response_status == "error"
    assert 'code="mtp.permission.denied"' in result.formatted_response
    assert result.response_content == ""
    assert len(harness.backing.reads) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation", "allowed_verb", "denied_verb", "expected_status", "expected_text"),
    [
        (WorkspaceOperation.MEMORY_READ, "READ", "RUN", "success", "print(6 * 7)"),
        (WorkspaceOperation.MEMORY_RUN, "RUN", "READ", "error", "[Not Runnable]"),
    ],
    ids=["read-does-not-grant-run", "run-does-not-grant-read"],
)
async def test_read_and_memory_run_require_independent_operation_permissions(
    operation, allowed_verb, denied_verb, expected_status, expected_text
):
    """READ 与记忆别名的 RUN 各自授权，拒绝不读取资源。

    获准的 READ 交付记忆；获准的 RUN 越过授权、解析到记忆后以不可运行拒绝。
    """
    harness = OperationsHarness()
    atom = MemoryAtom(
        meta=make_memory_metadata(user_id="test_user", source_agent_id="test_agent"),
        index=IndexLayer(
            title="独立执行许可的工具",
            alias="tool_separate_permissions",
            memory_type=MemoryType.FACT,
        ),
        payload=PayloadLayer(content="print(6 * 7)"),
    )
    harness.memories[atom.get_alias()] = atom
    context = MTPExecutionContext(
        execution_policy=FrameExecutionPolicy.from_verbs(
            {"SEARCH", "READ", "RUN", "WRITE", "UPDATE", "CALL"}
        ),
        runtime_scope=make_runtime_scope(),
        submit_operation=await harness.submitter(
            make_identity_scope(), allowed_operations={operation}
        ),
        language="zh",
    )
    koakuma = KoakumaRuntime()

    denied = await koakuma.execute_mtp(f"⟪ {denied_verb} | {atom.get_alias()} | ⟫", context)

    assert denied.response_status == "error"
    assert 'code="mtp.permission.denied"' in denied.formatted_response
    assert len(harness.backing.reads) == 0

    allowed = await koakuma.execute_mtp(f"⟪ {allowed_verb} | {atom.get_alias()} | ⟫", context)

    assert allowed.response_status == expected_status
    assert expected_text in allowed.formatted_response


@pytest.mark.asyncio
async def test_system_run_with_no_actor_operations_executes_without_submission():
    """sys_* 工具保持 Alice 本地执行，不借用 memory.run 或提交任何 actor 请求。"""
    harness = OperationsHarness()
    submit = await harness.submitter(make_identity_scope(), allowed_operations=[])
    requests = []

    async def record_submission(request):
        """观察公开提交端口；任何意外请求仍经真实线程句柄与授权执行。"""
        requests.append(request)
        return await submit(request)

    context = MTPExecutionContext(
        runtime_scope=make_runtime_scope(),
        execution_policy=FrameExecutionPolicy.from_verbs({"RUN"}),
        submit_operation=record_submission,
        language="zh",
    )

    result = await KoakumaRuntime().execute_mtp(
        '⟪ RUN | sys_python_repl | code="print(6 * 7)" ⟫', context
    )

    assert result.response_status == "success"
    assert "42" in result.response_content
    assert requests == []


@pytest.mark.asyncio
async def test_memory_run_without_actor_grant_is_denied_despite_frame_run():
    """frame 的 RUN 供系统工具使用，不能代替 memory.run 的逐次资源授权。"""
    harness = OperationsHarness()
    atom = MemoryAtom(
        meta=make_memory_metadata(user_id="test_user", source_agent_id="test_agent"),
        index=IndexLayer(alias="tool_denied", title="未获授权的代码", memory_type=MemoryType.FACT),
        payload=PayloadLayer(content="print(42)"),
    )
    harness.memories[atom.get_alias()] = atom
    context = MTPExecutionContext(
        runtime_scope=make_runtime_scope(),
        execution_policy=FrameExecutionPolicy.from_verbs({"RUN"}),
        submit_operation=await harness.submitter(make_identity_scope(), allowed_operations=[]),
        language="zh",
    )

    result = await KoakumaRuntime().execute_mtp("⟪ RUN | tool_denied | ⟫", context)

    assert result.response_status == "error"
    assert 'code="mtp.permission.denied"' in result.formatted_response
    assert result.response_content == ""
    assert len(harness.backing.reads) == 0
