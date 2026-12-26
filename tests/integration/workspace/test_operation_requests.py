"""真实操作入口、线程句柄与请求的工作 actor 与能力层协作，验证分派、权限与线程结束语义。"""

from __future__ import annotations

import asyncio

import pytest

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.components.events.bus import RecordingRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.core.access import WorkspaceOperation
from hivememory.core.contracts.runtime_events import RuntimeEvent, RuntimeEventType
from hivememory.core.errors import OperationDeniedError, ResourceNotFoundError
from hivememory.core.models import (
    ActorIdentity,
    AgentProfile,
    IndexLayer,
    MemoryAtom,
    MemoryType,
    PayloadLayer,
    PendingAtomStatus,
    WriteFocus,
)
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.workspace.capability.actor.agent_profiles import ActorAgentService
from hivememory.workspace.capability.actor.memory import ActorMemoryService
from hivememory.workspace.capability.backing import BusCanonicalReadBackend
from hivememory.workspace.capability.operations import WorkspaceOperationEntry
from hivememory.workspace.contracts import (
    DeriveCallThreadRequest,
    OperationRequest,
    ResolveReferencesRequest,
    ResolveRunTargetRequest,
    RetrieveRequest,
    SubmitUpdateIntentRequest,
    SubmitWriteIntentRequest,
    ThreadEndedError,
)
from hivememory.workspace.read_view import WorkspaceReadView
from tests.helpers.memory import make_memory_metadata
from tests.helpers.operations import MemoryBackend
from tests.helpers.workspace import (
    INTENT_RECORD_FILE,
    INTENT_RETENTION,
    make_access_composition,
    make_actor_access_record,
)


class _OperationHarness:
    """真实入口、总线 backing 与读取视图；Profile 的 owner 仅在公共 RPC 边界替换。"""

    def __init__(self, *, access) -> None:
        operation_authorizer = access.authorizer
        self.bus = GlobalSystemBus()
        self.call_target = AgentProfile(
            agent_id="call_target", title="CALL 目标", persona="CALL 目标人设", model="call-model"
        )
        self.owner_calls: list[str] = []
        self.events = RecordingRuntimeEventSink()
        self.backing = MemoryBackend()
        self.memories = self.backing.memories
        self.runtime = WorkspaceReadView(
            backing=BusCanonicalReadBackend(self.bus),
            memory_backend=self.backing,
            atom_capacity=32,
            intent_record_file=INTENT_RECORD_FILE,
            intent_retention=INTENT_RETENTION,
        )
        self.registry = self.runtime.intents
        self.bus.register(PatchouliRoutes.GET_AGENT_PROFILE, self._get_profile)
        self.entry = WorkspaceOperationEntry(
            ActorMemoryService(
                operation_authorizer=operation_authorizer,
                memory_reader=self.runtime.memory,
            ),
            agent=ActorAgentService(
                operation_authorizer=operation_authorizer,
                profile_reader=self.runtime.profiles,
            ),
            threads=access.threads,
            runtime_events=RuntimeEventPublisher(self.events),
        )

    async def _get_profile(self, agent_alias):
        self.owner_calls.append(PatchouliRoutes.GET_AGENT_PROFILE)
        if agent_alias != self.call_target.agent_id:
            raise ResourceNotFoundError(
                details={"resource": "agent_profile", "agent_alias": agent_alias}
            )
        return self.call_target


def _operation_events(harness) -> list[RuntimeEvent]:
    """入口发出的 actor 操作事件。"""
    return [
        event
        for event in harness.events.events
        if event.event_type == RuntimeEventType.ACTOR_OPERATION
    ]


def _cold_reads(harness) -> int:
    """持久化边界收到的读取次数；用来观察读取视图是否回源。"""
    return len(harness.backing.reads) + len(harness.owner_calls)


def _seed_base(harness) -> None:
    """为读取和检索准备一个可见的正式原子。"""
    harness.memories["base"] = MemoryAtom(
        meta=make_memory_metadata(user_id="test_user", source_agent_id="test_agent"),
        index=IndexLayer(
            alias="base", title="基础", summary="基础内容", memory_type=MemoryType.FACT
        ),
        payload=PayloadLayer(content="正式基础内容"),
    )


@pytest.fixture
def operation_setup():
    """Profile 用内存替身，其余边界使用同一份真实授权与登记。"""
    access = make_access_composition([make_actor_access_record()])
    harness = _OperationHarness(access=access)
    _seed_base(harness)
    yield harness, access
    harness.runtime.close()
    access.gateway.close()


async def _submit(entry, request, *, thread):
    """CPU 侧的提交面：CALL 派生走入口的生命周期方法，记忆请求走统一分派。"""
    if isinstance(request, DeriveCallThreadRequest):
        return await entry.derive_child_thread(request, thread=thread)
    return await entry.execute(request, thread=thread)


async def _derive_thread(access, process_id="process", *, agent_id="test_agent"):
    """登记主线程并返回它的句柄；线程的工作 actor 来自真实认证，不能由请求构造者指定。"""
    executor = await access.authenticate(agent_id=agent_id)
    return access.register_main_thread(executor, process_id=process_id).handle


def _request_cases():
    """仅枚举公开请求与它们实际需要的 operation。"""
    return [
        pytest.param(
            SubmitWriteIntentRequest(WriteFocus(content="请求正文")),
            WorkspaceOperation.MEMORY_WRITE,
            id="write",
        ),
        pytest.param(
            SubmitUpdateIntentRequest("base", "更新指令"),
            WorkspaceOperation.MEMORY_UPDATE,
            id="update",
        ),
        pytest.param(
            ResolveReferencesRequest(("base",)), WorkspaceOperation.MEMORY_READ, id="read"
        ),
        pytest.param(ResolveRunTargetRequest("base"), WorkspaceOperation.MEMORY_RUN, id="run"),
        pytest.param(
            RetrieveRequest("查询基础内容"), WorkspaceOperation.MEMORY_SEARCH, id="search"
        ),
        pytest.param(
            DeriveCallThreadRequest("call_target"), WorkspaceOperation.AGENT_CALL, id="call"
        ),
    ]


@pytest.fixture
def single_operation_setup():
    """每个场景只登记一项 actor 操作，验证请求不隐含其他许可。"""
    created = []

    async def make(operation: WorkspaceOperation):
        access = make_access_composition(
            [
                make_actor_access_record(allowed_operations={operation}),
                make_actor_access_record(agent_id="call_target", allowed_operations=[]),
            ]
        )
        harness = _OperationHarness(access=access)
        _seed_base(harness)
        created.append((harness, access))
        return harness, access, await _derive_thread(access)

    yield make
    for harness, access in created:
        harness.runtime.close()
        access.gateway.close()


@pytest.mark.asyncio
async def test_call_target_with_only_agent_call_delivers_profile(single_operation_setup):
    """CALL 目标读取只需 agent.call：经 Profile 读取视图交付目标图纸。"""
    harness, _access, thread = await single_operation_setup(WorkspaceOperation.AGENT_CALL)

    child = await harness.entry.derive_child_thread(
        DeriveCallThreadRequest("call_target"), thread=thread
    )

    profile = child.descriptor.agent_profile
    assert (profile.agent_id, profile.persona, profile.model) == (
        "call_target",
        "CALL 目标人设",
        "call-model",
    )
    assert harness.registry.size == 0
    assert _cold_reads(harness) == 1
    (event,) = _operation_events(harness)
    assert (event.status, event.data["operation"], event.data["callee_agent_id"]) == (
        "completed",
        "agent.call",
        "call_target",
    )


@pytest.mark.asyncio
async def test_child_thread_ended_through_entry_rejects_later_submissions(single_operation_setup):
    """入口的生命周期方法派生并结束子线程：结束之后以子线程提交的请求按线程已结束拒绝。"""
    harness, _access, thread = await single_operation_setup(WorkspaceOperation.AGENT_CALL)
    child = await harness.entry.derive_child_thread(
        DeriveCallThreadRequest("call_target"), thread=thread
    )

    harness.entry.end_thread(thread=child.handle)

    with pytest.raises(ThreadEndedError):
        await harness.entry.execute(ResolveReferencesRequest(("base",)), thread=child.handle)
    assert harness.owner_calls == [PatchouliRoutes.GET_AGENT_PROFILE]


@pytest.mark.asyncio
@pytest.mark.parametrize("operation_request,operation", _request_cases())
async def test_request_without_required_operation_is_denied_before_side_effects(
    operation_request, operation
):
    """逐次授权不可被入口绕过；拒绝不得冷读、登记或撤回现有意图。"""
    access = make_access_composition(
        [make_actor_access_record(allowed_operations=set(WorkspaceOperation) - {operation})]
    )
    harness = _OperationHarness(access=access)
    thread = await _derive_thread(access)
    prior = harness.registry.register_write(
        WriteFocus(content="保留意图"),
        belong_to=access.default_workspace,
        from_actor=ActorIdentity(user_id="test_user", agent_id="test_agent"),
        process_id="process",
        thread_id="main",
    )
    try:
        with pytest.raises(OperationDeniedError) as error:
            await _submit(harness.entry, operation_request, thread=thread)
        assert error.value.details["operation"] == operation.value
        assert error.value.details["reason"] == "operation_not_allowed"
        (event,) = _operation_events(harness)
        assert (
            event.status,
            event.severity,
            event.reason,
            event.data["operation"],
            event.data["error_reason"],
        ) == (
            "rejected",
            "warning",
            OperationDeniedError.code,
            operation.value,
            "operation_not_allowed",
        )
        assert harness.registry.size == 1
        assert (
            harness.registry.get(prior.pending_alias, access.default_workspace).status
            == PendingAtomStatus.MATERIALIZING
        )
        assert _cold_reads(harness) == 0
        assert harness.owner_calls == []
    finally:
        harness.runtime.close()
        access.gateway.close()


@pytest.mark.asyncio
async def test_ended_thread_rejects_request_before_dispatch_without_side_effects(
    operation_setup,
):
    """线程已结束时入口在分派前拒绝；各拒绝分支由线程表测试逐项守护。"""
    harness, access = operation_setup
    thread = await _derive_thread(access)
    access.threads.end_all(access.process_table.get("process"))
    with pytest.raises(ThreadEndedError):
        await harness.entry.execute(
            SubmitWriteIntentRequest(WriteFocus(content="请求正文")), thread=thread
        )
    assert harness.registry.size == 0
    assert _cold_reads(harness) == 0
    assert harness.owner_calls == []


@pytest.mark.asyncio
async def test_unknown_request_type_is_programming_error(operation_setup):
    """入口不把尚未注册的请求降级为成功或领域拒绝。"""
    harness, access = operation_setup
    thread = await _derive_thread(access)
    with pytest.raises(TypeError, match="Unsupported operation request: OperationRequest"):
        await harness.entry.execute(OperationRequest[None](), thread=thread)
    assert harness.registry.size == 0
    assert _cold_reads(harness) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_",
    [
        ResolveRunTargetRequest("base"),
        SubmitWriteIntentRequest(WriteFocus(content="正文")),
        SubmitUpdateIntentRequest("base", "更新指令"),
    ],
)
async def test_request_level_submission_rejects_unsupported_operations(operation_setup, request_):
    harness, access = operation_setup
    with pytest.raises(TypeError):
        await harness.entry.execute_request(request_, actor=await access.authenticate())
    assert harness.registry.size == 0
    assert harness.owner_calls == []


def _end_threads(process, threads):
    """Actor 阶段收尾：结束进程的全部线程。"""
    threads.end_all(process)


def _stop_process(process, threads):
    """进程收到停止：线程随之结束，线程表仍待 Actor 阶段收尾才标记结束。"""
    process.record.request_stop()


_CROSSING_CASES = [
    pytest.param(_end_threads, id="threads-ended"),
    pytest.param(_stop_process, id="process-stopped"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt", _CROSSING_CASES)
async def test_call_finishing_profile_load_after_thread_end_cannot_register_child(
    operation_setup, interrupt
):
    """Profile 冷读跨越线程结束或进程停止时重新判定存活，不准入或登记迟到子线程。"""
    harness, access = operation_setup
    thread = await _derive_thread(access)
    entered, release = asyncio.Event(), asyncio.Event()
    original = harness._get_profile

    async def delayed(alias):
        entered.set()
        await release.wait()
        return await original(alias)

    harness.bus.unregister(PatchouliRoutes.GET_AGENT_PROFILE)
    harness.bus.register(PatchouliRoutes.GET_AGENT_PROFILE, delayed)
    task = asyncio.create_task(
        harness.entry.derive_child_thread(DeriveCallThreadRequest("call_target"), thread=thread)
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        process = access.process_table.get("process")
        interrupt(process, access.threads)
        release.set()
        with pytest.raises(ThreadEndedError):
            await asyncio.wait_for(task, timeout=2)
        assert [t.thread_id for t in process.threads.snapshot()] == ["main"]
    finally:
        release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation_request,operation", _request_cases())
async def test_every_actor_request_is_rejected_after_stop_without_side_effects(
    operation_request, operation
):
    """停止被接受后线程即已结束：六项 actor 请求都以生命周期错误拒绝，且不读取、不登记、不派生。

    即使白名单允许该操作、线程表尚未把线程标记为结束，拒绝也发生在分派之前。
    """
    access = make_access_composition(
        [
            make_actor_access_record(allowed_operations={operation}),
            make_actor_access_record(agent_id="call_target", allowed_operations=[]),
        ]
    )
    harness = _OperationHarness(access=access)
    thread = await _derive_thread(access)
    process = access.process_table.get("process")
    try:
        process.record.request_stop()
        with pytest.raises(ThreadEndedError):
            await _submit(harness.entry, operation_request, thread=thread)
        assert harness.registry.size == 0
        assert _cold_reads(harness) == 0
        assert harness.owner_calls == []
        assert [t.thread_id for t in process.threads.snapshot()] == ["main"]
    finally:
        harness.runtime.close()
        access.gateway.close()


@pytest.mark.asyncio
async def test_reference_request_preserves_order_and_missing_items(operation_setup):
    """读取请求交付逐项结果，不因不存在的引用丢失原始顺序。"""
    harness, access = operation_setup
    thread = await _derive_thread(access)
    results = await harness.entry.execute(
        ResolveReferencesRequest(("missing", "base", "base")), thread=thread
    )
    assert [(item.requested_alias, item.kind) for item in results] == [
        ("missing", "not_found"),
        ("base", "atom"),
        ("base", "atom"),
    ]
    assert results[1].atom.payload.content == "正式基础内容"
    assert harness.registry.size == 0


@pytest.mark.asyncio
async def test_read_with_only_memory_read_delivers(single_operation_setup):
    """READ 只需 memory.read：交付逐项结果。"""
    harness, _access, thread = await single_operation_setup(WorkspaceOperation.MEMORY_READ)

    results = await harness.entry.execute(ResolveReferencesRequest(("base",)), thread=thread)

    assert [(item.requested_alias, item.kind) for item in results] == [("base", "atom")]
    assert results[0].atom.payload.content == "正式基础内容"
    assert harness.registry.size == 0
    assert _cold_reads(harness) == 1


@pytest.mark.asyncio
async def test_run_with_only_memory_run_delivers_target(single_operation_setup):
    """RUN 只需 memory.run：交付单个执行目标的解析结果；记忆不可运行，不记录引用。"""
    harness, _access, thread = await single_operation_setup(WorkspaceOperation.MEMORY_RUN)

    result = await harness.entry.execute(ResolveRunTargetRequest("base"), thread=thread)

    assert (result.requested_alias, result.kind) == ("base", "atom")
    assert result.atom.payload.content == "正式基础内容"
    assert harness.registry.size == 0
    assert _cold_reads(harness) == 1


@pytest.mark.asyncio
async def test_search_with_only_memory_search_delivers(single_operation_setup):
    """SEARCH 只需 memory.search：检索结果预热读取视图，但检索不是引用。"""
    harness, _access, thread = await single_operation_setup(WorkspaceOperation.MEMORY_SEARCH)

    atoms = await harness.entry.execute(RetrieveRequest("查询基础内容"), thread=thread)

    assert [(atom.index.alias, atom.payload.content) for atom in atoms] == [
        ("base", "正式基础内容")
    ]
    assert harness.registry.size == 0
    assert _cold_reads(harness) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "allowed_request,allowed_operation,denied_request,denied_operation",
    [
        pytest.param(
            ResolveReferencesRequest(("base",)),
            WorkspaceOperation.MEMORY_READ,
            ResolveRunTargetRequest("base"),
            WorkspaceOperation.MEMORY_RUN,
            id="read-not-run",
        ),
        pytest.param(
            ResolveRunTargetRequest("base"),
            WorkspaceOperation.MEMORY_RUN,
            ResolveReferencesRequest(("base",)),
            WorkspaceOperation.MEMORY_READ,
            id="run-not-read",
        ),
    ],
)
async def test_paired_operations_remain_independent_after_an_authorized_request(
    allowed_request, allowed_operation, denied_request, denied_operation
):
    """获准请求先填充读取缓存，不能使另一操作借已缓存的目标绕过权限检查。

    READ 与 RUN 共用同一读取缓存，任一入口若在授权前查缓存，只有热态才能暴露，
    因此两个方向各保留一例。WRITE 与 UPDATE 在授权前不读取任何共享状态，
    其拒绝由冷态逐请求矩阵覆盖。
    """
    access = make_access_composition(
        [make_actor_access_record(allowed_operations={allowed_operation})]
    )
    harness = _OperationHarness(access=access)
    _seed_base(harness)
    thread = await _derive_thread(access)
    try:
        await harness.entry.execute(allowed_request, thread=thread)
        before_calls = list(harness.backing.reads)
        before_size = harness.registry.size
        with pytest.raises(OperationDeniedError) as error:
            await harness.entry.execute(denied_request, thread=thread)

        assert error.value.details == {
            "operation": denied_operation.value,
            "reason": "operation_not_allowed",
        }
        assert harness.backing.reads == before_calls
        assert harness.registry.size == before_size
    finally:
        harness.runtime.close()
        access.gateway.close()


@pytest.mark.asyncio
async def test_request_level_read_delivers(operation_setup):
    """以请求的工作 actor 经请求级提交读取：交付正式原子。"""
    harness, access = operation_setup
    actor = await access.authenticate()

    results = await harness.entry.execute_request(ResolveReferencesRequest(("base",)), actor=actor)

    assert [(item.requested_alias, item.kind) for item in results] == [("base", "atom")]


@pytest.mark.asyncio
async def test_request_level_search_delivers(operation_setup):
    """以请求的工作 actor 经请求级提交检索：交付检索结果。"""
    harness, access = operation_setup
    actor = await access.authenticate()

    atoms = await harness.entry.execute_request(RetrieveRequest("查询基础内容"), actor=actor)

    assert [atom.index.alias for atom in atoms] == ["base"]


@pytest.mark.asyncio
async def test_inflight_read_finishes_after_thread_end(operation_setup):
    """只读操作已通过入口时自然完成，线程结束不取消调用方或改变读取结果。"""
    harness, access = operation_setup
    thread = await _derive_thread(access)
    started = asyncio.Event()
    release = asyncio.Event()
    original_read = harness.backing.retrieve_by_aliases

    async def delayed_read(aliases, *, scope):
        started.set()
        await release.wait()
        return await original_read(aliases, scope=scope)

    harness.backing.retrieve_by_aliases = delayed_read
    task = asyncio.create_task(
        harness.entry.execute(ResolveReferencesRequest(("base",)), thread=thread)
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        access.threads.end_all(access.process_table.get("process"))
        assert task.cancelling() == 0
        release.set()
        (result,) = await asyncio.wait_for(task, timeout=2)
        assert result.kind == "atom"
        assert result.atom.payload.content == "正式基础内容"
        with pytest.raises(ThreadEndedError):
            await harness.entry.execute(ResolveReferencesRequest(("base",)), thread=thread)
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation_request,summary",
    [
        pytest.param(RetrieveRequest("查询基础内容"), {"result_count": 1}, id="search"),
        pytest.param(
            ResolveReferencesRequest(("base", "missing")),
            {"requested_count": 2, "delivered_count": 1},
            id="read",
        ),
        pytest.param(ResolveRunTargetRequest("base"), {"resolution": "atom"}, id="run"),
    ],
)
async def test_thread_submission_emits_one_completed_event_with_process_and_summary(
    operation_setup, operation_request, summary
):
    """线程提交在操作结束时发一个 actor.operation：带进程与 actor 标签、按操作的摘要，不带请求内容。"""
    harness, access = operation_setup
    thread = await _derive_thread(access, process_id="process-1")

    await _submit(harness.entry, operation_request, thread=thread)

    (event,) = _operation_events(harness)
    assert (event.status, event.severity, event.process_id, event.agent_id) == (
        "completed",
        "info",
        "process-1",
        "test_agent",
    )
    assert event.workspace_id == access.default_workspace.workspace_id
    assert event.data["entry"] == "thread"
    for key, expected in summary.items():
        assert event.data[key] == expected
    assert "查询基础内容" not in str(event.data)


@pytest.mark.asyncio
async def test_unexpected_operation_error_emits_failed_event_and_propagates(operation_setup):
    """意外异常发 failed 并带异常类名，异常原样抛给提交方。"""
    harness, access = operation_setup
    thread = await _derive_thread(access)

    async def broken_retrieve(request):
        raise RuntimeError("storage exploded")

    harness.backing.retrieve = broken_retrieve

    with pytest.raises(RuntimeError):
        await harness.entry.execute(RetrieveRequest("查询基础内容"), thread=thread)

    (event,) = _operation_events(harness)
    assert (event.status, event.severity, event.reason, event.data["error_class"]) == (
        "failed",
        "error",
        "actor_operation_failed",
        "RuntimeError",
    )
