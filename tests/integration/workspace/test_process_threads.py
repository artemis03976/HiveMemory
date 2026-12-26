"""真实进程表、线程表与认证授权协作：线程的派生、结束与唯一的存活判定。"""

from types import SimpleNamespace

import pytest

from hivememory.components.events.bus import NullRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.core.access import WorkingActor, WorkspaceOperation
from hivememory.core.constants import SYSTEM_AGENT_ID
from hivememory.core.errors import AdmissionDeniedError, ScopeRequiredError, ThreadEndedError
from hivememory.core.models import (
    ActorIdentity,
    AgentProfile,
    ExecutionLabels,
)
from hivememory.workspace.contracts import ThreadHandle
from hivememory.workspace.process.events import TaskProcessEventEmitter
from hivememory.workspace.process.table import ProcessPhase, ProcessRecord, ProcessTable
from hivememory.workspace.process.task_process import ProcessRequest, TaskProcess
from hivememory.workspace.process.threads import ProcessThreads, ThreadState
from hivememory.workspace.thread_ports import ResolvedThread
from tests.helpers.workspace import (
    make_access_composition,
    make_actor_access_record,
    make_execution_labels,
)


def profile_of(agent_id):
    """被调用方图纸只需身份：派生以它的 agent_id 做 Workspace 准入。"""
    return AgentProfile(agent_id=agent_id)


async def make_process(access, table, process_id="p"):
    """以认证得到的执行者与系统 root 工作 actor 登记一个处于 Actor 阶段的进程。"""
    events = TaskProcessEventEmitter(RuntimeEventPublisher(NullRuntimeEventSink()))
    labels = make_execution_labels()
    process = TaskProcess(
        record=ProcessRecord(
            process_id=process_id,
            actor=await access.authenticate(),
            system_actor=await access.authenticate_system(),
            labels=labels,
            events=events.for_process(process_id=process_id, labels=labels, trace_id="t"),
        ),
        request=ProcessRequest(
            session_id="test-session", message="派生", target_workspace=access.default_workspace
        ),
        trace_id="t",
    )
    table.register(process)
    process.record.enter_phase(ProcessPhase.ACTOR)
    return process


async def make_process_threads():
    """用户级准入允许 READ，被调用方的精确登记只允许 WRITE，``blocked`` 的登记已禁用；
    主线程已派生。

    返回带 ``access``、``table``、``process``、``threads``、``main`` 属性的命名空间，
    ``main`` 是交给 CPU 驱动的主线程句柄。
    """
    access = make_access_composition(
        [
            make_actor_access_record(
                agent_id=None, allowed_operations=[WorkspaceOperation.MEMORY_READ]
            ),
            make_actor_access_record(
                agent_id="worker", allowed_operations=[WorkspaceOperation.MEMORY_WRITE]
            ),
            make_actor_access_record(agent_id="blocked", enabled=False, allowed_operations=[]),
            make_actor_access_record(agent_id=SYSTEM_AGENT_ID),
        ]
    )
    table = ProcessTable()
    process = await make_process(access, table)
    threads = ProcessThreads(
        table,
        admission=access.gateway,
        authorizer=access.authorizer,
    )
    main = threads.derive_main(process, profile_of("test_agent")).handle
    return SimpleNamespace(access=access, table=table, process=process, threads=threads, main=main)


def registered(process):
    """线程表的可观察登记：按派生顺序的（标识, 父线程, 状态）。"""
    return [(t.thread_id, t.parent_id, t.state) for t in process.threads.snapshot()]


def working_actor(access, agent_id):
    """与执行者同一调用来源、驻留同一 Workspace 的工作 actor。"""
    return WorkingActor(
        principal=access.principal,
        actor=ActorIdentity(user_id=access.default_workspace.owner_user_id, agent_id=agent_id),
        workspace=access.default_workspace,
    )


@pytest.mark.asyncio
async def test_derivation_registers_threads_in_order_with_their_own_descriptors():
    """主线程与子线程依次登记，各自的线程描述与工作 actor 取自己的身份。

    子线程标识按派生顺序分配，快照按被调用方的精确登记读取；主线程标签是注册
    标签，子线程标签是被调用方与注册时的 workspace。解析得到的工作 actor 是
    线程自己的身份：主线程为执行者，子线程为被调用方。
    """
    chain = await make_process_threads()
    process, threads, main = chain.process, chain.threads, chain.main
    first = threads.derive_child(parent=main, profile=profile_of("worker"))
    second = threads.derive_child(parent=main, profile=profile_of("other"))

    main_descriptor = process.threads.get("main").descriptor
    assert main_descriptor.labels == process.record.labels
    assert main_descriptor.agent_profile == profile_of("test_agent")
    assert main_descriptor.allowed_operations == frozenset({WorkspaceOperation.MEMORY_READ})
    assert first.descriptor.thread_id == "child-1"
    assert first.descriptor.agent_profile.agent_id == "worker"
    assert first.descriptor.labels == ExecutionLabels(
        agent_id="worker", workspace_id=main_descriptor.labels.workspace_id
    )
    assert first.descriptor.allowed_operations == frozenset({WorkspaceOperation.MEMORY_WRITE})
    assert second.descriptor.allowed_operations == frozenset({WorkspaceOperation.MEMORY_READ})
    assert registered(process) == [
        ("main", None, ThreadState.RUNNING),
        ("child-1", "main", ThreadState.RUNNING),
        ("child-2", "main", ThreadState.RUNNING),
    ]
    assert threads.resolve(main).actor == process.record.actor
    assert threads.resolve(second.handle) == ResolvedThread(
        process_id="p", thread_id="child-2", actor=working_actor(chain.access, "other")
    )


@pytest.mark.asyncio
async def test_child_derivation_after_gateway_closes_keeps_main_principal_and_workspace():
    """网关关闭只拒绝新认证：已有进程仍能为子线程准入，子工作 actor 只换 Agent。"""
    chain = await make_process_threads()
    chain.access.gateway.close()

    child = chain.threads.derive_child(parent=chain.main, profile=profile_of("worker"))

    resolved = chain.threads.resolve(child.handle)
    assert resolved.actor == working_actor(chain.access, "worker")
    assert resolved.actor.principal == chain.process.record.actor.principal
    assert resolved.actor.workspace == chain.process.record.actor.workspace


@pytest.mark.asyncio
async def test_end_all_ends_every_thread_idempotently_and_keeps_registrations():
    """结束全部线程并保留登记；重复结束是空操作，标识不复用，已结束的线程不再解析。"""
    chain = await make_process_threads()
    process, threads, main = chain.process, chain.threads, chain.main
    child = threads.derive_child(parent=main, profile=profile_of("worker"))

    threads.end_all(process)
    threads.end_all(process)

    assert registered(process) == [
        ("main", None, ThreadState.ENDED),
        ("child-1", "main", ThreadState.ENDED),
    ]
    for handle in (main, child.handle):
        with pytest.raises(ThreadEndedError):
            threads.resolve(handle)
    assert process.threads.next_child_id() == "child-2"


@pytest.mark.asyncio
async def test_main_thread_is_derived_only_once_per_process():
    """主线程唯一：已有登记时再次派生以接线缺陷拒绝，登记不变。"""
    chain = await make_process_threads()
    before = registered(chain.process)
    with pytest.raises(ScopeRequiredError, match="已经登记"):
        chain.threads.derive_main(chain.process, profile_of("test_agent"))
    assert registered(chain.process) == before


def after_stop_requested(chain):
    """用户的停止已被接受，线程登记仍为运行。"""
    chain.process.record.request_stop()
    return chain.main


def after_threads_ended(chain):
    """Actor 阶段收尾已结束全部线程。"""
    chain.threads.end_all(chain.process)
    return chain.main


def after_process_closed(chain):
    """进程已从进程表注销，线程登记仍为运行。"""
    chain.table.close(chain.process)
    return chain.main


def foreign_handle(chain):
    """按主线程的标识另造的句柄：标识相同，但不是线程表登记的那一个。"""
    return ThreadHandle(process_id=chain.main.process_id, thread_id=chain.main.thread_id)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prepare, error",
    [
        pytest.param(after_stop_requested, ThreadEndedError, id="stopped"),
        pytest.param(after_threads_ended, ThreadEndedError, id="ended"),
        pytest.param(after_process_closed, ThreadEndedError, id="process-closed"),
        pytest.param(foreign_handle, ScopeRequiredError, id="foreign-handle"),
    ],
)
async def test_liveness_is_judged_once_for_resolution_and_derivation(prepare, error):
    """解析与派生共用同一个存活判定：线程未结束且进程仍在运行，接线缺陷另行区分。

    停止只改变进程结局、结束只标记线程、注销使进程离开进程表，三者都是“线程
    已结束”；登记的不是这一个句柄属于接线缺陷。拒绝时线程表不变。
    """
    chain = await make_process_threads()
    caller = prepare(chain)
    before = registered(chain.process)

    with pytest.raises(error):
        chain.threads.resolve(caller)
    with pytest.raises(error):
        chain.threads.derive_child(parent=caller, profile=profile_of("worker"))
    assert registered(chain.process) == before


@pytest.mark.asyncio
async def test_resolution_ignores_phase():
    """主线程从 PREPARE 起即可解析，存活判断不依赖阶段。"""
    chain = await make_process_threads()
    for phase in (ProcessPhase.PREPARE, ProcessPhase.FINALIZE):
        chain.process.record.enter_phase(phase)
        assert chain.threads.resolve(chain.main).thread_id == "main"


@pytest.mark.asyncio
async def test_only_main_thread_can_derive():
    """子线程不能再派生：拒绝且不登记。"""
    chain = await make_process_threads()
    child = chain.threads.derive_child(parent=chain.main, profile=profile_of("worker"))
    before = registered(chain.process)
    with pytest.raises(ScopeRequiredError, match="主线程"):
        chain.threads.derive_child(parent=child.handle, profile=profile_of("other"))
    assert registered(chain.process) == before


@pytest.mark.asyncio
async def test_thread_of_another_process_cannot_derive_into_it():
    """线程只属于自己的进程：另一进程的主线程派生只登记到它自己的线程表。"""
    chain = await make_process_threads()
    other = await make_process(chain.access, chain.table, process_id="q")
    other_main = chain.threads.derive_main(other, profile_of("test_agent")).handle

    child = chain.threads.derive_child(parent=other_main, profile=profile_of("worker"))

    assert chain.threads.resolve(child.handle).process_id == "q"
    assert [t.thread_id for t in other.threads.snapshot()] == ["main", "child-1"]
    assert [t.thread_id for t in chain.process.threads.snapshot()] == ["main"]


class _FailingSnapshotAuthorizer:
    """真实授权者的代理：只让操作快照读取失败，模拟准入之后、登记之前的失败。"""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def allowed_operations(self, actor):
        raise RuntimeError("snapshot unavailable")


def derive_as(agent_id):
    """以给定被调用方派生：未准入与保留 system 都由准入拒绝。"""

    def derive(chain):
        chain.threads.derive_child(parent=chain.main, profile=profile_of(agent_id))

    return derive


def derive_without_agent_id(chain):
    """图纸缺少身份。"""
    chain.threads.derive_child(parent=chain.main, profile=AgentProfile())


def derive_with_failing_snapshot(chain):
    """被调用方准入通过，读取操作快照失败。"""
    failing = ProcessThreads(
        chain.table,
        admission=chain.access.gateway,
        authorizer=_FailingSnapshotAuthorizer(chain.access.authorizer),
    )
    failing.derive_child(parent=chain.main, profile=profile_of("worker"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "derive, error, reason",
    [
        pytest.param(
            derive_as("system"), AdmissionDeniedError, "system_actor_not_allowed", id="system"
        ),
        pytest.param(
            derive_as("blocked"), AdmissionDeniedError, "actor_not_admitted", id="unadmitted"
        ),
        pytest.param(derive_without_agent_id, ValueError, None, id="no-agent-id"),
        pytest.param(derive_with_failing_snapshot, RuntimeError, None, id="snapshot-failure"),
    ],
)
async def test_failed_derivation_leaves_no_registration(derive, error, reason):
    """准入拒绝、图纸缺少身份与快照读取失败都不留下登记，也不消耗子线程编号。

    被调用方准入失败时明确拒绝，不退回调用方身份；下一次成功派生仍得到
    ``child-1``。
    """
    chain = await make_process_threads()
    before = registered(chain.process)

    with pytest.raises(error) as raised:
        derive(chain)

    if reason is not None:
        assert raised.value.details["reason"] == reason
    assert registered(chain.process) == before
    assert chain.process.threads.next_child_id() == "child-1"
    child = chain.threads.derive_child(parent=chain.main, profile=profile_of("worker"))
    assert child.descriptor.thread_id == "child-1"


@pytest.mark.asyncio
async def test_end_child_ends_only_that_child_idempotently():
    """CALL 返回时结束子线程：记为结束，之后解析与重复结束分别拒绝与空操作。

    主线程与其他子线程不受影响；标识不复用。
    """
    chain = await make_process_threads()
    first = chain.threads.derive_child(parent=chain.main, profile=profile_of("worker"))
    second = chain.threads.derive_child(parent=chain.main, profile=profile_of("other"))

    chain.threads.end_child(first.handle)
    chain.threads.end_child(first.handle)

    assert registered(chain.process) == [
        ("main", None, ThreadState.RUNNING),
        ("child-1", "main", ThreadState.ENDED),
        ("child-2", "main", ThreadState.RUNNING),
    ]
    with pytest.raises(ThreadEndedError):
        chain.threads.resolve(first.handle)
    assert chain.threads.resolve(second.handle).thread_id == "child-2"
    third = chain.threads.derive_child(parent=chain.main, profile=profile_of("worker"))
    assert third.descriptor.thread_id == "child-3"


@pytest.mark.asyncio
async def test_end_child_after_stop_still_ends_child():
    """停止被接受后线程已视为结束，CPU 的结束照常记为结束，不按存活拒绝。"""
    chain = await make_process_threads()
    child = chain.threads.derive_child(parent=chain.main, profile=profile_of("worker"))
    chain.process.record.request_stop()

    chain.threads.end_child(child.handle)

    assert chain.process.threads.get("child-1").state is ThreadState.ENDED


@pytest.mark.asyncio
async def test_end_child_after_process_closed_is_a_no_op():
    """进程注销后线程随之结束：CPU 迟到的结束是空操作，不按接线缺陷拒绝。"""
    chain = await make_process_threads()
    child = chain.threads.derive_child(parent=chain.main, profile=profile_of("worker"))
    chain.table.close(chain.process)

    chain.threads.end_child(child.handle)

    with pytest.raises(ThreadEndedError):
        chain.threads.resolve(child.handle)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "target",
    [
        pytest.param(lambda chain: chain.main, id="main-thread"),
        pytest.param(foreign_handle, id="foreign-handle"),
    ],
)
async def test_end_child_rejects_main_thread_and_foreign_handle(target):
    """CPU 不能结束主线程，也不能以另造的句柄结束线程：都属于接线缺陷，登记不变。"""
    chain = await make_process_threads()
    before = registered(chain.process)
    with pytest.raises(ScopeRequiredError):
        chain.threads.end_child(target(chain))
    assert registered(chain.process) == before
    assert chain.threads.resolve(chain.main).thread_id == "main"
