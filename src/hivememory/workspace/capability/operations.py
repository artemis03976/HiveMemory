"""workspace 操作入口：actor API 唯一的调用方。

执行线程的提交以线程句柄经线程表判定线程存活后分派，并提交线程的生命周期
动作；不建进程的外部入口以入口认证得到的工作 actor 提交检索与读取。每一次 actor 操作在结束时发一个 ``actor.operation`` 事件。
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from functools import partial
from typing import Any, cast

from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.core.access import WorkingActor, WorkspaceOperation
from hivememory.core.errors import ResourceUnavailableError
from hivememory.workspace.capability.actor.agent_profiles import ActorAgentService
from hivememory.workspace.capability.actor.memory import ActorMemoryService
from hivememory.workspace.capability.operation_events import (
    ActorOperationEventEmitter,
    operation_of,
)
from hivememory.workspace.contracts.operations import (
    DeriveCallThreadRequest,
    OperationRequest,
    ResolveReferencesRequest,
    ResolveRunTargetRequest,
    RetrieveRequest,
    SubmitUpdateIntentRequest,
    SubmitWriteIntentRequest,
)
from hivememory.workspace.contracts.threads import ExecutionThread, ThreadHandle
from hivememory.workspace.thread_ports import ExecutionThreadTable


class WorkspaceOperationEntry:
    """入口不拆业务参数；actor API 以入口交出的工作 actor 逐次授权。

    线程提交的工作 actor 取自线程表的解析结果，CPU 一侧只持有不透明的线程
    句柄，取不到工作 actor。被调用方的身份必须来自 workspace 自己的解析：
    CALL 的图纸解析与子线程派生在 :meth:`derive_child_thread` 的一次提交内
    依次完成，CPU 不能交回一份图纸来自报子线程的身份。
    """

    def __init__(
        self,
        memory: ActorMemoryService,
        *,
        agent: ActorAgentService,
        threads: ExecutionThreadTable,
        runtime_events: RuntimeEventPublisher | None = None,
    ) -> None:
        self._threads = threads
        self._agent = agent
        self._memory = memory
        self._events = ActorOperationEventEmitter(runtime_events)
        # 泛型结果由公开契约约束；异构表只在此擦除类型，直接指向 actor 方法。
        self._handlers: dict[type[OperationRequest[Any]], Callable[..., Awaitable[Any]]] = {
            ResolveReferencesRequest: memory.resolve_references,
            ResolveRunTargetRequest: memory.resolve_run_target,
            RetrieveRequest: memory.retrieve,
        }

    async def execute[R](self, request: OperationRequest[R], *, thread: ThreadHandle) -> R:
        """先核对句柄和进程存活，再以解析出的工作 actor 执行。"""
        resolved = self._threads.resolve(thread)
        actor = resolved.actor
        handler = self._handlers.get(type(request))
        if handler is None and type(request) not in (
            SubmitWriteIntentRequest,
            SubmitUpdateIntentRequest,
        ):
            raise TypeError(f"Unsupported operation request: {type(request).__name__}")

        async def run() -> Any:
            if handler is None:
                # 执行线程可以提交协议内的操作。未装配的能力也要先检查调用权限。
                self._memory._authorize(actor, operation_of(request))
                raise ResourceUnavailableError(details={"reason": "backing_unreachable"})
            return await handler(request, actor=actor)

        result = await self._events.observe(
            operation_of(request),
            request,
            run,
            actor=actor,
            entry="thread",
            process_id=resolved.process_id,
        )
        return cast(R, result)

    async def execute_request[R](
        self,
        request: OperationRequest[R],
        *,
        actor: WorkingActor,
    ) -> R:
        """不建进程的入口只能执行已装配的读取和检索。"""
        if type(request) not in (RetrieveRequest, ResolveReferencesRequest):
            raise TypeError(f"Unsupported request-level operation: {type(request).__name__}")
        run = partial(self._handlers[type(request)], request, actor=actor)
        result = await self._events.observe(
            operation_of(request), request, run, actor=actor, entry="request"
        )
        return cast(R, result)

    async def derive_child_thread(
        self, request: DeriveCallThreadRequest, *, thread: ThreadHandle
    ) -> ExecutionThread:
        """CALL 派生：确认调用方存活，以它授权 ``agent.call`` 并解析图纸，再交给线程表派生。

        调用方只能唤起它看得见的 Agent，这是调用方自己的 actor 操作。图纸冷读
        之后由线程表重新判定调用方存活并确认它是主线程，再为被调用方做准入、
        读取操作快照并登记；任一步拒绝都不留下登记。
        """
        resolved = self._threads.resolve(thread)
        caller = resolved.actor

        async def derive() -> ExecutionThread:
            profile = await self._agent.resolve_call_target(request, actor=caller)
            return self._threads.derive_child(parent=thread, profile=profile)

        return await self._events.observe(
            WorkspaceOperation.AGENT_CALL,
            request,
            derive,
            actor=caller,
            entry="thread",
            process_id=resolved.process_id,
        )

    def end_thread(self, *, thread: ThreadHandle) -> None:
        """同步结束子线程；已结束的线程是空操作，主线程以接线缺陷拒绝。"""
        self._threads.end_child(thread)


__all__ = ["WorkspaceOperationEntry"]
