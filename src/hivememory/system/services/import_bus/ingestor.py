"""Import Bus 编排器：串行门内完成封口，经 root API 提交交互或为在途轮次确定话题。

Import Bus 只向记忆网络输入，不检索记忆、不返回记忆上下文：

    按外部会话串行 -> 推导 interaction_id -> 没有输出则跳过 -> 共用封口函数
    -> root API 提交交互（这一轮已有归属则沿用，否则以 PASSIVE_MEMORY 路由；
    查询归属、路由、交给话题线程与等待写成都在这一次调用内）
    -> 按结果确认，或交回连接器重发

确认表示交互已经写进话题时间线：没有写成、等待到期都不确认，连接器保留这一轮
稍后重发，时间线按交互标识核对是否已经收下。等待在串行门内完成，同一外部会话的
下一轮路由时，上一轮所在的话题已经建立，可以成为候选话题与续接目标。

写入与更新在交互进行中提交，需要这一轮最终所在的话题。为这一轮确定话题时，在同一
串行门内经 root API 先查这一轮已有的归属，未知时才以与导入相同的输入路由并确认；
确认的归属登记在 Patchouli 的话题运行时，回流时由 root API 查到并沿用，不再路由。
确定话题只读取候选话题，不读取记忆。

提交与确定话题都是系统级操作：编排器以 Import Bus 服务认证得到的系统 root
工作 actor 调用 root API，每次调用由 root API 在方法入口授权一次，编排器
自己不授权、也不持有 scope。目标不是参与者驻留的 Workspace 时，root 调用
在任何路由与提交之前被拒绝。交互中的 Agent 与认证通过的 principal 标识作为
数据显式传入：外部会话键、交互标识与事件中的 Agent 取自它们，交互的参与者
是这个 Agent。编排器不持有提交进度，也不登记维护任务；关闭时只等待在途导入
（含其等待写成的时间）。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.components.serial_gate import KeyedSerialGate
from hivememory.components.trace_context import (
    generate_trace_id,
    reset_trace_context,
    set_trace_context,
)
from hivememory.core.access import WorkingActor
from hivememory.core.errors import ResourceNotFoundError, TopicConflictError
from hivememory.core.models import ActorIdentity, WorkspaceIdentity
from hivememory.core.protocol.gateway import GatewaySessionTurn
from hivememory.core.protocol.sealing import seal_interaction
from hivememory.system.services.import_bus.errors import (
    ImportBusApplyFailedError,
    ImportBusUnavailableError,
    import_unavailable_reason,
)
from hivememory.system.services.import_bus.events import ImportBusEventEmitter
from hivememory.system.services.import_bus.models import (
    ImportConversationKey,
    ImportedTurn,
    ImportTurnResult,
    InFlightTurn,
    derive_import_interaction_id,
)
from hivememory.workspace.capability.root.interaction import RootInteractionService
from hivememory.workspace.capability.root.passive_routing import PassiveTurnRouting
from hivememory.workspace.capability.root.topic import RootTopicService

logger = logging.getLogger(__name__)


class ImportBusIngestor:
    """导入编排：同一外部会话内按到达顺序处理，不同会话互不阻塞。

    门内完成封口与一次 root 提交：同一外部会话的并发请求（例如两个 hook
    同时补发）因此按到达顺序处理，后到的请求看到前一个的结果。已有归属的
    轮次不再调用 Gateway，已经写成的返回 duplicate；这些判断都在 root API 的
    提交方法与话题时间线内。

    写入时确定话题与导入共用同一串行门与在途计数：同一外部会话的确定话题请求
    与回流按到达顺序处理，关闭时同样等待在途的确定话题请求。``interactions``
    与 ``topics`` 是组合根注入的 root 交互 API 与 root 话题 API。
    """

    def __init__(
        self,
        *,
        interactions: RootInteractionService,
        topics: RootTopicService,
        gateway_session_turn_limit: int,
        apply_wait_seconds: float,
        runtime_events: RuntimeEventPublisher | None = None,
    ) -> None:
        self._interactions = interactions
        self._topics = topics
        self._gateway_session_turn_limit = gateway_session_turn_limit
        self._apply_wait_seconds = apply_wait_seconds
        self._events = ImportBusEventEmitter(runtime_events)
        self._serial_gate = KeyedSerialGate[ImportConversationKey]()
        self._closed = False
        self._inflight = 0
        self._idle = asyncio.Event()
        self._idle.set()

    async def ingest(
        self,
        turn: ImportedTurn,
        *,
        system_actor: WorkingActor,
        target_workspace: WorkspaceIdentity,
        participant: ActorIdentity,
        principal_id: str,
    ) -> ImportTurnResult:
        """导入一轮完整记录，写成后返回接纳；已经写成的返回重复，没有输出的跳过。

        ``system_actor`` 是系统的 root 工作 actor，以它调用 root API；
        ``target_workspace`` 是这次导入的目标。``participant`` 与
        ``principal_id`` 是请求认证通过的 Agent 与调用来源。
        可重试的失败以 ``ImportBusUnavailableError`` 交回，原因见失败分类；同一标识
        对应不同交互时 ``TopicConflictError`` 原样传出；与环境无关的失败以
        ``ImportBusApplyFailedError`` 交回。契约错误、程序错误与取消原样传播。

        一轮导入在自己的 trace 中进行：Gateway 的被动路由、交互提交与新建话题
        发出的事件都继承它，与 ``import.turn.*`` 归为同一次运行，日志也带上它。
        """
        interaction_id = self._interaction_id(turn, participant, principal_id)
        trace_tokens = set_trace_context(
            generate_trace_id("import"), "ImportBus.Turn", "background"
        )
        try:
            async with self._serialized(turn, participant):
                return await self._ingest_serialized(
                    turn,
                    system_actor=system_actor,
                    target_workspace=target_workspace,
                    participant=participant,
                    principal_id=principal_id,
                    interaction_id=interaction_id,
                )
        finally:
            reset_trace_context(trace_tokens)

    async def place(
        self,
        turn: InFlightTurn,
        *,
        system_actor: WorkingActor,
        target_workspace: WorkspaceIdentity,
        participant: ActorIdentity,
        principal_id: str,
    ) -> str:
        """为仍在进行的一轮确定话题，返回该话题的真实 id；同一轮再次请求返回同一话题。

        经 root API 先查这一轮已有的归属，未知时以与导入相同的输入与续接规则路由并确认；
        确认的归属登记在 Patchouli，这一轮回流时沿用。可重试的失败以
        ``ImportBusUnavailableError`` 交回，写入正等待这个结果，失败直接交给调用方，不记为
        导入推迟。确定话题时不检索、不读取记忆；参数的含义与导入相同。
        """
        interaction_id = self._interaction_id(turn, participant, principal_id)
        async with self._serialized(turn, participant):
            try:
                topic_id = await self._topics.determine_topic(
                    target_workspace=target_workspace,
                    interaction_id=interaction_id,
                    topic_source=self._routing(turn, participant, principal_id),
                    actor=system_actor,
                )
            except Exception as error:
                reason = import_unavailable_reason(error)
                if reason is None:
                    raise
                raise ImportBusUnavailableError(reason=reason) from error
            logger.debug(
                "Import Bus 为在途轮次确定话题: source=%s, interaction_id=%s, topic_id=%s",
                turn.source,
                interaction_id,
                topic_id,
            )
            return topic_id

    async def shutdown(self) -> dict[str, Any]:
        """停止接收并等待在途导入结束；已交给话题线程的操作由 Patchouli 停止时等它们写完。

        关闭开始后，门外等待的请求在取得串行门时即以 ``shutting_down`` 拒绝，
        只有每个会话正在处理的请求继续完成；它的等待受 Gateway 请求时限与
        等待写成的时限约束，话题线程此时仍在运行，已交出的轮次因此能得到确认。
        """
        self._closed = True
        waited_requests = self._inflight
        await self._idle.wait()
        return {"waited_requests": waited_requests}

    # ------------------------------------------------------------------
    # 串行门内的编排
    # ------------------------------------------------------------------

    @asynccontextmanager
    async def _serialized(
        self, turn: InFlightTurn, participant: ActorIdentity
    ) -> AsyncIterator[None]:
        """在这一轮所属外部会话的串行门内执行，并计入在途请求；关闭开始后拒绝。"""
        if self._closed:
            # 认证网关先于编排器关闭；关闭前已通过认证的请求在这里收到同一
            # 可重试结论，而不是在已停止的子系统上失败。
            raise ImportBusUnavailableError(reason="shutting_down")
        key = ImportConversationKey.for_turn(participant, turn)
        self._enter()
        try:
            async with self._serial_gate.hold(key):
                if self._closed:
                    # 在门外等待时关闭开始：不再为它调用 Gateway，关闭只等待
                    # 每个会话正在处理的那一个请求。
                    raise ImportBusUnavailableError(reason="shutting_down")
                yield
        finally:
            self._leave()

    @staticmethod
    def _interaction_id(turn: InFlightTurn, participant: ActorIdentity, principal_id: str) -> str:
        """写入时确定话题与导入对同一轮推导出同一个标识，回流因此能找到已确定的话题。"""
        return derive_import_interaction_id(
            principal_id=principal_id,
            actor=participant,
            source=turn.source,
            external_conversation_id=turn.external_conversation_id,
            external_turn_id=turn.external_turn_id,
        )

    async def _ingest_serialized(
        self,
        turn: ImportedTurn,
        *,
        system_actor: WorkingActor,
        target_workspace: WorkspaceIdentity,
        participant: ActorIdentity,
        principal_id: str,
        interaction_id: str,
    ) -> ImportTurnResult:
        if not turn.has_output:
            # 没有输出的轮次从不提交，同一轮重发时同样没有输出，不必先查进度。
            self._events.skipped(
                turn=turn,
                workspace=target_workspace,
                participant=participant,
                interaction_id=interaction_id,
            )
            return ImportTurnResult(status="skipped", interaction_id=interaction_id)

        payload = seal_interaction(
            turn_events=turn.to_turn_events(),
            model_used=turn.model_used or "",
            used_attachments=(),
            outcome=turn.outcome,
        )
        try:
            # 交互提交是 root 能力：由系统执行，参与的 Agent 写进交互。这一轮已有归属时
            # root API 沿用它，不再路由。
            result = await self._interactions.submit_interaction(
                target_workspace=target_workspace,
                participant=participant,
                payload=payload,
                interaction_id=interaction_id,
                session_id=turn.external_conversation_id,
                origin="import_bus",
                topic=self._routing(turn, participant, principal_id),
                timeout_seconds=self._apply_wait_seconds,
                actor=system_actor,
            )
        except TopicConflictError as error:
            if error.details.get("reason") != "interaction_differs":
                self._record_deferred(
                    turn, target_workspace, participant, interaction_id, "apply_failed", error
                )
                raise ImportBusApplyFailedError() from error
            # 已经证实的输入冲突：保留首次收下的一轮，连接器记下拒绝后继续。
            raise
        except ResourceNotFoundError as error:
            self._record_deferred(
                turn, target_workspace, participant, interaction_id, "apply_failed", error
            )
            raise ImportBusApplyFailedError() from error
        except Exception as error:
            reason = import_unavailable_reason(error)
            if reason is None:
                raise
            self._record_deferred(
                turn, target_workspace, participant, interaction_id, reason, error
            )
            raise ImportBusUnavailableError(reason=reason) from error

        if not result.appended:
            logger.debug(
                "Import Bus 忽略已经写成的轮次: source=%s, interaction_id=%s",
                turn.source,
                interaction_id,
            )
            self._events.duplicate(
                turn=turn,
                workspace=target_workspace,
                participant=participant,
                interaction_id=interaction_id,
            )
            return ImportTurnResult(
                status="duplicate", interaction_id=interaction_id, topic_id=result.topic_id
            )

        logger.debug(
            "Import Bus 确认轮次: source=%s, interaction_id=%s, new_topic=%s",
            turn.source,
            interaction_id,
            result.new_topic,
        )
        self._events.accepted(
            turn=turn,
            workspace=target_workspace,
            participant=participant,
            interaction_id=interaction_id,
            topic_id=result.topic_id,
            is_new_topic=result.new_topic,
        )
        return ImportTurnResult(
            status="accepted", interaction_id=interaction_id, topic_id=result.topic_id
        )

    def _routing(
        self, turn: InFlightTurn, participant: ActorIdentity, principal_id: str
    ) -> PassiveTurnRouting:
        """这一轮的路由输入：用户消息、最近几轮，以及最近一轮的交互标识。

        最近一轮带外部标识时给出它的交互标识，由 root API 查出它已经确认或已经写成的
        话题；连接器无需保存或回传话题。连接器的回流可能晚于下一轮的写入到达，此时上一轮
        只有确认过的归属，同样查得到。
        """
        recent_turns = turn.recent_turns[-self._gateway_session_turn_limit :]
        previous_interaction_id: str | None = None
        previous = recent_turns[-1] if recent_turns else None
        if previous is not None and previous.external_turn_id is not None:
            previous_interaction_id = derive_import_interaction_id(
                principal_id=principal_id,
                actor=participant,
                source=turn.source,
                external_conversation_id=turn.external_conversation_id,
                external_turn_id=previous.external_turn_id,
            )
        return PassiveTurnRouting(
            message=turn.user_message,
            session_turns=tuple(
                GatewaySessionTurn(
                    user_message=recent.user_message, assistant_text=recent.assistant_text
                )
                for recent in recent_turns
            ),
            previous_interaction_id=previous_interaction_id,
        )

    def _record_deferred(
        self,
        turn: ImportedTurn,
        workspace: WorkspaceIdentity,
        participant: ActorIdentity,
        interaction_id: str,
        reason: str,
        cause: BaseException | None,
    ) -> None:
        """记录交回连接器重发的可重试失败；只记录引发它的异常类型名。"""
        error_class = None if cause is None else type(cause).__name__
        logger.warning(
            "Import Bus 推迟轮次: source=%s, interaction_id=%s, reason=%s, error=%s",
            turn.source,
            interaction_id,
            reason,
            error_class,
        )
        self._events.deferred(
            turn=turn,
            workspace=workspace,
            participant=participant,
            interaction_id=interaction_id,
            reason=reason,
            error_class=error_class,
        )

    # ------------------------------------------------------------------
    # 在途导入计数
    # ------------------------------------------------------------------

    def _enter(self) -> None:
        self._inflight += 1
        self._idle.clear()

    def _leave(self) -> None:
        self._inflight -= 1
        if self._inflight == 0:
            self._idle.set()


__all__ = ["ImportBusIngestor"]
