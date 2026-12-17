"""TopicFamiliar：话题系统的领域用例，经 Patchouli 本地路由提供给应用服务。

所有读写都交给话题线程，只访问调用方给出的 Workspace 的话题：接收一轮交互、为一轮确认话题、查询
交互归属、读取话题池与选中话题的最近交互。实际建立话题时发布建题事件，一轮交互实际新增时开始
异步命名。

接收与确认在单独的任务中执行，调用方的等待到期或离开都不取消它：交给话题线程的操作照常执行到底，
建题事件与命名随操作写成发出，不随调用方的等待丢失。
"""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import TYPE_CHECKING, Any

from hivememory.components.events.bus import NullRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.core.contracts.runtime_events import RuntimeEventType
from hivememory.core.models import (
    TopicLastTurn,
    TopicRecentInteractions,
    TopicSnapshot,
    TopicTurnExcerpt,
    final_assistant_message,
    topic_excerpt,
    turn_reply_text,
)
from hivememory.patchouli.contracts.interaction_submission import InteractionSubmitResult

if TYPE_CHECKING:
    from hivememory.core.models import Interaction, TopicInteraction, WorkspaceIdentity
    from hivememory.patchouli.services.topic_naming import TopicNaming
    from hivememory.patchouli.services.topic_thread import TopicThread, WorkspaceTopics


class TopicFamiliar:
    """话题的接收、确认与只读查询，全部经话题线程执行。"""

    def __init__(
        self,
        *,
        topic_thread: TopicThread,
        naming: TopicNaming,
        runtime_events: RuntimeEventPublisher | None = None,
    ) -> None:
        self._thread = topic_thread
        self._naming = naming
        self._events = (runtime_events or RuntimeEventPublisher(NullRuntimeEventSink())).scoped(
            subsystem="patchouli", component="topics"
        )
        self._in_flight: set[asyncio.Task[Any]] = set()

    async def receive_interaction(
        self,
        interaction: Interaction,
        target_topic_id: str | None,
        *,
        belong_to: WorkspaceIdentity,
    ) -> InteractionSubmitResult:
        """把一轮交互交给话题，返回实际所在的话题与这次是否新增。

        这一轮已有归属时沿用它，否则按 ``target_topic_id`` 首次确认；时间线按交互标识追加，或核对
        重交。话题线程拒绝交接时 ``ResourceUnavailableError``（``topic_thread``），话题存储失败、
        同一标识的内容不同（``TopicConflictError``）或目标不存在（``ResourceNotFoundError``）时
        原样传出。
        """
        return await self._detached(self._receive(interaction, target_topic_id, belong_to))

    async def prepare_topic(
        self,
        interaction_id: str,
        target_topic_id: str,
        user_message: str,
        belong_to: WorkspaceIdentity,
    ) -> str:
        """为一轮确认话题，返回真实话题标识；这一轮已有归属时沿用，不再按选择确认。

        ``target_topic_id`` 为已有话题时它必须存在，换出不影响确认；为 ``NEW_TOPIC`` 时建立由交互
        标识推出的话题，``user_message`` 作为它的初始请求。只有首次确认算一次访问。
        """
        return await self._detached(
            self._prepare(interaction_id, target_topic_id, user_message, belong_to)
        )

    async def topic_of_interaction(
        self, interaction_id: str, *, belong_to: WorkspaceIdentity
    ) -> str | None:
        """这一轮已经确认或已经写成的话题；归属未知时为空。不路由、不建题、不算访问。"""
        return await self._thread.run(
            belong_to, lambda topics: topics.topic_of_interaction(interaction_id)
        )

    async def get_recent_interactions(
        self, topic_id: str, *, belong_to: WorkspaceIdentity, recent_limit: int
    ) -> TopicRecentInteractions | None:
        """选中话题的元信息与最近至多 ``recent_limit`` 轮交互；话题不在时为空。

        空话题或上限为零时不读正文。只读这个话题，不改变话题池。
        """
        return await self._thread.run(
            belong_to, lambda topics: _recent_interactions(topics, topic_id, recent_limit)
        )

    async def list_active_topics(
        self,
        *,
        belong_to: WorkspaceIdentity,
        include_empty: bool = False,
        sort_by_recency: bool = True,
    ) -> tuple[TopicSnapshot, ...]:
        """话题池中的话题快照；``include_empty`` 为假时略去还没收到交互的话题。

        ``sort_by_recency`` 为真时最近访问的在前，否则按池中从久到近的顺序。只读池中的话题和每个
        话题至多最后一轮，不读其他历史。
        """
        return await self._thread.run(
            belong_to,
            lambda topics: _pool_snapshots(topics, belong_to, include_empty, sort_by_recency),
        )

    async def close(self) -> None:
        """等调用方已经离开的接收与确认结束；系统停止时在关闭命名与话题线程之前调用。"""
        await asyncio.gather(*self._in_flight, return_exceptions=True)

    async def _receive(
        self, interaction: Interaction, target_topic_id: str | None, workspace: WorkspaceIdentity
    ) -> InteractionSubmitResult:
        received = await self._thread.run(
            workspace, lambda topics: topics.receive(interaction, target_topic_id)
        )
        topic_id = received.placed.topic_id
        if received.topic_created:
            self._emit_created(workspace, topic_id, created_by="interaction")
        if received.appended:
            self._naming.start_if_needed(workspace, topic_id)
        return InteractionSubmitResult(
            interaction_id=interaction.interaction_id,
            topic_id=topic_id,
            appended=received.appended,
            new_topic=received.topic_created,
        )

    async def _prepare(
        self,
        interaction_id: str,
        target_topic_id: str,
        user_message: str,
        workspace: WorkspaceIdentity,
    ) -> str:
        topic_id, created = await self._thread.run(
            workspace,
            lambda topics: topics.determine(interaction_id, target_topic_id, user_message),
        )
        if created:
            self._emit_created(workspace, topic_id, created_by="prepare")
        return topic_id

    async def _detached[T](self, operation: Coroutine[Any, Any, T]) -> T:
        """在单独的任务中执行，调用方取消时只停止等待；任务的结果与异常照常交给仍在等待的调用方。"""
        task = asyncio.create_task(operation)
        self._in_flight.add(task)
        task.add_done_callback(self._forget)
        return await asyncio.shield(task)

    def _forget(self, task: asyncio.Task[Any]) -> None:
        self._in_flight.discard(task)
        if not task.cancelled():
            # 调用方已经离开时，异常不再有人取走；在这里取走，免得事件循环报告“从未取走的异常”。
            task.exception()

    def _emit_created(
        self, workspace: WorkspaceIdentity, topic_id: str, *, created_by: str
    ) -> None:
        self._events.bind(topic_id=topic_id, workspace_id=workspace.workspace_id).emit(
            RuntimeEventType.TOPIC_CREATED, data={"created_by": created_by}
        )


def _pool_snapshots(
    topics: WorkspaceTopics,
    workspace: WorkspaceIdentity,
    include_empty: bool,
    sort_by_recency: bool,
) -> tuple[TopicSnapshot, ...]:
    pool = topics.recent_topic_ids()
    snapshots = []
    for topic_id in reversed(pool) if sort_by_recency else pool:
        snapshot = _snapshot(topics, workspace, topic_id)
        if snapshot is not None and (include_empty or snapshot.block_count > 0):
            snapshots.append(snapshot)
    return tuple(snapshots)


def _snapshot(
    topics: WorkspaceTopics, workspace: WorkspaceIdentity, topic_id: str
) -> TopicSnapshot | None:
    """一个话题的快照：元信息、轮数与末轮节选；记忆加工提供的几项留空。"""
    overview = topics.get_topic(topic_id)
    if overview is None:
        return None
    count = overview.interaction_count
    last: TopicInteraction | None = topics.read(topic_id, count, count)[0] if count else None
    last_turn = last_turn_excerpt = None
    model_used = ""
    if last is not None:
        events = last.interaction.turn_events
        user = next((event.content for event in events if event.kind == "user_message"), "")
        last_turn = TopicLastTurn(user=user, assistant=turn_reply_text(events))
        last_turn_excerpt = TopicTurnExcerpt(
            turn_number=count,
            user=topic_excerpt(user),
            assistant=topic_excerpt(final_assistant_message(events)),
        )
        model_used = last.interaction.model_used
    topic = overview.topic
    return TopicSnapshot(
        topic_id=topic.topic_id,
        workspace_identity=workspace,
        topic_title=topic.topic_title,
        topic_summary=topic.topic_summary,
        last_turn=last_turn,
        block_count=count,
        model_used=model_used,
        last_update=overview.last_received_at or topic.created_at,
        last_turn_excerpt=last_turn_excerpt,
    )


def _recent_interactions(
    topics: WorkspaceTopics, topic_id: str, recent_limit: int
) -> TopicRecentInteractions | None:
    overview = topics.get_topic(topic_id)
    if overview is None:
        return None
    count = overview.interaction_count
    if count == 0 or recent_limit <= 0:
        return TopicRecentInteractions(topic=overview.topic)
    first = max(1, count - recent_limit + 1)
    return TopicRecentInteractions(
        topic=overview.topic, interactions=tuple(topics.read(topic_id, first, count))
    )


__all__ = ["TopicFamiliar"]
