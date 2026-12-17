"""TopicFamiliar：话题系统的领域用例，经 Patchouli 本地路由提供给应用服务。

所有读写都交给话题运行时，只访问调用方给出的 Workspace 的话题：接收一轮交互、为一轮确认话题、查询
交互归属、读取话题池与选中话题的最近交互。使魔解释一次操作的业务结果：实际建立话题时发布建题事件，
一轮交互实际新增时请运行时开始异步命名，并决定交回什么。

接收与确认交给运行时在它持有的任务中完成，调用方的等待到期或离开都不取消它：交出的操作照常执行到底，
建题事件与命名判断随操作写成发生，不随调用方的等待丢失；Patchouli 停止时运行时等它们处理完结果。
使魔不持有话题库、线程或任务集合。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from hivememory.components.events.bus import NullRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.core.contracts.runtime_events import RuntimeEventType
from hivememory.core.models import (
    Interaction,
    TopicInteraction,
    TopicLastTurn,
    TopicRecentInteractions,
    TopicSnapshot,
    TopicTurnExcerpt,
    WorkspaceIdentity,
    final_assistant_message,
    topic_excerpt,
    turn_reply_text,
)
from hivememory.patchouli.contracts.interaction_submission import InteractionSubmitResult

if TYPE_CHECKING:
    from hivememory.patchouli.topics.runtime import TopicRuntime
    from hivememory.patchouli.topics.state import ReceivedInteraction, TopicState


class TopicFamiliar:
    """话题的接收、确认与只读查询，全部经话题运行时执行。"""

    def __init__(
        self,
        *,
        runtime: TopicRuntime,
        runtime_events: RuntimeEventPublisher | None = None,
    ) -> None:
        self._runtime = runtime
        self._events = (runtime_events or RuntimeEventPublisher(NullRuntimeEventSink())).scoped(
            subsystem="patchouli", component="topics"
        )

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
        return await self._runtime.run_detached(
            belong_to,
            lambda state: state.receive(interaction, target_topic_id),
            lambda received: self._received(interaction.interaction_id, belong_to, received),
        )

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
        return await self._runtime.run_detached(
            belong_to,
            lambda state: state.determine(interaction_id, target_topic_id, user_message),
            lambda determined: self._prepared(belong_to, *determined),
        )

    async def topic_of_interaction(
        self, interaction_id: str, *, belong_to: WorkspaceIdentity
    ) -> str | None:
        """这一轮已经确认或已经写成的话题；归属未知时为空。不路由、不建题、不算访问。"""
        return await self._runtime.run(
            belong_to, lambda state: state.topic_of_interaction(interaction_id)
        )

    async def get_recent_interactions(
        self, topic_id: str, *, belong_to: WorkspaceIdentity, recent_limit: int
    ) -> TopicRecentInteractions | None:
        """选中话题的元信息与最近至多 ``recent_limit`` 轮交互；话题不在时为空。

        空话题或上限为零时不读正文。只读这个话题，不改变话题池。
        """
        return await self._runtime.run(
            belong_to, lambda state: _recent_interactions(state, topic_id, recent_limit)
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
        return await self._runtime.run(
            belong_to,
            lambda state: _pool_snapshots(state, belong_to, include_empty, sort_by_recency),
        )

    def _received(
        self, interaction_id: str, workspace: WorkspaceIdentity, received: ReceivedInteraction
    ) -> InteractionSubmitResult:
        """一轮写成之后：实际建题时发布建题事件，实际新增时请运行时开始命名，交回接收结果。"""
        topic_id = received.placed.topic_id
        if received.topic_created:
            self._emit_created(workspace, topic_id, created_by="interaction")
        if received.appended:
            self._runtime.start_naming(workspace, topic_id)
        return InteractionSubmitResult(
            interaction_id=interaction_id,
            topic_id=topic_id,
            appended=received.appended,
            new_topic=received.topic_created,
        )

    def _prepared(self, workspace: WorkspaceIdentity, topic_id: str, created: bool) -> str:
        """一轮确认之后：实际建题时发布建题事件，交回话题标识。"""
        if created:
            self._emit_created(workspace, topic_id, created_by="prepare")
        return topic_id

    def _emit_created(
        self, workspace: WorkspaceIdentity, topic_id: str, *, created_by: str
    ) -> None:
        self._events.bind(topic_id=topic_id, workspace_id=workspace.workspace_id).emit(
            RuntimeEventType.TOPIC_CREATED, data={"created_by": created_by}
        )


def _pool_snapshots(
    state: TopicState,
    workspace: WorkspaceIdentity,
    include_empty: bool,
    sort_by_recency: bool,
) -> tuple[TopicSnapshot, ...]:
    pool = state.recent_topic_ids()
    snapshots = []
    for topic_id in reversed(pool) if sort_by_recency else pool:
        snapshot = _snapshot(state, workspace, topic_id)
        if snapshot is not None and (include_empty or snapshot.block_count > 0):
            snapshots.append(snapshot)
    return tuple(snapshots)


def _snapshot(
    state: TopicState, workspace: WorkspaceIdentity, topic_id: str
) -> TopicSnapshot | None:
    """一个话题的快照：元信息、轮数与末轮节选；记忆加工提供的几项留空。"""
    overview = state.get_topic(topic_id)
    if overview is None:
        return None
    count = overview.interaction_count
    last: TopicInteraction | None = state.read(topic_id, count, count)[0] if count else None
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
    state: TopicState, topic_id: str, recent_limit: int
) -> TopicRecentInteractions | None:
    overview = state.get_topic(topic_id)
    if overview is None:
        return None
    count = overview.interaction_count
    if count == 0 or recent_limit <= 0:
        return TopicRecentInteractions(topic=overview.topic)
    first = max(1, count - recent_limit + 1)
    return TopicRecentInteractions(
        topic=overview.topic, interactions=tuple(state.read(topic_id, first, count))
    )


__all__ = ["TopicFamiliar"]
