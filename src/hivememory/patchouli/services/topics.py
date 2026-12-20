"""TopicFamiliar：话题系统的领域用例，经 Patchouli 本地路由提供给应用服务。

所有读写都交给话题运行时，只访问调用方给出的 Workspace 的话题：接收一轮交互、为一轮确认话题、查询
交互归属、按范围查话题概况与按位置读原文；列出已经建过话题库的 Workspace 是唯一不针对某个 Workspace
的查询。使魔解释一次操作的业务结果：实际建立话题时发布建题事件，一轮交互实际新增时请运行时开始异步
命名，并决定交回什么。读取只交回话题系统的事实，取哪些话题、读哪几轮、怎样组织展示由调用方决定。

接收与确认交给运行时在它持有的任务中完成，调用方的等待到期或离开都不取消它：交出的操作照常执行到底，
建题事件与命名判断随操作写成发生，不随调用方的等待丢失；Patchouli 停止时运行时等它们处理完结果。
使魔不持有话题库、线程或任务集合。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, assert_never

from hivememory.components.events.bus import NullRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.core.contracts.runtime_events import RuntimeEventType
from hivememory.core.models import (
    Interaction,
    InteractionMeasure,
    TopicInteraction,
    TopicOverview,
    WorkspaceIdentity,
)
from hivememory.patchouli.contracts.interaction_submission import InteractionSubmitResult
from hivememory.patchouli.contracts.local_routes import (
    TopicInteractionView,
    TopicOverviewSelection,
)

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

    async def list_workspaces(self) -> tuple[WorkspaceIdentity, ...]:
        """已经建过话题库的 Workspace；任一话题库核对不了归属时整次失败。"""
        return await self._runtime.list_workspaces()

    async def list_topic_overviews(
        self,
        selection: TopicOverviewSelection,
        *,
        belong_to: WorkspaceIdentity,
        topic_id: str | None = None,
        after_interaction_id: str | None = None,
    ) -> tuple[tuple[TopicOverview, ...], str | None]:
        """按范围查话题概况，交回概况与游标；各范围的含义见局部路由的声明。纯读，不改变话题池。

        参数与范围不符时在交给话题线程之前以 ``ValueError`` 拒绝。
        """
        if (topic_id is not None) != (selection == "by_id"):
            raise ValueError("topic_id is required by the by_id selection and only by it")
        if after_interaction_id is not None and selection != "changed":
            raise ValueError("after_interaction_id belongs only to the changed selection")
        return await self._runtime.run(
            belong_to,
            lambda state: _overviews(state, selection, topic_id, after_interaction_id),
        )

    async def read_interactions(
        self,
        ranges: tuple[tuple[str, int, int], ...],
        *,
        belong_to: WorkspaceIdentity,
        view: TopicInteractionView = "full",
    ) -> tuple[TopicInteraction, ...] | tuple[InteractionMeasure, ...]:
        """按 ``(topic_id, 首位置, 末位置)`` 一次读出各段，按段的顺序、段内位置递增交回。

        ``full`` 交回整轮原文，``measure`` 只交回各轮的计量、不读原文。两种视图共用范围校验，全部段在
        同一次话题线程操作中读取；任一段越界、倒序或话题不存在时整次失败，不交回部分结果。
        """
        if not ranges:
            raise ValueError("ranges must not be empty")
        match view:
            case "full":
                return await self._runtime.run(
                    belong_to,
                    lambda state: tuple(
                        turn
                        for topic_id, first, last in ranges
                        for turn in state.read(topic_id, first, last)
                    ),
                )
            case "measure":
                return await self._runtime.run(
                    belong_to,
                    lambda state: tuple(
                        measure
                        for topic_id, first, last in ranges
                        for measure in state.read_measures(topic_id, first, last)
                    ),
                )
            case _:
                assert_never(view)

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


def _overviews(
    state: TopicState,
    selection: TopicOverviewSelection,
    topic_id: str | None,
    after_interaction_id: str | None,
) -> tuple[tuple[TopicOverview, ...], str | None]:
    match selection:
        case "pool":
            recent_first = reversed(state.recent_topic_ids())
            overviews = [state.get_topic(pooled) for pooled in recent_first]
            return tuple(overview for overview in overviews if overview is not None), None
        case "by_id":
            assert topic_id is not None
            overview = state.get_topic(topic_id)
            return (() if overview is None else (overview,)), None
        case "all":
            listed, end = state.list_topics()
            return tuple(listed), end
        case "changed":
            changed, end = state.topics_changed_after(after_interaction_id)
            return tuple(changed), end
        case _:
            assert_never(selection)


__all__ = ["TopicFamiliar"]
