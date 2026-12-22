"""TopicFamiliar：话题系统的领域用例，经 Patchouli 本地路由提供给应用服务。

使魔定义每个用例做什么：为一轮交互确认话题、接收一轮交互、查询交互归属、按范围查话题概况、按位置读原文，
以及给新话题命名。除了列出建立过话题的 Workspace，每次都只访问调用方给出的 Workspace 的话题。读取只
交回话题系统的事实，取哪些话题、读哪几轮、怎样组织展示由调用方决定。

一个用例要一起完成的读写写成一个同步操作，由话题运行时在话题线程上一次执行到底。操作直接读写话题库
``TopicStore``，待写回登记与话题池由运行时保管；三者都只在操作之中访问。操作写成之后，使魔在事件循环上处理
它的结果。

**一轮交互归哪个话题。** 入口认出的交互标识就是这一轮的身份，使魔不签发轮次标识，也不靠会话、正文或时间
猜测是否同一轮。

- 先查待写回登记，再查时间线，有归属就沿用，即使这次给出的目标不同或要求新开，原话题已经换出也一样。
- 还没有归属时按给出的目标首次确认。已有话题必须存在，不自动新开；``NEW_TOPIC`` 取由交互标识推出的话题，
  不存在就建立。上一次建立的结果不明时，重试得到的是同一个话题：已经写成就沿用，没有写成就重新建立。
- 确认成功才登记归属，并算一次访问；失败时两样都不变，可以重试。查询归属、再次确认、写回与重交都不算访问。
- 接收由时间线按交互标识追加，或核对重交。确认写成才移除登记；失败或结果不明时保留，以同一份交互重试即可。

**结果的处理。** 实际建立话题时发布 ``topic.created``；一轮实际新增、并且配置了写作者时开始命名。接收与
确认的结果由运行时持有的任务处理，不随调用方的等待到期或离开而丢失，停止时运行时也等它们完成。

**命名。** 新话题的标题是“新建话题”、摘要是初始请求的节选。之后每一轮实际新增到还没命名的话题，都开始一次
命名，不等它写完；同一话题已有一次在做时不再开始。

1. 在话题线程上读当前的标题、摘要与最初至多 ``NAMING_TURN_LIMIT`` 轮原文；话题已经命名过就结束。
2. 在话题线程之外调用模型写出标题与摘要。
3. 回到话题线程，以第 1 步读到的标题与摘要为前提成组写入：期间已被改动时这次结果作废，不覆盖新值；写出的
   与原值完全相同时不写，话题仍算没有命名。

命名不算访问，换出也不取消它。失败或作废时话题保持原样，之后新增的一轮会再次开始。命名的开始、写成与失败
各发一个 ``topic.named``，事件只是旁路观测。
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import TYPE_CHECKING, assert_never

from hivememory.components.events.bus import NullRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.core.contracts.runtime_events import RuntimeEventType
from hivememory.core.errors import ResourceNotFoundError, TopicConflictError
from hivememory.core.models import (
    Interaction,
    InteractionMeasure,
    TopicInteraction,
    TopicOverview,
    WorkspaceIdentity,
)
from hivememory.engines.perception.topic_writer import NAMING_TURN_LIMIT
from hivememory.infrastructure.llm.base import ModelUsageTally, tally_model_usage
from hivememory.patchouli.contracts.interaction_submission import InteractionSubmitResult
from hivememory.patchouli.contracts.local_routes import (
    TopicInteractionView,
    TopicOverviewSelection,
)

if TYPE_CHECKING:
    from hivememory.core.models import TurnEvent
    from hivememory.engines.perception.topic_writer import TopicWriter
    from hivememory.memory_library.topics import TopicStore
    from hivememory.patchouli.topics.runtime import TopicRuntime

logger = logging.getLogger(__name__)

NEW_TOPIC = "NEW_TOPIC"
# 由交互标识推出新话题标识的命名空间。改动它，结果不明之后的重试新开就会多建一个话题。
_NEW_TOPIC_NAMESPACE = uuid.UUID("bed4da0d-f755-46da-b776-89aca9a9eaf6")
_NAMING_FAILURE_REASON = "topic_naming_failed"


class TopicFamiliar:
    """话题的确认、接收、只读查询与命名，读写全部经话题运行时执行；规则见模块说明。

    ``store`` 是与运行时共用的话题库，打开与关闭都不由使魔负责。``topic_writer`` 为空时不命名。
    """

    def __init__(
        self,
        *,
        store: TopicStore,
        runtime: TopicRuntime,
        topic_writer: TopicWriter | None = None,
        runtime_events: RuntimeEventPublisher | None = None,
    ) -> None:
        self._store = store
        self._runtime = runtime
        self._writer = topic_writer
        events = runtime_events or RuntimeEventPublisher(NullRuntimeEventSink())
        self._events = events.scoped(subsystem="patchouli", component="topics")
        self._naming_events = events.scoped(subsystem="patchouli", component="topic_naming")

    # ========== 确认与接收 ==========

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
            lambda: self._receive(belong_to, interaction, target_topic_id),
            lambda result: self._received(belong_to, result),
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
        if not interaction_id:
            raise ValueError("interaction_id must not be empty")
        return await self._runtime.run_detached(
            lambda: self._determine(belong_to, interaction_id, target_topic_id, user_message),
            lambda determined: self._prepared(belong_to, *determined),
        )

    # ========== 查询 ==========

    async def topic_of_interaction(
        self, interaction_id: str, *, belong_to: WorkspaceIdentity
    ) -> str | None:
        """这一轮已经确认或已经写成的话题；归属未知时为空。不路由、不建题、不算访问。"""
        return await self._runtime.run(lambda: self._known_topic(belong_to, interaction_id))

    async def list_workspaces(self) -> tuple[WorkspaceIdentity, ...]:
        """建立过话题的 Workspace；任何一个核对不了归属时整次失败。"""
        return await self._runtime.run(self._store.list_workspaces)

    async def list_topic_overviews(
        self,
        selection: TopicOverviewSelection,
        *,
        belong_to: WorkspaceIdentity,
        topic_ids: tuple[str, ...] | None = None,
        after_interaction_id: str | None = None,
    ) -> tuple[tuple[TopicOverview, ...], str | None]:
        """按范围查话题概况，交回概况与游标；各范围的含义见局部路由的声明。纯读，不改变话题池。

        参数与范围不符时在交给话题线程之前以 ``ValueError`` 拒绝。
        """
        if (topic_ids is not None) != (selection == "by_ids"):
            raise ValueError("topic_ids is required by the by_ids selection and only by it")
        if after_interaction_id is not None and selection != "changed":
            raise ValueError("after_interaction_id belongs only to the changed selection")
        return await self._runtime.run(
            lambda: self._overviews(belong_to, selection, topic_ids, after_interaction_id)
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
                    lambda: tuple(
                        turn
                        for topic_id, first, last in ranges
                        for turn in self._store.read(belong_to, topic_id, first, last)
                    )
                )
            case "measure":
                return await self._runtime.run(
                    lambda: tuple(
                        measure
                        for topic_id, first, last in ranges
                        for measure in self._store.read_measures(belong_to, topic_id, first, last)
                    )
                )
            case _:
                assert_never(view)

    # ========== 在话题线程上执行的操作 ==========

    def _known_topic(self, workspace: WorkspaceIdentity, interaction_id: str) -> str | None:
        """这一轮已有的归属：先查待写回登记，再查时间线。读取失败照常抛出，不当作未知。"""
        pending = self._runtime.pending_topic(workspace, interaction_id)
        if pending is not None:
            return pending
        return self._store.topic_of_interaction(workspace, interaction_id)

    def _determine(
        self,
        workspace: WorkspaceIdentity,
        interaction_id: str,
        target: str | None,
        initial_request: str,
    ) -> tuple[str, bool]:
        """确定一轮的归属，返回话题标识与这次是否建立了话题；还没有归属时必须给出 ``target``。"""
        known = self._known_topic(workspace, interaction_id)
        if known is not None:
            return known, False
        if target is None:
            raise ValueError("the first determination of an interaction needs a target")
        if target == NEW_TOPIC:
            topic_id = new_topic_id(interaction_id)
            created = self._store.create_topic_if_missing(workspace, topic_id, initial_request)
        else:
            if not self._store.get_topics(workspace, (target,)):
                raise ResourceNotFoundError(details={"resource": "topic", "topic_id": target})
            topic_id, created = target, False
        # 第一次访问要先读回话题池，可能失败：访问之后才登记，失败时两样都不变。
        self._runtime.visit_topic(workspace, topic_id)
        self._runtime.add_pending(workspace, interaction_id, topic_id)
        return topic_id, created

    def _receive(
        self, workspace: WorkspaceIdentity, interaction: Interaction, target: str | None
    ) -> InteractionSubmitResult:
        """把一轮交互写进它的话题；还没有归属时先首次确认，初始请求取这一轮的第一条用户消息。"""
        interaction_id = interaction.interaction_id
        topic_id, created = self._determine(
            workspace, interaction_id, target, _first_user_message(interaction)
        )
        placed, appended = self._store.append(workspace, topic_id, interaction)
        # 写成之后改由时间线回答这一轮的归属。
        self._runtime.remove_pending(workspace, interaction_id)
        return InteractionSubmitResult(
            interaction_id=interaction_id,
            topic_id=placed.topic_id,
            appended=appended,
            new_topic=created,
        )

    def _overviews(
        self,
        workspace: WorkspaceIdentity,
        selection: TopicOverviewSelection,
        topic_ids: tuple[str, ...] | None,
        after_interaction_id: str | None,
    ) -> tuple[tuple[TopicOverview, ...], str | None]:
        """按范围取概况与游标；增量的起点不是已经收下的交互时 ``ResourceNotFoundError``。"""
        match selection:
            case "pool":
                recent_first = self._runtime.recent_topic_ids(workspace)[::-1]
                return self._store.get_topics(workspace, recent_first), None
            case "by_ids":
                assert topic_ids is not None
                return self._store.get_topics(workspace, topic_ids), None
            case "all":
                return self._store.list_topics(workspace)
            case "changed":
                return self._store.list_topics_changed_after(workspace, after_interaction_id)
            case _:
                assert_never(selection)

    def _naming_material(
        self, workspace: WorkspaceIdentity, topic_id: str
    ) -> tuple[str, str, list[tuple[TurnEvent, ...]]] | None:
        """命名的材料：当前标题、摘要与最初几轮的事件；话题不在、空或已命名时为空。"""
        overview = next(iter(self._store.get_topics(workspace, (topic_id,))), None)
        if overview is None or overview.named or overview.interaction_count == 0:
            return None
        last = min(overview.interaction_count, NAMING_TURN_LIMIT)
        first_turns = self._store.read(workspace, topic_id, 1, last)
        turns = [placed.interaction.turn_events for placed in first_turns]
        return overview.topic.topic_title, overview.topic.topic_summary, turns

    def _write_name(
        self,
        workspace: WorkspaceIdentity,
        topic_id: str,
        *,
        seen: tuple[str, str],
        written: tuple[str, str],
    ) -> bool:
        """成组写入标题与摘要，返回是否写成；``seen`` 是读材料时的标题与摘要，已被改过时作废。"""
        if written == seen:
            return False
        try:
            self._store.update_metadata(
                workspace,
                topic_id,
                seen_title=seen[0],
                seen_summary=seen[1],
                topic_title=written[0],
                topic_summary=written[1],
            )
        except TopicConflictError:
            logger.info("话题的元信息在命名期间已被改动，这次命名作废: topic_id=%s", topic_id)
            return False
        return True

    # ========== 在事件循环上处理结果 ==========

    def _received(
        self, workspace: WorkspaceIdentity, result: InteractionSubmitResult
    ) -> InteractionSubmitResult:
        """一轮写成之后：实际建题时发布建题事件，实际新增时开始命名，交回接收结果。"""
        if result.new_topic:
            self._emit_created(workspace, result.topic_id, created_by="interaction")
        if result.appended and self._writer is not None:
            self._runtime.start_naming(workspace, result.topic_id, self._name_topic)
        return result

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

    async def _name_topic(self, workspace: WorkspaceIdentity, topic_id: str) -> None:
        """给一个话题命名一次；失败只记日志与事件，话题保持原样，取消照常传播。"""
        writer = self._writer
        assert writer is not None
        try:
            material = await self._runtime.run_internal(
                lambda: self._naming_material(workspace, topic_id)
            )
        except Exception as error:
            logger.warning(
                "读不到命名的材料，这次不命名: reason=%s, topic_id=%s, error_class=%s",
                _NAMING_FAILURE_REASON,
                topic_id,
                type(error).__name__,
            )
            return
        if material is None:
            return
        seen_title, seen_summary, turns = material
        events = self._naming_events.bind(topic_id=topic_id, workspace_id=workspace.workspace_id)
        events.emit(RuntimeEventType.TOPIC_NAMED, status="started")
        started = time.monotonic()
        model_usage = ModelUsageTally()
        try:
            with tally_model_usage(model_usage):
                name = await writer.write_name(turns)
            written = await self._runtime.run_internal(
                lambda: self._write_name(
                    workspace, topic_id, seen=(seen_title, seen_summary), written=name
                )
            )
        except Exception as error:
            logger.warning(
                "话题命名失败，话题保持原样: reason=%s, topic_id=%s, error_class=%s",
                _NAMING_FAILURE_REASON,
                topic_id,
                type(error).__name__,
            )
            events.emit(
                RuntimeEventType.TOPIC_NAMED,
                status="failed",
                severity="warning",
                reason=_NAMING_FAILURE_REASON,
                data={
                    "duration_ms": _elapsed_ms(started),
                    "error_class": type(error).__name__,
                    **_model_usage_data(model_usage),
                },
            )
            return
        if written:
            events.emit(
                RuntimeEventType.TOPIC_NAMED,
                status="completed",
                data={"duration_ms": _elapsed_ms(started), **_model_usage_data(model_usage)},
            )


def new_topic_id(interaction_id: str) -> str:
    """一轮选择新开时得到的话题标识；同一交互标识总是得到同一个话题。"""
    return str(uuid.uuid5(_NEW_TOPIC_NAMESPACE, interaction_id))


def _first_user_message(interaction: Interaction) -> str:
    """这一轮的第一条用户消息；由后台唤醒等引发、没有用户消息时为空。"""
    return next(
        (event.content for event in interaction.turn_events if event.kind == "user_message"), ""
    )


def _elapsed_ms(started: float) -> int:
    return round((time.monotonic() - started) * 1000)


def _model_usage_data(model_usage: ModelUsageTally) -> dict[str, object]:
    """命名结局事件中的用量一项；没有调用模型时为空，事件不带这一项。"""
    usage = model_usage.as_event_data()
    return {"model_usage": usage} if usage else {}


__all__ = ["NEW_TOPIC", "TopicFamiliar", "new_topic_id"]
