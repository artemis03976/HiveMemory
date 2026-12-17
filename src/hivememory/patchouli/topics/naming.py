"""话题的命名：首轮写成之后，以最初几轮原文写出标题与摘要，只更新话题元信息。

新话题建立时标题是“新建话题”、摘要是初始请求的节选。之后每一轮实际新增到一个还没命名的话题，都
开始一次命名（同一话题已有一次在做时不再开始），不等它写完：

1. 在话题线程上读话题当前的元信息与最初至多三轮原文；话题已经命名过（写过元信息更新）就结束。
2. 在话题线程之外调用模型写出标题与摘要，模型调用不占用话题线程，也不占交接名额。
3. 回到话题线程，以第 1 步读到的标题与摘要为前提成组写入：期间元信息已被改动时这次结果作废，不覆盖
   新值；输出与原值完全相同时不写，话题仍算没有命名。

第 1、3 步经话题运行时内部的交接执行：运行时关闭时先拒绝外部操作，命名的读写直到命名停止都照常接纳。

命名不刷新话题的访问时间，不启动进展写作，换出也不取消它。没有配置模型时不命名；模型失败或作废时
话题保持原样，后续新增的一轮会再次开始。命名的开始、写成与失败各发一个 ``topic.named`` 事件，事件
只是旁路观测。
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING

from hivememory.components.events.bus import NullRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.core.contracts.runtime_events import RuntimeEventType
from hivememory.core.errors import TopicConflictError
from hivememory.engines.perception.topic_writer import NAMING_TURN_LIMIT
from hivememory.infrastructure.llm.base import ModelUsageTally, tally_model_usage

if TYPE_CHECKING:
    from hivememory.core.models import TurnEvent, WorkspaceIdentity
    from hivememory.engines.perception.topic_writer import TopicWriter
    from hivememory.patchouli.topics.runtime import TopicRuntime
    from hivememory.patchouli.topics.state import TopicState

logger = logging.getLogger(__name__)

_FAILURE_REASON = "topic_naming_failed"


class TopicNaming:
    """为还没命名的话题开始命名，并持有在途的命名直到关闭；规则见模块说明。

    由话题运行时建立并关闭，读写经 ``runtime`` 的内部交接执行。
    """

    def __init__(
        self,
        *,
        runtime: TopicRuntime,
        topic_writer: TopicWriter | None,
        runtime_events: RuntimeEventPublisher | None = None,
    ) -> None:
        self._runtime = runtime
        self._writer = topic_writer
        self._events = (runtime_events or RuntimeEventPublisher(NullRuntimeEventSink())).scoped(
            subsystem="patchouli", component="topic_naming"
        )
        self._running: dict[tuple[WorkspaceIdentity, str], asyncio.Task[None]] = {}
        self._closed = False

    def start_if_needed(self, workspace: WorkspaceIdentity, topic_id: str) -> None:
        """在一轮实际新增到话题之后调用：没有模型、已经关闭或同一话题已在命名时不开始。

        是否已经命名在命名任务里读话题时判断，这里不读话题线程。
        """
        key = (workspace, topic_id)
        if self._writer is None or self._closed or key in self._running:
            return
        task = asyncio.create_task(self._run(workspace, topic_id), name=f"topic_naming:{topic_id}")
        self._running[key] = task
        task.add_done_callback(lambda _done: self._running.pop(key, None))

    async def close(self) -> None:
        """不再开始新的命名，取消在途的并等它们结束；话题运行时关闭时在关闭各话题库之前调用。"""
        self._closed = True
        running = list(self._running.values())
        for task in running:
            task.cancel()
        await asyncio.gather(*running, return_exceptions=True)

    async def _run(self, workspace: WorkspaceIdentity, topic_id: str) -> None:
        """执行一次命名；失败只记日志与事件，话题保持原样，取消照常传播。"""
        writer = self._writer
        assert writer is not None
        try:
            material = await self._runtime.run_internal(
                workspace, lambda state: _naming_material(state, topic_id)
            )
        except Exception as error:
            logger.warning(
                "读不到命名的材料，这次不命名: reason=%s, topic_id=%s, error_class=%s",
                _FAILURE_REASON,
                topic_id,
                type(error).__name__,
            )
            return
        if material is None:
            return
        seen_title, seen_summary, turns = material
        events = self._events.bind(topic_id=topic_id, workspace_id=workspace.workspace_id)
        events.emit(RuntimeEventType.TOPIC_NAMED, status="started")
        started = time.monotonic()
        model_usage = ModelUsageTally()
        try:
            with tally_model_usage(model_usage):
                title, summary = await writer.write_name(turns)
            written = await self._runtime.run_internal(
                workspace,
                lambda state: _write_name(
                    state, topic_id, seen_title, seen_summary, title, summary
                ),
            )
        except Exception as error:
            logger.warning(
                "话题命名失败，话题保持原样: reason=%s, topic_id=%s, error_class=%s",
                _FAILURE_REASON,
                topic_id,
                type(error).__name__,
            )
            events.emit(
                RuntimeEventType.TOPIC_NAMED,
                status="failed",
                severity="warning",
                reason=_FAILURE_REASON,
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


def _naming_material(
    state: TopicState, topic_id: str
) -> tuple[str, str, list[tuple[TurnEvent, ...]]] | None:
    """在话题线程上读命名的材料：当前标题、摘要与最初几轮的事件；话题不在、空或已命名时为空。"""
    overview = state.get_topic(topic_id)
    if overview is None or overview.named or overview.interaction_count == 0:
        return None
    last = min(overview.interaction_count, NAMING_TURN_LIMIT)
    turns = [placed.interaction.turn_events for placed in state.read(topic_id, 1, last)]
    return overview.topic.topic_title, overview.topic.topic_summary, turns


def _write_name(
    state: TopicState,
    topic_id: str,
    seen_title: str,
    seen_summary: str,
    title: str,
    summary: str,
) -> bool:
    """在话题线程上成组写入标题与摘要，返回是否写成；读到之后元信息被改过时作废，不覆盖新值。"""
    store = state.store
    if store is None or (title, summary) == (seen_title, seen_summary):
        return False
    try:
        store.update_metadata(
            topic_id,
            seen_title=seen_title,
            seen_summary=seen_summary,
            topic_title=title,
            topic_summary=summary,
        )
    except TopicConflictError:
        logger.info("话题的元信息在命名期间已被改动，这次命名作废: topic_id=%s", topic_id)
        return False
    return True


def _elapsed_ms(started: float) -> int:
    return round((time.monotonic() - started) * 1000)


def _model_usage_data(model_usage: ModelUsageTally) -> dict[str, object]:
    """命名结局事件中的用量一项；没有调用模型时为空，事件不带这一项。"""
    usage = model_usage.as_event_data()
    return {"model_usage": usage} if usage else {}


__all__ = ["TopicNaming"]
