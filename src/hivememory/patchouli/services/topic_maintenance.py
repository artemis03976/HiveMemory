"""话题的维护：写进展记录与命名，以及它们的执行。

两件维护都由模型写成：没有模型时不做；不取 lease、不刷新访问时间，写完才追加；同一话题至多一件在
做；期间话题离开话题池时不记；维护关闭之后不再开始，进行中的被取消，什么也不写。

触发表
======

每个触发写四项：看什么、做什么、推进哪个位置、失败与关闭时怎样。

写进展记录（话题扫描经 ``start_progress_entry_if_due`` 开始一件维护，``write_progress_entry`` 执行）
    看什么：``progress_failed_until`` 小于 ``interaction_count``；``recorded_until`` 该往前推。与沉淀
        以同一条规则（``advance_reason``）判断，从不停下的话题因此也会写进展记录；两组阈值
        （``progress_record_after_*``、``settle_after_*``）建议让写进展记录的更小，加载时不校验。
    做什么：以旧进展记录与 ``recorded_until`` 之后的全部原文写一条，不读折叠摘要。
    推进：``recorded_until``，推进到生成开始时的 ``interaction_count``。
    失败：记下 ``progress_failed_until``，有新交互之前不再写，免得提供商故障时每一轮都再写一次。

命名（接收一轮交互之后经 ``start_naming_if_needed`` 开始一件维护，``name_topic`` 执行）
    看什么：话题还没有命名（``TopicData.named`` 为假）。
    做什么：以最先几轮写标题与一句话摘要；只命名一次，之后不随进展改写。
    推进：没有位置，话题从此算已经命名。
    失败：不写，保持建立时的标题与摘要；下一轮交互应用之后再做，不另做重试，扫描也不补做。

两件维护不取 lease 的理由：同一话题至多一件维护；写进展记录必须从 ``recorded_until`` 开始（存储追加
时校验），只有它推进这个位置；命名只读已经收到的轮次。与沉淀的接纳交错时，存储总在最新的读取值上
套用，谁也不覆盖谁。
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING, Literal

from hivememory.components.events.bus import NullRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.core.contracts.runtime_events import RuntimeEventType
from hivememory.core.models import WorkspaceIdentity
from hivememory.engines.perception.models import advance_reason
from hivememory.engines.perception.topic_writer import TopicWriter
from hivememory.infrastructure.llm.base import ModelUsageTally, tally_model_usage
from hivememory.patchouli.services.topic_working_set import TopicWorkingSet

if TYPE_CHECKING:
    from hivememory.config.patchouli import MemoryPerceptionConfig
    from hivememory.memory_library.short_term.store import ShortTermMemoryStore

logger = logging.getLogger(__name__)


def _elapsed_ms(started: float) -> int:
    return round((time.monotonic() - started) * 1000)


def _model_usage_data(model_usage: ModelUsageTally) -> dict[str, object]:
    """维护结局事件中的用量一项；没有调用模型时为空，事件不带这一项。"""
    usage = model_usage.as_event_data()
    return {"model_usage": usage} if usage else {}


# 每种话题维护的事件类型与失败时的原因码；开始、写下与失败发的是同一类事件，结局在 status。
_MAINTENANCE_EVENTS: dict[str, tuple[RuntimeEventType, str]] = {
    "progress_entry": (RuntimeEventType.TOPIC_PROGRESS_RECORDED, "progress_record_failed"),
    "naming": (RuntimeEventType.TOPIC_NAMED, "topic_naming_failed"),
}


class TopicMaintenance:
    """写进展记录与命名，以及它们的执行，规则见模块说明的触发表。

    ``topic_writer`` 为 ``None`` 表示没有写进展记录与命名的模型，两件维护都不做。写下进展记录与
    命名各发一个 ``topic.*`` 事件，开始与失败时也发；事件只是旁路观测，发布失败不影响话题。
    """

    def __init__(
        self,
        *,
        topic_writer: TopicWriter | None,
        store: ShortTermMemoryStore,
        working_set: TopicWorkingSet,
        config: MemoryPerceptionConfig,
        runtime_events: RuntimeEventPublisher | None = None,
    ) -> None:
        self._topic_writer = topic_writer
        self._store = store
        self._working_set = working_set
        # 写进展记录的阈值每次扫描时读取，配置对象被原地改写后下一次扫描即按新值判断。
        self._config = config
        # 感知、话题的生命周期与话题的维护发出的事件同属感知组件。
        self._events = (runtime_events or RuntimeEventPublisher(NullRuntimeEventSink())).scoped(
            subsystem="patchouli", component="perception"
        )
        # 每个话题至多一件在做的维护（写一条进展记录或命名）。
        self._running: dict[tuple[WorkspaceIdentity, str], asyncio.Task[None]] = {}
        self._closed = False

    # ========== 触发 ==========

    def start_progress_entry_if_due(
        self, belong_to: WorkspaceIdentity, topic_id: str, idle_seconds: float
    ) -> bool:
        """话题扫描中写进展记录的一步：该写时开始一件维护、不等它写完，返回是否开始了。"""
        if self._topic_writer is None:
            return False
        topic = self._store.get(belong_to, topic_id)
        if topic is None:
            return False
        if self._working_set.progress_failed_until(belong_to, topic_id) >= topic.interaction_count:
            return False
        reason = advance_reason(
            topic,
            topic.recorded_until,
            idle_seconds,
            after_seconds=self._config.progress_record_after_seconds,
            after_tokens=self._config.progress_record_after_tokens,
        )
        if reason is None:
            return False
        return self._start(belong_to, topic_id, "progress_entry")

    def start_naming_if_needed(self, belong_to: WorkspaceIdentity, topic_id: str) -> None:
        """话题还没有命名时开始一次命名，不等它；接收一轮交互之后调用。"""
        if self._topic_writer is None:
            return
        topic = self._store.get(belong_to, topic_id)
        if topic is not None and not topic.named:
            self._start(belong_to, topic_id, "naming")

    # ========== 进展记录 ==========

    async def write_progress_entry(self, belong_to: WorkspaceIdentity, topic_id: str) -> bool:
        """写一条进展记录，返回是否写下了；规则见触发表。

        生成失败时先记下失败的位置再照常抛出，让这次维护以失败结束。
        """
        writer = self._topic_writer
        if writer is None:
            return False
        topic = self._store.get(belong_to, topic_id)
        if topic is None:
            return False
        start = topic.recorded_until
        covered = topic.interactions[start:]
        if not covered:
            return False
        covered_until = topic.interaction_count
        try:
            text = await writer.write_progress_entry(
                topic.progress_record, covered, first_turn_number=start + 1
            )
        except Exception:
            self._working_set.mark_progress_failed(belong_to, topic_id, covered_until)
            raise
        written = self._store.append_progress_entry(
            belong_to, topic_id, text=text, covered=covered, covered_until=covered_until
        )
        if written is None:
            logger.info(
                "话题在写进展记录期间离开了话题池，这一条不记: topic_id=%s, covered_until=%s",
                topic_id,
                covered_until,
            )
            return False
        logger.info(
            "写下一条进展记录: topic_id=%s, covered_turns=%s, covered_until=%s, chars=%s",
            topic_id,
            len(covered),
            covered_until,
            len(text),
        )
        return True

    # ========== 命名 ==========

    async def name_topic(self, belong_to: WorkspaceIdentity, topic_id: str) -> bool:
        """为话题命名，返回是否写下了；规则见触发表。"""
        writer = self._topic_writer
        if writer is None:
            return False
        topic = self._store.get(belong_to, topic_id)
        if topic is None or topic.named:
            return False
        title, summary = await writer.write_name(
            [block.turn_events for block in topic.interactions]
        )
        written = self._store.append_named(belong_to, topic_id, title=title, summary=summary)
        if written is None:
            logger.info("话题在命名期间离开了话题池，命名不记: topic_id=%s", topic_id)
            return False
        logger.info(
            "话题已命名: topic_id=%s, interaction_count=%s", topic_id, topic.interaction_count
        )
        return True

    # ========== 执行 ==========

    def _start(
        self,
        belong_to: WorkspaceIdentity,
        topic_id: str,
        task: Literal["progress_entry", "naming"],
    ) -> bool:
        """开始一件话题维护，不等它结束；同一话题已有一件在做、或维护已关闭时不开始，留到下一次
        判断。返回是否开始了。

        开始时同步发出结局为 ``started`` 的事件，外面据此知道一件维护还在做；接收交互时开始的维护
        因此先于这一轮的结果发出。没有写下东西的维护（关闭时被取消、期间话题离开话题池）只有这一个
        事件。
        """
        key = (belong_to, topic_id)
        if self._closed or key in self._running:
            return False
        running = asyncio.create_task(
            self._run(belong_to, topic_id, task), name=f"topic_{task}:{topic_id}"
        )
        self._running[key] = running
        running.add_done_callback(lambda _done: self._running.pop(key, None))
        event_type, _ = _MAINTENANCE_EVENTS[task]
        self._topic_events(belong_to, topic_id).emit(event_type, status="started")
        return True

    async def _run(
        self,
        belong_to: WorkspaceIdentity,
        topic_id: str,
        task: Literal["progress_entry", "naming"],
    ) -> None:
        """执行一件话题维护；失败只记日志与事件，话题保持原样。

        取消照常传播、不发结局事件：维护只在模型返回之后才写回，取消时什么也没写。结局事件带上
        这件维护调用模型的用量（``model_usage``，没有调用模型时没有这一项），失败时是失败之前已经
        完成的调用。
        """
        event_type, failure_reason = _MAINTENANCE_EVENTS[task]
        started = time.monotonic()
        model_usage = ModelUsageTally()
        try:
            with tally_model_usage(model_usage):
                if task == "progress_entry":
                    written = await self.write_progress_entry(belong_to, topic_id)
                else:
                    written = await self.name_topic(belong_to, topic_id)
        except Exception as error:
            logger.warning(
                "话题维护失败，话题保持原样: reason=%s, topic_id=%s",
                failure_reason,
                topic_id,
                exc_info=error,
            )
            self._topic_events(belong_to, topic_id).emit(
                event_type,
                status="failed",
                severity="warning",
                reason=failure_reason,
                data={
                    "duration_ms": _elapsed_ms(started),
                    "error_class": type(error).__name__,
                    **_model_usage_data(model_usage),
                },
            )
            return
        if written:
            self._topic_events(belong_to, topic_id).emit(
                event_type,
                status="completed",
                data={"duration_ms": _elapsed_ms(started), **_model_usage_data(model_usage)},
            )

    async def close(self) -> None:
        """关闭话题维护：不再开始新的，进行中的取消并等它们结束；系统停止时在排空交互之前调用。"""
        self._closed = True
        running = list(self._running.values())
        for task in running:
            task.cancel()
        await asyncio.gather(*running, return_exceptions=True)

    def _topic_events(self, belong_to: WorkspaceIdentity, topic_id: str) -> RuntimeEventPublisher:
        return self._events.bind(topic_id=topic_id, workspace_id=belong_to.workspace_id)


__all__ = ["TopicMaintenance"]
