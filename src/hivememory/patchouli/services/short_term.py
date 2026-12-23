"""ShortTermFamiliar：短期记忆的业务判断与执行，按编号读回进展，回答已经安排到哪一轮、整批接纳进展任务、
写成一项。

每个 Patchouli 实例都有这个使魔，由 Patchouli 运行时装配；书库中的短期库与短期运行时（启用短期记忆时才有，
两者一同给出或一同缺少）、写作者（配置了模型时才有）按实例的配置注入。读取只要求短期库已经打开；查询
已安排位置与提交任务属于加工，还要求写作者。缺少依赖时以 ``ResourceUnavailableError``（``resource`` 为
``short_term``）拒绝，依次判断短期停用（``short_term_disabled``）、库没有打开
（``short_term_storage_unavailable``）、没有写作者（``short_term_writer_unavailable``）；短期运行时已经
开始关闭时，先于这些原因以 ``shutting_down`` 拒绝。
消费者意外结束、某个话题暂停接纳都只影响加工，不影响读取。

哪几轮写成一条由感知划定，感知只经局部总线问已安排位置、提交任务。原文由话题系统保管，写一项时经局部
总线向它取一次材料；短期库只保存进展。写作不改变话题池、不刷新话题的访问时间，也不等待命名；模型调用
期间不占用话题线程或短期库的事务，这时话题收到新的一轮、被换出或改名，都不改变已经取到的材料。

写成一项分三个环节，失败时以 ``ProgressAttemptError`` 告诉运行时是哪一环、能不能再试：

- **取材**：读已有进展、核对接续、取原文。读库或取原文暂时失败（读取失败、话题线程满载）可以再试；
  原文缺失、接续或依据冲突不再试。
- **生成**：调用一次模型。超时、提供商失败与输出不合格可以再试；输入超窗不再试。其他错误是程序错误，
  原样传出，运行时直接停止自动尝试。
- **提交**：以取材时读到的末条为依据追加。回读确认没有写下可以再试；回读本身失败（结果不明）或被另一条
  占去不再试，重启后感知按短期库的末条重新核对：写成了就不再提交这一段，没写成就从末条之后重新提交。

使魔直接读写短期库，与话题命名共用写作者，经局部总线取材。短期库由书库开闭；排队、执行顺序、再试的
时机与何时停止加工由运行时决定；已经开始的提交不因关闭而撤回，提交结束后才传播取消。
"""

from __future__ import annotations

import asyncio
import logging
from itertools import pairwise
from typing import TYPE_CHECKING

from hivememory.components.cancellation import join_shielded
from hivememory.core.errors import (
    DomainError,
    ModelContextWindowExceededError,
    ModelProviderError,
    ResourceUnavailableError,
    StorageReadError,
    StorageWriteError,
    TopicConflictError,
)
from hivememory.core.models import ProgressEntry, ProgressTask, TopicInteraction, WorkspaceIdentity
from hivememory.patchouli.contracts.local_routes import read_topic_interactions
from hivememory.patchouli.short_term.runtime import ProgressAttemptError
from hivememory.utils.json_parser import JSONParseError

if TYPE_CHECKING:
    from hivememory.engines.perception import TopicWriter
    from hivememory.memory_library.short_term import ShortTermMemoryStore
    from hivememory.patchouli.runtime.bus import PatchouliBus
    from hivememory.patchouli.short_term.runtime import ShortTermRuntime

logger = logging.getLogger(__name__)


class ShortTermFamiliar:
    """短期记忆的使魔：读回进展、已安排位置、整批接纳与写成一项；写成一项时任何一步失败都不改动已有进展。"""

    def __init__(
        self,
        *,
        store: ShortTermMemoryStore | None,
        runtime: ShortTermRuntime | None,
        topic_writer: TopicWriter | None,
        bus: PatchouliBus,
    ) -> None:
        self._store = store
        self._runtime = runtime
        self._topic_writer = topic_writer
        self._bus = bus

    @property
    def processing_unavailable_reason(self) -> str | None:
        """不能加工进展的原因，能加工时为 ``None``：依次判断短期停用、库没有打开、没有写作者。

        Patchouli 系统在开库之后据此决定是否启动消费者、注册感知的周期检查；开库结果确定之前读到的是库
        没有打开。关闭与消费者的状态不在其中，由短期运行时在请求到来时拒绝。
        """
        reason = self._storage_unavailable_reason()
        if reason is None and self._topic_writer is None:
            return "short_term_writer_unavailable"
        return reason

    async def read_entries(
        self,
        topic_id: str,
        *,
        belong_to: WorkspaceIdentity,
        first_entry: int | None = None,
        last_entry: int | None = None,
    ) -> tuple[ProgressEntry, ...]:
        """按编号递增读回话题第 ``first_entry``～``last_entry`` 条进展，范围的写法同短期库。

        只读短期库：不查待办、不取原文、不触发加工，也不改变话题池。没有写作者、消费者意外结束或话题
        暂停接纳时照常可读。
        """
        store, _ = self._available(self._storage_unavailable_reason())
        return await store.list_entries(
            belong_to, topic_id, first_entry=first_entry, last_entry=last_entry
        )

    async def get_scheduled_until(
        self, topic_ids: tuple[str, ...], *, belong_to: WorkspaceIdentity
    ) -> dict[str, int]:
        """各话题已经连续安排到的位置：有待办时取末项的末轮，否则取短期库末条的末轮，都没有时为 0。

        有待办的话题不读库，其余话题一次读出末条的末轮，不加载正文。结果只用来划批，能否接续仍由
        接纳时的最终核对决定。不能加工、正在关闭或消费者已经意外结束时以 ``ResourceUnavailableError``
        拒绝。
        """
        store, runtime = self._available(self.processing_unavailable_reason)
        tails = {topic_id: runtime.scheduled_tail(belong_to, topic_id) for topic_id in topic_ids}
        written = await store.last_positions(
            belong_to, [topic_id for topic_id, tail in tails.items() if tail is None]
        )
        return {
            topic_id: written[topic_id] if tail is None else tail
            for topic_id, tail in tails.items()
        }

    async def submit_progress_tasks(self, tasks: tuple[ProgressTask, ...]) -> None:
        """整批接纳同一话题首尾相接的一批任务：要么全部登记，要么一项都不登记。

        1. 批非空，各项归属与话题相同，相邻两项首尾相接，否则 ``ValueError``；
        2. 首项必须从这个话题此刻的已安排位置的下一轮开始，否则 ``TopicConflictError``
           （``progress_not_contiguous``），带回已安排位置；
        3. 交给运行时整批登记：正在关闭或这个话题已经暂停时以 ``ResourceUnavailableError`` 拒绝。

        不能加工时在这些核对之前以 ``ResourceUnavailableError`` 拒绝。成功返回即表示本次运行中短期记忆
        已经承担整批任务；写成与否由消费者逐项完成。
        """
        store, runtime = self._available(self.processing_unavailable_reason)
        if not tasks:
            raise ValueError("a batch needs at least one progress task")
        for previous, task in pairwise(tasks):
            if (task.belong_to, task.topic_id) != (previous.belong_to, previous.topic_id):
                raise ValueError("a batch covers one topic of one workspace")
            if task.first_position != previous.last_position + 1:
                raise ValueError("progress tasks of a batch must follow each other")
        head = tasks[0]
        tail = runtime.scheduled_tail(head.belong_to, head.topic_id)
        if tail is None:
            written = await store.last_positions(head.belong_to, [head.topic_id])
            scheduled = written[head.topic_id]
        else:
            scheduled = tail
        if head.first_position != scheduled + 1:
            raise TopicConflictError(
                details={
                    "reason": "progress_not_contiguous",
                    "topic_id": head.topic_id,
                    "scheduled_until": scheduled,
                }
            )
        runtime.accept(tasks)

    async def write_progress_entry(self, task: ProgressTask) -> None:
        """把一项任务写成一条进展，成功返回即确认已经写进短期库；只由短期运行时的消费者调用。

        1. 读已有进展。任务不从末条的末轮之后开始时以冲突拒绝（``progress_not_contiguous``），在取材与
           调用模型之前。
        2. 一次取材。有末条时连同它的末轮一起读，用这一轮的交互标识与末事件序号核对末条记下的依据，
           不符时以冲突拒绝（``progress_timeline_mismatch``）。末轮只用于核对，不进入写作材料。
        3. 写作者只拿到已有进展与本段原文，调用一次模型。
        4. 以取材时读到的末条为依据追加，提交在自己的任务中进行，取消要等它结束才传播。

        失败以 ``ProgressAttemptError`` 报告环节与能否再试，原始错误在 cause 链中。
        """
        store, writer = self._store, self._topic_writer
        # Patchouli 系统只在能加工时启动消费者，消费者又是这里唯一的调用方：库与写作者都在。
        assert store is not None and writer is not None
        entries, previous, material = await self._prepare(store, task)
        text = await self._generate(writer, entries, material)
        await self._commit(store, task, previous, material, text)

    def _storage_unavailable_reason(self) -> str | None:
        """读不了短期库的原因，能读时为 ``None``：短期停用，或库没有打开。"""
        if self._store is None:
            return "short_term_disabled"
        if not self._store.opened:
            return "short_term_storage_unavailable"
        return None

    def _available(self, reason: str | None) -> tuple[ShortTermMemoryStore, ShortTermRuntime]:
        """请求可以进行时交回短期库与短期运行时。

        运行时已经开始关闭时先以 ``shutting_down`` 拒绝：短期库随后关闭、记为没有打开，后判断会把关闭之后
        的请求当成开库失败。否则有原因就按原因拒绝。
        """
        if self._runtime is not None:
            self._runtime.reject_if_closing()
        if reason is not None:
            raise ResourceUnavailableError(details={"resource": "short_term", "reason": reason})
        # 没有原因时短期库一定在，短期运行时与它一同装配。
        assert self._store is not None and self._runtime is not None
        return self._store, self._runtime

    async def _prepare(
        self, store: ShortTermMemoryStore, task: ProgressTask
    ) -> tuple[tuple[ProgressEntry, ...], ProgressEntry | None, tuple[TopicInteraction, ...]]:
        """读已有进展、核对接续并取材。"""
        belong_to, topic_id = task.belong_to, task.topic_id
        try:
            entries = await store.list_entries(belong_to, topic_id)
            previous = entries[-1] if entries else None
            recorded_until = 0 if previous is None else previous.last_position
            if task.first_position != recorded_until + 1:
                raise TopicConflictError(
                    details={
                        "reason": "progress_not_contiguous",
                        "topic_id": topic_id,
                        "recorded_until": recorded_until,
                    }
                )
            material = await self._read_material(
                topic_id, task.first_position, task.last_position, previous, belong_to=belong_to
            )
        except (StorageReadError, ResourceUnavailableError) as error:
            raise ProgressAttemptError("material", retriable=True) from error
        except (DomainError, ValueError) as error:
            raise ProgressAttemptError("material", retriable=False) from error
        return entries, previous, material

    async def _generate(
        self,
        writer: TopicWriter,
        entries: tuple[ProgressEntry, ...],
        material: tuple[TopicInteraction, ...],
    ) -> str:
        """调用一次模型写出正文；超窗之外的模型失败都可以再试。"""
        try:
            return await writer.write_progress_entry(entries, material)
        except ModelContextWindowExceededError as error:
            raise ProgressAttemptError("generation", retriable=False) from error
        except (TimeoutError, ModelProviderError, JSONParseError) as error:
            raise ProgressAttemptError("generation", retriable=True) from error

    async def _commit(
        self,
        store: ShortTermMemoryStore,
        task: ProgressTask,
        previous: ProgressEntry | None,
        material: tuple[TopicInteraction, ...],
        text: str,
    ) -> None:
        """以读到的末条为依据追加；只有回读确认没有写下时可以再试。"""
        commit = store.append_entry(
            task.belong_to, task.topic_id, previous=previous, interactions=material, text=text
        )
        try:
            await join_shielded(asyncio.create_task(commit))
        except StorageWriteError as error:
            raise ProgressAttemptError("commit", retriable=True) from error
        except (DomainError, ValueError) as error:
            raise ProgressAttemptError("commit", retriable=False) from error

    async def _read_material(
        self,
        topic_id: str,
        first_position: int,
        last_position: int,
        previous: ProgressEntry | None,
        *,
        belong_to: WorkspaceIdentity,
    ) -> tuple[TopicInteraction, ...]:
        """一次取回本段原文；有末条时连同它的末轮一起读，核对接续处之后只交回本段。"""
        requested = (topic_id, first_position, last_position)
        if previous is None:
            return await read_topic_interactions(self._bus, (requested,), belong_to=belong_to)
        anchor_range = (topic_id, previous.last_position, previous.last_position)
        anchor, *material = await read_topic_interactions(
            self._bus, (anchor_range, requested), belong_to=belong_to
        )
        anchor_basis = (
            anchor.interaction.interaction_id,
            anchor.interaction.turn_events[-1].sequence,
        )
        if anchor_basis != (previous.to_interaction_id, previous.to_event_seq):
            logger.warning(
                "接续处的原文与上一条进展的依据不符，拒绝写作: "
                "reason=progress_timeline_mismatch, topic_id=%s, position=%s",
                topic_id,
                previous.last_position,
            )
            raise TopicConflictError(
                details={
                    "reason": "progress_timeline_mismatch",
                    "topic_id": topic_id,
                    "position": previous.last_position,
                }
            )
        return tuple(material)


__all__ = ["ShortTermFamiliar"]
