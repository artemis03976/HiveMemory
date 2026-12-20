"""ShortTermFamiliar 的单元测试：已安排到哪一轮、整批接纳进展任务时的核对，以及写成一项失败时报告的
环节与能否再试。

被测对象：短期使魔，以真实的短期运行时与临时目录中的 SQLite 短期库为协作者；不启动消费者，接纳的
任务留在待办里。接纳时用不到写作者与话题总线；写成一项时，话题时间线、写作者与短期库的故障在边界处
注入。
保护的契约：
- 已安排位置有待办时取末项的末轮，否则取短期库末条的末轮，都没有时为 0；
- 一批为空、跨话题或两项不首尾相接时以 ``ValueError`` 整批拒绝；首项不从已安排位置的下一轮开始时以
  ``TopicConflictError`` 整批拒绝并带回已安排位置，已安排位置可以来自短期库，也可以来自待办的队尾；
  被拒绝的一批一项都不登记，已安排位置不变；接续成立的一批整批登记，已安排位置推进到末项；
- 写成一项失败时以 ``ProgressAttemptError`` 报告环节与能否再试：取材时读取失败或话题线程满载可以再试，
  话题不存在不再试；模型超时、提供商失败与输出不合格可以再试，超窗不再试；回读确认没有写下可以再试，
  写下了却回读失败（结果不明）不再试；写作者的其他错误是程序错误，原样传出。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from unittest.mock import Mock

import pytest
import pytest_asyncio

from hivememory.core.errors import (
    ModelContextWindowExceededError,
    ModelProviderError,
    ResourceNotFoundError,
    ResourceUnavailableError,
    StorageReadError,
    StorageWriteError,
    TopicConflictError,
)
from hivememory.core.models import ProgressEntry, ProgressTask, TopicInteraction
from hivememory.memory_library.short_term import SQLiteShortTermStorage
from hivememory.patchouli.services.short_term import ShortTermFamiliar
from hivememory.patchouli.short_term.runtime import ProgressAttemptError, ShortTermRuntime
from hivememory.utils.json_parser import JSONParseError
from tests.helpers.sessions import make_interaction
from tests.helpers.workspace import make_workspace_identity

_WORKSPACE = make_workspace_identity(owner_user_id="u1", workspace_id="ws_a")


def _task(topic_id: str, first: int, last: int) -> ProgressTask:
    return ProgressTask(
        belong_to=_WORKSPACE, topic_id=topic_id, first_position=first, last_position=last
    )


_SEED = ProgressEntry(
    topic_id="A",
    entry_number=1,
    text="开始评测",
    written_at=1.0,
    first_position=1,
    last_position=8,
    from_interaction_id="A-1",
    to_interaction_id="A-8",
    to_event_seq=1,
)


@pytest_asyncio.fixture
async def familiar(tmp_path) -> AsyncIterator[ShortTermFamiliar]:
    """A 已经写到第 8 轮；没有启动消费者。"""
    storage = SQLiteShortTermStorage(tmp_path / "st.db")
    runtime = ShortTermRuntime(storage)
    await runtime.start()
    await storage.append_entry(_WORKSPACE, _SEED)
    yield ShortTermFamiliar(runtime=runtime, store=runtime.store, topic_writer=Mock(), bus=Mock())
    await runtime.close()


@pytest.mark.asyncio
async def test_scheduled_positions_come_from_the_queue_then_the_store(familiar):
    await familiar.submit_progress_tasks((_task("B", 1, 5),))

    scheduled = await familiar.get_scheduled_until(("A", "B", "C"), belong_to=_WORKSPACE)

    assert scheduled == {"A": 8, "B": 5, "C": 0}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tasks",
    [(), (_task("A", 9, 10), _task("B", 11, 13)), (_task("A", 9, 10), _task("A", 12, 13))],
    ids=["empty", "two-topics", "gap-between-tasks"],
)
async def test_a_batch_of_the_wrong_shape_is_rejected_whole(familiar, tasks):
    with pytest.raises(ValueError):
        await familiar.submit_progress_tasks(tasks)

    assert await familiar.get_scheduled_until(("A",), belong_to=_WORKSPACE) == {"A": 8}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("accepted", "rejected", "scheduled_until"),
    [
        ((), (_task("A", 10, 11), _task("A", 12, 13)), 8),
        ((_task("A", 9, 10),), (_task("A", 12, 13),), 10),
    ],
    ids=["after-the-stored-entries", "after-the-queued-tasks"],
)
async def test_a_batch_not_following_the_scheduled_position_is_rejected_whole(
    familiar, accepted, rejected, scheduled_until
):
    if accepted:
        await familiar.submit_progress_tasks(accepted)

    with pytest.raises(TopicConflictError) as conflict:
        await familiar.submit_progress_tasks(rejected)

    assert conflict.value.details == {
        "reason": "progress_not_contiguous",
        "topic_id": "A",
        "scheduled_until": scheduled_until,
    }
    assert await familiar.get_scheduled_until(("A",), belong_to=_WORKSPACE) == {
        "A": scheduled_until
    }


@pytest.mark.asyncio
async def test_a_following_batch_is_accepted_whole_and_moves_the_scheduled_position(familiar):
    await familiar.submit_progress_tasks((_task("A", 9, 10), _task("A", 11, 13)))
    await familiar.submit_progress_tasks((_task("A", 14, 14),))

    assert await familiar.get_scheduled_until(("A",), belong_to=_WORKSPACE) == {"A": 14}


class _Timeline:
    """话题时间线的替身：第 p 轮的交互标识是 ``A-p``，末事件序号是 1；给了 ``error`` 时取材以它失败。"""

    def __init__(self, error: Exception | None) -> None:
        self._error = error

    async def request(self, route, ranges, *, belong_to, view):
        if self._error is not None:
            raise self._error
        return tuple(
            TopicInteraction(
                topic_id=topic_id,
                position=position,
                received_at=float(position),
                interaction=make_interaction(f"A-{position}", "问题", "回答"),
            )
            for topic_id, first, last in ranges
            for position in range(first, last + 1)
        )


class _Writer:
    """写作者的替身：给了 ``error`` 时以它失败，否则写出一段正文。"""

    def __init__(self, error: Exception | None) -> None:
        self._error = error

    async def write_progress_entry(self, entries, interactions) -> str:
        if self._error is not None:
            raise self._error
        return "整理了这一段"


class _NotWritten(SQLiteShortTermStorage):
    """追加报告结果不明，其实没有写下。"""

    async def append_entry(self, belong_to, entry) -> None:
        raise StorageWriteError("commit not confirmed")


class _WrittenButUnconfirmed(SQLiteShortTermStorage):
    """追加写下了，却报告结果不明；按编号回读也失败。"""

    async def append_entry(self, belong_to, entry) -> None:
        await super().append_entry(belong_to, entry)
        raise StorageWriteError("commit not confirmed")

    async def get_entry(self, belong_to, topic_id, entry_number):
        raise StorageReadError(details={"stage": "read"})


_TOPIC_BUSY = ResourceUnavailableError(
    details={"resource": "topic_thread", "reason": "capacity_rejected"}
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("storage_type", "read_error", "write_error", "stage", "retriable"),
    [
        (SQLiteShortTermStorage, StorageReadError(), None, "material", True),
        (SQLiteShortTermStorage, _TOPIC_BUSY, None, "material", True),
        (SQLiteShortTermStorage, ResourceNotFoundError(), None, "material", False),
        (SQLiteShortTermStorage, None, TimeoutError(), "generation", True),
        (SQLiteShortTermStorage, None, ModelProviderError("busy"), "generation", True),
        (SQLiteShortTermStorage, None, JSONParseError("bad"), "generation", True),
        (SQLiteShortTermStorage, None, ModelContextWindowExceededError(), "generation", False),
        (_NotWritten, None, None, "commit", True),
        (_WrittenButUnconfirmed, None, None, "commit", False),
    ],
    ids=[
        "read-failure",
        "topic-thread-busy",
        "topic-missing",
        "model-timeout",
        "provider-failure",
        "unparsable-output",
        "context-window-exceeded",
        "confirmed-not-written",
        "written-but-unconfirmed",
    ],
)
async def test_a_failed_attempt_reports_its_stage_and_whether_to_retry(
    tmp_path, storage_type, read_error, write_error, stage, retriable
):
    storage = storage_type(tmp_path / "st.db")
    runtime = ShortTermRuntime(storage)
    await runtime.start()
    await SQLiteShortTermStorage.append_entry(storage, _WORKSPACE, _SEED)
    familiar = ShortTermFamiliar(
        runtime=runtime,
        store=runtime.store,
        topic_writer=_Writer(write_error),
        bus=_Timeline(read_error),
    )
    try:
        with pytest.raises(ProgressAttemptError) as failed:
            await familiar.write_progress_entry(_task("A", 9, 10))
    finally:
        await runtime.close()

    assert (failed.value.stage, failed.value.retriable) == (stage, retriable)


@pytest.mark.asyncio
async def test_a_program_error_of_the_writer_is_not_taken_for_bad_output(tmp_path):
    storage = SQLiteShortTermStorage(tmp_path / "st.db")
    runtime = ShortTermRuntime(storage)
    await runtime.start()
    await storage.append_entry(_WORKSPACE, _SEED)
    familiar = ShortTermFamiliar(
        runtime=runtime,
        store=runtime.store,
        topic_writer=_Writer(ValueError("参数错误")),
        bus=_Timeline(None),
    )
    try:
        with pytest.raises(ValueError, match="参数错误"):
            await familiar.write_progress_entry(_task("A", 9, 10))
    finally:
        await runtime.close()
