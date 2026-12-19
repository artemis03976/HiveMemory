"""ShortTermFamiliar 的单元测试：已安排到哪一轮、整批接纳进展任务时的核对。

被测对象：短期使魔，以真实的短期运行时与临时目录中的 SQLite 短期库为协作者；不启动消费者，接纳的
任务留在待办里。写作者与话题总线在这里用不到。
保护的契约：
- 已安排位置有待办时取末项的末轮，否则取短期库末条的末轮，都没有时为 0；
- 一批为空、跨话题或两项不首尾相接时以 ``ValueError`` 整批拒绝；首项不从已安排位置的下一轮开始时以
  ``TopicConflictError`` 整批拒绝并带回已安排位置，已安排位置可以来自短期库，也可以来自待办的队尾；
  被拒绝的一批一项都不登记，已安排位置不变；接续成立的一批整批登记，已安排位置推进到末项。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from unittest.mock import Mock

import pytest
import pytest_asyncio

from hivememory.core.errors import TopicConflictError
from hivememory.core.models import ProgressEntry, ProgressTask
from hivememory.memory_library.short_term import SQLiteShortTermStorage
from hivememory.patchouli.services.short_term import ShortTermFamiliar
from hivememory.patchouli.short_term.runtime import ShortTermRuntime
from tests.helpers.workspace import make_workspace_identity

_WORKSPACE = make_workspace_identity(owner_user_id="u1", workspace_id="ws_a")


def _task(topic_id: str, first: int, last: int) -> ProgressTask:
    return ProgressTask(
        belong_to=_WORKSPACE, topic_id=topic_id, first_position=first, last_position=last
    )


@pytest_asyncio.fixture
async def familiar(tmp_path) -> AsyncIterator[ShortTermFamiliar]:
    """A 已经写到第 8 轮；没有启动消费者。"""
    storage = SQLiteShortTermStorage(tmp_path / "st.db")
    runtime = ShortTermRuntime(storage)
    await runtime.start()
    await storage.append_entry(
        _WORKSPACE,
        ProgressEntry(
            topic_id="A",
            entry_number=1,
            text="开始评测",
            written_at=1.0,
            first_position=1,
            last_position=8,
            from_interaction_id="A-1",
            to_interaction_id="A-8",
            to_event_seq=1,
        ),
    )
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
