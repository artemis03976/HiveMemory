"""感知划定范围、短期记忆依次写成进展的集成测试。

驱动真实组件协作：
    本地总线（生产局部路由表）→ PerceptionFamiliar → 话题系统（TopicFamiliar → TopicRuntime → 临时目录
    中的话题库）与 ShortTermFamiliar → ShortTermRuntime → 短期库（临时目录中的 SQLite）；写作者的模型是
    可控的替身，不配置命名模型；需要推进重试时间的用例给短期运行时可控的单调时钟与等待。

保护的契约：
- 一次检查跨页划出自然的批次，明确截止把余段划到末轮；同题依次写成，后一条的提示词含前面新写的正文；
  话题不在池中也能写，写作不把话题放回池中；重启并重建话题索引后条目原样保留、凭编号能核对原文，
  再检查时从真实末条接续；
- 同题的普通检查与明确截止同时到达时依次进行，后一个只划尚未安排的余段，另一个话题可以先检查完；
  取得起点之后队列清空时，接纳从短期库末条确认起点，接不上的一批整批拒绝；接纳之后修改阈值、追加
  交互都不改变已冻结的范围，下一次检查才用新阈值；
- 写作中话题被换出、收到新的一轮，都不改变已经取到的材料；接续处只用来核对，不进入提示词；
- 提供商失败、输出不合格与正文为空都会再试：每次尝试只调用一次模型，三次之后停止；停止期间新增交互、
  再次检查与直接接纳都被拒绝且不重置次数，明确重试后仍按原来的范围写成，明确截止的位置不变；
- 超窗与接续处的依据不符不自动重试；提交结果查不清时停止，明确重试先核对短期库，已经写成就不再生成，
  不重复写入。
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest

from hivememory.config.patchouli import GenerationTranscriptConfig, MemoryPerceptionConfig
from hivememory.core.errors import (
    ModelContextWindowExceededError,
    ModelProviderError,
    ResourceUnavailableError,
    StorageReadError,
    StorageWriteError,
    TopicConflictError,
)
from hivememory.core.models import ProgressEntry
from hivememory.engines.perception import TopicWriter
from hivememory.memory_library.short_term import ShortTermMemoryStore, SQLiteShortTermStorage
from hivememory.memory_library.topics.store import INDEX_FILE
from hivememory.memory_library.topics.stores import workspace_directory_name
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.short_term.runtime import ShortTermRuntime
from hivememory.patchouli.topics.state import NEW_TOPIC
from tests.helpers.llm import DEFAULT_LLM_PARAMS, CallbackLLMService, ScriptedLLMService
from tests.helpers.sessions import make_interaction
from tests.helpers.topics import OpenTopicServices, open_topic_services
from tests.helpers.workspace import make_identity_scope

_SCOPE = make_identity_scope(user_id="u1", agent_id="a1", workspace_id="main_workspace")
_WORKSPACE = _SCOPE.workspace_identity
# 每轮约 206 token：四轮不到 900，第五轮越过，自然批次因此每五轮一段。
_PADDING = "进" * 400
_AFTER_TOKENS = 900


class _Timer:
    """可控的单调时钟与等待：测试推进时间后到期的等待才返回。"""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []
        self._changed = asyncio.Condition()

    def clock(self) -> float:
        return self.now

    async def sleep(self, delay: float) -> None:
        target = self.now + delay
        async with self._changed:
            self.sleeps.append(delay)
            self._changed.notify_all()
            await self._changed.wait_for(lambda: self.now >= target)

    async def advance(self, seconds: float) -> None:
        async with self._changed:
            self.now += seconds
            self._changed.notify_all()

    async def slept(self, count: int) -> None:
        async with self._changed:
            await asyncio.wait_for(
                self._changed.wait_for(lambda: len(self.sleeps) >= count), timeout=5
            )


@dataclass(frozen=True)
class _Instance:
    topics: OpenTopicServices
    store: ShortTermMemoryStore
    storage: SQLiteShortTermStorage


@asynccontextmanager
async def _instance(
    root: Path,
    llm,
    *,
    pool_capacity: int = 8,
    timer: _Timer | None = None,
    storage: SQLiteShortTermStorage | None = None,
    perception: MemoryPerceptionConfig | None = None,
) -> AsyncIterator[_Instance]:
    """隔离实例：话题库在 ``root / "topics"``，短期库在 ``root / "short_term.db"``；短期运行时随
    实例启停，感知与短期记忆的路由按生产的局部路由表挂载，阈值缺省为每五轮一段。"""
    storage = storage or SQLiteShortTermStorage(root / "short_term.db")
    writer = TopicWriter(
        llm, DEFAULT_LLM_PARAMS, timeout_seconds=60, transcript_config=GenerationTranscriptConfig()
    )
    timing = {} if timer is None else {"clock": timer.clock, "sleep": timer.sleep}
    short_term = ShortTermRuntime(storage, **timing)
    await short_term.start()
    try:
        async with open_topic_services(
            root / "topics",
            pool_capacity=pool_capacity,
            short_term_runtime=short_term,
            short_term_writer=writer,
            perception=perception
            or MemoryPerceptionConfig(progress_record_after_tokens=_AFTER_TOKENS),
        ) as topics:
            yield _Instance(topics=topics, store=short_term.store, storage=storage)
    finally:
        await short_term.close()


async def _submit(instance: _Instance, label: str, target: str, *positions: int) -> str:
    """把标为 ``label-位置`` 的几轮依次交给 ``target``（``NEW_TOPIC`` 时新建），交回所在的话题。"""
    topic_id = target
    for position in positions:
        result = await instance.topics.submissions.submit_interaction(
            identity_scope=_SCOPE,
            interaction=make_interaction(
                f"{label}-{position}",
                f"第 {position} 轮的问题{_PADDING}",
                f"第 {position} 轮的回答",
            ),
            target_topic_id=topic_id,
            origin="workspace_port",
        )
        topic_id = result.topic_id
    return topic_id


async def _schedule(instance: _Instance, topic_id: str, **options) -> tuple[tuple[int, int], ...]:
    return await instance.topics.bus.request(
        PatchouliLocalRoutes.PERCEPTION_SCHEDULE_PROGRESS,
        topic_id,
        belong_to=_WORKSPACE,
        **options,
    )


async def _retry(instance: _Instance, topic_id: str) -> tuple[tuple[int, int], ...]:
    return await instance.topics.bus.request(
        PatchouliLocalRoutes.SHORT_TERM_RETRY_FAILED_PROGRESS, topic_id, belong_to=_WORKSPACE
    )


async def _written(instance: _Instance, topic_id: str, count: int) -> tuple[ProgressEntry, ...]:
    """轮询短期库，等话题有 ``count`` 条进展；有上限，不按固定时长推断写成。"""
    async with asyncio.timeout(5):
        while len(entries := await instance.store.list_entries(_WORKSPACE, topic_id)) < count:
            await asyncio.sleep(0.01)
    return entries


async def _stopped(instance: _Instance, topic_id: str) -> None:
    """轮询到再次检查以 ``progress_retry_required`` 拒绝为止，即首项已经停止自动尝试。"""
    async with asyncio.timeout(5):
        while True:
            try:
                await _schedule(instance, topic_id)
            except ResourceUnavailableError as rejected:
                if rejected.details["reason"] == "progress_retry_required":
                    return
                raise
            await asyncio.sleep(0.01)


def _ranges(entries: Sequence[ProgressEntry]) -> list[tuple[int, int]]:
    return [(entry.first_position, entry.last_position) for entry in entries]


async def _pool(instance: _Instance) -> list[str]:
    snapshots = await instance.topics.topics.list_active_topics(identity_scope=_SCOPE)
    return [snapshot.topic_id for snapshot in snapshots]


def _prompt_turns(prompt: str) -> list[int]:
    return [int(number) for number in re.findall(r"^\[Turn (\d+)\]", prompt, re.MULTILINE)]


def _numbered_entries() -> CallbackLLMService:
    """每次写出“第 k 条”，k 从 1 起。"""
    count = 0

    async def complete(messages, params):
        nonlocal count
        count += 1
        return f'{{"entry": "第 {count} 条"}}'

    return CallbackLLMService(complete=complete)


# ========== 划分与依次写成 ==========


@pytest.mark.asyncio
async def test_batches_are_written_in_order_out_of_the_pool_and_kept_across_restart(tmp_path):
    llm = _numbered_entries()
    async with _instance(tmp_path, llm, pool_capacity=1) as instance:
        topic = await _submit(instance, "A", NEW_TOPIC, *range(1, 24))
        other = await _submit(instance, "B", NEW_TOPIC, 1)
        natural = await _schedule(instance, topic)
        forced = await _schedule(instance, topic, force_through="latest")
        entries = await _written(instance, topic, 5)
        pool = await _pool(instance)

    assert natural == ((1, 5), (6, 10), (11, 15), (16, 20))
    assert forced == ((21, 23),)
    assert _ranges(entries) == [*natural, *forced]
    assert pool == [other]
    second_prompt = llm.calls[1].messages[1]["content"]
    assert "第 1 条" in second_prompt
    assert _prompt_turns(second_prompt) == [6, 7, 8, 9, 10]

    (tmp_path / "topics" / workspace_directory_name(_WORKSPACE) / INDEX_FILE).unlink()
    async with _instance(tmp_path, ScriptedLLMService()) as instance:
        restored = await instance.store.list_entries(_WORKSPACE, topic)
        again = await _schedule(instance, topic, force_through="latest")
        last = restored[-1]
        source = await instance.topics.bus.request(
            PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS,
            ((topic, last.first_position, last.last_position),),
            belong_to=_WORKSPACE,
        )

    assert (restored, again) == (entries, ())
    first_turn, last_turn = source[0].interaction, source[-1].interaction
    assert (
        first_turn.interaction_id,
        last_turn.interaction_id,
        last_turn.turn_events[-1].sequence,
    ) == (last.from_interaction_id, last.to_interaction_id, last.to_event_seq)


@pytest.mark.asyncio
async def test_eviction_and_a_new_turn_during_writing_leave_the_material_unchanged(tmp_path):
    writing_started, release = asyncio.Event(), asyncio.Event()

    async def complete(messages, params):
        writing_started.set()
        await release.wait()
        return '{"entry": "整理了这一段"}'

    llm = CallbackLLMService(complete=complete)
    async with _instance(tmp_path, llm, pool_capacity=1) as instance:
        topic = await _submit(instance, "A", NEW_TOPIC, *range(1, 4))
        await _schedule(instance, topic, force_through="latest")
        await asyncio.wait_for(writing_started.wait(), timeout=5)
        await _submit(instance, "B", NEW_TOPIC, 1)
        await _submit(instance, "A", topic, 4)
        release.set()
        (entry,) = await _written(instance, topic, 1)

    assert (entry.first_position, entry.last_position, entry.to_interaction_id) == (1, 3, "A-3")
    assert _prompt_turns(llm.calls[-1].messages[1]["content"]) == [1, 2, 3]


@pytest.mark.asyncio
async def test_matching_continuation_reads_the_previous_end_only_to_check_it(tmp_path):
    llm = ScriptedLLMService('{"entry": "开始评测"}', '{"entry": "发现两组实验读了旧缓存"}')
    async with _instance(tmp_path, llm) as instance:
        topic = await _submit(instance, "A", NEW_TOPIC, *range(1, 5))
        await _schedule(instance, topic, force_through="latest")
        await _written(instance, topic, 1)
        await _submit(instance, "A", topic, *range(5, 9))
        accepted = await _schedule(instance, topic, force_through="latest")
        entries = await _written(instance, topic, 2)

    prompt = llm.calls[1].messages[1]["content"]
    assert accepted == ((5, 8),)
    assert "第 4 轮" not in prompt
    assert _prompt_turns(prompt) == [5, 6, 7, 8]
    assert _ranges(entries) == [(1, 4), (5, 8)]


# ========== 检查与接纳的交接 ==========


class _HeldRead(SQLiteShortTermStorage):
    """``hold_topic`` 的第一次列出条目停在 ``release`` 之前，开始时设 ``reading``。"""

    def __init__(self, path) -> None:
        super().__init__(path)
        self.hold_topic: str | None = None
        self.reading = asyncio.Event()
        self.release = asyncio.Event()

    async def list_entries(self, belong_to, topic_id):
        if topic_id == self.hold_topic and not self.release.is_set():
            self.reading.set()
            await self.release.wait()
        return await super().list_entries(belong_to, topic_id)


@pytest.mark.asyncio
async def test_checks_on_one_topic_take_turns_while_another_topic_goes_ahead(tmp_path):
    storage = _HeldRead(tmp_path / "short_term.db")
    async with _instance(tmp_path, _numbered_entries(), storage=storage) as instance:
        topic = await _submit(instance, "A", NEW_TOPIC, *range(1, 24))
        other = await _submit(instance, "B", NEW_TOPIC, *range(1, 6))
        storage.hold_topic = topic
        natural = asyncio.create_task(_schedule(instance, topic))
        await asyncio.wait_for(storage.reading.wait(), timeout=5)
        forced = asyncio.create_task(_schedule(instance, topic, force_through="latest"))
        other_ranges = await _schedule(instance, other)
        a_still_checking = not natural.done() and not forced.done()
        storage.release.set()
        scheduled = (await natural, await forced)
        entries = await _written(instance, topic, 5)

    assert a_still_checking
    assert other_ranges == ((1, 5),)
    assert scheduled == (((1, 5), (6, 10), (11, 15), (16, 20)), ((21, 23),))
    assert _ranges(entries) == [*scheduled[0], *scheduled[1]]


@pytest.mark.asyncio
async def test_acceptance_confirms_the_start_from_the_store_once_the_queue_empties(tmp_path):
    writing, release = asyncio.Event(), asyncio.Event()

    async def complete(messages, params):
        writing.set()
        await release.wait()
        return '{"entry": "整理了这一段"}'

    async with _instance(tmp_path, CallbackLLMService(complete=complete)) as instance:
        topic = await _submit(instance, "A", NEW_TOPIC, *range(1, 11))
        await _schedule(instance, topic)
        await asyncio.wait_for(writing.wait(), timeout=5)
        start = await instance.topics.bus.request(
            PatchouliLocalRoutes.SHORT_TERM_GET_SCHEDULED_UNTIL, topic, belong_to=_WORKSPACE
        )
        release.set()
        await _written(instance, topic, 2)
        await _submit(instance, "A", topic, *range(11, 16))
        with pytest.raises(TopicConflictError) as gap:
            await instance.topics.bus.request(
                PatchouliLocalRoutes.SHORT_TERM_ENQUEUE_PROGRESS,
                topic,
                ((12, 15),),
                belong_to=_WORKSPACE,
            )
        await instance.topics.bus.request(
            PatchouliLocalRoutes.SHORT_TERM_ENQUEUE_PROGRESS,
            topic,
            ((11, 15),),
            belong_to=_WORKSPACE,
        )
        entries = await _written(instance, topic, 3)

    assert start == 10
    assert gap.value.details == {
        "reason": "progress_not_contiguous",
        "topic_id": topic,
        "scheduled_until": 10,
    }
    assert _ranges(entries) == [(1, 5), (6, 10), (11, 15)]


@pytest.mark.asyncio
async def test_accepted_ranges_stay_frozen_while_thresholds_and_turns_change(tmp_path):
    perception = MemoryPerceptionConfig(progress_record_after_tokens=_AFTER_TOKENS)
    writing, release = asyncio.Event(), asyncio.Event()

    async def complete(messages, params):
        writing.set()
        await release.wait()
        return '{"entry": "整理了这一段"}'

    llm = CallbackLLMService(complete=complete)
    async with _instance(tmp_path, llm, perception=perception) as instance:
        topic = await _submit(instance, "A", NEW_TOPIC, *range(1, 11))
        accepted = await _schedule(instance, topic)
        await asyncio.wait_for(writing.wait(), timeout=5)
        perception.progress_record_after_tokens = 100
        await _submit(instance, "A", topic, 11, 12)
        release.set()
        entries = await _written(instance, topic, 2)
        next_check = await _schedule(instance, topic)

    assert accepted == ((1, 5), (6, 10))
    assert _ranges(entries) == [(1, 5), (6, 10)]
    assert next_check == ((11, 11), (12, 12))


# ========== 失败与重试 ==========


@pytest.mark.asyncio
async def test_failing_head_is_tried_three_times_and_resumes_its_ranges_on_explicit_retry(
    tmp_path,
):
    timer = _Timer()
    llm = ScriptedLLMService(
        ModelProviderError("提供商暂时失败"),
        "这一段没有写成 JSON",
        '{"entry": "   "}',
        '{"entry": "第 1 条"}',
        '{"entry": "第 2 条"}',
        '{"entry": "第 3 条"}',
    )
    async with _instance(tmp_path, llm, timer=timer) as instance:
        topic = await _submit(instance, "A", NEW_TOPIC, *range(1, 15))
        natural = await _schedule(instance, topic)
        forced = await _schedule(instance, topic, force_through=12)
        await timer.slept(1)
        await timer.advance(30)
        await timer.slept(2)
        await timer.advance(300)
        await _stopped(instance, topic)
        stopped_calls = len(llm.calls)
        await _submit(instance, "A", topic, 15)
        with pytest.raises(ResourceUnavailableError):
            await _schedule(instance, topic, force_through="latest")
        with pytest.raises(ResourceUnavailableError):
            await instance.topics.bus.request(
                PatchouliLocalRoutes.SHORT_TERM_ENQUEUE_PROGRESS,
                topic,
                ((13, 15),),
                belong_to=_WORKSPACE,
            )

        retried = await _retry(instance, topic)
        entries = await _written(instance, topic, 3)

    assert (natural, forced) == (((1, 5), (6, 10)), ((11, 12),))
    assert (stopped_calls, timer.sleeps) == (3, [30.0, 300.0])
    assert retried == ((1, 5),)
    assert _ranges(entries) == [(1, 5), (6, 10), (11, 12)]
    assert len(llm.calls) == 6


@pytest.mark.parametrize("cause", ["context-window", "timeline-mismatch"])
@pytest.mark.asyncio
async def test_window_and_continuation_errors_stop_without_another_attempt(tmp_path, cause):
    timer = _Timer()
    llm = ScriptedLLMService(ModelContextWindowExceededError("超窗"))
    async with _instance(tmp_path, llm, timer=timer) as instance:
        topic = await _submit(instance, "A", NEW_TOPIC, *range(1, 14))
        if cause == "timeline-mismatch":
            # 短期库与话题库分别恢复：第 1 条止于第 8 轮，记下的依据来自另一份时间线。
            await instance.storage.append_entry(
                _WORKSPACE,
                ProgressEntry(
                    topic_id=topic,
                    entry_number=1,
                    text="另一份时间线上的进展",
                    written_at=1.0,
                    first_position=1,
                    last_position=8,
                    from_interaction_id="A-1",
                    to_interaction_id="other-8",
                    to_event_seq=1,
                ),
            )
        await _schedule(instance, topic, force_through="latest")
        await _stopped(instance, topic)
        entries = await instance.store.list_entries(_WORKSPACE, topic)

    assert timer.sleeps == []
    assert len(llm.calls) == (1 if cause == "context-window" else 0)
    assert len(entries) == (0 if cause == "context-window" else 1)


class _UnconfirmedCommit(SQLiteShortTermStorage):
    """第一次追加写进了库却报告结果不明，按编号回读也失败，模拟提交之后连接出了问题。"""

    def __init__(self, path) -> None:
        super().__init__(path)
        self.failing = True

    async def append_entry(self, belong_to, entry) -> None:
        await super().append_entry(belong_to, entry)
        if self.failing:
            raise StorageWriteError(details={"reason": "unknown_result"})

    async def get_entry(self, belong_to, topic_id, entry_number):
        if self.failing:
            self.failing = False
            raise StorageReadError(details={"reason": "connection_lost"})
        return await super().get_entry(belong_to, topic_id, entry_number)


@pytest.mark.asyncio
async def test_unconfirmed_commit_is_checked_before_writing_again(tmp_path):
    storage = _UnconfirmedCommit(tmp_path / "short_term.db")
    llm = ScriptedLLMService('{"entry": "第 1 条"}', '{"entry": "第 2 条"}')
    async with _instance(tmp_path, llm, storage=storage) as instance:
        topic = await _submit(instance, "A", NEW_TOPIC, *range(1, 11))
        await _schedule(instance, topic)
        await _stopped(instance, topic)
        calls_when_stopped = len(llm.calls)

        await _retry(instance, topic)
        entries = await _written(instance, topic, 2)

    assert calls_when_stopped == 1
    assert _ranges(entries) == [(1, 5), (6, 10)]
    assert [entry.text for entry in entries] == ["第 1 条", "第 2 条"]
    assert len(llm.calls) == 2
