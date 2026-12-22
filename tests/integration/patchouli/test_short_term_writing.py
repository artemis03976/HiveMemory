"""感知检查话题、短期记忆整批接纳并依次写成进展的集成测试，以及写成一项的取材与核对。

驱动真实组件协作：
    PerceptionFamiliar 与 ShortTermFamiliar → 本地总线（生产局部路由表）→ ShortTermRuntime 的消费者 →
    话题系统（TopicFamiliar → TopicRuntime → 临时目录中的话题库）与短期库（临时目录中的 SQLite）；写作者
    的模型是可控的替身，不配置命名模型。写成一项的契约直接调用短期使魔的写作方法。

保护的契约：
- 对池外的话题检查一次，查已安排位置、取计量与提交都经局部总线：划出的两段整批接纳，接纳后已安排位置
  立刻到末轮；消费者依次写成，后一条读到前一条，各条依据指回自己的原文；
- 话题不在池中也能写：只取指定的几轮，写作不把话题放回池中；写作中话题被换出、收到新的一轮，都不改变
  已经取到的材料；
- 重启并重建话题索引后，已有进展原样保留，每条凭话题与编号就能核对它覆盖的原文；
- 取材失败、模型输出不合格或正文为空时，不改动已有进展，取材失败不调用模型；失败说明环节与能否再试：
  原文缺失不再试，输出不合格可以再试；
- 接续处那一轮的交互标识或末事件序号与上一条记下的依据不符时拒绝接续，不调用模型，不再试；相符时这一轮
  只用于核对，不进入提示词和新条目的范围；写成之后重交同一范围以冲突拒绝，带回实际覆盖到的位置；
- 提交其实写成、回读却失败时这一项不再试；重启后感知按短期库的末条核对，这一段不再生成；
- 短期记忆停用期间换出池外的话题，启用之后没有新请求也会被周期检查找到：积压按当时的停顿分段，尾段停够
  之后才写，之后再检查也不重复写；
- 写作进行中收到新的一轮并随即重启：重启后的周期检查只从短期库末条之后接续；检查不把池外的话题换回池中，
  话题照常接收新的一轮；
- 关停时第 9～13 轮还在等模型：不强制写完，重启后从第 9 轮补起；已经开始提交，或写下之后还在按编号核对：
  关停等它结束才闭馆，重启后这一段只有一条、不再生成；
- 经局部总线按编号读进展：负数从这次读取看到的末条向前数，下一条写成前后各得当时的末条，按编号读到的
  始终是原记录；话题换出池外、重启时不配置写作者也读回相同条目，读取只走读取路由、不改变话题池，提交
  任务按缺少写作者拒绝。
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest

from hivememory.config.patchouli import (
    GenerationTranscriptConfig,
    MemoryPerceptionConfig,
    PerceptionEngineConfig,
)
from hivememory.core.errors import (
    ResourceUnavailableError,
    StorageReadError,
    StorageWriteError,
    TopicConflictError,
)
from hivememory.core.models import ProgressEntry, ProgressTask
from hivememory.engines.perception import MemoryPerceptionEngine, TopicWriter
from hivememory.memory_library.short_term import ShortTermMemoryStore, SQLiteShortTermStorage
from hivememory.memory_library.topics.directory import INDEX_FILE
from hivememory.memory_library.topics.file_storage import workspace_directory_name
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.services.perception import PerceptionFamiliar
from hivememory.patchouli.services.short_term import ShortTermFamiliar
from hivememory.patchouli.services.topics import NEW_TOPIC
from hivememory.patchouli.short_term.runtime import ProgressAttemptError
from hivememory.utils.json_parser import JSONParseError
from tests.helpers.llm import DEFAULT_LLM_PARAMS, CallbackLLMService, ScriptedLLMService
from tests.helpers.sessions import make_interaction
from tests.helpers.topics import (
    FakeClock,
    OpenTopicServices,
    open_topic_services,
    wait_for_progress,
)
from tests.helpers.workspace import make_identity_scope

_SCOPE = make_identity_scope(user_id="u1", agent_id="a1", workspace_id="main_workspace")
_WORKSPACE = _SCOPE.workspace_identity


@dataclass(frozen=True)
class _Instance:
    topics: OpenTopicServices
    store: ShortTermMemoryStore
    storage: SQLiteShortTermStorage
    familiar: ShortTermFamiliar


@asynccontextmanager
async def _instance(
    root: Path,
    llm,
    *,
    pool_capacity: int = 8,
    storage_type: type = SQLiteShortTermStorage,
    clock: Callable[[], float] = time.time,
) -> AsyncIterator[_Instance]:
    """隔离实例：话题库在 ``root / "topics"``，短期库在 ``root / "short_term.db"``；短期使魔、消费者与
    短期路由按生产的分工装配与启停，测试也可以直接以这个短期使魔写成一项。``llm`` 为 ``None`` 时不配置
    写作者，同没有配置模型的实例。"""
    storage = storage_type(root / "short_term.db")
    writer = (
        None
        if llm is None
        else TopicWriter(
            llm,
            DEFAULT_LLM_PARAMS,
            timeout_seconds=60,
            transcript_config=GenerationTranscriptConfig(),
        )
    )
    store = ShortTermMemoryStore(storage)
    async with open_topic_services(
        root / "topics",
        pool_capacity=pool_capacity,
        short_term_store=store,
        short_term_writer=writer,
        clock=clock,
    ) as topics:
        yield _Instance(topics=topics, store=store, storage=storage, familiar=topics.short_term)


async def _submit(instance: _Instance, label: str, target: str, *positions: int) -> str:
    """把标为 ``label-位置`` 的几轮依次交给 ``target``（``NEW_TOPIC`` 时新建），交回所在的话题。"""
    topic_id = target
    for position in positions:
        result = await instance.topics.submissions.submit_interaction(
            identity_scope=_SCOPE,
            interaction=make_interaction(
                f"{label}-{position}", f"第 {position} 轮的问题", f"第 {position} 轮的回答"
            ),
            target_topic_id=topic_id,
            origin="workspace_port",
        )
        topic_id = result.topic_id
    return topic_id


async def _write(instance: _Instance, topic_id: str, first: int, last: int) -> ProgressEntry:
    """直接以短期使魔写成一项，交回写成的这一条。"""
    await instance.familiar.write_progress_entry(
        ProgressTask(
            belong_to=_WORKSPACE, topic_id=topic_id, first_position=first, last_position=last
        )
    )
    return (await instance.store.list_entries(_WORKSPACE, topic_id))[-1]


async def _read(instance: _Instance, topic_id: str, **ends: int) -> tuple[ProgressEntry, ...]:
    """经局部总线按编号读回话题的进展，``ends`` 是范围的首末。"""
    return await instance.topics.bus.request(
        PatchouliLocalRoutes.SHORT_TERM_READ_ENTRIES, topic_id, belong_to=_WORKSPACE, **ends
    )


async def _pool(instance: _Instance) -> list[str]:
    items = await instance.topics.topics.list_active_topics(identity_scope=_SCOPE)
    return [item.overview.topic.topic_id for item in items]


def _prompt_turns(prompt: str) -> list[int]:
    return [int(number) for number in re.findall(r"^\[Turn (\d+)\]", prompt, re.MULTILINE)]


@pytest.mark.asyncio
async def test_a_checked_topic_out_of_the_pool_is_accepted_whole_then_written_in_order(tmp_path):
    """A 已经写到第 8 轮，换出池外。第 9、10 轮各约 600 token，第 11～13 轮很短；积量阈值 1,000，观察
    时刻在一小时后：划出第 9～10 轮（积量）与第 11～13 轮（停顿）。写第 9～10 轮时模型暂缓作答。"""
    writing_ninth, release = asyncio.Event(), asyncio.Event()

    async def complete(messages, params):
        turns = _prompt_turns(messages[1]["content"])
        if turns[0] == 9:
            writing_ninth.set()
            await release.wait()
        return f'{{"entry": "整理了第 {turns[0]}～{turns[-1]} 轮"}}'

    long_question = "长" * 1200
    llm = CallbackLLMService(complete=complete)
    async with _instance(tmp_path, llm, pool_capacity=1) as instance:
        topic = await _submit(instance, "A", NEW_TOPIC, *range(1, 9))
        for position in (9, 10):
            await instance.topics.submissions.submit_interaction(
                identity_scope=_SCOPE,
                interaction=make_interaction(f"A-{position}", long_question, "回答"),
                target_topic_id=topic,
                origin="workspace_port",
            )
        await _submit(instance, "A", topic, 11, 12, 13)
        await _write(instance, topic, 1, 8)
        await _submit(instance, "B", NEW_TOPIC, 1)
        perception = PerceptionFamiliar(
            bus=instance.topics.bus,
            engine=MemoryPerceptionEngine(PerceptionEngineConfig()),
            perception=MemoryPerceptionConfig(
                progress_record_after_seconds=1800, progress_record_after_tokens=1000
            ),
        )

        finished = await perception.check_topics(
            _WORKSPACE, {topic: 13}, observed_at=time.time() + 3600
        )
        await asyncio.wait_for(writing_ninth.wait(), timeout=5)
        scheduled = await instance.topics.bus.request(
            PatchouliLocalRoutes.SHORT_TERM_GET_SCHEDULED_UNTIL, (topic,), belong_to=_WORKSPACE
        )
        written_while_held = await instance.store.list_entries(_WORKSPACE, topic)
        release.set()
        entries = await wait_for_progress(instance.store, _WORKSPACE, topic, 13)
        pool = await _pool(instance)

    assert finished == frozenset({topic})
    assert scheduled == {topic: 13}
    assert [entry.last_position for entry in written_while_held] == [8]
    assert [(e.first_position, e.last_position) for e in entries] == [(1, 8), (9, 10), (11, 13)]
    assert [(e.from_interaction_id, e.to_interaction_id) for e in entries[1:]] == [
        ("A-9", "A-10"),
        ("A-11", "A-13"),
    ]
    assert _prompt_turns(llm.calls[-1].messages[1]["content"]) == [11, 12, 13]
    assert "整理了第 9～10 轮" in llm.calls[-1].messages[1]["content"]
    assert topic not in pool


@pytest.mark.asyncio
async def test_topic_out_of_the_pool_gets_the_given_range_and_keeps_it_across_restart(tmp_path):
    llm = ScriptedLLMService(
        '{"entry": "开始评测"}',
        '{"entry": "两组实验初步显示提升"}',
        '{"entry": "发现两组实验读了旧缓存，需要重跑"}',
    )
    async with _instance(tmp_path, llm, pool_capacity=1) as instance:
        topic = await _submit(instance, "A", NEW_TOPIC, *range(1, 14))
        await _write(instance, topic, 1, 3)
        second = await _write(instance, topic, 4, 8)
        other = await _submit(instance, "B", NEW_TOPIC, 1)
        third = await _write(instance, topic, 9, 13)
        pool = await _pool(instance)

    assert pool == [other]
    assert (third.entry_number, third.first_position, third.last_position) == (3, 9, 13)
    assert _prompt_turns(llm.calls[2].messages[1]["content"]) == [9, 10, 11, 12, 13]

    (tmp_path / "topics" / workspace_directory_name(_WORKSPACE) / INDEX_FILE).unlink()
    async with _instance(tmp_path, ScriptedLLMService()) as instance:
        entries = await instance.store.list_entries(_WORKSPACE, topic)
        source = await instance.topics.bus.request(
            PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS,
            ((topic, third.first_position, third.last_position),),
            belong_to=_WORKSPACE,
        )

    assert entries[1:] == (second, third)
    first_turn, last_turn = source[0].interaction, source[-1].interaction
    assert (
        first_turn.interaction_id,
        last_turn.interaction_id,
        last_turn.turn_events[-1].sequence,
    ) == (third.from_interaction_id, third.to_interaction_id, third.to_event_seq)


@pytest.mark.asyncio
async def test_eviction_and_a_new_turn_during_writing_leave_the_material_unchanged(tmp_path):
    writing_started, release = asyncio.Event(), asyncio.Event()

    async def complete(messages, params):
        if 9 in _prompt_turns(messages[1]["content"]):
            writing_started.set()
            await release.wait()
        return '{"entry": "整理了这一段"}'

    llm = CallbackLLMService(complete=complete)
    async with _instance(tmp_path, llm, pool_capacity=1) as instance:
        topic = await _submit(instance, "A", NEW_TOPIC, *range(1, 14))
        await _write(instance, topic, 1, 8)
        writing = asyncio.create_task(_write(instance, topic, 9, 13))
        await asyncio.wait_for(writing_started.wait(), timeout=5)
        await _submit(instance, "B", NEW_TOPIC, 1)
        await _submit(instance, "A", topic, 14)
        release.set()
        entry = await writing
        entries = await instance.store.list_entries(_WORKSPACE, topic)

    assert (entry.first_position, entry.last_position, entry.to_interaction_id) == (9, 13, "A-13")
    assert _prompt_turns(llm.calls[-1].messages[1]["content"]) == [9, 10, 11, 12, 13]
    assert [item.last_position for item in entries] == [8, 13]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("last", "output", "stage", "retriable", "cause", "model_calls"),
    [
        (20, None, "material", False, ValueError, 1),
        (13, "这一段没有写成 JSON", "generation", True, JSONParseError, 2),
        (13, '{"entry": "   "}', "generation", True, JSONParseError, 2),
    ],
    ids=["range-beyond-the-last-turn", "unparsable-output", "blank-entry"],
)
async def test_failure_before_commit_keeps_the_coverage(
    tmp_path, last, output, stage, retriable, cause, model_calls
):
    llm = ScriptedLLMService('{"entry": "两组实验初步显示提升"}', *([output] if output else []))
    async with _instance(tmp_path, llm) as instance:
        topic = await _submit(instance, "A", NEW_TOPIC, *range(1, 14))
        await _write(instance, topic, 1, 8)
        with pytest.raises(ProgressAttemptError) as failed:
            await _write(instance, topic, 9, last)
        entries = await instance.store.list_entries(_WORKSPACE, topic)

    assert (failed.value.stage, failed.value.retriable) == (stage, retriable)
    assert type(failed.value.__cause__) is cause
    assert [item.last_position for item in entries] == [8]
    assert len(llm.calls) == model_calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "recorded_basis",
    [{"to_interaction_id": "other-8"}, {"to_event_seq": 5}],
    ids=["interaction-differs", "last-event-differs"],
)
async def test_previous_entry_that_does_not_match_the_timeline_is_not_continued(
    tmp_path, recorded_basis
):
    llm = ScriptedLLMService()
    async with _instance(tmp_path, llm) as instance:
        topic = await _submit(instance, "A", NEW_TOPIC, *range(1, 14))
        # 短期库与话题库分别恢复：第 1 条止于第 8 轮，记下的依据来自另一份时间线。
        restored = ProgressEntry.model_validate(
            {
                "topic_id": topic,
                "entry_number": 1,
                "text": "另一份时间线上的进展",
                "written_at": 1.0,
                "first_position": 1,
                "last_position": 8,
                "from_interaction_id": "A-1",
                "to_interaction_id": "A-8",
                "to_event_seq": 1,
                **recorded_basis,
            }
        )
        await instance.storage.append_entry(_WORKSPACE, restored)
        with pytest.raises(ProgressAttemptError) as failed:
            await _write(instance, topic, 9, 13)
        entries = await instance.store.list_entries(_WORKSPACE, topic)

    assert (failed.value.stage, failed.value.retriable) == ("material", False)
    assert isinstance(failed.value.__cause__, TopicConflictError)
    assert failed.value.__cause__.details["reason"] == "progress_timeline_mismatch"
    assert entries == (restored,)
    assert llm.calls == []


@pytest.mark.asyncio
async def test_matching_continuation_reads_the_previous_end_only_to_check_it(tmp_path):
    llm = ScriptedLLMService(
        '{"entry": "开始评测"}',
        '{"entry": "两组实验初步显示提升"}',
        '{"entry": "发现两组实验读了旧缓存，需要重跑"}',
    )
    async with _instance(tmp_path, llm) as instance:
        topic = await _submit(instance, "A", NEW_TOPIC, *range(1, 14))
        await _write(instance, topic, 1, 3)
        await _write(instance, topic, 4, 8)
        third = await _write(instance, topic, 9, 13)
        with pytest.raises(ProgressAttemptError) as failed:
            await _write(instance, topic, 9, 13)
        entries = await instance.store.list_entries(_WORKSPACE, topic)

    prompt = llm.calls[2].messages[1]["content"]
    assert "第 8 轮" not in prompt
    assert _prompt_turns(prompt) == [9, 10, 11, 12, 13]
    assert third.first_position == 9
    assert isinstance(failed.value.__cause__, TopicConflictError)
    assert failed.value.__cause__.details == {
        "reason": "progress_not_contiguous",
        "topic_id": topic,
        "recorded_until": 13,
    }
    assert [item.entry_number for item in entries] == [1, 2, 3]
    assert len(llm.calls) == 3


class _WrittenButUnconfirmed(SQLiteShortTermStorage):
    """追加照常写下，却报告结果不明；按编号回读也失败。"""

    async def append_entry(self, belong_to, entry) -> None:
        await super().append_entry(belong_to, entry)
        raise StorageWriteError("commit not confirmed")

    async def get_entry(self, belong_to, topic_id, entry_number):
        raise StorageReadError(details={"stage": "read"})


@pytest.mark.asyncio
async def test_a_commit_written_but_not_confirmed_is_not_written_again_after_a_restart(tmp_path):
    llm = ScriptedLLMService('{"entry": "整理了第 1～13 轮"}')
    async with _instance(tmp_path, llm, storage_type=_WrittenButUnconfirmed) as instance:
        topic = await _submit(instance, "A", NEW_TOPIC, *range(1, 14))
        with pytest.raises(ProgressAttemptError) as failed:
            await _write(instance, topic, 1, 13)

    # 重启后没有可用的模型结果：再调用模型就会失败。
    async with _instance(tmp_path, ScriptedLLMService()) as instance:
        perception = PerceptionFamiliar(
            bus=instance.topics.bus,
            engine=MemoryPerceptionEngine(PerceptionEngineConfig()),
            perception=MemoryPerceptionConfig(),
        )
        finished = await perception.check_topics(
            _WORKSPACE, {topic: 13}, observed_at=time.time() + 3600
        )
        entries = await instance.store.list_entries(_WORKSPACE, topic)

    assert (failed.value.stage, failed.value.retriable) == ("commit", False)
    assert isinstance(failed.value.__cause__, StorageReadError)
    assert finished == frozenset({topic})
    assert [(entry.first_position, entry.last_position) for entry in entries] == [(1, 13)]


def _scanning(instance: _Instance, clock: FakeClock) -> PerceptionFamiliar:
    """以 ``clock`` 为观察时刻的感知使魔：停顿 1,800 秒、积量 32,768。"""
    return PerceptionFamiliar(
        bus=instance.topics.bus,
        engine=MemoryPerceptionEngine(PerceptionEngineConfig()),
        perception=MemoryPerceptionConfig(
            progress_record_after_seconds=1800, progress_record_after_tokens=32768
        ),
        clock=clock,
    )


async def _receive(services: OpenTopicServices, interaction_id: str, target: str) -> str:
    result = await services.submissions.submit_interaction(
        identity_scope=_SCOPE,
        interaction=make_interaction(interaction_id, f"{interaction_id} 的问题", "回答"),
        target_topic_id=target,
        origin="workspace_port",
    )
    return result.topic_id


async def _evict(services: OpenTopicServices, interaction_id: str) -> None:
    """新开一个空话题，把容量为 1 的话题池中原来的话题挤出去。"""
    await services.topics.prepare_topic(
        identity_scope=_SCOPE,
        interaction_id=interaction_id,
        target_topic_id=NEW_TOPIC,
        user_message="另一件事",
    )


@pytest.mark.asyncio
async def test_a_backlog_found_after_enabling_short_term_is_split_by_its_past_pauses(tmp_path):
    """短期停用时 A 收到四轮，第 2、3 轮之间停了一小时，之后被换出池外。启用短期记忆后不再有新请求。"""
    clock = FakeClock()
    async with open_topic_services(tmp_path / "topics", pool_capacity=1, clock=clock) as services:
        topic = await _receive(services, "A-1", NEW_TOPIC)
        for interaction_id, pause in (("A-2", 60), ("A-3", 3600), ("A-4", 60)):
            clock.now += pause
            await _receive(services, interaction_id, topic)
        await _evict(services, "E-1")

    llm = ScriptedLLMService('{"entry": "第一段"}', '{"entry": "第二段"}')
    async with _instance(tmp_path, llm, pool_capacity=1, clock=clock) as instance:
        perception = _scanning(instance, clock)
        clock.now += 600
        first = await perception.scan()
        await wait_for_progress(instance.store, _WORKSPACE, topic, 2)
        again = await perception.scan()
        clock.now += 1800
        second = await perception.scan()
        entries = await wait_for_progress(instance.store, _WORKSPACE, topic, 4)
        clock.now += 3600
        after = await perception.scan()
        pool = await _pool(instance)

    assert (first, again, second, after) == ([], [], [topic], [])
    assert [(e.first_position, e.last_position) for e in entries] == [(1, 2), (3, 4)]
    assert len(llm.calls) == 2
    assert topic not in pool


@pytest.mark.asyncio
async def test_a_restart_mid_writing_continues_from_the_actual_gap(tmp_path):
    """第 1～2 轮写成；第 3～4 轮接纳之后写作在等模型，这时收到第 5 轮（距第 4 轮一小时），A 被换出，
    随即重启。重启后从第 3 轮接续：第 3～4 轮没有写成，按当时的停顿与第 5 轮分开写。"""
    clock = FakeClock()
    writing_third = asyncio.Event()

    async def complete(messages, params):
        turns = _prompt_turns(messages[1]["content"])
        if turns[0] == 3:
            writing_third.set()
            await asyncio.Event().wait()
        return f'{{"entry": "整理了第 {turns[0]}～{turns[-1]} 轮"}}'

    llm = CallbackLLMService(complete=complete)
    async with _instance(tmp_path, llm, pool_capacity=1, clock=clock) as instance:
        perception = _scanning(instance, clock)
        topic = await _submit(instance, "A", NEW_TOPIC, 1, 2)
        clock.now += 3600
        await perception.scan()
        await wait_for_progress(instance.store, _WORKSPACE, topic, 2)
        await _submit(instance, "A", topic, 3, 4)
        clock.now += 3600
        await perception.scan()
        await asyncio.wait_for(writing_third.wait(), timeout=5)
        await _submit(instance, "A", topic, 5)
        await _evict(instance.topics, "E-1")

    llm = ScriptedLLMService('{"entry": "整理了第 3～4 轮"}', '{"entry": "整理了第 5 轮"}')
    async with _instance(tmp_path, llm, pool_capacity=1, clock=clock) as instance:
        clock.now += 3600
        settled = await _scanning(instance, clock).scan()
        entries = await wait_for_progress(instance.store, _WORKSPACE, topic, 5)
        pool = await _pool(instance)
        received = await _receive(instance.topics, "A-6", topic)

    assert settled == [topic]
    assert [(e.first_position, e.last_position) for e in entries] == [(1, 2), (3, 4), (5, 5)]
    assert [_prompt_turns(call.messages[1]["content"]) for call in llm.calls] == [[3, 4], [5]]
    assert topic not in pool
    assert received == topic


class _HeldCommit(SQLiteShortTermStorage):
    """第 9～13 轮的追加在 ``hold_at`` 处停到 ``release``：``append`` 停在写下之前；``confirm`` 写下之后
    报告结果不明，停在按编号回读之前。停住时设 ``held``。"""

    hold_at: str = ""

    def __init__(self, path) -> None:
        super().__init__(path)
        self.held = asyncio.Event()
        self.release = asyncio.Event()

    async def _hold(self) -> None:
        self.held.set()
        await self.release.wait()

    async def append_entry(self, belong_to, entry) -> None:
        if entry.first_position == 9 and self.hold_at == "append":
            await self._hold()
        await super().append_entry(belong_to, entry)
        if entry.first_position == 9 and self.hold_at == "confirm":
            raise StorageWriteError("commit not confirmed")

    async def get_entry(self, belong_to, topic_id, entry_number):
        if self.hold_at == "confirm":
            await self._hold()
        return await super().get_entry(belong_to, topic_id, entry_number)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("moment", "written_at_stop"),
    [("model", False), ("append", True), ("confirm", True)],
    ids=["waiting-for-the-model", "committing", "confirming-the-commit"],
)
async def test_stopping_while_turns_9_to_13_are_written_leaves_exactly_one_entry_after_a_restart(
    tmp_path, moment, written_at_stop
):
    """A 已写到第 8 轮；第 9～13 轮停够一小时，划成一批交给短期记忆，写到 ``moment`` 时关停，再重启检查。"""
    clock = FakeClock()
    asking = asyncio.Event()

    async def complete(messages, params):
        if _prompt_turns(messages[1]["content"])[0] == 9 and moment == "model":
            asking.set()
            await asyncio.Event().wait()
        return '{"entry": "整理了这一段"}'

    async with AsyncExitStack() as stack:
        instance = await stack.enter_async_context(
            _instance(
                tmp_path,
                CallbackLLMService(complete=complete),
                storage_type=_HeldCommit,
                clock=clock,
            )
        )
        instance.storage.hold_at = moment
        topic = await _submit(instance, "A", NEW_TOPIC, *range(1, 9))
        first = await _write(instance, topic, 1, 8)
        await _submit(instance, "A", topic, *range(9, 14))
        clock.now += 3600
        await _scanning(instance, clock).scan()
        reached = asking if moment == "model" else instance.storage.held
        await asyncio.wait_for(reached.wait(), timeout=5)

        stopping = asyncio.create_task(stack.aclose())
        if written_at_stop:
            for _ in range(10):
                await asyncio.sleep(0)
            assert not stopping.done()
            assert instance.store.opened
            instance.storage.release.set()
        await asyncio.wait_for(stopping, timeout=5)

    reopened = SQLiteShortTermStorage(tmp_path / "short_term.db")
    await reopened.initialize()
    left = await reopened.list_entries(_WORKSPACE, topic)
    await reopened.close()

    # 已经写成时重启后没有可用的模型结果：再生成一次就会失败。
    llm = ScriptedLLMService(*([] if written_at_stop else ['{"entry": "补上的一段"}']))
    async with _instance(tmp_path, llm, clock=clock) as instance:
        settled = await _scanning(instance, clock).scan()
        entries = await wait_for_progress(instance.store, _WORKSPACE, topic, 13)

    assert [entry.last_position for entry in left] == ([8, 13] if written_at_stop else [8])
    assert settled == [topic]
    assert [(e.first_position, e.last_position) for e in entries] == [(1, 8), (9, 13)]
    assert entries[0] == left[0] == first
    assert len(llm.calls) == (0 if written_at_stop else 1)


@pytest.mark.asyncio
async def test_entries_are_read_by_number_over_the_bus_and_again_after_restarting_without_a_writer(
    tmp_path, monkeypatch
):
    """A 写成前三条进展，第 4 条（第 14 轮）写作时模型暂缓作答。读末条先得第 3 条、写成后得第 4 条，按编号
    读第 3 条仍是原记录。A 换出池外后不配置写作者重启：读回相同条目，读取不改变话题池、只走读取路由，提交
    任务按缺少写作者拒绝。"""
    writing_fourth, release = asyncio.Event(), asyncio.Event()

    async def complete(messages, params):
        turns = _prompt_turns(messages[1]["content"])
        if turns[0] == 14:
            writing_fourth.set()
            await release.wait()
        return f'{{"entry": "整理了第 {turns[0]}～{turns[-1]} 轮"}}'

    llm = CallbackLLMService(complete=complete)
    async with _instance(tmp_path, llm, pool_capacity=1) as instance:
        topic = await _submit(instance, "A", NEW_TOPIC, *range(1, 15))
        await _write(instance, topic, 1, 3)
        await _write(instance, topic, 4, 8)
        third = await _write(instance, topic, 9, 13)
        await instance.topics.bus.request(
            PatchouliLocalRoutes.SHORT_TERM_SUBMIT_PROGRESS_TASKS,
            (
                ProgressTask(
                    belong_to=_WORKSPACE, topic_id=topic, first_position=14, last_position=14
                ),
            ),
        )
        await asyncio.wait_for(writing_fourth.wait(), timeout=5)
        latest_while_writing = await _read(instance, topic, first_entry=-1)
        release.set()
        written = await wait_for_progress(instance.store, _WORKSPACE, topic, 14)
        latest = await _read(instance, topic, first_entry=-1)
        third_by_number = await _read(instance, topic, first_entry=3, last_entry=3)
        other = await _submit(instance, "B", NEW_TOPIC, 1)
        pool_before_restart = await _pool(instance)

    assert latest_while_writing == (third,)
    assert latest == written[3:]
    assert third_by_number == (third,)
    assert pool_before_restart == [other]

    async with _instance(tmp_path, None, pool_capacity=1) as instance:
        bus = instance.topics.bus
        pool_before = await _pool(instance)
        requested = []
        request = bus.request

        async def recording_request(route, *args, **kwargs):
            requested.append(route)
            return await request(route, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(bus, "request", recording_request)
            entries = await _read(instance, topic)
            third_after_restart = await _read(instance, topic, first_entry=3, last_entry=3)
        pool_after = await _pool(instance)
        with pytest.raises(ResourceUnavailableError) as refused:
            await bus.request(
                PatchouliLocalRoutes.SHORT_TERM_SUBMIT_PROGRESS_TASKS,
                (
                    ProgressTask(
                        belong_to=_WORKSPACE, topic_id=topic, first_position=15, last_position=15
                    ),
                ),
            )

    assert entries == written
    assert third_after_restart == (third,)
    assert requested == [PatchouliLocalRoutes.SHORT_TERM_READ_ENTRIES] * 2
    assert topic not in pool_after
    assert pool_after == pool_before
    assert refused.value.details["reason"] == "short_term_writer_unavailable"
