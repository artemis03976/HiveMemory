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
  话题照常接收新的一轮。
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest

from hivememory.config.patchouli import (
    GenerationTranscriptConfig,
    MemoryPerceptionConfig,
    PerceptionEngineConfig,
)
from hivememory.core.errors import StorageReadError, StorageWriteError, TopicConflictError
from hivememory.core.models import ProgressEntry, ProgressTask
from hivememory.engines.perception import MemoryPerceptionEngine, TopicWriter
from hivememory.memory_library.short_term import ShortTermMemoryStore, SQLiteShortTermStorage
from hivememory.memory_library.topics.store import INDEX_FILE
from hivememory.memory_library.topics.stores import workspace_directory_name
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.services.perception import PerceptionFamiliar
from hivememory.patchouli.services.short_term import ShortTermFamiliar
from hivememory.patchouli.short_term.runtime import ProgressAttemptError, ShortTermRuntime
from hivememory.patchouli.topics.state import NEW_TOPIC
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
    """隔离实例：话题库在 ``root / "topics"``，短期库在 ``root / "short_term.db"``；短期运行时随
    实例启停，短期路由与消费者按生产的局部路由表装配。另给一个同样装配的短期使魔，直接写成一项。"""
    storage = storage_type(root / "short_term.db")
    writer = TopicWriter(
        llm, DEFAULT_LLM_PARAMS, timeout_seconds=60, transcript_config=GenerationTranscriptConfig()
    )
    short_term = ShortTermRuntime(storage)
    await short_term.start()
    try:
        async with open_topic_services(
            root / "topics",
            pool_capacity=pool_capacity,
            short_term_runtime=short_term,
            short_term_writer=writer,
            clock=clock,
        ) as topics:
            familiar = ShortTermFamiliar(
                runtime=short_term, store=short_term.store, topic_writer=writer, bus=topics.bus
            )
            yield _Instance(
                topics=topics, store=short_term.store, storage=storage, familiar=familiar
            )
    finally:
        await short_term.close()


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


async def _pool(instance: _Instance) -> list[str]:
    snapshots = await instance.topics.topics.list_active_topics(identity_scope=_SCOPE)
    return [snapshot.topic_id for snapshot in snapshots]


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
