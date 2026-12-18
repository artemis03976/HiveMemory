"""按指定整轮范围写一条进展的集成测试。

驱动真实组件协作：
    本地总线（生产局部路由表 + 短期写作绑定）→ ShortTermFamiliar → 话题系统（TopicFamiliar →
    TopicRuntime → 临时目录中的话题库）与短期库（临时目录中的 SQLite）；写作者的模型是可控的替身，
    不配置命名模型。

保护的契约：
- 话题不在池中也能写：只取指定的几轮，写作不把话题放回池中；写作中话题被换出、收到新的一轮，都不改变
  已经取到的材料；
- 重启并重建话题索引后，已有进展原样保留，每条凭话题与编号就能核对它覆盖的原文；
- 取材失败、模型输出不合格或正文为空时，不改动已有进展，取材失败不调用模型；
- 接续处那一轮的交互标识或末事件序号与上一条记下的依据不符时拒绝接续，不调用模型；相符时这一轮只用于
  核对，不进入提示词和新条目的范围；写成之后重交同一范围以冲突拒绝，带回实际覆盖到的位置。
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest

from hivememory.config.patchouli import GenerationTranscriptConfig
from hivememory.core.errors import TopicConflictError
from hivememory.core.models import ProgressEntry
from hivememory.engines.perception import TopicWriter
from hivememory.memory_library.short_term import ShortTermMemoryStore, SQLiteShortTermStorage
from hivememory.memory_library.topics.store import INDEX_FILE
from hivememory.memory_library.topics.stores import workspace_directory_name
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.runtime.route_bindings import build_short_term_route_bindings
from hivememory.patchouli.services.short_term import ShortTermFamiliar
from hivememory.patchouli.topics.state import NEW_TOPIC
from hivememory.utils.json_parser import JSONParseError
from tests.helpers.llm import DEFAULT_LLM_PARAMS, CallbackLLMService, ScriptedLLMService
from tests.helpers.sessions import make_interaction
from tests.helpers.topics import OpenTopicServices, open_topic_services
from tests.helpers.workspace import make_identity_scope

_SCOPE = make_identity_scope(user_id="u1", agent_id="a1", workspace_id="main_workspace")
_WORKSPACE = _SCOPE.workspace_identity


@dataclass(frozen=True)
class _Instance:
    topics: OpenTopicServices
    store: ShortTermMemoryStore
    storage: SQLiteShortTermStorage


@asynccontextmanager
async def _instance(root: Path, llm, *, pool_capacity: int = 8) -> AsyncIterator[_Instance]:
    """隔离实例：话题库在 ``root / "topics"``，短期库在 ``root / "short_term.db"``，写作路由挂在
    话题服务的局部总线上。"""
    storage = SQLiteShortTermStorage(root / "short_term.db")
    await storage.initialize()
    try:
        async with open_topic_services(root / "topics", pool_capacity=pool_capacity) as topics:
            store = ShortTermMemoryStore(storage)
            writer = TopicWriter(
                llm,
                DEFAULT_LLM_PARAMS,
                timeout_seconds=60,
                transcript_config=GenerationTranscriptConfig(),
            )
            familiar = ShortTermFamiliar(store=store, topic_writer=writer, bus=topics.bus)
            for route, handler in build_short_term_route_bindings(familiar):
                topics.bus.register(route, handler)
            yield _Instance(topics=topics, store=store, storage=storage)
    finally:
        await storage.close()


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
    return await instance.topics.bus.request(
        PatchouliLocalRoutes.SHORT_TERM_WRITE_PROGRESS_ENTRY,
        topic_id,
        first,
        last,
        belong_to=_WORKSPACE,
    )


async def _pool(instance: _Instance) -> list[str]:
    snapshots = await instance.topics.topics.list_active_topics(identity_scope=_SCOPE)
    return [snapshot.topic_id for snapshot in snapshots]


def _prompt_turns(prompt: str) -> list[int]:
    return [int(number) for number in re.findall(r"^\[Turn (\d+)\]", prompt, re.MULTILINE)]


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
    ("last", "output", "error", "model_calls"),
    [
        (20, None, ValueError, 1),
        (13, "这一段没有写成 JSON", JSONParseError, 2),
        (13, '{"entry": "   "}', ValueError, 2),
    ],
    ids=["range-beyond-the-last-turn", "unparsable-output", "blank-entry"],
)
async def test_failure_before_commit_keeps_the_coverage(tmp_path, last, output, error, model_calls):
    llm = ScriptedLLMService('{"entry": "两组实验初步显示提升"}', *([output] if output else []))
    async with _instance(tmp_path, llm) as instance:
        topic = await _submit(instance, "A", NEW_TOPIC, *range(1, 14))
        await _write(instance, topic, 1, 8)
        with pytest.raises(error):
            await _write(instance, topic, 9, last)
        entries = await instance.store.list_entries(_WORKSPACE, topic)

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
        with pytest.raises(TopicConflictError) as raised:
            await _write(instance, topic, 9, 13)
        entries = await instance.store.list_entries(_WORKSPACE, topic)

    assert raised.value.details["reason"] == "progress_timeline_mismatch"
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
        with pytest.raises(TopicConflictError) as raised:
            await _write(instance, topic, 9, 13)
        entries = await instance.store.list_entries(_WORKSPACE, topic)

    prompt = llm.calls[2].messages[1]["content"]
    assert "第 8 轮" not in prompt
    assert _prompt_turns(prompt) == [9, 10, 11, 12, 13]
    assert third.first_position == 9
    assert raised.value.details == {
        "reason": "progress_not_contiguous",
        "topic_id": topic,
        "recorded_until": 13,
    }
    assert [item.entry_number for item in entries] == [1, 2, 3]
    assert len(llm.calls) == 3
