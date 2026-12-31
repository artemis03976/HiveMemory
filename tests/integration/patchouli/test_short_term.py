"""独立运行的 Patchouli 按给定范围写一条进展：经真实的局部总线取已有进展与这段原文，真实的馆长调用
模型，写进真实的进展库。

只开话题、短期与写作，不开感知；模型服务换成按预置回复作答的替身，其余组件都是生产实现。
"""

from __future__ import annotations

import asyncio
import logging
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest

from hivememory.components.bus.async_bus import AsyncSystemBus
from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.config.patchouli import PatchouliConfig
from hivememory.core.constants import NEW_TOPIC
from hivememory.core.errors import (
    ModelContextWindowExceededError,
    ModelProviderError,
    TopicConflictError,
)
from hivememory.core.models.model_definition import ModelSelection
from hivememory.i18n import get_progress_record_prompt_text
from hivememory.infrastructure.llm.base import BaseLLMService, LLMRequestParams, LLMTool
from hivememory.memory_library.short_term.models import ProgressEntry
from hivememory.memory_library.short_term.store import ShortTermMemoryStore
from hivememory.memory_library.topics.store import TopicStore
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes as R
from hivememory.patchouli.contracts.progress_tasks import ProgressTask
from hivememory.patchouli.system import PatchouliSystem
from hivememory.utils.json_parser import JSONParseError
from tests.helpers.llm import CallbackLLMService, ScriptedLLMService
from tests.helpers.topics import make_interaction
from tests.helpers.workspace import make_workspace_identity

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

HERE = make_workspace_identity()

# 配置里的模型选择，以及按它解析、要求 JSON 输出之后交给模型服务的请求参数。
SELECTION = ModelSelection(model_id="writer", temperature=0.3, max_tokens=4096)
WRITER_PARAMS = LLMRequestParams(
    model="provider/writer", temperature=0.3, max_tokens=4096, json_output=True
)


def _resolve(selection: ModelSelection) -> LLMRequestParams:
    return LLMRequestParams(
        model=f"provider/{selection.model_id}",
        temperature=selection.temperature,
        max_tokens=selection.max_tokens,
        tools=(LLMTool(name="lookup", description="查询", parameters={"type": "object"}),),
    )


@pytest.fixture
def running(tmp_path):
    """启动一次只开话题、短期与写作的实例，结束时停止；``timeout`` 是一次模型调用的时限。"""

    @asynccontextmanager
    async def run(llm: BaseLLMService, *, timeout: float = 60) -> AsyncIterator[AsyncSystemBus]:
        config = PatchouliConfig.model_validate(
            {
                "llm": SELECTION.model_dump(),
                "topics": {"enabled": True},
                "short_term": {
                    "enabled": True,
                    "generation_enabled": True,
                    "generation_timeout_seconds": timeout,
                },
                "memory_library": {
                    "topics": {"root_dir": str(tmp_path / "topics")},
                    "short_term": {"db_path": str(tmp_path / "short_term" / "progress.db")},
                },
            }
        )
        system = PatchouliSystem(
            config=config, global_bus=GlobalSystemBus(), llm_service=llm, resolve_model=_resolve
        )
        await system.start()
        try:
            yield system.local_bus
        finally:
            await system.stop()

    return run


@pytest.fixture
def reads(monkeypatch) -> Counter[str]:
    """数出写作读取已有进展与整轮原文的次数，读取照常进行。"""
    counted: Counter[str] = Counter()
    for owner, name in ((ShortTermMemoryStore, "list_entries"), (TopicStore, "get_interactions")):
        original = getattr(owner, name)

        def counting(self, *args, _original=original, _name=name, **kwargs):
            counted[_name] += 1
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(owner, name, counting)
    return counted


async def _deliver(bus: AsyncSystemBus, turns: int) -> str:
    """在新话题里写进第 1 至 ``turns`` 轮，第 n 轮的交互是 ``an``、用户问 “问题n”。返回话题。"""
    topic_id = NEW_TOPIC
    for n in range(1, turns + 1):
        receipt = await bus.request(
            R.TOPIC_RECEIVE,
            belong_to=HERE,
            requested_topic_id=topic_id,
            interaction=make_interaction(f"a{n}", f"问题{n}"),
        )
        topic_id = receipt.topic_id
    return topic_id


async def _write(bus: AsyncSystemBus, topic_id: str, first: int, last: int) -> ProgressEntry:
    return await bus.request(
        R.SHORT_TERM_WRITE_PROGRESS,
        task=ProgressTask(
            belong_to=HERE, topic_id=topic_id, first_position=first, last_position=last
        ),
    )


async def _covered(bus: AsyncSystemBus, topic_id: str) -> int:
    positions = await bus.request(
        R.SHORT_TERM_LAST_POSITIONS, belong_to=HERE, topic_ids=(topic_id,)
    )
    return positions[topic_id]


def _user_prompt(previous: str, *positions: int) -> str:
    turns = "\n\n".join(f"[Turn {n}]\n[User]: 问题{n}\n[Assistant]: 回答" for n in positions)
    return f"[旧进展记录]\n{previous}\n\n[新交互记录原文]\n{turns}"


async def test_each_entry_is_written_from_the_entries_before_it_and_its_own_turns(running):
    """第一条以占位说明作背景，之后每条以此前全部进展的正文作背景；模型只看到各自范围的整轮，请求参数
    保留所选模型的生成参数，去掉工具并要求 JSON 输出。正文去掉首尾空白，编号、范围与首末依据由写进的原文确定。"""
    llm = ScriptedLLMService(
        '{"entry": "  第一条  "}', '```json\n{"entry": "第二条"}\n```', '{"entry": "第三条"}'
    )

    async with running(llm) as bus:
        a = await _deliver(bus, 6)
        written = [await _write(bus, a, first, first + 1) for first in (1, 3, 5)]
        covered = await _covered(bus, a)

    system = {"role": "system", "content": get_progress_record_prompt_text("system_prompt")}
    assert [call.messages for call in llm.calls] == [
        [system, {"role": "user", "content": _user_prompt("暂无", 1, 2)}],
        [system, {"role": "user", "content": _user_prompt("- 第一条", 3, 4)}],
        [system, {"role": "user", "content": _user_prompt("- 第一条\n\n- 第二条", 5, 6)}],
    ]
    assert [call.params for call in llm.calls] == [WRITER_PARAMS] * 3
    assert [
        (e.entry_number, e.text, e.first_position, e.last_position, e.from_interaction_id)
        + (e.to_interaction_id, e.to_event_seq)
        for e in written
    ] == [
        (1, "第一条", 1, 2, "a1", "a2", 1),
        (2, "第二条", 3, 4, "a3", "a4", 1),
        (3, "第三条", 5, 6, "a5", "a6", 1),
    ]
    assert covered == 6


async def test_written_entries_are_read_back_by_number(running):
    """按编号闭区间读回写成的条目：不设限得到全部，-1 是末条，超出已有编号的落空。"""
    llm = ScriptedLLMService('{"entry": "第一条"}', '{"entry": "第二条"}')

    async with running(llm) as bus:
        a = await _deliver(bus, 2)
        written = (await _write(bus, a, 1, 1), await _write(bus, a, 2, 2))
        listed = {
            ends: await bus.request(
                R.SHORT_TERM_LIST_ENTRIES,
                belong_to=HERE,
                topic_id=a,
                first_entry=ends[0],
                last_entry=ends[1],
            )
            for ends in ((None, None), (-1, -1), (2, 2), (3, None))
        }

    assert listed == {
        (None, None): written,
        (-1, -1): written[1:],
        (2, 2): written[1:],
        (3, None): (),
    }


async def test_an_attempt_calls_the_model_once_and_reads_each_source_once(running, reads):
    """提供商失败不在写作内部重试：这次尝试原样失败、不写入；调用方再请求一次才写成。每次尝试只调用
    一次模型，已有进展与这段原文各读一次。"""
    llm = ScriptedLLMService(ModelProviderError("rate limited"), '{"entry": "第 1～2 轮"}')

    async with running(llm) as bus:
        a = await _deliver(bus, 2)
        reads.clear()
        with pytest.raises(ModelProviderError, match="rate limited"):
            await _write(bus, a, 1, 2)
        failed = (len(llm.calls), dict(reads), await _covered(bus, a))

        entry = await _write(bus, a, 1, 2)

    assert failed == (1, {"list_entries": 1, "get_interactions": 1}, 0)
    assert (len(llm.calls), dict(reads)) == (2, {"list_entries": 2, "get_interactions": 2})
    assert (entry.entry_number, entry.text) == (1, "第 1～2 轮")


async def _answer_late(messages, params):
    """合格的回复，但远在一次调用的时限之后才到；没有时限时这次写作会写成。"""
    await asyncio.sleep(5)
    return '{"entry": "迟到的进展"}'


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        pytest.param(
            ModelContextWindowExceededError("too long"),
            ModelContextWindowExceededError,
            id="context-window",
        ),
        pytest.param(_answer_late, TimeoutError, id="timeout"),
        pytest.param('{"entry": " \\n "}', JSONParseError, id="blank-entry"),
        pytest.param("这一段的进展", JSONParseError, id="not-json"),
        pytest.param('{"text": "这一段的进展"}', JSONParseError, id="wrong-structure"),
    ],
)
async def test_a_failed_generation_writes_nothing_and_keeps_its_error(running, reply, error):
    llm = CallbackLLMService(complete=reply) if callable(reply) else ScriptedLLMService(reply)

    async with running(llm, timeout=0.05) as bus:
        a = await _deliver(bus, 2)
        with pytest.raises(error):
            await _write(bus, a, 1, 2)
        assert await _covered(bus, a) == 0


async def test_a_rejected_reply_stays_out_of_the_logs(running, caplog):
    """不合输出结构的回复只随异常交回，调试日志里没有模型写出的字段。"""
    caplog.set_level(logging.DEBUG)
    llm = ScriptedLLMService('{"entry": ["MARKER-7f3a"]}')

    async with running(llm) as bus:
        a = await _deliver(bus, 1)
        with pytest.raises(JSONParseError):
            await _write(bus, a, 1, 1)

    assert "MARKER-7f3a" not in caplog.text


async def test_a_task_that_skips_unwritten_turns_is_refused_before_reading_or_calling(
    running, reads
):
    """进展写到第 8 轮时直接交来第 11～13 轮：模型会缺第 9～10 轮的背景，不读原文、不调用模型就拒绝。"""
    llm = ScriptedLLMService('{"entry": "第 1～8 轮"}')

    async with running(llm) as bus:
        a = await _deliver(bus, 13)
        await _write(bus, a, 1, 8)
        reads.clear()
        with pytest.raises(TopicConflictError) as caught:
            await _write(bus, a, 11, 13)
        covered = await _covered(bus, a)

    assert caught.value.details == {"reason": "progress_not_contiguous", "recorded_until": 8}
    assert (len(llm.calls), reads["get_interactions"], covered) == (1, 0, 8)


async def test_a_range_taken_while_the_model_was_writing_is_refused_at_the_append(running):
    """同一段的两次写作都在模型调用之前通过了核对；先写成的一条占住末端，后一条追加时拒绝，不重复写入。"""
    answer = asyncio.Event()

    async def wait_for_answer(messages, params):
        await answer.wait()
        return '{"entry": "第 1～2 轮"}'

    llm = CallbackLLMService(complete=wait_for_answer)

    async with running(llm) as bus:
        a = await _deliver(bus, 2)
        writes = [asyncio.create_task(_write(bus, a, 1, 2)) for _ in range(2)]
        async with asyncio.timeout(5):
            while len(llm.calls) < 2:
                await asyncio.sleep(0)
        answer.set()
        first, second = await asyncio.gather(*writes, return_exceptions=True)
        covered = await _covered(bus, a)

    assert isinstance(first, ProgressEntry) and first.entry_number == 1
    assert isinstance(second, TopicConflictError)
    assert second.details == {"reason": "progress_not_contiguous", "recorded_until": 2}
    assert covered == 2
