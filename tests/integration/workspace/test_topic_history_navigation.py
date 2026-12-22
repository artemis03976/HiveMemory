"""只凭话题句柄浏览话题历史并找到依据。

真实协作：操作入口、actor API 授权、读取视图、全局总线、Patchouli 话题服务、话题运行时与临时目录中的
话题库；读取结果经两个入口共用的读取编译交付。测试只沿结果中给出的目标继续读，不自行推算轮号。
保护的契约：
- 只给话题句柄，从打开开始沿“更早”与节选中的单轮目标就能到达一轮没有问答、只有工具调用的原文，
  并能直接读到其中的事件；
- 从末轮向前翻到首轮、再向后翻回末轮，相邻范围首尾相接、不重叠、不漏轮；
- 原文放不下时沿续读目标继续读，每次都得到新的轮次，最终覆盖所请求的整个范围；
- 追加新轮次、话题被换出池外与重启都不改变已有范围与事件的材料，读取不改变话题池。
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager

import pytest

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.core.models import Interaction, TurnEvent
from hivememory.engines.memory_compiler import MemoryCompiler, compile_read_results
from hivememory.i18n import set_language
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.patchouli.services.topics import NEW_TOPIC
from hivememory.workspace.capability.actor.agent_profiles import ActorAgentService
from hivememory.workspace.capability.actor.memory import ActorMemoryService
from hivememory.workspace.capability.operations import WorkspaceOperationEntry
from hivememory.workspace.contracts import ResolveReferencesRequest
from tests.helpers.sessions import make_interaction
from tests.helpers.topics import OpenTopicServices, open_topic_services
from tests.helpers.workspace import (
    make_access_composition,
    make_actor_access_record,
    make_identity_scope,
    make_workspace_read_view,
)

_OWN = make_identity_scope()

Read = Callable[[str], Awaitable[str]]


@pytest.fixture(autouse=True)
def english():
    set_language("en")
    yield
    set_language("zh")


@asynccontextmanager
async def _topic_reader(
    root, *, pool_capacity: int = 8
) -> AsyncIterator[tuple[OpenTopicServices, Read]]:
    """经真实操作入口读一个目标，交回与两个入口相同的编译文本。"""
    bus = GlobalSystemBus()
    runtime = make_workspace_read_view(global_bus=bus)
    composition = make_access_composition([make_actor_access_record()])
    thread = (await composition.authenticate_main_thread(process_id="history")).handle
    entry = WorkspaceOperationEntry(
        ActorMemoryService(
            bus,
            operation_authorizer=composition.authorizer,
            memory_reader=runtime.memory,
            threads=composition.threads,
        ),
        agent=ActorAgentService(
            operation_authorizer=composition.authorizer, profile_reader=runtime.profiles
        ),
        threads=composition.threads,
    )
    compiler = MemoryCompiler()

    async def read(target: str) -> str:
        results = await entry.execute(ResolveReferencesRequest((target,)), thread=thread)
        blocks, unresolved = compile_read_results(compiler, results)
        assert unresolved == []
        (text,) = blocks
        return text

    try:
        async with open_topic_services(root, pool_capacity=pool_capacity) as services:
            bus.register(PatchouliRoutes.TOPIC_READ_HISTORY, services.topics.read_history)
            yield services, read
    finally:
        runtime.close()
        composition.gateway.close()


async def _topic_with(services: OpenTopicServices, turns: Sequence[Interaction]) -> str:
    """把各轮依次交给同一个新话题，交回话题标识。"""
    topic_id = NEW_TOPIC
    for turn in turns:
        submitted = await services.submissions.submit_interaction(
            identity_scope=_OWN, interaction=turn, target_topic_id=topic_id, origin="workspace_port"
        )
        topic_id = submitted.topic_id
    return topic_id


def _target_after(label: str, text: str) -> str | None:
    found = re.search(rf"^{label}  (\S+)$", text, re.MULTILINE)
    return None if found is None else found.group(1)


def _shown_turns(text: str) -> list[int]:
    return [int(n) for n in re.findall(r"^Turn (\d+) · ", text, re.MULTILINE)]


@pytest.mark.asyncio
async def test_a_reader_with_only_the_topic_handle_follows_targets_to_the_tool_result(tmp_path):
    """第 24 轮没有问答，只有一次成功的工具调用，结果却说 B 组测试失败，随后这一轮被取消。读者从
    打开话题起只沿结果中的目标读，三次读取到达这一轮的原文，并能直接读到那个事件。"""
    evaluation = make_interaction(
        "i24",
        outcome="cancelled",
        turn_events=(
            TurnEvent(
                kind="tool_call",
                sequence=7,
                content="",
                action_id="c7",
                tool_name="evaluate",
                status="success",
                result="group B tests failed",
            ),
        ),
    )
    turns = [make_interaction(f"i{n}", f"step {n}", "continue") for n in range(1, 24)]
    turns += [evaluation] + [make_interaction(f"i{n}", f"step {n}", "ok") for n in range(25, 29)]

    async with _topic_reader(tmp_path / "topics") as (services, read):
        topic = await _topic_with(services, turns)
        path = [f"topic:{topic}"]
        text = await read(path[-1])
        while "Tools  evaluate×1" not in text:
            path.append(_target_after("Earlier", text))
            text = await read(path[-1])
        excerpt = next(block for block in text.split("\n\n") if "Tools  evaluate×1" in block)
        path.append(excerpt.splitlines()[0].rsplit("  ", 1)[1])
        original = await read(path[-1])
        event = await read(f"topic:{topic}#raw:24:e7")

    assert path == [f"topic:{topic}", f"topic:{topic}#browse:21-25", f"topic:{topic}#raw:24"]
    expanded = "Event 7 · Tool evaluate · succeeded\nresult\ngroup B tests failed"
    assert "Turn 24 · source time unknown · turn cancelled" in original
    assert expanded in original
    assert expanded in event


@pytest.mark.asyncio
async def test_browsing_back_to_the_first_turn_and_forward_again_covers_every_turn_once(tmp_path):
    async with _topic_reader(tmp_path / "topics") as (services, read):
        topic = await _topic_with(
            services, [make_interaction(f"i{n}", f"step {n}", "ok") for n in range(1, 13)]
        )
        backward = [_shown_turns(text := await read(f"topic:{topic}"))]
        while (earlier := _target_after("Earlier", text)) is not None:
            backward.append(_shown_turns(text := await read(earlier)))
        forward = [backward[-1]]
        while (later := _target_after("Later", text)) is not None:
            forward.append(_shown_turns(text := await read(later)))

    assert backward == [[10, 11, 12], [5, 6, 7, 8, 9], [1, 2, 3, 4]]
    assert [turn for shown in forward for turn in shown] == list(range(1, 13))


@pytest.mark.asyncio
async def test_following_continuation_targets_delivers_new_turns_until_the_range_is_read(
    tmp_path,
):
    """每轮有 250 次调用，多轮原文放不下：沿续读目标读下去，每次都从未展示的第一轮起，不重叠、
    不漏轮，读完所请求的整个范围后不再给出续读目标。"""

    def busy(n: int) -> Interaction:
        calls = tuple(
            TurnEvent(
                kind="tool_call",
                sequence=sequence,
                content="",
                action_id=f"c{sequence}",
                tool_name="Bash",
                tool_args={"command": "run"},
                status="success",
                result="r" * 100,
            )
            for sequence in range(1, 251)
        )
        return make_interaction(
            f"i{n}",
            turn_events=(TurnEvent(kind="user_message", sequence=0, content="go"), *calls),
        )

    async with _topic_reader(tmp_path / "topics") as (services, read):
        topic = await _topic_with(services, [busy(n) for n in range(1, 5)])
        reads = [_shown_turns(text := await read(f"topic:{topic}#raw:1-4"))]
        while (later := _target_after("Later", text)) is not None:
            reads.append(_shown_turns(text := await read(later)))

    assert len(reads) > 1
    assert all(shown for shown in reads)
    assert [turn for shown in reads for turn in shown] == [1, 2, 3, 4]


@pytest.mark.asyncio
async def test_a_range_and_an_event_read_the_same_after_appends_swap_out_and_restart(tmp_path):
    root = tmp_path / "topics"

    def body(text: str) -> str:
        # 开头一行写着话题当时的轮数，追加之后会变；其余是这段材料本身。
        return text.split("\n", 1)[1]

    async with _topic_reader(root, pool_capacity=1) as (services, read):
        steps = [make_interaction(f"i{n}", f"step {n}", "ok") for n in range(1, 4)]
        topic = await _topic_with(services, steps)
        before = [await read(f"topic:{topic}#raw:2"), await read(f"topic:{topic}#raw:2:e1")]
        await services.submissions.submit_interaction(
            identity_scope=_OWN,
            interaction=make_interaction("i4", "step 4", "ok"),
            target_topic_id=topic,
            origin="workspace_port",
        )
        other = await _topic_with(services, [make_interaction("o1", "other work", "ok")])
        pool = [
            s.overview.topic.topic_id
            for s in await services.topics.list_active_topics(identity_scope=_OWN)
        ]
        during = [await read(f"topic:{topic}#raw:2"), await read(f"topic:{topic}#raw:2:e1")]
        pool_after = [
            s.overview.topic.topic_id
            for s in await services.topics.list_active_topics(identity_scope=_OWN)
        ]

    async with _topic_reader(root, pool_capacity=1) as (_, read):
        after = [await read(f"topic:{topic}#raw:2"), await read(f"topic:{topic}#raw:2:e1")]
        opened = await read(f"topic:{topic}")

    assert pool == pool_after == [other]
    assert [body(text) for text in before] == [body(text) for text in during]
    assert [body(text) for text in before] == [body(text) for text in after]
    assert _shown_turns(opened) == [2, 3, 4]
