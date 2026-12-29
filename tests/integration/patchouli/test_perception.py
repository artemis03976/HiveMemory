"""感知经真实的局部总线读取话题库与进展库，按时间线与已写的进展交回现在可以写的各段；不规划时两座库
照常各自读取。

经 PatchouliSystem 启停，局部总线取自它的运行时；话题库与感知使魔改用测试时钟，进展由测试在感知
之外写入。停止之后重新装配并启动代表重启，感知从首次扫描开始。另用通用工作队列按话题整批接纳交出的
任务、逐项领取写成进展，检验这些任务能这样消费。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

import pytest

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.components.work_queue import Work, WorkQueue
from hivememory.config.patchouli import PatchouliConfig
from hivememory.core.constants import NEW_TOPIC
from hivememory.core.errors import StorageReadError, TopicConflictError
from hivememory.core.models import TurnEvent, WorkspaceIdentity
from hivememory.memory_library import library as library_module
from hivememory.memory_library.short_term.store import ShortTermMemoryStore
from hivememory.memory_library.topics.store import TopicStore
from hivememory.patchouli import runtime as runtime_module
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes as R
from hivememory.patchouli.contracts.progress_tasks import ProgressTask
from hivememory.patchouli.runtime import PatchouliRuntime
from hivememory.patchouli.services.perception import PerceptionFamiliar
from hivememory.patchouli.system import PatchouliSystem
from tests.helpers.topics import make_interaction
from tests.helpers.workspace import make_workspace_identity

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

HERE = make_workspace_identity()
ELSEWHERE = make_workspace_identity(workspace_id="other_workspace")


class _Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


class _Harness:
    """一次装配：局部总线，以及装配时建出、供测试在感知之外写进展的进展库（没有开启时为空）。"""

    def __init__(self, runtime: PatchouliRuntime, short_term: ShortTermMemoryStore | None) -> None:
        self.bus = runtime.local_bus
        self.short_term = short_term

    async def deliver(
        self,
        key: str,
        target: str = NEW_TOPIC,
        *,
        amount: int = 2,
        belong_to: WorkspaceIdentity = HERE,
    ) -> str:
        """写进一轮估算量恰为 ``amount`` 的交互，返回它所在的话题。"""
        receipt = await self.bus.request(
            R.TOPIC_RECEIVE,
            belong_to=belong_to,
            requested_topic_id=target,
            interaction=_turn(key, amount),
        )
        return receipt.topic_id

    async def plan(self, belong_to: WorkspaceIdentity = HERE) -> dict[str, list[tuple[int, int]]]:
        """各话题的任务按交出的先后列出首末位置；不同话题之间不规定先后。"""
        tasks = await self.bus.request(R.PERCEPTION_PLAN_PROGRESS_TASKS, belong_to=belong_to)
        grouped: dict[str, list[tuple[int, int]]] = {}
        for task in tasks:
            assert task.belong_to == belong_to
            grouped.setdefault(task.topic_id, []).append((task.first_position, task.last_position))
        return grouped

    async def write_progress(self, topic_id: str, first: int, last: int) -> None:
        rows = await self.bus.request(
            R.TOPIC_GET_INTERACTIONS,
            belong_to=HERE,
            topic_id=topic_id,
            first_position=first,
            last_position=last,
        )
        self.short_term.append_entry(HERE, topic_id, rows, text=f"第 {first}～{last} 轮的进展")


def _turn(key: str, amount: int):
    """只有一条 ASCII 用户消息，四个字符折一个 token。"""
    message = TurnEvent(kind="user_message", sequence=0, content="x" * (4 * amount))
    return make_interaction(key, turn_events=(message,))


@pytest.fixture
def clock() -> _Clock:
    return _Clock()


@pytest.fixture
def assembled(monkeypatch, clock) -> list[ShortTermMemoryStore]:
    """每次装配建出的进展库；话题库按测试时钟记接收时间，感知按测试时钟观察。"""
    built: list[ShortTermMemoryStore] = []

    def short_term(db_path):
        built.append(ShortTermMemoryStore(db_path))
        return built[-1]

    monkeypatch.setattr(library_module, "TopicStore", partial(TopicStore, clock=clock))
    monkeypatch.setattr(library_module, "ShortTermMemoryStore", short_term)
    monkeypatch.setattr(
        runtime_module, "PerceptionFamiliar", partial(PerceptionFamiliar, clock=clock)
    )
    return built


_ALL = ("topics", "short_term", "perception")


def _config(tmp_path: Path, enabled: tuple[str, ...], **perception) -> PatchouliConfig:
    return PatchouliConfig.model_validate(
        {
            "topics": {"enabled": "topics" in enabled},
            "short_term": {"enabled": "short_term" in enabled},
            "perception": {"enabled": "perception" in enabled, **perception},
            "memory_library": {
                "topics": {"root_dir": str(tmp_path / "topics")},
                "short_term": {"db_path": str(tmp_path / "short_term" / "progress.db")},
            },
        }
    )


@pytest.fixture
def running(tmp_path, assembled):
    """启动一次，结束时停止；再次进入代表重启。``enabled`` 选择开启的业务，缺省三项全开；
    ``perception`` 覆盖感知段的阈值。"""

    @asynccontextmanager
    async def run(*, enabled: tuple[str, ...] = _ALL, **perception) -> AsyncIterator[_Harness]:
        before = len(assembled)
        system = PatchouliSystem(
            config=_config(tmp_path, enabled, **perception), global_bus=GlobalSystemBus()
        )
        await system.start()
        try:
            # 局部总线只在 Patchouli 内部，从运行时取得。
            yield _Harness(system._runtime, assembled[-1] if len(assembled) > before else None)
        finally:
            await system.stop()

    return run


# ---- 一条时间线：阈值取随附配置的 1,800 秒与 32,768 ----

# A 第 9～14 轮的首次接收秒数与估算量。
_A_TURNS = {
    9: (0, 3000),
    10: (300, 4000),
    11: (3600, 12000),
    12: (3720, 15000),
    13: (3900, 9000),
    14: (4020, 2000),
}


async def _deliver_a(harness: _Harness, clock: _Clock, a: str, *positions: int) -> None:
    for position in positions:
        clock.now, amount = _A_TURNS[position]
        await harness.deliver(f"a{position}", a, amount=amount)


async def _written_until_8(harness: _Harness, clock: _Clock) -> tuple[str, str]:
    """A 有 8 轮、进展写到第 8 轮；B 有 2 轮、进展写到末轮。返回 A、B。"""
    clock.now = -10_000.0
    a = await harness.deliver("a1")
    for position in range(2, 9):
        await harness.deliver(f"a{position}", a)
    b = await harness.deliver("b1")
    await harness.deliver("b2", b)
    await harness.write_progress(a, 1, 8)
    await harness.write_progress(b, 1, 2)
    return a, b


async def test_tasks_follow_the_timeline_and_the_written_progress(running, clock):
    """第 9～14 轮依次到来，进展在感知之外写到第 10、13、14 轮；重复检查、重交与重启都不改变任务，
    感知自己不写进展。"""
    async with running() as harness:
        a, _ = await _written_until_8(harness, clock)
        await _deliver_a(harness, clock, a, 9, 10)
        clock.now = 300
        assert await harness.plan() == {}  # 9～10 积到 7,000，还在积累。

        clock.now = 500
        await harness.deliver("a10", a, amount=4000)  # 重交第 10 轮。
        assert await harness.plan() == {}

        await _deliver_a(harness, clock, a, 11, 12, 13)
        assert await harness.plan() == {a: [(9, 10), (11, 13)]}
        clock.now = 3910
        assert await harness.plan() == {a: [(9, 10), (11, 13)]}

        await _deliver_a(harness, clock, a, 14)
        assert await harness.plan() == {a: [(9, 10), (11, 13)]}

        clock.now = 4200
        await harness.write_progress(a, 9, 10)
        assert await harness.plan() == {a: [(11, 13)]}
        assert harness.short_term.last_positions(HERE, (a,)) == {a: 10}

    async with running() as harness:
        assert await harness.plan() == {a: [(11, 13)]}

        await harness.write_progress(a, 11, 13)
        clock.now = 4020 + 1800
        assert await harness.plan() == {}  # 恰好停顿 1,800 秒，第 14 轮仍在积累。
        clock.now += 1
        assert await harness.plan() == {a: [(14, 14)]}

        await harness.write_progress(a, 14, 14)
        assert await harness.plan() == {}
        assert await harness.plan() == {}


async def test_progress_written_inside_a_range_starts_the_range_over(running, clock):
    """进展写到旧段 11～13 中间的第 12 轮：从第 13 轮重新计量，13～14 停顿之后成为一段，不只剩第 14 轮。"""
    async with running() as harness:
        a, _ = await _written_until_8(harness, clock)
        await _deliver_a(harness, clock, a, 9, 10, 11, 12, 13, 14)
        assert await harness.plan() == {a: [(9, 10), (11, 13)]}

        await harness.write_progress(a, 9, 12)
        clock.now = 4100
        assert await harness.plan() == {}
        clock.now = 4020 + 1801
        assert await harness.plan() == {a: [(13, 14)]}


# ---- 交出的任务按话题整批进入工作队列，逐项写成 ----


async def _offer(
    harness: _Harness, queue: WorkQueue[ProgressTask]
) -> dict[str, tuple[list[tuple[int, int]], bool]]:
    """把这一次交出的任务按话题整批提交：这个话题还有一批在队列中时，整批不接纳。返回各话题交出的
    首末位置与是否接纳。"""
    groups: dict[str, list[ProgressTask]] = {}
    for task in await harness.bus.request(R.PERCEPTION_PLAN_PROGRESS_TASKS, belong_to=HERE):
        groups.setdefault(task.topic_id, []).append(task)
    offered = {}
    for topic_id, group in groups.items():
        key = (group[0].belong_to, topic_id)
        accepted = not queue.has_pending(key)
        if accepted:
            queue.submit_many(tuple(group), key=key)
        offered[topic_id] = ([(t.first_position, t.last_position) for t in group], accepted)
    return offered


async def test_batches_taken_one_by_one_through_the_queue_reach_the_last_round(running, clock):
    """第 11～13 轮到第 5,821 秒仍在写：原批在队列中时重复检查、第 14 轮到来与停顿成段都不接纳新批；
    写成一项直接领取同批的下一项；原批写完后的检查只交出第 14 轮，最终写到第 14 轮。"""
    queue = WorkQueue[ProgressTask]()
    written: list[tuple[int, int]] = []

    async with running() as harness:

        async def write(work: Work[ProgressTask]) -> None:
            task = work.item
            await harness.write_progress(task.topic_id, task.first_position, task.last_position)
            written.append((task.first_position, task.last_position))

        a, _ = await _written_until_8(harness, clock)
        await _deliver_a(harness, clock, a, 9, 10, 11, 12, 13)
        assert await _offer(harness, queue) == {a: ([(9, 10), (11, 13)], True)}
        assert await _offer(harness, queue) == {a: ([(9, 10), (11, 13)], False)}
        await _deliver_a(harness, clock, a, 14)
        assert await _offer(harness, queue) == {a: ([(9, 10), (11, 13)], False)}

        clock.now = 4200
        async with queue.take() as work:
            await write(work)
        async with queue.take() as work:
            clock.now = 4020 + 1801
            assert await _offer(harness, queue) == {a: ([(11, 13), (14, 14)], False)}
            await write(work)

        clock.now += 1
        assert await _offer(harness, queue) == {a: ([(14, 14)], True)}
        async with queue.take() as work:
            await write(work)
        assert await _offer(harness, queue) == {}
        assert harness.short_term.last_positions(HERE, (a,)) == {a: 14}

    assert written == [(9, 10), (11, 13), (14, 14)]


# ---- 不规划时两座库照常各自读取 ----


async def _timeline_reads(harness: _Harness, a: str) -> tuple[int, list[int]]:
    """A 的时间线末位，以及按位置读回的第 11～14 轮。"""
    _, ends = await harness.bus.request(R.TOPIC_SCAN_TIMELINES, belong_to=HERE)
    rows = await harness.bus.request(
        R.TOPIC_GET_INTERACTIONS, belong_to=HERE, topic_id=a, first_position=11, last_position=14
    )
    return ends[a], [row.position for row in rows]


async def _progress_read(harness: _Harness, a: str) -> dict[str, int]:
    return await harness.bus.request(R.SHORT_TERM_LAST_POSITIONS, belong_to=HERE, topic_ids=(a,))


async def test_each_library_reads_back_without_planning(running, clock):
    """A 有 14 轮、进展写到第 10 轮。只开话题、只开短期、两库同开而不规划时，读取都由各自的库回答，
    规划入口没有接通；之后开启规划，从同一份数据得出与时间线相同的任务。"""
    async with running(enabled=("topics", "short_term")) as harness:
        a, _ = await _written_until_8(harness, clock)
        await _deliver_a(harness, clock, a, 9, 10, 11, 12, 13, 14)
        await harness.write_progress(a, 9, 10)

    async with running(enabled=("topics",)) as harness:
        assert await _timeline_reads(harness, a) == (14, [11, 12, 13, 14])
    async with running(enabled=("short_term",)) as harness:
        assert await _progress_read(harness, a) == {a: 10}
    async with running(enabled=("topics", "short_term")) as harness:
        assert await _timeline_reads(harness, a) == (14, [11, 12, 13, 14])
        assert await _progress_read(harness, a) == {a: 10}
        with pytest.raises(KeyError, match="not registered"):
            await harness.plan()

    clock.now = 4200
    async with running() as harness:
        assert await harness.plan() == {a: [(11, 13)]}


# ---- 归属与异常：每一轮都越过积量阈值，各成一段 ----


async def test_each_workspace_gets_only_its_own_tasks(running):
    async with running(progress_record_after_tokens=1) as harness:
        a = await harness.deliver("a1")
        d = await harness.deliver("d1", belong_to=ELSEWHERE)
        assert await harness.plan() == {a: [(1, 1)]}

        await harness.deliver("d2", d, belong_to=ELSEWHERE)
        assert await harness.plan() == {a: [(1, 1)]}
        assert await harness.plan(ELSEWHERE) == {d: [(1, 1), (2, 2)]}


async def test_a_topic_disabled_before_the_first_scan_gives_no_tasks(running, tmp_path):
    """开馆时原文就缺了的话题不交出任务，也不妨碍同一归属的其他话题；其他归属看不到它。"""
    async with running(progress_record_after_tokens=1) as harness:
        a = await harness.deliver("a1")
        b = await harness.deliver("b1")
    (tmp_path / "topics" / f"{a}.jsonl").unlink()

    async with running(progress_record_after_tokens=1) as harness:
        assert await harness.plan() == {b: [(1, 1)]}
        await harness.deliver("b2", b)
        assert await harness.plan() == {b: [(1, 1), (2, 2)]}
        assert await harness.plan(ELSEWHERE) == {}
        assert await harness.plan(ELSEWHERE) == {}


async def test_a_topic_disabled_after_it_has_candidates_is_dropped(running, tmp_path):
    """读取新增原文时才发现 A 缩短：这一次原样报错，不交出空结果，也不记下这次观察，同时到来的 B 的
    新一轮下次照样发现；之后不再交出 A 的旧任务。"""
    async with running(progress_record_after_tokens=1) as harness:
        a = await harness.deliver("a1")
        b = await harness.deliver("b1")
        assert await harness.plan() == {a: [(1, 1)], b: [(1, 1)]}

        await harness.deliver("a2", a)
        await harness.deliver("b2", b)
        path = tmp_path / "topics" / f"{a}.jsonl"
        path.write_bytes(path.read_bytes()[:-10])

        with pytest.raises(StorageReadError):
            await harness.plan()
        assert await harness.plan() == {b: [(1, 1), (2, 2)]}
        assert await harness.plan(ELSEWHERE) == {}
        assert await harness.plan(ELSEWHERE) == {}


async def test_progress_beyond_the_timeline_is_a_conflict(running, tmp_path):
    """话题文件换回较早的副本、索引从原文重建之后，进展比时间线还长：报告冲突，不截短进展也不补造原文。"""
    async with running(progress_record_after_tokens=1) as harness:
        a = await harness.deliver("a1")
        await harness.deliver("a2", a)
    path = tmp_path / "topics" / f"{a}.jsonl"
    earlier = path.read_bytes()

    async with running(progress_record_after_tokens=1) as harness:
        await harness.deliver("a3", a)
        await harness.write_progress(a, 1, 3)
    path.write_bytes(earlier)
    (tmp_path / "topics" / "index.db").unlink()

    async with running(progress_record_after_tokens=1) as harness:
        with pytest.raises(TopicConflictError) as caught:
            await harness.plan()
        assert caught.value.details == {"reason": "progress_timeline_mismatch"}
        assert harness.short_term.last_positions(HERE, (a,)) == {a: 3}
