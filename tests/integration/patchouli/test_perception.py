"""感知经真实的局部总线观测话题时间线，按两次观测之间新增的原文与旧尾段划分各题：只看划分时不推进，
没有上次观测时从短期的已安排位置之后补读。周期检查把各归属新结束的段按话题整批交给进展的接纳，排在
已有任务后面逐项写成，写作期间短期分别回答已安排与已写的位置；不规划时两座库照常各自读取。

经 PatchouliSystem 启停，局部总线取自它的运行时；话题库与感知使魔改用测试时钟。只规划时进展由测试在
感知之外写入；接上写作时只替换模型服务，回复按材料里的轮号写出，可以让一次调用停在模型里。停止之后
重新装配并启动代表重启，感知从已安排位置补读。
"""

from __future__ import annotations

import asyncio
import json
import re
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

import pytest

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.components.scheduler.async_scheduler import AsyncMaintenanceScheduler
from hivememory.components.work_queue import WorkQueueClosedError
from hivememory.config.patchouli import PatchouliConfig
from hivememory.config.runtime import MaintenanceTasksConfig
from hivememory.core.constants import NEW_TOPIC
from hivememory.core.errors import (
    ModelContextWindowExceededError,
    ModelProviderError,
    StorageReadError,
    TopicConflictError,
)
from hivememory.core.models import TurnEvent, WorkspaceIdentity
from hivememory.core.models.model_definition import ModelSelection
from hivememory.engines.perception import PendingProgress, ProgressPlan
from hivememory.infrastructure.llm.base import LLMRequestParams
from hivememory.memory_library import library as library_module
from hivememory.memory_library.short_term.store import ShortTermMemoryStore
from hivememory.memory_library.topics.store import TopicStore
from hivememory.patchouli import runtime as runtime_module
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes as R
from hivememory.patchouli.contracts.progress_tasks import ProgressTask
from hivememory.patchouli.control.progress import ProgressGenerationController
from hivememory.patchouli.services.perception import PerceptionFamiliar
from hivememory.patchouli.system import PatchouliSystem
from tests.helpers.llm import CallbackLLMService
from tests.helpers.topics import make_interaction
from tests.helpers.workspace import make_workspace_identity

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

HERE = make_workspace_identity()
ELSEWHERE = make_workspace_identity(workspace_id="other_workspace")


class _Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


class _Writer:
    """模型服务的替身：按材料里的轮号写出“第 m～n 轮的进展”，记下每次看到的用户提示词。

    材料里含有 ``pause_on`` 或 ``fail_on`` 给出的那一轮时，第一次调用按它的结局作答；其余调用依次按
    ``pause_next`` 给出的结局作答。结局是停在模型里直到测试放行，或者抛出给定的错误。按轮给出结局时
    不必知道各话题被领取的先后。``release`` 放行全部，测试中途失败时停机不会一直等着停住的调用。
    """

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self._gates: list[asyncio.Event] = []
        self._outcomes: deque[asyncio.Event] = deque()
        self._by_turn: dict[str, asyncio.Event | BaseException] = {}
        self.service = CallbackLLMService(complete=self._complete)

    def pause_next(self) -> asyncio.Event:
        gate = asyncio.Event()
        self._gates.append(gate)
        self._outcomes.append(gate)
        return gate

    def pause_on(self, key: str) -> asyncio.Event:
        gate = asyncio.Event()
        self._gates.append(gate)
        self._by_turn[key] = gate
        return gate

    def fail_on(self, key: str, error: BaseException) -> None:
        self._by_turn[key] = error

    def release(self) -> None:
        for gate in self._gates:
            gate.set()

    async def _complete(self, messages, params) -> str:
        prompt = messages[-1]["content"]
        self.prompts.append(prompt)
        keyed = [key for key in self._by_turn if _marker(key) in prompt]
        outcome = self._by_turn.pop(keyed[0]) if keyed else None
        if outcome is None and self._outcomes:
            outcome = self._outcomes.popleft()
        if isinstance(outcome, BaseException):
            raise outcome
        if outcome is not None:
            await outcome.wait()
        turns = [int(n) for n in re.findall(r"^\[Turn (\d+)\]$", prompt, re.MULTILINE)]
        return json.dumps({"entry": f"第 {turns[0]}～{turns[-1]} 轮的进展"}, ensure_ascii=False)


def _seen(prompt: str) -> tuple[list[str], list[int]]:
    """模型看到的已有进展的各条正文，以及这段原文的轮号。"""
    previous = prompt.split("[旧进展记录]\n", 1)[1].split("\n\n[新交互记录原文]", 1)[0]
    entries = [line[2:] for line in previous.split("\n") if line.startswith("- ")]
    turns = [int(n) for n in re.findall(r"^\[Turn (\d+)\]$", prompt, re.MULTILINE)]
    return entries, turns


def _resolve(selection: ModelSelection) -> LLMRequestParams:
    return LLMRequestParams(model=f"provider/{selection.model_id}")


async def _until(condition: Callable[[], bool]) -> None:
    """让调度器与消费者运行，直到观察到指定结果。"""
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0)


async def _yield_loop() -> None:
    """让其他任务做完眼下不需要等待的步骤。"""
    for _ in range(20):
        await asyncio.sleep(0)


class _Harness:
    """一次装配：局部总线、感知使魔，以及装配时建出、供测试在感知之外写进展的进展库（没有开启时为空）。"""

    def __init__(self, system: PatchouliSystem, short_term: ShortTermMemoryStore | None) -> None:
        runtime = system._runtime
        self.system = system
        self.bus = runtime.local_bus
        self.perception = runtime.perception
        self.short_term = short_term

    async def scan(self) -> int:
        """一次周期检查，返回接纳的批数。"""
        return await self.perception.scan()

    def covered(self, topic_id: str, belong_to: WorkspaceIdentity = HERE) -> int:
        return self.short_term.last_positions(belong_to, (topic_id,))[topic_id]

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

    async def preview(self, belong_to: WorkspaceIdentity = HERE) -> dict[str, ProgressPlan]:
        """一次观测的划分，不推进感知保存的观测与残余。"""
        observation = await self.perception.observe_timelines(belong_to=belong_to)
        return await self.bus.request(R.PERCEPTION_PLAN_PROGRESS_TASKS, observation=observation)

    async def plan(self, belong_to: WorkspaceIdentity = HERE) -> dict[str, list[tuple[int, int]]]:
        """只看一次划分：各话题这一次结束的段的首末位置，没有结束的段的话题不列出。"""
        return _ranges(await self.preview(belong_to))

    async def pending(self, belong_to: WorkspaceIdentity = HERE) -> dict[str, PendingProgress]:
        """只看一次划分：各话题留下的尾段。"""
        plans = await self.preview(belong_to)
        return {topic_id: plan.pending for topic_id, plan in plans.items() if plan.pending}

    async def plan_and_advance(
        self, belong_to: WorkspaceIdentity = HERE
    ) -> dict[str, ProgressPlan]:
        """一次划分，记下之后推进感知；独立实例逐次观察划分时这样用。"""
        observation = await self.perception.observe_timelines(belong_to=belong_to)
        plans = await self.bus.request(R.PERCEPTION_PLAN_PROGRESS_TASKS, observation=observation)
        self.perception.advance_progress(observation, plans)
        return plans

    async def positions(self, topic_id: str) -> tuple[int, int]:
        """这个话题的（已安排，已写）位置。"""
        scheduled = await self.bus.request(
            R.SHORT_TERM_GET_SCHEDULED_UNTIL, belong_to=HERE, topic_ids=(topic_id,)
        )
        written = await self.bus.request(
            R.SHORT_TERM_LAST_POSITIONS, belong_to=HERE, topic_ids=(topic_id,)
        )
        return scheduled[topic_id], written[topic_id]

    async def write_progress(self, topic_id: str, first: int, last: int) -> None:
        rows = await self.bus.request(
            R.TOPIC_GET_INTERACTIONS,
            belong_to=HERE,
            topic_id=topic_id,
            first_position=first,
            last_position=last,
        )
        self.short_term.append_entry(HERE, topic_id, rows, text=f"第 {first}～{last} 轮的进展")


def _ranges(plans: dict[str, ProgressPlan]) -> dict[str, list[tuple[int, int]]]:
    """各话题这一次结束的段的首末位置；没有结束的段的话题不列出。"""
    return {
        topic_id: [(span.first_position, span.last_position) for span in plan.ranges]
        for topic_id, plan in plans.items()
        if plan.ranges
    }


def _marker(key: str) -> str:
    return f"<{key}>"


def _turn(key: str, amount: int):
    """只有一条 ASCII 用户消息，四个字符折一个 token；消息以这一轮的标记开头，替身据此认出它。"""
    marker = _marker(key)
    assert len(marker) <= 4 * amount
    message = TurnEvent(kind="user_message", sequence=0, content=marker.ljust(4 * amount, "x"))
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


def _config(
    tmp_path: Path, enabled: tuple[str, ...], *, writing: bool, **perception
) -> PatchouliConfig:
    return PatchouliConfig.model_validate(
        {
            "llm": {"model_id": "writer"},
            "topics": {"enabled": "topics" in enabled},
            "short_term": {"enabled": "short_term" in enabled, "generation_enabled": writing},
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
    ``perception`` 覆盖感知段的阈值。给出 ``writer`` 时接上写作与周期检查，模型服务换成它；检查登记在
    专用的调度器上。传入调度器时随实例启停，每 0.02 秒检查一次；否则只登记，由测试直接检查。"""

    @asynccontextmanager
    async def run(
        *,
        enabled: tuple[str, ...] = _ALL,
        writer: _Writer | None = None,
        scheduler: AsyncMaintenanceScheduler | None = None,
        **perception,
    ) -> AsyncIterator[_Harness]:
        before = len(assembled)
        config = _config(tmp_path, enabled, writing=writer is not None, **perception)
        if writer is None:
            system = PatchouliSystem(config=config, global_bus=GlobalSystemBus())
        else:
            system = PatchouliSystem(
                config=config,
                global_bus=GlobalSystemBus(),
                llm_service=writer.service,
                resolve_model=_resolve,
                maintenance=MaintenanceTasksConfig(perception_scan_interval_seconds=0.02),
                scheduler=scheduler or AsyncMaintenanceScheduler(),
            )
        await system.start()
        if scheduler is not None:
            scheduler.start()
        try:
            # 局部总线只在 Patchouli 内部，从运行时取得。
            yield _Harness(system, assembled[-1] if len(assembled) > before else None)
        finally:
            try:
                if scheduler is not None:
                    await scheduler.stop()
            finally:
                if writer is not None:
                    writer.release()
                await system.stop()

    return run


# ---- 独立划分：阈值取随附配置的 1,800 秒与 32,768 ----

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


async def test_previews_start_over_from_the_scheduled_position(running, clock):
    """只看划分、从不推进时，每次都从短期的已安排位置之后重新计量。第 9～14 轮依次到来，进展在感知
    之外写到第 10、13、14 轮；重复预览、重交与重启都不改变划分，感知自己不写进展。"""
    async with running() as harness:
        a, _ = await _written_until_8(harness, clock)
        await _deliver_a(harness, clock, a, 9, 10)
        clock.now = 300
        assert await harness.plan() == {}  # 9～10 积到 7,000，还在积累。
        assert await harness.pending() == {a: PendingProgress(9, 10, 300, 7000)}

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


async def _three_short_turns(harness: _Harness, clock: _Clock) -> str:
    """三个短轮在第 0、300、3,600 秒收到，第 2、3 轮之间停顿 55 分钟；返回它们的话题。"""
    topic = NEW_TOPIC
    for clock.now, key in ((0, "t1"), (300, "t2"), (3600, "t3")):
        topic = await harness.deliver(key, topic)
    return topic


async def test_advancing_after_each_plan_hands_each_range_out_once(running, clock):
    """三个短轮。只预览时，第 3,600 秒得 1～2、剩 3，到第 5,401 秒再规划得 1～2 与 3。独立实例每次
    划分之后推进：第 3,600 秒交出 1～2，第 5,400 秒只剩 3，第 5,401 秒只交出 3，之后什么也不交出。"""
    async with running() as harness:
        a = await _three_short_turns(harness, clock)
        assert await harness.plan() == {a: [(1, 2)]}
        assert await harness.pending() == {a: PendingProgress(3, 3, 3600, 2)}
        clock.now = 5401
        assert await harness.plan() == {a: [(1, 2), (3, 3)]}

    async with running() as harness:
        steps = []
        for clock.now in (3600, 5400, 5401, 5402):
            plans = await harness.plan_and_advance()
            steps.append((_ranges(plans), {t: plan.pending for t, plan in plans.items()}))

    assert steps == [
        ({a: [(1, 2)]}, {a: PendingProgress(3, 3, 3600, 2)}),
        ({}, {a: PendingProgress(3, 3, 3600, 2)}),
        ({a: [(3, 3)]}, {a: None}),
        ({}, {}),
    ]


# ---- 周期检查把新结束的段按话题整批交给写作，排在已有任务后面逐项写成 ----


@pytest.fixture
def handoffs(monkeypatch) -> list[list[tuple[int, int]]]:
    """每次已经接纳的一批任务的首末位置；接纳照常进行。"""
    log: list[list[tuple[int, int]]] = []
    accept = ProgressGenerationController.accept

    async def recording(self, *, tasks: tuple[ProgressTask, ...]) -> None:
        await accept(self, tasks=tasks)
        log.append([(task.first_position, task.last_position) for task in tasks])

    monkeypatch.setattr(ProgressGenerationController, "accept", recording)
    return log


@pytest.fixture
def reads(monkeypatch) -> list[tuple[int, int]]:
    """每次从话题库读取整轮的首末位置，感知与写作者的读取都在内；读取照常进行。"""
    log: list[tuple[int, int]] = []
    get_interactions = TopicStore.get_interactions

    def recording(self, workspace, topic_id, first_position, last_position):
        log.append((first_position, last_position))
        return get_interactions(self, workspace, topic_id, first_position, last_position)

    monkeypatch.setattr(TopicStore, "get_interactions", recording)
    return log


async def test_a_preview_does_not_advance_the_periodic_check(running, clock, handoffs):
    """自动加工的实例中先预览再检查：同一时刻的检查仍交出 1～2，检查之后才推进，再预览不再划出。"""
    writer = _Writer()
    async with running(writer=writer) as harness:
        a = await _three_short_turns(harness, clock)
        assert await harness.plan() == {a: [(1, 2)]}
        assert await harness.scan() == 1
        assert await harness.plan() == {}
        await _until(lambda: harness.covered(a) == 2)

    assert handoffs == [[(1, 2)]]


@pytest.mark.parametrize("first_check", [300, 3900])
async def test_periodic_checks_hand_over_each_range_once(
    running, clock, handoffs, reads, first_check
):
    """沿第 9～14 轮的时间线检查，首次检查在第 300 或第 3,900 秒，两种节奏都只交接两批。第一项停在
    模型里时第 14 轮到来，只留作尾段；第 5,820 秒恰好停顿不交接，第 5,821 秒只交出 14，排在仍在写的
    11～13 后面，同一时刻再检查不再交接。11～13 写成之后不再检查，写作者直接取截至 13 的进展与第
    14 轮。感知只读新增的轮次，写作者在领取时各取一次材料。"""
    writer = _Writer()
    async with running(writer=writer) as harness:
        a, _ = await _written_until_8(harness, clock)
        first, second = writer.pause_next(), writer.pause_next()
        reads.clear()
        record = []

        async def check() -> None:
            accepted = await harness.scan()
            record.append((clock.now, accepted, *await harness.positions(a)))

        await _deliver_a(harness, clock, a, 9, 10)
        if first_check == 300:
            await check()
        await _deliver_a(harness, clock, a, 11, 12, 13)
        await check()
        await _until(lambda: len(writer.prompts) == 1)
        await _deliver_a(harness, clock, a, 14)
        await check()

        clock.now = 4200
        first.set()
        await _until(lambda: len(writer.prompts) == 2)
        for clock.now in (5820, 5821, 5821):
            await check()
        second.set()
        await _until(lambda: harness.covered(a) == 14)

    # （时刻，接纳的批数，已安排，已写）
    assert record == [
        *([(300, 0, 8, 8)] if first_check == 300 else []),
        (3900, 1, 13, 8),
        (4020, 0, 13, 8),
        (5820, 0, 13, 10),
        (5821, 1, 14, 10),
        (5821, 0, 14, 10),
    ]
    assert handoffs == [[(9, 10), (11, 13)], [(14, 14)]]
    assert [_seen(prompt) for prompt in writer.prompts] == [
        (["第 1～8 轮的进展"], [9, 10]),
        (["第 1～8 轮的进展", "第 9～10 轮的进展"], [11, 12, 13]),
        (["第 1～8 轮的进展", "第 9～10 轮的进展", "第 11～13 轮的进展"], [14]),
    ]
    perceived = [(9, 10), (11, 13)] if first_check == 300 else [(9, 13)]
    # 感知与写作者的读取交错：写作者读 9～10 在感知读第 14 轮之前，读 11～13 与 14 在其后。
    assert reads == [*perceived, (9, 10), (14, 14), (11, 13), (14, 14)]


async def test_scheduled_and_written_positions_are_answered_apart(running, clock):
    """一批接纳 9～10、11～13，两项先后停在模型里：已安排位置从接纳起就到 13，已写的位置随写成从
    8 到 10 再到 13；B 没有任务，两个位置都是已写的 2。"""
    writer = _Writer()
    async with running(writer=writer) as harness:
        a, b = await _written_until_8(harness, clock)
        await _deliver_a(harness, clock, a, 9, 10, 11, 12, 13)
        first, second = writer.pause_next(), writer.pause_next()

        async def positions() -> tuple[tuple[int, int], tuple[int, int]]:
            return await harness.positions(a), await harness.positions(b)

        record = [await positions()]
        batch = tuple(ProgressTask(HERE, a, first, last) for first, last in ((9, 10), (11, 13)))
        await harness.bus.request(R.PROGRESS_ACCEPT, tasks=batch)
        await _until(lambda: len(writer.prompts) == 1)
        record.append(await positions())
        first.set()
        await _until(lambda: len(writer.prompts) == 2)
        record.append(await positions())
        second.set()
        await _until(lambda: harness.covered(a) == 13)
        record.append(await positions())

    assert record == [
        ((8, 8), (2, 2)),
        ((13, 8), (2, 2)),
        ((13, 10), (2, 2)),
        ((13, 13), (2, 2)),
    ]


@pytest.mark.parametrize("every", [1, 6, 18], ids=["each-turn", "every-6", "at-the-end"])
async def test_checks_at_any_frequency_hand_over_the_same_ranges(running, clock, handoffs, every):
    """连续 18 轮各 7,006、相隔 60 秒、没有停顿，逐轮、每 6 轮或只在最后检查：按话题串起历次接纳的
    各项，顺序与次数都是 1～5、6～10、11～15，16～18 留作尾段。首项一直停在模型里时，后面的项照样
    入队；放行之后按序写成。"""
    writer = _Writer()
    async with running(writer=writer) as harness:
        gate = writer.pause_next()
        topic = NEW_TOPIC
        for position in range(1, 19):
            clock.now = 60.0 * position
            topic = await harness.deliver(f"t{position}", topic, amount=7006)
            if position % every == 0:
                await harness.scan()
                await _yield_loop()
        assert len(writer.prompts) == 1
        assert await harness.pending() == {topic: PendingProgress(16, 18, 1080, 3 * 7006)}
        gate.set()
        await _until(lambda: harness.covered(topic) == 15)

    assert [span for batch in handoffs for span in batch] == [(1, 5), (6, 10), (11, 15)]
    assert len(handoffs) == (1 if every == 18 else 3)
    assert [_seen(prompt)[1] for prompt in writer.prompts] == [
        [1, 2, 3, 4, 5],
        [6, 7, 8, 9, 10],
        [11, 12, 13, 14, 15],
    ]


async def test_a_check_hands_each_workspace_only_its_own_batches(running):
    """两个归属各有话题：一次检查各自规划、各自接纳，写成的进展落在各自的归属下。"""
    writer = _Writer()
    async with running(writer=writer, progress_record_after_tokens=1) as harness:
        a = await harness.deliver("a1")
        await harness.deliver("a2", a)
        d = await harness.deliver("d1", belong_to=ELSEWHERE)

        assert await harness.scan() == 2
        await _until(lambda: len(writer.prompts) == 3)
        assert (harness.covered(a), harness.covered(d, ELSEWHERE)) == (2, 1)
        assert await harness.scan() == 0


# ---- 中断与恢复 ----


async def test_a_workspace_that_cannot_be_planned_does_not_hold_up_the_others(running, tmp_path):
    """这一归属读取新增原文时发现话题 A 缩短：另一归属照常接纳并写成，这次检查最后报告读取失败；
    这一归属保留原来的观测，下一次检查去掉 A、照样发现同一归属里 B 的新一轮。"""
    writer = _Writer()
    async with running(writer=writer, progress_record_after_tokens=1) as harness:
        a = await harness.deliver("a1")
        b = await harness.deliver("b1")
        d = await harness.deliver("d1", belong_to=ELSEWHERE)
        assert await harness.scan() == 3
        await _until(lambda: len(writer.prompts) == 3)

        for key, topic_id, belong_to in [("a2", a, HERE), ("b2", b, HERE), ("d2", d, ELSEWHERE)]:
            await harness.deliver(key, topic_id, belong_to=belong_to)
        path = tmp_path / "topics" / f"{a}.jsonl"
        path.write_bytes(path.read_bytes()[:-10])

        with pytest.raises(StorageReadError):
            await harness.scan()
        await _until(lambda: harness.covered(d, ELSEWHERE) == 2)
        assert harness.covered(b) == 1

        assert await harness.scan() == 1
        await _until(lambda: harness.covered(b) == 2)
        assert (harness.covered(a), len(writer.prompts)) == (1, 5)


async def test_a_failed_plan_keeps_the_observation_and_the_tail(
    running, clock, tmp_path, handoffs, reads
):
    """第 300 秒的检查留下 A 的尾段 9～10。第 3,900 秒 A 新到 11～13、B 新到一轮，读 B 时发现原文
    缩短：这一归属不推进，检查传出读取失败。下一次检查仍对照第 300 秒的观测，只读 A 的 11～13，接着
    旧尾段划出 9～10 与 11～13；B 停用之后不再计算。"""
    writer = _Writer()
    async with running(writer=writer) as harness:
        a, b = await _written_until_8(harness, clock)
        await _deliver_a(harness, clock, a, 9, 10)
        assert await harness.scan() == 0
        await _deliver_a(harness, clock, a, 11, 12, 13)
        await harness.deliver("b3", b)
        path = tmp_path / "topics" / f"{b}.jsonl"
        path.write_bytes(path.read_bytes()[:-10])

        with pytest.raises(StorageReadError):
            await harness.scan()
        reads.clear()
        assert await harness.scan() == 1
        assert reads == [(11, 13)]
        await _until(lambda: harness.covered(a) == 13)

    assert handoffs == [[(9, 10), (11, 13)]]


@pytest.mark.parametrize(
    "failure",
    [RuntimeError("accept failed"), asyncio.CancelledError()],
    ids=["failed", "cancelled"],
)
async def test_an_interrupted_handoff_resubmits_only_what_was_not_accepted(
    running, clock, reads, monkeypatch, failure
):
    """A、B 在第 0、60 秒各收两轮，第一次检查各留尾段 1～2；第 3,600 秒各收第 3 轮，两题各结束 1～2。
    先交接的一题接纳，后交接的一题接纳失败或被取消：这次检查传出原来的失败或取消，清掉这个归属的
    观测与残余。下一次检查按已安排位置补读，已接纳的一题只读第 3 轮，另一题重读 1～3，只重交它的
    1～2，两题都留下尾段 3。两题谁先交接都一样，每段只接纳一次。"""
    requests: list[list[tuple[str, int, int]]] = []
    accept = ProgressGenerationController.accept

    async def failing_the_second(self, *, tasks: tuple[ProgressTask, ...]) -> None:
        requests.append([(t.topic_id, t.first_position, t.last_position) for t in tasks])
        if len(requests) == 2:
            raise failure
        await accept(self, tasks=tasks)

    monkeypatch.setattr(ProgressGenerationController, "accept", failing_the_second)
    writer = _Writer()
    async with running(writer=writer) as harness:
        a = await harness.deliver("a1")
        b = await harness.deliver("b1")
        clock.now = 60
        await harness.deliver("a2", a)
        await harness.deliver("b2", b)
        assert await harness.scan() == 0
        clock.now = 3600
        await harness.deliver("a3", a)
        await harness.deliver("b3", b)

        with pytest.raises(type(failure)):
            await harness.scan()
        [(accepted, _, _)], [(refused, _, _)] = requests
        assert {accepted, refused} == {a, b}
        reads.clear()
        assert await harness.scan() == 1
        assert sorted(reads) == [(1, 3), (3, 3)]
        tail = PendingProgress(3, 3, 3600, 2)
        assert await harness.pending() == {a: tail, b: tail}

        clock.now = 5401
        assert await harness.scan() == 2
        await _until(lambda: (harness.covered(a), harness.covered(b)) == (3, 3))

    assert requests[:3] == [[(accepted, 1, 2)], [(refused, 1, 2)], [(refused, 1, 2)]]
    assert sorted(requests[3:]) == sorted([[(a, 3, 3)], [(b, 3, 3)]])
    assert sorted(_seen(prompt)[1] for prompt in writer.prompts) == [[1, 2], [1, 2], [3], [3]]


async def test_planning_without_its_state_rereads_after_the_scheduled_position(
    running, clock, reads
):
    """11～13 仍在写、队尾在 13 时清掉感知的观测与残余：下一次检查只重读第 14 轮，尾段积量仍为 2,000，
    到第 5,821 秒才交出。全部写成之后重新开馆，已安排等于末位，不再读原文。"""
    writer = _Writer()
    async with running(writer=writer) as harness:
        a, _ = await _written_until_8(harness, clock)
        first, second = writer.pause_next(), writer.pause_next()
        await _deliver_a(harness, clock, a, 9, 10, 11, 12, 13)
        assert await harness.scan() == 1
        await _deliver_a(harness, clock, a, 14)
        assert await harness.scan() == 0
        clock.now = 4200
        first.set()
        await _until(lambda: len(writer.prompts) == 2)

        harness.perception.clear()
        reads.clear()
        assert await harness.scan() == 0
        assert reads == [(14, 14)]
        assert await harness.pending() == {a: PendingProgress(14, 14, 4020, 2000)}
        clock.now = 5821
        assert await harness.scan() == 1
        second.set()
        await _until(lambda: harness.covered(a) == 14)

    reads.clear()
    async with running(writer=_Writer()) as harness:
        assert await harness.scan() == 0
        assert (reads, harness.covered(a)) == ([], 14)


async def test_a_running_scheduler_writes_the_history_left_by_the_last_run(running, clock, reads):
    """上次写到第 8 轮，原文已有 14 轮，队列随上次运行清空。重启后没有新请求，调度器的首次检查从
    已写的第 8 轮之后补读 9～14，先写到 13，停顿到期后续写最后一轮。再完成一次周期检查也不会重复
    写作。"""
    async with running(enabled=("topics", "short_term")) as harness:
        a, _ = await _written_until_8(harness, clock)
        await _deliver_a(harness, clock, a, 9, 10, 11, 12, 13, 14)

    clock.now = 5820
    reads.clear()
    writer = _Writer()
    scheduler = AsyncMaintenanceScheduler(tick_seconds=0.01)
    async with running(writer=writer, scheduler=scheduler) as harness:
        await _until(lambda: harness.covered(a) == 13)
        clock.now = 5821
        await _until(lambda: harness.covered(a) == 14)
        key = "patchouli.perception_scan"
        previous = scheduler.get_status()[key]["run_count"]

        def checked_again() -> bool:
            state = scheduler.get_status()[key]
            return state["run_count"] > previous and not state["running"]

        await _until(checked_again)
        assert scheduler.get_status()[key]["failure_count"] == 0
        assert harness.covered(a) == 14

    assert [_seen(prompt)[1] for prompt in writer.prompts] == [[9, 10], [11, 12, 13], [14]]
    assert reads == [(9, 14), (9, 10), (11, 13), (14, 14)]


async def test_stopping_while_the_model_writes_keeps_what_it_needs_until_the_write_ends(running):
    """A 的首项暂时失败、等着重试，A 的第二项在后面等，B 超窗而暂停；之后到来的 C 的首项停在模型里时
    请求停止：接纳随即停止，局部路由与书库仍可用，没有新原文时划分为空，C 却仍在写；取消停止的等待
    也不提前拆掉它们。C 写成、消费者退出之后才闭馆。重新开馆后按已写位置补读：C 不再交出，A 与 B 从头
    规划。C 在 A、B 都有了结局之后才交接：只有一个消费者，先领取的一项停在模型里会挡住其余话题。"""
    writer = _Writer()
    async with running(writer=writer, progress_record_after_tokens=1) as harness:
        writer.fail_on("a1", ModelProviderError("busy"))
        writer.fail_on("b1", ModelContextWindowExceededError("too long"))
        gate = writer.pause_on("c1")
        a = await harness.deliver("a1")
        await harness.deliver("a2", a)
        b = await harness.deliver("b1")
        assert await harness.scan() == 2
        await _until(lambda: len(writer.prompts) == 2)
        c = await harness.deliver("c1")
        assert await harness.scan() == 1
        await _until(lambda: len(writer.prompts) == 3)

        stopping = asyncio.create_task(harness.system.stop())
        await _yield_loop()
        with pytest.raises(WorkQueueClosedError):
            await harness.bus.request(R.PROGRESS_ACCEPT, tasks=(ProgressTask(HERE, c, 2, 2),))
        assert await harness.plan() == {}
        assert await harness.positions(c) == (1, 0)

        stopping.cancel()
        await _yield_loop()
        assert not stopping.done()
        assert await harness.plan() == {}

        gate.set()
        with pytest.raises(asyncio.CancelledError):
            await stopping
        assert harness.bus.list_routes() == []

    rewriter = _Writer()
    async with running(writer=rewriter, progress_record_after_tokens=1) as harness:
        assert [harness.covered(topic_id) for topic_id in (a, b, c)] == [0, 0, 1]
        assert await harness.scan() == 2
        await _until(lambda: (harness.covered(a), harness.covered(b)) == (2, 1))

    assert len(writer.prompts) == 3
    assert [_seen(prompt) for prompt in rewriter.prompts] == [
        ([], [1]),
        ([], [1]),
        (["第 1～1 轮的进展"], [2]),
    ]


# ---- 不规划时两座库照常各自读取 ----


async def _timeline_reads(harness: _Harness, a: str) -> tuple[int | None, list[int]]:
    """A 的时间线末位，以及按位置读回的第 11～14 轮。"""
    ends = await harness.bus.request(R.TOPIC_GET_TIMELINE_POSITIONS, belong_to=HERE)
    rows = await harness.bus.request(
        R.TOPIC_GET_INTERACTIONS, belong_to=HERE, topic_id=a, first_position=11, last_position=14
    )
    return ends[a], [row.position for row in rows]


async def _progress_read(harness: _Harness, a: str) -> dict[str, int]:
    """A 的进展写到的位置；没有接纳与执行时，已安排位置与它相同。"""
    written = await harness.bus.request(R.SHORT_TERM_LAST_POSITIONS, belong_to=HERE, topic_ids=(a,))
    scheduled = await harness.bus.request(
        R.SHORT_TERM_GET_SCHEDULED_UNTIL, belong_to=HERE, topic_ids=(a,)
    )
    assert scheduled == written
    return written


async def test_each_library_reads_back_without_planning(running, clock):
    """A 有 14 轮、进展写到第 10 轮。只开话题、只开短期、两库同开而不规划时，读取都由各自的库回答，
    没有接纳与执行，已安排就是已写，规划入口没有接通；之后开启规划，从同一份数据得出与时间线相同的
    任务。"""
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


# ---- 归属与停用：只预览，每一轮都越过积量阈值，各成一段 ----


async def test_each_workspace_gets_only_its_own_tasks(running):
    async with running(progress_record_after_tokens=1) as harness:
        a = await harness.deliver("a1")
        d = await harness.deliver("d1", belong_to=ELSEWHERE)
        assert await harness.plan() == {a: [(1, 1)]}

        await harness.deliver("d2", d, belong_to=ELSEWHERE)
        assert await harness.plan() == {a: [(1, 1)]}
        assert await harness.plan(ELSEWHERE) == {d: [(1, 1), (2, 2)]}


async def test_a_topic_disabled_before_the_first_scan_gives_no_tasks(running, tmp_path):
    """开馆时原文就缺了的话题不划出段，也不妨碍同一归属的其他话题；其他归属看不到它。"""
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
    """读取新增原文时才发现 A 缩短：这一次原样报错，不交出空结果，同时到来的 B 的新一轮下次照样发现；
    之后 A 停用，不再划出它的段。"""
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
