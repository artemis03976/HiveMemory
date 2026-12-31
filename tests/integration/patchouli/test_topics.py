"""独立运行的 Patchouli 经公开入口接收交互：中断、重交、越权与业务开关，都不改变已经写成的时间线；
只装话题库时，读者经局部总线观测时间线，各自按上次观测求增量。"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

import pytest

from hivememory.components.bus.arguments import RouteArgumentError
from hivememory.components.bus.async_bus import AsyncSystemBus
from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.config.patchouli import PatchouliConfig
from hivememory.core.constants import SYSTEM_AGENT_ID
from hivememory.core.errors import (
    OperationDeniedError,
    ResourceNotFoundError,
    StorageOfflineError,
    StorageWriteError,
    TopicConflictError,
    WorkspaceMismatchError,
)
from hivememory.core.models import IdentityScope, Interaction
from hivememory.memory_library.topics import store as topic_store
from hivememory.memory_library.topics.index import TopicIndex
from hivememory.memory_library.topics.models import TimelineObservation
from hivememory.patchouli.contracts import NEW_TOPIC, InteractionReceipt, PatchouliRoutes
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes as R
from hivememory.patchouli.system import PatchouliSystem
from tests.helpers.topics import TOPIC_B, make_background_interaction, make_interaction
from tests.helpers.workspace import make_identity_scope

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

HERE = make_identity_scope(agent_id=SYSTEM_AGENT_ID)
ELSEWHERE = make_identity_scope(agent_id=SYSTEM_AGENT_ID, workspace_id="other_workspace")


@pytest.fixture
def root(tmp_path) -> Path:
    """话题目录，首次启动之前不存在。"""
    return tmp_path / "topics"


def _config(root: Path, *, topics: bool = True) -> PatchouliConfig:
    return PatchouliConfig.model_validate(
        {
            "topics": {"enabled": topics},
            "agent_profiles": {"enabled": True},
            "memory_library": {
                "topics": {"root_dir": str(root)},
                "agent_profiles": {"root_dir": str(root.parent / "agent_profiles")},
            },
        }
    )


@asynccontextmanager
async def _running(root: Path) -> AsyncIterator[GlobalSystemBus]:
    """启动一次独立的 Patchouli，结束时停止；再次进入代表重启。"""
    bus = GlobalSystemBus()
    patchouli = PatchouliSystem(config=_config(root), global_bus=bus)
    await patchouli.start()
    try:
        yield bus
    finally:
        await patchouli.stop()


async def _deliver(
    bus: GlobalSystemBus,
    interaction: Interaction,
    target: str = NEW_TOPIC,
    scope: IdentityScope = HERE,
) -> InteractionReceipt:
    return await bus.request(
        PatchouliRoutes.TOPIC_RECEIVE,
        identity_scope=scope,
        requested_topic_id=target,
        interaction=interaction,
    )


def _files(root: Path) -> dict[str, bytes]:
    return {path.stem: path.read_bytes() for path in root.glob("*.jsonl")}


def _fail_first_turn(patch: pytest.MonkeyPatch) -> None:
    """建立话题的一行照常写入，下一行一个字节也没有写成。"""
    write_line = topic_store.write_line
    written = []

    def fail_second(file, line):
        if written:
            raise OSError("disk full")
        written.append(line)
        write_line(file, line)

    patch.setattr(topic_store, "write_line", fail_second)


def _fail_index(patch: pytest.MonkeyPatch) -> None:
    def fail(*args):
        raise sqlite3.OperationalError("disk I/O error")

    patch.setattr(TopicIndex, "add_interaction", fail)


@pytest.mark.parametrize(
    ("interrupt", "restart", "same_topic", "appended"),
    [
        (_fail_first_turn, False, True, True),
        (_fail_first_turn, True, False, True),
        (_fail_index, False, True, False),
        (_fail_index, True, True, False),
    ],
    ids=[
        "unwritten-same-run",
        "unwritten-after-restart",
        "written-same-run",
        "written-after-restart",
    ],
)
async def test_interrupted_new_topic_is_retried_by_what_was_written(
    root, interrupt, restart, same_topic, appended
):
    """新开话题之后写入中断，再次要求新开。

    同一次运行内沿用原来的话题；同一实例停止再启动之后只认已经写成的原文，没有写成就另开一个，
    原话题留空。两种情况下这一轮都只写成一份。
    """
    turn = make_interaction("i1", "帮我看看这个报错")
    bus = GlobalSystemBus()
    patchouli = PatchouliSystem(config=_config(root), global_bus=bus)
    await patchouli.start()
    try:
        with pytest.MonkeyPatch.context() as patch:
            interrupt(patch)
            with pytest.raises(StorageWriteError):
                await _deliver(bus, turn)
        [first_topic] = _files(root)
        if restart:
            await patchouli.stop()
            await patchouli.start()

        receipt = await _deliver(bus, turn)

        assert (receipt.topic_id == first_topic, receipt.position, receipt.appended) == (
            same_topic,
            1,
            appended,
        )
        assert await _deliver(bus, turn) == replace(receipt, appended=False)
        files = _files(root)
        assert first_topic in files and len(files) == (1 if same_topic else 2)
        lines = [
            json.loads(line) for content in files.values() for line in content.splitlines()[1:]
        ]
        assert [line["interaction"]["interaction_id"] for line in lines] == ["i1"]
    finally:
        await patchouli.stop()


async def test_concurrent_delivery_of_one_turn_appends_once(root):
    async with _running(root) as bus:
        receipts = await asyncio.gather(*(_deliver(bus, make_interaction("i1")) for _ in range(3)))

    assert sorted(receipt.appended for receipt in receipts) == [False, False, True]
    assert len({replace(receipt, appended=False) for receipt in receipts}) == 1
    [content] = _files(root).values()
    assert len(content.splitlines()) == 2


async def test_refused_delivery_changes_nothing_and_reveals_nothing(root):
    """拒绝之后没有新文件、没有新的一轮；另一个 Workspace 得不到原话题的标识与位置。"""
    async with _running(root) as bus:
        first = await _deliver(bus, make_interaction("i1"))
        before = _files(root)
        agent = make_identity_scope(agent_id="reviewer")
        refusals = [
            (OperationDeniedError, _deliver(bus, make_interaction("i2"), scope=agent)),
            (ResourceNotFoundError, _deliver(bus, make_interaction("i2"), TOPIC_B)),
            (TopicConflictError, _deliver(bus, make_interaction("i1", "换了一个问题"))),
            (WorkspaceMismatchError, _deliver(bus, make_interaction("i1"), scope=ELSEWHERE)),
            (
                WorkspaceMismatchError,
                _deliver(bus, make_interaction("i2"), first.topic_id, scope=ELSEWHERE),
            ),
        ]
        for error, delivery in refusals:
            with pytest.raises(error) as caught:
                await delivery
            assert first.topic_id not in f"{caught.value} {caught.value.details}"
        with pytest.raises(RouteArgumentError, match="requested_topic_id"):
            await bus.request(  # type: ignore[call-arg]
                PatchouliRoutes.TOPIC_RECEIVE,
                identity_scope=HERE,
                interaction=make_interaction("i2"),
            )

        assert _files(root) == before
        following = await _deliver(bus, make_interaction("i2"), first.topic_id)
    assert following.position == 2


async def test_topics_stay_while_the_business_is_disabled(root):
    """关闭后没有人回答，文件原样保留；重新启用仍能认出原来的一轮。"""
    async with _running(root) as bus:
        first = await _deliver(bus, make_interaction("i1"))
    saved = {path.name: path.read_bytes() for path in root.iterdir()}

    bus = GlobalSystemBus()
    without_topics = PatchouliSystem(config=_config(root, topics=False), global_bus=bus)
    await without_topics.start()
    with pytest.raises(KeyError, match="not registered"):
        await _deliver(bus, make_interaction("i1"))
    await without_topics.stop()
    assert {path.name: path.read_bytes() for path in root.iterdir()} == saved

    async with _running(root) as bus:
        assert await _deliver(bus, make_interaction("i1")) == replace(first, appended=False)


async def test_failed_start_releases_the_directory_and_its_routes(root):
    """目录被占用或路由被占用时启动失败，不留下路由也不占着目录；障碍消除后同一实例可以启动。"""

    async def occupant(
        *, identity_scope: IdentityScope, requested_topic_id: str, interaction: Interaction
    ) -> InteractionReceipt:
        return InteractionReceipt("occupant", requested_topic_id, 1, 0.0, True)

    bus = GlobalSystemBus()
    patchouli = PatchouliSystem(config=_config(root), global_bus=bus)

    async with _running(root) as other_bus:
        with pytest.raises(StorageOfflineError):
            await patchouli.start()
        assert bus.list_routes() == []
        first = await _deliver(other_bus, make_interaction("i1"))

    bus.register(PatchouliRoutes.TOPIC_RECEIVE, occupant)
    with pytest.raises(RuntimeError, match=PatchouliRoutes.TOPIC_RECEIVE):
        await patchouli.start()
    assert bus.list_routes() == [PatchouliRoutes.TOPIC_RECEIVE]
    # 目录已经放开，另一个实例可以打开。
    async with _running(root):
        pass

    bus.unregister(PatchouliRoutes.TOPIC_RECEIVE)
    await patchouli.start()
    assert await _deliver(bus, make_interaction("i1")) == replace(first, appended=False)
    await patchouli.stop()


async def test_timeline_survives_the_loss_of_its_index(root):
    """新开、续接、停止后移除索引：重启再交回首轮，回执仍指向第一轮，两轮原文与首次时间都没有改变。"""
    async with _running(root) as bus:
        first = await _deliver(bus, make_interaction("i1"))
        second = await _deliver(bus, make_background_interaction("i2"), first.topic_id)
    before = _files(root)
    (root / "index.db").unlink()

    async with _running(root) as bus:
        assert await _deliver(bus, make_interaction("i1")) == replace(first, appended=False)
        again = await _deliver(bus, make_background_interaction("i2"))
    assert again == replace(second, appended=False)
    assert (second.topic_id, second.position) == (first.topic_id, 2)
    assert _files(root) == before
    [content] = before.values()
    assert len(content.splitlines()) == 3


async def test_the_clock_given_at_assembly_dates_the_topic_and_each_first_receipt(root):
    """装配时给出的时钟就是话题库的取时：建题与每轮首次接收都取它此刻的值，重交返回首次的时刻。"""
    clock = [100.0]
    bus = GlobalSystemBus()
    patchouli = PatchouliSystem(config=_config(root), global_bus=bus, clock=lambda: clock[0])
    await patchouli.start()
    try:
        first = await _deliver(bus, make_interaction("i1"))
        clock[0] = 3700.0
        second = await _deliver(bus, make_interaction("i2"), first.topic_id)
        again = await _deliver(bus, make_interaction("i1"))
    finally:
        await patchouli.stop()

    assert (first.received_at, second.received_at, again.received_at) == (100.0, 3700.0, 100.0)
    [content] = _files(root).values()
    assert json.loads(content.splitlines()[0])["created_at"] == 100.0


# ---- 只装话题库：读者经局部总线观测时间线，各自按上次观测求增量 ----


@asynccontextmanager
async def _topics_only(root: Path) -> AsyncIterator[tuple[GlobalSystemBus, AsyncSystemBus]]:
    """只装话题库启动一次，交出公开总线与 Patchouli 的局部总线。"""
    bus = GlobalSystemBus()
    config = PatchouliConfig.model_validate(
        {"topics": {"enabled": True}, "memory_library": {"topics": {"root_dir": str(root)}}}
    )
    patchouli = PatchouliSystem(config=config, global_bus=bus)
    await patchouli.start()
    try:
        yield bus, patchouli.local_bus
    finally:
        await patchouli.stop()


class _Timelines:
    """经公开入口续写 A、B、C 三个话题，经局部总线观测与按区间读回；结果都按话题名列出。"""

    def __init__(self, bus: GlobalSystemBus, local_bus: AsyncSystemBus) -> None:
        self._bus = bus
        self._local_bus = local_bus
        self._topics: dict[str, str] = {}
        self._turns: dict[str, int] = {}

    async def write(self, name: str, through: int) -> None:
        """把话题 ``name`` 续写到第 ``through`` 轮；第 n 轮的交互标识是名字的小写加 n。"""
        for position in range(self._turns.get(name, 0) + 1, through + 1):
            turn = make_interaction(f"{name.lower()}{position}")
            receipt = await _deliver(self._bus, turn, self._topics.get(name, NEW_TOPIC))
            self._topics[name] = receipt.topic_id
        self._turns[name] = through

    async def observe(self, at: float) -> TimelineObservation:
        workspace = HERE.workspace_identity
        positions = await self._local_bus.request(
            R.TOPIC_GET_TIMELINE_POSITIONS, belong_to=workspace
        )
        return TimelineObservation(workspace, at, positions)

    def named(self, by_topic: Mapping[str, object]) -> dict[str, object]:
        names = {topic_id: name for name, topic_id in self._topics.items()}
        return {names[topic_id]: value for topic_id, value in by_topic.items()}

    async def read_back(self, spans: Mapping[str, tuple[int, int]]) -> dict[str, list[str]]:
        """按各话题的区间读回的交互标识。"""
        read = {}
        for topic_id, (first, last) in spans.items():
            rows = await self._local_bus.request(
                R.TOPIC_GET_INTERACTIONS,
                belong_to=HERE.workspace_identity,
                topic_id=topic_id,
                first_position=first,
                last_position=last,
            )
            read[topic_id] = [row.interaction.interaction_id for row in rows]
        return self.named(read)


@pytest.mark.parametrize("first_reader", ["behind", "ahead"])
async def test_two_readers_each_get_the_turns_after_their_own_last_observation(root, first_reader):
    """读者“落后”只在第 300 秒观测过，读者“领先”在第 300 秒与第 3,720 秒观测过。第 3,900 秒两者各自
    观测，按自己的上次观测求增量并读回原文；谁先观测都不改变对方的结果。之后续写的轮次不改变已经
    取得的观测，下一次观测只交出新增的一轮。"""
    async with _topics_only(root) as (bus, local_bus):
        timelines = _Timelines(bus, local_bus)
        await timelines.write("A", 10)
        await timelines.write("B", 3)
        behind_last = ahead_first = await timelines.observe(300)
        assert timelines.named(behind_last.positions) == {"A": 10, "B": 3}

        await timelines.write("A", 12)
        ahead_last = await timelines.observe(3720)
        assert timelines.named(ahead_last.positions) == {"A": 12, "B": 3}
        assert timelines.named(ahead_last.diff(ahead_first)) == {"A": (11, 12)}

        await timelines.write("A", 13)
        await timelines.write("B", 4)
        await timelines.write("C", 2)
        readers = {"behind": behind_last, "ahead": ahead_last}
        order = [first_reader, *(name for name in readers if name != first_reader)]
        current = {name: await timelines.observe(3900) for name in order}
        spans = {name: current[name].diff(readers[name]) for name in order}

        assert timelines.named(current["behind"].positions) == {"A": 13, "B": 4, "C": 2}
        assert current["ahead"].positions == current["behind"].positions
        assert timelines.named(spans["behind"]) == {"A": (11, 13), "B": (4, 4), "C": (1, 2)}
        assert timelines.named(spans["ahead"]) == {"A": (13, 13), "B": (4, 4), "C": (1, 2)}
        assert await timelines.read_back(spans["behind"]) == {
            "A": ["a11", "a12", "a13"],
            "B": ["b4"],
            "C": ["c1", "c2"],
        }
        assert await timelines.read_back(spans["ahead"]) == {
            "A": ["a13"],
            "B": ["b4"],
            "C": ["c1", "c2"],
        }

        await timelines.write("A", 14)
        assert timelines.named(current["behind"].positions) == {"A": 13, "B": 4, "C": 2}
        later = await timelines.observe(4020)
        assert timelines.named(later.diff(current["behind"])) == {"A": (14, 14)}
