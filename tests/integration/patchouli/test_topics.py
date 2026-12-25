"""独立运行的 Patchouli 经公开入口接收交互：中断、重交、越权与业务开关，都不改变已经写成的时间线。"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

import pytest

from hivememory.components.bus.arguments import RouteArgumentError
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
from hivememory.memory_library.topics import file_storage
from hivememory.memory_library.topics.index import TopicIndex
from hivememory.patchouli.contracts import NEW_TOPIC, InteractionReceipt, PatchouliRoutes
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
    write_line = file_storage.write_line
    written = []

    def fail_second(file, line):
        if written:
            raise OSError("disk full")
        written.append(line)
        write_line(file, line)

    patch.setattr(file_storage, "write_line", fail_second)


def _fail_index(patch: pytest.MonkeyPatch) -> None:
    def fail(*args):
        raise sqlite3.OperationalError("disk I/O error")

    patch.setattr(TopicIndex, "add_interaction", fail)


@pytest.mark.parametrize(
    ("interrupt", "appended"),
    [(_fail_first_turn, True), (_fail_index, False), (None, False)],
    ids=["before-first-turn", "before-index", "receipt-lost"],
)
async def test_interrupted_new_topic_leaves_one_topic_and_one_turn(root, interrupt, appended):
    """中断后重启，以同一标识再次要求新开：沿用同一个话题与它的建立时间，原文只有一轮。"""
    interaction = make_interaction("i1", "帮我看看这个报错")
    async with _running(root) as bus:
        with pytest.MonkeyPatch.context() as patch:
            if interrupt is None:
                await _deliver(bus, interaction)
            else:
                interrupt(patch)
                with pytest.raises(StorageWriteError):
                    await _deliver(bus, interaction)
    [(topic_id, content)] = _files(root).items()
    created = content.splitlines()[0]

    async with _running(root) as bus:
        receipt = await _deliver(bus, interaction)

    assert (receipt.topic_id, receipt.position, receipt.appended) == (topic_id, 1, appended)
    [(_, content)] = _files(root).items()
    first, turn = content.splitlines()
    assert first == created
    assert json.loads(turn)["interaction"]["turn_events"][0]["content"] == "帮我看看这个报错"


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
