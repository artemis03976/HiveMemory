"""TopicFamiliar：指定话题与新开话题各自怎样执行，回执说明一轮交互实际在哪里。"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from hivememory.core.errors import ResourceNotFoundError, StorageReadError
from hivememory.memory_library.topics.file_storage import FileTopicStorage
from hivememory.memory_library.topics.store import TopicStore
from hivememory.patchouli.contracts import NEW_TOPIC, InteractionReceipt
from hivememory.patchouli.services.topics import TopicFamiliar
from tests.helpers.topics import (
    TOPIC_A,
    TOPIC_B,
    make_background_interaction,
    make_interaction,
    make_topic,
)
from tests.helpers.workspace import make_workspace_identity

pytestmark = pytest.mark.asyncio

HERE = make_workspace_identity()
MISSING = "0c000000-0000-4000-8000-000000000003"


@pytest.fixture
def root(tmp_path) -> Path:
    return tmp_path / "topics"


@pytest.fixture
def store(root) -> Iterator[TopicStore]:
    store = TopicStore(FileTopicStorage(root), clock=lambda: 1000.0)
    store.open()
    yield store
    store.close()


@pytest.fixture
def familiar(store) -> TopicFamiliar:
    return TopicFamiliar(store)


def _topic_files(root: Path) -> list[str]:
    return sorted(path.stem for path in root.glob("*.jsonl"))


async def test_turn_is_appended_to_the_requested_topic(familiar, store):
    store.create(make_topic(TOPIC_A))
    store.append(HERE, TOPIC_A, make_interaction("i1"))

    receipt = await familiar.receive(
        belong_to=HERE, requested_topic_id=TOPIC_A, interaction=make_background_interaction("i2")
    )

    assert receipt == InteractionReceipt("i2", TOPIC_A, 2, 1000.0, True)


@pytest.mark.parametrize(
    ("interaction", "summary"),
    [
        (make_interaction("i1", "帮我看看\n这个报错"), "帮我看看\n这个报错"),
        (make_interaction("i1", "问" * 2000), "问" * 500),
        (make_background_interaction("i1"), ""),
    ],
    ids=["short-request", "long-request", "without-request"],
)
async def test_new_topic_starts_from_the_user_request(familiar, store, interaction, summary):
    """标题留空，摘要是请求的开头，不附加随语言变化的文字；没有请求时留空，不补造。"""
    receipt = await familiar.receive(
        belong_to=HERE, requested_topic_id=NEW_TOPIC, interaction=interaction
    )

    topic = store.get(HERE, receipt.topic_id)
    assert (topic.topic_title, topic.topic_summary) == ("", summary)
    assert (receipt.position, receipt.appended) == (1, True)


async def test_each_new_request_opens_its_own_topic(familiar, root):
    """交互标识不同就是另一轮，正文相同也各开一个话题。"""
    receipts = [
        await familiar.receive(
            belong_to=HERE, requested_topic_id=NEW_TOPIC, interaction=make_interaction(key, "继续")
        )
        for key in ("i1", "i2")
    ]

    assert sorted(receipt.topic_id for receipt in receipts) == _topic_files(root)
    assert len(_topic_files(root)) == 2


@pytest.mark.parametrize(
    "target", [NEW_TOPIC, TOPIC_B, MISSING], ids=["new-topic", "another-topic", "missing-topic"]
)
async def test_redelivery_returns_the_first_place(familiar, store, root, target):
    """已经写在 A 的一轮再次交付，无论要求新开还是改投别处，都回到 A，也不多建话题。"""
    store.create(make_topic(TOPIC_A))
    store.create(make_topic(TOPIC_B))
    await familiar.receive(
        belong_to=HERE, requested_topic_id=TOPIC_A, interaction=make_interaction("i1")
    )

    receipt = await familiar.receive(
        belong_to=HERE, requested_topic_id=target, interaction=make_interaction("i1")
    )

    assert receipt == InteractionReceipt("i1", TOPIC_A, 1, 1000.0, False)
    assert _topic_files(root) == [TOPIC_A, TOPIC_B]


@pytest.mark.parametrize("target", ["", "  ", "看展出行", TOPIC_A.upper()])
async def test_malformed_target_is_refused_even_for_a_received_turn(familiar, store, root, target):
    """空白与不规范的目标不当作要求新开；已经写成的一轮带着它重交，也不给出成功的回执。"""
    store.create(make_topic(TOPIC_A))
    store.append(HERE, TOPIC_A, make_interaction("received"))

    for interaction_id in ("received", "new"):
        with pytest.raises(ResourceNotFoundError) as caught:
            await familiar.receive(
                belong_to=HERE,
                requested_topic_id=target,
                interaction=make_interaction(interaction_id),
            )
        assert caught.value.details == {"resource": "topic", "topic_id": target}
    assert store.lookup(HERE, "new") is None
    assert _topic_files(root) == [TOPIC_A]


async def test_no_topic_is_opened_when_the_lookup_fails(root):
    """查不清是否已经收下时报告故障，不能当作新的一轮去建话题。"""
    store = TopicStore(FileTopicStorage(root))
    store.open()
    store.create(make_topic(TOPIC_A))
    store.append(HERE, TOPIC_A, make_interaction("i1"))
    store.close()
    path = root / f"{TOPIC_A}.jsonl"
    path.write_bytes(path.read_bytes()[:-10])

    store.open()
    with pytest.raises(StorageReadError):
        await TopicFamiliar(store).receive(
            belong_to=HERE, requested_topic_id=NEW_TOPIC, interaction=make_interaction("i1")
        )
    store.close()

    assert _topic_files(root) == [TOPIC_A]
