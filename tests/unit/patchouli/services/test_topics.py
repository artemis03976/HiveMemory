"""TopicFamiliar：确定话题与接收整轮时怎样核对选择、取新话题的摘要，回执说明一轮交互实际在哪里。"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from hivememory.core.errors import ResourceNotFoundError
from hivememory.memory_library.topics.store import TopicStore
from hivememory.patchouli.contracts import NEW_TOPIC, InteractionReceipt
from hivememory.patchouli.services.topics import TopicFamiliar
from tests.helpers.topics import make_background_interaction, make_interaction
from tests.helpers.workspace import make_workspace_identity

pytestmark = pytest.mark.asyncio

HERE = make_workspace_identity()
MISSING = "0c000000-0000-4000-8000-000000000003"


@pytest.fixture
def root(tmp_path) -> Path:
    return tmp_path / "topics"


@pytest.fixture
def store(root) -> Iterator[TopicStore]:
    store = TopicStore(root, clock=lambda: 1000.0)
    store.open()
    yield store
    store.close()


@pytest.fixture
def familiar(store) -> TopicFamiliar:
    return TopicFamiliar(store)


def _topic_files(root: Path) -> list[str]:
    return sorted(path.stem for path in root.glob("*.jsonl"))


async def test_turn_is_appended_to_the_requested_topic(familiar, store):
    a = store.create_topic(HERE).topic_id
    store.append_interaction(HERE, make_interaction("i1"), a)

    receipt = await familiar.receive(
        belong_to=HERE, requested_topic_id=a, interaction=make_background_interaction("i2")
    )

    assert receipt == InteractionReceipt("i2", a, 2, 1000.0, True)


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

    topic = store.get_topic(HERE, receipt.topic_id)
    assert (topic.topic_title, topic.topic_summary) == ("", summary)
    assert (receipt.position, receipt.appended) == (1, True)


@pytest.mark.parametrize(
    ("request_excerpt", "summary"),
    [("问" * 2000, "问" * 500), ("", "")],
    ids=["long-request", "without-request"],
)
async def test_topic_determined_in_advance_starts_from_the_given_excerpt(
    familiar, store, request_excerpt, summary
):
    topic_id = familiar.determine_topic(
        belong_to=HERE, requested_topic_id=NEW_TOPIC, interaction_id="a", summary=request_excerpt
    )

    assert store.get_topic(HERE, topic_id).topic_summary == summary


async def test_turn_arrives_in_the_topic_determined_for_it(familiar, root):
    """先确定的话题优先：之后再确定一个没有用到的目标不报错，整轮要求新开也写进原来的话题。"""
    a = familiar.determine_topic(
        belong_to=HERE, requested_topic_id=NEW_TOPIC, interaction_id="a", summary="跑评测"
    )
    assert (
        familiar.determine_topic(belong_to=HERE, requested_topic_id=MISSING, interaction_id="a")
        == a
    )

    receipt = await familiar.receive(
        belong_to=HERE, requested_topic_id=NEW_TOPIC, interaction=make_interaction("a", "跑评测")
    )

    assert receipt == InteractionReceipt("a", a, 1, 1000.0, True)
    assert _topic_files(root) == [a]


@pytest.mark.parametrize("target", [NEW_TOPIC, MISSING], ids=["new-topic", "missing-topic"])
async def test_redelivery_reports_the_first_place(familiar, store, root, target):
    """已经写在 A 的一轮再次交付，无论要求新开还是改投不存在的话题，回执都指向 A，不多建话题也不改摘要。"""
    a = store.create_topic(HERE).topic_id
    await familiar.receive(belong_to=HERE, requested_topic_id=a, interaction=make_interaction("i1"))

    receipt = await familiar.receive(
        belong_to=HERE, requested_topic_id=target, interaction=make_interaction("i1")
    )

    assert receipt == InteractionReceipt("i1", a, 1, 1000.0, False)
    assert store.get_topic(HERE, a).topic_summary == ""
    assert _topic_files(root) == [a]


@pytest.mark.parametrize("target", ["", "  ", "看展出行", MISSING.upper()])
async def test_malformed_target_is_refused_even_for_a_received_turn(familiar, store, root, target):
    """空白与不规范的目标不当作要求新开；已经写成的一轮带着它重交或再确定，也不给出成功的结果。"""
    a = store.create_topic(HERE).topic_id
    store.append_interaction(HERE, make_interaction("received"), a)

    for interaction_id in ("received", "new"):
        with pytest.raises(ResourceNotFoundError) as caught:
            await familiar.receive(
                belong_to=HERE,
                requested_topic_id=target,
                interaction=make_interaction(interaction_id),
            )
        assert caught.value.details == {"resource": "topic", "topic_id": target}
        with pytest.raises(ResourceNotFoundError) as caught:
            familiar.determine_topic(
                belong_to=HERE, requested_topic_id=target, interaction_id=interaction_id
            )
        assert caught.value.details == {"resource": "topic", "topic_id": target}
    assert store.topic_of(HERE, "new") is None
    assert _topic_files(root) == [a]
