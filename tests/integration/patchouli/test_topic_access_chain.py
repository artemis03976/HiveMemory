"""Topic 访问链路与 Workspace hard boundary 集成测试。

驱动真实组件协作：
    TopicManagementService / InteractionSubmissionService → 本地总线（生产局部路由表）→
    TopicFamiliar → TopicRuntime → 各 Workspace 的话题状态与话题库（临时目录）；读详情时另经
    ShortTermFamiliar → ShortTermRuntime → 临时目录中的 SQLite 短期库

测试验证话题的全局身份、Workspace 归属校验、为一轮确认话题（确认已有话题、建立新话题）的
可观察结果，读取选中话题不改变话题池，公开读取以取得概况时的事实为准（两次请求之间的追加、改名与
换出不改变结果），以及后台读者经局部路由在重启后发现池外话题的新轮次、按固定位置回读原文与计量，
计量只在给出的 Workspace 中读取；按标识读池外话题的详情不改变话题池，进展取自短期库，读取期间
收到的新一轮不混入结果。
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest

from hivememory.core.errors import ResourceNotFoundError
from hivememory.core.models import ProgressEntry
from hivememory.memory_library.short_term import SQLiteShortTermStorage
from hivememory.patchouli.application import (
    InteractionSubmissionService,
    TopicManagementService,
)
from hivememory.patchouli.contracts.local_routes import (
    PatchouliLocalRoutes,
    read_topic_interactions,
)
from hivememory.patchouli.short_term.runtime import ShortTermRuntime
from hivememory.patchouli.topics.state import NEW_TOPIC
from tests.helpers.sessions import make_interaction
from tests.helpers.topics import open_topic_services
from tests.helpers.workspace import make_identity_scope

MAIN = make_identity_scope(user_id="u1", agent_id="a1", workspace_id="main_workspace")
ISOLATED = make_identity_scope(user_id="u1", agent_id="a1", workspace_id="isolation_workspace")


@asynccontextmanager
async def _topic_boundary(
    tmp_path, *, pool_capacity: int = 5
) -> AsyncIterator[tuple[TopicManagementService, InteractionSubmissionService]]:
    """组装经本地总线共用一个话题使魔的话题管理与交互提交服务；不配置命名模型。"""
    async with open_topic_services(tmp_path / "topics", pool_capacity=pool_capacity) as services:
        yield services.topics, services.submissions


async def _new_topic(topics: TopicManagementService, scope, interaction_id: str) -> str:
    return await topics.prepare_topic(
        identity_scope=scope,
        interaction_id=interaction_id,
        target_topic_id=NEW_TOPIC,
        user_message=f"{interaction_id} 的请求",
    )


@pytest.mark.asyncio
async def test_get_topic_data_is_pure_read(tmp_path):
    """读取选中话题返回元信息与最近几轮，不算一次访问：话题池的先后不变。"""
    async with _topic_boundary(tmp_path) as (topics, submissions):
        older, newer = [
            (
                await submissions.submit_interaction(
                    identity_scope=MAIN,
                    interaction=make_interaction(interaction_id, "问题", "回答"),
                    target_topic_id=NEW_TOPIC,
                    origin="workspace_port",
                )
            ).topic_id
            for interaction_id in ("i-older", "i-newer")
        ]
        result = await topics.get_topic_data(identity_scope=MAIN, topic_id=older, recent_limit=5)
        pool = [
            snapshot.topic_id for snapshot in await topics.list_active_topics(identity_scope=MAIN)
        ]

    assert result.topic.topic_id == older
    assert [placed.interaction.interaction_id for placed in result.interactions] == ["i-older"]
    assert pool == [newer, older]


@pytest.mark.asyncio
async def test_topics_of_different_workspaces_are_distinct_and_hidden_from_each_other(tmp_path):
    """捕获 Topic ID 被错误建模为 Workspace-local、进而允许跨域读写的缺陷。"""
    other_user = make_identity_scope(user_id="u2", agent_id="a1", workspace_id="main_workspace")
    async with _topic_boundary(tmp_path) as (topics, _):
        main_topic = await _new_topic(topics, MAIN, "i-main")
        isolated_topic = await _new_topic(topics, ISOLATED, "i-isolated")

        own_reads = [
            await topics.get_topic_data(identity_scope=MAIN, topic_id=main_topic, recent_limit=1),
            await topics.get_topic_data(
                identity_scope=ISOLATED, topic_id=isolated_topic, recent_limit=1
            ),
        ]
        foreign_reads = [
            await topics.get_topic_data(
                identity_scope=ISOLATED, topic_id=main_topic, recent_limit=1
            ),
            await topics.get_topic_data(
                identity_scope=MAIN, topic_id=isolated_topic, recent_limit=1
            ),
            await topics.get_topic_data(
                identity_scope=other_user, topic_id=main_topic, recent_limit=1
            ),
        ]
        listed = {
            name: [
                snapshot.topic_id
                for snapshot in await topics.list_active_topics(
                    identity_scope=scope, include_empty=True
                )
            ]
            for name, scope in (("main", MAIN), ("isolated", ISOLATED), ("other", other_user))
        }

    assert main_topic != isolated_topic
    assert [read.topic.topic_id for read in own_reads] == [main_topic, isolated_topic]
    assert foreign_reads == [None, None, None]
    assert listed == {"main": [main_topic], "isolated": [isolated_topic], "other": []}


@pytest.mark.asyncio
async def test_foreign_topic_id_is_rejected_without_touching_the_local_pool(tmp_path):
    """捕获异域 Topic ID 被静默回退为本域新话题，或在拒绝之前先换出本域话题的缺陷：拒绝之后本域
    话题池不变，这一轮也没有登记归属，可以重新确认。"""
    async with _topic_boundary(tmp_path, pool_capacity=1) as (topics, _):
        isolated_topic = await _new_topic(topics, ISOLATED, "i-isolated")
        main_topic = await _new_topic(topics, MAIN, "i-main")

        with pytest.raises(ResourceNotFoundError):
            await topics.prepare_topic(
                identity_scope=ISOLATED,
                interaction_id="i-foreign",
                target_topic_id=main_topic,
                user_message="不应创建",
            )

        isolated_pool = [
            snapshot.topic_id
            for snapshot in await topics.list_active_topics(
                identity_scope=ISOLATED, include_empty=True
            )
        ]
        placement = await topics.topic_of_interaction(
            identity_scope=ISOLATED, interaction_id="i-foreign"
        )
        main_read = await topics.get_topic_data(
            identity_scope=MAIN, topic_id=main_topic, recent_limit=1
        )

    assert isolated_pool == [isolated_topic]
    assert placement is None
    assert main_read.topic.topic_id == main_topic


@pytest.mark.asyncio
async def test_prepare_new_topic_creates_topic_in_scope_workspace_from_user_message(tmp_path):
    """捕获建立新话题时归属取错 Workspace，或这一轮的用户消息在路由之间错位、丢失的缺陷。"""
    async with _topic_boundary(tmp_path) as (topics, _):
        topic_id = await topics.prepare_topic(
            identity_scope=MAIN,
            interaction_id="i-snake",
            target_topic_id=NEW_TOPIC,
            user_message="部署贪吃蛇",
        )
        [snapshot] = await topics.list_active_topics(identity_scope=MAIN, include_empty=True)
        placement = await topics.topic_of_interaction(identity_scope=MAIN, interaction_id="i-snake")

    assert snapshot.topic_id == topic_id
    assert snapshot.workspace_identity == MAIN.workspace_identity
    assert (snapshot.topic_title, snapshot.topic_summary) == ("新建话题", "部署贪吃蛇")
    assert placement == topic_id


async def _submit(submissions: InteractionSubmissionService, interaction_id: str, target: str):
    result = await submissions.submit_interaction(
        identity_scope=MAIN,
        interaction=make_interaction(interaction_id, f"{interaction_id} 的请求", "回答"),
        target_topic_id=target,
        origin="workspace_port",
    )
    return result.topic_id


@pytest.mark.asyncio
async def test_the_pool_list_keeps_what_its_overview_said_when_the_topic_changes_meanwhile(
    tmp_path,
):
    """捕获池内快照在回读原文前重新取材的缺陷：两次请求之间 A 收到第 2 轮、被改名并被换出池外，
    快照仍是概况取得时的 A，只到第 1 轮、标题未改，末轮节选来自第 1 轮。"""
    async with open_topic_services(tmp_path / "topics", pool_capacity=1) as services:
        workspace = MAIN.workspace_identity
        a = await _submit(services.submissions, "I1", NEW_TOPIC)
        read_interactions = services.familiar.read_interactions

        async def changing_read(ranges, *, belong_to, view="full"):
            await _submit(services.submissions, "I2", a)
            await services.runtime.run(
                workspace,
                lambda state: state.store.update_metadata(
                    a,
                    seen_title="新建话题",
                    seen_summary="I1 的请求",
                    topic_title="改过的标题",
                    topic_summary="",
                ),
            )
            await _new_topic(services.topics, MAIN, "i-other")
            return await read_interactions(ranges, belong_to=belong_to, view=view)

        services.bus.unregister(PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS)
        services.bus.register(PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS, changing_read)
        [snapshot] = await services.topics.list_active_topics(identity_scope=MAIN)

    assert (snapshot.topic_id, snapshot.block_count, snapshot.topic_title) == (a, 1, "新建话题")
    assert snapshot.last_turn_excerpt.user == "I1 的请求"


@pytest.mark.asyncio
async def test_a_topic_out_of_the_pool_is_read_by_id_with_its_written_progress(tmp_path):
    """A 有三轮，第 1 条进展覆盖第 1～2 轮，已换出池外。按标识读详情：进展取自短期库，未整理的是
    第 3 轮，话题池与次序不变；再读一次时 A 在回读原文前收到第 4 轮，结果仍止于概况中的第 3 轮。"""
    workspace = MAIN.workspace_identity
    storage = SQLiteShortTermStorage(tmp_path / "short_term.db")
    short_term = ShortTermRuntime(storage)
    await short_term.start()
    try:
        async with open_topic_services(
            tmp_path / "topics", pool_capacity=1, short_term_runtime=short_term
        ) as services:
            a = await _submit(services.submissions, "I1", NEW_TOPIC)
            for interaction_id in ("I2", "I3"):
                await _submit(services.submissions, interaction_id, a)
            await storage.append_entry(
                workspace,
                ProgressEntry(
                    topic_id=a,
                    entry_number=1,
                    text="确认了发布顺序",
                    written_at=1.0,
                    first_position=1,
                    last_position=2,
                    from_interaction_id="I1",
                    to_interaction_id="I2",
                    to_event_seq=1,
                ),
            )
            other = await _submit(services.submissions, "J1", NEW_TOPIC)
            pool_before = await _pool_ids(services.topics)
            detail = await services.topics.get_topic_detail(identity_scope=MAIN, topic_id=a)
            pool_after = await _pool_ids(services.topics)

            read_interactions = services.familiar.read_interactions

            async def read_after_a_new_turn(ranges, *, belong_to, view="full"):
                await _submit(services.submissions, "I4", a)
                return await read_interactions(ranges, belong_to=belong_to, view=view)

            services.bus.unregister(PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS)
            services.bus.register(
                PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS, read_after_a_new_turn
            )
            during_a_new_turn = await services.topics.get_topic_detail(
                identity_scope=MAIN, topic_id=a
            )
    finally:
        await short_term.close()

    assert pool_before == pool_after == [other]
    for read in (detail, during_a_new_turn):
        assert read.overview.interaction_count == 3
        assert [entry.text for entry in read.progress_entries] == ["确认了发布顺序"]
        assert read.unrecorded_turn_count == 1
        assert [turn.turn_number for turn in read.unrecorded_turns] == [3]
        assert read.last_turn.user == "I3 的请求"


async def _pool_ids(topics: TopicManagementService) -> list[str]:
    return [snapshot.topic_id for snapshot in await topics.list_active_topics(identity_scope=MAIN)]


@pytest.mark.asyncio
async def test_a_background_reader_finds_new_turns_outside_the_pool_after_a_restart(tmp_path):
    """读者只整理到 A 的第 1 轮。重启后 A 在池外、也没有新请求，仍能找到 A 的库与它的第 2、3 轮；核对之后
    收到的第 4 轮由增量接上；回读第 2～4 轮时即使第 5 轮已经到来，也只交回这三轮。"""
    root = tmp_path / "topics"
    workspace = MAIN.workspace_identity
    async with open_topic_services(root, pool_capacity=1) as services:
        a = await _submit(services.submissions, "A1", NEW_TOPIC)
        for interaction_id in ("A2", "A3"):
            await _submit(services.submissions, interaction_id, a)
        await _new_topic(services.topics, MAIN, "i-other")

    async with open_topic_services(root, pool_capacity=1) as services:
        bus = services.bus
        libraries = await bus.request(PatchouliLocalRoutes.TOPIC_LIST_WORKSPACES)
        checked, end = await bus.request(
            PatchouliLocalRoutes.TOPIC_LIST_OVERVIEWS, "all", belong_to=workspace
        )
        pool = [s.topic_id for s in await services.topics.list_active_topics(identity_scope=MAIN)]
        await _submit(services.submissions, "A4", a)
        changed, cursor = await bus.request(
            PatchouliLocalRoutes.TOPIC_LIST_OVERVIEWS,
            "changed",
            belong_to=workspace,
            after_interaction_id=end,
        )
        await _submit(services.submissions, "A5", a)
        turns = await read_topic_interactions(bus, ((a, 2, 4),), belong_to=workspace)
        measures = await read_topic_interactions(
            bus, ((a, 2, 4),), belong_to=workspace, view="measure"
        )

    assert libraries == (workspace,)
    assert {o.topic.topic_id: o.interaction_count for o in checked}[a] == 3
    assert end == "A3"
    assert ([(o.topic.topic_id, o.interaction_count) for o in changed], cursor) == ([(a, 4)], "A4")
    assert [turn.interaction.interaction_id for turn in turns] == ["A2", "A3", "A4"]
    assert [(m.position, m.received_at) for m in measures] == [
        (t.position, t.received_at) for t in turns
    ]
    assert a not in pool


@pytest.mark.asyncio
async def test_measures_are_read_only_in_the_given_workspace(tmp_path):
    """计量与原文一样按给出的 Workspace 读取：另一个 Workspace 中没有这个话题。"""
    async with open_topic_services(tmp_path / "topics") as services:
        a = await _submit(services.submissions, "A1", NEW_TOPIC)
        own = await read_topic_interactions(
            services.bus, ((a, 1, 1),), belong_to=MAIN.workspace_identity, view="measure"
        )
        with pytest.raises(ResourceNotFoundError):
            await read_topic_interactions(
                services.bus, ((a, 1, 1),), belong_to=ISOLATED.workspace_identity, view="measure"
            )

    assert [m.position for m in own] == [1]
