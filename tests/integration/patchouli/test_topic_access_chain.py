"""Topic 访问链路与 Workspace hard boundary 集成测试。

驱动真实组件协作：
    TopicManagementService / InteractionSubmissionService → 本地总线（生产局部路由表）→
    TopicFamiliar → TopicThread → 各 Workspace 的话题运行时与话题库（临时目录）

测试验证话题的全局身份、Workspace 归属校验、为一轮确认话题（确认已有话题、建立新话题）的
可观察结果，以及读取选中话题不改变话题池。
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest

from hivememory.core.errors import ResourceNotFoundError
from hivememory.patchouli.application import (
    InteractionSubmissionService,
    TopicManagementService,
)
from hivememory.patchouli.services.topic_runtime import NEW_TOPIC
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
