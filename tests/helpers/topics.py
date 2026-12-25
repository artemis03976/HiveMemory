"""话题与一轮封口交互的构造器。"""

from __future__ import annotations

from typing import Any

from hivememory.core.models import (
    ActorIdentity,
    Interaction,
    TurnEvent,
    WorkspaceAssetRef,
    WorkspaceIdentity,
)
from hivememory.memory_library.topics.models import Topic
from tests.helpers.workspace import make_workspace_identity

TOPIC_A = "0a000000-0000-4000-8000-000000000001"
TOPIC_B = "0b000000-0000-4000-8000-000000000002"


def make_topic(
    topic_id: str = TOPIC_A,
    *,
    workspace: WorkspaceIdentity | None = None,
    created_at: float = 100.0,
    topic_title: str = "",
    topic_summary: str = "",
) -> Topic:
    return Topic(
        topic_id=topic_id,
        workspace_identity=workspace or make_workspace_identity(),
        created_at=created_at,
        topic_title=topic_title,
        topic_summary=topic_summary,
    )


def make_interaction(interaction_id: str, text: str = "问题", **fields: Any) -> Interaction:
    """用户提问、助手回答的一轮；``fields`` 覆盖其余字段。"""
    return Interaction.model_validate(
        {
            "interaction_id": interaction_id,
            "session_id": "session-1",
            "identity": ActorIdentity(user_id="test_user", agent_id="reviewer"),
            "outcome": "completed",
            "turn_events": (
                TurnEvent(kind="user_message", sequence=0, content=text),
                TurnEvent(kind="assistant_message", sequence=1, content="回答"),
            ),
            **fields,
        }
    )


def make_background_interaction(interaction_id: str) -> Interaction:
    """后台唤醒的一轮：没有用户消息，事件序号有间隔，来源时间未知，带工具参数、没有结局的调用与附件。"""
    return make_interaction(
        interaction_id,
        outcome="cancelled",
        model_used="model-x",
        turn_events=(
            TurnEvent(kind="thought", sequence=3, content="后台任务结束了\n先看输出"),
            TurnEvent(
                kind="tool_call",
                sequence=4,
                content="",
                action_id="a1",
                tool_name="Bash",
                tool_args={"command": "ls", "options": {"depth": [1, 2.5, None, True]}},
                status="success",
                result="两个文件",
            ),
            TurnEvent(kind="tool_call", sequence=9, content="", action_id="a2", tool_name="Read"),
        ),
        used_attachments=(WorkspaceAssetRef(token="token-1", asset_id="asset-1"),),
    )
