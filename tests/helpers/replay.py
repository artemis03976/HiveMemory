"""原型导出的旧样本（按话题合并的交互记录）的构造器。"""

from __future__ import annotations

import json
from typing import Any

from hivememory.core.models import TurnEvent


def sample_turn(
    turn_id: str,
    created_at: float,
    text: str = "问题",
    *,
    agent_id: str = "claude_code",
    outcome: str = "completed",
) -> dict[str, Any]:
    """旧样本中的一轮：用户提问、助手回答；块标识等转换不用的字段照原样带上。"""
    return {
        "block_id": f"block-{turn_id}",
        "turn_id": turn_id,
        "created_at": created_at,
        "outcome": outcome,
        "agent_id": agent_id,
        "events": [
            TurnEvent(kind="user_message", sequence=0, content=text).model_dump(mode="json"),
            TurnEvent(kind="assistant_message", sequence=1, content="回答").model_dump(mode="json"),
        ],
    }


def sample_topic(topic_id: str, *turns: dict[str, Any], skipped_turns: int = 0) -> dict[str, Any]:
    """旧样本中的一个来源话题，轮次按给出的顺序排列。"""
    return {
        "topic_id": topic_id,
        "topic_title": "",
        "topic_summary": "",
        "snapshots": 1,
        "skipped_turns": skipped_turns,
        "folds": [],
        "turns": list(turns),
    }


def sample_bytes(*topics: dict[str, Any]) -> bytes:
    """每行一个来源话题的 JSON Lines 内容。"""
    return "".join(json.dumps(topic, ensure_ascii=False) + "\n" for topic in topics).encode()
