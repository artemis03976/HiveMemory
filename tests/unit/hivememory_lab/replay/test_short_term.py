"""短期记忆回放的单元测试：话题文件中的一个话题怎样划分、怎样按顺序写出各段。

被测对象：``hivememory_lab.replay.short_term`` 的 ``replay_interactions``、``replay_ranges`` 与
``replay_topic``，划批规则是真实的，写作者是替身。
保护的契约：
- 样本结束不算停顿：没有止住的余段留在余段里；给出强制截止时余段止于末轮，原因是明确截止；
- 各段按顺序写，后一段拿到前面已经写成的各条；写失败时记下这一段并结束这个话题，后面的段不写，
  也不并入下一段。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from hivememory.core.models import ProgressEntry, TopicInteraction
from hivememory.engines.perception.progress_ranges import ProgressRange
from hivememory_lab.replay.short_term import replay_interactions, replay_ranges, replay_topic


def _row(*created_at: float) -> dict[str, Any]:
    """话题文件中的一个话题：每轮只有一条 40 个字符的用户消息，积量 10。"""
    return {
        "topic_id": "t1",
        "topic_title": "评测",
        "turns": [
            {
                "block_id": f"b{number}",
                "turn_id": f"turn-{number}",
                "created_at": at,
                "outcome": "completed",
                "agent_id": "claude-code",
                "events": [{"kind": "user_message", "sequence": 0, "content": "a" * 40}],
            }
            for number, at in enumerate(created_at, start=1)
        ],
    }


def test_sample_end_is_not_a_pause_unless_the_tail_is_forced():
    interactions = replay_interactions(_row(0.0, 60.0, 120.0))

    natural = replay_ranges(interactions, after_seconds=1800, after_tokens=1000, force_tail=False)
    forced = replay_ranges(interactions, after_seconds=1800, after_tokens=1000, force_tail=True)

    assert natural == ((), (1, 3))
    assert forced == ((ProgressRange(1, 3, "explicit", 30),), None)


@pytest.mark.asyncio
async def test_a_failed_write_ends_the_topic():
    interactions = replay_interactions(_row(0.0, 60.0, 120.0))
    ranges = [ProgressRange(position, position, "volume_threshold", 10) for position in (1, 2, 3)]
    previous_seen: list[list[int]] = []

    async def write(written: Sequence[ProgressEntry], covered: Sequence[TopicInteraction]) -> str:
        previous_seen.append([entry.entry_number for entry in written])
        if covered[0].position == 2:
            raise TimeoutError
        return f"第 {covered[0].position} 轮"

    entries = await replay_topic(interactions, ranges, write)

    assert [(entry["first_turn"], entry["text"]) for entry in entries] == [
        (1, "第 1 轮"),
        (2, None),
    ]
    assert entries[1]["error"] == "TimeoutError"
    assert previous_seen == [[], [1]]
