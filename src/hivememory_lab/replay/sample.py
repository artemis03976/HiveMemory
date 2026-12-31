"""旧样本的转换：把原型导出的按话题合并的交互记录换成可以逐轮交付的整轮。

样本每行一个来源话题，用到其中的 ``topic_id``、``skipped_turns`` 与按导出顺序排列的 ``turns``；每轮用到
``turn_id``、``created_at``（块的写入时间，Unix 秒）、``outcome``、``agent_id`` 与 ``events``。标题、
摘要、快照数、折叠与块标识出自当时的话题维护，转换不使用。
"""

from __future__ import annotations

import heapq
import json
import math
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from hivememory.core.models import ActorIdentity, Interaction, TurnEvent

# 旧样本没有来源会话与用户，构造的交互都记为这个标记；Agent、轮次标识、事件与结局保留原值。
REPLAY_MARKER = "replay"


class SampleError(ValueError):
    """样本不能整份转换：说明所在的行、来源话题与话题内的位置，不带原文。"""


@dataclass(frozen=True)
class SampleTurn:
    """一轮待交付的交互：它的来源话题、作为首次接收时刻的块写入时间与封口的原文。"""

    source_topic_id: str
    received_at: float
    interaction: Interaction


@dataclass(frozen=True)
class ConvertedSample:
    """整份转换的结果：按交付顺序排列的整轮，交付的话题数，以及跳过的空话题与不完整话题的个数。"""

    turns: tuple[SampleTurn, ...]
    topics: int
    empty_topics: int
    incomplete_topics: int


def convert_sample(content: bytes) -> ConvertedSample:
    """转换整份样本；任何一轮不合格都拒绝整份，不删掉它再继续压紧位置。

    没有轮次的话题与 ``skipped_turns`` 大于 0 的话题整组跳过：后者当时有解码不了的轮次，余下的轮次
    排不成完整的时间线。同一来源话题出现两次，或交付的轮次中同一标识出现两次，都说明样本的分组不可信。

    交付顺序：每个来源话题内保持导出的顺序，话题之间按接收时刻归并，时刻相同时样本中靠前的话题先交。
    """
    groups: list[list[SampleTurn]] = []
    topics: set[str] = set()
    interactions: set[str] = set()
    empty = incomplete = 0
    for number, line in enumerate(content.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        where = f"line {number}"
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise SampleError(f"{where}: not JSON ({error.msg})") from None
        topic_id, skipped, turns = _topic_fields(row, where)
        where = f"{where} topic={topic_id}"
        if topic_id in topics:
            raise SampleError(f"{where}: source topic repeated")
        topics.add(topic_id)
        if not turns:
            empty += 1
            continue
        if skipped > 0:
            incomplete += 1
            continue
        group = []
        for position, turn in enumerate(turns, start=1):
            at = f"{where} position={position}"
            converted = _turn(topic_id, turn, at)
            if converted.interaction.interaction_id in interactions:
                raise SampleError(f"{at}: turn_id repeated")
            interactions.add(converted.interaction.interaction_id)
            group.append(converted)
        groups.append(group)
    if not groups:
        raise SampleError(
            f"no usable interactions: empty_topics={empty} incomplete_topics={incomplete}"
        )
    return ConvertedSample(
        turns=tuple(heapq.merge(*groups, key=lambda turn: turn.received_at)),
        topics=len(groups),
        empty_topics=empty,
        incomplete_topics=incomplete,
    )


def _topic_fields(row: Any, where: str) -> tuple[str, int, list[Any]]:
    if not isinstance(row, dict):
        raise SampleError(f"{where}: each line holds one topic object")
    topic_id, skipped, turns = row.get("topic_id"), row.get("skipped_turns"), row.get("turns")
    if not isinstance(topic_id, str) or not topic_id:
        raise SampleError(f"{where}: topic_id must be a non-empty string")
    if isinstance(skipped, bool) or not isinstance(skipped, int) or skipped < 0:
        raise SampleError(f"{where} topic={topic_id}: skipped_turns must be a non-negative integer")
    if not isinstance(turns, list):
        raise SampleError(f"{where} topic={topic_id}: turns must be a list")
    return topic_id, skipped, turns


def _turn(topic_id: str, turn: Any, where: str) -> SampleTurn:
    """一轮旧记录换成封口的交互；来源没有记下的起止时间与模型保持未知。"""
    try:
        if not isinstance(turn, dict):
            raise SampleError("each turn is an object")
        received_at = turn["created_at"]
        if (
            isinstance(received_at, bool)
            or not isinstance(received_at, int | float)
            or not math.isfinite(received_at)
        ):
            raise SampleError("created_at must be a finite number")
        interaction = Interaction(
            interaction_id=turn["turn_id"],
            session_id=REPLAY_MARKER,
            identity=ActorIdentity(user_id=REPLAY_MARKER, agent_id=turn["agent_id"]),
            outcome=turn["outcome"],
            turn_events=tuple(TurnEvent.model_validate(event) for event in turn["events"]),
        )
    except KeyError as error:
        raise SampleError(f"{where}: missing {error.args[0]}") from None
    except ValidationError as error:
        raise SampleError(f"{where}: {_validation_reason(error)}") from None
    except (SampleError, TypeError) as error:
        raise SampleError(f"{where}: {error}") from None
    return SampleTurn(topic_id, float(received_at), interaction)


def _validation_reason(error: ValidationError) -> str:
    """校验失败的字段路径与规则，不带输入的原文。"""
    return "; ".join(
        f"{'.'.join(str(part) for part in item['loc']) or 'input'}: {item['msg']}"
        for item in error.errors(include_input=False, include_url=False)
    )


__all__ = ["REPLAY_MARKER", "ConvertedSample", "SampleError", "SampleTurn", "convert_sample"]
