"""离线回放话题路由：把话题文件中的轮次与运行时事件对上，重建每一轮路由时的会话与话题池。

回放只读已有数据，结果写到调用方给出的位置；不启动后端，也不调用模型。话题文件由
``short_term.py topics`` 导出；运行时事件是同一个实例数据根下 ``.hivememory/logs`` 中的
``runtime-events.jsonl*``。会话上下文的轮数（``gateway.context_preparation.session_turn_limit``）与
话题池的容量（``patchouli.perception.max_resident_topics``）取主配置。

子命令：

- ``timeline``：每一轮一行，写出它属于哪个外部会话、这一轮的话题是怎样确定的、路由时池中有哪些
  候选话题，以及作为会话上下文的之前几轮；最后打印统计与自检。

怎样对上与重建：

- 轮次与导入：话题文件中的轮次标识与导入事件中的外部轮次标识不是同一个值，所以按“同一话题、写入
  时间相差不到 10 秒的最近一次导入”对上。对不上的轮次（事件开始记录之前的轮次、不经导入的
  controller 模式轮次）计数后不进入时间线。
- 怎样确定话题：用户消息为空时记为 ``empty_message``；这次导入没有 Gateway 工作流事件，说明话题在
  这一轮中途写入或读当前话题时已经确定，记为 ``placed_earlier``；工作流的话题路由一步有兜底时记为
  ``fallback`` 并带上兜底原因；其余是模型选出的，记为 ``llm``。
- 话题池：话题在建立事件时进入，在退役或删除时离开。较早的沉淀事件没有 ``retired`` 字段：那时沉淀
  即退役，停下、池满与关闭时都是。进程每次启动（``system.starting``）时池中的话题都离开，除非这次
  启动随后完成了话题池的读回（``patchouli.restore_topic_pool``）：话题能跨重启保存之前，重启就清空
  话题池，而关闭时的沉淀事件不一定来得及写出，不能靠它判断。
- 候选话题：这一轮之前仍在池中、已经收到过交互的话题，与路由时读到的候选一致（空话题不作为
  候选），按最近一轮的写入时间从新到旧排列，与路由读到的顺序相同。
- 会话上下文：同一外部会话中这一轮之前最近的几轮。

时间线每行一轮，按写入时间排列：``block_id``、``turn_id``、``topic_id``（这一轮实际所在的话题）、
``created_at``、``agent_id``、``workspace_id``、``source``、``conversation_id``、``path``、
``fallback_reasons``、``is_new_topic``、``candidates``（候选话题的 ``topic_id``）与
``session_block_ids``（作为会话上下文的之前几轮，从旧到新）。轮次的内容与候选话题的标题、摘要
按 ``block_id`` 与 ``topic_id`` 到话题文件中取。

自检只打印、不中断：池中话题数（含空话题）任何时刻都不超过容量；不是新话题、也不是中途确定的
轮次，所在的话题在它的候选中；标为新话题的轮次是这个话题的第一轮；每一轮都落在它所在话题的
在池期间内。自检不过的地方说明重建与当时不符，用这些轮次评测之前先查清原因。
"""

from __future__ import annotations

import argparse
import bisect
import collections
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from common import read_jsonl, read_runtime_events, write_jsonl

from hivememory.config.app import load_app_config

# 轮次的块写入时间与导入事件的时间相差不到这么多秒，才算同一轮。
JOIN_TOLERANCE_SECONDS = 10.0
# 自检不过时，每一项列出几个例子。
CHECK_EXAMPLES = 3


@dataclass
class Residency:
    """一个话题在池中的期间，以及它所属的 Workspace。"""

    workspace_id: str
    entered: float
    left: float = math.inf


@dataclass(frozen=True)
class InstanceEvents:
    """时间线需要的三类事件：按话题分组的导入、按 trace 索引的工作流完成与各话题的在池期间。"""

    imports: dict[str, list[tuple[float, dict[str, Any]]]]
    workflows: dict[str, dict[str, Any]]
    residency: dict[str, Residency]


def event_time(event: dict[str, Any]) -> float:
    return datetime.fromisoformat(event["timestamp"]).timestamp()


def collect_events(events_dir: Path) -> InstanceEvents:
    imports: dict[str, list[tuple[float, dict[str, Any]]]] = collections.defaultdict(list)
    workflows: dict[str, dict[str, Any]] = {}
    residency: dict[str, Residency] = {}
    # 最近一次启动时离开池的话题；这次启动读回话题池时它们回到池中。
    left_at_start: list[Residency] = []
    for event in read_runtime_events(events_dir.glob("runtime-events.jsonl*")):
        kind = event["event_type"]
        data = event.get("data") or {}
        if kind == "system.starting":
            started = event_time(event)
            left_at_start = [item for item in residency.values() if item.left == math.inf]
            for item in left_at_start:
                item.left = started
        elif (
            kind == "subsystem.operation.completed"
            and data.get("operation_key") == "patchouli.restore_topic_pool"
        ):
            for item in left_at_start:
                item.left = math.inf
            left_at_start = []
        elif kind == "import.turn.accepted":
            imports[event["topic_id"]].append((event_time(event), event))
        elif kind == "gateway.workflow.completed":
            workflows[event["trace_id"]] = data
        elif kind == "topic.created":
            residency[event["topic_id"]] = Residency(event["workspace_id"], event_time(event))
        elif kind in ("topic.settled", "topic.deleted"):
            current = residency.get(event["topic_id"])
            # 较早的沉淀事件没有 retired 字段，那时沉淀即退役。
            retired = kind == "topic.deleted" or data.get("retired", True)
            if current is not None and retired and current.left == math.inf:
                current.left = event_time(event)
    return InstanceEvents(imports=imports, workflows=workflows, residency=residency)


def join_turns(
    rows: list[dict[str, Any]], imports: dict[str, list[tuple[float, dict[str, Any]]]]
) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], int]:
    """对上导入的轮次及其导入事件，按写入时间排列；另返回对不上的轮次数。"""
    joined: list[tuple[dict[str, Any], dict[str, Any]]] = []
    unjoined = 0
    for row in rows:
        candidates = imports.get(row["topic_id"], [])
        for turn in row["turns"]:
            nearest = min(
                candidates, key=lambda item: abs(item[0] - turn["created_at"]), default=None
            )
            if nearest is None or abs(nearest[0] - turn["created_at"]) >= JOIN_TOLERANCE_SECONDS:
                unjoined += 1
                continue
            joined.append(({**turn, "topic_id": row["topic_id"]}, nearest[1]))
    joined.sort(key=lambda item: item[0]["created_at"])
    return joined, unjoined


def placement(turn: dict[str, Any], workflow: dict[str, Any] | None) -> tuple[str, list[str]]:
    """这一轮的话题怎样确定，以及话题路由一步的兜底原因。"""
    if not turn["events"][0]["content"].strip():
        return "empty_message", []
    if workflow is None:
        return "placed_earlier", []
    reasons = [
        fallback["reason"]
        for fallback in workflow.get("fallbacks") or []
        if fallback.get("step_id") == "topic_routing"
    ]
    return ("fallback", reasons) if reasons else ("llm", [])


class TopicPool:
    """按话题文件与在池期间回答“某一时刻池中有哪些候选话题”。"""

    def __init__(self, rows: list[dict[str, Any]], residency: dict[str, Residency]) -> None:
        self._residency = residency
        self._turn_times = {
            row["topic_id"]: [turn["created_at"] for turn in row["turns"]]
            for row in rows
            if row["turns"]
        }

    def candidates(self, workspace_id: str, at: float) -> list[str]:
        """``at`` 之前仍在池中、已经收到过交互的话题，最近一轮写得越晚越靠前。"""
        latest: dict[str, float] = {}
        for topic_id, residency in self._residency.items():
            if residency.workspace_id != workspace_id:
                continue
            if not residency.entered < at < residency.left:
                continue
            times = self._turn_times.get(topic_id, [])
            before = bisect.bisect_left(times, at)
            if before:
                latest[topic_id] = times[before - 1]
        return sorted(latest, key=latest.__getitem__, reverse=True)

    def first_turn_at(self, topic_id: str) -> float | None:
        times = self._turn_times.get(topic_id)
        return times[0] if times else None


def max_pool_sizes(residency: dict[str, Residency]) -> dict[str, int]:
    """每个 Workspace 池中话题数（含空话题）的最大值。"""
    changes: dict[str, list[tuple[float, int]]] = collections.defaultdict(list)
    for item in residency.values():
        changes[item.workspace_id].append((item.entered, 1))
        if item.left != math.inf:
            changes[item.workspace_id].append((item.left, -1))
    sizes = {}
    for workspace_id, steps in changes.items():
        size = peak = 0
        # 同一时刻先离开、后进入：池满时退役一个、再建立一个，不算超出容量。
        for _, step in sorted(steps):
            size += step
            peak = max(peak, size)
        sizes[workspace_id] = peak
    return sizes


def timeline(args: argparse.Namespace) -> None:
    config = load_app_config()
    session_turn_limit = config.gateway.context_preparation.session_turn_limit
    capacity = config.patchouli.perception.max_resident_topics
    rows = read_jsonl(args.topics)
    events = collect_events(args.events)
    joined, unjoined = join_turns(rows, events.imports)
    pool = TopicPool(rows, events.residency)

    previous: dict[str, list[str]] = collections.defaultdict(list)
    out_rows = []
    for turn, accepted in joined:
        data = accepted["data"]
        conversation_id = data["external_conversation_id"]
        path, reasons = placement(turn, events.workflows.get(accepted["trace_id"]))
        session = previous[conversation_id]
        out_rows.append(
            {
                "block_id": turn["block_id"],
                "turn_id": turn["turn_id"],
                "topic_id": turn["topic_id"],
                "created_at": turn["created_at"],
                "agent_id": turn["agent_id"],
                "workspace_id": accepted["workspace_id"],
                "source": data["source"],
                "conversation_id": conversation_id,
                "path": path,
                "fallback_reasons": reasons,
                "is_new_topic": data["is_new_topic"],
                "candidates": pool.candidates(accepted["workspace_id"], turn["created_at"]),
                "session_block_ids": session[-session_turn_limit:] if session_turn_limit else [],
            }
        )
        session.append(turn["block_id"])
    write_jsonl(args.out, out_rows)
    report(out_rows, unjoined, pool, events.residency, capacity)


def report(
    rows: list[dict[str, Any]],
    unjoined: int,
    pool: TopicPool,
    residency: dict[str, Residency],
    capacity: int,
) -> None:
    """打印统计与自检；自检不过的项列出几个例子。"""
    paths = collections.Counter(row["path"] for row in rows)
    conversations = {row["conversation_id"] for row in rows}
    print(
        f"turns={len(rows)} unjoined={unjoined} conversations={len(conversations)} "
        f"topics={len({row['topic_id'] for row in rows})} by_path={dict(paths)} "
        f"new_topic={sum(row['is_new_topic'] for row in rows)}"
    )

    problems: dict[str, list[str]] = collections.defaultdict(list)
    for workspace_id, peak in max_pool_sizes(residency).items():
        if peak > capacity:
            problems["pool_over_capacity"].append(f"{workspace_id}: {peak} > {capacity}")
    for row in rows:
        topic_id = row["topic_id"]
        if row["path"] != "placed_earlier" and not row["is_new_topic"]:
            if topic_id not in row["candidates"]:
                problems["topic_not_in_candidates"].append(f"{row['block_id']} ({row['path']})")
        if row["is_new_topic"] and pool.first_turn_at(topic_id) != row["created_at"]:
            problems["new_topic_not_first_turn"].append(row["block_id"])
        stay = residency.get(topic_id)
        if stay is None or not stay.entered <= row["created_at"] <= stay.left:
            problems["turn_outside_residency"].append(row["block_id"])
    if not problems:
        print("self-checks: all passed")
    for name, examples in problems.items():
        shown = ", ".join(examples[:CHECK_EXAMPLES])
        print(f"self-check {name}: {len(examples)} (e.g. {shown})")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="在已有数据上重建话题路由时的会话与话题池")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("timeline", help="对上轮次与运行时事件，重建每一轮的候选话题")
    p.add_argument("topics", type=Path, help="short_term.py topics 导出的话题 jsonl")
    p.add_argument("events", type=Path, help="运行时事件所在的目录（数据根下 .hivememory/logs）")
    p.add_argument("out", type=Path, help="输出的时间线 jsonl")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    timeline(args)


if __name__ == "__main__":
    main()
