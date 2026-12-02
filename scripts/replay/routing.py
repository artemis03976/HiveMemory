"""离线回放话题路由：重建轮次的会话结构，让路由机制在原始交互轨迹上从头跑完，再把结果画成网页来看。

回放只读已有数据，结果写到调用方给出的位置；不启动后端。话题文件由 ``short_term.py topics`` 导出；
运行时事件是同一个实例数据根下 ``.hivememory/logs`` 中的 ``runtime-events.jsonl*``。会话上下文的
轮数（``gateway.context_preparation.session_turn_limit``）、话题池的容量
（``patchouli.perception.max_resident_topics``）、路由的模型（``gateway.llm``）与提示词的语言取主配置；
凭证与后端一样来自环境变量和 ``.env``。窗口的日期按本机时区解释。

子命令：

- ``timeline``：每一轮一行，写出它属于哪个外部会话、这一轮的话题当时是怎样确定的、路由时池中有哪些
  候选话题，以及作为会话上下文的之前几轮；最后打印统计与自检。不调用模型。
- ``trajectory``：让一种机制在窗口的轨迹上从空话题池开始逐轮跑完，每条轨迹一份输出。
- ``view``：把几条轨迹写成一个独立的网页：选一条轨迹，按时间线逐轮看每一轮落进哪个话题、当时的
  话题池与会话上下文，以及每个话题怎样增长。

``trajectory`` 怎样跑一条轨迹：轮次的内容、时刻与所属会话取自数据，每一轮落在哪个话题、建了哪些
话题、话题池里有什么，都由机制自己产生。

- 按写入时间逐轮推进。用户消息为空时按生产的规则续接上一轮仍在池中的话题，否则新建；其余轮次调用
  生产的话题路由：候选是池中的话题，最近写入的在前，每行 ``话题 id: 标题 | 摘要``；会话上下文是同一
  会话之前最近几轮的用户消息与全部助手正文，各截到 2000 字（与连接器补进调用的相同），最近一轮带它
  在这条轨迹里所在的话题。
- 路由出错或超过 30 秒时按生产的兜底；不施加生产的 3 秒时限，只记下耗时。
- 新建的话题以生产命名之前的表示建立：标题为“新建话题”，摘要是这一轮的用户消息，压成一行、截到
  话题池节选的长度；不论是路由选新建、兜底还是空消息规则新建的。池满时最久没有写入的话题退役。
- 不模拟命名：生产中话题收到第一轮交互之后由 Patchouli 命名，标题与摘要换成命名写下的；回放里的
  话题一直保持命名之前的标题与摘要。结果相当于每个话题都还没有命名时的路由，不能与生产直接对比。
- ``M1`` 在当前会话上一轮所在的话题那一行末尾加标记，其余与 ``M0`` 相同。
- 不写进展记录、不折叠，不模拟重启与沉淀。
- 一条轨迹不能从中途续跑：输出不完整的轨迹整条重跑，已经跑完的跳过。

``timeline`` 怎样对上与重建：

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
import asyncio
import bisect
import collections
import math
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from common import (
    REPLAY_WORKSPACE,
    MeteredLLM,
    StopLineReachedError,
    append_jsonl,
    read_jsonl,
    read_runtime_events,
    resolve_model,
    sha256_hex,
    write_jsonl,
    write_run_record,
)
from routing_page import write_view_page

from hivememory.config.app import load_app_config
from hivememory.core.models import TopicSnapshot, topic_excerpt
from hivememory.core.protocol.gateway import GatewaySessionTurn
from hivememory.engines.gateway.topic_router import TopicRouterEngine, TopicRouterError
from hivememory.gateway.workflow.topology import TopicRoutingInput, _previous_topic_or_new
from hivememory.i18n import get_gateway_prompt_text, set_language

# 轮次的块写入时间与导入事件的时间相差不到这么多秒，才算同一轮。
JOIN_TOLERANCE_SECONDS = 10.0
# 自检不过时，每一项列出几个例子。
CHECK_EXAMPLES = 3
# 连接器补进调用的最近几轮，每段正文截到这么多字。
RECENT_TEXT_LIMIT = 2000
# 回放等模型答案的上限；生产的 3 秒时限不施加，只记下耗时。
ROUTE_TIMEOUT_SECONDS = 30.0
NEW_TOPIC = "NEW_TOPIC"
# 生产新建话题时的标题。
UNTITLED = "新建话题"
# M1 在当前会话上一轮所在的话题那一行末尾加的标记。
PREVIOUS_TOPIC_MARK = " | 当前会话上一轮所在的话题"
MECHANISMS = ("M0", "M1")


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


# ---------------------------------------------------------------- trajectory


def local_date(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp).date().isoformat()


def window_rows(timeline: list[dict[str, Any]], first: str, last: str) -> list[dict[str, Any]]:
    """时间线中写入日期（本机时区）在 ``first`` 到 ``last`` 之间的轮次，按写入时间排列。"""
    return [row for row in timeline if first <= local_date(row["created_at"]) <= last]


def user_message(turn: dict[str, Any]) -> str:
    return turn["events"][0]["content"]


def assistant_text(turn: dict[str, Any]) -> str:
    """这一轮全部助手正文，按顺序空行相连；与连接器为最近几轮取的回复正文相同。"""
    return "\n\n".join(e["content"] for e in turn["events"] if e["kind"] == "assistant_message")


def file_ref(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": sha256_hex(path.read_bytes())}


class PreviousTopicRouter(TopicRouterEngine):
    """M1：在候选菜单中标出当前会话上一轮所在的话题，其余与生产的话题路由相同。

    生产的路由组装提示词时调用 ``_render_topics`` 渲染菜单，这里只换掉这一步。每一轮的上一轮话题
    不同，所以每次路由各建一个实例，并发的轨迹互不影响。
    """

    def __init__(self, *, previous_topic_id: str | None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._previous_topic_id = previous_topic_id

    def _render_topics(self, topic_snapshots: Sequence[TopicSnapshot]) -> str:
        # 逐个话题用生产的写法渲染再拼起来，与一次渲染全部相同。
        return "\n".join(
            TopicRouterEngine._render_topics([snapshot])
            + (PREVIOUS_TOPIC_MARK if snapshot.topic_id == self._previous_topic_id else "")
            for snapshot in topic_snapshots
        )


@dataclass
class TrajectoryTopic:
    """轨迹中的一个话题：建题时的标题与摘要、收到的轮次，以及最近一次写入的时刻。"""

    topic_id: str
    title: str
    summary: str
    turns: list[str] = field(default_factory=list)
    last_write: float = 0.0

    def snapshot(self) -> TopicSnapshot:
        return TopicSnapshot(
            topic_id=self.topic_id,
            workspace_identity=REPLAY_WORKSPACE,
            topic_title=self.title,
            topic_summary=self.summary,
            last_update=self.last_write,
        )


class Trajectory:
    """一条轨迹的状态：池中的话题，以及每一轮落在哪个话题（退役的话题也记得）。"""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.pool: dict[str, TrajectoryTopic] = {}
        self.placement: dict[str, str] = {}

    def candidates(self) -> tuple[TopicSnapshot, ...]:
        """路由读到的候选：池中的话题，最近写入的在前，与生产列出候选的顺序相同。"""
        topics = sorted(self.pool.values(), key=lambda topic: topic.last_write, reverse=True)
        return tuple(topic.snapshot() for topic in topics)

    def session(
        self, turns: dict[str, dict[str, Any]], block_ids: list[str]
    ) -> tuple[GatewaySessionTurn, ...]:
        """会话上下文的之前几轮；只有最近一轮带它在这条轨迹里所在的话题，窗口之前的轮次没有。"""
        session = []
        for position, block_id in enumerate(block_ids, start=1):
            turn = turns[block_id]
            latest = position == len(block_ids)
            session.append(
                GatewaySessionTurn(
                    user_message=user_message(turn)[:RECENT_TEXT_LIMIT],
                    assistant_text=assistant_text(turn)[:RECENT_TEXT_LIMIT],
                    topic_id=self.placement.get(block_id) if latest else None,
                )
            )
        return tuple(session)

    def place(self, block_id: str, at: float, topic_id: str, message: str) -> tuple[str, list[str]]:
        """把一轮放进话题，返回它所在的话题与这一步退役的话题；新建时池满先让最久没写入的退役。"""
        retired = []
        if topic_id == NEW_TOPIC:
            if len(self.pool) >= self.capacity:
                oldest = min(self.pool.values(), key=lambda topic: topic.last_write)
                del self.pool[oldest.topic_id]
                retired.append(oldest.topic_id)
            summary = topic_excerpt(" ".join(message.split()))
            topic = TrajectoryTopic(str(uuid.uuid4()), UNTITLED, summary)
            self.pool[topic.topic_id] = topic
        else:
            topic = self.pool[topic_id]
        topic.turns.append(block_id)
        topic.last_write = at
        self.placement[block_id] = topic.topic_id
        return topic.topic_id, retired


async def decide(
    engine: TopicRouterEngine,
    message: str,
    snapshots: tuple[TopicSnapshot, ...],
    session: tuple[GatewaySessionTurn, ...],
) -> dict[str, Any]:
    """为一轮确定话题：空消息按规则续接，其余调用路由，出错或超时按生产的兜底。"""
    routing_input = TopicRoutingInput(
        raw_message=message, topic_snapshots=snapshots, session_turns=session
    )
    if not message.strip():
        result = _previous_topic_or_new(routing_input)
        return {"path": "empty_message", "error": None, "duration_ms": 0, "result": result}
    started = time.monotonic()
    error = None
    try:
        async with asyncio.timeout(ROUTE_TIMEOUT_SECONDS):
            result = await engine.route(message, topic_snapshots=snapshots, session_turns=session)
    except TopicRouterError as exc:
        error, result = str(exc), _previous_topic_or_new(routing_input)
    except TimeoutError:
        error, result = f"超过 {ROUTE_TIMEOUT_SECONDS:g} 秒", _previous_topic_or_new(routing_input)
    return {
        "path": "fallback" if error else "router",
        "error": error,
        "duration_ms": round((time.monotonic() - started) * 1000),
        "result": result,
    }


async def run_trajectory(
    rows: list[dict[str, Any]],
    turns: dict[str, dict[str, Any]],
    make_engine: Callable[[tuple[GatewaySessionTurn, ...]], TopicRouterEngine],
    capacity: int,
    out: Path,
) -> None:
    """逐轮跑一条轨迹，每一轮写一行：怎样确定的、候选、所在的话题、是否新建与退役了哪些话题。"""
    trajectory = Trajectory(capacity)
    for seq, row in enumerate(rows):
        snapshots = trajectory.candidates()
        session = trajectory.session(turns, row["session_block_ids"])
        message = user_message(turns[row["block_id"]])
        decided = await decide(make_engine(session), message, snapshots, session)
        result = decided["result"]
        topic_id, retired = trajectory.place(
            row["block_id"], row["created_at"], result.topic_id, message
        )
        created = result.topic_id == NEW_TOPIC
        append_jsonl(
            out,
            {
                "seq": seq,
                "block_id": row["block_id"],
                "conversation_id": row["conversation_id"],
                "agent_id": row["agent_id"],
                "created_at": row["created_at"],
                "path": decided["path"],
                "error": decided["error"],
                "duration_ms": decided["duration_ms"],
                "candidates": [snapshot.topic_id for snapshot in snapshots],
                "topic_id": topic_id,
                "created": created,
                "title": trajectory.pool[topic_id].title if created else None,
                "summary": trajectory.pool[topic_id].summary if created else None,
                "retired": retired,
            },
        )


async def trajectory(args: argparse.Namespace) -> None:
    config = load_app_config()
    router_config = config.gateway.topic_router
    if config.gateway.llm is None or not router_config.enabled:
        raise SystemExit("主配置没有启用话题路由或它的模型")
    rows = window_rows(read_jsonl(args.timeline), args.first, args.last)
    turns = {turn["block_id"]: turn for row in read_jsonl(args.topics) for turn in row["turns"]}
    set_language(config.i18n.language)
    llm, params = resolve_model(config.gateway.llm)
    metered = MeteredLLM(llm, args.out.with_suffix(".usage.jsonl"), stop_tokens=args.stop_tokens)
    shared = TopicRouterEngine(config=router_config, llm_service=metered, llm_params=params)

    def make_engine(session: tuple[GatewaySessionTurn, ...]) -> TopicRouterEngine:
        if args.mechanism == "M0":
            return shared
        return PreviousTopicRouter(
            previous_topic_id=session[-1].topic_id if session else None,
            config=router_config,
            llm_service=metered,
            llm_params=params,
        )

    language = config.i18n.language.value
    capacity = config.patchouli.perception.max_resident_topics
    write_run_record(
        args.out,
        {
            "command": "trajectory",
            "mechanism": args.mechanism,
            "timeline_file": file_ref(args.timeline),
            "topics_file": file_ref(args.topics),
            "window": [args.first, args.last],
            "timezone": datetime.now().astimezone().strftime("%z"),
            "turns": len(rows),
            "runs": args.runs,
            "capacity": capacity,
            "model": params.model,
            "temperature": params.temperature,
            "max_tokens": params.max_tokens,
            "reasoning_effort": params.reasoning_effort,
            "language": language,
            "router_prompt": sha256_hex(
                get_gateway_prompt_text("topic_router_prompt", language).encode("utf-8")
            )[:16],
        },
    )
    args.out.mkdir(parents=True, exist_ok=True)
    pending = []
    for run in range(args.runs):
        path = args.out / f"run{run}.jsonl"
        if path.exists() and len(read_jsonl(path)) == len(rows):
            continue
        path.unlink(missing_ok=True)  # 没跑完的轨迹不能续跑，整条重跑
        pending.append(path)
    try:
        await asyncio.gather(
            *(run_trajectory(rows, turns, make_engine, capacity, path) for path in pending)
        )
    except StopLineReachedError as error:
        raise SystemExit(f"{error}；跑完的轨迹保留，没跑完的下次整条重跑") from error
    for run in range(args.runs):
        result = read_jsonl(args.out / f"run{run}.jsonl")
        paths = collections.Counter(row["path"] for row in result)
        print(
            f"run{run}: turns={len(result)} topics={sum(row['created'] for row in result)} "
            f"by_path={dict(paths)}"
        )
    print(f"spent_tokens={metered.spent}")


# ---------------------------------------------------------------- view


def read_runs(runs_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """读出 ``runs_dir`` 下两种机制已经跑完的轨迹，键为 ``M0/run0`` 这样的名字。

    每条轨迹必须覆盖同样的轮次、顺序相同，否则拒绝：页面按同一条时间线展示它们。
    """
    runs: dict[str, list[dict[str, Any]]] = {}
    for mechanism in MECHANISMS:
        run = 0
        while (path := runs_dir / mechanism / f"run{run}.jsonl").exists():
            runs[f"{mechanism}/run{run}"] = read_jsonl(path)
            run += 1
    if not runs:
        raise SystemExit(f"{runs_dir} 下没有轨迹")
    orders = {name: [row["block_id"] for row in rows] for name, rows in runs.items()}
    first = next(iter(orders.values()))
    different = [name for name, order in orders.items() if order != first]
    if different:
        raise SystemExit(f"这些轨迹与其余的轮次不同，可能没有跑完：{different}")
    return runs


def clock(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp).strftime("%m-%d %H:%M")


def view(args: argparse.Namespace) -> None:
    """写出一个独立的网页：选一条轨迹，按时间线逐轮看每一轮落进哪个话题、话题池里有什么、话题怎样增长。

    页面不联网、不需要服务，数据都写在页面里。话题按在这条轨迹里建立的先后编号；会话按在窗口中第一次
    出现的先后编号。每一轮带上路由当时看到的会话上下文（同一会话之前几轮），其中可能有窗口之前的轮次。
    """
    runs = read_runs(args.runs)
    order = next(iter(runs.values()))
    context = {row["block_id"]: row["session_block_ids"] for row in read_jsonl(args.timeline)}
    turns = {turn["block_id"]: turn for row in read_jsonl(args.topics) for turn in row["turns"]}
    conversations: dict[str, int] = {}
    for row in order:
        conversations.setdefault(row["conversation_id"], len(conversations) + 1)
    shown = dict.fromkeys(
        block_id for row in order for block_id in (*context[row["block_id"]], row["block_id"])
    )
    data = {
        "turns": {
            block_id: {
                "time": clock(turns[block_id]["created_at"]),
                "user": user_message(turns[block_id])[:RECENT_TEXT_LIMIT],
                "reply": assistant_text(turns[block_id])[:RECENT_TEXT_LIMIT],
            }
            for block_id in shown
        },
        "sequence": [
            {
                "block_id": row["block_id"],
                "conversation": conversations[row["conversation_id"]],
                "agent": row["agent_id"],
                "context": context[row["block_id"]],
            }
            for row in order
        ],
        "trajectories": {name: view_trajectory(rows) for name, rows in runs.items()},
    }
    write_view_page(args.out, data)
    print(f"{len(order)} 轮、{len(runs)} 条轨迹 -> {args.out}")


def view_trajectory(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """一条轨迹逐轮的结果，话题的标识换成建立先后的编号。"""
    numbers: dict[str, int] = {}
    steps = []
    for row in rows:
        number = numbers.setdefault(row["topic_id"], len(numbers) + 1)
        steps.append(
            {
                "topic": number,
                "created": row["created"],
                "title": row["title"],
                "summary": row["summary"],
                "retired": [numbers[topic_id] for topic_id in row["retired"]],
                "path": row["path"],
                "error": row["error"],
            }
        )
    return steps


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="在已有数据上回放话题路由并对比两种机制")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("timeline", help="对上轮次与运行时事件，重建每一轮的候选话题")
    p.add_argument("topics", type=Path, help="short_term.py topics 导出的话题 jsonl")
    p.add_argument("events", type=Path, help="运行时事件所在的目录（数据根下 .hivememory/logs）")
    p.add_argument("out", type=Path, help="输出的时间线 jsonl")

    p = commands.add_parser("trajectory", help="让一种机制在窗口的轨迹上从空话题池开始跑完")
    p.add_argument("timeline", type=Path, help="timeline 写出的时间线 jsonl")
    p.add_argument("topics", type=Path, help="short_term.py topics 导出的话题 jsonl")
    p.add_argument("out", type=Path, help="这种机制的输出目录，每条轨迹一份 run<k>.jsonl")
    p.add_argument("--mechanism", choices=MECHANISMS, required=True)
    p.add_argument("--runs", type=int, default=1, help="跑几条轨迹")
    p.add_argument("--from", dest="first", required=True, help="窗口的第一天，YYYY-MM-DD")
    p.add_argument("--to", dest="last", required=True, help="窗口的最后一天，YYYY-MM-DD")
    p.add_argument("--stop-tokens", type=int, required=True, help="累计用量到这么多 token 就停")

    p = commands.add_parser("view", help="把轨迹写成网页：逐轮看话题池、会话上下文与话题的增长")
    p.add_argument("timeline", type=Path, help="timeline 写出的时间线 jsonl")
    p.add_argument("topics", type=Path, help="short_term.py topics 导出的话题 jsonl")
    p.add_argument("runs", type=Path, help="含 M0/ 与 M1/ 两个输出目录的目录")
    p.add_argument("out", type=Path, help="输出的 html")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "timeline":
        timeline(args)
    elif args.command == "trajectory":
        asyncio.run(trajectory(args))
    else:
        view(args)


if __name__ == "__main__":
    main()
