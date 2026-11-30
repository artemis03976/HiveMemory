"""离线回放话题路由：重建每一轮路由时的会话与话题池，用生产的话题路由重新选，再按人工标注打分。

回放只读已有数据，结果写到调用方给出的位置；不启动后端。话题文件由 ``short_term.py topics`` 导出；
运行时事件是同一个实例数据根下 ``.hivememory/logs`` 中的 ``runtime-events.jsonl*``。会话上下文的
轮数（``gateway.context_preparation.session_turn_limit``）、话题池的容量
（``patchouli.perception.max_resident_topics``）、路由的模型（``gateway.llm``）、时限与提示词的语言
取主配置；凭证与后端一样来自环境变量和 ``.env``。窗口的日期按本机时区解释。

子命令：

- ``timeline``：每一轮一行，写出它属于哪个外部会话、这一轮的话题是怎样确定的、路由时池中有哪些
  候选话题，以及作为会话上下文的之前几轮；最后打印统计与自检。不调用模型。
- ``worksheet``：为一个窗口生成标注表，每一轮标它属于哪项工作；已存在的标注表不覆盖。
- ``run``：对窗口中用户消息不为空的轮次，用生产的话题路由重新选话题，每个条件重复几次；每得到一个
  结果就追加一行，输出已经存在时跳过做过的接着跑（代码与输入必须相同）。输出旁写 ``.run.json`` 与
  ``.usage.jsonl``；累计 token 到 ``--stop-tokens`` 时停下。
- ``score``：按标注推出每一轮可以接受的答案，给 ``run`` 的结果打分，写出报告。
- ``agreement``：比较两份标注表在共同轮次上的逐轮一致率。
- ``pairs``：从 ``run`` 的结果中挑出两种做法的分歧题与校准题，写出供人判断的题目表与单独的对照表；
  已存在的不覆盖。
- ``tally``：读回填好的题目表与对照表，统计两种做法各胜几题、净差与符号检验，以及位置偏差与两次
  重复之间的偏好，写出报告。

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

``run`` 怎样组装一次路由（调用的就是生产的 ``TopicRouterEngine.route``，消息由它自己组装）：

- 候选菜单：``--menu a`` 取时间线中当时的候选；``--menu b`` 取这一轮之前最近写入过的几个话题
  （数量为话题池的容量），即现在的池规则：话题停下不退役，重启不清空，池满时最久没写入的离开。
- 条件：``C0`` 的候选只有标题与摘要；``C1`` 另带进展记录，取 ``--progress``（``short_term.py write``
  的输出，第 0 次回放）中写下时刻早于这一轮的各条，路由只用其中最近一条的节选。
- 会话上下文：与连接器补进调用的最近几轮相同，用户消息与这一轮全部助手正文各截到 2000 字；只有
  最近一轮带它实际所在的话题，路由失败时据此续接。
- 结果：模型的选择；能力错误（候选之外的 ID、缺标题、不合格的 JSON、提供商失败）或超过 30 秒时按
  生产的兜底得到最终结果（上一轮的话题仍在候选中就续接，否则新建）。另记一份“耗时超过生产时限
  也按兜底”的最终结果，回答在生产的时限下选得对不对。

标注表每轮一行：``<轮次> | <工作> | <标记> | <时间> | 用户：… ‖ 回复：…``。工作填编号（如 ``W01``），
同一项工作的轮次填同一个编号；标记为空、``两可:<另一个编号或 NEW>``（两种归属都算对）或 ``不足``
（只看这一轮之前的内容判断不了，不计入）。窗口开始之前就有交互、又出现在窗口候选中的话题各占一行
``topic <话题> | <工作> | …``：它属于窗口里的哪项工作就填那个编号，否则留空。编号的含义写在
``W01 = 一句话描述`` 的行里。

``pairs`` 的两组题：分歧题是两种做法各自每次重复的结果都相同、彼此却不同的轮次，只剩做法本身造成
的差别；校准题是同一种做法第 0 次与第 1 次重复不同的轮次，两边是同一种做法，用来检查判断有没有
偏向。两组打乱顺序混在一起，每题的左右随机排放，题面不写做法；对照表记下每题的轮次、左右各是
哪一种做法与哪一次重复，以及随机种子。``tally`` 的净差是第二种做法胜的题数减第一种做法胜的题数，
除以全部轮数：两种做法选得一样的轮次对比较的贡献是零。

``score`` 的判法：一轮属于工作 W 时，候选中含有 W 此前轮次的话题（或标为 W 的窗口之前的话题）都算
对；没有这样的候选时，新建才算对。选了旧话题而应当新建是误并，应当续接却新建是误拆，应当续接
却续到别的话题是续错。W 此前出现过、却没有一个含它的话题在候选中，是候选没有覆盖：这时只能
新建，单独计数。
"""

from __future__ import annotations

import argparse
import asyncio
import bisect
import collections
import json
import math
import random
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from common import (
    REPLAY_WORKSPACE,
    MeteredLLM,
    StopLineReachedError,
    append_jsonl,
    gather_limited,
    read_jsonl,
    read_runtime_events,
    resolve_model,
    sha256_hex,
    write_jsonl,
    write_run_record,
)

from hivememory.config.app import load_app_config
from hivememory.core.models import TopicProgressEntry, TopicSnapshot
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
# 回放等模型答案的上限；生产的时限另外按耗时判断。
ROUTE_TIMEOUT_SECONDS = 30.0
NEW_TOPIC = "NEW_TOPIC"
# 标注表中节选的长度。
EXCERPT_CHARS = 100
# 报告中每类错误列出几个例子。
ERROR_EXAMPLES = 8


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


# ---------------------------------------------------------------- 标注表、回放与打分共用


def local_date(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp).date().isoformat()


def clock(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp).strftime("%m-%d %H:%M")


def window_rows(timeline: list[dict[str, Any]], first: str, last: str) -> list[dict[str, Any]]:
    """时间线中写入日期（本机时区）在 ``first`` 到 ``last`` 之间的轮次。"""
    return [row for row in timeline if first <= local_date(row["created_at"]) <= last]


def user_message(turn: dict[str, Any]) -> str:
    return turn["events"][0]["content"]


def assistant_text(turn: dict[str, Any]) -> str:
    """这一轮全部助手正文，按顺序空行相连；与连接器为最近几轮取的回复正文相同。"""
    return "\n\n".join(
        event["content"] for event in turn["events"] if event["kind"] == "assistant_message"
    )


def file_ref(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": sha256_hex(path.read_bytes())}


class TopicIndex:
    """按话题与轮次索引话题文件，回答某一时刻之前最近写入过哪些话题。"""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.topics = {row["topic_id"]: row for row in rows if row["turns"]}
        self.turns = {turn["block_id"]: turn for row in rows for turn in row["turns"]}
        self._writes = sorted(
            (turn["created_at"], row["topic_id"]) for row in rows for turn in row["turns"]
        )
        self._times = [at for at, _ in self._writes]

    def recent_topics(self, at: float, limit: int) -> list[str]:
        """``at`` 之前最近写入过的 ``limit`` 个话题，最近的在前。"""
        recent: list[str] = []
        for position in range(bisect.bisect_left(self._times, at) - 1, -1, -1):
            topic_id = self._writes[position][1]
            if topic_id not in recent:
                recent.append(topic_id)
                if len(recent) == limit:
                    break
        return recent

    def turns_before(self, topic_id: str, at: float) -> list[dict[str, Any]]:
        return [turn for turn in self.topics[topic_id]["turns"] if turn["created_at"] < at]


def menu_topic_ids(row: dict[str, Any], index: TopicIndex, menu: str, capacity: int) -> list[str]:
    """这一轮的候选话题：a 为时间线中当时的候选，b 为现在的池规则下的候选。"""
    if menu == "a":
        return row["candidates"]
    return index.recent_topics(row["created_at"], capacity)


# ---------------------------------------------------------------- worksheet


def excerpt(text: str, limit: int = EXCERPT_CHARS) -> str:
    flat = " ⏎ ".join(line.strip() for line in text.strip().splitlines() if line.strip())
    return flat if len(flat) <= limit else flat[:limit] + "…"


def worksheet(args: argparse.Namespace) -> None:
    """生成标注表：窗口中的轮次按会话分组，最后是窗口之前的话题与工作的描述。"""
    if args.out.exists():
        raise SystemExit(f"{args.out} 已存在，不覆盖：里面可能已有标注")
    capacity = load_app_config().patchouli.perception.max_resident_topics
    index = TopicIndex(read_jsonl(args.topics))
    rows = window_rows(read_jsonl(args.timeline), args.first, args.last)
    if args.conversations:
        prefixes = tuple(args.conversations.split(","))
        rows = [row for row in rows if row["conversation_id"].startswith(prefixes)]
    if not rows:
        raise SystemExit("窗口里没有轮次")

    timezone = datetime.now().astimezone().strftime("%z")
    lines = [
        f"# 话题路由标注表：{args.first}～{args.last}（本机时区 {timezone}）",
        "# 每轮一行：<轮次> | <工作> | <标记> | <时间> | 用户：… ‖ 回复：…",
        "# <工作> 填编号（如 W01），同一项工作的轮次填同一个编号；编号的含义写在文末“工作”一节。",
        "# <标记> 留空；两可:<另一个编号或 NEW> 表示两种归属都算对；不足 表示只看这一轮之前的内容判断不了。",
        "# [空消息] 的轮次按规则续接，不计入命中率，但也要填工作：判断后面的轮次要用到它。",
    ]
    conversations: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        conversations.setdefault(row["conversation_id"], []).append(row)
    for conversation_id, turns in conversations.items():
        first = turns[0]
        lines += [
            "",
            f"## 会话 {conversation_id[:8]}（{first['source']}，{len(turns)} 轮，"
            f"{clock(first['created_at'])} 开始）",
        ]
        for row in turns:
            turn = index.turns[row["block_id"]]
            message = user_message(turn)
            said = f"用户：{excerpt(message)}" if message.strip() else "[空消息]"
            lines.append(
                f"{row['block_id'][:8]} | ? |  | {clock(row['created_at'])} | "
                f"{said} ‖ 回复：{excerpt(assistant_text(turn))}"
            )

    start = rows[0]["created_at"]
    earlier: dict[str, None] = {}
    for row in rows:
        for topic_id in row["candidates"] + index.recent_topics(row["created_at"], capacity):
            if index.turns_before(topic_id, start):
                earlier[topic_id] = None
    lines += [
        "",
        "## 窗口之前的话题",
        "# 窗口开始之前就有交互、又出现在窗口候选中的话题：属于上面哪项工作就填它的编号，否则留空。",
    ]
    for topic_id in earlier:
        before = index.turns_before(topic_id, start)
        lines.append(
            f"topic {topic_id[:8]} | ? | {index.topics[topic_id]['topic_title']} | "
            f"窗口前 {len(before)} 轮，最后一轮 {clock(before[-1]['created_at'])} | "
            f"用户：{excerpt(user_message(before[-1]))}"
        )
    lines += ["", "## 工作", "# 每行一项：W01 = 一句话描述", ""]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"turns={len(rows)} conversations={len(conversations)} earlier_topics={len(earlier)}")


@dataclass
class Labels:
    """标注表读回的内容：每一轮的工作与标记、窗口之前的话题的工作、工作的描述。"""

    turn_work: dict[str, str] = field(default_factory=dict)
    turn_flag: dict[str, str] = field(default_factory=dict)
    topic_work: dict[str, str] = field(default_factory=dict)
    works: dict[str, str] = field(default_factory=dict)


_TURN_LINE = re.compile(r"^([0-9a-f]{8}) \| (.*?) \| (.*?) \| ")
_TOPIC_LINE = re.compile(r"^topic ([0-9a-f]{8}) \| (.*?) \| ")
_WORK_LINE = re.compile(r"^(W\d+) = (.*)$")
_WORK_ID = re.compile(r"^W\d+$")
_FLAG = re.compile(r"^(|不足|两可:(W\d+|NEW))$")


def by_prefix(ids: list[str]) -> dict[str, str]:
    """8 位前缀到完整标识；前缀撞上时拒绝，标注表中的前缀必须能唯一对上。"""
    table: dict[str, str] = {}
    for full in ids:
        if table.setdefault(full[:8], full) != full:
            raise SystemExit(f"前缀 {full[:8]} 对应不止一个标识，标注表需要更长的前缀")
    return table


def read_worksheet(path: Path, block_ids: list[str], topic_ids: list[str]) -> Labels:
    """读回标注表；还没有填工作（``?`` 或空）的行跳过，填了却不合规的行拒绝。"""
    blocks, topics = by_prefix(block_ids), by_prefix(topic_ids)
    labels = Labels()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        where = f"{path.name} 第 {number} 行"
        if turn := _TURN_LINE.match(line):
            work, flag = turn.group(2).strip(), turn.group(3).strip()
            if work in ("", "?"):
                continue
            if not _WORK_ID.match(work) or not _FLAG.match(flag):
                raise SystemExit(
                    f"{where}：工作应为 W 加数字，标记应为空、不足或 两可:<编号或 NEW>"
                )
            block_id = blocks.get(turn.group(1))
            if block_id is None:
                raise SystemExit(f"{where}：轮次 {turn.group(1)} 不在时间线中")
            labels.turn_work[block_id], labels.turn_flag[block_id] = work, flag
        elif topic := _TOPIC_LINE.match(line):
            work = topic.group(2).strip()
            if work in ("", "?"):
                continue
            if not _WORK_ID.match(work) or topic.group(1) not in topics:
                raise SystemExit(f"{where}：话题不在话题文件中，或工作不是 W 加数字")
            labels.topic_work[topics[topic.group(1)]] = work
        elif described := _WORK_LINE.match(line.strip()):
            labels.works[described.group(1)] = described.group(2).strip()
    return labels


# ---------------------------------------------------------------- run


def load_progress(path: Path) -> dict[str, list[TopicProgressEntry]]:
    """``short_term.py write`` 的输出中，每个话题第 0 次回放写成的各条，按写下的先后。"""
    progress: dict[str, list[TopicProgressEntry]] = {}
    for row in read_jsonl(path):
        if row["run"] != 0:
            continue
        progress[row["topic_id"]] = [
            TopicProgressEntry(
                text=entry["text"],
                from_turn_id=entry["from_turn_id"],
                to_turn_id=entry["to_turn_id"],
                to_event_seq=entry["to_event_seq"],
                covered_until=entry["last_turn"],
                written_at=entry["at"],
            )
            for entry in row["entries"]
            if entry["text"] is not None
        ]
    return progress


def topic_snapshot(
    index: TopicIndex, topic_id: str, at: float, progress: dict[str, list[TopicProgressEntry]]
) -> TopicSnapshot:
    """候选话题在 ``at`` 时的快照：标题与摘要在建题时写定；进展记录只取写下时刻早于 ``at`` 的。"""
    row = index.topics[topic_id]
    return TopicSnapshot(
        topic_id=topic_id,
        workspace_identity=REPLAY_WORKSPACE,
        topic_title=row["topic_title"],
        topic_summary=row["topic_summary"],
        last_update=index.turns_before(topic_id, at)[-1]["created_at"],
        progress_record=tuple(e for e in progress.get(topic_id, ()) if e.written_at < at),
    )


def session_context(
    index: TopicIndex, timeline_by_block: dict[str, dict[str, Any]], block_ids: list[str]
) -> tuple[GatewaySessionTurn, ...]:
    """作为会话上下文的之前几轮；只有最近一轮带它所在的话题，路由失败时据此续接。"""
    turns = []
    for position, block_id in enumerate(block_ids, start=1):
        turn = index.turns[block_id]
        latest = position == len(block_ids)
        turns.append(
            GatewaySessionTurn(
                user_message=user_message(turn)[:RECENT_TEXT_LIMIT],
                assistant_text=assistant_text(turn)[:RECENT_TEXT_LIMIT],
                topic_id=timeline_by_block[block_id]["topic_id"] if latest else None,
            )
        )
    return tuple(turns)


async def route_once(
    engine: TopicRouterEngine,
    message: str,
    snapshots: tuple[TopicSnapshot, ...],
    session: tuple[GatewaySessionTurn, ...],
    budget_seconds: float,
) -> dict[str, Any]:
    """调用一次生产的话题路由，记下模型的选择、能力错误、最终结果与耗时。"""
    started = time.monotonic()
    result, error = None, None
    try:
        async with asyncio.timeout(ROUTE_TIMEOUT_SECONDS):
            result = await engine.route(message, topic_snapshots=snapshots, session_turns=session)
    except TopicRouterError as exc:
        error = str(exc)
    except TimeoutError:
        error = f"超过 {ROUTE_TIMEOUT_SECONDS:g} 秒"
    seconds = time.monotonic() - started
    fallback = _previous_topic_or_new(
        TopicRoutingInput(raw_message=message, topic_snapshots=snapshots, session_turns=session)
    ).topic_id
    final = result.topic_id if result is not None else fallback
    return {
        "target": result.topic_id if result is not None else None,
        "new_topic_title": result.new_topic_title if result is not None else None,
        "reason": result.reason if result is not None else None,
        "error": error,
        "final": final,
        "final_within_budget": final if seconds <= budget_seconds else fallback,
        "duration_ms": round(seconds * 1000),
    }


async def run(args: argparse.Namespace) -> None:
    config = load_app_config()
    router_config = config.gateway.topic_router
    if config.gateway.llm is None or not router_config.enabled:
        raise SystemExit("主配置没有启用话题路由或它的模型")
    if "C1" in args.conditions and args.progress is None:
        raise SystemExit("条件 C1 需要 --progress")
    timeline = read_jsonl(args.timeline)
    by_block = {row["block_id"]: row for row in timeline}
    if args.menu == "b" and len({row["workspace_id"] for row in timeline}) != 1:
        raise SystemExit(
            "按现在的池规则建菜单要知道每个话题属于哪个 Workspace；时间线里有不止一个 Workspace，回放不支持"
        )
    index = TopicIndex(read_jsonl(args.topics))
    progress = load_progress(args.progress) if args.progress else {}
    rows = [
        row
        for row in window_rows(timeline, args.first, args.last)
        if user_message(index.turns[row["block_id"]]).strip()
    ]
    if args.limit:
        rows = rows[:: max(1, len(rows) // args.limit)][: args.limit]

    set_language(config.i18n.language)
    llm, params = resolve_model(config.gateway.llm)
    metered = MeteredLLM(llm, args.out.with_suffix(".usage.jsonl"), stop_tokens=args.stop_tokens)
    engine = TopicRouterEngine(config=router_config, llm_service=metered, llm_params=params)
    capacity = config.patchouli.perception.max_resident_topics
    language = config.i18n.language.value
    write_run_record(
        args.out,
        {
            "command": "run",
            "timeline_file": file_ref(args.timeline),
            "topics_file": file_ref(args.topics),
            "progress_file": file_ref(args.progress) if args.progress else None,
            "window": [args.first, args.last],
            "timezone": datetime.now().astimezone().strftime("%z"),
            "limit": args.limit,
            "turns": len(rows),
            "menu": args.menu,
            "capacity": capacity,
            "conditions": args.conditions,
            "repeats": args.repeats,
            "model": params.model,
            "temperature": params.temperature,
            "max_tokens": params.max_tokens,
            "reasoning_effort": params.reasoning_effort,
            "timeout_ms": router_config.timeout_ms,
            "language": language,
            "router_prompt": sha256_hex(
                get_gateway_prompt_text("topic_router_prompt", language).encode("utf-8")
            )[:16],
        },
    )
    done = (
        {(row["block_id"], row["condition"], row["run"]) for row in read_jsonl(args.out)}
        if args.out.exists()
        else set()
    )

    def job(row: dict[str, Any], condition: str, repeat: int) -> Callable[[], Awaitable[None]]:
        async def go() -> None:
            at = row["created_at"]
            topic_ids = menu_topic_ids(row, index, args.menu, capacity)
            shown = progress if condition == "C1" else {}
            snapshots = tuple(topic_snapshot(index, t, at, shown) for t in topic_ids)
            outcome = await route_once(
                engine,
                user_message(index.turns[row["block_id"]]),
                snapshots,
                session_context(index, by_block, row["session_block_ids"]),
                router_config.timeout_ms / 1000,
            )
            append_jsonl(
                args.out,
                {
                    "block_id": row["block_id"],
                    "condition": condition,
                    "menu": args.menu,
                    "run": repeat,
                    "candidates": topic_ids,
                    **outcome,
                },
            )

        return go

    jobs = [
        job(row, condition, repeat)
        for repeat in range(args.repeats)
        for condition in args.conditions
        for row in rows
        if (row["block_id"], condition, repeat) not in done
    ]
    try:
        await gather_limited(jobs, args.concurrency)
    except StopLineReachedError as error:
        raise SystemExit(
            f"{error}；已写出的结果保留，调高 --stop-tokens 后用同一个输出续跑"
        ) from error
    results = read_jsonl(args.out)
    errors = collections.Counter(row["error"] for row in results if row["error"])
    print(
        f"turns={len(rows)} results={len(results)} errors={dict(errors)} "
        f"spent_tokens={metered.spent}"
    )


# ---------------------------------------------------------------- score


@dataclass(frozen=True)
class Expected:
    """一轮可以接受的答案：候选中可以续接的话题、新建算不算对，以及这项工作此前出现过没有。"""

    topics: frozenset[str]
    new_ok: bool
    seen_before: bool
    covered: bool


def expected_answer(
    block_id: str,
    candidates: list[str],
    labels: Labels,
    timeline_by_block: dict[str, dict[str, Any]],
) -> Expected:
    at = timeline_by_block[block_id]["created_at"]

    def topics_of(work: str) -> set[str]:
        found = {topic_id for topic_id, labeled in labels.topic_work.items() if labeled == work}
        found |= {
            timeline_by_block[other]["topic_id"]
            for other, labeled in labels.turn_work.items()
            if labeled == work and timeline_by_block[other]["created_at"] < at
        }
        return found

    seen = topics_of(labels.turn_work[block_id])
    flag = labels.turn_flag[block_id]
    alternative = flag.removeprefix("两可:") if flag.startswith("两可:") else None
    acceptable = seen | (topics_of(alternative) if alternative not in (None, "NEW") else set())
    in_menu = frozenset(acceptable & set(candidates))
    return Expected(
        topics=in_menu,
        new_ok=not in_menu or alternative == "NEW",
        seen_before=bool(seen),
        covered=bool(seen & set(candidates)),
    )


def judge(final: str, expected: Expected) -> str:
    """一次路由的结局：correct、merge（误并）、split（误拆）或 wrong（续错）。"""
    if final == NEW_TOPIC:
        return "correct" if expected.new_ok else "split"
    if final in expected.topics:
        return "correct"
    return "merge" if not expected.topics else "wrong"


def percentile(values: list[int], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * share))] if ordered else 0.0


def summarize(
    rows: list[dict[str, Any]],
    labels: Labels,
    timeline_by_block: dict[str, dict[str, Any]],
    budget_ms: int,
) -> dict[str, Any]:
    """一个菜单与条件下全部重复的指标；比例都是各次重复合在一起算的。"""
    judged = []
    for row in rows:
        if labels.turn_flag[row["block_id"]] == "不足":
            continue
        expected = expected_answer(row["block_id"], row["candidates"], labels, timeline_by_block)
        first_turn = not timeline_by_block[row["block_id"]]["session_block_ids"]
        judged.append((row, expected, first_turn))
    runs = len({row["run"] for row, _, _ in judged}) or 1

    def outcomes(field_name: str, group: str) -> dict[str, Any]:
        picked = [
            (row, expected)
            for row, expected, first_turn in judged
            if group == "all" or (group == "first_turn") == first_turn
        ]
        counts = collections.Counter(judge(row[field_name], e) for row, e in picked)
        total = len(picked)
        return {
            "turns": total // runs,
            "accuracy": counts["correct"] / total if total else None,
            **{kind: counts[kind] / runs for kind in ("merge", "split", "wrong")},
        }

    continuing = [(row, e) for row, e, _ in judged if row["final"] != NEW_TOPIC]
    should_continue = [(row, e) for row, e, _ in judged if e.topics]
    # 候选覆盖只取决于菜单与标注，与模型无关，只数一次重复。
    first_run = min((row["run"] for row, _, _ in judged), default=0)
    seen = [e for row, e, _ in judged if row["run"] == first_run and e.seen_before]
    finals: dict[str, set[str]] = collections.defaultdict(set)
    for row, _, _ in judged:
        finals[row["block_id"]].add(row["final"])
    durations = [row["duration_ms"] for row, _, _ in judged]
    return {
        "runs": runs,
        "excluded_insufficient": sum(
            1 for row in rows if labels.turn_flag[row["block_id"]] == "不足"
        )
        // runs,
        "within_model": {
            group: outcomes("final", group) for group in ("all", "in_conversation", "first_turn")
        },
        "within_budget": {
            group: outcomes("final_within_budget", group)
            for group in ("all", "in_conversation", "first_turn")
        },
        "pollution": (
            sum(judge(r["final"], e) != "correct" for r, e in continuing) / len(continuing)
            if continuing
            else None
        ),
        "continuity": (
            sum(r["final"] in e.topics for r, e in should_continue) / len(should_continue)
            if should_continue
            else None
        ),
        "coverage": sum(e.covered for e in seen) / len(seen) if seen else None,
        "flip_rate": sum(len(v) > 1 for v in finals.values()) / len(finals) if finals else None,
        "latency_ms": {"p50": percentile(durations, 0.5), "p95": percentile(durations, 0.95)},
        "over_budget": (
            sum(d > budget_ms for d in durations) / len(durations) if durations else None
        ),
        "errors": dict(collections.Counter(row["error"] for row, _, _ in judged if row["error"])),
    }


def score(args: argparse.Namespace) -> None:
    budget_ms = load_app_config().gateway.topic_router.timeout_ms
    timeline = read_jsonl(args.timeline)
    by_block = {row["block_id"]: row for row in timeline}
    index = TopicIndex(read_jsonl(args.topics))
    labels = read_worksheet(args.worksheet, list(by_block), list(index.topics))
    results = [row for path in args.results for row in read_jsonl(path)]
    unlabeled = {row["block_id"] for row in results if row["block_id"] not in labels.turn_work}
    if unlabeled:
        raise SystemExit(f"还有 {len(unlabeled)} 轮没有标注，例如 {sorted(unlabeled)[0][:8]}")
    groups: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for row in results:
        groups[(row["menu"], row["condition"])].append(row)
    metrics = {
        f"{menu}/{condition}": summarize(rows, labels, by_block, budget_ms)
        for (menu, condition), rows in sorted(groups.items())
    }
    report = render_report(metrics, groups, labels, by_block, index)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8", newline="\n")
    args.report.with_suffix(".json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(report)


def render_report(
    metrics: dict[str, dict[str, Any]],
    groups: dict[tuple[str, str], list[dict[str, Any]]],
    labels: Labels,
    timeline_by_block: dict[str, dict[str, Any]],
    index: TopicIndex,
) -> str:
    """打分报告：每个菜单与条件的指标、预注册假设的核对，以及每类错误的例子。"""

    def pct(value: float | None) -> str:
        return "-" if value is None else f"{100 * value:.1f}%"

    lines = [
        "# 话题路由回放的打分",
        "",
        "| 菜单/条件 | 轮数 | 命中率（会话内 / 首轮） | 误并 | 误拆 | 续错 | 污染 | 连续性 | 候选覆盖 | 翻转率 | P50 / P95 毫秒 | 超时限 | 时限下命中率 |",
        "|:---|---:|:---|---:|---:|---:|---:|---:|---:|---:|:---|---:|---:|",
    ]
    for name, m in metrics.items():
        model, budget = m["within_model"], m["within_budget"]
        lines.append(
            f"| {name} | {model['all']['turns']} | {pct(model['all']['accuracy'])}"
            f"（{pct(model['in_conversation']['accuracy'])} / {pct(model['first_turn']['accuracy'])}） | "
            f"{model['all']['merge']:g} | {model['all']['split']:g} | {model['all']['wrong']:g} | "
            f"{pct(m['pollution'])} | {pct(m['continuity'])} | {pct(m['coverage'])} | "
            f"{pct(m['flip_rate'])} | {m['latency_ms']['p50']:g} / {m['latency_ms']['p95']:g} | "
            f"{pct(m['over_budget'])} | {pct(budget['all']['accuracy'])} |"
        )
    lines += ["", "误并、误拆、续错是每次重复的平均轮数；不足的轮次不计入。", ""]

    lines.append("## 预注册的核对")
    for menu in sorted({name.split("/")[0] for name in metrics}):
        c0, c1 = metrics.get(f"{menu}/C0"), metrics.get(f"{menu}/C1")
        if c1 is not None:
            inner = c1["within_model"]["in_conversation"]
            lines.append(
                f"- 菜单 {menu}，H1（C1 会话内误拆多于误并）：误拆 {inner['split']:g}，误并 {inner['merge']:g}，{'成立' if inner['split'] > inner['merge'] else '不成立'}"
            )
        if c0 is not None and c1 is not None:
            a0, a1 = c0["within_model"]["all"]["accuracy"], c1["within_model"]["all"]["accuracy"]
            if a0 is not None and a1 is not None:
                lines.append(
                    f"- 菜单 {menu}，H2（进展节选的影响不超过 ±3 个百分点）：C1 − C0 = {100 * (a1 - a0):+.1f} 个百分点，{'成立' if abs(a1 - a0) <= 0.03 else '不成立'}"
                )
    lines.append("")

    def title(topic_id: str) -> str:
        return "新建" if topic_id == NEW_TOPIC else index.topics[topic_id]["topic_title"][:30]

    for (menu, condition), rows in sorted(groups.items()):
        first_run = min(row["run"] for row in rows)
        examples: dict[str, list[str]] = collections.defaultdict(list)
        for row in rows:
            if row["run"] != first_run or labels.turn_flag[row["block_id"]] == "不足":
                continue
            expected = expected_answer(
                row["block_id"], row["candidates"], labels, timeline_by_block
            )
            kind = judge(row["final"], expected)
            if kind == "correct" or len(examples[kind]) >= ERROR_EXAMPLES:
                continue
            accepted = "、".join(title(t) for t in expected.topics) or "新建"
            message = excerpt(user_message(index.turns[row["block_id"]]))
            examples[kind].append(
                f"- `{row['block_id'][:8]}`（{labels.turn_work[row['block_id']]}）{message} → 选了「{title(row['final'])}」，应为「{accepted}」"
            )
        lines.append(f"## 错例：菜单 {menu}，{condition}（第 {first_run} 次重复）")
        for kind, label in (("merge", "误并"), ("split", "误拆"), ("wrong", "续错")):
            lines += ["", f"### {label}", *(examples[kind] or ["- 无"])]
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------- pairs 与 tally

# 题目表中节选的长度：这一轮多给一些，前后几轮与候选话题的轮次少一些。
PAIR_TURN_USER_CHARS = 300
PAIR_TURN_REPLY_CHARS = 200
PAIR_CONTEXT_CHARS = 150
PAIR_FOLLOWING_TURNS = 2
PAIR_RECENT_TOPIC_TURNS = 3
# 两种做法在全部轮次上的净差不超过这个比例，算作没有差别；与预注册的门槛相同。
PAIR_NET_THRESHOLD = 0.03
SIGNIFICANCE = 0.05
TIE_SHARE_LIMIT = 0.7


def pair_items(results: list[dict[str, Any]], first: str, second: str) -> list[dict[str, Any]]:
    """分歧题与校准题，题与题之间还没有打乱。"""
    finals = {(row["block_id"], row["condition"], row["run"]): row["final"] for row in results}
    runs = sorted({row["run"] for row in results})
    blocks = sorted({row["block_id"] for row in results})
    if len(runs) < 2:
        raise SystemExit("校准题需要每种做法至少重复两次")
    for block_id in blocks:
        for condition in (first, second):
            if any((block_id, condition, run) not in finals for run in runs):
                raise SystemExit(f"结果不全：{block_id[:8]} 缺少 {condition} 的某次重复")

    def side(block_id: str, condition: str, run: int) -> dict[str, Any]:
        return {"condition": condition, "run": run, "final": finals[(block_id, condition, run)]}

    def stable(block_id: str, condition: str) -> bool:
        return len({finals[(block_id, condition, run)] for run in runs}) == 1

    items = [
        {
            "group": "divergence",
            "block_id": block_id,
            "sides": [side(block_id, first, runs[0]), side(block_id, second, runs[0])],
        }
        for block_id in blocks
        if stable(block_id, first)
        and stable(block_id, second)
        and finals[(block_id, first, runs[0])] != finals[(block_id, second, runs[0])]
    ]
    for condition in (first, second):
        items += [
            {
                "group": "calibration",
                "block_id": block_id,
                "sides": [side(block_id, condition, runs[0]), side(block_id, condition, runs[1])],
            }
            for block_id in blocks
            if finals[(block_id, condition, runs[0])] != finals[(block_id, condition, runs[1])]
        ]
    return items


def spoken(turn: dict[str, Any], user_limit: int, reply_limit: int) -> str:
    message = user_message(turn)
    said = f"用户：{excerpt(message, user_limit)}" if message.strip() else "[空消息]"
    return f"{said} ‖ 回复：{excerpt(assistant_text(turn), reply_limit)}"


def topic_card(index: TopicIndex, topic_id: str, at: float) -> list[str]:
    """一种放法在题目中的样子：新建，或者旧话题在这一轮之前的标题、摘要、第一轮与最近几轮。"""
    if topic_id == NEW_TOPIC:
        return ["新建一个话题"]
    row = index.topics[topic_id]
    before = index.turns_before(topic_id, at)
    summary = f"：{row['topic_summary']}" if row["topic_summary"] else ""

    def asked(turn: dict[str, Any]) -> str:
        message = user_message(turn)
        return f"用户：{excerpt(message, PAIR_CONTEXT_CHARS)}" if message.strip() else "[空消息]"

    lines = [f"话题「{row['topic_title']}」{summary}", f"第一轮：{asked(before[0])}"]
    recent = before[1:][-PAIR_RECENT_TOPIC_TURNS:]
    if recent:
        lines.append("最近几轮：" + "；".join(asked(turn) for turn in recent))
    return lines


def render_pair(
    number: int,
    row: dict[str, Any],
    left: str,
    right: str,
    index: TopicIndex,
    following: list[dict[str, Any]],
) -> list[str]:
    at = row["created_at"]
    lines = [
        f"## 第 {number} 题（{clock(at)}，会话 {row['conversation_id'][:8]}）",
        "[之前几轮]",
    ]
    lines += [
        f"  {spoken(index.turns[b], PAIR_CONTEXT_CHARS, PAIR_CONTEXT_CHARS)}"
        for b in row["session_block_ids"]
    ] or ["  （这是会话的第一轮）"]
    lines += [
        "[这一轮]",
        f"  {spoken(index.turns[row['block_id']], PAIR_TURN_USER_CHARS, PAIR_TURN_REPLY_CHARS)}",
        "[之后两轮]",
    ]
    lines += [
        f"  {spoken(index.turns[later['block_id']], PAIR_CONTEXT_CHARS, PAIR_CONTEXT_CHARS)}"
        for later in following
    ] or ["  （会话到这里结束）"]
    for label, topic_id in (("左", left), ("右", right)):
        card = topic_card(index, topic_id, at)
        lines.append(f"[{label}] {card[0]}")
        lines += [f"     {line}" for line in card[1:]]
    lines += ["选择：", ""]
    return lines


def pairs(args: argparse.Namespace) -> None:
    """写出题目表与对照表；对照表记下答案对应哪种做法，判完之前不要打开。"""
    if args.sheet.exists() or args.key.exists():
        raise SystemExit("题目表或对照表已存在，不覆盖：里面可能已有判断")
    timeline = read_jsonl(args.timeline)
    by_block = {row["block_id"]: row for row in timeline}
    index = TopicIndex(read_jsonl(args.topics))
    results = read_jsonl(args.results)
    items = pair_items(results, args.first, args.second)
    shuffler = random.Random(args.seed)
    shuffler.shuffle(items)

    conversations: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in timeline:
        conversations[row["conversation_id"]].append(row)

    def following(row: dict[str, Any]) -> list[dict[str, Any]]:
        rows = conversations[row["conversation_id"]]
        position = next(i for i, other in enumerate(rows) if other["block_id"] == row["block_id"])
        return rows[position + 1 : position + 1 + PAIR_FOLLOWING_TURNS]

    lines = [
        f"# 话题路由的成对比较：{len(items)} 题",
        "# 每题给出一轮对话（之前几轮、这一轮与之后两轮的节选）与两种放法：放进左边或右边。",
        "# 在“选择：”后填一个字：左 或 右，表示这一轮与那一边说的是同一个方向，放进去接着读更接得上；",
        "# 差，表示两边都说得通，或者都不好，分不出。",
        "# 旧话题只给这一轮之前的内容：标题与摘要，第一轮与最近几轮的用户消息。没填的题不计，可以分几次判完。",
        "",
    ]
    key_items = []
    for number, item in enumerate(items, start=1):
        sides = item["sides"][::-1] if shuffler.random() < 0.5 else item["sides"]
        row = by_block[item["block_id"]]
        lines += render_pair(
            number, row, sides[0]["final"], sides[1]["final"], index, following(row)
        )
        key_items.append(
            {
                "number": number,
                "group": item["group"],
                "block_id": item["block_id"],
                "left": sides[0],
                "right": sides[1],
            }
        )
    args.sheet.parent.mkdir(parents=True, exist_ok=True)
    args.sheet.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    key = {
        "seed": args.seed,
        "results_file": file_ref(args.results),
        "first": args.first,
        "second": args.second,
        "turns": len({row["block_id"] for row in results}),
        "items": key_items,
    }
    args.key.parent.mkdir(parents=True, exist_ok=True)
    args.key.write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    groups = collections.Counter(item["group"] for item in key_items)
    print(f"items={len(key_items)} {dict(groups)}")


_PAIR_HEADER = re.compile(r"^## 第 (\d+) 题")
_PAIR_CHOICE = re.compile(r"^选择：(.*)$")


def read_choices(path: Path) -> dict[int, str]:
    """读回每题的选择；没填的题跳过，填了却不是左、右或差的拒绝。"""
    choices: dict[int, str] = {}
    number = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if header := _PAIR_HEADER.match(line):
            number = int(header.group(1))
        elif (choice := _PAIR_CHOICE.match(line)) and number is not None:
            value = choice.group(1).strip()
            if not value:
                continue
            if value not in ("左", "右", "差"):
                raise SystemExit(f"第 {number} 题的选择应为 左、右 或 差：{value}")
            choices[number] = value
    return choices


def sign_test(wins: int, losses: int) -> float | None:
    """精确符号检验的双侧 p 值；两边都是 0 时没有检验。"""
    total = wins + losses
    if total == 0:
        return None
    larger = max(wins, losses)
    tail = sum(math.comb(total, k) for k in range(larger, total + 1)) / 2**total
    return min(1.0, 2 * tail)


def tally(args: argparse.Namespace) -> None:
    key = json.loads(args.key.read_text(encoding="utf-8"))
    items = {item["number"]: item for item in key["items"]}
    choices = read_choices(args.sheet)
    unknown = sorted(set(choices) - set(items))
    if unknown:
        raise SystemExit(f"题目表中有对照表里没有的题：{unknown[:5]}")
    first, second, turns = key["first"], key["second"], key["turns"]

    def winner(item: dict[str, Any], choice: str) -> dict[str, Any] | None:
        return None if choice == "差" else item["left" if choice == "左" else "right"]

    answered = [(items[number], choice) for number, choice in sorted(choices.items())]
    divergence = [(item, choice) for item, choice in answered if item["group"] == "divergence"]
    calibration = [(item, choice) for item, choice in answered if item["group"] == "calibration"]

    wins: collections.Counter[str] = collections.Counter()
    by_kind: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    for item, choice in divergence:
        side = winner(item, choice)
        label = "差" if side is None else side["condition"]
        kind = (
            "旧对新建" if NEW_TOPIC in (item["left"]["final"], item["right"]["final"]) else "旧对旧"
        )
        wins[label] += 1
        by_kind[kind][label] += 1
    net = (wins[second] - wins[first]) / turns
    p_divergence = sign_test(wins[second], wins[first])

    left = sum(choice == "左" for _, choice in answered)
    right = sum(choice == "右" for _, choice in answered)
    p_position = sign_test(left, right)
    run_wins: collections.Counter[str] = collections.Counter()
    for item, choice in calibration:
        side = winner(item, choice)
        run_wins["差" if side is None else f"run{side['run']}"] += 1
    # 校准题两边是同一种做法的两次重复；对照表里只有这两次。
    runs = sorted(
        {
            side["run"]
            for item in items.values()
            if item["group"] == "calibration"
            for side in (item["left"], item["right"])
        }
    )
    p_runs = sign_test(run_wins[f"run{runs[0]}"], run_wins[f"run{runs[1]}"]) if runs else None

    usable = all(p is None or p > SIGNIFICANCE for p in (p_position, p_runs))
    significant = p_divergence is not None and p_divergence <= SIGNIFICANCE
    if not usable:
        decision = (
            "比较方法没有通过自检（位置偏差或两次重复之间的偏好显著）：只报数字，不据此决定下一步"
        )
    elif significant and net > PAIR_NET_THRESHOLD:
        decision = f"{second} 显著更好，并且净差超过 {PAIR_NET_THRESHOLD:.0%}"
    elif significant and net < -PAIR_NET_THRESHOLD:
        decision = f"{first} 显著更好，并且净差超过 {PAIR_NET_THRESHOLD:.0%}"
    else:
        decision = "没有可测的差别"
    tie_share = wins["差"] / len(divergence) if divergence else None
    if tie_share is not None and tie_share > TIE_SHARE_LIMIT:
        decision += f"；分歧题中“差”占 {tie_share:.0%}，超过七成"

    def p_text(p: float | None) -> str:
        return "-" if p is None else f"{p:.3f}"

    def counts(counter: collections.Counter[str]) -> str:
        return f"{second} 胜 {counter[second]}，{first} 胜 {counter[first]}，差 {counter['差']}"

    total_by_group = collections.Counter(item["group"] for item in items.values())
    lines = [
        "# 成对比较的统计",
        "",
        f"- 已判：分歧题 {len(divergence)}/{total_by_group['divergence']}，"
        f"校准题 {len(calibration)}/{total_by_group['calibration']}",
        f"- 分歧题：{counts(wins)}；净差 {net:+.1%}（除以全部 {turns} 轮）；符号检验 p = {p_text(p_divergence)}",
    ]
    lines += [f"  - {kind}：{counts(counter)}" for kind, counter in sorted(by_kind.items())]
    lines += [
        f"- 位置偏差：选左 {left}，选右 {right}；符号检验 p = {p_text(p_position)}",
        f"- 校准题（两次重复之间）：{dict(run_wins)}；符号检验 p = {p_text(p_runs)}",
        (
            f"- “差”的比例：分歧题 {tie_share if tie_share is None else f'{tie_share:.0%}'}，校准题 "
            f"{run_wins['差'] / len(calibration):.0%}"
            if calibration
            else "- “差”的比例：校准题未判"
        ),
        "",
        f"预注册的核对：H2′（净差不超过 {PAIR_NET_THRESHOLD:.0%}，即两边胜的题数之差不超过 "
        f"{int(PAIR_NET_THRESHOLD * turns)} 题）"
        f"{'成立' if abs(wins[second] - wins[first]) <= PAIR_NET_THRESHOLD * turns else '不成立'}；"
        f"决定规则：{decision}。",
    ]
    report = "\n".join(lines)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report + "\n", encoding="utf-8", newline="\n")
    args.report.with_suffix(".json").write_text(
        json.dumps(
            {
                "answered": {"divergence": len(divergence), "calibration": len(calibration)},
                "divergence": dict(wins),
                "by_kind": {kind: dict(counter) for kind, counter in by_kind.items()},
                "net": net,
                "p_divergence": p_divergence,
                "position": {"left": left, "right": right, "p": p_position},
                "calibration": dict(run_wins),
                "p_runs": p_runs,
                "usable": usable,
                "decision": decision,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(report)


# ---------------------------------------------------------------- agreement


def agreement(args: argparse.Namespace) -> None:
    """两份标注表在共同轮次上的逐轮一致率。

    两份的工作编号各自命名，先按重合的轮数一对一配对，重合多的先配，再数同一轮的工作是否对应。
    """
    by_block = {row["block_id"]: row for row in read_jsonl(args.timeline)}
    topics = list(TopicIndex(read_jsonl(args.topics)).topics)
    first = read_worksheet(args.first_sheet, list(by_block), topics)
    second = read_worksheet(args.second_sheet, list(by_block), topics)
    common = [b for b in first.turn_work if b in second.turn_work]
    if not common:
        raise SystemExit("两份标注表没有共同的已标注轮次")
    overlaps = collections.Counter((first.turn_work[b], second.turn_work[b]) for b in common)
    mapping: dict[str, str] = {}
    for (work_a, work_b), _ in overlaps.most_common():
        if work_a not in mapping and work_b not in mapping.values():
            mapping[work_a] = work_b
    disagreed = [b for b in common if mapping.get(first.turn_work[b]) != second.turn_work[b]]
    print(
        f"turns={len(common)} agreement={100 * (1 - len(disagreed) / len(common)):.1f}% "
        f"disagreements={len(disagreed)}"
    )
    for block_id in sorted(disagreed, key=lambda b: by_block[b]["created_at"]):
        print(
            f"- {block_id[:8]} {clock(by_block[block_id]['created_at'])}: "
            f"{first.turn_work[block_id]}（{first.works.get(first.turn_work[block_id], '')}） vs "
            f"{second.turn_work[block_id]}（{second.works.get(second.turn_work[block_id], '')}）"
        )


# ---------------------------------------------------------------- cli


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="在已有数据上回放话题路由并按人工标注打分")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("timeline", help="对上轮次与运行时事件，重建每一轮的候选话题")
    p.add_argument("topics", type=Path, help="short_term.py topics 导出的话题 jsonl")
    p.add_argument("events", type=Path, help="运行时事件所在的目录（数据根下 .hivememory/logs）")
    p.add_argument("out", type=Path, help="输出的时间线 jsonl")

    p = commands.add_parser("worksheet", help="为一个窗口生成标注表")
    p.add_argument("timeline", type=Path, help="timeline 输出的时间线 jsonl")
    p.add_argument("topics", type=Path, help="话题 jsonl")
    p.add_argument("out", type=Path, help="标注表；已存在时不覆盖")
    p.add_argument("--from", dest="first", required=True, help="窗口的第一天，YYYY-MM-DD")
    p.add_argument("--to", dest="last", required=True, help="窗口的最后一天，YYYY-MM-DD")
    p.add_argument("--conversations", help="只取这些会话，逗号分隔的会话标识前缀")

    p = commands.add_parser("run", help="用生产的话题路由重新选话题")
    p.add_argument("timeline", type=Path, help="timeline 输出的时间线 jsonl")
    p.add_argument("topics", type=Path, help="话题 jsonl")
    p.add_argument(
        "out", type=Path, help="输出的 jsonl；运行记录与用量写在同名的 .run.json 与 .usage.jsonl"
    )
    p.add_argument("--from", dest="first", required=True, help="窗口的第一天，YYYY-MM-DD")
    p.add_argument("--to", dest="last", required=True, help="窗口的最后一天，YYYY-MM-DD")
    p.add_argument("--stop-tokens", type=int, required=True, help="累计用量到这么多 token 时停下")
    p.add_argument(
        "--menu", choices=("a", "b"), default="b", help="a 为当时的候选，b 为现在的池规则"
    )
    p.add_argument("--conditions", nargs="+", choices=("C0", "C1"), default=["C0", "C1"])
    p.add_argument("--progress", type=Path, help="short_term.py write 的输出，C1 需要")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--limit", type=int, default=0, help="均匀抽取几轮，0 为全部")
    p.add_argument("--concurrency", type=int, default=8)

    p = commands.add_parser("score", help="按标注给 run 的结果打分")
    p.add_argument("timeline", type=Path, help="timeline 输出的时间线 jsonl")
    p.add_argument("topics", type=Path, help="话题 jsonl")
    p.add_argument("worksheet", type=Path, help="填好的标注表")
    p.add_argument("report", type=Path, help="写出的 Markdown 报告；指标另写在同名的 .json")
    p.add_argument("results", type=Path, nargs="+", help="run 的输出，可以给几份")

    p = commands.add_parser("agreement", help="比较两份标注表的逐轮一致率")
    p.add_argument("timeline", type=Path, help="timeline 输出的时间线 jsonl")
    p.add_argument("topics", type=Path, help="话题 jsonl")
    p.add_argument("first_sheet", type=Path, help="一份标注表")
    p.add_argument("second_sheet", type=Path, help="另一份标注表")

    p = commands.add_parser("pairs", help="挑出两种做法的分歧题与校准题，写出题目表与对照表")
    p.add_argument("timeline", type=Path, help="timeline 输出的时间线 jsonl")
    p.add_argument("topics", type=Path, help="话题 jsonl")
    p.add_argument("results", type=Path, help="run 的输出，含两种做法的各次重复")
    p.add_argument("sheet", type=Path, help="写出的题目表；已存在时不覆盖")
    p.add_argument("key", type=Path, help="写出的对照表；判完之前不要打开")
    p.add_argument("--first", default="C0", help="第一种做法（条件名）")
    p.add_argument("--second", default="C1", help="第二种做法（条件名）")
    p.add_argument("--seed", type=int, required=True, help="打乱题目与左右的随机种子")

    p = commands.add_parser("tally", help="统计填好的题目表")
    p.add_argument("sheet", type=Path, help="填好的题目表")
    p.add_argument("key", type=Path, help="pairs 写出的对照表")
    p.add_argument("report", type=Path, help="写出的 Markdown 报告；数字另写在同名的 .json")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "timeline":
        timeline(args)
    elif args.command == "worksheet":
        worksheet(args)
    elif args.command == "run":
        asyncio.run(run(args))
    elif args.command == "score":
        score(args)
    elif args.command == "agreement":
        agreement(args)
    elif args.command == "pairs":
        pairs(args)
    else:
        tally(args)


if __name__ == "__main__":
    main()
