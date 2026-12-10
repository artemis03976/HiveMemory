"""把 Claude Code 与 Codex 的历史会话记录按时间导入一个试验实例，让它们进入话题，也可以同时生成记忆。

目标是一个用于历史导入的试验实例（``hivememory_lab.instance``）：停下才触发的写进展记录与沉淀在导入期间
不会到达，话题扫描每秒一次。缺省关闭记忆提取，导入只看路由的结果与话题的进展记录，不产生中期记忆。
开着生成（``run --generate``）时，沉淀照常按积量（还没沉淀的交互超过阈值）与池满腾位置发生；
导入结束之后，话题池中剩下的话题逐个沉淀并退役，等生成任务都结束，再把最终的库写进运行目录。``--since`` 与 ``--until`` 只导入开始
时间在这个窗口内的轮次。

读取：用连接器的读取器解析目录下的会话记录，轮次的切分、事件与能力调用的归一化与日常导入相同；
子 Agent 的会话记录跳过（Claude Code ``subagents`` 目录下的，与会话元数据写明来自子 Agent 的
Codex 会话记录）。有两处与日常导入不同：

- 结局：日常导入的结局有一部分来自 hook 写下的结束记录，历史中没有这些记录。会话记录写明的结局
  照用（Codex）；其次，有中断标记的记为 ``cancelled``；助手正常收尾（最后一条消息不再等待工具
  结果，Claude Code 此时触发 ``Stop``）的记为 ``completed``；其余的记为 ``cancelled``。会话记录
  末尾还没有收尾、文件 30 分钟内还有写入的一轮仍在进行，不导入。
- 复制的轮次：Claude Code 恢复会话时把之前的条目复制进新的会话记录，轮次标识与时间不变。同一来源、
  同一轮次标识只导入一次，取它最早出现的那份会话记录中的：开始最早的那份。较早的版本把复制的条目
  放在新会话记录的开头，``sessionId`` 仍是原会话的，两份会话记录的开始时间因此相同；这时取条目的
  会话标识就是这份会话记录的那份。较新的版本把复制的条目改写为新会话的 ``sessionId``，新会话记录
  开始于原会话之后。

子命令：

- ``count``：不导入，列出每个会话的轮数与时间范围，以及跳过的会话记录与轮次，用来先估规模；
- ``run``：建立或沿用运行目录中的试验实例，逐轮导入并等待，写出每轮的结果与全部话题；
- ``view``：把 ``run`` 的结果写成一个独立的网页，逐轮看落点、话题池与话题的增长。

``run`` 怎样提交与等待：

- 全部轮次按开始时间排成一列逐轮提交。一轮的请求与连接器日常提交的相同：用户消息、同一份会话
  记录中之前最近几轮的节选、事件与结局；Agent 是这一轮所属 harness 的缺省 Agent。
- 提交返回之后，等这一轮引起的话题维护（命名、按积量写的进展记录）都有了结局再提交下一轮：
  维护开始时与写下或失败时各发一个同类型的运行时事件，导入器读试验实例的事件文件，等到没有未结束
  的维护、并且之后至少过了两次话题扫描，免得扫描刚要开始的维护被漏掉。没有写下东西的维护只有开始
  事件：维护所在的话题退役时不再等它，其余情形等到每轮等待的上限。
  等待超过上限时，这一轮记下仍未结束的维护，继续下一轮。
- 中断后再次运行时，跳过结果中已有的轮次接着导入。Import Bus 的查重只在一个后端进程之内，每次
  ``run`` 都重新启动实例，所以不能靠它跳过；提交返回之后、写下结果之前被强行结束的那一轮，再次
  运行时会重复提交一次。

运行目录中的输出：

- ``turns.jsonl``：每轮一行，按提交的顺序。``key``（来源与轮次标识）、``source``、``agent_id``、
  ``conversation_id``、``turn_id``、``path``、``started_at``（Unix 秒）、``user_message`` 与
  ``reply``（截法与交给路由的最近几轮相同）、``context``（作为最近几轮提交的之前几轮的 ``key``，
  从旧到新）、``submit``（提交的分类、HTTP 状态、导入的结局与拒绝原因）、``topic_id`` 与
  ``new_topic``（导入器第一次见到这个话题）、``routing``（``path`` 为 ``router``、``fallback``
  或 ``empty_message``，兜底时 ``fallback_reasons`` 是话题路由一步的兜底原因）、``wait``
  （``settled``、``timed_out`` 或 ``interrupted``，用了几秒，超时时仍未结束的维护）与 ``pool``
  （等待之后的话题池，每个话题的标识、标题、摘要、收到的轮数与进展记录的条数）。
- ``topics.jsonl``：导入期间见过的全部话题，每行是话题列表中这个话题最后一次读到的样子（含进展
  记录的全文），``resident`` 表示最后一次读话题池时它还在池中，``last_seen_after`` 是读到它的那一轮。
  话题退役之后读不到，导出的是它退役之前最后的样子。
- ``runs.jsonl``：每次 ``run`` 一行，记下代码版本、输入与窗口。
- ``library.jsonl``：开着生成时，导入结束、沉淀完之后 Workspace 中的全部记忆，每行一条，取管理接口
  的返回。之后再导入轮次时先删去，沉淀完重写。

用法：

    python scripts/eval/import_history.py count --claude-code <目录> --codex <目录>
    python scripts/eval/import_history.py run <运行目录> --claude-code <目录> --codex <目录>
    python scripts/eval/import_history.py view <运行目录>
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import contextlib
import json
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from hivememory.config.app import load_default_config
from hivememory_lab.common import REPO_ROOT, append_jsonl, code_version, read_jsonl, write_jsonl
from hivememory_lab.eval.routing_page import write_view_page
from hivememory_lab.instance import (
    DEFAULT_PORTS,
    HISTORY_IMPORT_AGENT_IDS,
    HISTORY_IMPORT_SCAN_SECONDS,
    SPEC_FILE,
    InstanceEndpoints,
    TrialInstanceError,
    TrialSpec,
    create,
    data_root,
    list_memories,
    load_spec,
    management_headers,
    parse_ports,
    run_instance,
    settle_and_drain,
)
from hivememory_lab.models import default_generation_model

# 连接器不在 hivememory 包内，按插件运行时的方式从仓库目录导入。
CONNECTOR_ROOT = REPO_ROOT / "integrations" / "hivememory"
sys.path.insert(0, str(CONNECTOR_ROOT))

from connector.claude_code.reader import HARNESS as CLAUDE_CODE
from connector.claude_code.reader import ClaudeCodeReader
from connector.codex.reader import HARNESS as CODEX
from connector.codex.reader import CodexReader
from connector.core.client import ImportClient, SubmitResult
from connector.core.config import ConnectorConfig, Harness
from connector.core.state import RECENT_TURNS, Outcome
from connector.core.sync import (
    MAX_SERVER_ERRORS,
    RECENT_TEXT_LIMIT,
    STALE_SECONDS,
    final_assistant_message,
    turn_info,
)
from connector.core.transcript import TranscriptReader, TranscriptTurn, read_entries

DEFAULT_USER = "owner"
LIBRARY_FILE = "library.jsonl"
DEFAULT_WAIT_SECONDS = 300
# 提交要等这一轮应用完成，其中有路由的模型调用；后端本机运行，给足时间。
SUBMIT_TIMEOUT_SECONDS = 600
# 服务暂不可用时的重试次数，间隔从 1 秒起翻倍。
SUBMIT_ATTEMPTS = 6
POLL_SECONDS = 0.2
# 没有未结束的维护之后再等的时间：话题扫描按调度器每秒一次的节拍到期，等过两次扫描。
QUIET_SECONDS = 2 * HISTORY_IMPORT_SCAN_SECONDS + 1.0
MAINTENANCE_EVENTS = frozenset({"topic.progress_recorded", "topic.named"})


@dataclass(frozen=True)
class HarnessHistory:
    """一种 harness 的会话记录：读取器与固定取值，以及怎样认出子 Agent 的会话记录。"""

    harness: Harness
    reader: TranscriptReader

    def is_subagent(self, path: Path) -> bool:
        if self.harness is CLAUDE_CODE:
            return "subagents" in path.parts
        first = next(read_entries(str(path), 0), None)
        payload = first[2].get("payload") if first is not None else None
        source = payload.get("source") if isinstance(payload, dict) else None
        return isinstance(source, dict) and "subagent" in source


HARNESSES = {
    CLAUDE_CODE.source: HarnessHistory(CLAUDE_CODE, ClaudeCodeReader()),
    CODEX.source: HarnessHistory(CODEX, CodexReader()),
}


@dataclass(frozen=True)
class HistoryTurn:
    """排进导入顺序的一轮：所属 harness、会话记录、读取器给出的轮次、结局与之前的最近几轮。"""

    source: str
    agent_id: str
    path: Path
    turn: TranscriptTurn
    outcome: Outcome
    previous: list[TranscriptTurn]

    @property
    def key(self) -> str:
        return turn_key(self.source, self.turn.turn_id)

    @property
    def started_at(self) -> float:
        # 读取时已经拒绝没有开始时间的轮次。
        assert self.turn.started_at is not None
        started_at: float = self.turn.started_at
        return started_at


@dataclass
class History:
    """按开始时间排好的轮次，以及读取时跳过的会话记录与轮次，按来源计数。"""

    turns: list[HistoryTurn]
    files: collections.Counter[str]
    subagent_files: collections.Counter[str]
    copied_turns: collections.Counter[str]
    in_progress_turns: collections.Counter[str]


def turn_key(source: str, turn_id: str) -> str:
    return f"{source}:{turn_id}"


def history_outcome(turn: TranscriptTurn, *, stale: bool) -> Outcome | None:
    """没有 hook 结束记录时一轮的结局；仍在进行时为 ``None``。"""
    if turn.outcome is not None:
        return turn.outcome
    if turn.interrupted:
        return "cancelled"
    if turn.looks_complete:
        return "completed"
    if turn.closed_by_next_turn or stale:
        return "cancelled"
    return None


def read_history(directories: dict[str, list[Path]]) -> History:
    """读出各 harness 目录下的会话记录，排成导入的顺序。

    之前的最近几轮取同一份会话记录中的，与连接器同步一份会话记录时相同。没有开始时间的轮次无法
    排序，直接拒绝。
    """
    history = History(
        [],
        collections.Counter(),
        collections.Counter(),
        collections.Counter(),
        collections.Counter(),
    )
    turns: list[HistoryTurn] = []
    file_started: dict[Path, float | None] = {}
    now = time.time()
    for source, roots in directories.items():
        harness = HARNESSES[source]
        for root in roots:
            for path in sorted(root.rglob("*.jsonl")):
                if harness.is_subagent(path):
                    history.subagent_files[source] += 1
                    continue
                history.files[source] += 1
                file_started[path] = harness.reader.started_at(str(path))
                file_turns = harness.reader.read(str(path), 0)
                stale = now - path.stat().st_mtime > STALE_SECONDS
                for index, turn in enumerate(file_turns):
                    outcome = history_outcome(turn, stale=stale)
                    if outcome is None:
                        history.in_progress_turns[source] += 1
                        continue
                    if turn.started_at is None:
                        raise SystemExit(f"轮次没有开始时间：{path} turn={turn.turn_id}")
                    turns.append(
                        HistoryTurn(
                            source=source,
                            agent_id=harness.harness.default_agent_id,
                            path=path,
                            turn=turn,
                            outcome=outcome,
                            previous=file_turns[max(0, index - RECENT_TURNS) : index],
                        )
                    )
    # 复制的轮次与原来的开始时间相同，排在一起，下面只留第一个：开始最早的会话记录排在前面；开始
    # 时间也相同时，条目的会话标识就是文件名的排在前面（规则见模块说明的复制的轮次）。Codex 的会话
    # 标识不是文件名，这一项对它都相同，不影响取舍。
    turns.sort(
        key=lambda item: (
            item.started_at,
            item.source,
            file_started[item.path],
            item.turn.conversation_id != item.path.stem,
            str(item.path),
            item.turn.start_offset,
        )
    )
    seen: set[str] = set()
    for item in turns:
        if item.key in seen:
            history.copied_turns[item.source] += 1
            continue
        seen.add(item.key)
        history.turns.append(item)
    return history


def local_time(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M")


# ---------------------------------------------------------------- count


def count(args: argparse.Namespace) -> None:
    """每个会话一行：来源、会话标识、轮数、第一轮与最后一轮的开始时间；最后按来源汇总。"""
    history = read_history(input_directories(args))
    conversations: dict[tuple[str, str], list[HistoryTurn]] = {}
    for item in history.turns:
        conversations.setdefault((item.source, item.turn.conversation_id), []).append(item)
    for (source, conversation), items in conversations.items():
        print(
            f"{source:<12} {conversation:<40} {len(items):>5}  "
            f"{local_time(items[0].started_at)} — {local_time(items[-1].started_at)}"
        )
    print()
    for source in HARNESSES:
        if not history.files[source] and not history.subagent_files[source]:
            continue
        sessions = sum(1 for key in conversations if key[0] == source)
        turns = sum(1 for item in history.turns if item.source == source)
        print(
            f"{source}: {history.files[source]} 份会话记录、{sessions} 个会话、{turns} 轮；"
            f"跳过子 Agent 的会话记录 {history.subagent_files[source]} 份、"
            f"复制的轮次 {history.copied_turns[source]}、仍在进行的轮次 "
            f"{history.in_progress_turns[source]}"
        )
    if history.turns:
        print(
            f"合计 {len(history.turns)} 轮，{local_time(history.turns[0].started_at)} 至 "
            f"{local_time(history.turns[-1].started_at)}"
        )


# ---------------------------------------------------------------- run


class EventTail:
    """增量读取试验实例的运行时事件文件，只读完整的行。

    文件在本地午夜切分：旧文件改名为带日期后缀的文件，新文件从头写起。读到文件比上次读到的位置
    短时，先读完切出去的那个文件，再从新文件的开头读。
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._offset = path.stat().st_size

    def read(self) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        if self._path.stat().st_size < self._offset:
            rotated = sorted(self._path.parent.glob(self._path.name + ".*"))[-1]
            events.extend(self._read_from(rotated))
            self._offset = 0
        events.extend(self._read_from(self._path))
        return events

    def _read_from(self, path: Path) -> list[dict[str, Any]]:
        events = []
        with path.open("rb") as stream:
            stream.seek(self._offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                self._offset += len(line)
                events.append(json.loads(line))
        return events


@dataclass(frozen=True)
class Instance:
    """运行中的试验实例：地址与凭据、导入的提交客户端、管理请求与事件文件。"""

    endpoints: InstanceEndpoints
    client: ImportClient
    http: httpx.Client
    user: str
    events: EventTail

    def pool(self) -> list[dict[str, Any]]:
        """话题池中的全部话题，即话题列表的返回。"""
        response = self.http.get("/api/v1/topics", headers={"X-User-ID": self.user})
        response.raise_for_status()
        topics: list[dict[str, Any]] = response.json()["topics"]
        return topics


def submit(client: ImportClient, body: dict[str, Any]) -> SubmitResult:
    """提交一轮：服务暂不可用时退避重试，服务器内部错误至多提交三次后作为这一轮的结果返回。

    重试用完仍不可用，或连接器的配置不对时停下；这一轮不写结果，再次运行时从它接着导入。
    """
    server_errors = 0
    for attempt in range(SUBMIT_ATTEMPTS):
        result = client.submit(body)
        if result.kind == "server_error":
            server_errors += 1
            if server_errors < MAX_SERVER_ERRORS:
                continue
            return result
        if result.kind != "retryable":
            break
        time.sleep(2**attempt)
    if result.kind in ("retryable", "misconfigured"):
        raise SystemExit(
            f"提交停下：kind={result.kind} status={result.status} error={result.error} "
            f"reason={result.reason}"
        )
    return result


def wait_for_maintenance(
    events: EventTail, limit: float
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """等到没有未结束的话题维护、并且之后安静了 ``QUIET_SECONDS``；返回等待的结果与读到的事件。

    维护以 (事件类型, 话题) 计：``started`` 加一，结局减一，没有开始事件的结局（之前超时的维护）
    不计。话题退役时它的维护不再等：退役之后维护什么也写不下，只有开始事件。
    """
    window: list[dict[str, Any]] = []
    pending: collections.Counter[tuple[str, str]] = collections.Counter()
    started = time.monotonic()
    quiet_since = started
    while True:
        for event in events.read():
            window.append(event)
            topic_id = event.get("topic_id")
            if event["event_type"] == "topic.settled" and (event.get("data") or {}).get("retired"):
                for key in [key for key in pending if key[1] == topic_id]:
                    del pending[key]
            if event["event_type"] not in MAINTENANCE_EVENTS or not topic_id:
                continue
            quiet_since = time.monotonic()
            key = (event["event_type"], topic_id)
            if event.get("status") == "started":
                pending[key] += 1
            elif pending[key] > 0:
                pending[key] -= 1
            if pending[key] <= 0:
                del pending[key]
        now = time.monotonic()
        if not pending and now - quiet_since >= QUIET_SECONDS:
            return {"status": "settled", "seconds": round(now - started, 1)}, window
        if now - started >= limit:
            unfinished = sorted(f"{event_type} {topic_id}" for event_type, topic_id in pending)
            return {
                "status": "timed_out",
                "seconds": round(now - started, 1),
                "pending": unfinished,
            }, window
        time.sleep(POLL_SECONDS)


def routing(user_message: str, window: list[dict[str, Any]]) -> dict[str, Any]:
    """这一轮的话题怎样确定：用户消息为空时的规则、话题路由一步的兜底，其余是模型选出的。

    逐轮提交，这一轮的事件就是提交开始到等待结束之间读到的；没有 Gateway 工作流的结束事件时
    （例如重复提交），``path`` 为空。
    """
    if not user_message.strip():
        return {"path": "empty_message", "fallback_reasons": []}
    workflow = next(
        (event for event in window if event["event_type"] == "gateway.workflow.completed"), None
    )
    if workflow is None:
        return {"path": None, "fallback_reasons": []}
    reasons = [
        fallback["reason"]
        for fallback in (workflow.get("data") or {}).get("fallbacks") or []
        if fallback.get("step_id") == "topic_routing"
    ]
    return {"path": "fallback" if reasons else "router", "fallback_reasons": reasons}


def pool_summary(topics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "topic_id": topic["topic_id"],
            "title": topic["topic_title"],
            "summary": topic["topic_summary"],
            "block_count": topic["block_count"],
            "progress": len(topic["progress_record"]),
        }
        for topic in topics
    ]


def import_turn(
    instance: Instance,
    item: HistoryTurn,
    *,
    results: Path,
    seen_topics: set[str],
    wait_seconds: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]] | None]:
    """提交一轮并等它引起的维护结束，写下这一轮的结果；返回结果、这一轮的事件与之后的话题池。

    等待或读话题池时被中断，这一轮照样写下结果，``wait`` 为 ``interrupted``。
    """
    instance.events.read()  # 之前的事件属于更早的轮次
    body = {
        **turn_info(item.source, item.turn, item.previous),
        "agent_id": item.agent_id,
        "outcome": item.outcome,
        "events": item.turn.events,
        "model_used": item.turn.model_used,
    }
    result = submit(instance.client, body)
    row: dict[str, Any] = {
        "key": item.key,
        "source": item.source,
        "agent_id": item.agent_id,
        "conversation_id": item.turn.conversation_id,
        "turn_id": item.turn.turn_id,
        "path": str(item.path),
        "started_at": item.started_at,
        "user_message": item.turn.user_message[:RECENT_TEXT_LIMIT],
        "reply": final_assistant_message(item.turn.events)[:RECENT_TEXT_LIMIT],
        "context": [turn_key(item.source, earlier.turn_id) for earlier in item.previous],
        "submit": {
            "kind": result.kind,
            "http_status": result.status,
            "status": result.import_status,
            "error": result.error,
            "reason": result.reason,
        },
        "topic_id": result.topic_id,
        "new_topic": result.topic_id is not None and result.topic_id not in seen_topics,
    }
    wait: dict[str, Any] = {"status": "interrupted"}
    window: list[dict[str, Any]] = []
    pool: list[dict[str, Any]] | None = None
    try:
        wait, window = wait_for_maintenance(instance.events, wait_seconds)
        pool = instance.pool()
    finally:
        row.update(
            routing=routing(item.turn.user_message, window),
            wait=wait,
            pool=pool_summary(pool) if pool is not None else None,
        )
        append_jsonl(results, row)
    return row, window, pool


def ensure_instance(run_dir: Path, args: argparse.Namespace) -> TrialSpec:
    """建立用于历史导入的试验实例，已经建立的沿用。

    建立时，结算方式、生成模型与语言取参数，没有给出的取主配置；``--generate`` 决定是否开着生成。
    沿用已有的实例时这几项以建立时为准，只是 ``--generate`` 必须与建立时一致：同一个运行目录不能
    一段开着生成、一段不开。
    """
    if not (run_dir / SPEC_FILE).exists():
        config = load_default_config()
        backend, qdrant_http, qdrant_grpc = args.ports
        create(
            run_dir,
            TrialSpec(
                users=(args.user,),
                agent_ids=HISTORY_IMPORT_AGENT_IDS,
                history_import=True,
                settle_mode=args.settle_mode or config.patchouli.generation.settle_mode,
                generation_model=args.generation_model or default_generation_model(),
                language=args.language or config.i18n.language.value,
                backend_port=backend,
                qdrant_http_port=qdrant_http,
                qdrant_grpc_port=qdrant_grpc,
                log_level="INFO",
                history_generation=args.generate,
            ),
        )
    spec = load_spec(run_dir)
    if not spec.history_import:
        raise SystemExit(f"{run_dir} 不是用于历史导入的试验实例")
    if args.user not in spec.users:
        raise SystemExit(f"试验实例没有登记用户 {args.user}：{list(spec.users)}")
    if spec.history_generation != args.generate:
        state = "开着" if spec.history_generation else "没有开"
        raise SystemExit(f"{run_dir} 的实例建立时{state}生成，与这次的 --generate 不一致")
    return spec


@contextlib.contextmanager
def started_instance(run_dir: Path, user: str) -> Iterator[Instance]:
    """启动试验实例；事件文件读不到时停下，否则每一轮都会等到上限。"""
    with run_instance(run_dir) as endpoints:
        events_path = data_root(run_dir) / "logs" / "runtime-events.jsonl"
        if not events_path.is_file():
            raise SystemExit(f"读不到试验实例的运行时事件：{events_path}")
        with httpx.Client(
            base_url=endpoints.base_url,
            trust_env=False,
            timeout=60,
            headers={"Authorization": f"Bearer {endpoints.management_token}"},
        ) as http:
            yield Instance(
                endpoints=endpoints,
                client=ImportClient(import_config(run_dir, endpoints, user)),
                http=http,
                user=user,
                events=EventTail(events_path),
            )


def import_config(run_dir: Path, endpoints: InstanceEndpoints, user: str) -> ConnectorConfig:
    """提交客户端的配置：以试验实例的导入来源认证；Agent 写在每一轮的请求里。"""
    return ConnectorConfig(
        url=endpoints.base_url,
        principal_id=endpoints.principal_id,
        agent_id="",
        user_id=user,
        state_dir=run_dir,
        token=endpoints.import_token,
        timeout_seconds=SUBMIT_TIMEOUT_SECONDS,
    )


def run(args: argparse.Namespace) -> None:
    run_dir: Path = args.run_dir
    directories = input_directories(args)
    history = read_history(directories)
    spec = ensure_instance(run_dir, args)
    results = run_dir / "turns.jsonl"
    rows = read_jsonl(results) if results.exists() else []
    done = {row["key"] for row in rows}
    in_window = [item for item in history.turns if in_import_window(item.started_at, args)]
    pending = [item for item in in_window if item.key not in done]
    if args.limit is not None:
        pending = pending[: args.limit]
    seen_topics = {row["topic_id"] for row in rows if row["topic_id"]}
    topics_path = run_dir / "topics.jsonl"
    topics = (
        {row["topic_id"]: row for row in read_jsonl(topics_path)} if topics_path.exists() else {}
    )
    append_jsonl(
        run_dir / "runs.jsonl",
        {
            "started_at": datetime.now(UTC).isoformat(),
            "code": code_version(),
            "inputs": {
                source: [str(root) for root in roots] for source, roots in directories.items()
            },
            "user": args.user,
            "since": args.since.isoformat() if args.since else None,
            "until": args.until.isoformat() if args.until else None,
            "generate": spec.history_generation,
            "already_imported": len(done),
            "to_import": len(pending),
        },
    )
    print(
        f"已导入 {len(done)} 轮，这次导入 {len(pending)} 轮"
        f"（窗口内 {len(in_window)} 轮，共 {len(history.turns)} 轮）",
        flush=True,
    )
    library_path = run_dir / LIBRARY_FILE
    if pending:
        library_path.unlink(missing_ok=True)
    elif not spec.history_generation or library_path.exists():
        return
    with started_instance(run_dir, args.user) as instance:
        try:
            for position, item in enumerate(pending, 1):
                row, window, pool = import_turn(
                    instance,
                    item,
                    results=results,
                    seen_topics=seen_topics,
                    wait_seconds=args.wait_seconds,
                )
                if (
                    position == 1
                    and row["submit"]["kind"] == "confirmed"
                    and not any(event["event_type"].startswith("import.turn.") for event in window)
                ):
                    raise SystemExit("第一轮提交之后没有读到它的导入事件，检查试验实例的事件文件")
                if row["topic_id"]:
                    seen_topics.add(row["topic_id"])
                if pool is not None:
                    record_pool(topics, pool, after=item.key)
                print(
                    f"{position}/{len(pending)} {local_time(item.started_at)} {item.key} "
                    f"-> {row['submit']['status'] or row['submit']['kind']} {row['topic_id']} "
                    f"{row['routing']['path']} wait={row['wait']['status']}:{row['wait'].get('seconds')}s",
                    flush=True,
                )
        finally:
            write_jsonl(topics_path, topics.values())
        if spec.history_generation:
            settle_window(instance, library_path)


def in_import_window(started_at: float, args: argparse.Namespace) -> bool:
    """开始时间在 ``--since`` 与 ``--until`` 之间（含起点、不含终点）；没有给出的一端不限。"""
    if args.since is not None and started_at < args.since.timestamp():
        return False
    return args.until is None or started_at < args.until.timestamp()


def settle_window(instance: Instance, library_path: Path) -> None:
    """开着生成时导入结束的一步：沉淀话题池中剩下的话题，等生成任务都结束，写出最终的库。"""

    async def settle() -> tuple[dict[str, int], dict[str, dict[str, Any]]]:
        async with httpx.AsyncClient(
            base_url=instance.endpoints.base_url, trust_env=False, timeout=600
        ) as http:
            headers = management_headers(instance.endpoints, instance.user)
            statuses = await settle_and_drain(http, headers)
            return statuses, await list_memories(http, headers)

    statuses, library = asyncio.run(settle())
    write_jsonl(library_path, library.values())
    print(f"窗口末尾沉淀：生成任务 {statuses}，库中 {len(library)} 条记忆", flush=True)


def record_pool(
    topics: dict[str, dict[str, Any]], pool: list[dict[str, Any]], *, after: str
) -> None:
    """记下这次读到的话题池：池中的话题换成新读到的样子，不在池中的标为不再驻留。"""
    resident = {topic["topic_id"] for topic in pool}
    for topic_id, topic in topics.items():
        if topic_id not in resident:
            topic["resident"] = False
    for topic in pool:
        topics[topic["topic_id"]] = {**topic, "resident": True, "last_seen_after": after}


# ---------------------------------------------------------------- view


def view(args: argparse.Namespace) -> None:
    """写出一个独立的网页：按提交的顺序逐轮看落进哪个话题、之后的话题池与会话上下文，以及话题的增长。

    页面不联网、不需要服务，数据都写在页面里。话题与会话都按第一次出现的先后编号；话题池取每轮
    之后读到的样子，增长图中话题的名字取导出时最后读到的标题。
    """
    run_dir: Path = args.run_dir
    rows = read_jsonl(run_dir / "turns.jsonl")
    topics_path = run_dir / "topics.jsonl"
    exported = read_jsonl(topics_path) if topics_path.exists() else []
    numbers: dict[str, int] = {}
    conversations: dict[str, int] = {}

    def number(topic_id: str) -> int:
        return numbers.setdefault(topic_id, len(numbers) + 1)

    sequence = []
    for row in rows:
        conversation = conversations.setdefault(row["conversation_id"], len(conversations) + 1)
        sequence.append(
            {
                "key": row["key"],
                "conversation": conversation,
                "agent": row["agent_id"],
                "context": row["context"],
                "topic": number(row["topic_id"]) if row["topic_id"] else None,
                "created": row["new_topic"],
                "status": row["submit"]["status"] or row["submit"]["kind"],
                "path": row["routing"]["path"],
                "reasons": row["routing"]["fallback_reasons"],
                "wait": row["wait"],
                "pool": (
                    None
                    if row["pool"] is None
                    else [
                        {
                            "topic": number(topic["topic_id"]),
                            "title": topic["title"],
                            "summary": topic["summary"],
                            "block_count": topic["block_count"],
                            "progress": topic["progress"],
                        }
                        for topic in row["pool"]
                    ]
                ),
            }
        )
    data = {
        "turns": {
            row["key"]: {
                "time": clock(row["started_at"]),
                "user": row["user_message"],
                "reply": row["reply"],
            }
            for row in rows
        },
        "sequence": sequence,
        "titles": {
            number(topic["topic_id"]): topic["topic_title"]
            for topic in exported
            if topic["topic_id"] in numbers
        },
    }
    out: Path = args.out or run_dir / "view.html"
    write_view_page(out, data)
    print(f"{len(rows)} 轮、{len(numbers)} 个话题 -> {out}")


def clock(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp).strftime("%m-%d %H:%M")


# ---------------------------------------------------------------- cli


def input_directories(args: argparse.Namespace) -> dict[str, list[Path]]:
    directories = {CLAUDE_CODE.source: args.claude_code or [], CODEX.source: args.codex or []}
    if not any(directories.values()):
        raise SystemExit("至少给出一个 --claude-code 或 --codex 目录")
    for roots in directories.values():
        for root in roots:
            if not root.is_dir():
                raise SystemExit(f"不是目录：{root}")
    return directories


def add_input_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--claude-code",
        type=Path,
        action="append",
        help="Claude Code 会话记录所在的目录，可以给多次",
    )
    parser.add_argument(
        "--codex", type=Path, action="append", help="Codex 会话记录所在的目录，可以给多次"
    )


def parse_moment(text: str) -> datetime:
    """窗口的一端：带时区的 ISO 8601 时间；会话记录的时间是绝对时间，不带时区的写法有歧义。"""
    moment = datetime.fromisoformat(text)
    if moment.tzinfo is None:
        raise argparse.ArgumentTypeError(f"时间要写明时区，例如 {text}+08:00")
    return moment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="把历史会话记录按时间导入试验实例的话题")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("count", help="不导入，列出每个会话的轮数与时间范围")
    add_input_arguments(p)

    p = commands.add_parser("run", help="逐轮导入试验实例并等待话题维护")
    p.add_argument("run_dir", type=Path, help="运行目录；没有试验实例时建立一个用于历史导入的")
    add_input_arguments(p)
    p.add_argument("--user", default=DEFAULT_USER, help="导入到这个用户的默认 Workspace")
    p.add_argument(
        "--ports",
        type=parse_ports,
        default=DEFAULT_PORTS,
        help="建立实例时的 后端,Qdrant HTTP,Qdrant gRPC",
    )
    p.add_argument(
        "--wait-seconds", type=float, default=DEFAULT_WAIT_SECONDS, help="每轮等待话题维护的上限"
    )
    p.add_argument("--limit", type=int, help="这次最多导入几轮")
    p.add_argument(
        "--since", type=parse_moment, help="只导入开始时间不早于它的轮次（ISO 8601，写明时区）"
    )
    p.add_argument(
        "--until", type=parse_moment, help="只导入开始时间早于它的轮次（ISO 8601，写明时区）"
    )
    p.add_argument(
        "--generate",
        action="store_true",
        help="建立开着生成的实例：导入结束后沉淀剩下的话题并写出最终的库",
    )
    p.add_argument(
        "--settle-mode",
        choices=["one_shot", "librarian"],
        help="建立实例时的结算方式，缺省取主配置",
    )
    p.add_argument("--generation-model", help="建立实例时的生成模型，缺省取主配置")
    p.add_argument("--language", choices=["zh", "en"], help="建立实例时的语言，缺省取主配置")

    p = commands.add_parser("view", help="把导入的结果写成网页")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--out", type=Path, help="输出的 html，缺省为运行目录下的 view.html")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "count":
            count(args)
        elif args.command == "run":
            run(args)
        else:
            view(args)
    except TrialInstanceError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
