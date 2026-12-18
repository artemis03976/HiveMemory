"""离线回放短期记忆：在导出的话题交互记录上，按生产的规则与写作者重新写出每个话题的进展记录。

回放只读已有数据，结果写到调用方给出的位置；不启动后端，不写话题日志，也不写任何记忆。模型取主配置
的 ``patchouli.llm``；什么时候写一条（停下多久、积了多少）、写作者的时限、材料中工具结果的上限与
提示词的语言都取主配置，与日常写进展记录相同；凭证与后端一样来自环境变量和 ``.env``。

子命令：

- ``topics``：从一个 Workspace 的 Artifact 目录导出按话题合并的交互记录（话题文件），每轮带块的
  写入时间；
- ``plan``：不调用模型，列出生产会在每个话题的哪些位置写进展记录、因为停下还是积量，以及每条覆盖的
  轮次的 token 估算，用来在调用模型之前估计规模；
- ``write``：按同样的规则调用生产的写作者写出每一条，可以换提示词、每个话题重复几次。每回放完一个
  话题就追加一行；输出已经存在时跳过写过的话题接着跑（代码与输入必须相同）。输出旁写
  ``<输出>.run.json``（代码版本、话题文件、模型、阈值与替换的提示词）与 ``<输出>.usage.jsonl``
  （每次模型调用的耗时与用量）；累计 token 到 ``--stop-tokens`` 时停下。

回放怎样对应生产（``plan`` 与 ``write`` 走同一段回放，``plan`` 只是不调用模型）：

- 每个话题单独回放，按写入时间逐轮接收。一轮刚写进话题时只看积量；与下一轮的间隔超过停下的阈值时，
  在停满阈值的时刻再看一次；最后一轮之后视为话题停下，这样写下的一条标出 ``after_last_turn``。是否
  该写由生产的判定规则决定；同一话题的各条按顺序写，第 k 条的输入含前 k−1 条。
- 写失败时与生产相同：这一段记下失败，有新的一轮之前不再写。
- 写作者读上一条覆盖到的位置之后的全部原文，与生产相同。话题文件中的折叠记录出自当时的配置与当时的
  摘要写法，回放不用它们。
- ``write`` 交给写作者的各轮按位置排成话题交互：交互标识取轮次标识，接收时间取块的写入时间；导出资料
  没有来源会话，记为固定的回放标记。已有的各条按覆盖的位置转成进展条目。
- 不模拟话题池、为写入或读当前话题确定话题时的重新计时与重启：话题按导出时的归属与各轮写入时间回放。
  解码不了旧轮次的话题（``skipped_turns`` 不为 0）交互记录不完整，不回放。

话题文件每行一个话题：``topic_id``、``topic_title``、``topic_summary``、``snapshots``（合并了几份
交互快照）、``skipped_turns``、``folds``（每次折叠的 ``folded_block_ids``、``summary`` 与
``folded_at``）与按写入时间排列的 ``turns``；每轮有 ``block_id``、``turn_id``、``created_at``
（块的写入时间，Unix 秒）、``outcome``、``agent_id`` 与 ``events``。

``plan`` 与 ``write`` 的输出每行一个话题，``entries`` 中每条写明覆盖的轮次（``first_turn`` 到
``last_turn``，话题中从 1 数起）、原因、写下的时刻 ``at``（Unix 秒）与覆盖轮次的 token 估算；
``write`` 另有正文 ``text`` 与指回原文的 ``from_turn_id``、``to_turn_id``、``to_event_seq``，失败的
一条 ``text`` 为 null 并带错误类名。

替换提示词：``--prompts`` 给出一个目录，其中 ``system_prompt.txt``、``user_prompt.txt`` 与
``previous_record_empty.txt`` 有哪个就替换哪个，其余沿用代码中当前语言的版本；``user_prompt`` 的
占位必须正好是 ``{previous_record}`` 与 ``{interactions}``。
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import contextlib
import json
import math
import string
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from hivememory.config.app import load_app_config
from hivememory.config.patchouli import GenerationTranscriptConfig, LLMSummaryWriterConfig
from hivememory.core.errors.model import ModelProviderError
from hivememory.core.models import (
    ActorIdentity,
    Interaction,
    LogicalBlock,
    ProgressEntry,
    TopicInteraction,
    TopicProgressEntry,
    TurnEvent,
    TurnRecord,
    WorkspaceIdentity,
    validate_turn_events,
)
from hivememory.engines.perception import topic_writer as topic_writer_module
from hivememory.engines.perception.material import render_turn_text
from hivememory.engines.perception.models import advance_reason
from hivememory.engines.perception.topic_writer import TopicWriter
from hivememory.i18n import get_progress_record_prompt_text, set_language
from hivememory.infrastructure.llm.base import (
    BaseLLMService,
    LLMCompletion,
    LLMRequestParams,
    LLMStreamChunk,
)
from hivememory.utils.json_parser import JSONParseError
from hivememory.utils.token_estimator import estimate_tokens
from hivememory_lab.common import (
    append_jsonl,
    code_version,
    gather_limited,
    read_jsonl,
    sha256_hex,
    write_jsonl,
)
from hivememory_lab.legacy.topic_log import (
    TopicCreatedRecord,
    TopicInteractionRecord,
    TopicProgressEntryRecord,
    apply_interaction,
    apply_progress_entry,
    topic_from_created,
)
from hivememory_lab.models import resolve_model

PROMPT_KEYS = ("system_prompt", "user_prompt", "previous_record_empty")
USER_PROMPT_FIELDS = {"previous_record", "interactions"}

# 写作者的预期失败：超时、提供商失败与不合格的输出（含输出不合模型时的校验错误）；其余异常是程序
# 错误，照常抛出。
WRITE_FAILURES = (TimeoutError, ModelProviderError, JSONParseError, ValueError)

# 写出一条进展记录的正文：参数是已有的进展记录、这一条覆盖的轮次与其中第一轮的轮次号。
WriteEntry = Callable[[Sequence[TopicProgressEntry], Sequence[LogicalBlock], int], Awaitable[str]]

# 回放构造的话题都放在这个 Workspace 下；归属只用来构造话题的读取值，不影响材料与判定。
REPLAY_WORKSPACE = WorkspaceIdentity(
    owner_user_id="replay", workspace_key="replay", workspace_id="replay"
)
# 导出资料没有来源会话，回放构造的交互都记为这个会话。
REPLAY_SESSION_ID = "replay"


class StopLineReachedError(RuntimeError):
    """累计用量到了停止线：不再发出新的模型调用。"""


class MeteredLLM(BaseLLMService):
    """把每次模型调用的耗时与用量追加到用量文件，累计 token 到了停止线就不再调用。

    用量取提供商报告的数字：输入、其中缓存命中的部分与总数；提供商没有报告时这一次只记耗时，不计入
    累计。停止线只按 token 判断，金额以账单为准，不在这里换算。打开时读回用量文件中已有的记录，续跑时
    停止线照样有效。检查在发出调用之前，所以停下时最多再多出正在进行的那几次。
    """

    def __init__(self, inner: BaseLLMService, usage_path: Path, *, stop_tokens: int) -> None:
        self._inner = inner
        self._usage_path = usage_path
        self._stop_tokens = stop_tokens
        existing = read_jsonl(usage_path) if usage_path.exists() else []
        self._spent = sum(row.get("total_tokens") or 0 for row in existing)

    @property
    def spent(self) -> int:
        return self._spent

    async def _complete(
        self, messages: list[dict[str, Any]], params: LLMRequestParams
    ) -> LLMCompletion:
        if self._spent >= self._stop_tokens:
            raise StopLineReachedError(f"累计 {self._spent} token，到了停止线 {self._stop_tokens}")
        row: dict[str, Any] = {"at": datetime.now(UTC).isoformat(), "model": params.model}
        started = time.monotonic()
        try:
            completion = await self._inner.complete(messages, params)
        except ModelProviderError as error:
            row.update(duration_ms=round((time.monotonic() - started) * 1000))
            row.update(error=type(error).__name__)
            append_jsonl(self._usage_path, row)
            raise
        row["duration_ms"] = round((time.monotonic() - started) * 1000)
        usage = completion.usage
        if usage is not None:
            row.update(
                prompt_tokens=usage.prompt_tokens,
                cached_prompt_tokens=usage.cached_prompt_tokens,
                total_tokens=usage.total_tokens,
            )
            self._spent += usage.total_tokens
        append_jsonl(self._usage_path, row)
        return completion

    def _stream(
        self, messages: list[dict[str, Any]], params: LLMRequestParams
    ) -> AsyncGenerator[LLMStreamChunk, None]:
        raise NotImplementedError("回放只用完整调用")


def write_run_record(out: Path, fields: dict[str, Any]) -> None:
    """在输出旁写下这次运行的记录 ``<输出>.run.json``：代码版本与调用方给出的输入。

    输出已经存在时这次是续跑，记录也必须已经存在并且除开始时间外完全相同：续跑只接在同样的代码与输入
    上，否则拒绝运行，免得一份输出混着两次不同运行的结果。
    """
    record = json.loads(json.dumps({"code": code_version(), **fields}, ensure_ascii=False))
    path = out.with_suffix(".run.json")
    if out.exists():
        stored = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        if stored is not None:
            stored.pop("started_at", None)
        if stored != record:
            raise SystemExit(
                f"{out} 已有结果，但这次的代码或输入与 {path.name} 不同；换一个输出，或删掉旧的输出重跑"
            )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    record["started_at"] = datetime.now(UTC).isoformat()
    path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- topics


def topics(artifacts: Path, out: Path) -> None:
    """按话题合并交互快照，导出每个话题的完整交互记录，每行一个话题。

    话题的每个记忆生成任务（沉淀、主动写入）在生成之前都保存一份交互快照，各份覆盖的轮次不同、
    互相重叠，这里按块标识合并，轮次按块的写入时间排序。标题与摘要取最后一份快照；折叠只追加，折叠记录取折叠最多的
    一份。解码不了的轮次（迁移前的旧记录）只计入 ``skipped_turns``，需要完整记录的试验据此
    排除这个话题。
    """
    snapshots: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for path in artifacts.rglob("*.json"):
        if path.name.startswith("."):
            continue  # 存储自己的索引文件
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("artifact_type") == "interaction":
            snapshots[record["topic_id"]].append(record)

    rows = []
    for topic_id, records in snapshots.items():
        records.sort(key=lambda record: record["captured_at"])
        turns: dict[str, dict[str, Any]] = {}
        skipped: set[str] = set()
        for record in records:
            for turn in record["turns"]:
                block_id = turn["block_id"]
                if block_id in turns or block_id in skipped:
                    continue
                try:
                    events = [TurnEvent.model_validate(event) for event in turn["turn_events"]]
                    validate_turn_events(events)
                except (ValidationError, ValueError):
                    skipped.add(block_id)
                    continue
                turns[block_id] = {
                    "block_id": block_id,
                    "turn_id": turn["turn_id"],
                    "created_at": float(turn["created_at"]),
                    "outcome": turn["outcome"],
                    "agent_id": turn["actor_identity"]["agent_id"],
                    "events": [event.model_dump(mode="json") for event in events],
                }
        latest = records[-1]
        rows.append(
            {
                "topic_id": topic_id,
                "topic_title": latest["topic_title"],
                "topic_summary": latest["topic_summary"],
                "snapshots": len(records),
                "skipped_turns": len(skipped),
                "folds": max((record.get("folds") or [] for record in records), key=len),
                "turns": sorted(turns.values(), key=lambda turn: turn["created_at"]),
            }
        )
    rows.sort(key=lambda row: row["turns"][0]["created_at"] if row["turns"] else 0.0)
    write_jsonl(out, rows)
    kept = sum(len(row["turns"]) for row in rows)
    skipped_total = sum(row["skipped_turns"] for row in rows)
    print(f"topics={len(rows)} turns={kept} skipped_turns={skipped_total}")


# ---------------------------------------------------------------- replay


def complete_topics(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """可以回放的话题与因交互记录不完整而跳过的话题数；没有轮次的话题不计入两者。"""
    complete = [row for row in rows if row["turns"] and row["skipped_turns"] == 0]
    incomplete = sum(1 for row in rows if row["turns"] and row["skipped_turns"] > 0)
    return complete, incomplete


def topic_blocks(
    row: dict[str, Any], transcript_config: GenerationTranscriptConfig
) -> list[LogicalBlock]:
    """话题文件中一个话题的各轮，按写入时间排列。

    token 与感知引擎建块时的估算相同：渲染生成实际看到的整轮材料再估算。块与轮次沿用导出时的标识，
    写下的进展记录因此能指回原来的轮次。
    """
    blocks = []
    for turn in row["turns"]:
        record = TurnRecord(
            turn_id=turn["turn_id"],
            outcome=turn["outcome"],
            identity=ActorIdentity(user_id="replay", agent_id=turn["agent_id"]),
            turn_events=tuple(TurnEvent.model_validate(event) for event in turn["events"]),
        )
        blocks.append(
            LogicalBlock(
                block_id=turn["block_id"],
                turn=record,
                created_at=turn["created_at"],
                total_tokens=estimate_tokens(
                    render_turn_text(record.turn_events, transcript_config)
                ),
            )
        )
    return blocks


async def replay_topic(
    row: dict[str, Any],
    blocks: Sequence[LogicalBlock],
    write: WriteEntry,
    *,
    after_seconds: float,
    after_tokens: int,
) -> list[dict[str, Any]]:
    """按写入时间逐轮回放一个话题，返回写下的各条（含失败的）。"""
    topic = topic_from_created(
        row["topic_id"],
        TopicCreatedRecord(
            at=blocks[0].created_at,
            workspace_identity=REPLAY_WORKSPACE,
            topic_title=row["topic_title"],
            topic_summary=row["topic_summary"],
        ),
    )
    entries: list[dict[str, Any]] = []
    failed_until = 0

    async def advance(idle_seconds: float, at: float, after_last_turn: bool) -> None:
        nonlocal topic, failed_until
        if failed_until >= topic.interaction_count:
            return
        # 判定直接调用生产的规则，规则只有一份：上一条之后有交互，并且停下够久或积够了量。
        reason = advance_reason(
            topic,
            topic.recorded_until,
            idle_seconds,
            after_seconds=after_seconds,
            after_tokens=after_tokens,
        )
        if reason is None:
            return
        start = topic.recorded_until
        covered = topic.interactions[start:]
        entry: dict[str, Any] = {
            "first_turn": start + 1,
            "last_turn": topic.interaction_count,
            "reason": reason.value,
            "after_last_turn": after_last_turn,
            "at": at,
            "covered_tokens": sum(block.total_tokens for block in covered),
        }
        try:
            text = await write(topic.progress_record, covered, start + 1)
        except WRITE_FAILURES as error:
            failed_until = topic.interaction_count
            entries.append({**entry, "text": None, "error": type(error).__name__})
            return
        last = covered[-1].turn
        topic = apply_progress_entry(
            topic,
            TopicProgressEntryRecord(
                at=at,
                text=text,
                from_turn_id=covered[0].turn.turn_id,
                to_turn_id=last.turn_id,
                to_event_seq=last.turn_events[-1].sequence,
                covered_until=topic.interaction_count,
            ),
        )
        entries.append(
            {
                **entry,
                "text": text,
                "from_turn_id": covered[0].turn.turn_id,
                "to_turn_id": last.turn_id,
                "to_event_seq": last.turn_events[-1].sequence,
            }
        )

    for index, block in enumerate(blocks):
        topic = apply_interaction(topic, TopicInteractionRecord(at=block.created_at, block=block))
        # 一轮刚写进话题时还没有停顿，只有积量可能满足。
        await advance(0.0, block.created_at, after_last_turn=False)
        is_last = index + 1 == len(blocks)
        gap = math.inf if is_last else blocks[index + 1].created_at - block.created_at
        if gap > after_seconds:
            await advance(gap, block.created_at + after_seconds, after_last_turn=is_last)
    return entries


def replay_entries(topic_id: str, record: Sequence[TopicProgressEntry]) -> list[ProgressEntry]:
    """回放中已有的各条转成进展条目：编号从 1 起，每条从上一条覆盖到的位置之后开始。"""
    entries = []
    recorded_until = 0
    for number, entry in enumerate(record, start=1):
        entries.append(
            ProgressEntry(
                topic_id=topic_id,
                entry_number=number,
                text=entry.text,
                written_at=entry.written_at,
                first_position=recorded_until + 1,
                last_position=entry.covered_until,
                from_interaction_id=entry.from_turn_id,
                to_interaction_id=entry.to_turn_id,
                to_event_seq=entry.to_event_seq,
            )
        )
        recorded_until = entry.covered_until
    return entries


def replay_interactions(
    topic_id: str, blocks: Sequence[LogicalBlock], first_position: int
) -> list[TopicInteraction]:
    """一段轮次按位置排成话题交互；交互标识取轮次标识，接收时间取块的写入时间。"""
    return [
        TopicInteraction(
            topic_id=topic_id,
            position=position,
            received_at=block.created_at,
            interaction=Interaction(
                interaction_id=block.turn.turn_id,
                session_id=REPLAY_SESSION_ID,
                identity=block.turn.identity,
                outcome=block.turn.outcome,
                turn_events=block.turn.turn_events,
            ),
        )
        for position, block in enumerate(blocks, start=first_position)
    ]


def topic_row(row: dict[str, Any], blocks: Sequence[LogicalBlock]) -> dict[str, Any]:
    """一个话题的输出行中不随这次回放变化的部分。"""
    return {
        "topic_id": row["topic_id"],
        "topic_title": row["topic_title"],
        "turns": len(blocks),
        "total_tokens": sum(block.total_tokens for block in blocks),
    }


# ---------------------------------------------------------------- plan


async def plan(args: argparse.Namespace) -> None:
    """不调用模型地回放，每条进展记录只记位置、原因、时刻与覆盖轮次的 token 估算。"""
    config = load_app_config()
    perception = config.patchouli.perception
    rows, incomplete = complete_topics(read_jsonl(args.topics))
    rows = rows[: args.limit or None]

    async def placeholder(
        previous: Sequence[TopicProgressEntry], blocks: Sequence[LogicalBlock], first_turn: int
    ) -> str:
        return "(plan)"

    results = []
    for row in rows:
        blocks = topic_blocks(row, config.patchouli.generation.transcript)
        entries = await replay_topic(
            row,
            blocks,
            placeholder,
            after_seconds=perception.progress_record_after_seconds,
            after_tokens=perception.progress_record_after_tokens,
        )
        results.append(
            {
                **topic_row(row, blocks),
                "entries": [
                    {key: value for key, value in entry.items() if key != "text"}
                    for entry in entries
                ],
            }
        )
    write_jsonl(args.out, results)
    entries = [entry for result in results for entry in result["entries"]]
    reasons = collections.Counter(entry["reason"] for entry in entries)
    print(
        f"topics={len(results)} incomplete_skipped={incomplete} entries={len(entries)} "
        f"by_reason={dict(reasons)} after_last_turn={sum(e['after_last_turn'] for e in entries)} "
        f"covered_tokens={sum(e['covered_tokens'] for e in entries)}"
    )


# ---------------------------------------------------------------- write


def load_prompt_overrides(directory: Path) -> dict[str, str]:
    """读出目录中的替换稿；没有任何一份、或 ``user_prompt`` 的占位不对时拒绝运行。"""
    overrides = {
        key: (directory / f"{key}.txt").read_text(encoding="utf-8")
        for key in PROMPT_KEYS
        if (directory / f"{key}.txt").exists()
    }
    if not overrides:
        raise SystemExit(f"{directory} 中没有可替换的提示词：{', '.join(PROMPT_KEYS)}")
    if "user_prompt" in overrides:
        fields = {
            name for _, name, _, _ in string.Formatter().parse(overrides["user_prompt"]) if name
        }
        if fields != USER_PROMPT_FIELDS:
            raise SystemExit(
                f"user_prompt 的占位应为 {sorted(USER_PROMPT_FIELDS)}，实际是 {sorted(fields)}"
            )
    return overrides


@contextlib.contextmanager
def prompts_replaced(overrides: dict[str, str]) -> Iterator[None]:
    """运行期间让写作者先读替换稿，其余提示词照旧。

    写作者每次调用都按键读取提示词；一次运行只有一套替换稿，所以并发的各次调用读到的相同。
    """

    def read(key: str, language: Any = None) -> str:
        return (
            overrides[key] if key in overrides else get_progress_record_prompt_text(key, language)
        )

    setattr(topic_writer_module, "get_progress_record_prompt_text", read)
    try:
        yield
    finally:
        setattr(
            topic_writer_module,
            "get_progress_record_prompt_text",
            get_progress_record_prompt_text,
        )


def touches_window(row: dict[str, Any], first: str | None, last: str | None) -> bool:
    """话题是否有一轮的写入日期（本机时区）落在 ``first`` 到 ``last`` 之间；没给窗口时都算。"""
    if first is None and last is None:
        return True
    dates = {datetime.fromtimestamp(turn["created_at"]).date().isoformat() for turn in row["turns"]}
    return any((first or "") <= date <= (last or "9999-99-99") for date in dates)


async def write(args: argparse.Namespace) -> None:
    """每个话题回放 ``repeats`` 次，一次一行；运行之前先写出这次运行的记录。

    给出窗口时只回放在窗口里收到过交互的话题，每个话题仍从它的第一轮回放起：窗口开始时的进展记录
    取决于此前的全部交互。
    """
    config = load_app_config()
    if config.patchouli.llm is None:
        raise SystemExit("主配置没有 patchouli.llm，写进展记录需要模型")
    summary_writer = config.patchouli.perception.engine.summary_writer
    if not isinstance(summary_writer, LLMSummaryWriterConfig):
        raise SystemExit("主配置的 summary_writer 不是 llm：这时生产不写进展记录")
    perception = config.patchouli.perception
    transcript_config = config.patchouli.generation.transcript
    set_language(config.i18n.language)
    overrides = load_prompt_overrides(args.prompts) if args.prompts else {}
    rows, incomplete = complete_topics(read_jsonl(args.topics))
    rows = [row for row in rows if touches_window(row, args.first, args.last)]
    rows = rows[: args.limit or None]
    llm, params = resolve_model(config.patchouli.llm)
    metered = MeteredLLM(llm, args.out.with_suffix(".usage.jsonl"), stop_tokens=args.stop_tokens)
    writer = TopicWriter(
        metered,
        params,
        timeout_seconds=summary_writer.summary_timeout_seconds,
        transcript_config=transcript_config,
    )
    write_run_record(
        args.out,
        {
            "command": "write",
            "topics_file": {
                "path": str(args.topics),
                "sha256": sha256_hex(args.topics.read_bytes()),
            },
            "window": [args.first, args.last],
            "timezone": datetime.now().astimezone().strftime("%z"),
            "topics": [row["topic_id"] for row in rows],
            "repeats": args.repeats,
            "model": params.model,
            "language": config.i18n.language.value,
            "progress_record_after_seconds": perception.progress_record_after_seconds,
            "progress_record_after_tokens": perception.progress_record_after_tokens,
            "summary_timeout_seconds": summary_writer.summary_timeout_seconds,
            "prompt_overrides": {
                key: sha256_hex(text.encode("utf-8"))[:16] for key, text in overrides.items()
            },
        },
    )
    done = (
        {(row["topic_id"], row["run"]) for row in read_jsonl(args.out)}
        if args.out.exists()
        else set()
    )

    def job(row: dict[str, Any], run: int) -> Callable[[], Awaitable[None]]:
        topic_id = row["topic_id"]

        async def write_entry(
            previous: Sequence[TopicProgressEntry], blocks: Sequence[LogicalBlock], first_turn: int
        ) -> str:
            return await writer.write_progress_entry(
                replay_entries(topic_id, previous),
                replay_interactions(topic_id, blocks, first_turn),
            )

        async def go() -> None:
            blocks = topic_blocks(row, transcript_config)
            entries = await replay_topic(
                row,
                blocks,
                write_entry,
                after_seconds=perception.progress_record_after_seconds,
                after_tokens=perception.progress_record_after_tokens,
            )
            append_jsonl(
                args.out,
                {
                    **topic_row(row, blocks),
                    "run": run,
                    "entries": entries,
                },
            )

        return go

    jobs = [
        job(row, run)
        for row in rows
        for run in range(args.repeats)
        if (row["topic_id"], run) not in done
    ]
    try:
        with prompts_replaced(overrides):
            await gather_limited(jobs, args.concurrency)
    except StopLineReachedError as error:
        raise SystemExit(
            f"{error}；已写出的话题保留，调高 --stop-tokens 后用同一个输出续跑"
        ) from error
    results = read_jsonl(args.out)
    entries = [entry for result in results for entry in result["entries"]]
    failed = sum(entry["text"] is None for entry in entries)
    print(
        f"topics={len(rows)} incomplete_skipped={incomplete} runs={len(results)} "
        f"entries={len(entries)} failed={failed} spent_tokens={metered.spent}"
    )


# ---------------------------------------------------------------- cli


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="在已有数据上离线回放短期记忆的进展记录")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("topics", help="从交互快照导出按话题合并的交互记录")
    p.add_argument("artifacts", type=Path, help="一个 Workspace 的 Artifact 目录，只读")
    p.add_argument("out", type=Path, help="输出的话题 jsonl")

    p = commands.add_parser("plan", help="不调用模型，列出会写进展记录的位置与原因")
    p.add_argument("topics", type=Path, help="topics 导出的话题 jsonl")
    p.add_argument("out", type=Path, help="输出的 jsonl")
    p.add_argument("--limit", type=int, default=0, help="只取前几个话题，0 为全部")

    p = commands.add_parser("write", help="按生产的规则与写作者写出进展记录")
    p.add_argument("topics", type=Path, help="topics 导出的话题 jsonl")
    p.add_argument(
        "out", type=Path, help="输出的 jsonl；运行记录与用量写在同名的 .run.json 与 .usage.jsonl"
    )
    p.add_argument("--stop-tokens", type=int, required=True, help="累计用量到这么多 token 时停下")
    p.add_argument(
        "--from", dest="first", help="只回放这一天（本机时区，YYYY-MM-DD）起收到过交互的话题"
    )
    p.add_argument("--to", dest="last", help="只回放到这一天为止收到过交互的话题")
    p.add_argument("--prompts", type=Path, help="替换提示词的目录；不给时用代码中的提示词")
    p.add_argument("--repeats", type=int, default=1, help="每个话题回放几次")
    p.add_argument("--limit", type=int, default=0, help="只取前几个话题，0 为全部")
    p.add_argument("--concurrency", type=int, default=4, help="同时回放几个话题")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "topics":
        topics(args.artifacts, args.out)
    elif args.command == "plan":
        asyncio.run(plan(args))
    else:
        asyncio.run(write(args))


if __name__ == "__main__":
    main()
