"""话题原文的导入与回查：把一份已有归属的样本导入实验目录的话题库，之后按来源话题与轮次读回。

- ``import``：整份转换样本，确认有可用的交互后登记导入，再只装话题库、按交付顺序逐轮交给
  ``TOPIC_RECEIVE``。每轮交付之前把实验时钟设为这一轮的接收时刻，同一来源话题第一轮新开话题，之后
  写进首次回执中的实际话题。每收到一个回执输出一行，全部成功后才把对应与最大接收时刻写进清单，
  冻结输入。中途退出后用同一份输入重新导入即可，从头重交，已经写成的轮次返回首次的回执。
- ``read``：按清单把来源话题换成实际话题，经 ``TOPIC_GET_INTERACTIONS`` 读出话题内首末（都包含）
  之间的整轮；不给 ``--last`` 时读到这个话题此刻的末位。

这条路径从公开 API 完成身份核对之后的业务入口开始：归属取自清单，交互中的参与者只是原文的一部分，
不构造工作 actor，也不验证宿主的授权。

输出每行一个 JSON 对象。失败时在 stderr 写明原因并以非零状态退出；原因不含交互正文。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, NoReturn

from hivememory.components.bus.async_bus import AsyncSystemBus
from hivememory.core.constants import NEW_TOPIC
from hivememory.core.errors import DomainError
from hivememory.core.models import WorkspaceIdentity
from hivememory.patchouli.contracts.interaction_submission import InteractionReceipt
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes as R
from hivememory_lab.replay.experiment import (
    Experiment,
    ExperimentError,
    ImportedTopics,
    ReplayClock,
    file_sha256,
    running,
)
from hivememory_lab.replay.sample import SampleError, SampleTurn, convert_sample

Emit = Callable[[dict[str, Any]], None]
# 每收到一个回执调用一次：来源话题与这一轮的回执。
ReportReceipt = Callable[[str, InteractionReceipt], None]


def emit_line(row: dict[str, Any]) -> None:
    print(json.dumps(row, ensure_ascii=False), flush=True)


async def import_turns(
    bus: AsyncSystemBus,
    owner: WorkspaceIdentity,
    clock: ReplayClock,
    turns: Iterable[SampleTurn],
    report: ReportReceipt,
) -> tuple[dict[str, str], float]:
    """按顺序逐轮交付，返回来源话题到实际话题的对应与各轮回执中最大的接收时刻。

    对应只凭回执建立，不作追加前查询或写后回读。回执与样本的分组矛盾时停止：两个来源话题落进同一个
    实际话题，或同一来源话题的后续一轮落在别处，都不给既有交互重新分配归属。
    """
    ids: dict[str, str] = {}
    latest: float | None = None
    for turn in turns:
        clock.current = turn.received_at
        key = turn.source_topic_id
        receipt = await bus.request(
            R.TOPIC_RECEIVE,
            belong_to=owner,
            requested_topic_id=ids.get(key, NEW_TOPIC),
            interaction=turn.interaction,
        )
        if key not in ids:
            if receipt.topic_id in ids.values():
                raise ValueError(
                    f"source topics overlap: topic={key} interaction={receipt.interaction_id}"
                )
            ids[key] = receipt.topic_id
        elif ids[key] != receipt.topic_id:
            raise ValueError(
                f"source topic split: topic={key} interaction={receipt.interaction_id}"
            )
        at = receipt.received_at
        latest = at if latest is None else max(latest, at)
        report(key, receipt)
    if latest is None:
        raise ValueError("no turns to deliver")
    return ids, latest


async def import_sample(root: Path, source: Path, emit: Emit = emit_line) -> ImportedTopics:
    """把样本导入实验目录；先整份转换，确认可用之后才登记导入。"""
    experiment = Experiment(root)
    content = source.read_bytes()
    sample = convert_sample(content)
    manifest = experiment.begin_import(source.name, file_sha256(content))
    emit(
        {
            "source": source.name,
            "topics": sample.topics,
            "turns": len(sample.turns),
            "skipped_empty_topics": sample.empty_topics,
            "skipped_incomplete_topics": sample.incomplete_topics,
        }
    )

    def report(source_topic_id: str, receipt: InteractionReceipt) -> None:
        emit(
            {
                "source_topic_id": source_topic_id,
                "interaction_id": receipt.interaction_id,
                "topic_id": receipt.topic_id,
                "position": receipt.position,
                "received_at": receipt.received_at,
                "appended": receipt.appended,
            }
        )

    clock = ReplayClock()
    async with running(experiment.topics_config(), clock=clock) as bus:
        ids, latest = await import_turns(bus, manifest.owner, clock, sample.turns, report)
    imported = ImportedTopics(topic_ids=ids, latest_received_at=latest)
    experiment.write_manifest(manifest.model_copy(update={"imported": imported}))
    emit({"imported": True, "topics": len(ids), "latest_received_at": latest})
    return imported


async def read_turns(
    root: Path,
    source_topic_id: str,
    first: int = 1,
    last: int | None = None,
    emit: Emit = emit_line,
) -> None:
    """按来源话题读回一段整轮，每轮输出一行话题内的记录。"""
    experiment = Experiment(root)
    manifest = experiment.read_manifest()
    topic_id = manifest.imported_topics().topic_ids.get(source_topic_id)
    if topic_id is None:
        raise ExperimentError(f"source topic not in manifest: {source_topic_id}")
    experiment.require_topics()
    owner = manifest.owner
    async with running(experiment.topics_config()) as bus:
        if last is None:
            positions = await bus.request(R.TOPIC_GET_TIMELINE_POSITIONS, belong_to=owner)
            if topic_id not in positions:
                raise ExperimentError(f"topic missing from the library: {source_topic_id}")
            end = positions[topic_id]
            if end is None:
                raise ExperimentError(f"topic disabled by the library: {source_topic_id}")
            last = end
        rows = await bus.request(
            R.TOPIC_GET_INTERACTIONS,
            belong_to=owner,
            topic_id=topic_id,
            first_position=first,
            last_position=last,
        )
    for row in rows:
        emit({"source_topic_id": source_topic_id, **row.model_dump(mode="json")})


def _reason(exc: BaseException) -> str:
    """失败的原因，不含原文：领域错误写错误码与 ``details``，其余写异常的说明。"""
    if isinstance(exc, DomainError):
        return f"{exc.code} {json.dumps(exc.details, ensure_ascii=False)}"
    return str(exc)


def _fail(message: str) -> NoReturn:
    print(message, file=sys.stderr, flush=True)
    raise SystemExit(1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="把话题原文导入实验目录，按来源话题与轮次读回")
    commands = parser.add_subparsers(dest="command", required=True)
    directory = argparse.ArgumentParser(add_help=False)
    directory.add_argument(
        "--dir", dest="root", type=Path, required=True, help="实验目录，一份数据集一个"
    )

    p = commands.add_parser("import", parents=[directory], help="导入一份样本，完成后冻结")
    p.add_argument("--source", type=Path, required=True, help="原型导出的 topics.jsonl")

    p = commands.add_parser("read", parents=[directory], help="按来源话题读回一段整轮")
    p.add_argument("--topic", required=True, help="样本中的来源话题标识")
    p.add_argument("--first", type=int, default=1, help="首轮，从 1 起，默认第 1 轮")
    p.add_argument("--last", type=int, help="末轮（包含），默认到话题此刻的末位")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "import":
            asyncio.run(import_sample(args.root, args.source))
        else:
            asyncio.run(read_turns(args.root, args.topic, args.first, args.last))
    except (DomainError, ExperimentError, SampleError, ValueError, OSError) as exc:
        _fail(_reason(exc))


if __name__ == "__main__":
    main()
