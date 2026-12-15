"""离线回查话题时间线：在隔离目录中建立话题，按给定归属回放已经封口的交互，重启或重建索引后按原范围读回。

每次运行显式给出回放目录（``--dir``）、所有者（``--owner``）与 Workspace（``--workspace``），不读取日常实例
的存储配置，不启动后端，也不调用模型。工具只把维护者提供的材料交给 ``TopicStore`` 并展示结果，不直接
写原始记录或索引；交互中的参与者身份只是材料，不用来切换目标 Workspace 或授予权限。同一目录同一时间
只能由一次运行打开，已被占用时报忙。

子命令：

- ``create``：以稳定的话题标识与初始请求（``--request``）建立话题。只在首次建库时加 ``--init``，要求目录
  尚不存在；首条记录可能已经写成时去掉 ``--init``，以同一标识核对。
- ``list``、``show``：列出全部话题或查看一个话题，带轮数与末轮的首次接收时间。
- ``update``：给出上次看到的标题与摘要（``--seen-title``、``--seen-summary``）和新的一组值（``--title``、
  ``--summary``），输出更新后的话题；上次看到的值已经过期时报告冲突。
- ``replay``：输入文件每行只含 ``topic_id`` 与 ``interaction``（一轮封口交互的 JSON），不能指定位置或
  接收时间。按文件顺序逐轮交付，每确认一轮输出一行：行号、交互标识、实际话题、位置与首次接收时间。
- ``lookup``：按交互标识输出它所在的话题、位置与首次接收时间，不输出正文；没有收下时报告未找到。
- ``read``：输出话题中首末位置（``--first``、``--last``，可以省略）之间的完整记录，包括交互正文。
- ``rebuild``：从原始记录重建索引，输出话题数、交互数与已索引的字节数。

输出每行一个 JSON 对象。失败时在 stderr 写明原因并以非零状态退出；回放在出错的一行停止，报告行号、
能取得的标识与原因，此前已经确认的轮次保留。诊断信息不含交互正文与附件令牌。修正输入后从头重交即可：
已经收下的轮次按原标识核对，不另设回放进度。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, NoReturn

from pydantic import ValidationError

from hivememory.core.errors import DomainError
from hivememory.core.models import Interaction, Topic, TopicInteraction, WorkspaceIdentity
from hivememory.memory_library.topics import TopicOverview, TopicStore

# 回放输入的一行恰好含这两个键：归属由维护者给定，位置与接收时间由时间线确定。
REPLAY_LINE_KEYS = {"topic_id", "interaction"}


def _emit(row: dict[str, Any]) -> None:
    print(json.dumps(row, ensure_ascii=False), flush=True)


def _fail(message: str) -> NoReturn:
    print(message, file=sys.stderr, flush=True)
    raise SystemExit(1)


def _reason(exc: Exception) -> str:
    """失败的原因，不含输入的原文：校验错误只写字段路径与规则，领域错误写错误码与 ``details``；
    其余（参数与范围错误、读不到输入文件）写异常的说明。"""
    if isinstance(exc, ValidationError):
        return "; ".join(
            f"{'.'.join(str(part) for part in error['loc']) or 'input'}: {error['msg']}"
            for error in exc.errors(include_input=False, include_url=False)
        )
    if isinstance(exc, DomainError):
        return f"{exc.code} {json.dumps(exc.details, ensure_ascii=False)}"
    return str(exc)


def _topic_row(topic: Topic) -> dict[str, Any]:
    return topic.model_dump(mode="json", exclude={"workspace_identity"})


def _overview_row(overview: TopicOverview) -> dict[str, Any]:
    return {
        **_topic_row(overview.topic),
        "interaction_count": overview.interaction_count,
        "last_received_at": overview.last_received_at,
    }


def _placement_row(placed: TopicInteraction) -> dict[str, Any]:
    return {
        "interaction_id": placed.interaction.interaction_id,
        "topic_id": placed.topic_id,
        "position": placed.position,
        "received_at": placed.received_at,
    }


def create(store: TopicStore, args: argparse.Namespace) -> None:
    _emit(_topic_row(store.create_topic(args.topic_id, args.request)))


def list_topics(store: TopicStore, args: argparse.Namespace) -> None:
    for overview in store.list_topics():
        _emit(_overview_row(overview))


def show(store: TopicStore, args: argparse.Namespace) -> None:
    overview = store.get_topic(args.topic_id)
    if overview is None:
        _fail(f"topic not found: topic_id={args.topic_id}")
    _emit(_overview_row(overview))


def update(store: TopicStore, args: argparse.Namespace) -> None:
    topic = store.update_metadata(
        args.topic_id,
        seen_title=args.seen_title,
        seen_summary=args.seen_summary,
        topic_title=args.title,
        topic_summary=args.summary,
    )
    _emit(_topic_row(topic))


def replay(store: TopicStore, args: argparse.Namespace) -> None:
    """逐行交付，每确认一轮输出一行；出错的一行停止，报告行号、能取得的标识与原因。"""
    with args.input.open("rb") as file:
        for number, raw in enumerate(file, start=1):
            ids: dict[str, str] = {}
            try:
                body = json.loads(raw)
                ids = _line_ids(body)
                if not isinstance(body, dict) or set(body) != REPLAY_LINE_KEYS:
                    raise ValueError("each line holds exactly topic_id and interaction")
                if not isinstance(body["topic_id"], str):
                    raise ValueError("topic_id must be a string")
                placed = store.append(
                    body["topic_id"], Interaction.model_validate(body["interaction"])
                )
            except (DomainError, ValueError) as exc:
                labels = "".join(f" {key}={value}" for key, value in ids.items())
                _fail(f"line {number}{labels}: {_reason(exc)}")
            _emit({"line": number, **_placement_row(placed)})


def _line_ids(body: Any) -> dict[str, str]:
    """一行输入中能取得的话题与交互标识，用于报告出错的一行。"""
    ids: dict[str, str] = {}
    if not isinstance(body, dict):
        return ids
    if isinstance(body.get("topic_id"), str):
        ids["topic_id"] = body["topic_id"]
    interaction = body.get("interaction")
    if isinstance(interaction, dict) and isinstance(interaction.get("interaction_id"), str):
        ids["interaction_id"] = interaction["interaction_id"]
    return ids


def lookup(store: TopicStore, args: argparse.Namespace) -> None:
    placed = store.lookup(args.interaction_id)
    if placed is None:
        _fail(f"interaction not found: interaction_id={args.interaction_id}")
    _emit(_placement_row(placed))


def read(store: TopicStore, args: argparse.Namespace) -> None:
    for placed in store.read(args.topic_id, args.first, args.last):
        _emit(placed.model_dump(mode="json"))


def rebuild(store: TopicStore, args: argparse.Namespace) -> None:
    overviews = store.list_topics()
    _emit(
        {
            "topics": len(overviews),
            "interactions": sum(overview.interaction_count for overview in overviews),
            "indexed_bytes": store.indexed_bytes,
        }
    )


COMMANDS: dict[str, Callable[[TopicStore, argparse.Namespace], None]] = {
    "create": create,
    "list": list_topics,
    "show": show,
    "update": update,
    "replay": replay,
    "lookup": lookup,
    "read": read,
    "rebuild": rebuild,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="在隔离目录中回放与回查话题时间线")
    parser.add_argument(
        "--dir", dest="directory", type=Path, required=True, help="回放目录，一个 Workspace 一个"
    )
    parser.add_argument("--owner", required=True, help="Workspace 所有者的用户 ID")
    parser.add_argument("--workspace", required=True, help="Workspace ID")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("create", help="建立话题；重复建立时核对初始请求")
    p.add_argument("topic_id", help="稳定的话题标识")
    p.add_argument("--request", default="", help="发起讨论的用户原始请求，作为初始摘要")
    p.add_argument("--init", action="store_true", help="首次建库：目录必须尚不存在")

    commands.add_parser("list", help="按建立顺序列出话题")

    p = commands.add_parser("show", help="查看一个话题")
    p.add_argument("topic_id")

    p = commands.add_parser("update", help="成组更新标题与摘要")
    p.add_argument("topic_id")
    p.add_argument("--seen-title", required=True, help="上次看到的标题")
    p.add_argument("--seen-summary", required=True, help="上次看到的摘要")
    p.add_argument("--title", required=True, help="新标题")
    p.add_argument("--summary", required=True, help="新摘要")

    p = commands.add_parser("replay", help="按文件顺序逐轮交付交互")
    p.add_argument("input", type=Path, help="每行含 topic_id 与 interaction 的 jsonl")

    p = commands.add_parser("lookup", help="按交互标识查话题、位置与首次接收时间")
    p.add_argument("interaction_id")

    p = commands.add_parser("read", help="读取话题中一段位置的完整记录")
    p.add_argument("topic_id")
    p.add_argument("--first", type=int, help="首位置，从 1 起；省略时从第 1 轮起")
    p.add_argument("--last", type=int, help="末位置；省略时到末轮为止")

    commands.add_parser("rebuild", help="从原始记录重建索引")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        workspace = WorkspaceIdentity(
            owner_user_id=args.owner, workspace_key=args.workspace, workspace_id=args.workspace
        )
        if args.command == "create" and args.init:
            store = TopicStore.initialize(
                args.directory, workspace, topic_id=args.topic_id, initial_request=args.request
            )
        else:
            store = TopicStore.open(
                args.directory, workspace, rebuild_index=args.command == "rebuild"
            )
    except (DomainError, ValueError, OSError) as exc:
        _fail(_reason(exc))
    with store:
        try:
            COMMANDS[args.command](store, args)
        except (DomainError, ValueError, OSError) as exc:
            _fail(_reason(exc))


if __name__ == "__main__":
    main()
