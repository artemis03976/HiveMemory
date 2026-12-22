"""离线回查话题时间线：在隔离目录中建立话题，按给定归属回放已经封口的交互，重启或重建索引后按原范围读回。

每次运行显式给出回放目录（``--dir``）、所有者（``--owner``）与 Workspace（``--workspace``），不读取日常实例
的存储配置，不启动后端，也不调用模型。工具只把维护者提供的材料交给 ``TopicStore``（``runtime`` 交给线上的
话题使魔）并展示结果，不直接写原始记录或索引；交互中的参与者身份只是材料，不用来切换目标 Workspace 或
授予权限。同一目录同一时间只能由一次运行打开，已被占用时报忙。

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
- ``runtime``：单独装配一份线上的话题运行时与话题使魔（不带写作者，因此不命名；池容量由 ``--capacity``
  给出），在一次启停中把输入文件逐行交给使魔，每行等到结果再交下一行，观察同一轮的归属与话题池。只使用
  ``--dir`` 中已经建好的话题库。每行是一条操作：``determine`` 以 ``interaction_id``、``target``（已有话题
  标识或 ``NEW_TOPIC``）与可选的 ``initial_request`` 确认归属；``query`` 只查 ``interaction_id`` 的归属；
  ``receive`` 交付一轮完整的 ``interaction``，首次确认时带 ``target``。每条成功的操作输出一行：行号、
  操作、交互标识、话题标识（未知时为 ``null``）与操作之后的话题池，``receive`` 另带位置与首次接收时间。
  输入不能指定时间线位置、接收时间或池顺序。

输出每行一个 JSON 对象。失败时在 stderr 写明原因并以非零状态退出；回放在出错的一行停止，报告行号、
能取得的标识与原因，此前已经确认的轮次保留。诊断信息不含交互正文、初始请求与附件令牌。修正输入后从头
重交即可：已经收下的轮次按原标识核对，不另设回放进度。``runtime`` 的归属登记只在这一次运行内，
重新运行时话题池从近期话题表接续，已经收下的轮次仍由时间线回答。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, NoReturn

from pydantic import ValidationError

from hivememory.core.errors import DomainError
from hivememory.core.models import (
    Interaction,
    Topic,
    TopicInteraction,
    TopicOverview,
    WorkspaceIdentity,
)
from hivememory.memory_library.topics import TopicStore
from hivememory.patchouli.services.topics import TopicFamiliar
from hivememory.patchouli.topics.runtime import TopicRuntime

# 回放输入的一行恰好含这两个键：归属由维护者给定，位置与接收时间由时间线确定。
REPLAY_LINE_KEYS = {"topic_id", "interaction"}
# ``runtime`` 每种操作必需与可选的键；归属、位置、接收时间与池顺序都由运行时与时间线确定。
RUNTIME_OPERATION_KEYS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "determine": (frozenset({"op", "interaction_id", "target"}), frozenset({"initial_request"})),
    "query": (frozenset({"op", "interaction_id"}), frozenset()),
    "receive": (frozenset({"op", "interaction"}), frozenset({"target"})),
}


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
                placed, _appended = store.append(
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


class _GivenLibrary:
    """``--dir`` 中已经建好的一份话题库，以话题库管理的形式交给话题运行时。

    只打开这一个目录、只服务命令给出的 Workspace，不另拼一层目录，也不建库。``load`` 由话题运行时在话题
    线程上调用，库因此在同一个线程上打开、使用与关闭。
    """

    def __init__(self, directory: Path, workspace: WorkspaceIdentity) -> None:
        self._directory = directory
        self._workspace = workspace
        self._store: TopicStore | None = None

    def load(self) -> _GivenLibrary:
        """打开目录并核对归属；目录缺失、残缺、已被占用或归属不符时失败。"""
        self._store = TopicStore.open(self._directory, self._workspace)
        return self

    def open(self, workspace: WorkspaceIdentity) -> TopicStore:
        # 一次运行的全部操作都用命令给出的 Workspace，打开时已经核对过归属。
        assert self._store is not None and workspace == self._workspace
        return self._store

    def create(
        self, workspace: WorkspaceIdentity, topic_id: str, initial_request: str
    ) -> TopicStore:
        # 只有要不到库时才会建库，而 ``open`` 总是交出已经打开的库。
        raise NotImplementedError("the given library is already built")

    def list_workspaces(self) -> tuple[WorkspaceIdentity, ...]:
        return (self._workspace,)

    def close(self) -> None:
        if self._store is not None:
            self._store.close()


async def runtime(workspace: WorkspaceIdentity, args: argparse.Namespace) -> None:
    """装配话题运行时与话题使魔，逐行交给使魔，每条操作输出一行。

    出错的一行停止，报告行号、能取得的标识与原因；无论怎样结束都关闭运行时，释放目录。
    """
    library = _GivenLibrary(args.directory, workspace)
    topic_runtime = TopicRuntime(library.load, pool_capacity=args.capacity)
    familiar = TopicFamiliar(runtime=topic_runtime)

    async def look_up(interaction_id: str) -> TopicInteraction | None:
        # 提交结果不带位置与接收时间：在话题线程上向同一份库按标识回查。
        return await topic_runtime.run(
            workspace, lambda _state: library.open(workspace).lookup(interaction_id)
        )

    await topic_runtime.start()
    try:
        with args.input.open("rb") as file:
            for number, raw in enumerate(file, start=1):
                ids: dict[str, str] = {}
                try:
                    body = json.loads(raw)
                    ids = _operation_ids(body)
                    row = await _run_operation(familiar, workspace, look_up, body)
                    pool = await _pool(familiar, workspace)
                except (DomainError, ValueError) as exc:
                    labels = "".join(f" {key}={value}" for key, value in ids.items())
                    _fail(f"line {number}{labels}: {_reason(exc)}")
                _emit({"line": number, **row, "pool": pool})
    finally:
        await topic_runtime.close()


async def _pool(familiar: TopicFamiliar, workspace: WorkspaceIdentity) -> list[str]:
    """话题池中的话题，从最久未访问到最近访问；使魔交回的概况最近访问的在前。"""
    overviews, _ = await familiar.list_topic_overviews("pool", belong_to=workspace)
    return [overview.topic.topic_id for overview in reversed(overviews)]


async def _run_operation(
    familiar: TopicFamiliar,
    workspace: WorkspaceIdentity,
    look_up: Callable[[str], Awaitable[TopicInteraction | None]],
    body: Any,
) -> dict[str, Any]:
    """校验一条操作的键与取值类型，交给话题使魔执行，返回这条操作的结果。"""
    op = body.get("op") if isinstance(body, dict) else None
    if not isinstance(op, str) or op not in RUNTIME_OPERATION_KEYS:
        raise ValueError(f"op must be one of {sorted(RUNTIME_OPERATION_KEYS)}")
    required, optional = RUNTIME_OPERATION_KEYS[op]
    if not required <= set(body) <= required | optional:
        raise ValueError(f"{op} takes {sorted(required)} and optionally {sorted(optional)}")
    for key in ("interaction_id", "target", "initial_request"):
        if key in body and not isinstance(body[key], str):
            raise ValueError(f"{key} must be a string")
    if op == "determine":
        interaction_id = body["interaction_id"]
        topic_id = await familiar.prepare_topic(
            interaction_id, body["target"], body.get("initial_request", ""), workspace
        )
        return {"op": op, "interaction_id": interaction_id, "topic_id": topic_id}
    if op == "query":
        interaction_id = body["interaction_id"]
        known = await familiar.topic_of_interaction(interaction_id, belong_to=workspace)
        return {"op": op, "interaction_id": interaction_id, "topic_id": known}
    interaction = Interaction.model_validate(body["interaction"])
    await familiar.receive_interaction(interaction, body.get("target"), belong_to=workspace)
    placed = await look_up(interaction.interaction_id)
    # 接收已经确认写成，时间线上一定有这一轮。
    assert placed is not None
    return {"op": op, **_placement_row(placed)}


def _operation_ids(body: Any) -> dict[str, str]:
    """一条操作中能取得的操作名、交互标识与目标，用于报告出错的一行；不取初始请求与正文。"""
    ids: dict[str, str] = {}
    if not isinstance(body, dict):
        return ids
    if isinstance(body.get("op"), str):
        ids["op"] = body["op"]
    interaction = body.get("interaction")
    if isinstance(body.get("interaction_id"), str):
        ids["interaction_id"] = body["interaction_id"]
    elif isinstance(interaction, dict) and isinstance(interaction.get("interaction_id"), str):
        ids["interaction_id"] = interaction["interaction_id"]
    if isinstance(body.get("target"), str):
        ids["target"] = body["target"]
    return ids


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

    p = commands.add_parser("runtime", help="在一次运行中按文件顺序确认、查询与交付，观察话题池")
    p.add_argument("--capacity", type=int, required=True, help="话题池的容量，正整数")
    p.add_argument("input", type=Path, help="每行一条 determine、query 或 receive 操作的 jsonl")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        workspace = WorkspaceIdentity(
            owner_user_id=args.owner, workspace_key=args.workspace, workspace_id=args.workspace
        )
        if args.command == "runtime":
            # 话题运行时在自己的线程上打开与关闭目录：主线程先打开会占住目录，连接也不能换线程使用。
            asyncio.run(runtime(workspace, args))
            return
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
