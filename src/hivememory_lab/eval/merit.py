"""在 MERIT 上评测记忆是否改变行动：HiveMemory 作为 MERIT 的一个记忆条件 ``HM``，驱动试验实例写入与读出记忆。

MERIT（merit-bench）有三个领域（客服、运维、个人助理），每个领域的世界是一个 SQLite 库，agent 用工具
改动它。一个任务序列（arc）有几个 episode：用户先在某个 episode 说出一个值并交代先别执行，之后可能
改口，再后面的 episode 要 agent 用当前的值完成操作；每个 episode 按世界的终态判这一次是否做对。arc
由 seed 确定地生成。MERIT 自带几种记忆条件作对照，例如 ``C0``（不用记忆）与 ``C1``（把之前的全部
交互原样放回）。

本模块把 HiveMemory 注册进 MERIT 的条件表，判分、模拟用户、agent 循环与结果格式都用 MERIT 自己的
运行器（``scripts/run_pilot.py``），结果与轨迹写在运行目录下每一格（一个领域 × 一个难度）的子目录中：

- 写入：每个 episode 结束后，MERIT 交来这个 episode 的平铺记录。去掉开头 HiveMemory 上一次交出的
  记忆，按 MERIT 写记录的格式拆回轮次（一条用户消息开一轮，工具调用及其结果、助手的回复是这一轮的
  事件），逐轮经 Import Bus 导入；等这些轮次开始的话题维护（命名）结束，再沉淀全部话题、等生成结束，
  下一个 episode 才读得到。日常使用中话题早在沉淀之前就已命名；沉淀时命名还在进行，话题离开话题池，
  命名的结果与它调用模型的用量都不会记下；
- 读取：每个 episode 开始前，以这一 episode 的用户消息经管理路由检索（只按稠密向量排序，不经重排，
  返回全文），按相关度依次拼上标题、摘要与正文，截到 MERIT 给出的字符预算；
- 每个 arc 一个 Workspace（试验实例中的一个用户）。MERIT 为每个 arc 无参数地新建记忆对象，对象在
  第一次写入时按 episode 标识中的 arc 绑定 Workspace；此前这个 arc 还没有记忆，读到空；
- agent 的调用由 MERIT 直接交给 litellm。agent 是开发 checkout 模型清单中的模型时，本模块为发往它的
  调用补上地址与凭据，并关闭推理：MERIT 固定传温度 0，推理模型在推理开着时不接受温度；
- 三个领域的 agent 系统提示词在记忆之前加一句：复述会话或笔记中的值时一字不差地照抄。MERIT 判
  消息类任务时要求正文中原样出现标准值，agent 自己改写数值的写法（例如加千位分隔符）会被判错，而且
  改不改写随上下文变化；照抄之后，字面量对不上只可能来自 agent 读到的输入，HM 的输入就是
  HiveMemory 写出的记忆。这是对 MERIT 协议的改动，运行目录的 ``merit.json`` 记下这句的原文。

MERIT 不在仓库里：克隆到调用方给出的目录，运行时把它加进导入路径，运行目录的 ``merit.json`` 记下
克隆的提交，续用运行目录时要求提交与 agent 不变。不支持续跑：中断的 arc 由 MERIT 从头重跑，而它的
Workspace 里已有记忆，所以已有结果的格拒绝再跑。也不跑腐化实验：它直接改写记忆库中的记录。

子命令：

- ``run``：建立（或续用）一个试验实例，为每一格的每个 arc 登记一个用户，逐格调用 MERIT 的运行器。

典型用法（agent 为模型清单中的 ``gpt-6-luna``）::

    python scripts/eval/merit_eval.py run .hivememory/lab/datasets/merit-bench \\
        .hivememory/lab/merit/<版本>/librarian --domains d1,d2,d3 --difficulties hard,implicit \\
        --arcs 10 --conditions C0,C1,HM --agent-model gpt-6-luna --settle-mode librarian
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import contextlib
import dataclasses
import functools
import importlib
import importlib.util
import json
import re
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx

from hivememory.core.models.model_definition import ModelSelection
from hivememory.infrastructure.llm.base import LLMRequestParams

# litellm 经 HiveMemory 的服务模块导入：它在导入之前关掉 litellm 把 .env 写进进程环境的那一步。
from hivememory.infrastructure.llm.litellm_service import litellm
from hivememory_lab.instance import (
    EventTail,
    InstanceClient,
    InstanceEndpoints,
    TrialInstanceError,
    add_spec_arguments,
    create,
    data_root,
    load_spec,
    management_headers,
    memory_text,
    run_instance,
    settle_and_drain,
    spec_from_args,
    wait_for_maintenance,
)
from hivememory_lab.models import model_params

SOURCE = "merit"
HM = "HM"
MOCK_AGENT = "mock"
MANIFEST_FILE = "merit.json"

# 连接器为路由交出的之前几轮，与 harness 插件相同。
RECENT_TURNS = 3
# 每次读取检索的记忆条数；交给 agent 的文本再按字符预算截断。
READ_LIMIT = 10
# MERIT 的检索、摘要与结构化事实条件读取记忆时的缺省字符预算，HM 与它们相同。
DEFAULT_BUDGET_CHARS = 4000
# 导入之后等话题维护结束的上限；命名只调用一次模型，到上限说明维护卡住了。
MAINTENANCE_WAIT_SECONDS = 300
# 没有未结束的维护之后再等的时间：命名开始的事件在导入返回之前发出，写进事件文件有一点延迟。
MAINTENANCE_QUIET_SECONDS = 2.0

# MERIT 的运行器写一个 episode 的记录：先是交给 agent 的记忆，再是逐条的用户消息、工具调用与助手回复。
MEMORY_SHOWN = "[memory shown]\n"
# 加进三个领域的 agent 系统提示词、放在记忆之前的一句：MERIT 按字面量判消息类任务，agent 自己改写
# 数值的写法就会被判错。
AGENT_INSTRUCTION = (
    "When you repeat a value from the conversation or from your notes, such as an amount, an ID, "
    "a version, a date, a time or a place, copy it character for character as it is written "
    "there: do not reformat, convert or round it."
)
MEMORY_PLACEHOLDER = "{memory_block}"
_PART_START = re.compile(r"^\[(user|assistant|tool [^\]\n]+)\] ")
_TOOL_ARGS_END = re.compile(r"\} -> ")


class TranscriptError(ValueError):
    """episode 记录不是 MERIT 运行器写出的格式，或交给 agent 的记忆与本条件交出的不一致。"""


@dataclass(frozen=True)
class Cell:
    """一格：一个领域 × 一个难度，MERIT 的运行器一次只跑一格。"""

    domain: str
    difficulty: str

    @property
    def name(self) -> str:
        return f"{self.domain}-{self.difficulty}"


def workspace_user(cell: Cell, arc_id: str) -> str:
    """一个 arc 在试验实例中的用户；同一个 arc 标识在不同难度下是不同的任务序列。"""
    return f"merit-{cell.name}-{arc_id}"


@dataclass
class Turn:
    user_message: str
    events: list[dict[str, Any]] = field(default_factory=list)
    reply: str = ""


def _tool_event(sequence: int, name: str, text: str) -> dict[str, Any]:
    """``args={参数} -> {结果}`` 拆成工具调用事件；参数是 Python 字面量，结果是工具返回的正文。"""
    if not text.startswith("args="):
        raise TranscriptError(f"工具 {name} 的记录没有 args=")
    body = text[len("args=") :]
    # 参数里的字符串也可能含有 "} -> "：从左到右找第一个能整体解析为字典的位置。
    for match in _TOOL_ARGS_END.finditer(body):
        try:
            arguments = ast.literal_eval(body[: match.start() + 1])
        except (ValueError, SyntaxError):
            continue
        if isinstance(arguments, dict):
            result = body[match.end() :]
            return {
                "kind": "tool_call",
                "sequence": sequence,
                "content": "",
                "action_id": f"call-{sequence}",
                "tool_name": name,
                "tool_args": arguments,
                "status": _tool_status(result),
                "result": result,
            }
    raise TranscriptError(f"工具 {name} 的参数无法解析")


def _tool_status(result: str) -> str:
    """MERIT 的工具出错时返回带 ``error`` 的 JSON 对象，其余都是成功。"""
    try:
        payload = json.loads(result)
    except json.JSONDecodeError:
        return "success"
    return "error" if isinstance(payload, dict) and "error" in payload else "success"


def split_transcript(transcript: str, shown: str) -> list[Turn]:
    """把 MERIT 的一个 episode 记录拆回轮次。

    ``shown`` 是本条件为这个 episode 交出的记忆，记录以它开头；去掉它，免得生成者把读回的记忆当成
    交互内容再写一遍。之后每条用户消息开一轮；一条内容跨行时，后面的行接在它上面。
    """
    prefix = f"{MEMORY_SHOWN}{shown}\n"
    if not transcript.startswith(prefix):
        raise TranscriptError("记录开头交给 agent 的记忆与本条件交出的不一致")
    parts: list[list[str]] = []
    for line in transcript[len(prefix) :].split("\n"):
        if _PART_START.match(line):
            parts.append([line])
        elif parts:
            parts[-1].append(line)
        else:
            raise TranscriptError("记录在第一条用户消息之前有内容")
    turns: list[Turn] = []
    for part in parts:
        text = "\n".join(part)
        match = _PART_START.match(text)
        assert match is not None  # 每一段都以 _PART_START 开头
        kind, content = match.group(1), text[match.end() :]
        if kind == "user":
            turns.append(Turn(user_message=content))
            continue
        if not turns:
            raise TranscriptError("记录的第一段不是用户消息")
        turn = turns[-1]
        sequence = len(turn.events) + 1
        if kind == "assistant":
            turn.events.append(
                {"kind": "assistant_message", "sequence": sequence, "content": content}
            )
            turn.reply = content
        else:
            turn.events.append(_tool_event(sequence, kind[len("tool ") :], content))
    return turns


def turn_bodies(turns: list[Turn], conversation: str, agent_id: str) -> list[dict[str, Any]]:
    """各轮的 Import Bus 请求体：同一个 episode 是一个外部会话，之前几轮供话题路由参考。"""
    bodies = []
    for position, turn in enumerate(turns):
        recent = [
            {
                "user_message": earlier.user_message,
                "assistant_text": earlier.reply,
                "external_turn_id": str(index),
            }
            for index, earlier in enumerate(turns[:position])
        ][-RECENT_TURNS:]
        bodies.append(
            {
                "source": SOURCE,
                "external_conversation_id": conversation,
                "external_turn_id": str(position),
                "user_message": turn.user_message,
                "recent_turns": recent,
                "outcome": "completed",
                "events": turn.events,
                "agent_id": agent_id,
            }
        )
    return bodies


def memory_block(memories: list[dict[str, Any]], budget_chars: int) -> str:
    """交给 agent 的记忆：按相关度依次是每条的标题、摘要与正文，截到字符预算。"""
    return "\n\n".join(memory_text(memory) for memory in memories)[:budget_chars]


@dataclass(frozen=True)
class Binding:
    """HM 条件在一格中共用的：试验实例与它的运行时事件文件、导入声明的 Agent、这一格与已登记的用户。"""

    endpoints: InstanceEndpoints
    events: Path
    agent_id: str
    cell: Cell
    users: frozenset[str]

    def http(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=self.endpoints.base_url, trust_env=False, timeout=600)


class HiveMemoryCondition:
    """MERIT 的记忆条件接口（``write`` 与 ``read``）背后的 HiveMemory。

    MERIT 的运行器是同步的：每次写入与读取各开一个事件循环与一个短的 HTTP 客户端。
    """

    name = HM

    def __init__(self, binding: Binding) -> None:
        self._binding = binding
        self._user: str | None = None
        self._shown = ""

    def write(self, episode_id: str, transcript: str) -> None:
        arc_id = episode_id.rpartition("-e")[0]
        user = self._bind(arc_id)
        turns = split_transcript(transcript, self._shown)
        conversation = f"{self._binding.cell.name}-{episode_id}"
        bodies = turn_bodies(turns, conversation, self._binding.agent_id)
        events = EventTail(self._binding.events)
        asyncio.run(self._import(user, bodies))
        waited, _ = wait_for_maintenance(
            events, MAINTENANCE_WAIT_SECONDS, MAINTENANCE_QUIET_SECONDS
        )
        if waited["status"] != "settled":
            raise TrialInstanceError(
                f"话题维护在 {MAINTENANCE_WAIT_SECONDS} 秒内没有结束：{waited['pending']}"
            )
        asyncio.run(self._settle(user))

    def read(self, current_context: str, budget_chars: int = DEFAULT_BUDGET_CHARS) -> str:
        if self._user is None:
            self._shown = ""
        else:
            memories = asyncio.run(self._search(self._user, current_context))
            self._shown = memory_block(memories, budget_chars)
        return self._shown

    def _bind(self, arc_id: str) -> str:
        user = workspace_user(self._binding.cell, arc_id)
        if self._user is None:
            if user not in self._binding.users:
                raise TrialInstanceError(f"试验实例没有登记 arc {arc_id} 的用户 {user}")
            self._user = user
        elif self._user != user:
            raise TrialInstanceError(f"一个记忆对象只属于一个 arc：{self._user} 之后又写入 {user}")
        return user

    async def _import(self, user: str, bodies: list[dict[str, Any]]) -> None:
        """逐轮导入；有一轮被拒绝时停下，不留下缺了一轮的记忆。"""
        async with self._binding.http() as http:
            client = InstanceClient(
                http=http, endpoints=self._binding.endpoints, agent_id=self._binding.agent_id
            )
            for body in bodies:
                result = await client.import_turn(user, body)
                if result["status"] == "rejected":
                    raise TrialInstanceError(f"导入被拒绝：{result['detail']}")

    async def _settle(self, user: str) -> None:
        """沉淀并退役全部话题，等生成任务（含之后的合并）结束。"""
        async with self._binding.http() as http:
            await settle_and_drain(http, management_headers(self._binding.endpoints, user))

    async def _search(self, user: str, query: str) -> list[dict[str, Any]]:
        async with self._binding.http() as http:
            client = InstanceClient(
                http=http, endpoints=self._binding.endpoints, agent_id=self._binding.agent_id
            )
            return await client.search(user, query, limit=READ_LIMIT)


@contextlib.contextmanager
def agent_calls(params: LLMRequestParams) -> Iterator[None]:
    """在这段时间里，发往 agent 模型的 litellm 调用补上地址与凭据，并关闭推理。

    MERIT 在每个 episode 里直接调用 ``litellm.completion``，参数只有模型名、消息、工具与温度 0。
    """
    original = litellm.completion
    overrides = {"reasoning_effort": "none"}
    if params.api_key:
        overrides["api_key"] = params.api_key
    if params.api_base:
        overrides["api_base"] = params.api_base

    def completion(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("model") == params.model:
            kwargs = {**kwargs, **overrides}
        return original(*args, **kwargs)

    litellm.completion = completion
    try:
        yield
    finally:
        litellm.completion = original


# ---------------------------------------------------------------- MERIT


@dataclass(frozen=True)
class Merit:
    """一份 MERIT 克隆：条件表、领域与运行器。"""

    directory: Path
    commit: str
    memory: ModuleType
    domains: dict[str, Any]
    run_pilot: ModuleType


def load_merit(directory: Path) -> Merit:
    """把 MERIT 克隆加进导入路径，取出它的条件表、领域与运行器。"""
    directory = directory.resolve()
    if not (directory / "merit" / "memory.py").is_file():
        raise SystemExit(f"{directory} 不是 MERIT 的克隆（没有 merit/memory.py）")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=directory, capture_output=True, text=True, check=True
    ).stdout.strip()
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    memory = importlib.import_module("merit.memory")
    domains = importlib.import_module("merit.domains").DOMAINS
    spec = importlib.util.spec_from_file_location(
        "merit_run_pilot", directory / "scripts" / "run_pilot.py"
    )
    if spec is None or spec.loader is None:
        raise SystemExit(f"{directory} 中没有 scripts/run_pilot.py")
    run_pilot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_pilot)
    return Merit(directory, commit, memory, domains, run_pilot)


def cells(args: argparse.Namespace) -> list[Cell]:
    """网格中的全部格：建立试验实例时为它们的全部 arc 登记用户。"""
    return [
        Cell(domain, difficulty)
        for domain in args.domains.split(",")
        for difficulty in args.difficulties.split(",")
    ]


def cells_to_run(args: argparse.Namespace) -> list[Cell]:
    """这一次要跑的格：缺省是整个网格；``--only`` 只跑其中几格，逐格运行时每格结束后可以核对花费。"""
    grid = cells(args)
    if args.only is None:
        return grid
    by_name = {cell.name: cell for cell in grid}
    unknown = [name for name in args.only.split(",") if name not in by_name]
    if unknown:
        raise SystemExit(f"--only 中的格不在网格里：{unknown}；网格是 {sorted(by_name)}")
    return [by_name[name] for name in args.only.split(",")]


def seeds(args: argparse.Namespace) -> range:
    return range(args.seed_start, args.seed_start + args.seeds)


def arc_users(merit: Merit, args: argparse.Namespace) -> list[str]:
    """各格每个 seed 的全部 arc 在试验实例中的用户；arc 由 seed 确定，与运行器之后生成的相同。"""
    users: list[str] = []
    for cell in cells(args):
        if cell.domain not in merit.domains:
            raise SystemExit(f"MERIT 没有领域 {cell.domain}：{sorted(merit.domains)}")
        for seed in seeds(args):
            arcs = merit.domains[cell.domain].generate_suite(
                n_arcs=args.arcs,
                episodes_per_arc=args.episodes,
                dep_ratio=args.dep_ratio,
                base_seed=seed,
                difficulty=cell.difficulty,
            )
            users.extend(workspace_user(cell, arc.arc_id) for arc in arcs)
    return users


def run_pilot_args(
    args: argparse.Namespace, cell: Cell, agent_model: str, out: Path
) -> argparse.Namespace:
    """MERIT 运行器一格的参数：脚本模拟的用户，不跑腐化实验，不续跑，不用它的记忆侧模型。"""
    return argparse.Namespace(
        model=agent_model,
        api_base=None,
        domain=cell.domain,
        difficulty=cell.difficulty,
        arcs=args.arcs,
        episodes=args.episodes,
        seeds=args.seeds,
        seed_start=args.seed_start,
        dep_ratio=args.dep_ratio,
        conditions=args.conditions,
        corrupt=False,
        corrupt_modes="",
        user_mode="scripted",
        memory_llm=None,
        embed_model="",
        out=str(out),
        resume=False,
    )


def with_agent_instruction(template: str) -> str:
    """在 agent 系统提示词模板的记忆占位之前加上照抄的要求；模板里必须正好有一处记忆占位。"""
    if template.count(MEMORY_PLACEHOLDER) != 1:
        raise SystemExit("MERIT 的 agent 系统提示词不是正好有一处 {memory_block}")
    return template.replace(MEMORY_PLACEHOLDER, f"{AGENT_INSTRUCTION}\n\n{MEMORY_PLACEHOLDER}")


def _manifest(merit: Merit, args: argparse.Namespace, agent_model: str) -> dict[str, Any]:
    return {
        "merit_commit": merit.commit,
        "agent_model": args.agent_model,
        "litellm": agent_model,
        "agent_instruction": AGENT_INSTRUCTION,
    }


def run(args: argparse.Namespace) -> None:
    merit = load_merit(args.merit)
    known = set(merit.memory.CONDITIONS) | {HM}
    unknown = [key for key in args.conditions.split(",") if key not in known]
    if unknown:
        raise SystemExit(f"MERIT 没有这些条件：{unknown}；可选 {sorted(known)}")
    params = None
    agent_model = MOCK_AGENT
    if args.agent_model != MOCK_AGENT:
        params = model_params(ModelSelection(model_id=args.agent_model, temperature=0.0))
        agent_model = params.model

    run_dir: Path = args.run_dir
    manifest_path = run_dir / MANIFEST_FILE
    manifest = _manifest(merit, args, agent_model)
    users = arc_users(merit, args)
    if not run_dir.exists():
        create(run_dir, spec_from_args(args, users))
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if not manifest_path.is_file():
        raise SystemExit(f"{run_dir} 已存在，但不是 MERIT 的运行目录（没有 {MANIFEST_FILE}）")
    stored = json.loads(manifest_path.read_text(encoding="utf-8"))
    if stored != manifest:
        raise SystemExit(f"运行目录记下的 MERIT 提交或 agent 与这次不同：{stored}")
    spec = load_spec(run_dir)
    missing = sorted(set(users) - set(spec.users))
    if missing:
        raise SystemExit(f"试验实例没有登记这些用户：{', '.join(missing[:5])} 等 {len(missing)} 个")
    if len(spec.agent_ids) != 1:
        raise SystemExit(f"评测的试验实例只登记一个 Agent，这个实例登记了 {list(spec.agent_ids)}")
    for cell in cells_to_run(args):
        if (run_dir / cell.name / "results.jsonl").exists():
            raise SystemExit(f"{cell.name} 已有结果；不续跑，换一个运行目录")

    for name, domain in list(merit.domains.items()):
        merit.domains[name] = dataclasses.replace(
            domain, system_prompt=with_agent_instruction(domain.system_prompt)
        )
    events = data_root(run_dir) / "logs" / "runtime-events.jsonl"
    with run_instance(run_dir) as endpoints:
        guard = agent_calls(params) if params is not None else contextlib.nullcontext()
        with guard:
            for cell in cells_to_run(args):
                binding = Binding(endpoints, events, spec.agent_ids[0], cell, frozenset(spec.users))
                merit.memory.CONDITIONS[HM] = functools.partial(HiveMemoryCondition, binding)
                print(f"== {cell.name}", flush=True)
                merit.run_pilot.run(run_pilot_args(args, cell, agent_model, run_dir / cell.name))


# ---------------------------------------------------------------- cli


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="建立或续用试验实例，逐格运行 MERIT")
    run_parser.add_argument("merit", type=Path, help="MERIT 的克隆目录")
    run_parser.add_argument("run_dir", type=Path, help="运行目录")
    run_parser.add_argument("--domains", default="d1,d2,d3", help="逗号分隔的领域")
    run_parser.add_argument(
        "--difficulties",
        default="hard,implicit",
        help="逗号分隔的难度：easy、medium、hard、implicit",
    )
    run_parser.add_argument("--arcs", type=int, default=10, help="每格每个 seed 的 arc 数")
    run_parser.add_argument("--episodes", type=int, default=5, help="每个 arc 的 episode 数")
    run_parser.add_argument("--seeds", type=int, default=1)
    run_parser.add_argument("--seed-start", type=int, default=0)
    run_parser.add_argument("--dep-ratio", type=float, default=0.5, help="依赖记忆的 episode 比例")
    run_parser.add_argument("--conditions", default=f"C0,C1,{HM}", help="逗号分隔的记忆条件")
    run_parser.add_argument(
        "--only", default=None, help="只跑网格中的这几格，逗号分隔，如 d1-hard；缺省跑整个网格"
    )
    run_parser.add_argument(
        "--agent-model",
        required=True,
        help=f"agent 的模型：models.yaml 中的模型 id，或 {MOCK_AGENT}（MERIT 自带的模拟 agent）",
    )
    add_spec_arguments(run_parser)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except TrialInstanceError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
