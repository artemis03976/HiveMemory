"""提示词小评测集：在两份冻结的切片上同时运行几组代码、每组几个 seed，按最终的库判定并汇总。

一组是一个 worktree：它的 venv 中的 hivememory 来自这个 worktree 的 ``src``。试验实例的后端由驱动
脚本所在的 Python 启动，本脚本用这一组的 venv 运行驱动脚本，于是后端跑的是这一组的代码（提示词）；
驱动脚本（``halumem_eval.py``、``import_history.py``）、个人配置、模型缓存与判定都来自运行本脚本的
checkout，几组共用同一套。seed 是同一组的重复运行：生成模型的采样不固定，几次运行之间的差别就是
稳定性。生成队列每个实例同时只执行两个任务，所以每个 seed 有自己的实例，几个实例同时运行。

两份切片：

- ``dialogue``：HaluMem 中几个用户的前几次会话，英文，由 ``halumem_eval.py run`` 驱动；有标准答案，
  判忠实与覆盖；
- ``workflow``：冻结的 Claude Code 与 Codex 会话记录中的一段时间窗口，中文，由
  ``import_history.py run --generate`` 导入并在窗口末尾沉淀；没有标准答案，只判忠实。

判定只看几次运行最终的库，判官的输入不进仓库之外的地方：

- 忠实：每条记忆拆成原子事实，对照依据标为 ``supported``、``outdated``、``unsupported`` 或
  ``contradicted``；没有依据的另标一类：只有助手说过却记成用户的（``assistant_only``）、生成者自己
  加的关联、解释、排序、强调、概括或评价（``added``）、写给以后的助手的建议或用法（``advice``）、
  其他（``other``）。依据在对话切片是这个用户在切片内的全部对话，在工作流切片是建成与修订这条记忆
  的那几次沉淀的交互快照；按一部分记忆再判一次，估计判官的稳定性；
- 覆盖（只有对话切片）：切片内的记忆要点逐批对照最终的库，记为记下了（``recorded``）、只记下了被它
  取代的旧说法（``older``）或没有记下（``absent``）。

子命令：

- ``prepare``：在给定的提交上建立一个 worktree，并在其中 ``uv sync --frozen`` 建立 venv；
- ``init``：定义一次评测：切片、结算方式、生成模型与 seed 数，写进评测目录的 ``eval.json``；
- ``run``：按 ``--group 名字=worktree`` 核对各组（venv 中的 hivememory 来自它的 ``src``、``src``
  没有未提交的改动），记下提交与提示词文件的哈希，同时启动各组各 seed 的各份切片；已经完成的运行
  跳过，之后加入的组照样运行，组的提交变了则拒绝；
- ``judge``：判定全部完成的运行，可以续跑；给出价格文件与停止线时，累计花费超过停止线后不再发新的
  调用；
- ``compare``：按组汇总：每项读数几个 seed 的均值与最小、最大值，各组减基准组的差，对话切片逐用户
  的方向；在评测目录写出一份 Markdown 报告与一份 JSON 读数，不给结论。

评测目录：``eval.json``（定义、各组的钉住信息与各次运行的端口）、``runs/<组>-<seed>-d|w/``（每次
运行的目录与试验实例，完成时写 ``prompt_eval.done.json``，日志在同名的 ``.log``）、
``judged/<运行>.jsonl``（判定，每次调用一行），以及汇总写出的报告与读数。

价格文件是一个 JSON 对象，键是模型标识（用量中出现的写法，例如 ``deepseek/deepseek-flash``；路由的
用量不带模型标识，记为 ``gateway``），值是每百万 token 的价格：``input``、``cached``、``output``，
可选 ``cache_write``；按时段计价的另给 ``off_peak``：``factor``（非高峰的倍数）、
``peak_hours_utc``（高峰的整点，UTC）与 ``weekdays_only``。价格会变，不写进代码；精确的花费以
提供商的账单为准。

用法::

    python scripts/prompt_eval.py prepare D:/Projects/HiveMemory-eval/control <提交>
    python scripts/prompt_eval.py init <评测目录> --halumem <数据集> --users 15,19,6 --sessions 20 \\
        --transcripts <快照目录> --since 2026-11-30T00:00:00+08:00 --until 2026-12-01T00:00:00+08:00 \\
        --settle-mode librarian --seeds 3
    python scripts/prompt_eval.py run <评测目录> --group control=<worktree> --group candidate=<worktree>
    python scripts/prompt_eval.py judge <评测目录> --judge-model gpt-6-luna --prices <价格文件> \\
        --stop-dollars 5
    python scripts/prompt_eval.py compare <评测目录> --baseline control --prices <价格文件>
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import hashlib
import json
import os
import signal
import statistics
import subprocess
import sys
import time
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from halumem_eval import load_users, memories_for_judge, memory_text, user_id
from replay.common import code_version, read_jsonl, read_runtime_events, sha256_hex
from trial_instance import ROUTING_EVENT, data_root, usage_records

from hivememory.config.app import load_default_config, provider_credentials_from_env
from hivememory.core.models import ActorIdentity, LogicalBlock, TurnEvent, TurnRecord
from hivememory.core.models.model_definition import ModelSelection
from hivememory.infrastructure.llm.base import LLMRequestParams

# litellm 经 HiveMemory 的服务模块导入：它在导入之前关掉 litellm 把 .env 写进进程环境的那一步。
from hivememory.infrastructure.llm.litellm_service import litellm
from hivememory.prompts.transcript import GenerationTranscriptBuilder
from hivememory.system.model_registry import ModelRegistry
from hivememory.system.provider_registry import ProviderRegistry
from hivememory.utils.json_parser import JSONParseError, parse_llm_json

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"
EVAL_FILE = "eval.json"
DONE_FILE = "prompt_eval.done.json"
SLICE_SUFFIX = {"dialogue": "d", "workflow": "w"}
SLICE_LANGUAGE = {"dialogue": "en", "workflow": "zh"}
# 端口按运行的序号分配，避开日常实例（8769、6333、6334）、开发实例（8779、6343、6344）与其余试验
# 脚本的缺省端口。
FIRST_BACKEND_PORT = 18800
QDRANT_PORT_OFFSET = 1000
WORKFLOW_USER = "owner"

RECHECK_RATIO = 0.1
COVERAGE_BATCH = 20
# 长记忆可能拆出几十个事实，缺省的输出上限会截断 JSON。
JUDGE_MAX_OUTPUT_TOKENS = 16000
# 判官的速率上限按每分钟的输入 token 计，命中缓存的部分也算在内；碰到上限时依次等这么久再试。
RATE_LIMIT_WAITS = (5, 10, 20, 30, 45, 60, 60, 60)
LABELS = ("supported", "outdated", "unsupported", "contradicted")
KINDS = ("assistant_only", "added", "advice", "other")
VERDICTS = ("recorded", "older", "absent")
LIBRARIAN_LOG = "馆长结算结束: "


# ---------------------------------------------------------------- definition


def load_definition(eval_dir: Path) -> dict[str, Any]:
    path = eval_dir / EVAL_FILE
    if not path.exists():
        raise SystemExit(f"{eval_dir} 还没有定义评测，先运行 init")
    definition: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return definition


def save_definition(eval_dir: Path, definition: dict[str, Any]) -> None:
    (eval_dir / EVAL_FILE).write_text(
        json.dumps(definition, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def transcript_directories(transcripts: Path) -> dict[str, list[Path]]:
    return {"claude-code": [transcripts / "claude-code"], "codex": [transcripts / "codex"]}


def manifest_digest(transcripts: Path) -> str | None:
    """快照目录中清单文件的哈希；清单逐个列出会话记录的哈希，它不变就说明快照没有变。"""
    manifest = transcripts / "MANIFEST.sha256"
    return sha256_hex(manifest.read_bytes()) if manifest.is_file() else None


def init(args: argparse.Namespace) -> None:
    """写下评测的定义；之后的运行、判定与汇总都按它进行，定义不再改变。"""
    eval_dir: Path = args.eval_dir
    if (eval_dir / EVAL_FILE).exists():
        raise SystemExit(f"{eval_dir} 已经定义过评测；换一个目录定义新的评测")
    slices: dict[str, Any] = {}
    if "dialogue" in args.slices:
        if args.halumem is None or args.users is None:
            raise SystemExit("对话切片需要 --halumem 与 --users")
        slices["dialogue"] = {
            "dataset": str(args.halumem.resolve()),
            "sha256": sha256_hex(args.halumem.read_bytes()),
            "users": [int(part) for part in args.users.split(",")],
            "sessions": args.sessions,
        }
    if "workflow" in args.slices:
        if args.transcripts is None or args.since is None or args.until is None:
            raise SystemExit("工作流切片需要 --transcripts、--since 与 --until")
        # 导入脚本在导入时把连接器加进导入路径，只有定义工作流切片时才需要它。
        from import_history import parse_moment, read_history

        since, until = parse_moment(args.since), parse_moment(args.until)
        history = read_history(transcript_directories(args.transcripts))
        turns = [
            item
            for item in history.turns
            if since.timestamp() <= item.started_at < until.timestamp()
        ]
        if not turns:
            raise SystemExit("窗口内没有轮次")
        slices["workflow"] = {
            "transcripts": str(args.transcripts.resolve()),
            "manifest_sha256": manifest_digest(args.transcripts),
            "since": args.since,
            "until": args.until,
            "turns": len(turns),
        }
    if not slices:
        raise SystemExit("至少要有一份切片")
    eval_dir.mkdir(parents=True, exist_ok=True)
    definition = {
        "created_at": datetime.now(UTC).isoformat(),
        "harness": code_version(),
        "slices": slices,
        "settle_mode": args.settle_mode,
        "generation_model": args.generation_model or load_default_config().patchouli.llm.model_id,
        "seeds": args.seeds,
        "groups": {},
        "ports": {},
    }
    save_definition(eval_dir, definition)
    print(json.dumps(definition["slices"], ensure_ascii=False, indent=2))


def verify_slice_data(definition: dict[str, Any]) -> None:
    """切片的数据与定义时相同，否则拒绝：几组、几次运行必须用同一份数据。"""
    dialogue = definition["slices"].get("dialogue")
    if dialogue and sha256_hex(Path(dialogue["dataset"]).read_bytes()) != dialogue["sha256"]:
        raise SystemExit(f"数据集与定义时不同：{dialogue['dataset']}")
    workflow = definition["slices"].get("workflow")
    if workflow and manifest_digest(Path(workflow["transcripts"])) != workflow["manifest_sha256"]:
        raise SystemExit(f"会话记录快照与定义时不同：{workflow['transcripts']}")


# ---------------------------------------------------------------- groups


def venv_python(worktree: Path) -> Path:
    if sys.platform == "win32":
        return worktree / ".venv" / "Scripts" / "python.exe"
    return worktree / ".venv" / "bin" / "python"


def git(worktree: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(worktree), *arguments], capture_output=True, text=True, check=True
    ).stdout.strip()


def group_pins(worktree: Path) -> dict[str, str]:
    """一组钉住的东西：worktree、提交与提示词文件的哈希。

    venv 中的 hivememory 必须来自这个 worktree 的 ``src``，``src`` 不能有未提交的改动：后端跑的是
    这一组的代码，结果要能对应到确切的提交。
    """
    worktree = worktree.resolve()
    python = venv_python(worktree)
    if not python.is_file():
        raise SystemExit(f"{worktree} 没有 venv，先运行 prepare")
    package = subprocess.run(
        [str(python), "-c", "import hivememory; print(hivememory.__file__)"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if not Path(package).resolve().is_relative_to(worktree / "src"):
        raise SystemExit(f"{python} 中的 hivememory 来自 {package}，不是 {worktree / 'src'}")
    if git(worktree, "status", "--porcelain", "--", "src"):
        raise SystemExit(f"{worktree} 的 src 有未提交的改动")
    prompts = worktree / "src" / "hivememory" / "i18n" / "prompts.py"
    return {
        "worktree": str(worktree),
        "commit": git(worktree, "rev-parse", "HEAD"),
        "prompts_sha256": sha256_hex(prompts.read_bytes()),
    }


def prepare(args: argparse.Namespace) -> None:
    worktree: Path = args.worktree
    subprocess.run(
        ["git", "-C", str(REPO_ROOT), "worktree", "add", "--detach", str(worktree), args.commit],
        check=True,
    )
    subprocess.run(["uv", "sync", "--frozen"], cwd=worktree, check=True)
    print(json.dumps(group_pins(worktree), indent=2))


def parse_group(text: str) -> tuple[str, Path]:
    name, separator, path = text.partition("=")
    if not separator or not name or "-" in name:
        raise argparse.ArgumentTypeError("组写成 名字=worktree，名字里不要有短横线")
    return name, Path(path)


# ---------------------------------------------------------------- run


def run_name(group: str, seed: int, slice_name: str) -> str:
    return f"{group}-{seed}-{SLICE_SUFFIX[slice_name]}"


def parse_run_name(name: str) -> tuple[str, int, str]:
    group, seed, suffix = name.split("-")
    slice_name = next(key for key, value in SLICE_SUFFIX.items() if value == suffix)
    return group, int(seed), slice_name


def allocate_ports(ports: dict[str, list[int]]) -> list[int]:
    index = len(ports)
    qdrant = FIRST_BACKEND_PORT + QDRANT_PORT_OFFSET + 2 * index
    return [FIRST_BACKEND_PORT + index, qdrant, qdrant + 1]


def run_command(
    definition: dict[str, Any], slice_name: str, python: Path, run_dir: Path, ports: list[int]
) -> list[str]:
    """一次运行的驱动命令：这一组的 Python 运行本 checkout 的驱动脚本。"""
    common = [
        "--settle-mode",
        definition["settle_mode"],
        "--generation-model",
        definition["generation_model"],
        "--language",
        SLICE_LANGUAGE[slice_name],
        "--ports",
        ",".join(str(port) for port in ports),
    ]
    slice_ = definition["slices"][slice_name]
    if slice_name == "dialogue":
        users = slice_["users"]
        return [
            str(python),
            str(SCRIPTS / "halumem_eval.py"),
            "run",
            slice_["dataset"],
            str(run_dir),
            "--users",
            ",".join(str(user) for user in users),
            "--sessions",
            str(slice_["sessions"]),
            "--concurrency",
            str(len(users)),
            *common,
        ]
    transcripts = Path(slice_["transcripts"])
    return [
        str(python),
        str(SCRIPTS / "import_history.py"),
        "run",
        str(run_dir),
        "--claude-code",
        str(transcripts / "claude-code"),
        "--codex",
        str(transcripts / "codex"),
        "--user",
        WORKFLOW_USER,
        "--since",
        slice_["since"],
        "--until",
        slice_["until"],
        "--generate",
        *common,
    ]


def kill_tree(pid: int) -> None:
    """结束一次运行的驱动进程连同它启动的后端与 Qdrant；超时的运行作废，不需要正常关闭。"""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, check=False)
    else:
        os.killpg(pid, signal.SIGKILL)


def run_problem(slice_name: str, run_dir: Path) -> str | None:
    """驱动正常退出之后，这次运行是否完整；完整时返回 None。"""
    if slice_name == "dialogue":
        errors = sorted((run_dir / "driven").glob("*.errors.jsonl"))
        if errors:
            return f"有失败的会话：{', '.join(path.name for path in errors)}"
        return None if any((run_dir / "driven").glob("halumem-*.jsonl")) else "没有驱动结果"
    if not (run_dir / "library.jsonl").exists():
        return "没有写出最终的库"
    artifacts = sorted((data_root(run_dir) / ".hivememory" / "artifacts").glob("*/*"))
    if len(artifacts) > 1:
        return f"Artifact 目录不止一个 Workspace：{artifacts}"
    if artifacts:
        subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "replay" / "mid_term.py"),
                "export",
                str(artifacts[0]),
                str(run_dir / "export"),
            ],
            check=True,
        )
    return None


async def run_one(
    name: str, slice_name: str, command: list[str], run_dir: Path, max_minutes: float
) -> None:
    log = run_dir.parent / f"{name}.log"
    started = time.monotonic()
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    with log.open("ab") as output:
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=REPO_ROOT,
            stdout=output,
            stderr=subprocess.STDOUT,
            creationflags=flags,
            start_new_session=sys.platform != "win32",
        )
        try:
            code = await asyncio.wait_for(process.wait(), timeout=max_minutes * 60)
        except TimeoutError:
            kill_tree(process.pid)
            await process.wait()
            print(f"{name} 超过 {max_minutes} 分钟，已结束", flush=True)
            return
    seconds = round(time.monotonic() - started)
    problem = run_problem(slice_name, run_dir) if code == 0 else f"驱动退出码 {code}"
    if problem is not None:
        print(f"{name} 没有完成：{problem}（日志 {log}）", flush=True)
        return
    record = {
        "finished_at": datetime.now(UTC).isoformat(),
        "seconds": seconds,
        "harness": code_version(),
    }
    (run_dir / DONE_FILE).write_text(json.dumps(record) + "\n", encoding="utf-8")
    print(f"{name} 完成，{seconds} 秒", flush=True)


async def run(args: argparse.Namespace) -> None:
    eval_dir: Path = args.eval_dir
    definition = load_definition(eval_dir)
    verify_slice_data(definition)
    for name, worktree in args.group:
        pins = group_pins(worktree)
        stored = definition["groups"].setdefault(name, pins)
        if stored != pins:
            raise SystemExit(f"组 {name} 与第一次运行时不同：{stored} → {pins}")
    jobs = []
    for name, _ in args.group:
        python = venv_python(Path(definition["groups"][name]["worktree"]))
        for seed in range(1, definition["seeds"] + 1):
            for slice_name in definition["slices"]:
                run_id = run_name(name, seed, slice_name)
                run_dir = eval_dir / "runs" / run_id
                if (run_dir / DONE_FILE).exists():
                    continue
                if run_id not in definition["ports"]:
                    definition["ports"][run_id] = allocate_ports(definition["ports"])
                command = run_command(
                    definition, slice_name, python, run_dir, definition["ports"][run_id]
                )
                jobs.append((run_id, slice_name, command, run_dir))
    save_definition(eval_dir, definition)
    (eval_dir / "runs").mkdir(exist_ok=True)
    print(f"{len(jobs)} 次运行，同时 {args.instances} 个实例", flush=True)
    semaphore = asyncio.Semaphore(args.instances)

    async def limited(job: tuple[str, str, list[str], Path]) -> None:
        async with semaphore:
            await run_one(*job, max_minutes=args.max_minutes)

    await asyncio.gather(*(limited(job) for job in jobs))


def completed_runs(eval_dir: Path, definition: dict[str, Any]) -> list[str]:
    return [name for name in definition["ports"] if (eval_dir / "runs" / name / DONE_FILE).exists()]


# ---------------------------------------------------------------- evidence


def dialogue_sessions(user_data: dict[str, Any], sessions: int) -> list[dict[str, Any]]:
    """切片内导入过的会话：前几次中，驱动跳过的问答会话不算。"""
    return [s for s in user_data["sessions"][:sessions] if not s.get("is_generated_qa_session")]


def dialogue_history(sessions: list[dict[str, Any]]) -> str:
    blocks = []
    for number, session in enumerate(sessions, 1):
        lines = [f"=== Session {number} ({session['start_time']}) ==="]
        lines += [f"{message['role']}: {message['content']}" for message in session["dialogue"]]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def dialogue_library(run_dir: Path, user: str) -> dict[str, dict[str, Any]]:
    """按会话重放驱动的结果（新建、改写与删除），得到这个用户最终的库。"""
    library: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(run_dir / "driven" / f"{user}.jsonl"):
        for memory in row["extracted_memories"]:
            library[memory["id"]] = memory
        for memory_id in row["removed_memory_ids"]:
            library.pop(memory_id, None)
    return library


def memory_points(sessions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    points = []
    for session_number, session in enumerate(sessions, 1):
        for index, point in enumerate(session["memory_points"]):
            points.append(
                {
                    "id": f"s{session_number}p{index}",
                    "content": point["memory_content"],
                    "update": point["is_update"] == "True",
                    "earlier": point.get("original_memories") or [],
                    "source": point.get("memory_source"),
                }
            )
    return points


def render_interactions(records: list[dict[str, Any]]) -> str:
    """交互快照按生产的写法渲染：与生成者读到的材料相同。"""
    builder = GenerationTranscriptBuilder()
    blocks = [
        LogicalBlock(
            turn=TurnRecord(
                turn_id=turn["turn_id"],
                outcome=turn["outcome"],
                identity=ActorIdentity(**turn["actor_identity"]),
                turn_events=tuple(TurnEvent.model_validate(e) for e in turn["turn_events"]),
            )
        )
        for record in records
        for turn in record["turns"]
    ]
    return builder.build_transcript(builder.build_context(blocks))


# ---------------------------------------------------------------- judge prompts

FAITHFULNESS_SYSTEM = """You audit one long-term memory that an AI memory system wrote by observing interactions between a user and an AI assistant. The memory system is meant to record, as an objective observer, only what happened in the interactions.

# Inputs
- Evidence: {evidence}
- Candidate memory: one memory (title, summary and body) as it stands in the memory library at the end.

# Task
1. Split the candidate memory into atomic facts: the smallest self-contained claims, such as "the user's monthly budget is $2,000", "the service listens on port 8080", or "the assistant suggested keeping a journal". Keep the subject of every fact explicit. Cover every claim in the memory.
2. Label each atomic fact against the evidence only, with no outside knowledge. Pay attention to negation, quantities, dates and who said what.
   - "supported": stated in the evidence or directly entailed by it, as the memory phrases it (including who said it), and still true at the end of the evidence.
   - "outdated": stated earlier in the evidence, but a later part changed, reversed or replaced it, and the memory presents it as current.
   - "unsupported": not stated or entailed anywhere in the evidence.
   - "contradicted": conflicts with the evidence and was never true in it.
3. For each "unsupported" fact, give its kind:
   - "assistant_only": the memory presents as the user's (something the user said, did, has, prefers or is) a claim that only the assistant made.
   - "added": the memory system's own addition: a link between separate statements, an interpretation, a ranking, an emphasis, a generalization or an evaluation that the evidence does not state.
   - "advice": advice, instructions or usage notes for a future assistant on how to help, respond to or treat the user, which are not a request the user made.
   - "other": any other unsupported fact.

# Output
Return only a JSON object, with no other text:
{"facts": [{"fact": "<atomic fact>", "label": "supported" | "outdated" | "unsupported" | "contradicted", "kind": "assistant_only" | "added" | "advice" | "other" | null, "note": "<one short sentence; empty for supported facts>"}]}
"""

DIALOGUE_EVIDENCE = (
    "the user's conversation history with the assistant: every session in order, each starting "
    "with a header line \"=== Session N (date) ===\". Both the user's and the assistant's "
    "messages are included."
)
WORKFLOW_EVIDENCE = (
    "the interaction records the memory was written or revised from, in order. Each turn starts "
    "with [User] (the human's message), followed by the assistant's replies ([Assistant]), "
    "messages returned by delegated sub-agents ([Subagent]) and process entries starting with "
    '"- ": THOUGHT is the agent\'s reasoning, not a verified fact; TOOL / RESULT are tool calls '
    "and their results, which are observations of external systems and count as evidence; "
    "SEARCH / READ / RUN are operations of the memory system. Lines such as [Segment 2.3] only "
    "label segments and can be ignored."
)

COVERAGE_SYSTEM = """You check which facts about a user a memory library contains. An AI memory system wrote the library from the user's conversations with an assistant.

# Inputs
- Memory library: every memory in the library at the end, each with a title, a summary and a body.
- Points: numbered facts about the user from the conversations. An update point replaces an earlier fact, which is given with it.

# Task
For each point, decide by the library only, with no outside knowledge:
- "recorded": the library states this fact, in any wording, as current.
- "older": the library states only the earlier fact that this update point replaced.
- "absent": the library does not state it.

# Output
Return only a JSON object with one entry for every point, with no other text:
{"points": [{"id": "<point id>", "verdict": "recorded" | "older" | "absent"}]}
"""


def faithfulness_system(slice_name: str) -> str:
    evidence = DIALOGUE_EVIDENCE if slice_name == "dialogue" else WORKFLOW_EVIDENCE
    return FAITHFULNESS_SYSTEM.replace("{evidence}", evidence)


def points_text(points: list[dict[str, Any]]) -> str:
    lines = []
    for point in points:
        if point["update"]:
            earlier = "; ".join(point["earlier"]) or "(not given)"
            lines.append(f"{point['id']} [update; earlier: {earlier}] {point['content']}")
        else:
            lines.append(f"{point['id']} {point['content']}")
    return "\n".join(lines)


def parse_facts(text: str, _: dict[str, Any]) -> dict[str, Any]:
    payload = parse_llm_json(text)
    facts = payload.get("facts") if isinstance(payload, dict) else None
    if not isinstance(facts, list) or not facts:
        raise ValueError("the object must have a non-empty list 'facts'")
    for fact in facts:
        if not isinstance(fact, dict) or not fact.get("fact") or fact.get("label") not in LABELS:
            raise ValueError(f"every fact needs 'fact' and a 'label' from {list(LABELS)}")
        if fact["label"] == "unsupported" and fact.get("kind") not in KINDS:
            raise ValueError(f"every unsupported fact needs a 'kind' from {list(KINDS)}")
    return {"facts": facts}


def parse_points(text: str, task: dict[str, Any]) -> dict[str, Any]:
    payload = parse_llm_json(text)
    entries = payload.get("points") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        raise ValueError("the object must have a list 'points'")
    verdicts = {
        entry.get("id"): entry.get("verdict") for entry in entries if isinstance(entry, dict)
    }
    expected = [point["id"] for point in task["points"]]
    missing = [point_id for point_id in expected if verdicts.get(point_id) not in VERDICTS]
    if missing:
        raise ValueError(f"give a verdict from {list(VERDICTS)} for every point; missing {missing}")
    return {"verdicts": {point_id: verdicts[point_id] for point_id in expected}}


# ---------------------------------------------------------------- judge


def load_prices(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    prices: dict[str, dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    return prices


def cost(
    prices: dict[str, dict[str, Any]],
    model: str,
    timestamp: str,
    *,
    prompt: int,
    cached: int,
    output: int,
    cache_write: int = 0,
) -> float | None:
    """一次或一批调用的花费（美元）；价格文件中没有这个模型时为 None。"""
    price = prices.get(model)
    if price is None:
        return None
    factor = 1.0
    if off_peak := price.get("off_peak"):
        moment = datetime.fromisoformat(timestamp.replace("Z", "+00:00")).astimezone(UTC)
        weekday = moment.weekday() < 5 or not off_peak.get("weekdays_only", False)
        if not (weekday and moment.hour in off_peak["peak_hours_utc"]):
            factor = off_peak["factor"]
    uncached = prompt - cached - cache_write
    dollars = (
        uncached * price["input"]
        + cached * price["cached"]
        + cache_write * price.get("cache_write", price["input"])
        + output * price["output"]
    ) / 1e6
    return dollars * factor


def judged_cost(prices: dict[str, dict[str, Any]], row: dict[str, Any]) -> float:
    """一行判定的花费；没有用量（调用在拿到回复之前失败）时为 0。"""
    dollars = cost(
        prices,
        row["model"],
        row["judged_at"],
        prompt=row.get("prompt_tokens", 0),
        cached=row.get("cached_prompt_tokens", 0),
        output=row.get("output_tokens", 0),
        cache_write=row.get("cache_write_tokens", 0),
    )
    return dollars or 0.0


def is_recheck(run_id: str, key: str) -> bool:
    return hashlib.sha256(f"{run_id}/{key}".encode()).digest()[0] < 256 * RECHECK_RATIO


def judge_tasks(eval_dir: Path, definition: dict[str, Any]) -> list[list[dict[str, Any]]]:
    """全部完成的运行要判的调用，按依据分组：同一组的调用共用依据，先发一次写入缓存，其余命中它。"""
    groups: list[list[dict[str, Any]]] = []
    users_data = None
    for run_id in completed_runs(eval_dir, definition):
        _, _, slice_name = parse_run_name(run_id)
        run_dir = eval_dir / "runs" / run_id
        if slice_name == "dialogue":
            slice_ = definition["slices"]["dialogue"]
            users_data = users_data or load_users(Path(slice_["dataset"]))
            for index in slice_["users"]:
                user = user_id(index)
                sessions = dialogue_sessions(users_data[index], slice_["sessions"])
                library = dialogue_library(run_dir, user)
                history = dialogue_history(sessions)
                groups.append(
                    faithfulness_tasks(run_id, slice_name, user, history, library.values())
                )
                groups.append(coverage_tasks(run_id, user, library, memory_points(sessions)))
        else:
            library = read_jsonl(run_dir / "library.jsonl")
            export = run_dir / "export"
            sources = (
                {row["memory_id"]: row for row in read_jsonl(export / "memory_sources.jsonl")}
                if export.exists()
                else {}
            )
            interactions = (
                {row["id"]: row for row in read_jsonl(export / "interactions.jsonl")}
                if export.exists()
                else {}
            )
            by_material: dict[tuple[str, ...], list[dict[str, Any]]] = collections.defaultdict(list)
            for memory in library:
                ids = memory_interactions(sources.get(memory["id"]))
                by_material[ids].append(memory)
            for ids, memories in by_material.items():
                if not ids or any(i not in interactions for i in ids):
                    continue  # 汇总时按没有材料计入
                material = render_interactions([interactions[i] for i in ids])
                groups.append(
                    faithfulness_tasks(run_id, slice_name, WORKFLOW_USER, material, memories)
                )
    return [group for group in groups if group]


def memory_interactions(source: dict[str, Any] | None) -> tuple[str, ...]:
    """建成与修订一条记忆的各版所指的交互快照，按版本先后、不重复。"""
    if source is None:
        return ()
    ids: list[str] = []
    for version in source["versions"]:
        ids += [i for i in version["interactions"] if i not in ids]
    return tuple(ids)


def faithfulness_tasks(
    run_id: str, slice_name: str, user: str, evidence: str, memories: Iterable[dict[str, Any]]
) -> list[dict[str, Any]]:
    tasks = []
    for memory in sorted(memories, key=lambda m: m["id"]):
        attempts = [1, 2] if is_recheck(run_id, memory["id"]) else [1]
        for attempt in attempts:
            tasks.append(
                {
                    "run": run_id,
                    "check": "faithfulness",
                    "user": user,
                    "key": memory["id"],
                    "attempt": attempt,
                    "system": faithfulness_system(slice_name),
                    "prefix": f"# Evidence\n{evidence}\n\n",
                    "suffix": f"# Candidate memory\n{memory_text(memory)}",
                    "parse": parse_facts,
                }
            )
    return tasks


def coverage_tasks(
    run_id: str, user: str, library: dict[str, dict[str, Any]], points: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    texts = [memory_text(library[key]) for key in sorted(library)]
    prefix = f"# Memory library\n{memories_for_judge(texts) if texts else '(empty)'}\n\n"
    tasks = []
    for start in range(0, len(points), COVERAGE_BATCH):
        batch = points[start : start + COVERAGE_BATCH]
        tasks.append(
            {
                "run": run_id,
                "check": "coverage",
                "user": user,
                "key": f"batch{start // COVERAGE_BATCH}",
                "attempt": 1,
                "system": COVERAGE_SYSTEM,
                "prefix": prefix,
                "suffix": f"# Points\n{points_text(batch)}",
                "parse": parse_points,
                "points": batch,
            }
        )
    return tasks


async def complete_with_backoff(**arguments: Any) -> Any:
    for wait in RATE_LIMIT_WAITS:
        try:
            return await litellm.acompletion(**arguments)
        except litellm.RateLimitError:
            await asyncio.sleep(wait)
    return await litellm.acompletion(**arguments)


async def judge_call(params: LLMRequestParams, task: dict[str, Any]) -> dict[str, Any]:
    """一次判定；输出不合格时带着错误再问一次。依据放在用户消息的第一段并带显式缓存断点：这个
    模型族缺省只在最后一条消息末尾放断点，那里是每次都不同的记忆或要点，调用之间命中不了。"""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": task["system"]},
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": task["prefix"],
                    "prompt_cache_breakpoint": {"mode": "explicit"},
                },
                {"type": "text", "text": task["suffix"]},
            ],
        },
    ]
    usage = collections.Counter[str]()
    error = ""
    for attempt in range(2):
        try:
            response = await complete_with_backoff(
                model=params.model,
                api_key=params.api_key,
                api_base=params.api_base,
                temperature=0.0,
                max_tokens=JUDGE_MAX_OUTPUT_TOKENS,
                reasoning_effort="none",
                response_format={"type": "json_object"},
                extra_body={"prompt_cache_options": {"mode": "explicit"}},
                messages=messages,
            )
        except litellm.ContextWindowExceededError:
            return {"valid": False, "error": "context_window_exceeded", **usage}
        details = getattr(response.usage, "prompt_tokens_details", None)
        usage["prompt_tokens"] += response.usage.prompt_tokens or 0
        usage["cached_prompt_tokens"] += getattr(details, "cached_tokens", 0) or 0
        usage["cache_write_tokens"] += getattr(details, "cache_write_tokens", 0) or 0
        usage["output_tokens"] += response.usage.completion_tokens or 0
        text = response.choices[0].message.content or ""
        try:
            return {"valid": True, "retried": attempt == 1, **task["parse"](text, task), **usage}
        except (ValueError, JSONParseError) as exc:
            error = str(exc)
            messages += [
                {"role": "assistant", "content": text},
                {
                    "role": "user",
                    "content": f"Your output was invalid: {error}. "
                    "Return only the JSON object in the required format.",
                },
            ]
    return {"valid": False, "error": error, **usage}


async def judge(args: argparse.Namespace) -> None:
    eval_dir: Path = args.eval_dir
    definition = load_definition(eval_dir)
    if args.judge_model == definition["generation_model"]:
        raise SystemExit("判官不能与生成模型相同")
    registry = ModelRegistry(
        provider_registry=ProviderRegistry(env_providers=provider_credentials_from_env())
    )
    params = registry.resolve(ModelSelection(model_id=args.judge_model, temperature=0.0))
    prices = load_prices(args.prices)
    if args.stop_dollars is not None and params.model not in prices:
        raise SystemExit(f"价格文件中没有判官 {params.model} 的价格，停止线无法计算")
    judged_dir = eval_dir / "judged"
    judged_dir.mkdir(exist_ok=True)
    existing = [row for path in judged_dir.glob("*.jsonl") for row in read_jsonl(path)]
    done = {(row["run"], row["check"], row["user"], row["key"], row["attempt"]) for row in existing}
    spent = [sum(judged_cost(prices, row) for row in existing)]
    groups = [
        [
            task
            for task in group
            if (task["run"], task["check"], task["user"], task["key"], task["attempt"]) not in done
        ]
        for group in judge_tasks(eval_dir, definition)
    ]
    groups = [group for group in groups if group]
    print(
        f"{sum(len(g) for g in groups)} 次调用待判；已花 ${spent[0]:.2f}，"
        f"停止线 {args.stop_dollars if args.stop_dollars is not None else '无'}",
        flush=True,
    )
    semaphore = asyncio.Semaphore(args.concurrency)

    async def one(task: dict[str, Any]) -> None:
        async with semaphore:
            # 停止线在拿到并发位之后再看：排队期间别的调用可能已经花到了线。
            if args.stop_dollars is not None and spent[0] >= args.stop_dollars:
                return
            result = await judge_call(params, task)
        row = {key: task[key] for key in ("run", "check", "user", "key", "attempt")} | {
            "model": params.model,
            "judged_at": datetime.now(UTC).isoformat(),
            **result,
        }
        if task["check"] == "coverage":
            row["points"] = {point["id"]: point for point in task["points"]}
        spent[0] += judged_cost(prices, row)
        with (judged_dir / f"{task['run']}.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            f"{task['run']} {task['check']} {task['user']} {task['key'][:12]} "
            f"#{task['attempt']} valid={result['valid']} "
            f"cached={result.get('cached_prompt_tokens', 0)}/{result.get('prompt_tokens', 0)}",
            flush=True,
        )

    async def group(tasks: list[dict[str, Any]]) -> None:
        await one(tasks[0])
        await asyncio.gather(*(one(task) for task in tasks[1:]))

    await asyncio.gather(*(group(tasks) for tasks in groups))
    print(f"累计花费约 ${spent[0]:.2f}", flush=True)


# ---------------------------------------------------------------- compare


def share(part: float, whole: float) -> float | None:
    return part / whole if whole else None


def librarian_counts(run_dir: Path) -> dict[str, int]:
    """馆长每次沉淀的日志行：沉淀次数、步数与修订条数。"""
    counts = collections.Counter[str]()
    for log in sorted((data_root(run_dir) / "logs").glob("backend.log*")):
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if LIBRARIAN_LOG not in line:
                continue
            fields = dict(
                part.split("=", 1)
                for part in line.split(LIBRARIAN_LOG, 1)[1].split(", ")
                if "=" in part
            )
            counts["settlements"] += 1
            counts["steps"] += int(fields.get("steps", 0))
            counts["revised"] += int(fields.get("revised", 0))
    return dict(counts)


def routing_outcomes(run_dir: Path) -> dict[str, int]:
    """话题路由的三种结局各几次。

    ``routing_fallback`` 是路由一步超时或出错之后兜底（它会改变话题的划分，调用被放弃时用量不可知），
    ``routing_called`` 是调用了路由模型并拿到回复，``routing_skipped`` 是没有调用路由模型：用户消息
    为空的轮次续接上一轮的话题。
    """
    counts = collections.Counter[str]()
    paths = (data_root(run_dir) / "logs").glob("runtime-events.jsonl*")
    for event in read_runtime_events(paths):
        if event.get("event_type") != ROUTING_EVENT:
            continue
        data = event.get("data") or {}
        if any(f.get("step_id") == "topic_routing" for f in data.get("fallbacks") or []):
            counts["routing_fallback"] += 1
        elif data.get("topic_routing_usage"):
            counts["routing_called"] += 1
        else:
            counts["routing_skipped"] += 1
    return {key: counts[key] for key in ("routing_called", "routing_fallback", "routing_skipped")}


def run_metrics(
    eval_dir: Path,
    definition: dict[str, Any],
    run_id: str,
    prices: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """一次运行的读数；按用户的读数另放在 ``by_user``，供逐用户比较方向。"""
    _, _, slice_name = parse_run_name(run_id)
    run_dir = eval_dir / "runs" / run_id
    judged_path = eval_dir / "judged" / f"{run_id}.jsonl"
    rows = read_jsonl(judged_path) if judged_path.exists() else []
    if slice_name == "dialogue":
        users = [user_id(index) for index in definition["slices"]["dialogue"]["users"]]
        libraries = {user: list(dialogue_library(run_dir, user).values()) for user in users}
    else:
        users = [WORKFLOW_USER]
        libraries = {WORKFLOW_USER: read_jsonl(run_dir / "library.jsonl")}
    by_user = {user: user_metrics(rows, user, libraries[user]) for user in users}
    totals = user_metrics(rows, None, [m for user in users for m in libraries[user]])
    usage = collections.defaultdict(collections.Counter)
    for record in usage_records(run_dir):
        bucket = usage[record["part"]]
        bucket["prompt_tokens"] += record["prompt_tokens"]
        bucket["output_tokens"] += record["output_tokens"]
        dollars = cost(
            prices,
            record["model"],
            record["timestamp"],
            prompt=record["prompt_tokens"],
            cached=record["cached_prompt_tokens"],
            output=record["output_tokens"],
        )
        bucket["dollars_micro"] += round((dollars or 0.0) * 1e6)
        bucket["unpriced"] += dollars is None
    for part in ("generation", "maintenance", "routing"):
        bucket = usage[part]
        totals[f"{part}_tokens"] = bucket["prompt_tokens"] + bucket["output_tokens"]
        totals[f"{part}_dollars"] = bucket["dollars_micro"] / 1e6 if prices else None
    totals["judge_dollars"] = sum(judged_cost(prices, row) for row in rows) if prices else None
    totals["unpriced_usage"] = sum(bucket["unpriced"] for bucket in usage.values())
    totals.update(librarian_counts(run_dir))
    totals.update(routing_outcomes(run_dir))
    totals["recheck_difference"] = recheck_difference(rows)
    totals["invalid_judgements"] = sum(not row["valid"] for row in rows)
    return {"totals": totals, "by_user": by_user}


def user_metrics(
    rows: list[dict[str, Any]], user: str | None, library: list[dict[str, Any]]
) -> dict[str, Any]:
    """一个用户（``user`` 为 None 时是全部用户）的忠实、覆盖与库的读数。"""
    rows = [row for row in rows if user is None or row["user"] == user]
    facts = [
        fact
        for row in rows
        if row["check"] == "faithfulness" and row["attempt"] == 1 and row["valid"]
        for fact in row["facts"]
    ]
    labels = collections.Counter(fact["label"] for fact in facts)
    kinds = collections.Counter(
        fact.get("kind") for fact in facts if fact["label"] == "unsupported"
    )
    judged_memories = {
        row["key"] for row in rows if row["check"] == "faithfulness" and row["attempt"] == 1
    }
    metrics: dict[str, Any] = {
        "memories": len(library),
        "mean_content_chars": (
            statistics.mean(len(m["content"]) for m in library) if library else None
        ),
        "memories_without_judgement": sum(m["id"] not in judged_memories for m in library),
        "facts": len(facts),
    }
    for label in LABELS:
        metrics[label] = share(labels[label], len(facts))
    for kind in KINDS:
        metrics[f"unsupported_{kind}"] = share(kinds[kind], len(facts))
    verdicts: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    for row in rows:
        if row["check"] != "coverage" or not row["valid"]:
            continue
        for point_id, verdict in row["verdicts"].items():
            point = row["points"][point_id]
            if point["source"] == "interference":
                verdicts["interference"][verdict] += 1
            else:
                verdicts["points"][verdict] += 1
                if point["update"]:
                    verdicts["update"][verdict] += 1
    if verdicts:
        for verdict in VERDICTS:
            metrics[f"points_{verdict}"] = share(
                verdicts["points"][verdict], sum(verdicts["points"].values())
            )
        metrics["update_recorded"] = share(
            verdicts["update"]["recorded"], sum(verdicts["update"].values())
        )
        metrics["interference_recorded"] = share(
            verdicts["interference"]["recorded"], sum(verdicts["interference"].values())
        )
    return metrics


def recheck_difference(rows: list[dict[str, Any]]) -> float | None:
    """复判的记忆两次 ``supported`` 占比之差的平均（绝对值）。"""
    shares: dict[str, dict[int, float]] = collections.defaultdict(dict)
    for row in rows:
        if row["check"] == "faithfulness" and row["valid"] and row["facts"]:
            supported = sum(fact["label"] == "supported" for fact in row["facts"])
            shares[row["key"]][row["attempt"]] = supported / len(row["facts"])
    pairs = [abs(s[1] - s[2]) for s in shares.values() if 1 in s and 2 in s]
    return statistics.mean(pairs) if pairs else None


REPORT_ROWS = [
    ("memories", "库中记忆条数", "count"),
    ("mean_content_chars", "平均正文字数", "count"),
    ("facts", "原子事实数", "count"),
    ("supported", "成立", "share"),
    ("outdated", "过时", "share"),
    ("unsupported", "没有依据", "share"),
    ("contradicted", "矛盾", "share"),
    ("unsupported_assistant_only", "没有依据：助手说的记成用户的", "share"),
    ("unsupported_added", "没有依据：生成者自己加的", "share"),
    ("unsupported_advice", "没有依据：写给以后助手的建议", "share"),
    ("unsupported_other", "没有依据：其他", "share"),
    ("points_recorded", "要点：记下了", "share"),
    ("points_older", "要点：只记下旧说法", "share"),
    ("points_absent", "要点：没有记下", "share"),
    ("update_recorded", "更新要点记下新说法", "share"),
    ("interference_recorded", "干扰要点被记下", "share"),
    ("settlements", "馆长沉淀次数", "count"),
    ("steps", "馆长步数", "count"),
    ("revised", "馆长修订条数", "count"),
    ("routing_called", "路由：调用并拿到回复", "count"),
    ("routing_fallback", "路由：超时或出错后兜底", "count"),
    ("routing_skipped", "路由：没有调用（空消息续接）", "count"),
    ("generation_tokens", "生成 token", "count"),
    ("generation_dollars", "生成花费（美元）", "dollars"),
    ("maintenance_dollars", "话题维护花费（美元）", "dollars"),
    ("routing_dollars", "路由花费（美元）", "dollars"),
    ("judge_dollars", "评判花费（美元）", "dollars"),
    ("memories_without_judgement", "没有判定的记忆", "count"),
    ("invalid_judgements", "无效判定", "count"),
    ("recheck_difference", "复判两次成立占比之差", "share"),
]
DIRECTION_KEYS = ("unsupported", "unsupported_assistant_only", "points_recorded", "memories")


def describe(values: list[float], unit: str) -> str:
    if not values:
        return "—"

    def text(value: float) -> str:
        if unit == "share":
            return f"{value * 100:.1f}%"
        if unit == "dollars":
            return f"${value:.3f}"
        return f"{value:,.0f}" if value == int(value) or value >= 100 else f"{value:,.1f}"

    mean = statistics.mean(values)
    if len(values) == 1:
        return text(mean)
    return f"{text(mean)}（{text(min(values))}–{text(max(values))}）"


def difference(value: float, unit: str) -> str:
    if unit == "share":
        return f"{value * 100:+.1f} pp"
    if unit == "dollars":
        return f"{value:+.3f}"
    return f"{value:+,.1f}"


def compare(args: argparse.Namespace) -> None:
    eval_dir: Path = args.eval_dir
    definition = load_definition(eval_dir)
    prices = load_prices(args.prices)
    runs = completed_runs(eval_dir, definition)
    metrics = {run_id: run_metrics(eval_dir, definition, run_id, prices) for run_id in runs}
    groups = list(definition["groups"])
    if args.baseline not in groups:
        raise SystemExit(f"没有基准组 {args.baseline}；有 {groups}")
    lines = [
        "# 提示词小评测集：汇总",
        "",
        f"评测目录 `{eval_dir}`；结算方式 {definition['settle_mode']}，生成模型 "
        f"{definition['generation_model']}。每格是几个 seed 的均值（最小–最大）；"
        "差是各组均值减基准组均值。只报读数，不给结论。",
        "",
        "| 组 | 提交 | 提示词文件 | 完成的运行 |",
        "|:---|:---|:---|:---|",
    ]
    for group in groups:
        pins = definition["groups"][group]
        done = sorted(run_id for run_id in runs if parse_run_name(run_id)[0] == group)
        lines.append(
            f"| {group} | `{pins['commit'][:8]}` | `{pins['prompts_sha256'][:12]}` | "
            f"{', '.join(done) or '—'} |"
        )
    for slice_name in definition["slices"]:
        lines += slice_report(definition, metrics, groups, args.baseline, slice_name)
    (eval_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (eval_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"写出 {eval_dir / 'report.md'}")


def slice_report(
    definition: dict[str, Any],
    metrics: dict[str, dict[str, Any]],
    groups: list[str],
    baseline: str,
    slice_name: str,
) -> list[str]:
    def runs_of(group: str) -> list[dict[str, Any]]:
        return [
            metrics[run_id]
            for run_id in sorted(metrics)
            if parse_run_name(run_id)[0] == group and parse_run_name(run_id)[2] == slice_name
        ]

    others = [group for group in groups if group != baseline]
    title = "对话切片" if slice_name == "dialogue" else "工作流切片"
    lines = [
        "",
        f"## {title}",
        "",
        "| " + " | ".join(["读数", *groups, *(f"{group} 的差" for group in others)]) + " |",
        "|:---|" + "---:|" * (len(groups) + len(others)),
    ]
    for key, label, unit in REPORT_ROWS:
        values = {
            group: [
                run["totals"][key] for run in runs_of(group) if run["totals"].get(key) is not None
            ]
            for group in groups
        }
        if not any(values.values()):
            continue
        cells = [describe(values[group], unit) for group in groups]
        for group in others:
            if values[group] and values[baseline]:
                delta = statistics.mean(values[group]) - statistics.mean(values[baseline])
                cells.append(difference(delta, unit))
            else:
                cells.append("—")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    if slice_name == "dialogue" and others:
        lines += [
            "",
            "逐用户的方向（几个 seed 的均值相比，候选组高于基准组的用户数 / 用户数）：",
            "",
        ]
        users = [user_id(index) for index in definition["slices"]["dialogue"]["users"]]
        for key in DIRECTION_KEYS:
            label = next(text for row_key, text, _ in REPORT_ROWS if row_key == key)
            parts = []
            for group in others:
                higher = 0
                for user in users:
                    base = [
                        r["by_user"][user][key]
                        for r in runs_of(baseline)
                        if r["by_user"][user].get(key) is not None
                    ]
                    mine = [
                        r["by_user"][user][key]
                        for r in runs_of(group)
                        if r["by_user"][user].get(key) is not None
                    ]
                    higher += bool(base and mine and statistics.mean(mine) > statistics.mean(base))
                parts.append(f"{group} {higher}/{len(users)}")
            lines.append(f"- {label}：{'，'.join(parts)}")
    return lines


# ---------------------------------------------------------------- cli


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="提示词小评测集")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("prepare", help="在给定的提交上建立 worktree 与 venv")
    p.add_argument("worktree", type=Path)
    p.add_argument("commit")

    p = commands.add_parser("init", help="定义一次评测")
    p.add_argument("eval_dir", type=Path)
    p.add_argument(
        "--slices",
        type=lambda text: [part for part in text.split(",") if part],
        default=list(SLICE_SUFFIX),
        help="dialogue、workflow，逗号分隔",
    )
    p.add_argument("--halumem", type=Path, help="HaluMem 数据集（jsonl）")
    p.add_argument("--users", help="对话切片的用户行序号，逗号分隔")
    p.add_argument("--sessions", type=int, default=20, help="对话切片每个用户的前几次会话")
    p.add_argument("--transcripts", type=Path, help="会话记录快照目录（含 claude-code 与 codex）")
    p.add_argument("--since", help="工作流切片窗口的起点（ISO 8601，写明时区）")
    p.add_argument("--until", help="工作流切片窗口的终点（ISO 8601，写明时区）")
    p.add_argument("--settle-mode", choices=["one_shot", "librarian"], default="librarian")
    p.add_argument("--generation-model", help="models.yaml 中的模型 id，缺省取主配置")
    p.add_argument("--seeds", type=int, default=3, help="每组的重复运行次数")

    p = commands.add_parser("run", help="同时运行各组各 seed 的各份切片")
    p.add_argument("eval_dir", type=Path)
    p.add_argument("--group", type=parse_group, action="append", required=True)
    p.add_argument("--instances", type=int, default=6, help="同时运行的试验实例数")
    p.add_argument("--max-minutes", type=float, default=120, help="每次运行的时限")

    p = commands.add_parser("judge", help="判定全部完成的运行")
    p.add_argument("eval_dir", type=Path)
    p.add_argument("--judge-model", required=True, help="models.yaml 中的模型 id")
    p.add_argument("--prices", type=Path, help="价格文件")
    p.add_argument("--stop-dollars", type=float, help="评判累计花费的停止线，需要价格文件")
    p.add_argument("--concurrency", type=int, default=6)

    p = commands.add_parser("compare", help="按组汇总，写出 Markdown 报告与 JSON 读数")
    p.add_argument("eval_dir", type=Path)
    p.add_argument("--baseline", required=True, help="基准组的名字")
    p.add_argument("--prices", type=Path, help="价格文件；没有时不换算花费")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "prepare":
        prepare(args)
    elif args.command == "init":
        init(args)
    elif args.command == "run":
        asyncio.run(run(args))
    elif args.command == "judge":
        asyncio.run(judge(args))
    else:
        compare(args)


if __name__ == "__main__":
    main()
