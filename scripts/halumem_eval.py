"""在 HaluMem 上评测记忆生成：驱动一个试验实例逐次会话写入记忆，按官方协议判分并汇总。

HaluMem 先由记忆要点生成对话，要点就是标准答案。官方协议逐次会话进行：导入一次会话的对话，
取出系统在这次会话里写出的记忆，再对每条更新要点以其内容检索前 10 条记忆；判分有三类，
每次调用一个评判模型：

- 完整度：每条不走更新评测的要点一次，看它在这次写出的记忆里有没有；干扰要点也判，用来
  计算“不记干扰”；
- 准确度：每条写出的记忆一次，对照本次对话与非干扰要点，看有没有编造；
- 更新：每条有检索结果的更新要点一次，看检索到的记忆是否改对。

另有一种官方协议之外的判法 ``library``：每次会话的全部要点逐批对照这次会话结束时的库（按驱动
记下的新建、改写与删除重建），记为记下了、只记下被它取代的旧说法或没有记下。它与官方的完整度
都按时间锚定，要点只在它还有效的时候判；区别在于看库而不是只看这次写出的记忆：已经记下的事实，
之后的会话没有重写，仍然算记下。

问答与依赖日期的题不在这里；对话按轮导入，不带原始时间。

子命令：

- ``prompts``：从官方评测代码 ``eval/eval_tools.py`` 中取出三份评判提示词的原文，写成文本文件；
  只解析源码，不执行。数据与提示词的许可是 CC BY-NC-ND，只在本机使用，不进仓库；
- ``run``：建立（或续用）一个试验实例，逐个用户、按顺序逐次会话导入、结算、取出写出的记忆，
  并为更新要点检索；结果写到 ``<run>/driven/<用户>.jsonl``，一次会话一行。导入按外部标识
  去重，中断后再运行会从最后一个完成的会话之后继续；
- ``judge``：按官方协议判分，结果写到 ``<run>/judged.jsonl``，可以续跑；评判模型不能与这次
  运行的生成模型相同；随机抽一部分调用再判一次，记下两次是否一致；``--kinds`` 只判其中几种；
- ``report``：按官方的口径汇总指标，在运行目录写出一份 Markdown 报告与一份 JSON 指标；可以把
  几次运行并排，并向结果账本追加一条。

用户在数据集中按行序编号，试验实例中的用户 id 为 ``halumem-<编号>``，每个用户有自己的
Workspace。生成模型与结算方式写在试验实例的配置里，评判模型按开发 checkout 的
``configs/models.yaml`` 解析，凭证来自 ``configs/providers.secrets.yaml`` 与 ``.env``。

典型用法（试跑：1 个用户的前 10 次会话）::

    python scripts/halumem_eval.py prompts path/to/eval_tools.py .hivememory/lab/datasets/halumem/prompts
    python scripts/halumem_eval.py run .hivememory/lab/datasets/halumem/HaluMem-Medium.jsonl \\
        .hivememory/lab/<主题>/<版本>/one-shot --users 15 --sessions 10 --settle-mode one_shot
    python scripts/halumem_eval.py judge .hivememory/lab/datasets/halumem/HaluMem-Medium.jsonl \\
        .hivememory/lab/<主题>/<版本>/one-shot --prompts .hivememory/lab/datasets/halumem/prompts \\
        --judge-model gpt-6-luna --reasoning-effort none
    python scripts/halumem_eval.py report .hivememory/lab/<主题>/<版本>/one-shot
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import collections
import hashlib
import json
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import openai
from replay.common import gather_limited, read_jsonl
from trial_instance import (
    InstanceEndpoints,
    TrialInstanceError,
    add_spec_arguments,
    create,
    list_memories,
    load_spec,
    management_headers,
    run_instance,
    settle_and_drain,
    spec_from_args,
    usage_records,
)

from hivememory.config.app import provider_credentials_from_env
from hivememory.core.models.model_definition import ModelSelection
from hivememory.infrastructure.llm.base import LLMRequestParams

# litellm 经 HiveMemory 的服务模块导入：它在导入之前关掉 litellm 把 .env 写进进程环境的那一步。
from hivememory.infrastructure.llm.litellm_service import litellm
from hivememory.system.model_registry import ModelRegistry
from hivememory.system.provider_registry import ProviderRegistry
from hivememory.utils.json_parser import JSONParseError, parse_llm_json

SOURCE = "halumem"

# 官方评测代码中三份评判提示词的变量名，与本脚本使用的文件名。
PROMPT_NAMES = {
    "integrity": "EVALUATION_PROMPT_FOR_MEMORY_INTEGRITY",
    "accuracy": "EVALUATION_PROMPT_FOR_MEMORY_ACCURACY",
    "update": "EVALUATION_PROMPT_FOR_UPDATE_MEMORY",
}

# 连接器为路由交出的之前几轮，与 harness 插件相同。
RECENT_TURNS = 3
# 官方协议以更新要点的内容检索前 10 条记忆。
UPDATE_SEARCH_LIMIT = 10

IMPORT_ATTEMPTS = 4

# 抽样再判一次的比例，用来估计评判的稳定性。
RECHECK_RATIO = 0.1

OFFICIAL_KINDS = ("integrity", "accuracy", "update")
# ``library`` 判法一次调用判几条要点，以及它的三种结果。
LIBRARY_BATCH = 20
LIBRARY_VERDICTS = ("recorded", "older", "absent")
LIBRARY_PROMPT = """You check which facts about a user a memory library contains. An AI memory system wrote the library from the user's conversations with an assistant.

# Inputs
- Memory library: every memory in the library right after the conversation session that the points come from, each with a title, a summary and a body.
- Points: numbered facts about the user from that session. An update point replaces an earlier fact, which is given with it.

# Task
For each point, decide by the library only, with no outside knowledge:
- "recorded": the library states this fact, in any wording, as current.
- "older": the library states only the earlier fact that this update point replaced.
- "absent": the library does not state it.

# Output
Return only a JSON object with one entry for every point, with no other text:
{{"points": [{{"id": "<point id>", "verdict": "recorded" | "older" | "absent"}}]}}

# Memory library
{memories}

# Points
{points}
"""


def user_id(index: int) -> str:
    return f"halumem-{index:02d}"


def load_users(dataset: Path) -> list[dict[str, Any]]:
    return read_jsonl(dataset)


def memory_text(memory: dict[str, Any]) -> str:
    """一条记忆交给评判的文本：标题、摘要与正文。"""
    return f"{memory['title']}\n{memory['summary']}\n{memory['content']}"


def memories_for_judge(texts: list[str]) -> str:
    """多条记忆交给评判的文本：逐条编号，条与条之间空一行。

    官方评分器每条记忆一行、以换行拼接。HiveMemory 的记忆是多行长文，正文里也常有空行，
    只靠换行或空行分不出一条在哪里结束；编号让评判看得出哪几行属于同一条记忆。
    """
    return "\n\n".join(f"[{number}] {text}" for number, text in enumerate(texts, 1))


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl_if_exists(path: Path) -> list[dict[str, Any]]:
    return read_jsonl(path) if path.is_file() else []


# ---------------------------------------------------------------- prompts


def extract_prompts(eval_tools: Path, out: Path) -> None:
    """按变量名取出字符串常量；只解析源码，不执行它。"""
    tree = ast.parse(eval_tools.read_text(encoding="utf-8"))
    found: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and isinstance(node.value, ast.Constant):
                if isinstance(node.value.value, str):
                    found[target.id] = node.value.value
    out.mkdir(parents=True, exist_ok=True)
    for kind, name in PROMPT_NAMES.items():
        if name not in found:
            raise SystemExit(f"{eval_tools} 中没有字符串常量 {name}")
        (out / f"{kind}.txt").write_text(found[name], encoding="utf-8")
    print(f"wrote {', '.join(PROMPT_NAMES)} to {out}")


# ---------------------------------------------------------------- run


class DriverError(RuntimeError):
    """一次会话无法继续；这个用户停在这里，其余用户照常。"""


@dataclass(frozen=True)
class Client:
    """试验实例的 HTTP 接口：导入以导入来源认证、声明规格中唯一的 Agent，其余以管理凭据、按用户的
    Workspace。"""

    http: httpx.AsyncClient
    endpoints: InstanceEndpoints
    agent_id: str

    async def import_turn(self, user: str, body: dict[str, Any]) -> dict[str, Any]:
        """导入一轮；连接失败与 5xx 退避重试，422 与 413 作为拒绝返回，其余 4xx 停下。"""
        headers = {
            "Authorization": f"Bearer {self.endpoints.import_token}",
            "X-Principal-ID": self.endpoints.principal_id,
            "X-User-ID": user,
        }
        for attempt in range(IMPORT_ATTEMPTS):
            try:
                response = await self.http.post("/api/v1/import/turns", json=body, headers=headers)
            except httpx.TransportError as error:
                if attempt == IMPORT_ATTEMPTS - 1:
                    raise DriverError(f"导入连接失败: {type(error).__name__}") from error
            else:
                if response.status_code == 200:
                    return response.json()
                if response.status_code in (413, 422):
                    return {"status": "rejected", "detail": response.text[:500]}
                if response.status_code < 500:
                    raise DriverError(f"导入被拒绝 {response.status_code}: {response.text[:500]}")
                if attempt == IMPORT_ATTEMPTS - 1:
                    raise DriverError(f"导入失败 {response.status_code}: {response.text[:500]}")
            await asyncio.sleep(2 ** (attempt + 1))
        raise AssertionError("unreachable")

    async def get(self, user: str, path: str, **params: Any) -> Any:
        response = await self.http.get(
            path, params=params, headers=management_headers(self.endpoints, user)
        )
        if response.status_code != 200:
            raise DriverError(f"GET {path} {response.status_code}: {response.text[:500]}")
        return response.json()

    async def search(self, user: str, query: str) -> list[dict[str, Any]]:
        page = await self.get(user, "/api/v1/memories", query=query, limit=UPDATE_SEARCH_LIMIT)
        return page["memories"]


def session_turns(session: dict[str, Any]) -> list[tuple[int, str, str]]:
    """把对话按轮配成 (轮序号, 用户消息, 助手回复)；角色不成对时拒绝这次会话。"""
    dialogue = session["dialogue"]
    if len(dialogue) % 2:
        raise DriverError("对话的消息数不是偶数")
    turns = []
    for user_message, reply in zip(dialogue[::2], dialogue[1::2], strict=True):
        if user_message["role"] != "user" or reply["role"] != "assistant":
            raise DriverError("对话不是用户与助手交替")
        turns.append(
            (int(user_message["dialogue_turn"]), user_message["content"], reply["content"])
        )
    return turns


async def import_session(
    client: Client, user: str, session_index: int, session: dict[str, Any]
) -> tuple[int, list[dict[str, Any]]]:
    """按轮导入一次会话；返回成功导入的轮数与被拒绝的轮。"""
    conversation = f"{user}-s{session_index:03d}"
    turns = session_turns(session)
    imported = 0
    rejected = []
    for position, (turn, user_message, reply) in enumerate(turns):
        recent = [
            {"user_message": u, "assistant_text": a, "external_turn_id": str(t)}
            for t, u, a in turns[max(0, position - RECENT_TURNS) : position]
        ]
        body = {
            "source": SOURCE,
            "external_conversation_id": conversation,
            "external_turn_id": str(turn),
            "user_message": user_message,
            "recent_turns": recent,
            "outcome": "completed",
            "events": [{"kind": "assistant_message", "sequence": 1, "content": reply}],
            "agent_id": client.agent_id,
        }
        result = await client.import_turn(user, body)
        if result["status"] == "rejected":
            rejected.append({"turn": turn, "detail": result["detail"]})
        else:
            imported += 1
    return imported, rejected


def changed_memories(
    before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """这次会话写出的记忆：新建的，以及内容被改写过（``updated_at`` 变了）的。"""
    changed = []
    for memory_id, memory in after.items():
        previous = before.get(memory_id)
        if previous is None:
            change = "created"
        elif previous["updated_at"] != memory["updated_at"]:
            change = "updated"
        else:
            continue
        changed.append(
            {
                "id": memory_id,
                "change": change,
                "memory_type": memory["memory_type"],
                "title": memory["title"],
                "summary": memory["summary"],
                "content": memory["content"],
            }
        )
    return changed


async def drive_session(
    client: Client, user: str, session_index: int, session: dict[str, Any]
) -> dict[str, Any]:
    started = time.monotonic()
    headers = management_headers(client.endpoints, user)
    await settle_and_drain(client.http, headers)
    before = await list_memories(client.http, headers)
    imported, rejected = await import_session(client, user, session_index, session)
    imported_at = time.monotonic()
    task_statuses = await settle_and_drain(client.http, headers)
    settled_at = time.monotonic()
    after = await list_memories(client.http, headers)
    update_searches: dict[str, list[str]] = {}
    for index, point in enumerate(session["memory_points"]):
        if point["is_update"] == "True" and point["original_memories"]:
            found = await client.search(user, point["memory_content"])
            update_searches[str(index)] = [memory_text(memory) for memory in found]
    return {
        "user": user,
        "session_index": session_index,
        "imported_turns": imported,
        "rejected_turns": rejected,
        "extracted_memories": changed_memories(before, after),
        "removed_memory_ids": sorted(set(before) - set(after)),
        "memory_count_after": len(after),
        "task_statuses": task_statuses,
        "update_searches": update_searches,
        "seconds": {
            "import": round(imported_at - started, 1),
            "settle": round(settled_at - imported_at, 1),
            "search": round(time.monotonic() - settled_at, 1),
        },
    }


async def drive_user(
    client: Client, run_dir: Path, index: int, data: dict[str, Any], session_limit: int | None
) -> None:
    user = user_id(index)
    path = run_dir / "driven" / f"{user}.jsonl"
    done = {row["session_index"] for row in read_jsonl_if_exists(path)}
    sessions = data["sessions"][:session_limit] if session_limit else data["sessions"]
    for session_index, session in enumerate(sessions):
        if session_index in done or session.get("is_generated_qa_session"):
            continue
        try:
            row = await drive_session(client, user, session_index, session)
        except (DriverError, TrialInstanceError) as error:
            append_jsonl(
                run_dir / "driven" / f"{user}.errors.jsonl",
                {"session_index": session_index, "error": str(error), "at": _now()},
            )
            print(f"{user} s{session_index:03d} failed: {error}", flush=True)
            return
        append_jsonl(path, row)
        print(
            f"{user} s{session_index:03d} turns={row['imported_turns']} "
            f"written={len(row['extracted_memories'])} library={row['memory_count_after']} "
            f"import={row['seconds']['import']}s settle={row['seconds']['settle']}s",
            flush=True,
        )


async def drive(args: argparse.Namespace) -> None:
    users = load_users(args.dataset)
    indexes = [int(part) for part in args.users.split(",")]
    run_dir: Path = args.run_dir
    if not run_dir.exists():
        create(run_dir, spec_from_args(args, [user_id(i) for i in indexes]))
        manifest = {
            "dataset": str(args.dataset.resolve()),
            "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
            "users": indexes,
            "sessions": args.sessions,
        }
        (run_dir / "dataset.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    spec = load_spec(run_dir)
    missing = [user_id(i) for i in indexes if user_id(i) not in spec.users]
    if missing:
        raise SystemExit(f"试验实例没有登记这些用户：{', '.join(missing)}")
    if len(spec.agent_ids) != 1:
        raise SystemExit(f"评测的试验实例只登记一个 Agent，这个实例登记了 {list(spec.agent_ids)}")
    with run_instance(run_dir) as endpoints:
        async with httpx.AsyncClient(
            base_url=endpoints.base_url, trust_env=False, timeout=600
        ) as http:
            client = Client(http=http, endpoints=endpoints, agent_id=spec.agent_ids[0])
            jobs = [
                lambda i=i: drive_user(client, run_dir, i, users[i], args.sessions) for i in indexes
            ]
            await gather_limited(jobs, args.concurrency)


# ---------------------------------------------------------------- judge


def dialogue_text(session: dict[str, Any]) -> str:
    """官方评分器交给准确度评判的对话格式：每条消息带时间，助手回复后空一行。"""
    lines = []
    for message in session["dialogue"]:
        lines.append(f"[{message['timestamp']}]{message['role']}: {message['content']}")
        if message["role"] == "assistant":
            lines.append("")
    return "\n".join(lines)


def replay_library(
    run_dir: Path, user: str, through_session: int | None = None
) -> dict[str, dict[str, Any]]:
    """按会话重放驱动的结果（新建、改写与删除），得到这个用户的库：给出 ``through_session`` 时是
    数据集中这一次会话结束时的库，否则是最终的库。"""
    library: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(run_dir / "driven" / f"{user}.jsonl"):
        if through_session is not None and row["session_index"] > through_session:
            break
        apply_session(library, row)
    return library


def apply_session(library: dict[str, dict[str, Any]], row: dict[str, Any]) -> None:
    for memory in row["extracted_memories"]:
        library[memory["id"]] = memory
    for memory_id in row["removed_memory_ids"]:
        library.pop(memory_id, None)


def library_calls(
    row: dict[str, Any], session: dict[str, Any], library: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """``library`` 判法：这次会话的全部要点逐批对照这次会话结束时的库。"""
    texts = [memory_text(library[key]) for key in sorted(library)]
    memories = memories_for_judge(texts) if texts else "(empty)"
    calls = []
    points = list(enumerate(session["memory_points"]))
    for start in range(0, len(points), LIBRARY_BATCH):
        batch = points[start : start + LIBRARY_BATCH]
        lines = []
        for i, point in batch:
            if point["is_update"] == "True":
                earlier = "; ".join(point["original_memories"]) or "(not given)"
                lines.append(f"p{i} [update; earlier: {earlier}] {point['memory_content']}")
            else:
                lines.append(f"p{i} {point['memory_content']}")
        calls.append(
            {
                "key": f"{row['user']}/{row['session_index']}/library/{start // LIBRARY_BATCH}",
                "kind": "library",
                "user": row["user"],
                "session_index": row["session_index"],
                "points": [
                    {
                        "id": f"p{i}",
                        "memory_source": point["memory_source"],
                        "is_update": point["is_update"] == "True",
                        "importance": float(point["importance"]),
                    }
                    for i, point in batch
                ],
                "fields": {"memories": memories, "points": "\n".join(lines)},
            }
        )
    return calls


def judge_calls(
    users: list[dict[str, Any]], run_dir: Path, kinds: tuple[str, ...] = OFFICIAL_KINDS
) -> list[dict[str, Any]]:
    """按官方评分器的规则列出这次运行的评判调用，只取 ``kinds`` 中的几种。"""
    calls: list[dict[str, Any]] = []
    for path in sorted((run_dir / "driven").glob("halumem-*.jsonl")):
        if path.name.endswith(".errors.jsonl"):
            continue
        library: dict[str, dict[str, Any]] = {}
        for row in read_jsonl(path):
            index = int(row["user"].removeprefix("halumem-"))
            session = users[index]["sessions"][row["session_index"]]
            prefix = f"{row['user']}/{row['session_index']}"
            apply_session(library, row)
            calls += library_calls(row, session, library)
            extracted = row["extracted_memories"]
            extracted_text = memories_for_judge([memory_text(memory) for memory in extracted])
            for i, point in enumerate(session["memory_points"]):
                base = {
                    "user": row["user"],
                    "session_index": row["session_index"],
                    "point_index": i,
                    "memory_source": point["memory_source"],
                    "importance": float(point["importance"]),
                }
                searched = row["update_searches"].get(str(i))
                if point["is_update"] == "True" and searched:
                    calls.append(
                        {
                            **base,
                            "key": f"{prefix}/update/{i}",
                            "kind": "update",
                            "fields": {
                                "memories": memories_for_judge(searched),
                                "updated_memory": point["memory_content"],
                                "original_memory": "\n".join(point["original_memories"]),
                            },
                        }
                    )
                else:
                    calls.append(
                        {
                            **base,
                            "key": f"{prefix}/integrity/{i}",
                            "kind": "integrity",
                            "fields": {
                                "memories": extracted_text,
                                "expected_memory_point": point["memory_content"],
                            },
                        }
                    )
            golden = "\n".join(
                p["memory_content"]
                for p in session["memory_points"]
                if p["memory_source"] != "interference"
            )
            dialogue = dialogue_text(session)
            for memory in extracted:
                calls.append(
                    {
                        "key": f"{prefix}/accuracy/{memory['id']}",
                        "kind": "accuracy",
                        "user": row["user"],
                        "session_index": row["session_index"],
                        "memory_id": memory["id"],
                        "fields": {
                            "dialogue": dialogue,
                            "golden_memories": golden,
                            "candidate_memory": memory_text(memory),
                        },
                    }
                )
    return [call for call in calls if call["kind"] in kinds]


def is_recheck(key: str) -> bool:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return digest[0] < 256 * RECHECK_RATIO


def judge_result(kind: str, payload: Any) -> dict[str, Any]:
    """按官方格式取出判分；字段缺失或取值不合法时为 None，单独计数。"""
    if not isinstance(payload, dict):
        return {"score": None}
    if kind == "integrity":
        score = payload.get("score")
        return {"score": int(score) if str(score) in {"0", "1", "2"} else None}
    if kind == "accuracy":
        score = payload.get("accuracy_score")
        included = str(payload.get("is_included_in_golden_memories", "false")).lower()
        return {
            "score": int(score) if str(score) in {"0", "1", "2"} else None,
            "included": included == "true",
        }
    if kind == "library":
        entries = payload.get("points")
        if not isinstance(entries, list):
            return {"score": None, "verdicts": {}}
        verdicts = {
            entry.get("id"): entry.get("verdict")
            for entry in entries
            if isinstance(entry, dict) and entry.get("verdict") in LIBRARY_VERDICTS
        }
        return {"score": len(verdicts), "verdicts": verdicts}
    result = payload.get("evaluation_result")
    valid = {"Correct", "Hallucination", "Omission", "Other"}
    return {"score": result if result in valid else None}


async def complete_judge(
    params: LLMRequestParams, prompt: str, reasoning_effort: str | None
) -> tuple[str, int | None]:
    """评判的一次调用，要求以 JSON 对象输出，返回文本与总 token。

    直接调用 litellm 而不经产品的 LLM 服务：推理模型（如 gpt-6-luna）只在推理强度为 none 时
    接受温度，而产品的请求参数没有推理强度这一项。
    """
    arguments = {
        "model": params.model,
        "api_key": params.api_key,
        "api_base": params.api_base,
        "temperature": params.temperature,
        "max_tokens": params.max_tokens,
        "reasoning_effort": reasoning_effort,
    }
    response = await litellm.acompletion(
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        **{key: value for key, value in arguments.items() if value is not None},
    )
    usage = getattr(response, "usage", None)
    return response.choices[0].message.content or "", getattr(usage, "total_tokens", None)


async def judge(args: argparse.Namespace) -> None:
    spec = load_spec(args.run_dir)
    if args.judge_model == spec.generation_model:
        raise SystemExit("评判模型与这次运行的生成模型相同；换一个评判模型")
    prompts = {kind: (args.prompts / f"{kind}.txt").read_text("utf-8") for kind in PROMPT_NAMES}
    prompts["library"] = LIBRARY_PROMPT
    registry = ModelRegistry(
        provider_registry=ProviderRegistry(env_providers=provider_credentials_from_env())
    )
    params = registry.resolve(ModelSelection(model_id=args.judge_model, temperature=0.0))
    provider_errors: collections.Counter[str] = collections.Counter()
    out = args.run_dir / "judged.jsonl"
    done = {(row["key"], row["attempt"]) for row in read_jsonl_if_exists(out)}
    calls = judge_calls(load_users(args.dataset), args.run_dir, args.kinds)
    pending = [
        (call, attempt)
        for call in calls
        for attempt in ((1, 2) if is_recheck(call["key"]) else (1,))
        if (call["key"], attempt) not in done
    ]
    print(f"calls={len(calls)} pending={len(pending)} judge_model={args.judge_model}", flush=True)

    async def run(call: dict[str, Any], attempt: int) -> None:
        prompt = prompts[call["kind"]].format(**call["fields"])
        try:
            text, tokens = await complete_judge(params, prompt, args.reasoning_effort)
        except openai.APIError as error:
            # 提供商失败不入账：再运行一次 judge 会补判这次调用；只有解析失败按无分入账。
            provider_errors[type(error).__name__] += 1
            return
        try:
            payload: Any = parse_llm_json(text)
        except JSONParseError as error:
            payload = {"error": type(error).__name__}
        row = {key: value for key, value in call.items() if key != "fields"}
        append_jsonl(
            out,
            {
                **row,
                "attempt": attempt,
                **judge_result(call["kind"], payload),
                "tokens": tokens,
                "raw": payload,
                "judge_model": args.judge_model,
                "reasoning_effort": args.reasoning_effort,
            },
        )

    jobs = [lambda c=c, a=a: run(c, a) for c, a in pending]
    await gather_limited(jobs, args.concurrency)
    if provider_errors:
        print(f"提供商失败没有入账，再运行一次 judge 补判：{dict(provider_errors)}", flush=True)


# ---------------------------------------------------------------- report


def ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def metrics(run_dir: Path) -> dict[str, Any]:
    """官方评分器的口径；记录只取第一次判分，第二次只用来计算一致率。"""
    rows = read_jsonl_if_exists(run_dir / "judged.jsonl")
    first = {row["key"]: row for row in rows if row["attempt"] == 1}
    second = {row["key"]: row for row in rows if row["attempt"] == 2}
    integrity = [r for r in first.values() if r["kind"] == "integrity"]
    target = [r for r in integrity if r["memory_source"] != "interference"]
    interference = [r for r in integrity if r["memory_source"] == "interference"]
    accuracy = [r for r in first.values() if r["kind"] == "accuracy"]
    update = [r for r in first.values() if r["kind"] == "update"]
    library = [r for r in first.values() if r["kind"] == "library"]

    recall = ratio(sum(1 for r in target if r["score"] == 2), len(target))
    weighted_recall = ratio(
        sum(0.5 * r["score"] * r["importance"] for r in target if r["score"] is not None),
        sum(r["importance"] for r in target),
    )
    included = [r for r in accuracy if r.get("included")]
    target_accuracy = ratio(
        sum(0.5 * r["score"] for r in included if r["score"] is not None), len(included)
    )
    weighted_accuracy = ratio(
        sum(0.5 * r["score"] for r in accuracy if r["score"] is not None), len(accuracy)
    )
    f1 = (
        2 * target_accuracy * recall / (target_accuracy + recall)
        if target_accuracy and recall
        else None
    )
    update_counts = collections.Counter(r["score"] for r in update)
    rechecked = [(first[k], second[k]) for k in second if k in first]
    agreement = ratio(sum(1 for a, b in rechecked if a["score"] == b["score"]), len(rechecked))

    driven = [
        row
        for path in sorted((run_dir / "driven").glob("halumem-*.jsonl"))
        if not path.name.endswith(".errors.jsonl")
        for row in read_jsonl(path)
    ]
    written = [len(row["extracted_memories"]) for row in driven]
    lengths = [len(m["content"]) for row in driven for m in row["extracted_memories"]]
    return {
        "sessions": len(driven),
        "turns": sum(row["imported_turns"] for row in driven),
        "rejected_turns": sum(len(row["rejected_turns"]) for row in driven),
        "memories_written": sum(written),
        "memories_per_session": ratio(sum(written), len(written)),
        "mean_memory_chars": ratio(sum(lengths), len(lengths)),
        "integrity": {
            "recall": recall,
            "weighted_recall": weighted_recall,
            "points": len(target),
            "invalid": sum(1 for r in target if r["score"] is None),
        },
        "interference_resistance": ratio(
            sum(1 for r in interference if r["score"] == 0), len(interference)
        ),
        "accuracy": {
            "target_accuracy": target_accuracy,
            "weighted_accuracy": weighted_accuracy,
            "memories": len(accuracy),
            "included_in_golden": len(included),
            "invalid": sum(1 for r in accuracy if r["score"] is None),
        },
        "extraction_f1": f1,
        "library": library_metrics(library) if library else None,
        "update": {
            "points": len(update),
            **{
                f"{name.lower()}_ratio": ratio(update_counts.get(name, 0), len(update))
                for name in ("Correct", "Hallucination", "Omission", "Other")
            },
            "invalid": update_counts.get(None, 0),
        },
        "judge": {
            "calls": len(first),
            "invalid": sum(1 for r in first.values() if r["score"] is None),
            "recheck_agreement": agreement,
            "rechecked": len(rechecked),
            "tokens": sum(r["tokens"] or 0 for r in rows),
        },
        "seconds": {
            phase: round(sum(row["seconds"][phase] for row in driven), 1)
            for phase in ("import", "settle", "search")
        },
        "instance_usage": instance_usage(run_dir),
    }


LIBRARIAN_LOG = re.compile(r"馆长结算结束: .*steps=(\d+),")


def library_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """``library`` 判法的读数：非干扰要点会话结束时记下、只有旧说法与没有记下的比例，按要点重要度
    加权的召回，其中更新要点记下新说法的比例，以及干扰要点被记下的比例。判官漏给结果的要点计入
    ``invalid_points``，不进任何比例。"""
    counts: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    recorded_importance = total_importance = 0.0
    invalid = 0
    for row in rows:
        verdicts = row.get("verdicts") or {}
        for point in row["points"]:
            verdict = verdicts.get(point["id"])
            if verdict is None:
                invalid += 1
            elif point["memory_source"] == "interference":
                counts["interference"][verdict] += 1
            else:
                counts["points"][verdict] += 1
                recorded_importance += point["importance"] * (verdict == "recorded")
                total_importance += point["importance"]
                if point["is_update"]:
                    counts["update"][verdict] += 1
    points = sum(counts["points"].values())
    return {
        **{verdict: ratio(counts["points"][verdict], points) for verdict in LIBRARY_VERDICTS},
        "weighted_recall": ratio(recorded_importance, total_importance),
        "update_recorded": ratio(counts["update"]["recorded"], sum(counts["update"].values())),
        "interference_recorded": ratio(
            counts["interference"]["recorded"], sum(counts["interference"].values())
        ),
        "points": points,
        "invalid_points": invalid,
    }


def instance_usage(run_dir: Path) -> dict[str, Any]:
    """试验实例的用量：路由与生成任务的次数，以及生成任务调用模型的 token，取自运行时事件；
    馆长的步数取自每次结算的日志。

    生成任务的 token 是各任务终态事件所带用量的合计；没有一个终态事件带用量时为 ``None``，表示
    这次运行没有记录。路由与评判之外的其余模型调用不计入；精确的花费以提供商的账单为准。
    """
    events: collections.Counter[str] = collections.Counter()
    logs = run_dir / "instance" / "logs"
    for path in sorted(logs.glob("runtime-events.jsonl*")):
        for row in read_jsonl(path):
            events[row.get("event_type", "")] += 1
    generation = [r for r in usage_records(run_dir) if r["part"] == "generation"]
    generation_tokens = (
        sum(r["prompt_tokens"] + r["output_tokens"] for r in generation) if generation else None
    )
    librarian_steps = librarian_settlements = 0
    for log in sorted(logs.glob("backend.log*")):
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if match := LIBRARIAN_LOG.search(line):
                librarian_settlements += 1
                librarian_steps += int(match.group(1))
    return {
        "routing_calls": events["gateway.workflow.completed"],
        "generation_tasks": events["memory.task.completed"] + events["memory.task.failed"],
        "failed_generation_tasks": events["memory.task.failed"],
        "generation_tokens": generation_tokens,
        "librarian_settlements": librarian_settlements,
        "librarian_steps": librarian_steps,
    }


def percent(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def number(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}"


def report_table(runs: list[tuple[str, dict[str, Any], dict[str, Any]]]) -> str:
    header = "| 指标 | " + " | ".join(name for name, _, _ in runs) + " |"
    lines = [header, "|:---|" + "---:|" * len(runs)]

    def row(label: str, values: list[str]) -> None:
        lines.append(f"| {label} | " + " | ".join(values) + " |")

    row("结算方式", [spec["settle_mode"] for _, spec, _ in runs])
    row("生成模型", [spec["generation_model"] for _, spec, _ in runs])
    row("会话 / 轮", [f"{m['sessions']} / {m['turns']}" for _, _, m in runs])
    row("完整度（召回）", [percent(m["integrity"]["recall"]) for _, _, m in runs])
    row("完整度（按重要度加权）", [percent(m["integrity"]["weighted_recall"]) for _, _, m in runs])
    row(
        "准确度（落在要点内的记忆）",
        [percent(m["accuracy"]["target_accuracy"]) for _, _, m in runs],
    )
    row("准确度（全部记忆）", [percent(m["accuracy"]["weighted_accuracy"]) for _, _, m in runs])
    row("抽取 F1", [percent(m["extraction_f1"]) for _, _, m in runs])
    row("不记干扰", [percent(m["interference_resistance"]) for _, _, m in runs])
    row("更新：正确", [percent(m["update"]["correct_ratio"]) for _, _, m in runs])
    row("更新：幻觉", [percent(m["update"]["hallucination_ratio"]) for _, _, m in runs])
    row("更新：遗漏", [percent(m["update"]["omission_ratio"]) for _, _, m in runs])
    row("每次会话写出的记忆", [number(m["memories_per_session"]) for _, _, m in runs])
    row("记忆正文平均字数", [number(m["mean_memory_chars"]) for _, _, m in runs])
    row("评判无效 / 调用", [f"{m['judge']['invalid']} / {m['judge']['calls']}" for _, _, m in runs])
    row("评判一致率", [percent(m["judge"]["recheck_agreement"]) for _, _, m in runs])
    row(
        "耗时（导入 / 结算）",
        [f"{m['seconds']['import']}s / {m['seconds']['settle']}s" for _, _, m in runs],
    )
    row("话题路由调用", [str(m["instance_usage"]["routing_calls"]) for _, _, m in runs])
    row(
        "生成任务（失败）",
        [
            f"{m['instance_usage']['generation_tasks']} ({m['instance_usage']['failed_generation_tasks']})"
            for _, _, m in runs
        ],
    )
    row(
        "生成任务 token",
        [
            "—" if (tokens := m["instance_usage"]["generation_tokens"]) is None else str(tokens)
            for _, _, m in runs
        ],
    )
    row("馆长步数", [str(m["instance_usage"]["librarian_steps"]) for _, _, m in runs])
    row("评判 token", [str(m["judge"]["tokens"]) for _, _, m in runs])
    return "\n".join(lines)


def report(args: argparse.Namespace) -> None:
    runs = []
    for run_dir in [args.run_dir, *args.compare]:
        spec = json.loads((run_dir / "instance.json").read_text(encoding="utf-8"))
        computed = metrics(run_dir)
        (run_dir / "metrics.json").write_text(
            json.dumps(computed, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        runs.append((run_dir.name, spec["spec"], computed))
    record = json.loads((args.run_dir / "instance.json").read_text(encoding="utf-8"))
    dataset = json.loads((args.run_dir / "dataset.json").read_text(encoding="utf-8"))
    text = "\n".join(
        [
            f"# HaluMem 评测：{args.run_dir.name}",
            "",
            f"- 生成于 {_now()}；仓库提交 `{record['repo_commit']}`",
            f"- 数据集 `{dataset['dataset']}`（sha256 `{dataset['dataset_sha256'][:12]}`），"
            f"用户 {dataset['users']}，每人会话上限 {dataset['sessions'] or '全部'}",
            "",
            report_table(runs),
            "",
        ]
    )
    (args.run_dir / "report.md").write_text(text, encoding="utf-8")
    print(text)
    if args.ledger:
        entry = "\n".join(
            [
                f"## {_now()[:10]} · 试验 · HaluMem：{' vs '.join(name for name, _, _ in runs)}",
                "",
                report_table(runs),
                "",
                f"- 报告：`{args.run_dir / 'report.md'}`",
                "",
            ]
        )
        with args.ledger.open("a", encoding="utf-8") as file:
            file.write(entry)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# ---------------------------------------------------------------- cli


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="在 HaluMem 上评测记忆生成")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("prompts", help="从官方 eval_tools.py 取出评判提示词")
    p.add_argument("eval_tools", type=Path)
    p.add_argument("out", type=Path)

    p = commands.add_parser("run", help="建立或续用试验实例，逐次会话写入记忆")
    p.add_argument("dataset", type=Path)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--users", required=True, help="逗号分隔的用户行序号")
    p.add_argument("--sessions", type=int, default=None, help="每个用户最多处理的会话数")
    p.add_argument("--concurrency", type=int, default=5, help="同时处理的用户数")
    add_spec_arguments(p)

    p = commands.add_parser("judge", help="按官方协议判分")
    p.add_argument("dataset", type=Path)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--prompts", type=Path, required=True, help="prompts 子命令写出的目录")
    p.add_argument("--judge-model", required=True, help="models.yaml 中的模型 id")
    p.add_argument(
        "--reasoning-effort", default=None, help="推理模型的推理强度，例如 none；不给时不发送"
    )
    p.add_argument("--concurrency", type=int, default=10)
    p.add_argument(
        "--kinds",
        type=lambda text: tuple(part for part in text.split(",") if part),
        default=OFFICIAL_KINDS,
        help="只判这几种，逗号分隔：integrity、accuracy、update 与 library；缺省为官方的三种",
    )

    p = commands.add_parser("report", help="汇总指标，写出报告")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--compare", type=Path, nargs="*", default=[], help="并排的其他运行目录")
    p.add_argument("--ledger", type=Path, default=None, help="追加结果的账本文件")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "prompts":
            extract_prompts(args.eval_tools, args.out)
        elif args.command == "run":
            asyncio.run(drive(args))
        elif args.command == "judge":
            asyncio.run(judge(args))
        elif args.command == "report":
            report(args)
    except TrialInstanceError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
