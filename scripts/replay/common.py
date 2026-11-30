"""各个离线回放与相邻的评测脚本共用的读写、模型组装与并发工具。

这里只放被不止一个脚本使用的部分；只属于一个回放的材料组装、评分与报告留在那个回放的入口里。
本目录下的入口作为脚本运行，同目录的本模块在导入路径上，以 ``from common import ...`` 导入；
``scripts/`` 下的脚本以 ``from replay.common import ...`` 导入。本模块不导入同目录的其他模块，
所以两种导入方式都能用。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import subprocess
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hivememory.config.app import load_app_config, provider_credentials_from_env
from hivememory.config.patchouli import ExtractorConfig
from hivememory.core.errors.model import ModelProviderError
from hivememory.core.models import WorkspaceIdentity
from hivememory.core.models.model_definition import ModelSelection
from hivememory.infrastructure.llm.base import (
    BaseLLMService,
    LLMCompletion,
    LLMRequestParams,
    LLMStreamChunk,
)
from hivememory.infrastructure.llm.litellm_service import LiteLLMService
from hivememory.system.model_registry import ModelRegistry
from hivememory.system.provider_registry import ProviderRegistry

REPO_ROOT = Path(__file__).resolve().parents[2]

# 回放构造的话题都放在这个 Workspace 下；归属只用来构造话题的读取值，不影响材料与判定。
REPLAY_WORKSPACE = WorkspaceIdentity(
    owner_user_id="replay", workspace_key="replay", workspace_id="replay"
)

_ROTATED_SUFFIX = re.compile(r"\.(\d{4}-\d{2}-\d{2})$")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    """追加一行；回放每得到一个结果就写下，中断或停下时已有的结果不丢。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def code_version() -> dict[str, Any]:
    """检出的提交，以及 ``src`` 与 ``scripts`` 中还没有提交的改动的哈希（没有改动时为 None）。

    改动包括已跟踪文件的差异与未跟踪文件的内容，结果因此能对应到确切的代码，从未提交的代码跑也一样。
    """

    def git(*arguments: str) -> bytes:
        return subprocess.run(
            ["git", *arguments], cwd=REPO_ROOT, capture_output=True, check=True
        ).stdout

    commit = git("rev-parse", "HEAD").decode().strip()
    diff = git("diff", "HEAD", "--binary", "--", "src", "scripts")
    untracked = sorted(
        name
        for name in git("ls-files", "--others", "--exclude-standard", "-z", "--", "src", "scripts")
        .decode()
        .split("\0")
        if name
    )
    digest = hashlib.sha256(diff)
    for name in untracked:
        digest.update(name.encode() + b"\0" + (REPO_ROOT / name).read_bytes())
    changed = bool(diff) or bool(untracked)
    return {"commit": commit, "changes": digest.hexdigest()[:16] if changed else None}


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


def read_runtime_events(paths: Iterable[Path]) -> Iterator[dict[str, Any]]:
    """按写入顺序逐个读出运行时事件文件中的事件。

    按天切分出的旧文件（``runtime-events.jsonl.YYYY-MM-DD``）按日期在前，没有日期后缀的当天文件在
    最后；同一个文件内按行的顺序。不按时间戳排序：总线按发出顺序逐行写入，而系统时钟可能回跳，
    时间戳不一定递增。
    """

    def write_order(path: Path) -> str:
        rotated = _ROTATED_SUFFIX.search(path.name)
        return rotated.group(1) if rotated else "9999-99-99"

    for path in sorted(paths, key=write_order):
        with path.open(encoding="utf-8") as lines:
            for line in lines:
                if line.strip():
                    yield json.loads(line)


def upgrade_turn(turn: dict[str, Any]) -> dict[str, Any]:
    """把较早结算记录中的轮次改成现在的形状，使生成材料能按现在的模型解码。

    较早的记录把一轮拆成 ``user_query``、``assistant_final_text`` 与 ``action_entries``，
    现在的材料只有 ``user_message`` 与 ``material_entries``；回复正文按材料条目的写法
    追加在末尾。分段之前的材料没有轮次标识与段，补成空串与空列表，渲染时不印段标签。
    """
    if "user_message" not in turn:
        entries = [e if e.startswith("- ") else f"- {e}" for e in turn.get("action_entries") or []]
        if turn.get("assistant_final_text"):
            entries.append(f"[Assistant]: {turn['assistant_final_text']}")
        turn = {
            "outcome": turn.get("outcome", "completed"),
            "user_message": turn.get("user_query", ""),
            "material_entries": entries,
            "identity": turn["identity"],
        }
    return {"turn_id": "", "segments": [], **turn}


def resolve_model(selection: ModelSelection) -> tuple[BaseLLMService, LLMRequestParams]:
    """按一个组件的模型配置组装模型服务与请求参数；凭证与后端一样来自环境变量和 ``.env``。"""
    providers = ProviderRegistry(env_providers=provider_credentials_from_env())
    params = ModelRegistry(provider_registry=providers).resolve(selection)
    return LiteLLMService(), params


def librarian_model() -> tuple[BaseLLMService, LLMRequestParams, ExtractorConfig]:
    """按日常记忆整理的配置组装模型；返回服务、请求参数与提取器配置。"""
    config = load_app_config()
    if config.patchouli.llm is None:
        raise SystemExit("主配置没有 patchouli.llm，回放需要一个记忆整理模型")
    llm, params = resolve_model(config.patchouli.llm)
    return llm, params, config.patchouli.generation.extractor


async def gather_limited(jobs: list[Callable[[], Awaitable[Any]]], concurrency: int) -> list[Any]:
    """按给定并发运行一组协程工厂，结果与输入同序。"""
    semaphore = asyncio.Semaphore(concurrency)

    async def run(job: Callable[[], Awaitable[Any]]) -> Any:
        async with semaphore:
            return await job()

    return await asyncio.gather(*(run(job) for job in jobs))
