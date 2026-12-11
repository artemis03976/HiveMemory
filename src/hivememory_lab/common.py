"""评测与回放共用的文件读写、代码版本与并发工具。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
from collections.abc import Awaitable, Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    """追加一行；每得到一个结果就写下，中断或停下时已有的结果不丢。"""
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


async def gather_limited(
    jobs: Sequence[Callable[[], Awaitable[Any]]], concurrency: int
) -> list[Any]:
    """按给定并发运行一组协程工厂，结果与输入同序。"""
    semaphore = asyncio.Semaphore(concurrency)

    async def run(job: Callable[[], Awaitable[Any]]) -> Any:
        async with semaphore:
            return await job()

    return await asyncio.gather(*(run(job) for job in jobs))
