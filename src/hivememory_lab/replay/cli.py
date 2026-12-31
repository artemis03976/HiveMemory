"""回放命令共用的输出：成功时 stdout 每行一个 JSON 对象；预期的失败在 stderr 写原因，以非零状态退出。

原因不含交互正文：领域错误写错误码与 ``details``，其余写异常的说明。取消与非预期的错误照常向外传播。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any

from hivememory.core.errors import DomainError
from hivememory_lab.replay.experiment import ExperimentError
from hivememory_lab.replay.sample import SampleError

Emit = Callable[[dict[str, Any]], None]


def experiment_dir() -> argparse.ArgumentParser:
    """各子命令共用的 ``--dir`` 参数，作为子命令的父解析器。"""
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument(
        "--dir", dest="root", type=Path, required=True, help="实验目录，一份数据集一个"
    )
    return parent


def emit_line(row: dict[str, Any]) -> None:
    print(json.dumps(row, ensure_ascii=False), flush=True)


def run_command(command: Coroutine[Any, Any, object]) -> None:
    """运行一条命令；预期的失败写到 stderr 并以状态 1 退出。"""
    try:
        asyncio.run(command)
    except (DomainError, ExperimentError, SampleError, ValueError, OSError) as exc:
        print(_reason(exc), file=sys.stderr, flush=True)
        raise SystemExit(1) from None


def _reason(exc: Exception) -> str:
    if isinstance(exc, DomainError):
        return f"{exc.code} {json.dumps(exc.details, ensure_ascii=False)}"
    return str(exc)


__all__ = ["Emit", "emit_line", "experiment_dir", "run_command"]
