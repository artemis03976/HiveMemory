"""各个离线回放与相邻的评测脚本共用的读写、模型组装与并发工具。

这里只放被不止一个脚本使用的部分；只属于一个回放的材料组装、评分与报告留在那个回放的入口里。
本目录下的入口作为脚本运行，同目录的本模块在导入路径上，以 ``from common import ...`` 导入；
``scripts/`` 下的脚本以 ``from replay.common import ...`` 导入。本模块不导入同目录的其他模块，
所以两种导入方式都能用。
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

from hivememory.config.app import load_app_config, provider_credentials_from_env
from hivememory.config.patchouli import ExtractorConfig
from hivememory.core.models.model_definition import ModelSelection
from hivememory.infrastructure.llm.base import BaseLLMService, LLMRequestParams
from hivememory.infrastructure.llm.litellm_service import LiteLLMService
from hivememory.system.model_registry import ModelRegistry
from hivememory.system.provider_registry import ProviderRegistry

_ROTATED_SUFFIX = re.compile(r"\.(\d{4}-\d{2}-\d{2})$")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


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
