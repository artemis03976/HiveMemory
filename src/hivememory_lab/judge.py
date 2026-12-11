"""评判模型的调用：抽样复判与碰到速率上限时的退避，各评测集的判法共用。"""

from __future__ import annotations

import asyncio
import hashlib
from typing import Any

# litellm 经 HiveMemory 的服务模块导入：它在导入之前关掉 litellm 把 .env 写进进程环境的那一步。
from hivememory.infrastructure.llm.litellm_service import litellm

# 抽出这个比例的调用再判一次，用来估计评判的稳定性。
RECHECK_RATIO = 0.1
# 评判模型的速率上限常按每分钟的输入 token 计，命中缓存的部分也算在内；碰到上限时依次等这么久再试。
RATE_LIMIT_WAITS = (5, 10, 20, 30, 45, 60, 60, 60)


def is_recheck(key: str) -> bool:
    """这次评判调用是否抽中再判一次：按调用的键确定，同一个键在续跑与重跑之间结果不变。"""
    return hashlib.sha256(key.encode("utf-8")).digest()[0] < 256 * RECHECK_RATIO


async def complete_with_backoff(**arguments: Any) -> Any:
    """调用一次评判模型；碰到速率上限时按 ``RATE_LIMIT_WAITS`` 依次等待再试，最后一次的错误照常抛出。

    直接调用 litellm 而不经产品的 LLM 服务：推理模型（如 gpt-6-luna）只在推理强度为 none 时
    接受温度，而产品的请求参数没有推理强度这一项。
    """
    for wait in RATE_LIMIT_WAITS:
        try:
            return await litellm.acompletion(**arguments)
        except litellm.RateLimitError:
            await asyncio.sleep(wait)
    return await litellm.acompletion(**arguments)
