"""Patchouli 子系统的空壳：能装配、启动与停止，不提供任何能力。

公开路由没有处理者，经全局总线调用 Patchouli 的请求以路由未注册失败。
"""

from __future__ import annotations

from typing import Any

from hivememory.core.contracts.subsystem import SubsystemProtocol


class PatchouliSystem(SubsystemProtocol):
    """没有装配任何能力的 Patchouli，只满足子系统契约。"""

    def __init__(self, **_dependencies: Any) -> None:
        # 组合根照旧注入依赖，空壳不持有它们。
        pass

    @property
    def name(self) -> str:
        return "patchouli"

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    async def health(self) -> dict[str, Any]:
        return {"status": "empty", "models_ready": False}


__all__ = ["PatchouliSystem"]
