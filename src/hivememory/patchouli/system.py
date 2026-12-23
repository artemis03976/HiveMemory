"""PatchouliSystem：Patchouli 的门面，独立调用方与完整宿主使用同一个入口。

目前没有装配任何记忆能力，不挂载公开路由；经全局总线调用 Patchouli 的请求以路由未注册失败。
"""

from __future__ import annotations

import logging
from typing import Any

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.config.patchouli import PatchouliConfig
from hivememory.core.contracts.subsystem import SubsystemProtocol
from hivememory.patchouli.runtime import PatchouliRuntime

logger = logging.getLogger(__name__)


class PatchouliSystem(SubsystemProtocol):
    """协调书库的开闭并报告健康状态，内部装配交给 PatchouliRuntime。"""

    def __init__(self, config: PatchouliConfig, global_bus: GlobalSystemBus) -> None:
        # 配置里的模型选择与存储地址目前没有读取方，填写它们不会启用能力。
        self._config = config
        # 借用的总线：目前没有公开路由要挂载。
        self._global_bus = global_bus
        self._runtime = PatchouliRuntime()
        self._started = False

    @property
    def name(self) -> str:
        return "patchouli"

    async def start(self) -> None:
        """开馆；运行中重复调用没有效果。

        开馆失败或被取消时先闭馆，再传出原来的错误或取消。
        """
        if self._started:
            return
        try:
            await self._runtime.memory_library.open()
        except BaseException:
            await self.stop()
            raise
        self._started = True
        logger.info("Patchouli 已启动，没有装配记忆能力")

    async def stop(self) -> None:
        """闭馆；没有启动或已经停止时也可以调用。"""
        self._started = False
        await self._runtime.memory_library.close()

    async def health(self) -> dict[str, Any]:
        """``empty`` 表示没有装配记忆能力。"""
        return {"status": "empty"}


__all__ = ["PatchouliSystem"]
