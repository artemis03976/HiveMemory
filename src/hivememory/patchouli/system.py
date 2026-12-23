"""PatchouliSystem：Patchouli 的门面，独立调用方与完整宿主使用同一个入口。

目前没有装配任何记忆能力，只回答健康状态与模型就绪。其余公开路由没有处理者，请求以路由未注册
失败，不返回空结果。
"""

from __future__ import annotations

import logging
from typing import Any

from hivememory.components.bus.binding import RouteBinding
from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.config.patchouli import PatchouliConfig
from hivememory.core.contracts.subsystem import SubsystemProtocol
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.patchouli.runtime import PatchouliRuntime

logger = logging.getLogger(__name__)


class PatchouliSystem(SubsystemProtocol):
    """协调书库的开闭与公开路由的挂载、撤销，内部装配交给 PatchouliRuntime。

    全局总线是借用的：停止时只撤销自己挂载的路由，不影响总线上的其他使用方。
    """

    def __init__(self, config: PatchouliConfig, global_bus: GlobalSystemBus) -> None:
        # 配置里的模型选择与存储地址目前没有读取方，填写它们不会启用能力。
        self._config = config
        self._global_bus = global_bus
        self._runtime = PatchouliRuntime()
        # 本次启动挂载的路由；非空即正在运行。
        self._mounted_routes: list[str] = []

    @property
    def name(self) -> str:
        return "patchouli"

    async def start(self) -> None:
        """先开馆，再开放公开路由；运行中重复调用没有效果。

        中途失败或被取消时，撤销已经挂载的路由并闭馆，再传出原来的错误或取消。
        """
        if self._mounted_routes:
            return
        try:
            await self._runtime.memory_library.open()
            for route, handler in self._public_route_bindings():
                # 总线先登记处理者再解析它的签名，解析出错时路由已经留在总线上，所以先记下。
                self._mounted_routes.append(route)
                self._global_bus.register(route, handler)
        except BaseException:
            await self.stop()
            raise
        logger.info("Patchouli 已启动，没有装配记忆能力")

    async def stop(self) -> None:
        """先撤销公开路由，再闭馆；没有启动或已经停止时也可以调用。"""
        while self._mounted_routes:
            self._global_bus.unregister(self._mounted_routes.pop())
        await self._runtime.memory_library.close()

    async def health(self) -> dict[str, Any]:
        """``status`` 为 ``empty`` 表示没有装配记忆能力；``models_ready`` 与公开路由的回答一致。"""
        return {"status": "empty", "models_ready": await self._models_ready()}

    def _public_route_bindings(self) -> tuple[RouteBinding, ...]:
        return (
            RouteBinding.of(PatchouliRoutes.WARMUP_MODELS, self._load_models),
            RouteBinding.of(PatchouliRoutes.PREFETCH_MODELS, self._load_models),
            RouteBinding.of(PatchouliRoutes.MODELS_READY, self._models_ready),
            RouteBinding.of(PatchouliRoutes.MODELS_FAILED, self._failed_models),
        )

    async def _load_models(self) -> None:
        """没有启用推理模型，预热与预取都没有要加载的内容。"""

    async def _models_ready(self) -> bool:
        """没有启用推理模型，不需要等待加载。"""
        return True

    async def _failed_models(self) -> list[str]:
        return []


__all__ = ["PatchouliSystem"]
