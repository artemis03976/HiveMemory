"""PatchouliSystem：Patchouli 的门面，独立调用方与完整宿主使用同一个入口。

只在运行期间挂载启用的业务的两级路由；经全局总线请求其余契约，以路由未注册失败。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.config.patchouli import PatchouliConfig
from hivememory.config.shared import EmbeddingConfig
from hivememory.core.contracts.subsystem import SubsystemProtocol
from hivememory.core.models.model_definition import ModelSelection
from hivememory.infrastructure.llm.base import BaseLLMService, LLMRequestParams
from hivememory.patchouli.runtime import PatchouliRuntime

logger = logging.getLogger(__name__)


class PatchouliSystem(SubsystemProtocol):
    """协调书库的开闭与两级路由的挂载并报告健康状态，内部装配交给 PatchouliRuntime。

    调用方须顺序执行同一实例的 ``start()`` 和 ``stop()``。要中断启动，先取消启动任务并等待它退出。
    """

    def __init__(
        self,
        config: PatchouliConfig,
        global_bus: GlobalSystemBus,
        *,
        embedding: EmbeddingConfig | None = None,
        llm_service: BaseLLMService | None = None,
        resolve_model: Callable[[ModelSelection], LLMRequestParams] | None = None,
    ) -> None:
        """``embedding`` 只在中期记录库选用检索索引时使用，选用时必须给出。

        ``llm_service`` 与把模型选择解析为请求参数的 ``resolve_model`` 只在选用进展的写作时使用，
        选用时都必须给出。借来的模型服务不由这里关闭。
        """
        # 借用的总线：只撤下自己挂载的路由，不关闭它。
        self._global_bus = global_bus
        self._runtime = PatchouliRuntime(
            config, embedding=embedding, llm_service=llm_service, resolve_model=resolve_model
        )
        self._mounted_routes: list[str] = []
        self._started = False

    @property
    def name(self) -> str:
        return "patchouli"

    async def start(self) -> None:
        """先开馆，再挂载局部路由，最后才对外挂载公开路由；运行中重复调用没有效果。

        途中失败或被取消时，先撤下已挂载的两级路由并闭馆，再传出原来的错误或取消。
        """
        if self._started:
            return
        try:
            await self._runtime.memory_library.open()
            self._runtime.mount_local_routes()
            self._mount_public_routes()
        except BaseException:
            try:
                await self.stop()
            except (Exception, asyncio.CancelledError):
                # 向外传出的是原来的失败或取消，收尾的错误只留在日志里。
                logger.exception("Patchouli 启动中断后的收尾出错: reason=release_failed")
            raise
        self._started = True
        logger.info("Patchouli 已启动: public_routes=%d", len(self._mounted_routes))

    async def stop(self) -> None:
        """先切断新的公开请求，再撤下局部路由、清空感知的观察，最后闭馆。

        启动失败或被取消后可以再次调用。实例尚未启动或已经停止时也可以安全调用。

        除进展的写作之外，各项请求从进入路由到最后一次读写文件都不让出事件循环，撤下路由时没有
        还在使用书库的请求。写作会等待模型：经局部总线请求写作的调用方要等请求退出再停止。
        感知的游标与候选只对这一次开馆有效，重新开馆后从首次扫描开始。
        """
        self._started = False
        self._unmount_public_routes()
        self._runtime.unmount_local_routes()
        self._runtime.perception.clear()
        await self._runtime.memory_library.close()

    async def health(self) -> dict[str, Any]:
        """``empty`` 表示书库里没有任何库；装配了库时区分运行中（``ok``）与未运行（``stopped``）。"""
        if self._runtime.memory_library.empty:
            return {"status": "empty"}
        return {"status": "ok" if self._started else "stopped"}

    def _mount_public_routes(self) -> None:
        """挂载启用的业务的公开路由；任何一个名称已被占用时都不挂载，保留原来的处理者。"""
        bindings = self._runtime.public_routes
        occupied = {binding.route for binding in bindings}.intersection(
            self._global_bus.list_routes()
        )
        if occupied:
            raise RuntimeError(f"全局总线上已有同名的公开路由: {', '.join(sorted(occupied))}")
        for binding in bindings:
            # 先记下再注册：注册途中出错时，这条路由可能已经写入总线，同样要撤下。
            self._mounted_routes.append(binding.route)
            self._global_bus.register(binding.route, binding.handler)

    def _unmount_public_routes(self) -> None:
        """按挂载的逆序撤下这个实例挂上的公开路由；借用总线上别人的处理者不动。"""
        while self._mounted_routes:
            self._global_bus.unregister(self._mounted_routes.pop())


__all__ = ["PatchouliSystem"]
