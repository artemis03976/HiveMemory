"""PatchouliSystem：Patchouli 的门面，独立调用方与完整宿主使用同一个入口。

只在运行期间挂载启用的业务的两级路由；经全局总线请求其余契约，以路由未注册失败。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from hivememory.components.bus.async_bus import AsyncSystemBus
from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.components.scheduler.async_scheduler import AsyncMaintenanceScheduler
from hivememory.config.patchouli import PatchouliConfig
from hivememory.config.runtime import MaintenanceTasksConfig
from hivememory.config.shared import EmbeddingConfig
from hivememory.core.contracts.subsystem import SubsystemProtocol
from hivememory.core.models.model_definition import ModelSelection
from hivememory.patchouli.runtime import PatchouliRuntime

if TYPE_CHECKING:
    from hivememory.infrastructure.llm.base import BaseLLMService, LLMRequestParams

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
        clock: Callable[[], float] = time.time,
        embedding: EmbeddingConfig | None = None,
        llm_service: BaseLLMService | None = None,
        resolve_model: Callable[[ModelSelection], LLMRequestParams] | None = None,
        maintenance: MaintenanceTasksConfig | None = None,
        scheduler: AsyncMaintenanceScheduler | None = None,
    ) -> None:
        """``clock`` 只交给话题库，作为建题与首次接收一轮的取时，缺省用系统时间；重现历史接收时刻的
        调用方在每次交付前设定它。

        ``embedding`` 只在中期记录库选用检索索引时使用，选用时必须给出。

        ``llm_service`` 与把模型选择解析为请求参数的 ``resolve_model`` 只在选用进展的写作时使用，
        选用时都必须给出。``maintenance`` 是周期维护的配置段，不给出时不请求周期检查；规划、写作与
        周期检查同时选用时必须给出 ``scheduler``，运行期间在它上面登记检查。借来的模型服务与调度器
        都不由这里启停或关闭。
        """
        # 借用的总线：只撤下自己挂载的路由，不关闭它。
        self._global_bus = global_bus
        self._runtime = PatchouliRuntime(
            config,
            clock=clock,
            embedding=embedding,
            llm_service=llm_service,
            resolve_model=resolve_model,
            maintenance=maintenance,
        )
        if self._runtime.scan_spec is not None and scheduler is None:
            raise ValueError("感知的周期检查需要调度器")
        self._scheduler = scheduler
        self._scan_key: str | None = None
        self._mounted_routes: list[str] = []
        self._started = False

    @property
    def name(self) -> str:
        return "patchouli"

    @property
    def local_bus(self) -> AsyncSystemBus:
        """这个实例自己的局部总线，跨启停是同一条；只在运行期间挂着启用的业务的局部路由。

        自行装配独立实例的调用方可以直接请求已挂载的路由，不在上面注册、替换或撤下处理者。总线本身
        不做权限隔离，接入宿主时其他子系统只经全局总线的公开路由请求。
        """
        return self._runtime.local_bus

    async def start(self) -> None:
        """先开馆，再挂载局部路由、启动进展的消费者，然后对外挂载公开路由，最后在调度器上登记周期
        检查；运行中重复调用没有效果。

        调度器上已有同名的任务时启动失败，不覆盖它。途中失败或被取消时，按停机顺序收尾，
        再传出原来的错误或取消。
        """
        if self._started:
            return
        runtime = self._runtime
        try:
            await runtime.memory_library.open()
            runtime.mount_local_routes()
            if runtime.progress is not None:
                runtime.progress.start()
            self._mount_public_routes()
            self._register_scan()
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
        """先撤销周期检查、切断新的公开请求，再停下进展的消费者，然后撤下局部路由、清空感知的观察，
        最后闭馆。

        启动失败或被取消后可以再次调用。实例尚未启动或已经停止时也可以安全调用。

        除进展的写作之外，各项请求从进入路由到最后一次读写文件都不让出事件循环，撤下路由时没有
        还在使用书库的请求。写作会等待模型：消费者停止接纳之后，已领取的一项写完、消费者退出才
        撤下局部路由；尚未领取的任务一并丢弃。单独组合写作能力、经局部总线请求写作的调用方要等
        请求退出再停止。感知的游标与候选只对这一次开馆有效，重新开馆后从首次扫描开始。
        """
        self._started = False
        runtime = self._runtime
        if self._scan_key is not None:
            assert self._scheduler is not None
            self._scheduler.unregister(self._scan_key)
            self._scan_key = None
        self._unmount_public_routes()
        try:
            if runtime.progress is not None:
                await runtime.progress.stop()
        finally:
            runtime.unmount_local_routes()
            runtime.perception.clear()
            await runtime.memory_library.close()

    async def health(self) -> dict[str, Any]:
        """``empty`` 表示书库里没有任何库；装配了库时区分运行中（``ok``）与未运行（``stopped``）。"""
        if self._runtime.memory_library.empty:
            return {"status": "empty"}
        return {"status": "ok" if self._started else "stopped"}

    def _register_scan(self) -> None:
        """在借来的调度器上登记周期检查；调度器允许同名覆盖，先核对任务键，只撤销自己登记的任务。"""
        spec = self._runtime.scan_spec
        if spec is None:
            return
        assert self._scheduler is not None
        if any(task.task_key == spec.task_key for task in self._scheduler.list_tasks()):
            raise RuntimeError(f"调度器上已有同名的维护任务: {spec.task_key}")
        # 先记下再登记：登记途中出错时也按这个键撤销，键不在调度器上时撤销没有效果。
        self._scan_key = spec.task_key
        self._scheduler.register(spec, self._runtime.perception.scan)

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
