"""PatchouliRuntime：Patchouli 的内部装配。"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from hivememory.components.bus.async_bus import AsyncSystemBus
from hivememory.components.bus.binding import RouteBinding
from hivememory.components.scheduler.models import MaintenanceTaskSpec
from hivememory.config.patchouli import PatchouliConfig, PerceptionConfig
from hivememory.config.runtime import MaintenanceTasksConfig
from hivememory.config.shared import EmbeddingConfig
from hivememory.core.models.model_definition import ModelSelection
from hivememory.engines.generation import Librarian
from hivememory.engines.perception import MemoryPerceptionEngine
from hivememory.memory_library.library import MemoryLibrary
from hivememory.patchouli.application.agent_profiles import AgentProfilePublicApi
from hivememory.patchouli.application.topics import TopicPublicApi
from hivememory.patchouli.control.progress import ProgressGenerationController
from hivememory.patchouli.route_bindings import (
    perception_local_bindings,
    profile_local_bindings,
    profile_public_bindings,
    progress_accept_bindings,
    progress_write_bindings,
    short_term_local_bindings,
    topic_local_bindings,
    topic_public_bindings,
)
from hivememory.patchouli.services.agent_profiles import AgentProfileFamiliar
from hivememory.patchouli.services.perception import PerceptionFamiliar
from hivememory.patchouli.services.short_term import ShortTermFamiliar
from hivememory.patchouli.services.topics import TopicFamiliar

if TYPE_CHECKING:
    from hivememory.infrastructure.llm.base import BaseLLMService, LLMRequestParams


class PatchouliRuntime:
    """构造并持有局部总线、书库与各业务的使魔，按配置选用依赖并选出两级路由的绑定。

    只建立依赖，不访问磁盘，构造完成时两条总线上都还没有这个实例的处理者，构造失败时可以直接放弃。
    何时挂载由 PatchouliSystem 的启停决定。

    图纸、话题、短期与感知的使魔总是各有一个，随这个实例跨启停复用；配置只决定交给它们哪些库或
    引擎。``local_routes`` 与 ``public_routes`` 只含装配了依赖的能力，缺少依赖的能力不挂路由；
    两份绑定在构造时确定，同一实例重新启动时照原样挂载。

    ``clock`` 只交给话题库，作为建题与首次接收一轮的取时；进展库与感知照旧各自取时。

    进展的写作是唯一用到模型的能力：选用它时才解析 ``patchouli.llm``，在构造时解析一次，找不到
    模型或缺少模型依赖都在开馆之前失败。规划与写作都装配了、并且调用方开启了周期检查时，才装配
    进展的接纳与执行，以及交给调度器的周期检查规格；``progress`` 与 ``scan_spec`` 在其余情况下为空。
    """

    def __init__(
        self,
        config: PatchouliConfig,
        *,
        clock: Callable[[], float] = time.time,
        embedding: EmbeddingConfig | None = None,
        llm_service: BaseLLMService | None = None,
        resolve_model: Callable[[ModelSelection], LLMRequestParams] | None = None,
        maintenance: MaintenanceTasksConfig | None = None,
    ) -> None:
        self.local_bus = AsyncSystemBus()
        self.memory_library = MemoryLibrary(config.memory_library)
        bus, library = self.local_bus, self.memory_library
        short = config.short_term

        profiles = library.add_agent_profiles() if config.agent_profiles.enabled else None
        topics = library.add_topics(clock=clock) if config.topics.enabled else None
        progress = library.add_short_term() if short.enabled else None
        # 记录库只由书库持有并开闭，没有使魔，也不挂载路由。
        if config.mid_term.enabled:
            if config.mid_term.index_enabled:
                library.add_mid_term(qdrant=config.storage, embedding=embedding)
            else:
                library.add_mid_term()

        # 不替调用方启用缺少的业务：规划与写作都读写这两座库，开关仍由各自的配置决定。
        if (config.perception.enabled or short.generation_enabled) and (
            topics is None or progress is None
        ):
            raise ValueError("进展的规划与写作都需要同时启用话题与短期进展")

        engine = self._build_perception_engine(config.perception)
        librarian, params = self._build_progress_writer(config, llm_service, resolve_model)

        self.agent_profiles = AgentProfileFamiliar(profiles)
        self.topics = TopicFamiliar(topics)
        self.short_term = ShortTermFamiliar(
            progress,
            bus=bus,
            librarian=librarian,
            params=params,
            timeout=short.generation_timeout_seconds,
        )
        self.perception = PerceptionFamiliar(bus=bus, engine=engine)

        self.progress: ProgressGenerationController | None
        self.scan_spec: MaintenanceTaskSpec | None
        self.progress, self.scan_spec = self._build_progress_schedule(
            engine, librarian, maintenance
        )

        # 使魔总是存在，是否选入由依赖是否装配决定。公开 API 只持有本实例的局部总线。
        self.local_routes: tuple[RouteBinding, ...] = ()
        self.public_routes: tuple[RouteBinding, ...] = ()
        if profiles is not None:
            self.local_routes += profile_local_bindings(self.agent_profiles)
            self.public_routes += profile_public_bindings(AgentProfilePublicApi(bus))
        if topics is not None:
            self.local_routes += topic_local_bindings(self.topics)
            self.public_routes += topic_public_bindings(TopicPublicApi(bus))
        if progress is not None:
            self.local_routes += short_term_local_bindings(self.short_term, self.progress)
        if engine is not None:
            self.local_routes += perception_local_bindings(self.perception)
        if librarian is not None:
            self.local_routes += progress_write_bindings(self.short_term)
        if self.progress is not None:
            self.local_routes += progress_accept_bindings(self.progress)

    @staticmethod
    def _build_perception_engine(config: PerceptionConfig) -> MemoryPerceptionEngine | None:
        if not config.enabled:
            return None
        return MemoryPerceptionEngine(
            after_seconds=config.progress_record_after_seconds,
            after_tokens=config.progress_record_after_tokens,
        )

    @staticmethod
    def _build_progress_writer(
        config: PatchouliConfig,
        llm_service: BaseLLMService | None,
        resolve_model: Callable[[ModelSelection], LLMRequestParams] | None,
    ) -> tuple[Librarian, LLMRequestParams] | tuple[None, None]:
        if not config.short_term.generation_enabled:
            return None, None
        if config.llm is None or llm_service is None or resolve_model is None:
            raise ValueError("进展的写作需要模型选择、模型服务与模型解析")
        # 单步写作只要 JSON 正文，不能同时请求工具调用。其他使用方仍用原参数。
        params = resolve_model(config.llm).model_copy(update={"json_output": True, "tools": ()})
        return Librarian(llm_service), params

    def _build_progress_schedule(
        self,
        engine: MemoryPerceptionEngine | None,
        librarian: Librarian | None,
        maintenance: MaintenanceTasksConfig | None,
    ) -> tuple[ProgressGenerationController, MaintenanceTaskSpec] | tuple[None, None]:
        """只有周期检查会发起接纳，消费者与检查一起装配。"""
        if engine is None or librarian is None:
            return None, None
        if maintenance is None or not maintenance.enable_perception_scan:
            return None, None
        interval = maintenance.perception_scan_interval_seconds
        if interval <= 0:
            raise ValueError("感知的周期检查间隔必须大于零")
        spec = MaintenanceTaskSpec(
            owner="patchouli", name="perception_scan", interval_seconds=interval
        )
        return ProgressGenerationController(bus=self.local_bus), spec

    def mount_local_routes(self) -> None:
        """把选中的局部绑定挂上局部总线。"""
        for route, handler in self.local_routes:
            self.local_bus.register(route, handler)

    def unmount_local_routes(self) -> None:
        """撤下选中的局部绑定；局部总线归这个实例独占，没有挂上或只挂了一部分时也可以调用。"""
        for route, _ in self.local_routes:
            self.local_bus.unregister(route)


__all__ = ["PatchouliRuntime"]
