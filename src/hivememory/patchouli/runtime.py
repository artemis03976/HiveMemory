"""PatchouliRuntime：Patchouli 的内部装配。"""

from __future__ import annotations

from hivememory.components.bus.async_bus import AsyncSystemBus
from hivememory.components.bus.binding import RouteBinding
from hivememory.config.patchouli import PatchouliConfig
from hivememory.config.shared import EmbeddingConfig
from hivememory.engines.perception import MemoryPerceptionEngine
from hivememory.memory_library.library import MemoryLibrary
from hivememory.patchouli.application.agent_profiles import AgentProfilePublicApi
from hivememory.patchouli.application.topics import TopicPublicApi
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.contracts.public_routes import PatchouliRoutes
from hivememory.patchouli.services.agent_profiles import AgentProfileFamiliar
from hivememory.patchouli.services.perception import PerceptionFamiliar
from hivememory.patchouli.services.short_term import ShortTermFamiliar
from hivememory.patchouli.services.topics import TopicFamiliar


class PatchouliRuntime:
    """构造并持有局部总线、书库与各业务的使魔，按配置选用依赖并接通路由。

    只建立依赖，不访问磁盘，也不接触全局总线，构造失败时可以直接放弃。启停的先后由
    PatchouliSystem 决定。

    图纸、话题、短期与感知的使魔总是各有一个，随这个实例跨启停复用；配置只决定交给它们哪些库或
    引擎。局部路由随提供这项能力的依赖接通，缺少依赖的能力不挂路由。``public_routes`` 是启用的
    业务要开放的公开路由，由门面挂载；没有启用业务时为空。
    """

    def __init__(
        self, config: PatchouliConfig, *, embedding: EmbeddingConfig | None = None
    ) -> None:
        self.local_bus = AsyncSystemBus()
        self.memory_library = MemoryLibrary(config.memory_library)
        self.public_routes: tuple[RouteBinding, ...] = ()
        bus, library = self.local_bus, self.memory_library

        profiles = library.add_agent_profiles() if config.agent_profiles.enabled else None
        topics = library.add_topics() if config.topics.enabled else None
        progress = library.add_short_term() if config.short_term.enabled else None
        # 记录库只由书库持有并开闭，没有使魔，也不挂载路由。
        if config.mid_term.enabled:
            if config.mid_term.index_enabled:
                library.add_mid_term(qdrant=config.storage, embedding=embedding)
            else:
                library.add_mid_term()

        engine: MemoryPerceptionEngine | None = None
        if config.perception.enabled:
            # 不替调用方启用缺少的业务：规划只读它们，开关仍由各自的配置决定。
            if topics is None or progress is None:
                raise ValueError("感知需要同时启用话题与短期进展")
            engine = MemoryPerceptionEngine(
                after_seconds=config.perception.progress_record_after_seconds,
                after_tokens=config.perception.progress_record_after_tokens,
            )

        self.agent_profiles = AgentProfileFamiliar(profiles)
        self.topics = TopicFamiliar(topics)
        self.short_term = ShortTermFamiliar(progress)
        self.perception = PerceptionFamiliar(bus=bus, engine=engine)

        if profiles is not None:
            self.public_routes += self._assemble_agent_profiles(self.agent_profiles)
        if topics is not None:
            bus.register(PatchouliLocalRoutes.TOPIC_RECEIVE, self.topics.receive)
            bus.register(PatchouliLocalRoutes.TOPIC_SCAN_TIMELINES, self.topics.scan_timelines)
            bus.register(PatchouliLocalRoutes.TOPIC_GET_INTERACTIONS, self.topics.get_interactions)
            api = TopicPublicApi(bus)
            self.public_routes += (
                RouteBinding.of(PatchouliRoutes.TOPIC_RECEIVE, api.receive_interaction),
            )
        if progress is not None:
            bus.register(
                PatchouliLocalRoutes.SHORT_TERM_LAST_POSITIONS, self.short_term.last_positions
            )
        if engine is not None:
            bus.register(
                PatchouliLocalRoutes.PERCEPTION_PLAN_PROGRESS_TASKS,
                self.perception.plan_progress_tasks,
            )

    def _assemble_agent_profiles(self, familiar: AgentProfileFamiliar) -> tuple[RouteBinding, ...]:
        """为图纸使魔接上局部入口与公开 API，返回要开放的公开路由。"""
        self.local_bus.register(PatchouliLocalRoutes.AGENT_PROFILE_CREATE, familiar.create)
        self.local_bus.register(PatchouliLocalRoutes.AGENT_PROFILE_UPDATE, familiar.update)
        self.local_bus.register(PatchouliLocalRoutes.AGENT_PROFILE_LIST, familiar.list)
        self.local_bus.register(PatchouliLocalRoutes.AGENT_PROFILE_DELETE, familiar.delete)
        self.local_bus.register(PatchouliLocalRoutes.AGENT_PROFILE_RESOLVE, familiar.resolve)

        api = AgentProfilePublicApi(self.local_bus)
        return (
            RouteBinding.of(PatchouliRoutes.AGENT_PROFILE_CREATE, api.create_agent_profile),
            RouteBinding.of(PatchouliRoutes.AGENT_PROFILE_UPDATE, api.update_agent_profile),
            RouteBinding.of(PatchouliRoutes.AGENT_PROFILE_LIST, api.list_agent_profiles),
            RouteBinding.of(PatchouliRoutes.AGENT_PROFILE_DELETE, api.delete_agent_profile),
            RouteBinding.of(PatchouliRoutes.GET_AGENT_PROFILE, api.get_agent_profile),
        )


__all__ = ["PatchouliRuntime"]
