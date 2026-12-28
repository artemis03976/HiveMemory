"""PatchouliRuntime：Patchouli 的内部装配。"""

from __future__ import annotations

from hivememory.components.bus.async_bus import AsyncSystemBus
from hivememory.components.bus.binding import RouteBinding
from hivememory.config.patchouli import PatchouliConfig, PerceptionConfig
from hivememory.config.shared import EmbeddingConfig
from hivememory.core.models import WorkspaceIdentity
from hivememory.engines.perception import MemoryPerceptionEngine
from hivememory.memory_library.library import MemoryLibrary
from hivememory.memory_library.short_term.store import ShortTermMemoryStore
from hivememory.patchouli.application.agent_profiles import AgentProfilePublicApi
from hivememory.patchouli.application.topics import TopicPublicApi
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.contracts.public_routes import PatchouliRoutes
from hivememory.patchouli.services.agent_profiles import AgentProfileFamiliar
from hivememory.patchouli.services.perception import PerceptionFamiliar
from hivememory.patchouli.services.topics import TopicFamiliar


class PatchouliRuntime:
    """构造并持有局部总线与书库，按配置逐项装配启用的业务。

    只建立依赖，不访问磁盘，也不接触全局总线，构造失败时可以直接放弃。启停的先后由
    PatchouliSystem 决定。

    ``public_routes`` 是启用的业务要开放的公开路由，由门面挂载；没有启用业务时为空。``perception``
    是装配了感知时的感知使魔，只在局部总线上规划，闭馆时由门面清空它的观察。
    """

    def __init__(
        self, config: PatchouliConfig, *, embedding: EmbeddingConfig | None = None
    ) -> None:
        self.local_bus = AsyncSystemBus()
        self.memory_library = MemoryLibrary(config.memory_library)
        self.public_routes: tuple[RouteBinding, ...] = ()
        self.perception: PerceptionFamiliar | None = None

        if config.agent_profiles.enabled:
            self.public_routes += self._assemble_agent_profiles()
        topics: TopicFamiliar | None = None
        if config.topics.enabled:
            topics = TopicFamiliar(self.memory_library.add_topics())
            self.public_routes += self._assemble_topics(topics)
        # 进展库与记录库只由书库持有并开闭，不挂载公开路由。
        short_term: ShortTermMemoryStore | None = None
        if config.short_term.enabled:
            short_term = self.memory_library.add_short_term()
        if config.mid_term.enabled:
            if config.mid_term.index_enabled:
                self.memory_library.add_mid_term(qdrant=config.storage, embedding=embedding)
            else:
                self.memory_library.add_mid_term()
        if config.perception.enabled:
            # 不替调用方启用缺少的业务：感知只读它们，开关仍由各自的配置决定。
            if topics is None or short_term is None:
                raise ValueError("感知需要同时启用话题与短期进展")
            self.perception = self._assemble_perception(config.perception, topics, short_term)

    def _assemble_agent_profiles(self) -> tuple[RouteBinding, ...]:
        """装配图纸库、使魔与公开 API，返回要开放的公开路由。"""
        familiar = AgentProfileFamiliar(self.memory_library.add_agent_profiles())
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

    def _assemble_topics(self, familiar: TopicFamiliar) -> tuple[RouteBinding, ...]:
        """为话题使魔接上接收路由与公开 API，返回要开放的公开路由。"""
        self.local_bus.register(PatchouliLocalRoutes.TOPIC_RECEIVE, familiar.receive)

        api = TopicPublicApi(self.local_bus)
        return (RouteBinding.of(PatchouliRoutes.TOPIC_RECEIVE, api.receive_interaction),)

    def _assemble_perception(
        self, config: PerceptionConfig, topics: TopicFamiliar, short_term: ShortTermMemoryStore
    ) -> PerceptionFamiliar:
        """在局部总线上接通感知读取两座库的路径与规划入口；不挂载公开路由。"""

        async def last_positions(
            *, belong_to: WorkspaceIdentity, topic_ids: tuple[str, ...]
        ) -> dict[str, int]:
            return short_term.last_positions(belong_to, topic_ids)

        familiar = PerceptionFamiliar(
            bus=self.local_bus,
            engine=MemoryPerceptionEngine(
                after_seconds=config.progress_record_after_seconds,
                after_tokens=config.progress_record_after_tokens,
            ),
        )
        self.local_bus.register(PatchouliLocalRoutes.TOPIC_SCAN_TIMELINES, topics.scan_timelines)
        self.local_bus.register(
            PatchouliLocalRoutes.TOPIC_GET_INTERACTIONS, topics.get_interactions
        )
        self.local_bus.register(PatchouliLocalRoutes.SHORT_TERM_LAST_POSITIONS, last_positions)
        self.local_bus.register(
            PatchouliLocalRoutes.PERCEPTION_PLAN_PROGRESS_TASKS, familiar.plan_progress_tasks
        )
        return familiar


__all__ = ["PatchouliRuntime"]
