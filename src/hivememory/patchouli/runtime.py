"""PatchouliRuntime：Patchouli 的内部装配。"""

from __future__ import annotations

from hivememory.components.bus.async_bus import AsyncSystemBus
from hivememory.components.bus.binding import RouteBinding
from hivememory.config.patchouli import PatchouliConfig
from hivememory.config.shared import EmbeddingConfig
from hivememory.memory_library.library import MemoryLibrary
from hivememory.patchouli.application.agent_profiles import AgentProfilePublicApi
from hivememory.patchouli.application.topics import TopicPublicApi
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.contracts.public_routes import PatchouliRoutes
from hivememory.patchouli.services.agent_profiles import AgentProfileFamiliar
from hivememory.patchouli.services.topics import TopicFamiliar


class PatchouliRuntime:
    """构造并持有局部总线与书库，按配置逐项装配启用的业务。

    只建立依赖，不访问磁盘，也不接触全局总线，构造失败时可以直接放弃。启停的先后由
    PatchouliSystem 决定。

    ``public_routes`` 是启用的业务要开放的公开路由，由门面挂载；没有启用业务时为空。
    """

    def __init__(
        self, config: PatchouliConfig, *, embedding: EmbeddingConfig | None = None
    ) -> None:
        self.local_bus = AsyncSystemBus()
        self.memory_library = MemoryLibrary(config.memory_library)
        self.public_routes: tuple[RouteBinding, ...] = ()

        if config.agent_profiles.enabled:
            self.public_routes += self._assemble_agent_profiles()
        if config.topics.enabled:
            self.public_routes += self._assemble_topics()
        # 进展库与记录库只由书库持有并开闭，不挂载路由。
        if config.short_term.enabled:
            self.memory_library.add_short_term()
        if config.mid_term.enabled:
            if config.mid_term.index_enabled:
                self.memory_library.add_mid_term(qdrant=config.storage, embedding=embedding)
            else:
                self.memory_library.add_mid_term()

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

    def _assemble_topics(self) -> tuple[RouteBinding, ...]:
        """装配话题库、使魔与公开 API，返回要开放的公开路由。"""
        familiar = TopicFamiliar(self.memory_library.add_topics())
        self.local_bus.register(PatchouliLocalRoutes.TOPIC_RECEIVE, familiar.receive)

        api = TopicPublicApi(self.local_bus)
        return (RouteBinding.of(PatchouliRoutes.TOPIC_RECEIVE, api.receive_interaction),)


__all__ = ["PatchouliRuntime"]
