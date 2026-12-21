"""Patchouli 跨系统总线桥。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from hivememory.components.bus.binding import RouteBinding
from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.core.contracts.events import GlobalEvents
from hivememory.core.models import PendingAtomSettlement
from hivememory.core.models.memory_change import MemoryChangeEvent
from hivememory.patchouli.contracts.local_events import PatchouliLocalEvents
from hivememory.patchouli.contracts.public_routes import PatchouliRoutes
from hivememory.patchouli.runtime.bus import PatchouliBus
from hivememory.patchouli.service import PatchouliService

if TYPE_CHECKING:
    from hivememory.patchouli.application.agent_profile_management_service import (
        AgentProfileManagementService,
    )
    from hivememory.patchouli.application.interaction_submission_service import (
        InteractionSubmissionService,
    )
    from hivememory.patchouli.application.memory_intent_submission_service import (
        MemoryIntentSubmissionService,
    )
    from hivememory.patchouli.application.memory_management_service import MemoryManagementService
    from hivememory.patchouli.application.memory_task_management_service import (
        MemoryTaskManagementService,
    )
    from hivememory.patchouli.application.model_readiness_service import ModelReadinessService
    from hivememory.patchouli.application.topic_management_service import TopicManagementService


@dataclass(frozen=True)
class PatchouliPublicApi:
    """PatchouliBridge 挂载的 Patchouli 公开 API 面。"""

    chat: PatchouliService
    memory: MemoryManagementService
    memory_tasks: MemoryTaskManagementService
    agent_profiles: AgentProfileManagementService
    interactions: InteractionSubmissionService
    memory_intents: MemoryIntentSubmissionService
    topics: TopicManagementService
    readiness: ModelReadinessService


class PatchouliBridge:
    """把 Patchouli 局部能力与事件桥接到系统级总线。"""

    def __init__(
        self,
        *,
        local_bus: PatchouliBus | None = None,
        public_api: PatchouliPublicApi,
        global_bus: GlobalSystemBus | None = None,
    ) -> None:
        if local_bus is None:
            raise ValueError("PatchouliBridge requires a PatchouliBus")
        self._local_bus = local_bus
        self._public_api = public_api
        self._global_bus = global_bus
        # 本桥注册过的公开路由，按注册先后；卸下时只注销这些路由。
        self._public_routes: list[str] = []
        self._local_events_registered = False

    @property
    def public_routes_registered(self) -> bool:
        return bool(self._public_routes)

    def mount(self) -> None:
        """注册局部事件的转发与公开路由。中途失败时，已完成的部分照样由 ``unmount`` 撤销。"""
        if not self._local_events_registered:
            # 先记下再订阅：退订只移除本桥的回调，没有订阅上的事件退订时什么也不做。
            self._local_events_registered = True
            self._register_local_event_bridges()

        if self._global_bus is not None and not self._public_routes:
            self._register_public_routes()

    def unmount(self) -> None:
        """撤销本次已完成的挂载，不触碰其他组件的注册；没有挂载时什么也不做。"""
        self._unregister_public_routes()

        if self._local_events_registered:
            self._unregister_local_event_bridges()
            self._local_events_registered = False

    def _public_route_bindings(self) -> list[RouteBinding]:
        return [
            RouteBinding.of(
                PatchouliRoutes.MEMORY_CREATE,
                self._public_api.memory.create_memory,
            ),
            RouteBinding.of(
                PatchouliRoutes.MEMORY_LIST,
                self._public_api.memory.list_memories,
            ),
            RouteBinding.of(
                PatchouliRoutes.MEMORY_GET,
                self._public_api.memory.get_memory,
            ),
            RouteBinding.of(
                PatchouliRoutes.MEMORY_UPDATE,
                self._public_api.memory.update_memory,
            ),
            RouteBinding.of(
                PatchouliRoutes.MEMORY_DELETE,
                self._public_api.memory.delete_memory,
            ),
            RouteBinding.of(
                PatchouliRoutes.MEMORY_RECORD_FEEDBACK,
                self._public_api.memory.record_feedback,
            ),
            RouteBinding.of(
                PatchouliRoutes.MEMORY_TASK_LIST,
                self._public_api.memory_tasks.list_memory_tasks,
            ),
            RouteBinding.of(
                PatchouliRoutes.MEMORY_TASK_GET,
                self._public_api.memory_tasks.get_memory_task,
            ),
            RouteBinding.of(
                PatchouliRoutes.MEMORY_TASK_CANCEL,
                self._public_api.memory_tasks.cancel_memory_task,
            ),
            RouteBinding.of(
                PatchouliRoutes.AGENT_PROFILE_CREATE,
                self._public_api.agent_profiles.create_agent_profile,
            ),
            RouteBinding.of(
                PatchouliRoutes.AGENT_PROFILE_UPDATE,
                self._public_api.agent_profiles.update_agent_profile,
            ),
            RouteBinding.of(
                PatchouliRoutes.AGENT_PROFILE_DELETE,
                self._public_api.agent_profiles.delete_agent_profile,
            ),
            RouteBinding.of(
                PatchouliRoutes.AGENT_PROFILE_SEED_PRESETS,
                self._public_api.agent_profiles.seed_preset_agent_profiles,
            ),
            RouteBinding.of(
                PatchouliRoutes.AGENT_PROFILE_LIST,
                self._public_api.agent_profiles.list_agent_profiles,
            ),
            RouteBinding.of(
                PatchouliRoutes.TOPIC_LIST_ACTIVE,
                self._public_api.topics.list_active_topics,
            ),
            RouteBinding.of(
                PatchouliRoutes.TOPIC_GET_DETAIL,
                self._public_api.topics.get_topic_detail,
            ),
            RouteBinding.of(
                PatchouliRoutes.TOPIC_GET_DATA,
                self._public_api.topics.get_topic_data,
            ),
            RouteBinding.of(
                PatchouliRoutes.TOPIC_READ_HISTORY,
                self._public_api.topics.read_history,
            ),
            RouteBinding.of(
                PatchouliRoutes.TOPIC_OF_INTERACTION,
                self._public_api.topics.topic_of_interaction,
            ),
            RouteBinding.of(
                PatchouliRoutes.MEMORY_RETRIEVE,
                self._public_api.memory.retrieve,
            ),
            RouteBinding.of(
                PatchouliRoutes.MEMORY_RETRIEVE_BY_ALIASES,
                self._public_api.memory.retrieve_by_aliases,
            ),
            RouteBinding.of(
                PatchouliRoutes.GET_AGENT_PROFILE,
                self._public_api.agent_profiles.get_agent_profile,
            ),
            RouteBinding.of(
                PatchouliRoutes.MEMORY_READ,
                self._public_api.memory.read_memory,
            ),
            RouteBinding.of(
                PatchouliRoutes.INTERACTION_SUBMIT,
                self._public_api.interactions.submit_interaction,
            ),
            RouteBinding.of(
                PatchouliRoutes.MEMORY_INTENT_SUBMIT,
                self._public_api.memory_intents.submit_memory_intent,
            ),
            RouteBinding.of(
                PatchouliRoutes.PREPARE_TOPIC,
                self._public_api.topics.prepare_topic,
            ),
            RouteBinding.of(
                PatchouliRoutes.SETTLE_AND_RETIRE_TOPIC,
                self._public_api.topics.settle_and_retire_topic,
            ),
            RouteBinding.of(
                PatchouliRoutes.DELETE_TOPIC,
                self._public_api.topics.delete_topic,
            ),
            RouteBinding.of(
                PatchouliRoutes.RECORD_MEMORY_CITATION,
                self._public_api.chat.record_memory_citation,
            ),
            RouteBinding.of(
                PatchouliRoutes.RECORD_RETRIEVAL_HITS,
                self._public_api.chat.record_retrieval_hits,
            ),
            RouteBinding.of(
                PatchouliRoutes.STORAGE_AVAILABLE,
                self._public_api.chat.storage_available,
            ),
            RouteBinding.of(
                PatchouliRoutes.WARMUP_MODELS,
                self._public_api.readiness.warmup_models,
            ),
            RouteBinding.of(
                PatchouliRoutes.PREFETCH_MODELS,
                self._public_api.readiness.prefetch_models,
            ),
            RouteBinding.of(
                PatchouliRoutes.MODELS_READY,
                self._public_api.readiness.is_models_ready,
            ),
            RouteBinding.of(
                PatchouliRoutes.MODELS_FAILED,
                self._public_api.readiness.failed_models,
            ),
        ]

    def _register_public_routes(self) -> None:
        if self._global_bus is None:
            return
        for route, handler in self._public_route_bindings():
            self._global_bus.register(route, handler)
            self._public_routes.append(route)

    def _unregister_public_routes(self) -> None:
        routes, self._public_routes = self._public_routes, []
        if self._global_bus is None:
            return
        for route in routes:
            self._global_bus.unregister(route)

    def _register_local_event_bridges(self) -> None:
        self._local_bus.subscribe(
            PatchouliLocalEvents.PENDING_ATOM_MERGED,
            self._forward_pending_atom_merged,
        )
        self._local_bus.subscribe(
            PatchouliLocalEvents.MEMORY_CHANGED,
            self._forward_memory_changed,
        )
        self._local_bus.subscribe(
            PatchouliLocalEvents.PENDING_ATOM_SETTLED,
            self._forward_pending_atom_settled,
        )
        self._local_bus.subscribe(
            PatchouliLocalEvents.PENDING_ATOM_FAILED,
            self._forward_pending_atom_failed,
        )
        self._local_bus.subscribe(
            PatchouliLocalEvents.PENDING_ATOM_CANCELLED,
            self._forward_pending_atom_cancelled,
        )

    def _unregister_local_event_bridges(self) -> None:
        self._local_bus.unsubscribe(
            PatchouliLocalEvents.PENDING_ATOM_MERGED,
            self._forward_pending_atom_merged,
        )
        self._local_bus.unsubscribe(
            PatchouliLocalEvents.MEMORY_CHANGED,
            self._forward_memory_changed,
        )
        self._local_bus.unsubscribe(
            PatchouliLocalEvents.PENDING_ATOM_SETTLED,
            self._forward_pending_atom_settled,
        )
        self._local_bus.unsubscribe(
            PatchouliLocalEvents.PENDING_ATOM_FAILED,
            self._forward_pending_atom_failed,
        )
        self._local_bus.unsubscribe(
            PatchouliLocalEvents.PENDING_ATOM_CANCELLED,
            self._forward_pending_atom_cancelled,
        )

    async def _forward_memory_changed(self, *, payload: MemoryChangeEvent) -> None:
        """内联转发失效通知，不回填或解释 canonical 内容。"""
        if self._global_bus is None:
            return
        await self._global_bus.publish(GlobalEvents.PATCHOULI_MEMORY_CHANGED, payload=payload)

    async def _forward_pending_atom_settled(self, *, settlement) -> None:
        if self._global_bus is None:
            return
        await self._global_bus.publish(
            GlobalEvents.PENDING_ATOM_SETTLED,
            settlement=settlement,
        )

    async def _forward_pending_atom_failed(
        self, *, pending_alias: str, intent_id: str, reason: str | None = None
    ) -> None:
        if self._global_bus is None:
            return
        await self._global_bus.publish(
            GlobalEvents.PENDING_ATOM_FAILED,
            pending_alias=pending_alias,
            intent_id=intent_id,
            reason=reason,
        )

    async def _forward_pending_atom_merged(
        self, *, settlement: PendingAtomSettlement, absorbed_memory_uuid: str
    ) -> None:
        """转发合并后的句柄改指，保留用于匹配旧结算的被吸收身份。"""
        if self._global_bus is None:
            return
        await self._global_bus.publish(
            GlobalEvents.PENDING_ATOM_MERGED,
            settlement=settlement,
            absorbed_memory_uuid=absorbed_memory_uuid,
        )

    async def _forward_pending_atom_cancelled(self, *, pending_alias: str, intent_id: str) -> None:
        if self._global_bus is None:
            return
        await self._global_bus.publish(
            GlobalEvents.PENDING_ATOM_CANCELLED,
            pending_alias=pending_alias,
            intent_id=intent_id,
        )


__all__ = ["PatchouliBridge", "PatchouliPublicApi"]
