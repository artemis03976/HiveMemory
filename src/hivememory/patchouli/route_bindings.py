"""Patchouli 两级路由的声明式绑定：把已有的路由契约与提供它的处理者配成一对。

这里只配对，不操作总线、不读配置，也不构造使魔、控制器或公开 API。选用哪些绑定由运行时按装配了
的依赖决定，何时挂上总线由门面的启停决定。每条绑定经 ``RouteBinding.of`` 在汇总之前单独做静态
检查。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from hivememory.components.bus.binding import RouteBinding
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes as R
from hivememory.patchouli.contracts.public_routes import PatchouliRoutes as P

if TYPE_CHECKING:
    from hivememory.patchouli.application.agent_profiles import AgentProfilePublicApi
    from hivememory.patchouli.application.topics import TopicPublicApi
    from hivememory.patchouli.control.progress import ProgressGenerationController
    from hivememory.patchouli.services.agent_profiles import AgentProfileFamiliar
    from hivememory.patchouli.services.perception import PerceptionFamiliar
    from hivememory.patchouli.services.short_term import ShortTermFamiliar
    from hivememory.patchouli.services.topics import TopicFamiliar


def profile_local_bindings(familiar: AgentProfileFamiliar) -> tuple[RouteBinding, ...]:
    return (
        RouteBinding.of(R.AGENT_PROFILE_CREATE, familiar.create),
        RouteBinding.of(R.AGENT_PROFILE_UPDATE, familiar.update),
        RouteBinding.of(R.AGENT_PROFILE_LIST, familiar.list),
        RouteBinding.of(R.AGENT_PROFILE_DELETE, familiar.delete),
        RouteBinding.of(R.AGENT_PROFILE_RESOLVE, familiar.resolve),
    )


def profile_public_bindings(api: AgentProfilePublicApi) -> tuple[RouteBinding, ...]:
    return (
        RouteBinding.of(P.AGENT_PROFILE_CREATE, api.create_agent_profile),
        RouteBinding.of(P.AGENT_PROFILE_UPDATE, api.update_agent_profile),
        RouteBinding.of(P.AGENT_PROFILE_LIST, api.list_agent_profiles),
        RouteBinding.of(P.AGENT_PROFILE_DELETE, api.delete_agent_profile),
        RouteBinding.of(P.GET_AGENT_PROFILE, api.get_agent_profile),
    )


def topic_local_bindings(familiar: TopicFamiliar) -> tuple[RouteBinding, ...]:
    return (
        RouteBinding.of(R.TOPIC_RECEIVE, familiar.receive),
        RouteBinding.of(R.TOPIC_LIST_WORKSPACES, familiar.list_workspaces),
        RouteBinding.of(R.TOPIC_GET_TIMELINE_POSITIONS, familiar.get_timeline_positions),
        RouteBinding.of(R.TOPIC_GET_INTERACTIONS, familiar.get_interactions),
    )


def topic_public_bindings(api: TopicPublicApi) -> tuple[RouteBinding, ...]:
    return (RouteBinding.of(P.TOPIC_RECEIVE, api.receive_interaction),)


def short_term_local_bindings(
    familiar: ShortTermFamiliar, controller: ProgressGenerationController | None
) -> tuple[RouteBinding, ...]:
    """已写位置总由进展库回答；装配了进展的接纳与执行时，已安排位置由持有队列的控制器回答，
    否则没有排队的任务，已安排就是已写。"""
    scheduled = controller.scheduled_until if controller is not None else familiar.last_positions
    return (
        RouteBinding.of(R.SHORT_TERM_LAST_POSITIONS, familiar.last_positions),
        RouteBinding.of(R.SHORT_TERM_LIST_ENTRIES, familiar.list_entries),
        RouteBinding.of(R.SHORT_TERM_GET_SCHEDULED_UNTIL, scheduled),
    )


def progress_write_bindings(familiar: ShortTermFamiliar) -> tuple[RouteBinding, ...]:
    return (RouteBinding.of(R.SHORT_TERM_WRITE_PROGRESS, familiar.write_progress),)


def perception_local_bindings(familiar: PerceptionFamiliar) -> tuple[RouteBinding, ...]:
    return (RouteBinding.of(R.PERCEPTION_PLAN_PROGRESS_TASKS, familiar.plan_progress_tasks),)


def progress_accept_bindings(controller: ProgressGenerationController) -> tuple[RouteBinding, ...]:
    return (RouteBinding.of(R.PROGRESS_ACCEPT, controller.accept),)


__all__ = [
    "perception_local_bindings",
    "profile_local_bindings",
    "profile_public_bindings",
    "progress_accept_bindings",
    "progress_write_bindings",
    "short_term_local_bindings",
    "topic_local_bindings",
    "topic_public_bindings",
]
