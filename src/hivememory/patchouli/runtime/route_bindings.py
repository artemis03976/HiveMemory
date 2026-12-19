"""PatchouliRuntime 的声明式局部路由绑定。

只挂载运行时实际装配了的能力：话题、短期记忆的加工入口、Agent Profile 的解析与存储可用性。短期记忆
加工入口的路由在启动成功的实例上始终挂载，绑定在开库之后按实际情况选择
（:func:`build_short_term_route_bindings`）。
中期记忆与记忆生成的绑定保留在 :func:`build_memory_route_bindings`，它们没有装配时不挂载。
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Literal

from hivememory.components.bus.binding import RouteBinding
from hivememory.core.errors import ResourceUnavailableError
from hivememory.core.models import AgentProfile, WorkspaceIdentity
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.services.agent_profiles import resolve_agent_profile
from hivememory.patchouli.services.short_term import ShortTermFamiliar, check_progress_request

if TYPE_CHECKING:
    from hivememory.patchouli.runtime.core import PatchouliRuntime
    from hivememory.patchouli.service import PatchouliService

# 加工入口的处理函数：与路由声明同形。
type _RequestProgress = Callable[..., Awaitable[tuple[tuple[int, int], ...]]]


def build_patchouli_route_bindings(
    runtime: PatchouliRuntime,
    service: PatchouliService,
) -> tuple[RouteBinding, ...]:
    """从运行时组合根构建当前挂载的 Patchouli 局部路由绑定。"""

    async def storage_available() -> bool:
        """中期记忆没有装配，记忆存储不可用；提示词据此注入离线提示，Agent 不发出记忆操作。"""
        return False

    async def get_agent_profile(agent_alias: str | None) -> AgentProfile:
        """按 Profile 存储解析可以执行的 Profile。"""
        return resolve_agent_profile(runtime.agent_profiles, agent_alias)

    topics = runtime.topics
    return (
        RouteBinding.of(PatchouliLocalRoutes.RUNTIME_STORAGE_HEALTH, storage_available),
        RouteBinding.of(PatchouliLocalRoutes.GET_AGENT_PROFILE, get_agent_profile),
        RouteBinding.of(PatchouliLocalRoutes.TOPIC_RECEIVE_INTERACTION, topics.receive_interaction),
        RouteBinding.of(PatchouliLocalRoutes.TOPIC_PREPARE, topics.prepare_topic),
        RouteBinding.of(PatchouliLocalRoutes.TOPIC_OF_INTERACTION, topics.topic_of_interaction),
        RouteBinding.of(PatchouliLocalRoutes.TOPIC_LIST_WORKSPACES, topics.list_workspaces),
        RouteBinding.of(PatchouliLocalRoutes.TOPIC_LIST_OVERVIEWS, topics.list_topic_overviews),
        RouteBinding.of(PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS, topics.read_interactions),
        *build_short_term_route_bindings(runtime),
    )


def build_short_term_route_bindings(runtime: PatchouliRuntime) -> tuple[RouteBinding, ...]:
    """短期记忆加工入口的局部路由绑定，在短期库的开库结果确定之后构建。

    接纳一旦成功返回，就承诺这些范围已经排进短期运行时，所以不能写时不以空结果代替，而是绑定按原因
    拒绝的函数：没有装配短期记忆（``short_term_disabled``）、短期库没有打开
    （``short_term_storage_unavailable``）、没有写作者（``short_term_writer_unavailable``），依次判断。都可用
    时才构造写作使魔，把写成一项的方法交给短期运行时，再绑定它的加工入口。
    """
    short_term = runtime.short_term_runtime
    request: _RequestProgress
    if short_term is None:
        request = _rejected_request("short_term_disabled")
    elif not short_term.opened:
        request = _rejected_request("short_term_storage_unavailable")
    elif runtime.topic_writer is None:
        request = _rejected_request("short_term_writer_unavailable")
    else:
        familiar = ShortTermFamiliar(
            runtime=short_term,
            store=short_term.store,
            topic_writer=runtime.topic_writer,
            bus=runtime.local_bus,
            perception=runtime.perception_config,
        )
        short_term.serve(familiar.write_task)
        request = familiar.request_progress
    return (RouteBinding.of(PatchouliLocalRoutes.SHORT_TERM_REQUEST_PROGRESS, request),)


def _rejected_request(reason: str) -> _RequestProgress:
    """按原因拒绝加工请求的处理函数：签名与标注同路由声明，不成立的参数与写作使魔一样先报
    ``ValueError``，其余请求只以 ``ResourceUnavailableError`` 拒绝，不读话题、不排队、不写库。"""

    async def request_progress(
        topic_id: str,
        *,
        belong_to: WorkspaceIdentity,
        force_through: int | Literal["latest"] | None = None,
        retry_failed: bool = False,
    ) -> tuple[tuple[int, int], ...]:
        check_progress_request(force_through, retry_failed)
        raise ResourceUnavailableError(details={"resource": "short_term", "reason": reason})

    return request_progress


def build_memory_route_bindings(runtime: PatchouliRuntime) -> tuple[RouteBinding, ...]:
    """中期记忆与记忆生成的局部路由绑定：推理模型、存储健康、生成提交与任务控制、记忆读写、
    检索、命中与生命周期。

    要求运行时已经装配中期记忆与记忆生成（存储、书库、使魔、生成协调器与任务控制器）。
    """

    # 同步查询保留原有直接调用接口；只在 RPC 边界适配为异步 handler。
    async def models_ready() -> bool:
        """读取运行时模型就绪状态。"""
        return runtime.is_models_ready()

    async def models_failed() -> list[str]:
        """读取最近一次加载失败的推理模型名。"""
        return runtime.failed_models()

    return (
        RouteBinding.of(
            PatchouliLocalRoutes.GENERATION_SUBMIT_SETTLEMENT,
            runtime.memory_generation_coordinator.submit_settlement,
        ),
        RouteBinding.of(
            PatchouliLocalRoutes.GENERATION_SUBMIT_ACTIVE,
            runtime.memory_generation_coordinator.submit_active,
        ),
        RouteBinding.of(
            PatchouliLocalRoutes.GENERATION_EXECUTE_SPEC,
            runtime.memory_generation_familiar.execute,
        ),
        RouteBinding.of(
            PatchouliLocalRoutes.MEMORY_TASK_SUBMIT_GENERATION,
            runtime._task_controller.submit_generation,
        ),
        RouteBinding.of(
            PatchouliLocalRoutes.MEMORY_TASK_ADMIT_GENERATION,
            runtime._task_controller.admit_generation,
        ),
        RouteBinding.of(PatchouliLocalRoutes.MEMORY_TASK_LIST, runtime._task_controller.list_tasks),
        RouteBinding.of(PatchouliLocalRoutes.MEMORY_TASK_GET, runtime._task_controller.get_task),
        RouteBinding.of(
            PatchouliLocalRoutes.MEMORY_TASK_CANCEL,
            runtime._task_controller.cancel_task,
        ),
        RouteBinding.of(PatchouliLocalRoutes.MEMORY_TASK_WAIT, runtime._task_controller.wait_task),
        RouteBinding.of(
            PatchouliLocalRoutes.MEMORY_TASK_WAIT_MANY,
            runtime._task_controller.wait_many,
        ),
        RouteBinding.of(
            PatchouliLocalRoutes.MEMORY_TASK_WAIT_ALL, runtime._task_controller.wait_all
        ),
        RouteBinding.of(PatchouliLocalRoutes.RUNTIME_MODELS_WARMUP, runtime.warmup_models),
        RouteBinding.of(PatchouliLocalRoutes.RUNTIME_MODELS_PREFETCH, runtime.prefetch_models),
        RouteBinding.of(PatchouliLocalRoutes.RUNTIME_MODELS_READY, models_ready),
        RouteBinding.of(PatchouliLocalRoutes.RUNTIME_MODELS_FAILED, models_failed),
        RouteBinding.of(PatchouliLocalRoutes.RUNTIME_STORAGE_HEALTH, runtime.check_storage_health),
        RouteBinding.of(
            PatchouliLocalRoutes.MEMORY_CREATE,
            runtime.memory_generation_familiar.create_external_memory,
        ),
        RouteBinding.of(PatchouliLocalRoutes.MEMORY_LIST, runtime.retrieval_familiar.list_memories),
        RouteBinding.of(
            PatchouliLocalRoutes.MEMORY_RETRIEVE, runtime.retrieval_familiar.retrieve_async
        ),
        RouteBinding.of(
            PatchouliLocalRoutes.MEMORY_RETRIEVE_BY_ALIASES,
            runtime.retrieval_familiar.retrieve_by_aliases_async,
        ),
        RouteBinding.of(PatchouliLocalRoutes.MEMORY_GET, runtime.retrieval_familiar.get_memory),
        RouteBinding.of(
            PatchouliLocalRoutes.MEMORY_UPDATE,
            runtime.memory_generation_familiar.update_external_memory,
        ),
        RouteBinding.of(PatchouliLocalRoutes.MEMORY_DELETE, runtime.memory_library.delete),
        RouteBinding.of(
            PatchouliLocalRoutes.REFRESH_MEMORY_VITALITY,
            runtime.lifecycle_familiar.refresh_memory_vitality,
        ),
        RouteBinding.of(
            PatchouliLocalRoutes.LIFECYCLE_RUN_GARDENING_ONCE,
            runtime.lifecycle_familiar.run_gardening_once,
        ),
        RouteBinding.of(
            PatchouliLocalRoutes.MEMORY_RECORD_HIT, runtime.lifecycle_familiar.record_hit
        ),
        RouteBinding.of(
            PatchouliLocalRoutes.MEMORY_RECORD_CITATION, runtime.lifecycle_familiar.record_citation
        ),
        RouteBinding.of(
            PatchouliLocalRoutes.MEMORY_RECORD_FEEDBACK, runtime.lifecycle_familiar.record_feedback
        ),
        RouteBinding.of(
            PatchouliLocalRoutes.MEMORY_REVIVE, runtime.lifecycle_familiar.revive_memory
        ),
    )


__all__ = [
    "RouteBinding",
    "build_memory_route_bindings",
    "build_patchouli_route_bindings",
    "build_short_term_route_bindings",
]
