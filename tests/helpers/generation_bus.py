"""记忆生成控制器测试使用的 Patchouli 本地总线替身、话题路由与准备请求的组件。

控制器执行每个任务时先由准备请求的组件准备请求：写入与沉淀经 ``topic.get_generated_memories``
读取本话题生成的记忆，一次性沉淀需要折叠时经 ``topic.fold`` 请感知折叠；执行之后经
``topic.record_generated_memories`` 记回话题；沉淀到达终态时经 ``topic.record_settled`` 让话题记下进度。
"""

from collections.abc import Awaitable, Callable
from typing import Any
from unittest.mock import AsyncMock, Mock

from hivememory.config.patchouli import (
    GenerationTranscriptConfig,
    MemoryPerceptionConfig,
    PerceptionEngineConfig,
)
from hivememory.core.models import TopicData, TopicFold, WorkspaceIdentity
from hivememory.engines.perception import MemoryPerceptionEngine
from hivememory.memory_library.short_term.store import ShortTermMemoryStore
from hivememory.memory_library.short_term.topic_log import (
    TopicGeneratedMemoriesRecord,
    TopicSettledRecord,
    apply_generated_memories,
    apply_settled,
)
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.control.memory_generation import MemoryGenerationRequestPreparer
from hivememory.patchouli.runtime.bus import PatchouliBus
from hivememory.patchouli.services.topic_working_set import TopicWorkingSet
from tests.helpers.topics import make_topic_services


def make_generation_bus(
    execute: Callable[..., Awaitable[Any]] | None = None,
    *,
    topics: dict[str, TopicData] | None = None,
    folds: tuple[TopicFold, ...] | None = None,
) -> Mock:
    """生成控制器的本地总线替身。

    生成执行交给 ``execute``（缺省返回空结果），以 ``(route, spec, on_commit_started=...)``
    调用。请感知折叠时交回 ``folds``（缺省交回请求带来的冻结记录，即不需要折叠）。话题的读取、本话题生成的记忆与沉淀完成落在
    ``topics`` 上：表中没有的话题读回 ``None``，视为已被删除（或日志已经删除），记下的内容按短期
    存储的套用函数更新表中的话题。``request`` 与 ``publish`` 都是 ``AsyncMock``，测试据此断言发布的事件。
    """
    run = execute or AsyncMock(return_value=[])
    table = {} if topics is None else topics

    async def request(route, *args, **kwargs):
        if route == PatchouliLocalRoutes.TOPIC_FOLD:
            return kwargs["folds"] if folds is None else folds
        if route == PatchouliLocalRoutes.TOPIC_GET_GENERATED_MEMORIES:
            (topic_id,) = args
            topic = table.get(topic_id)
            return None if topic is None else topic.topic_generated_memory_ids
        if route == PatchouliLocalRoutes.TOPIC_RECORD_GENERATED_MEMORIES:
            (topic_id,) = args
            if topic_id in table:
                table[topic_id] = apply_generated_memories(
                    table[topic_id],
                    TopicGeneratedMemoriesRecord(
                        at=0.0, generated=kwargs["generated"], absorbed_into=kwargs["absorbed_into"]
                    ),
                )
            return None
        if route == PatchouliLocalRoutes.TOPIC_RECORD_SETTLED:
            (topic_id,) = args
            if topic_id in table:
                table[topic_id] = apply_settled(
                    table[topic_id],
                    TopicSettledRecord(at=0.0, interaction_count=kwargs["settled_until"]),
                )
            return None
        return await run(route, *args, **kwargs)

    return Mock(request=AsyncMock(side_effect=request), publish=AsyncMock())


def make_request_preparer(
    bus: Any,
    *,
    settle_reads_toc: bool = False,
    settlement_folds: bool = False,
) -> MemoryGenerationRequestPreparer:
    """生成控制器执行时准备请求的组件，读本话题生成的记忆与请求折叠都经 ``bus``；缺省按一次性生成、
    不折叠，截断配置取默认值。"""
    return MemoryGenerationRequestPreparer(
        bus=bus,
        transcript_config=GenerationTranscriptConfig(),
        settle_reads_toc=settle_reads_toc,
        settlement_folds=settlement_folds,
    )


def register_topic_routes(
    bus: PatchouliBus,
    store: ShortTermMemoryStore,
    *,
    engine: MemoryPerceptionEngine | None = None,
) -> None:
    """在真实总线上注册话题读取、读取与记下本话题生成的记忆、折叠、记下沉淀完成五条路由，都落在
    ``store`` 上。

    本话题生成的记忆与折叠由真实的感知、沉淀完成由真实的话题生命周期处理，话题不在池中或不存在时
    不记。折叠由
    ``engine`` 完成（缺省是默认配置、没有折叠摘要的写作者的引擎，这时不应请求折叠，与组合根在
    不折叠时一样）。
    """
    topics = make_topic_services(
        engine=engine or MemoryPerceptionEngine(PerceptionEngineConfig()),
        store=store,
        working_set=TopicWorkingSet(),
        bus=bus,
        config=MemoryPerceptionConfig(),
    )
    perception = topics.perception

    async def get_topic(topic_id: str, *, belong_to: WorkspaceIdentity) -> TopicData | None:
        return store.get(belong_to, topic_id)

    bus.register(PatchouliLocalRoutes.TOPIC_GET, get_topic)
    bus.register(
        PatchouliLocalRoutes.TOPIC_GET_GENERATED_MEMORIES, perception.get_generated_memories
    )
    bus.register(
        PatchouliLocalRoutes.TOPIC_RECORD_GENERATED_MEMORIES, perception.record_generated_memories
    )
    bus.register(PatchouliLocalRoutes.TOPIC_FOLD, perception.fold)
    bus.register(PatchouliLocalRoutes.TOPIC_RECORD_SETTLED, topics.lifecycle.record_settled)


__all__ = ["make_generation_bus", "make_request_preparer", "register_topic_routes"]
