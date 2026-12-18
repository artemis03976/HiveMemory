"""记忆生成控制器测试使用的 Patchouli 本地总线替身、话题路由与准备请求的组件。

控制器执行每个任务时先由准备请求的组件准备请求：写入与沉淀经 ``topic.get_generated_memories``
读取本话题生成的记忆，一次性沉淀需要折叠时经 ``topic.fold`` 请话题折叠；执行之后经
``topic.record_generated_memories`` 记回话题；沉淀到达终态时经 ``topic.record_settled`` 让话题记下进度。
这些话题路由在这里由一张以 ``topic_id`` 为键的 ``TopicData`` 表代替。
"""

from collections.abc import Awaitable, Callable, Mapping
from typing import Any
from unittest.mock import AsyncMock, Mock

from hivememory.config.patchouli import GenerationTranscriptConfig
from hivememory.core.models import LogicalBlock, TopicData, TopicFold, WorkspaceIdentity
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.control.memory_generation import MemoryGenerationRequestPreparer
from hivememory.patchouli.runtime.bus import PatchouliBus


def _with_generated_memories(
    topic: TopicData, generated: frozenset[str], absorbed_into: Mapping[str, str]
) -> TopicData:
    """记下本话题新生成的记忆；记录中被合并吸收的记忆改为保留的那条。"""
    recorded = set(topic.topic_generated_memory_ids)
    for absorbed, retained in absorbed_into.items():
        if absorbed in recorded:
            recorded.discard(absorbed)
            recorded.add(retained)
    recorded.update(generated)
    return TopicData.model_validate(
        {**dict(topic), "topic_generated_memory_ids": frozenset(recorded)}
    )


def _with_settled(topic: TopicData, settled_until: int) -> TopicData:
    """沉淀进度只往前：完成顺序颠倒时，较早的沉淀后完成也不把进度拉回去。"""
    return TopicData.model_validate(
        {**dict(topic), "settled_until": max(topic.settled_until, settled_until)}
    )


def make_generation_bus(
    execute: Callable[..., Awaitable[Any]] | None = None,
    *,
    topics: dict[str, TopicData] | None = None,
    folds: tuple[TopicFold, ...] | None = None,
) -> Mock:
    """生成控制器的本地总线替身。

    生成执行交给 ``execute``（缺省返回空结果），以 ``(route, spec, on_commit_started=...)``
    调用。请求折叠时交回 ``folds``（缺省交回请求带来的冻结记录，即不需要折叠）。本话题生成的记忆与
    沉淀完成落在 ``topics`` 上：表中没有的话题读回 ``None``、记录时不记，视为已被删除。``request``
    与 ``publish`` 都是 ``AsyncMock``，测试据此断言发布的事件。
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
                table[topic_id] = _with_generated_memories(
                    table[topic_id], kwargs["generated"], kwargs["absorbed_into"]
                )
            return None
        if route == PatchouliLocalRoutes.TOPIC_RECORD_SETTLED:
            (topic_id,) = args
            if topic_id in table:
                table[topic_id] = _with_settled(table[topic_id], kwargs["settled_until"])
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


def register_topic_routes(bus: PatchouliBus, topics: dict[str, TopicData]) -> None:
    """在真实总线上注册话题读取、读取与记下本话题生成的记忆、折叠、记下沉淀完成五条路由，都落在
    ``topics`` 上。

    表中没有的话题或归属不符的话题读回 ``None``、记录时不记，视为已被删除。折叠交回请求带来的
    冻结记录，即不需要折叠。
    """

    def owned(topic_id: str, belong_to: WorkspaceIdentity) -> TopicData | None:
        topic = topics.get(topic_id)
        if topic is None or topic.workspace_identity != belong_to:
            return None
        return topic

    async def get_topic(topic_id: str, *, belong_to: WorkspaceIdentity) -> TopicData | None:
        return owned(topic_id, belong_to)

    async def get_generated_memories(
        topic_id: str, *, belong_to: WorkspaceIdentity
    ) -> frozenset[str] | None:
        topic = owned(topic_id, belong_to)
        return None if topic is None else topic.topic_generated_memory_ids

    async def record_generated_memories(
        topic_id: str,
        *,
        belong_to: WorkspaceIdentity,
        generated: frozenset[str],
        absorbed_into: Mapping[str, str],
    ) -> None:
        topic = owned(topic_id, belong_to)
        if topic is not None:
            topics[topic_id] = _with_generated_memories(topic, generated, absorbed_into)

    async def fold(
        topic_id: str,
        *,
        belong_to: WorkspaceIdentity,
        interactions: tuple[LogicalBlock, ...],
        folds: tuple[TopicFold, ...],
    ) -> tuple[TopicFold, ...]:
        return folds

    async def record_settled(
        topic_id: str, *, belong_to: WorkspaceIdentity, settled_until: int
    ) -> None:
        topic = owned(topic_id, belong_to)
        if topic is not None:
            topics[topic_id] = _with_settled(topic, settled_until)

    bus.register(PatchouliLocalRoutes.TOPIC_GET, get_topic)
    bus.register(PatchouliLocalRoutes.TOPIC_GET_GENERATED_MEMORIES, get_generated_memories)
    bus.register(PatchouliLocalRoutes.TOPIC_RECORD_GENERATED_MEMORIES, record_generated_memories)
    bus.register(PatchouliLocalRoutes.TOPIC_FOLD, fold)
    bus.register(PatchouliLocalRoutes.TOPIC_RECORD_SETTLED, record_settled)


__all__ = ["make_generation_bus", "make_request_preparer", "register_topic_routes"]
