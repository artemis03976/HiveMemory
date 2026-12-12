"""中期库变更通知的载荷、失败传播与内联完成语义单元测试。

记录系统使用真实的 SQLite 实现，向量索引是内存替身。
"""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest

from hivememory.core.models import (
    IndexLayer,
    MemoryAccessPolicy,
    MemoryAtom,
    PayloadLayer,
    WorkspaceMemoryKey,
)
from hivememory.core.models.memory_change import MemoryChangeEvent
from hivememory.memory_library import MidTermMemoryStore, SQLiteMemoryRecordStore
from tests.helpers.memory import make_memory_metadata
from tests.helpers.memory_store import InMemoryVectorIndex, MidTermStack, open_mid_term


class _RecordingPublisher:
    """观察通知端口的输出，不替换 Store 的提交与 finally 行为。"""

    def __init__(self) -> None:
        self.events: list[MemoryChangeEvent] = []

    async def publish_change(self, payload: MemoryChangeEvent) -> None:
        self.events.append(payload)


def _memory() -> MemoryAtom:
    return MemoryAtom(
        id=uuid4(),
        meta=make_memory_metadata(source_agent_id="agent-1", user_id="owner-1"),
        index=IndexLayer(title="失效探针", summary="中期提交通知", memory_type="FACT"),
        payload=PayloadLayer(content="canonical content"),
    )


def _key(memory: MemoryAtom) -> WorkspaceMemoryKey:
    return WorkspaceMemoryKey(workspace_identity=memory.workspace_identity, memory_id=memory.id)


async def _mutate(store: MidTermMemoryStore, memory: MemoryAtom, method: str):
    if method == "upsert":
        return await store.upsert(memory)
    if method == "patch_payload":
        # 同时涉及 policy 的混合 patch 会改变读取视图，必须通知。
        return await store.patch_payload(
            _key(memory),
            {"meta.lifecycle.access_count": 7, "meta.access_policy": MemoryAccessPolicy.public()},
        )
    if method == "archive":
        return await store.archive(_key(memory))
    return await store.delete(memory.workspace_identity, memory.id)


async def _stored(stack: MidTermStack, memory: MemoryAtom, publisher: _RecordingPublisher) -> None:
    """先存入记忆，再清空这次写入产生的通知。"""
    await stack.store.upsert(memory)
    publisher.events.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "operation"),
    [
        ("upsert", "upsert"),
        ("patch_payload", "patch"),
        ("archive", "delete"),
        ("delete", "delete"),
    ],
)
async def test_each_mutation_publishes_one_resource_coordinate(tmp_path, method, operation):
    """漏掉任一提交入口或把 patch/delete 载荷映射错时必须失败。"""
    memory = _memory()
    publisher = _RecordingPublisher()
    async with open_mid_term(tmp_path, change_publisher=publisher) as stack:
        if method != "upsert":
            await _stored(stack, memory, publisher)

        await _mutate(stack.store, memory, method)

    assert [event.model_dump() for event in publisher.events] == [
        {
            "belong_to": memory.workspace_identity.model_dump(),
            "memory_id": memory.id,
            "operation": operation,
        }
    ]


@pytest.mark.asyncio
async def test_revive_and_merge_publish_their_coordinates(tmp_path):
    """复活通知 upsert；合并分别通知保留记忆的 upsert 与被吸收记忆的 delete。"""
    revived, retained, absorbed = _memory(), _memory(), _memory()
    publisher = _RecordingPublisher()
    async with open_mid_term(tmp_path, change_publisher=publisher) as stack:
        for memory in (revived, retained, absorbed):
            await stack.store.upsert(memory)
        await stack.store.archive(_key(revived))
        publisher.events.clear()

        await stack.store.revive(_key(revived))
        await stack.store.commit_merge(retained, _key(absorbed))

    assert [(event.memory_id, event.operation) for event in publisher.events] == [
        (revived.id, "upsert"),
        (retained.id, "upsert"),
        (absorbed.id, "delete"),
    ]


_LIFECYCLE_ONLY_PATCH = {
    "meta.lifecycle.access_count": 7,
    "meta.lifecycle.vitality_score": 42.0,
    "meta.lifecycle.confidence_score": 0.9,
}


@pytest.mark.asyncio
async def test_lifecycle_only_patch_publishes_nothing(tmp_path):
    """只改 meta.lifecycle 动态状态的 patch 不使读取视图失效。"""
    memory = _memory()
    publisher = _RecordingPublisher()
    async with open_mid_term(tmp_path, change_publisher=publisher) as stack:
        await _stored(stack, memory, publisher)

        patched = await stack.store.patch_payload(_key(memory), _LIFECYCLE_ONLY_PATCH)

    assert (patched.meta.lifecycle.access_count, publisher.events) == (7, [])


@pytest.mark.asyncio
async def test_failed_lifecycle_only_patch_publishes_nothing_and_propagates(tmp_path):
    """失败的动态状态 patch 同样无需失效，存储错误照常传播。"""
    memory = _memory()
    publisher = _RecordingPublisher()
    async with open_mid_term(tmp_path, change_publisher=publisher) as stack:
        await stack.records.close()

        with pytest.raises(RuntimeError, match="尚未初始化或已经关闭"):
            await stack.store.patch_payload(_key(memory), _LIFECYCLE_ONLY_PATCH)

    assert publisher.events == []


@pytest.mark.asyncio
async def test_policy_only_patch_publishes_patch_event(tmp_path):
    """access_policy 决定可见性，只改它的 patch 仍须失效读取视图。"""
    memory = _memory()
    publisher = _RecordingPublisher()
    async with open_mid_term(tmp_path, change_publisher=publisher) as stack:
        await _stored(stack, memory, publisher)

        await stack.store.patch_payload(
            _key(memory), {"meta.access_policy": MemoryAccessPolicy.public()}
        )

    assert [(event.memory_id, event.operation) for event in publisher.events] == [
        (memory.id, "patch")
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["upsert", "patch_payload", "archive", "delete"])
async def test_record_store_failure_still_invalidates_and_preserves_error(tmp_path, method):
    """记录系统的异常不能绕过通知，也不能被通知替换或静默改成成功。"""
    memory = _memory()
    publisher = _RecordingPublisher()
    async with open_mid_term(tmp_path, change_publisher=publisher) as stack:
        await stack.records.close()

        with pytest.raises(RuntimeError, match="尚未初始化或已经关闭"):
            await _mutate(stack.store, memory, method)

    assert [(event.belong_to, event.memory_id) for event in publisher.events] == [
        (memory.workspace_identity, memory.id)
    ]


@pytest.mark.asyncio
async def test_record_store_cancellation_still_invalidates_and_propagates(tmp_path):
    """取消提交后仍清除旧投影，且不可把取消改成普通成功返回。"""

    class _CancelledRecords(SQLiteMemoryRecordStore):
        async def upsert(self, memory):
            raise asyncio.CancelledError

    records = _CancelledRecords(tmp_path / "memory.db")
    await records.initialize()
    publisher = _RecordingPublisher()
    store = MidTermMemoryStore(records, InMemoryVectorIndex(), change_publisher=publisher)
    memory = _memory()
    try:
        with pytest.raises(asyncio.CancelledError):
            await store.upsert(memory)
    finally:
        await records.close()

    assert [(event.memory_id, event.operation) for event in publisher.events] == [
        (memory.id, "upsert")
    ]


@pytest.mark.asyncio
async def test_delete_miss_still_invalidates(tmp_path):
    """记录系统未命中也必须通知，避免已经不存在的原子继续驻留缓存。"""
    memory = _memory()
    publisher = _RecordingPublisher()
    async with open_mid_term(tmp_path, change_publisher=publisher) as stack:
        result = await _mutate(stack.store, memory, "delete")

    assert result is False
    assert [(event.memory_id, event.operation) for event in publisher.events] == [
        (memory.id, "delete")
    ]


@pytest.mark.asyncio
async def test_mutation_returns_after_notification_completes(tmp_path):
    """若 Store 把通知丢到后台任务，写入将提前返回而使本测试失败。"""
    entered = asyncio.Event()
    release = asyncio.Event()
    observed: list[str] = []

    class _BlockingPublisher:
        async def publish_change(self, _payload):
            entered.set()
            await release.wait()
            observed.append("invalidated")

    async with open_mid_term(tmp_path, change_publisher=_BlockingPublisher()) as stack:
        mutation = asyncio.create_task(stack.store.upsert(_memory()))
        try:
            await asyncio.wait_for(entered.wait(), timeout=1)
            assert mutation.done() is False
            release.set()
            await asyncio.wait_for(mutation, timeout=1)
            assert observed == ["invalidated"]
        finally:
            release.set()
            if not mutation.done():
                mutation.cancel()
            await asyncio.gather(mutation, return_exceptions=True)
