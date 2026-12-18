"""短期运行时的单元测试：能不能开始一次写作、同题互斥、取消与关闭时的收尾。

被测对象：``ShortTermRuntime``，经 ``ShortTermFamiliar`` 的写作驱动；短期库是临时目录中的真实 SQLite，
提交与读库处按需加等待点；话题时间线与模型是边界外的替身。
保护的契约：
- 短期库打不开、没有写作者或正在关闭时拒绝写作，原因分别写明；
- 同一归属的同一话题已有写作时立即拒绝后来的请求，不同话题、不同归属下的同名话题可以并行，写作结束
  后同一话题可以再写；
- 调用方取消一次正在读库的写作之后立即关闭：留在线程中的那次读取在可用的连接上完成，之后才关库；
- 等待模型时关闭，写作放弃，重开后缺口仍在；已经开始提交时关闭，提交照常完成，重开后从它之后接续。
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading

import pytest

from hivememory.config.patchouli import GenerationTranscriptConfig
from hivememory.core.errors import ResourceUnavailableError
from hivememory.core.models import ProgressEntry, TopicInteraction, WorkspaceIdentity
from hivememory.engines.perception import TopicWriter
from hivememory.memory_library.short_term import SQLiteShortTermStorage
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.services.short_term import ShortTermFamiliar
from hivememory.patchouli.short_term.runtime import ShortTermRuntime
from tests.helpers.llm import DEFAULT_LLM_PARAMS, CallbackLLMService
from tests.helpers.sessions import make_interaction
from tests.helpers.workspace import make_workspace_identity

_WORKSPACE = make_workspace_identity(owner_user_id="u1", workspace_id="ws_a")
_OTHER = make_workspace_identity(owner_user_id="u1", workspace_id="ws_b")


class _Timeline:
    """话题时间线的替身：每个话题都有足够多的轮，第 p 轮的交互标识是 ``话题-p``。"""

    async def request(self, route, ranges, *, belong_to: WorkspaceIdentity):
        assert route == PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS
        return tuple(
            TopicInteraction(
                topic_id=topic_id,
                position=position,
                received_at=float(position),
                interaction=make_interaction(f"{topic_id}-{position}", f"第 {position} 轮", "好"),
            )
            for topic_id, first, last in ranges
            for position in range(first, last + 1)
        )


class _Model:
    """写作者的模型：``hold`` 为真时第一次调用停在 ``release`` 之前，其余调用立即作答。"""

    def __init__(self, *, hold: bool = False) -> None:
        self.waiting = asyncio.Event()
        self.release = asyncio.Event()
        self._hold = hold

    async def complete(self, messages, params) -> str:
        if self._hold and not self.waiting.is_set():
            self.waiting.set()
            await self.release.wait()
        return '{"entry": "整理了这一段"}'


def _writer(model: _Model) -> TopicWriter:
    return TopicWriter(
        CallbackLLMService(complete=model.complete),
        DEFAULT_LLM_PARAMS,
        timeout_seconds=60,
        transcript_config=GenerationTranscriptConfig(),
    )


async def _started(
    storage, writer: TopicWriter | None
) -> tuple[ShortTermRuntime, ShortTermFamiliar]:
    runtime = ShortTermRuntime(storage, topic_writer=writer)
    await runtime.start()
    return runtime, ShortTermFamiliar(runtime=runtime, bus=_Timeline())


async def _entries(path, belong_to=_WORKSPACE, topic_id="A") -> tuple[ProgressEntry, ...]:
    """重开短期库读回话题的进展。"""
    storage = SQLiteShortTermStorage(path)
    await storage.initialize()
    try:
        return await storage.list_entries(belong_to, topic_id)
    finally:
        await storage.close()


def _seed(through: int) -> ProgressEntry:
    """A 的第 1 条，覆盖第 1 轮到第 ``through`` 轮，依据与时间线替身一致。"""
    return ProgressEntry(
        topic_id="A",
        entry_number=1,
        text="开始评测",
        written_at=1.0,
        first_position=1,
        last_position=through,
        from_interaction_id="A-1",
        to_interaction_id=f"A-{through}",
        to_event_seq=1,
    )


@pytest.mark.asyncio
async def test_same_topic_is_rejected_at_once_while_other_topics_keep_writing(tmp_path):
    model = _Model(hold=True)
    runtime, familiar = await _started(SQLiteShortTermStorage(tmp_path / "st.db"), _writer(model))
    try:
        first = asyncio.create_task(familiar.write_progress_entry("A", 1, 3, belong_to=_WORKSPACE))
        await asyncio.wait_for(model.waiting.wait(), timeout=5)

        with pytest.raises(ResourceUnavailableError) as busy:
            await familiar.write_progress_entry("A", 1, 5, belong_to=_WORKSPACE)
        other_topic = await familiar.write_progress_entry("B", 1, 2, belong_to=_WORKSPACE)
        other_workspace = await familiar.write_progress_entry("A", 1, 2, belong_to=_OTHER)
        model.release.set()
        written = await first
        again = await familiar.write_progress_entry("A", 4, 6, belong_to=_WORKSPACE)
    finally:
        await runtime.close()

    assert busy.value.details == {
        "resource": "short_term",
        "reason": "short_term_busy",
        "topic_id": "A",
    }
    assert (other_topic.topic_id, other_workspace.last_position) == ("B", 2)
    assert (written.last_position, again.entry_number, again.first_position) == (3, 2, 4)


async def _unopenable_storage(tmp_path) -> tuple[ShortTermRuntime, ShortTermFamiliar]:
    # 库路径是一个目录：打不开。
    return await _started(SQLiteShortTermStorage(tmp_path), _writer(_Model()))


async def _without_writer(tmp_path) -> tuple[ShortTermRuntime, ShortTermFamiliar]:
    return await _started(SQLiteShortTermStorage(tmp_path / "st.db"), None)


async def _closed(tmp_path) -> tuple[ShortTermRuntime, ShortTermFamiliar]:
    runtime, familiar = await _started(
        SQLiteShortTermStorage(tmp_path / "st.db"), _writer(_Model())
    )
    await runtime.close()
    return runtime, familiar


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("start", "reason"),
    [
        (_unopenable_storage, "short_term_storage_unavailable"),
        (_without_writer, "short_term_writer_unavailable"),
        (_closed, "shutting_down"),
    ],
    ids=["storage-unavailable", "writer-unavailable", "shutting-down"],
)
async def test_writing_is_rejected_when_the_runtime_cannot_start_it(tmp_path, start, reason):
    runtime, familiar = await start(tmp_path)
    try:
        with pytest.raises(ResourceUnavailableError) as rejected:
            await familiar.write_progress_entry("A", 1, 3, belong_to=_WORKSPACE)
    finally:
        await runtime.close()

    assert rejected.value.details == {"resource": "short_term", "reason": reason}


class _GatedConnection(sqlite3.Connection):
    """列出条目的语句在闸门打开之前停住；记下读完与关闭连接的先后。"""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.gated = False
        self.held = threading.Event()
        self.release = threading.Event()
        self.order: list[str] = []

    def execute(self, sql, *args):
        if self.gated and sql.startswith("SELECT topic_id"):
            self.gated = False
            self.held.set()
            self.release.wait(timeout=5)
            cursor = super().execute(sql, *args)
            self.order.append("read")
            return cursor
        return super().execute(sql, *args)

    def close(self) -> None:
        self.order.append("closed")
        super().close()


@pytest.mark.asyncio
async def test_closing_after_cancelling_a_write_that_is_reading_waits_for_the_read(
    tmp_path, monkeypatch
):
    connections: list[_GatedConnection] = []
    connect = sqlite3.connect

    def gated_connect(*args, **kwargs):
        connection = connect(*args, factory=_GatedConnection, **kwargs)
        connections.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, "connect", gated_connect)
    runtime, familiar = await _started(
        SQLiteShortTermStorage(tmp_path / "st.db"), _writer(_Model())
    )
    (connection,) = connections
    connection.gated = True
    writing = asyncio.create_task(familiar.write_progress_entry("A", 1, 3, belong_to=_WORKSPACE))
    assert await asyncio.to_thread(connection.held.wait, 5)

    writing.cancel()
    closing = asyncio.create_task(runtime.close())
    # 让关库先交给线程，再放行停住的读取。
    await asyncio.sleep(0)
    connection.release.set()
    await closing

    with pytest.raises(asyncio.CancelledError):
        await writing
    assert connection.order == ["read", "closed"]


@pytest.mark.asyncio
async def test_closing_while_waiting_for_the_model_keeps_the_gap(tmp_path):
    path = tmp_path / "st.db"
    storage = SQLiteShortTermStorage(path)
    model = _Model(hold=True)
    runtime, familiar = await _started(storage, _writer(model))
    await storage.append_entry(_WORKSPACE, _seed(8))
    writing = asyncio.create_task(familiar.write_progress_entry("A", 9, 13, belong_to=_WORKSPACE))
    await asyncio.wait_for(model.waiting.wait(), timeout=5)

    await runtime.close()

    with pytest.raises(asyncio.CancelledError):
        await writing
    assert await _entries(path) == (_seed(8),)


class _GatedCommit(SQLiteShortTermStorage):
    """追加停在 ``release`` 之前，进入时设 ``committing``。"""

    def __init__(self, path) -> None:
        super().__init__(path)
        self.committing = asyncio.Event()
        self.release = asyncio.Event()

    async def append_entry(self, belong_to, entry) -> None:
        self.committing.set()
        await self.release.wait()
        await super().append_entry(belong_to, entry)


@pytest.mark.asyncio
async def test_closing_after_the_commit_started_keeps_the_committed_entry(tmp_path):
    path = tmp_path / "st.db"
    storage = _GatedCommit(path)
    runtime, familiar = await _started(storage, _writer(_Model()))
    await SQLiteShortTermStorage.append_entry(storage, _WORKSPACE, _seed(8))
    writing = asyncio.create_task(familiar.write_progress_entry("A", 9, 13, belong_to=_WORKSPACE))
    await asyncio.wait_for(storage.committing.wait(), timeout=5)

    closing = asyncio.create_task(runtime.close())
    # 让关闭先取消这次写作，再放行提交。
    await asyncio.sleep(0)
    storage.release.set()
    await closing

    with pytest.raises(asyncio.CancelledError):
        await writing
    entries = await _entries(path)
    assert [(entry.first_position, entry.last_position) for entry in entries] == [(1, 8), (9, 13)]

    restarted, familiar = await _started(SQLiteShortTermStorage(path), _writer(_Model()))
    try:
        continued = await familiar.write_progress_entry("A", 14, 15, belong_to=_WORKSPACE)
    finally:
        await restarted.close()
    assert (continued.entry_number, continued.first_position) == (3, 14)
