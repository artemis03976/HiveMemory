"""书库的装配、开闭与访问边界：空书库、文件式 Profile、话题库与短期库。

被测对象：``MemoryLibrary`` 与 ``build_memory_library``，以临时目录中的真实存储为协作者；话题线程由测试
给出的单线程执行器充当，SQLite 连接只能在建立它的线程上使用，换了线程打开或关闭就会失败。
保护的契约：
- 只装配给出路径的存储：空书库、只装 Profile 与只装短期库的书库开闭都不需要话题线程，没有装配的存储不被
  访问；
- 构造与健康检查都不访问磁盘，开馆不建立 Profile 与话题的目录；只读一个还没有话题的 Workspace 也不留下
  目录；
- 话题库在给出的线程上打开与关闭，闭馆后目录可以立即重新打开；没有开过馆或已经闭馆时闭馆直接返回；
- 根目录留有旧版本的话题日志时开馆失败，日志保持原样；
- 等待开馆时被取消，线程上的打开照常完成，闭馆排在它后面，释放它占用的目录；
- 话题库打开失败时不打开短期库，不留下它的文件；短期库打不开时记下原因，文件保持原样，话题库照常可用；
  短期库的其他错误照常传出；
- 闭馆先关短期库再关话题库；短期库关闭出错时话题库照样关闭，传出短期库的错误，话题库也出错时另一个留在
  日志里。
"""

import asyncio
import logging
import sqlite3
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest

from hivememory.core.errors import StorageReadError
from hivememory.core.models import AgentProfile, ProgressEntry
from hivememory.memory_library import AgentProfileStore, MemoryLibrary, build_memory_library
from hivememory.memory_library.short_term import ShortTermMemoryStore, SQLiteShortTermStorage
from hivememory.memory_library.topics import FileTopicStorage, TopicStore
from tests.helpers.workspace import make_workspace_identity

_WORKSPACE = make_workspace_identity(owner_user_id="u1", workspace_id="ws-a")
_WAIT = 5.0


class _TopicThread:
    """话题线程的替身：在同一个线程上依次执行交来的操作，等它完成并交回结果。"""

    def __init__(self) -> None:
        self.executor = ThreadPoolExecutor(max_workers=1)

    async def __call__[T](self, operation: Callable[[], T]) -> T:
        return await asyncio.wrap_future(self.executor.submit(operation))


@pytest.fixture
def topic_thread() -> Iterator[_TopicThread]:
    thread = _TopicThread()
    yield thread
    thread.executor.shutdown(wait=True)


def _recorded_topics(root: Path) -> list[str]:
    """另开一份话题库读出已经建立的话题；目录还被占用时失败。"""
    with closing(TopicStore(FileTopicStorage(root))) as store:
        store.open()
        overviews, _ = store.list_topics(_WORKSPACE)
        return [overview.topic.topic_id for overview in overviews]


@pytest.mark.asyncio
async def test_empty_library_can_open_and_close_repeatedly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for library in (MemoryLibrary(), build_memory_library()):
        for _ in range(2):
            await library.open()
            assert library.agent_profiles is None and library.topics is None
            assert library.short_term is None
            report = await library.check_storage_health()
            assert report.healthy and report.components == ()
            await library.close()
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_profile_survives_close_and_reopens_with_either_constructor(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "agents"
    profile = AgentProfile(agent_id="scribe", persona="记录结论")
    library = build_memory_library(agent_profiles_dir=root)
    await library.open()
    try:
        report = await library.check_storage_health()
        assert report.healthy and report.components == ()
        assert not root.exists()
        assert library.agent_profiles is not None
        library.agent_profiles.save(profile)
    finally:
        await library.close()

    path = root / "scribe.md"
    content = path.read_bytes()
    store = AgentProfileStore(root)
    injected = MemoryLibrary(agent_profiles=store)
    assert injected.agent_profiles is store
    for reopened in (library, injected, build_memory_library(agent_profiles_dir=root)):
        await reopened.open()
        try:
            assert reopened.agent_profiles is not None
            saved = reopened.agent_profiles.get("scribe")
            assert saved is not None and saved.profile == profile
        finally:
            await reopened.close()
    assert path.read_bytes() == content
    assert set(tmp_path.rglob("*")) == {root, path}


@pytest.mark.asyncio
async def test_library_leaves_old_records_and_archive_untouched(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    database = tmp_path / ".hivememory" / "memory.db"
    archive = tmp_path / "data" / "archived" / "archive_index.json"
    database.parent.mkdir()
    archive.parent.mkdir(parents=True)
    database.write_bytes(b"not a database")
    archive.write_bytes(b"not JSON")
    before = set(tmp_path.rglob("*"))
    root = tmp_path / "agents"

    def unexpected_connection(*args, **kwargs):
        pytest.fail("空书库和 Profile 不需要 SQLite 或 Qdrant 连接")

    def guard(operation):
        def guarded(path, *args, **kwargs):
            if path.absolute() in (database, archive, archive.parent):
                pytest.fail(f"书库意外访问旧资料: {path}")
            return operation(path, *args, **kwargs)

        return guarded

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", unexpected_connection)
        patch.setattr(
            "hivememory.infrastructure.storage.vector_store.create_async_qdrant_client",
            unexpected_connection,
        )
        patch.setattr(Path, "stat", guard(Path.stat))
        patch.setattr(Path, "open", guard(Path.open))
        for library in (build_memory_library(), build_memory_library(agent_profiles_dir=root)):
            await library.open()
            try:
                assert (await library.check_storage_health()).components == ()
                if library.agent_profiles is not None:
                    profile = AgentProfile(agent_id="scribe", persona="记录结论")
                    library.agent_profiles.save(profile)
                    saved = library.agent_profiles.get("scribe")
                    assert saved is not None and saved.profile == profile
            finally:
                await library.close()

    assert database.read_bytes() == b"not a database"
    assert archive.read_bytes() == b"not JSON"
    assert set(tmp_path.rglob("*")) == before | {root, root / "scribe.md"}


@pytest.mark.asyncio
@pytest.mark.parametrize("with_profiles", [False, True], ids=["topics-only", "with-profiles"])
async def test_reading_a_workspace_without_topics_builds_nothing(
    tmp_path, topic_thread, with_profiles
):
    agents, topics = tmp_path / "agents", tmp_path / "topics"
    library = build_memory_library(
        agent_profiles_dir=agents if with_profiles else None, topic_dir=topics
    )
    store = library.topics
    assert store is not None
    assert (library.agent_profiles is not None) is with_profiles

    await library.open(on_topic_thread=topic_thread)
    try:
        report = await library.check_storage_health()
        found = await topic_thread(lambda: store.list_topics(_WORKSPACE))
        if library.agent_profiles is not None:
            assert library.agent_profiles.get("scribe") is None
    finally:
        await library.close(on_topic_thread=topic_thread)

    assert report.healthy and report.components == ()
    assert found == ((), None)
    assert not [path for path in tmp_path.rglob("*") if path != topics]


@pytest.mark.asyncio
async def test_topics_open_and_close_on_the_given_thread_and_can_be_reopened(
    tmp_path, topic_thread
):
    root = tmp_path / "topics"
    built = build_memory_library(topic_dir=root)
    injected = MemoryLibrary(topics=TopicStore(FileTopicStorage(root)))

    for library, topic_id in ((built, "A"), (injected, "B"), (built, "C")):
        store = library.topics
        assert store is not None
        await library.open(on_topic_thread=topic_thread)
        await topic_thread(lambda s=store, t=topic_id: s.create_topic(_WORKSPACE, t, ""))
        await library.close(on_topic_thread=topic_thread)
        # 已经闭馆，不再需要话题线程。
        await library.close()

    assert _recorded_topics(root) == ["A", "B", "C"]


@pytest.mark.asyncio
async def test_a_library_never_opened_closes_without_the_topic_thread(tmp_path):
    library = build_memory_library(topic_dir=tmp_path / "topics")

    await library.close()

    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_legacy_topic_logs_refuse_the_opening_and_stay_untouched(tmp_path, topic_thread):
    root = tmp_path / "topics"
    root.mkdir()
    legacy = root / "0f1e2d3c.jsonl"
    legacy.write_bytes(b'{"kind":"created"}\n')
    library = build_memory_library(topic_dir=root)

    with pytest.raises(StorageReadError) as error:
        await library.open(on_topic_thread=topic_thread)
    await library.close(on_topic_thread=topic_thread)

    assert error.value.details["reason"] == "legacy_topic_logs"
    assert list(root.iterdir()) == [legacy]
    assert legacy.read_bytes() == b'{"kind":"created"}\n'


@pytest.mark.asyncio
async def test_closing_after_a_cancelled_opening_releases_what_it_opened(
    tmp_path, topic_thread, monkeypatch
):
    root = tmp_path / "topics"
    with closing(TopicStore(FileTopicStorage(root))) as built:
        built.open()
        built.create_topic(_WORKSPACE, "A", "")
    library = build_memory_library(topic_dir=root)
    store = library.topics
    assert store is not None
    opening, release = threading.Event(), threading.Event()
    open_store = store.open

    def open_slowly() -> None:
        opening.set()
        assert release.wait(_WAIT)
        open_store()
        # 读一次，占住这个 Workspace 的目录。
        assert store.get_topics(_WORKSPACE, ("A",)) != ()

    monkeypatch.setattr(store, "open", open_slowly)
    starting = asyncio.create_task(library.open(on_topic_thread=topic_thread))
    assert await asyncio.to_thread(opening.wait, _WAIT)
    starting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await starting

    stopping = asyncio.create_task(library.close(on_topic_thread=topic_thread))
    await asyncio.sleep(0)
    assert not stopping.done()
    release.set()
    await stopping

    assert _recorded_topics(root) == ["A"]


_ENTRY = ProgressEntry(
    topic_id="A",
    entry_number=1,
    text="开始评测",
    written_at=1.0,
    first_position=1,
    last_position=8,
    from_interaction_id="A-1",
    to_interaction_id="A-8",
    to_event_seq=1,
)


@pytest.mark.asyncio
async def test_short_term_alone_opens_without_the_topic_thread_and_can_be_reopened(tmp_path):
    path = tmp_path / "short_term.db"
    built = build_memory_library(short_term_path=path)
    storage = SQLiteShortTermStorage(path)
    injected = MemoryLibrary(short_term=ShortTermMemoryStore(storage))
    assert not list(tmp_path.iterdir())

    await injected.open()
    await storage.append_entry(_WORKSPACE, _ENTRY)
    await injected.close()
    for _ in range(2):
        await built.open()
        assert built.short_term is not None and built.short_term.opened
        assert await built.short_term.list_entries(_WORKSPACE, "A") == (_ENTRY,)
        await built.close()
        assert not built.short_term.opened
    await built.close()

    assert built.topics is None and built.agent_profiles is None


@pytest.mark.asyncio
async def test_topics_that_cannot_open_leave_no_short_term_file(tmp_path, topic_thread):
    root, path = tmp_path / "topics", tmp_path / "short_term.db"
    root.mkdir()
    (root / "0f1e2d3c.jsonl").write_bytes(b'{"kind":"created"}\n')
    library = build_memory_library(topic_dir=root, short_term_path=path)

    with pytest.raises(StorageReadError):
        await library.open(on_topic_thread=topic_thread)
    await library.close(on_topic_thread=topic_thread)

    assert not path.exists()


@pytest.mark.asyncio
async def test_a_short_term_store_that_cannot_open_leaves_topics_usable(
    tmp_path, topic_thread, caplog
):
    root, path = tmp_path / "topics", tmp_path / "short_term.db"
    damaged = b"not a database" * 64
    path.write_bytes(damaged)
    library = build_memory_library(topic_dir=root, short_term_path=path)
    topics, short_term = library.topics, library.short_term
    assert topics is not None and short_term is not None

    with caplog.at_level(logging.ERROR):
        await library.open(on_topic_thread=topic_thread)
    try:
        await topic_thread(lambda: topics.create_topic(_WORKSPACE, "A", ""))
        opened = short_term.opened
    finally:
        await library.close(on_topic_thread=topic_thread)

    assert not opened
    assert "reason=short_term_storage_unavailable, error_class=DatabaseError" in caplog.text
    assert path.read_bytes() == damaged
    assert _recorded_topics(root) == ["A"]


@pytest.mark.asyncio
async def test_other_errors_of_opening_the_short_term_store_are_not_hidden(tmp_path, monkeypatch):
    library = build_memory_library(short_term_path=tmp_path / "short_term.db")
    assert library.short_term is not None

    async def broken_open() -> None:
        raise RuntimeError("程序错误")

    monkeypatch.setattr(library.short_term, "open", broken_open)

    with pytest.raises(RuntimeError, match="程序错误"):
        await library.open()


@pytest.mark.asyncio
@pytest.mark.parametrize("topics_fail", [False, True], ids=["topics-close", "both-fail"])
async def test_topics_close_after_the_short_term_store_even_when_it_fails(
    tmp_path, topic_thread, monkeypatch, caplog, topics_fail
):
    root = tmp_path / "topics"
    library = build_memory_library(topic_dir=root, short_term_path=tmp_path / "short_term.db")
    topics, short_term = library.topics, library.short_term
    assert topics is not None and short_term is not None
    await library.open(on_topic_thread=topic_thread)
    await topic_thread(lambda: topics.create_topic(_WORKSPACE, "A", ""))
    close_topics, close_short_term = topics.close, short_term.close
    order: list[str] = []

    async def failing_short_term_close() -> None:
        await close_short_term()
        order.append("short_term")
        raise OSError("short term close failed")

    def topics_close() -> None:
        close_topics()
        order.append("topics")
        if topics_fail:
            raise RuntimeError("topics close failed")

    monkeypatch.setattr(short_term, "close", failing_short_term_close)
    monkeypatch.setattr(topics, "close", topics_close)

    with caplog.at_level(logging.ERROR), pytest.raises(OSError, match="short term close failed"):
        await library.close(on_topic_thread=topic_thread)

    assert order == ["short_term", "topics"]
    assert ("topics close failed" in caplog.text) is topics_fail
    assert _recorded_topics(root) == ["A"]
