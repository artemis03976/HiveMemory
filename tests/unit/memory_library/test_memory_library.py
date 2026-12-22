"""空书库与文件式 Profile 的装配、开闭和访问边界。"""

import sqlite3
from pathlib import Path

import pytest

from hivememory.core.models import AgentProfile
from hivememory.memory_library import AgentProfileStore, MemoryLibrary, build_memory_library


@pytest.mark.asyncio
async def test_empty_library_can_open_and_close_repeatedly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for library in (MemoryLibrary(), build_memory_library()):
        for _ in range(2):
            await library.open()
            assert library.agent_profiles is None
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
