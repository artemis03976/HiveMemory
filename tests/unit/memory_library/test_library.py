"""MemoryLibrary：由装配者逐项添加 Store，同一种只有一个；开馆只打开添加了的库，闭馆时一个出错也关闭其余的。"""

from __future__ import annotations

import pytest

from hivememory.config.patchouli import (
    AgentProfileStorageConfig,
    MemoryLibraryConfig,
    ShortTermStorageConfig,
    TopicStorageConfig,
)
from hivememory.core.models import AgentProfile
from hivememory.memory_library.library import MemoryLibrary
from hivememory.memory_library.short_term.store import ShortTermMemoryStore
from tests.helpers.topics import make_interaction
from tests.helpers.workspace import make_workspace_identity


def test_agent_profile_store_uses_the_configured_directory_and_is_added_once(tmp_path):
    """重复添加被拒绝，已经交出的 Store 照常可用；添加时不接触目录。"""
    root = tmp_path / "profiles"
    library = MemoryLibrary(
        MemoryLibraryConfig(agent_profiles=AgentProfileStorageConfig(root_dir=str(root)))
    )

    store = library.add_agent_profiles()
    with pytest.raises(RuntimeError, match="Agent Profile"):
        library.add_agent_profiles()
    assert not root.exists()

    store.create(AgentProfile(agent_id="reviewer"))
    assert (root / "reviewer.md").is_file()


def _library_with_topics_at(root) -> MemoryLibrary:
    return MemoryLibrary(MemoryLibraryConfig(topics=TopicStorageConfig(root_dir=str(root))))


@pytest.mark.asyncio
async def test_topic_store_is_added_once_before_opening(tmp_path):
    """添加时不接触目录；重复添加，或开馆之后才添加，都是装配错误。闭馆之后另一座书库能读回话题。"""
    root = tmp_path / "topics"
    workspace = make_workspace_identity()
    library = _library_with_topics_at(root)

    store = library.add_topics()
    with pytest.raises(RuntimeError, match="话题库"):
        library.add_topics()
    assert not root.exists()

    await library.open()
    topic = store.create_topic(workspace)
    await library.close()

    again = _library_with_topics_at(root)
    reopened = again.add_topics()
    await again.open()
    assert reopened.get_topic(workspace, topic.topic_id) == topic
    await again.close()

    late = _library_with_topics_at(root)
    await late.open()
    with pytest.raises(RuntimeError, match="话题库"):
        late.add_topics()


@pytest.mark.asyncio
async def test_library_without_topics_leaves_the_topic_directory_alone(tmp_path):
    root = tmp_path / "topics"
    library = _library_with_topics_at(root)
    library.add_agent_profiles()

    await library.open()
    await library.close()

    assert not root.exists()


def _library_at(tmp_path) -> MemoryLibrary:
    return MemoryLibrary(
        MemoryLibraryConfig(
            topics=TopicStorageConfig(root_dir=str(tmp_path / "topics")),
            short_term=ShortTermStorageConfig(db_path=str(tmp_path / "short" / "progress.db")),
        )
    )


@pytest.mark.asyncio
async def test_short_term_store_is_added_once_and_reads_back_on_its_own(tmp_path):
    """进展库只能在开馆前添加一次；之后只添加它、移除话题目录，仍能读回话题库交付时写下的进展。"""
    workspace = make_workspace_identity()
    library = _library_at(tmp_path)
    topics = library.add_topics()
    short = library.add_short_term()
    with pytest.raises(RuntimeError, match="短期进展库"):
        library.add_short_term()
    await library.open()
    topic_id = topics.create_topic(workspace).topic_id
    row, _ = topics.append_interaction(workspace, make_interaction("i1"), topic_id)
    entry = short.append_entry(workspace, topic_id, [row], text="第一轮的进展")
    await library.close()
    with pytest.raises(RuntimeError, match="短期进展库"):
        library.add_short_term()

    for path in (tmp_path / "topics").iterdir():
        path.unlink()
    (tmp_path / "topics").rmdir()
    alone = _library_at(tmp_path)
    reopened = alone.add_short_term()
    await alone.open()
    assert reopened.list_entries(workspace, topic_id) == (entry,)
    await alone.close()
    assert not (tmp_path / "topics").exists()


@pytest.mark.asyncio
async def test_library_without_short_term_leaves_its_database_alone(tmp_path):
    library = _library_at(tmp_path)
    library.add_topics()

    await library.open()
    await library.close()

    assert not (tmp_path / "short").exists()


@pytest.mark.asyncio
async def test_failure_closing_one_store_still_closes_the_others(tmp_path, monkeypatch):
    """进展库关闭出错时照样释放话题目录，再传出这个错误。"""
    library = _library_at(tmp_path)
    library.add_topics()
    library.add_short_term()
    await library.open()

    def fail(self):
        raise OSError("close failed")

    with monkeypatch.context() as patch:
        patch.setattr(ShortTermMemoryStore, "close", fail)
        with pytest.raises(OSError, match="close failed"):
            await library.close()

    other = _library_at(tmp_path)
    other.add_topics()
    await other.open()
    await other.close()
