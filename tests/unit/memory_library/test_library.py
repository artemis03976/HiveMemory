"""MemoryLibrary：由装配者逐项添加 Store，同一种只有一个。"""

from __future__ import annotations

import pytest

from hivememory.config.patchouli import (
    AgentProfileStorageConfig,
    MemoryLibraryConfig,
    TopicStorageConfig,
)
from hivememory.core.models import AgentProfile
from hivememory.memory_library.library import MemoryLibrary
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
