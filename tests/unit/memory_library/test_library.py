"""MemoryLibrary：由装配者逐项添加 Store，同一种只有一个。"""

from __future__ import annotations

import pytest

from hivememory.config.patchouli import AgentProfileStorageConfig, MemoryLibraryConfig
from hivememory.core.models import AgentProfile
from hivememory.memory_library.library import MemoryLibrary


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
