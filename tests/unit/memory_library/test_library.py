"""MemoryLibrary：由装配者逐项添加 Store，同一种只有一个；开馆只打开添加了的库，闭馆时一个出错也关闭其余的。"""

from __future__ import annotations

import pytest
import pytest_asyncio
from pydantic import ValidationError

from hivememory.config.patchouli import (
    AgentProfileStorageConfig,
    MemoryLibraryConfig,
    MidTermStorageConfig,
    QdrantConfig,
    ShortTermStorageConfig,
    TopicStorageConfig,
)
from hivememory.config.shared import EmbeddingConfig
from hivememory.core.errors import StorageOfflineError
from hivememory.core.models import (
    ActorIdentity,
    AgentProfile,
    IndexLayer,
    MemoryAtom,
    MemoryType,
    PayloadLayer,
)
from hivememory.core.models.query import QueryFilters
from hivememory.memory_library.library import MemoryLibrary
from hivememory.memory_library.mid_term.models import MetadataChanges
from hivememory.memory_library.mid_term.store import MidTermMemoryStore
from hivememory.memory_library.short_term.store import ShortTermMemoryStore
from tests.helpers.memory import make_memory_metadata
from tests.helpers.mid_term_index import install_index_fakes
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


def test_library_rejects_conflicting_paths_set_after_config_creation(tmp_path):
    config = MemoryLibraryConfig(topics=TopicStorageConfig(root_dir=str(tmp_path)))
    config.mid_term.db_path = str(tmp_path / "index.db")

    with pytest.raises(ValidationError, match="中期记录库"):
        MemoryLibrary(config)


@pytest.mark.asyncio
async def test_library_uses_the_locations_at_assembly(tmp_path, monkeypatch):
    """调用方复用配置、改变工作目录后，书库仍在装配时选定的位置开馆。"""
    monkeypatch.chdir(tmp_path)
    config = MemoryLibraryConfig(short_term=ShortTermStorageConfig(db_path="progress.db"))
    library = MemoryLibrary(config)
    config.short_term.db_path = "other.db"
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)

    library.add_short_term()
    await library.open()
    await library.close()

    assert (tmp_path / "progress.db").is_file()
    assert not list(other.iterdir())


@pytest.mark.parametrize(
    "add_store",
    [
        MemoryLibrary.add_agent_profiles,
        MemoryLibrary.add_topics,
        MemoryLibrary.add_short_term,
        MemoryLibrary.add_mid_term,
    ],
)
@pytest.mark.asyncio
async def test_an_open_library_rejects_new_stores(add_store):
    library = MemoryLibrary(MemoryLibraryConfig())
    await library.open()
    with pytest.raises(RuntimeError, match="开馆之前"):
        add_store(library)
    assert library.empty
    await library.close()


def _library_with_topics_at(root) -> MemoryLibrary:
    return MemoryLibrary(MemoryLibraryConfig(topics=TopicStorageConfig(root_dir=str(root))))


@pytest.mark.asyncio
async def test_topic_store_is_added_once_before_opening(tmp_path):
    """添加时不接触目录，重复添加是装配错误。闭馆之后另一座书库能读回话题。"""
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
            mid_term=MidTermStorageConfig(db_path=str(tmp_path / "mid" / "memories.db")),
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
async def test_mid_term_store_is_added_once_and_reads_back_on_its_own(tmp_path):
    """记录库只能在开馆前添加一次；之后只添加它，按别名读回的记忆可以直接用来修订。进展库的文件原样保留。"""
    workspace = make_workspace_identity()
    reader = ActorIdentity(user_id=workspace.owner_user_id, agent_id="reader")
    library = _library_at(tmp_path)
    library.add_short_term()
    mid = library.add_mid_term()
    with pytest.raises(RuntimeError, match="中期记录库"):
        library.add_mid_term()
    await library.open()
    created = await mid.create(
        workspace,
        MemoryAtom(
            meta=make_memory_metadata(source_agent_id="writer", user_id=workspace.owner_user_id),
            index=IndexLayer(title="评测缓存", memory_type=MemoryType.FACT, alias="eval_cache"),
            payload=PayloadLayer(content="放在 .cache"),
        ),
    )
    await library.close()
    with pytest.raises(RuntimeError, match="中期记录库"):
        library.add_mid_term()
    progress = (tmp_path / "short" / "progress.db").read_bytes()

    alone = _library_at(tmp_path)
    reopened = alone.add_mid_term()
    await alone.open()
    old = reopened.get(workspace, "eval_cache", actor=reader)
    saved = await reopened.revise(workspace, old, index=old.index, content="放在 .cache/eval")
    scored = await reopened.update_metadata(
        workspace, saved.id, MetadataChanges(confidence_score=0.8)
    )
    await alone.close()

    assert old == created
    assert (saved.id, saved.meta.version) == (created.id, 2)
    assert (scored.id, scored.meta.version) == (created.id, 2)
    assert (tmp_path / "short" / "progress.db").read_bytes() == progress


@pytest.mark.asyncio
async def test_library_leaves_the_databases_it_was_not_given_alone(tmp_path):
    library = _library_at(tmp_path)
    library.add_topics()

    await library.open()
    await library.close()

    assert not (tmp_path / "short").exists()
    assert not (tmp_path / "mid").exists()


def _fail(self):
    raise OSError("close failed")


async def _fail_async(self):
    raise OSError("close failed")


@pytest.mark.parametrize(
    ("failing", "fail", "other"),
    [(ShortTermMemoryStore, _fail, "mid"), (MidTermMemoryStore, _fail_async, "short")],
    ids=["short-term", "mid-term"],
)
@pytest.mark.asyncio
async def test_failure_closing_one_store_still_closes_the_others(
    tmp_path, monkeypatch, failing, fail, other
):
    """一个库关闭出错时照样关闭另一个数据库、释放话题目录，再传出这个错误。"""
    library = _library_at(tmp_path)
    library.add_topics()
    stores = {"short": library.add_short_term(), "mid": library.add_mid_term()}
    await library.open()

    with monkeypatch.context() as patch:
        patch.setattr(failing, "close", fail)
        with pytest.raises(OSError, match="close failed"):
            await library.close()

    workspace = make_workspace_identity()
    reads = {
        "short": lambda: stores["short"].last_positions(workspace, ["topic"]),
        "mid": lambda: stores["mid"].get(
            workspace, "eval_cache", actor=ActorIdentity(user_id="u", agent_id="reader")
        ),
    }
    with pytest.raises(StorageOfflineError):
        reads[other]()
    again = _library_at(tmp_path)
    again.add_topics()
    await again.open()
    await again.close()


@pytest.mark.parametrize(
    "index_configuration",
    [{"qdrant": QdrantConfig()}, {"embedding": EmbeddingConfig()}],
    ids=["qdrant-only", "embedding-only"],
)
def test_the_mid_term_index_needs_both_configurations(tmp_path, index_configuration):
    library = _library_at(tmp_path)

    with pytest.raises(ValueError):
        library.add_mid_term(**index_configuration)

    library.add_mid_term()


@pytest_asyncio.fixture
async def index_fakes(monkeypatch):
    service, encoder = install_index_fakes(monkeypatch)
    yield service, encoder
    await service.client.close()


def _note(workspace, title: str) -> MemoryAtom:
    return MemoryAtom(
        meta=make_memory_metadata(source_agent_id="writer", user_id=workspace.owner_user_id),
        index=IndexLayer(title=title, memory_type=MemoryType.FACT),
        payload=PayloadLayer(content=title),
    )


@pytest.mark.asyncio
async def test_withdrawing_the_index_keeps_the_records_and_reenabling_reconciles_them(
    tmp_path, index_fakes
):
    """撤下索引时不连接 Qdrant、不编码，记录照常写；重新装配后，期间写入的记录也能搜到。"""
    qdrant, encoder = index_fakes
    workspace = make_workspace_identity()
    reader = ActorIdentity(user_id=workspace.owner_user_id, agent_id="reader")
    index = {
        "qdrant": QdrantConfig(collection_name="test_memories"),
        "embedding": EmbeddingConfig(),
    }

    with_index = _library_at(tmp_path)
    mid = with_index.add_mid_term(**index)
    await with_index.open()
    first = await mid.create(workspace, _note(workspace, "evaluation cache"))
    await with_index.close()
    connections, encodings = qdrant.connections, encoder.encodings

    without = _library_at(tmp_path)
    plain = without.add_mid_term()
    await without.open()
    second = await plain.create(workspace, _note(workspace, "evaluation notes"))
    await without.close()
    assert (qdrant.connections, encoder.encodings) == (connections, encodings)

    again = _library_at(tmp_path)
    mid = again.add_mid_term(**index)
    await again.open()
    results = await mid.search(
        workspace, "evaluation", QueryFilters(), actor=reader, mode="sparse", limit=10
    )
    await again.close()
    assert {memory.id for memory, _ in results} == {first.id, second.id}
