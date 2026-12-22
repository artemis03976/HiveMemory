"""话题库的文件存储在真实目录上的集成测试：定位、首次建库、独占访问、旧版日志、列出与关闭。

被测对象：``TopicStore`` 与 ``FileTopicStorage``，首次建库与关闭的失败在原始文件与单个目录处注入。原始记录与
索引的恢复另有测试。
保护的契约：
- 还没有建立过话题的 Workspace 读到空结果，什么也不建；第一个话题在由完整归属得出的目录中建库，重新打开后
  接着用；同样的话题标识与交互标识在不同 Workspace 下互不可见、各自计数；
- 首次建库失败而留下目录时，下一次按已有目录打开：首条建立记录已经写成就接着用，没有写成就以存储读取错误
  报告，不覆盖目录；
- 根目录下直接留有旧版本的话题日志时拒绝打开，不改动这些文件；
- 列出建立过话题的 Workspace 时每次都重新检查根目录：已打开的目录用打开时核实的归属，未打开的只读首条建立
  记录、读完释放，不像话题目录的不计入；任一目录核对不了归属（原始记录缺失或残缺、目录名不是归属的
  摘要）时整次失败，已打开的目录照常可用，修好后下一次列出即可成功；
- 同一目录同一时间只能由一份存储打开，另一份读取或列出时报忙；
- 关闭逐个释放目录，某个目录关闭失败时其余的照样关闭；
- 离线建库要求给定的目录尚不存在，已有的目录不受影响。
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

import pytest

from hivememory.core.errors import (
    ResourceUnavailableError,
    StorageReadError,
    StorageWriteError,
    WorkspaceMismatchError,
)
from hivememory.memory_library.topics import FileTopicStorage, SingleTopicStorage, TopicStore
from hivememory.memory_library.topics.directory import RECORDS_FILE, TopicDirectory
from hivememory.memory_library.topics.file_storage import workspace_directory_name
from hivememory.memory_library.topics.records import RecordFile
from tests.helpers.sessions import make_interaction
from tests.helpers.workspace import make_identity_scope

_WORKSPACE = make_identity_scope(user_id="u1", workspace_id="ws-a").workspace_identity
_OTHER = make_identity_scope(user_id="u1", workspace_id="ws-b").workspace_identity
_THIRD = make_identity_scope(user_id="u2", workspace_id="ws-a").workspace_identity


@contextmanager
def _opened(root: Path) -> Iterator[TopicStore]:
    with closing(TopicStore(FileTopicStorage(root))) as store:
        store.open()
        yield store


@pytest.fixture
def root(tmp_path) -> Path:
    return tmp_path / "topics"


@pytest.fixture
def store(root) -> Iterator[TopicStore]:
    with _opened(root) as store:
        yield store


def _summaries(store: TopicStore, workspace) -> list[tuple[str, str, int]]:
    overviews, _ = store.list_topics(workspace)
    return [(o.topic.topic_id, o.topic.topic_summary, o.interaction_count) for o in overviews]


def _fail_first_record_once(monkeypatch, *, written: bool) -> None:
    """让首条建立记录失败一次：``written`` 时已经写下、同步落盘时失败，否则一个字节也没有写下。"""
    method = "sync" if written else "append"
    original = getattr(RecordFile, method)
    failed: list[bool] = []

    def failing_once(self, *args):
        if not failed:
            failed.append(True)
            if written:
                original(self, *args)
            raise OSError("injected")
        return original(self, *args)

    monkeypatch.setattr(RecordFile, method, failing_once)


def _build(root: Path, *workspaces) -> None:
    """为每个 Workspace 写下一个话题，随后关闭、释放全部目录。"""
    with _opened(root) as builder:
        for workspace in workspaces:
            builder.create_topic(workspace, "A", "比较两套方案")


# ---- 定位与首次建库 ----


def test_a_workspace_without_topics_reads_empty_and_nothing_is_built(store, root):
    assert store.list_topics(_WORKSPACE) == ((), None)
    assert store.list_topics_changed_after(_WORKSPACE, None) == ((), None)
    assert store.get_topics(_WORKSPACE, ("A",)) == ()
    assert store.lookup(_WORKSPACE, "I") is None
    assert store.topic_of_interaction(_WORKSPACE, "I") is None
    assert store.recent_topic_ids(_WORKSPACE) == ()
    assert store.list_workspaces() == ()
    assert not root.exists()


def test_each_workspace_keeps_its_own_topics_in_its_own_directory(root):
    with _opened(root) as store:
        store.create_topic(_WORKSPACE, "A", "比较两套方案")
        store.append(_WORKSPACE, "A", make_interaction("I", "第一轮"))
        store.append(_WORKSPACE, "A", make_interaction("I2", "第二轮"))
        assert store.topic_of_interaction(_OTHER, "I") is None
        store.create_topic(_OTHER, "A", "另一件事")
        placed, appended = store.append(_OTHER, "A", make_interaction("I", "同名的另一轮"))

    assert (placed.position, appended) == (1, True)
    assert {path.name for path in root.iterdir()} == {
        workspace_directory_name(_WORKSPACE),
        workspace_directory_name(_OTHER),
    }
    with _opened(root) as reopened:
        assert _summaries(reopened, _WORKSPACE) == [("A", "比较两套方案", 2)]
        assert _summaries(reopened, _OTHER) == [("A", "另一件事", 1)]


def test_a_first_build_whose_record_was_written_is_used_next_time(store, monkeypatch):
    _fail_first_record_once(monkeypatch, written=True)
    with pytest.raises(StorageWriteError) as error:
        store.create_topic_if_missing(_WORKSPACE, "A", "比较两套方案")

    assert error.value.details == {"stage": "sync", "record_may_be_written": True}
    assert store.create_topic_if_missing(_WORKSPACE, "A", "比较两套方案") is False
    assert _summaries(store, _WORKSPACE) == [("A", "比较两套方案", 0)]


def test_a_first_build_without_its_record_reports_an_error_and_keeps_the_directory(
    store, root, monkeypatch
):
    _fail_first_record_once(monkeypatch, written=False)
    with pytest.raises(StorageWriteError):
        store.create_topic_if_missing(_WORKSPACE, "A", "")
    records = root / workspace_directory_name(_WORKSPACE) / RECORDS_FILE
    left = records.read_bytes()

    with pytest.raises(StorageReadError) as error:
        store.create_topic_if_missing(_WORKSPACE, "A", "")

    assert error.value.details["reason"] == "first_record_incomplete"
    assert records.read_bytes() == left


def test_an_offline_build_requires_a_new_directory(tmp_path):
    directory = tmp_path / "existing"
    directory.mkdir()

    with pytest.raises(ValueError, match="already exists"):
        TopicStore(SingleTopicStorage(directory, _WORKSPACE, create=True)).open()

    assert list(directory.iterdir()) == []


def test_legacy_topic_logs_under_the_root_are_refused(root):
    root.mkdir()
    legacy = root / "0f1e2d3c.jsonl"
    legacy.write_bytes(b'{"kind":"created"}\n')
    rejected = root / "9a8b7c6d.rejected-20261201.jsonl"
    rejected.write_bytes(b"broken\n")

    with pytest.raises(StorageReadError) as error:
        TopicStore(FileTopicStorage(root)).open()

    assert error.value.details["reason"] == "legacy_topic_logs"
    assert legacy.read_bytes() == b'{"kind":"created"}\n'
    assert rejected.read_bytes() == b"broken\n"


# ---- 列出与独占访问 ----


def test_workspaces_on_disk_are_listed_without_being_opened(root):
    _build(root, _WORKSPACE, _OTHER)
    (root / "notes").mkdir()
    with _opened(root) as store:
        assert store.get_topics(_THIRD, ("A",)) == ()

        listed = store.list_workspaces()

        assert listed == tuple(sorted((_WORKSPACE, _OTHER), key=workspace_directory_name))
        with _opened(root) as another:
            assert _summaries(another, _OTHER) == [("A", "比较两套方案", 0)]


def test_an_opened_directory_is_busy_for_another_store_until_it_is_closed(root):
    _build(root, _WORKSPACE)
    with _opened(root) as store, _opened(root) as another:
        assert store.get_topics(_WORKSPACE, ("A",)) != ()
        assert store.list_workspaces() == (_WORKSPACE,)

        for use in (lambda: another.get_topics(_WORKSPACE, ("A",)), another.list_workspaces):
            with pytest.raises(ResourceUnavailableError) as error:
                use()
            assert error.value.details == {"resource": "topic_store", "reason": "busy"}
        store.close()

        assert another.list_workspaces() == (_WORKSPACE,)
        assert _summaries(another, _WORKSPACE) == [("A", "比较两套方案", 0)]


@pytest.mark.parametrize(
    ("first_record", "reason"),
    [(None, "records_missing"), (b'{"kind":"created"', "first_record_incomplete")],
    ids=["records-missing", "first-record-incomplete"],
)
def test_an_incomplete_directory_fails_its_reads_and_the_listing_until_it_is_gone(
    store, root, first_record, reason
):
    store.create_topic(_WORKSPACE, "A", "")
    broken = root / workspace_directory_name(_OTHER)
    broken.mkdir()
    if first_record is not None:
        (broken / RECORDS_FILE).write_bytes(first_record)

    for use in (lambda: store.list_topics(_OTHER), store.list_workspaces):
        with pytest.raises(StorageReadError) as error:
            use()
        assert error.value.details["reason"] == reason
    still_open = _summaries(store, _WORKSPACE)
    kept = (broken / RECORDS_FILE).read_bytes() if first_record is not None else None
    shutil.rmtree(broken)

    assert still_open == [("A", "", 0)]
    assert kept == first_record
    assert store.list_workspaces() == (_WORKSPACE,)


@pytest.mark.parametrize("renamed_to", ["f" * 32, "copied-library"], ids=["digest", "plain"])
def test_a_directory_under_another_name_is_a_mismatch(root, renamed_to):
    _build(root, _WORKSPACE)
    (root / workspace_directory_name(_WORKSPACE)).rename(root / renamed_to)
    with _opened(root) as store:
        with pytest.raises(WorkspaceMismatchError) as error:
            store.list_workspaces()

    assert error.value.details["reason"] == "directory_name_mismatch"


# ---- 关闭 ----


def test_closing_releases_the_other_directories_when_one_fails(store, root, monkeypatch):
    store.create_topic(_WORKSPACE, "A", "")
    store.create_topic(_OTHER, "A", "")
    close = TopicDirectory.close
    failed: list[TopicDirectory] = []

    def failing_once(directory: TopicDirectory) -> None:
        if not failed:
            failed.append(directory)
            raise OSError("injected")
        close(directory)

    monkeypatch.setattr(TopicDirectory, "close", failing_once)

    store.close()

    # 先打开的 _WORKSPACE 关闭失败，_OTHER 照样释放。
    with _opened(root) as reopened:
        assert _summaries(reopened, _OTHER) == [("A", "", 0)]
        with pytest.raises(ResourceUnavailableError):
            reopened.list_topics(_WORKSPACE)
    close(failed[0])
