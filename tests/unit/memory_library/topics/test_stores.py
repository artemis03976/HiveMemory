"""按 Workspace 分开的话题库的单元测试：目录、首次建库与重开、旧版日志、列出与关闭。

被测对象：``TopicStores``，以临时目录中的真实 ``TopicStore`` 为协作者；首次建库的失败在原始文件的
追加与同步处注入。
保护的契约：
- 还没有建立过话题的 Workspace 要库时回答没有，什么也不建；首次建库在由完整归属得出的目录中进行，
  之后要库交回同一份库，重新开启后按已有目录打开；不同 Workspace 互不可见；
- 首次建库失败而留下目录时，下一次要库按已有目录打开：首条建立记录已经写成就接着用，没有写成就以存储
  读取错误报告，不覆盖目录；
- 根目录下直接留有旧版本的话题日志时拒绝使用这个根目录，不改动这些文件；
- 列出建过的库每次都重新检查根目录：已打开的库用打开时核实的归属，未打开的库只读首条建立记录、读完
  释放目录，只要过库的 Workspace 与不像话题库的目录不计入；任一目录核对不了归属（原始记录残缺、目录名
  不是归属的摘要）时整次失败，已打开的库照常可用，目录修好后下一次列出即可成功；
- 关闭逐库释放，某个库关闭失败时其余的库照样关闭。
"""

from __future__ import annotations

import shutil

import pytest

from hivememory.core.errors import StorageReadError, StorageWriteError, WorkspaceMismatchError
from hivememory.memory_library.topics import TopicStore, TopicStores
from hivememory.memory_library.topics.records import RecordFile
from hivememory.memory_library.topics.store import RECORDS_FILE
from hivememory.memory_library.topics.stores import workspace_directory_name
from tests.helpers.topics import FakeClock
from tests.helpers.workspace import make_identity_scope

_WORKSPACE = make_identity_scope(user_id="u1", workspace_id="ws-a").workspace_identity
_OTHER = make_identity_scope(user_id="u1", workspace_id="ws-b").workspace_identity
_THIRD = make_identity_scope(user_id="u2", workspace_id="ws-a").workspace_identity


@pytest.fixture
def root(tmp_path):
    return tmp_path / "topics"


@pytest.fixture
def stores(root):
    stores = TopicStores(root, clock=FakeClock())
    yield stores
    stores.close()


def _fail_first_record_once(monkeypatch, *, written: bool) -> None:
    """让首条建立记录失败一次：``written`` 时已经写下、同步落盘时失败，否则写到一半失败、没有写成。"""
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


def _build(root, *workspaces) -> None:
    """为每个 Workspace 建库并写下一个话题，随后关闭、释放全部目录。"""
    builder = TopicStores(root, clock=FakeClock())
    try:
        for workspace in workspaces:
            builder.create(workspace, "A", "比较两套方案")
    finally:
        builder.close()


class TestOpenAndCreate:
    def test_a_workspace_without_a_library_gets_none_and_nothing_is_built(self, stores, root):
        assert stores.open(_WORKSPACE) is None
        assert stores.list_workspaces() == ()
        assert not root.exists()

    def test_a_library_is_built_in_its_workspace_directory_and_found_again(self, stores, root):
        created = stores.create(_WORKSPACE, "A", "比较两套方案")

        assert [path.name for path in root.iterdir()] == [workspace_directory_name(_WORKSPACE)]
        assert stores.open(_WORKSPACE) is created
        assert stores.open(_OTHER) is None
        stores.close()
        reopened = TopicStores(root, clock=FakeClock())
        try:
            assert reopened.open(_WORKSPACE).get_topic("A").topic.topic_summary == "比较两套方案"
        finally:
            reopened.close()

    def test_a_first_build_whose_record_was_written_is_used_next_time(self, stores, monkeypatch):
        _fail_first_record_once(monkeypatch, written=True)
        with pytest.raises(StorageWriteError):
            stores.create(_WORKSPACE, "A", "")

        assert stores.open(_WORKSPACE).get_topic("A") is not None

    def test_a_first_build_without_its_record_reports_an_error_and_keeps_the_directory(
        self, stores, root, monkeypatch
    ):
        _fail_first_record_once(monkeypatch, written=False)
        with pytest.raises(StorageWriteError):
            stores.create(_WORKSPACE, "A", "")
        records = root / workspace_directory_name(_WORKSPACE) / RECORDS_FILE
        left = records.read_bytes()

        with pytest.raises(StorageReadError) as error:
            stores.open(_WORKSPACE)

        assert error.value.details["reason"] == "first_record_incomplete"
        assert records.read_bytes() == left

    def test_legacy_topic_logs_under_the_root_are_refused(self, root):
        root.mkdir()
        legacy = root / "0f1e2d3c.jsonl"
        legacy.write_bytes(b'{"kind":"created"}\n')
        rejected = root / "9a8b7c6d.rejected-20261201.jsonl"
        rejected.write_bytes(b"broken\n")

        with pytest.raises(StorageReadError) as error:
            TopicStores(root)

        assert error.value.details["reason"] == "legacy_topic_logs"
        assert legacy.read_bytes() == b'{"kind":"created"}\n'
        assert rejected.read_bytes() == b"broken\n"


class TestListing:
    def test_libraries_on_disk_are_listed_without_being_opened(self, root):
        _build(root, _WORKSPACE, _OTHER)
        (root / "notes").mkdir()
        stores = TopicStores(root, clock=FakeClock())
        try:
            assert stores.open(_THIRD) is None

            listed = stores.list_workspaces()

            assert listed == tuple(sorted((_WORKSPACE, _OTHER), key=workspace_directory_name))
            with TopicStore.open(root / workspace_directory_name(_OTHER), _OTHER) as unlocked:
                assert len(unlocked.list_topics()) == 1
        finally:
            stores.close()

    def test_an_open_library_is_listed_from_its_registration(self, stores):
        stores.create(_WORKSPACE, "A", "")

        assert stores.list_workspaces() == (_WORKSPACE,)

    def test_an_unreadable_directory_fails_the_listing_until_it_is_gone(self, stores, root):
        stores.create(_WORKSPACE, "A", "")
        broken = root / ("0" * 32)
        broken.mkdir()
        (broken / RECORDS_FILE).write_bytes(b'{"kind":"created"')

        with pytest.raises(StorageReadError) as error:
            stores.list_workspaces()
        still_open = stores.open(_WORKSPACE).get_topic("A")
        shutil.rmtree(broken)

        assert error.value.details["reason"] == "first_record_incomplete"
        assert still_open is not None
        assert stores.list_workspaces() == (_WORKSPACE,)

    @pytest.mark.parametrize("renamed_to", ["f" * 32, "copied-library"], ids=["digest", "plain"])
    def test_a_library_under_another_directory_name_is_a_mismatch(self, root, renamed_to):
        _build(root, _WORKSPACE)
        (root / workspace_directory_name(_WORKSPACE)).rename(root / renamed_to)
        stores = TopicStores(root, clock=FakeClock())
        try:
            with pytest.raises(WorkspaceMismatchError) as error:
                stores.list_workspaces()
        finally:
            stores.close()

        assert error.value.details["reason"] == "directory_name_mismatch"


def test_closing_releases_the_other_libraries_when_one_fails(stores, root, monkeypatch):
    failing = stores.create(_WORKSPACE, "A", "")
    stores.create(_OTHER, "A", "")
    real_close = failing.close

    def close_failing() -> None:
        raise OSError("injected")

    monkeypatch.setattr(failing, "close", close_failing)

    stores.close()

    with TopicStore.open(root / workspace_directory_name(_OTHER), _OTHER) as reopened:
        assert reopened.get_topic("A") is not None
    real_close()
