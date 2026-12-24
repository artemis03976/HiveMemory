"""FileAgentProfileStorage：图纸与文件的往返、不合格文件的原因，以及介质故障的报告。"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from hivememory.core.errors import InvalidAgentProfileError, StorageReadError, StorageWriteError
from hivememory.core.models import AgentProfile
from hivememory.memory_library.agent_profiles import file_storage
from hivememory.memory_library.agent_profiles.file_storage import FileAgentProfileStorage


@pytest.fixture
def root(tmp_path) -> Path:
    """图纸目录，首次写入之前不存在。"""
    return tmp_path / "data" / "agent_profiles"


@pytest.fixture
def storage(root) -> FileAgentProfileStorage:
    return FileAgentProfileStorage(root)


def _write(root: Path, name: str, content: str | bytes) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    path.write_bytes(content.encode() if isinstance(content, str) else content)
    return path


def test_first_insert_creates_the_directory_and_reads_back_equal(root, storage):
    """带冒号的标题、没有覆盖的采样参数与带分隔线的多行人设都原样读回。"""
    profile = AgentProfile(
        agent_id="reviewer",
        title="审查员: Reviewer",
        summary="指出问题\n给出建议",
        persona="严格审查。\n---\n先看边界条件。",
        model="deepseek-chat",
        temperature=0.2,
        enabled=False,
    )

    inserted = storage.insert(profile)

    assert inserted is not None and inserted.profile == profile
    assert storage.read("reviewer") == inserted
    assert [path.name for path in root.iterdir()] == ["reviewer.md"]


def test_insert_returns_the_profile_as_saved(storage):
    """人设中的 CRLF 在文件中统一为换行，返回的是实际保存的内容。"""
    inserted = storage.insert(AgentProfile(agent_id="reviewer", persona="第一行\r\n第二行"))

    assert inserted is not None and inserted.profile.persona == "第一行\n第二行"
    assert storage.read("reviewer") == inserted


def test_hand_edited_file_takes_effect_on_the_next_read(root, storage):
    """没有缓存；Windows 编辑器写入的 BOM 与 CRLF 不影响读取，保存时间取文件的修改时间。"""
    storage.insert(AgentProfile(agent_id="reviewer", title="原来的", persona="原来的人设"))
    text = "---\r\ntitle: 手改的\r\ntemperature: 1\r\n---\r\n\r\n新的人设。\r\n"
    path = _write(root, "reviewer.md", b"\xef\xbb\xbf" + text.encode())
    edited_at = datetime(2026, 12, 1, 8, 30, tzinfo=UTC)
    os.utime(path, (edited_at.timestamp(), edited_at.timestamp()))

    stored = storage.read("reviewer")

    assert stored is not None
    assert stored.profile == AgentProfile(
        agent_id="reviewer", title="手改的", temperature=1.0, persona="新的人设。"
    )
    assert stored.saved_at == edited_at


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        ("只有人设，没有 frontmatter", "missing_frontmatter"),
        ("---\ntitle: 没有结束\n人设", "missing_frontmatter"),
        ("---\ntitle: a: b\n---\n", "invalid_frontmatter"),
        ("---\n- title\n---\n", "invalid_frontmatter"),
        # 形状是日期、但没有这一天：解析器抛出的不是它自己的错误类型。
        ("---\ntitle: 2001-99-99\n---\n", "invalid_frontmatter"),
        ("---\npersona: 不能写在这里\n---\n正文人设", "unknown_field"),
        ('---\ntemperature: "0.3"\n---\n', "invalid_value"),
        (b"---\ntitle: \xff\xfe\n---\n", "unreadable"),
    ],
)
def test_damaged_file_is_reported_and_kept(root, storage, content, reason):
    path = _write(root, "reviewer.md", content)
    original = path.read_bytes()

    with pytest.raises(InvalidAgentProfileError) as caught:
        storage.read("reviewer")

    assert (caught.value.details["reason"], caught.value.details["agent_id"]) == (
        reason,
        "reviewer",
    )
    assert path.read_bytes() == original


def test_name_that_cannot_be_an_agent_id_has_no_record(root, storage):
    """不合命名规则的名字不会被拼进路径：目录之外的同名文件读不到，也删不掉。"""
    outside = _write(root.parent, "outside.md", "---\ntitle: 目录之外\n---\n")
    root.mkdir()

    assert storage.read("../outside") is None
    assert storage.delete("../outside") is False
    assert outside.exists()


def test_list_ids_reports_every_occupied_id_and_nothing_else(root, storage):
    """损坏的图纸同样占用标识；其他文件与不能做标识的文件名不对应图纸。"""
    storage.insert(AgentProfile(agent_id="reviewer"))
    _write(root, "damaged.md", "没有写完的图纸")
    for name in ("reviewer_x1.tmp", "notes.txt", "review plan.md", ".md"):
        _write(root, name, "")

    assert sorted(storage.list_ids()) == ["damaged", "reviewer"]


def test_listing_and_reading_agree_on_a_capitalized_file_name(root, storage):
    """文件名不区分大小写时，手工放入的大写文件名就是这份图纸；区分时列举与读取都找不到它。"""
    _write(root, "Writer.md", "---\ntitle: 手工放入\n---\n")

    listed = "writer" in storage.list_ids()

    assert listed is (storage.read("writer") is not None)


def test_file_with_a_reserved_name_is_invalid(root, storage):
    _write(root, "default.md", "---\ntitle: 冒充内置图纸\n---\n")

    with pytest.raises(InvalidAgentProfileError) as caught:
        storage.read("default")

    assert caught.value.details["reason"] == "invalid_agent_id"


@pytest.mark.parametrize(
    ("profile", "reason"),
    [
        (AgentProfile(title="没有标识"), "invalid_agent_id"),
        (AgentProfile(agent_id="../escape"), "invalid_agent_id"),
        # 半个代理对不能编码为 UTF-8。
        (AgentProfile(agent_id="reviewer", persona="\ud800"), "invalid_value"),
    ],
)
def test_profile_that_could_not_be_read_back_is_not_written(tmp_path, storage, profile, reason):
    with pytest.raises(InvalidAgentProfileError) as caught:
        storage.insert(profile)

    assert caught.value.details["reason"] == reason
    assert list(tmp_path.iterdir()) == []


def test_directory_that_does_not_exist_yet_is_empty_and_stays_absent(tmp_path, storage):
    """首次新建之前没有任何图纸：列举、读取、替换与删除都不建立目录。"""
    assert storage.list_ids() == ()
    assert storage.read("reviewer") is None
    assert storage.replace(AgentProfile(agent_id="reviewer")) is None
    assert storage.delete("reviewer") is False
    assert list(tmp_path.iterdir()) == []


def test_location_that_is_a_file_is_a_storage_failure(root, storage):
    """配置的位置是普通文件时读写都报告存储故障，不当作没有图纸；那个文件保持原样。"""
    root.parent.mkdir()
    root.write_text("别的文件", encoding="utf-8")

    failures = [
        (StorageReadError, storage.list_ids),
        (StorageReadError, lambda: storage.read("reviewer")),
        (StorageWriteError, lambda: storage.insert(AgentProfile(agent_id="reviewer"))),
        (StorageWriteError, lambda: storage.replace(AgentProfile(agent_id="reviewer"))),
        (StorageWriteError, lambda: storage.delete("reviewer")),
    ]
    for error, operation in failures:
        with pytest.raises(error) as caught:
            operation()
        assert isinstance(caught.value.__cause__, OSError)

    assert root.read_text(encoding="utf-8") == "别的文件"


def test_record_that_cannot_be_accessed_is_not_reported_as_missing(root, storage):
    """记录存在却打不开、删不掉，不能解释成缺失。"""
    (root / "reviewer.md").mkdir(parents=True)

    with pytest.raises(StorageReadError) as reading:
        storage.read("reviewer")
    with pytest.raises(StorageWriteError) as deleting:
        storage.delete("reviewer")

    for caught in (reading, deleting):
        assert caught.value.details["agent_id"] == "reviewer"
        assert isinstance(caught.value.__cause__, OSError)


def test_failed_write_leaves_no_file_behind(root, storage, monkeypatch):
    def fail_replace(_source, _target):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail_replace)

    with pytest.raises(StorageWriteError) as caught:
        storage.insert(AgentProfile(agent_id="reviewer"))

    assert str(caught.value.__cause__) == "disk full"
    assert list(root.iterdir()) == []


def test_write_that_cannot_be_confirmed_is_a_write_failure(storage, monkeypatch):
    """写入之后找不到文件：报告写入失败，不当作标识已被占用，也不当作成功。"""
    monkeypatch.setattr(file_storage, "write_atomically", lambda _path, _content: None)

    with pytest.raises(StorageWriteError):
        storage.insert(AgentProfile(agent_id="reviewer"))


def test_replace_rewrites_the_whole_record(root, storage):
    """替换之后只剩新的内容，原来覆盖过的采样参数不会留下。"""
    storage.insert(AgentProfile(agent_id="reviewer", title="原来的", temperature=0.2))
    changed = AgentProfile(agent_id="reviewer", title="新的", persona="新的人设。")

    replaced = storage.replace(changed)

    assert replaced is not None and replaced.profile == changed
    assert storage.read("reviewer") == replaced
    assert [path.name for path in root.iterdir()] == ["reviewer.md"]


def test_failed_replacement_keeps_the_original_file(root, storage, monkeypatch):
    storage.insert(AgentProfile(agent_id="reviewer", title="原来的"))
    original = (root / "reviewer.md").read_bytes()

    def fail_replace(_source, _target):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail_replace)

    with pytest.raises(StorageWriteError):
        storage.replace(AgentProfile(agent_id="reviewer", title="新的"))

    assert {path.name: path.read_bytes() for path in root.iterdir()} == {"reviewer.md": original}


def test_delete_removes_only_that_record_even_if_damaged(root, storage):
    storage.insert(AgentProfile(agent_id="reviewer"))
    _write(root, "damaged.md", "没有写完的图纸")

    assert storage.delete("damaged") is True
    assert storage.delete("damaged") is False
    assert [path.name for path in root.iterdir()] == ["reviewer.md"]
