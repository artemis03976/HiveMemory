"""图纸的标识与字段规则，以及 AgentProfileStore 新建时不覆盖已有记录。"""

from __future__ import annotations

import pytest

from hivememory.core.errors import AgentProfileExistsError, InvalidAgentProfileError
from hivememory.core.models import AgentProfile
from hivememory.memory_library.agent_profiles.file_storage import FileAgentProfileStorage
from hivememory.memory_library.agent_profiles.store import AgentProfileStore, profile_from_fields


@pytest.mark.parametrize(
    "agent_id", ["", "Reviewer", "../escape", "a" * 61, "default", "omni_doll", "system"]
)
def test_agent_id_outside_the_naming_rule_is_rejected(agent_id):
    """不合命名规则的标识、内置图纸的两个名字与保留的 system 都不能用于自定义图纸。"""
    with pytest.raises(InvalidAgentProfileError) as caught:
        profile_from_fields(agent_id, {}, persona="")

    assert caught.value.details == {"reason": "invalid_agent_id", "agent_id": agent_id}


@pytest.mark.parametrize(
    ("fields", "names"),
    [
        ({"title": "审查员", "language": "zh"}, ["language"]),
        ({"agent_id": "other"}, ["agent_id"]),
        # 手写的键可能是数字，和文本键一起报告。
        ({1: "x", "language": "zh"}, ["1", "language"]),
    ],
)
def test_unknown_fields_are_rejected_by_name(fields, names):
    with pytest.raises(InvalidAgentProfileError) as caught:
        profile_from_fields("reviewer", fields, persona="")

    assert caught.value.details["reason"] == "unknown_field"
    assert caught.value.details["fields"] == names


@pytest.mark.parametrize(
    ("fields", "persona", "field"),
    [
        ({"temperature": "0.3"}, "", "temperature"),
        ({"top_p": 1.5}, "", "top_p"),
        ({"enabled": 1}, "", "enabled"),
        ({}, None, "persona"),
    ],
)
def test_values_are_checked_without_conversion(fields, persona, field):
    """写成字符串的数字、超出范围的值与类型不符的值都不合格，并指出是哪个字段。"""
    with pytest.raises(InvalidAgentProfileError) as caught:
        profile_from_fields("reviewer", fields, persona=persona)

    assert (caught.value.details["reason"], caught.value.details["field"]) == (
        "invalid_value",
        field,
    )


@pytest.mark.parametrize("existing", ["---\ntitle: 原来的\n---\n", "没有写完的图纸"])
def test_create_never_overwrites_an_existing_record(tmp_path, existing):
    """记录占用着标识，内容已经无法解析时也一样；原文件逐字保留。"""
    path = tmp_path / "reviewer.md"
    path.write_text(existing, encoding="utf-8")
    original = path.read_bytes()
    store = AgentProfileStore(FileAgentProfileStorage(tmp_path))

    with pytest.raises(AgentProfileExistsError) as caught:
        store.create(AgentProfile(agent_id="reviewer", title="新的"))

    assert caught.value.details == {"agent_id": "reviewer"}
    assert path.read_bytes() == original
