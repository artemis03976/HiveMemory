"""AgentProfileFamiliar：由提交的字段新建与修改图纸，以及一份图纸能否用于执行的判断。"""

from __future__ import annotations

import pytest

from hivememory.core.errors import InvalidAgentProfileError, ResourceNotFoundError
from hivememory.core.models import OMNI_DOLL_PROFILE, AgentProfile
from hivememory.memory_library.agent_profiles.file_storage import FileAgentProfileStorage
from hivememory.memory_library.agent_profiles.store import AgentProfileStore
from hivememory.patchouli.contracts.errors import ProfileResolutionError
from hivememory.patchouli.services.agent_profiles import AgentProfileFamiliar


@pytest.fixture
def familiar(tmp_path) -> AgentProfileFamiliar:
    return AgentProfileFamiliar(AgentProfileStore(FileAgentProfileStorage(tmp_path)))


@pytest.mark.asyncio
async def test_created_profile_keeps_defaults_and_resolves_by_alias(familiar):
    """没有提交的字段取默认值；别名首尾的空白不影响解析。"""
    created = await familiar.create("reviewer", {"title": "审查员", "persona": "严格审查。"})

    expected = AgentProfile(agent_id="reviewer", title="审查员", persona="严格审查。")
    assert created.profile == expected
    assert await familiar.resolve(" reviewer ") == expected


@pytest.mark.parametrize(
    ("fields", "reason"),
    [({"agent_id": "other"}, "unknown_field"), ({"temperature": "0.3"}, "invalid_value")],
)
@pytest.mark.asyncio
async def test_submitted_fields_follow_the_same_rules_as_files(familiar, tmp_path, fields, reason):
    with pytest.raises(InvalidAgentProfileError) as caught:
        await familiar.create("reviewer", fields)

    assert caught.value.details["reason"] == reason
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("alias", [None, "  ", "default", "omni_doll"])
@pytest.mark.asyncio
async def test_builtin_profile_is_returned_as_an_independent_copy(familiar, alias):
    resolved = await familiar.resolve(alias)
    assert resolved == OMNI_DOLL_PROFILE

    resolved.persona = "调用方的修改"

    assert (await familiar.resolve(alias)).persona == ""


@pytest.mark.parametrize("alias", ["ghost", "Not/An/Id"])
@pytest.mark.asyncio
async def test_missing_profile_does_not_fall_back_to_the_builtin(familiar, alias):
    """没有这份图纸，或名字根本不能做标识，都按缺失拒绝。"""
    with pytest.raises(ResourceNotFoundError) as caught:
        await familiar.resolve(alias)

    assert caught.value.details == {"resource": "agent_profile", "agent_alias": alias}


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        ("---\ntemperature: 冷\n---\n", "invalid_config"),
        ("---\nenabled: false\n---\n", "profile_disabled"),
    ],
)
@pytest.mark.asyncio
async def test_damaged_or_disabled_profile_is_refused_until_it_is_fixed(
    familiar, tmp_path, content, reason
):
    path = tmp_path / "reviewer.md"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ProfileResolutionError) as caught:
        await familiar.resolve("reviewer")
    assert caught.value.details == {"agent_alias": "reviewer", "reason": reason}

    path.write_text("---\ntitle: 可用\n---\n", encoding="utf-8")
    assert (await familiar.resolve("reviewer")).title == "可用"


@pytest.mark.asyncio
async def test_update_changes_only_the_given_fields(familiar):
    """没有给出的字段沿用原图纸；采样参数给出空值表示取消覆盖。"""
    await familiar.create(
        "reviewer", {"title": "审查员", "persona": "严格审查。", "temperature": 0.2, "top_p": 0.9}
    )

    updated = await familiar.update("reviewer", {"summary": "指出问题", "temperature": None})

    expected = AgentProfile(
        agent_id="reviewer",
        title="审查员",
        summary="指出问题",
        persona="严格审查。",
        top_p=0.9,
    )
    assert updated.profile == expected
    assert await familiar.resolve("reviewer") == expected


@pytest.mark.parametrize(
    ("changes", "reason"),
    [({"agent_id": "other"}, "unknown_field"), ({"title": None}, "invalid_value")],
)
@pytest.mark.asyncio
async def test_rejected_update_leaves_the_profile_unchanged(familiar, tmp_path, changes, reason):
    """标识不可改；合并后的图纸不合格时，同一次请求中合格的字段也不生效。"""
    await familiar.create("reviewer", {"title": "审查员"})
    original = (tmp_path / "reviewer.md").read_bytes()

    with pytest.raises(InvalidAgentProfileError) as caught:
        await familiar.update("reviewer", {"summary": "指出问题", **changes})

    assert caught.value.details["reason"] == reason
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == {
        "reviewer.md": original
    }


@pytest.mark.parametrize("agent_id", ["ghost", "Not/An/Id"])
@pytest.mark.asyncio
async def test_missing_profile_can_be_neither_updated_nor_deleted(familiar, tmp_path, agent_id):
    with pytest.raises(ResourceNotFoundError) as caught:
        await familiar.update(agent_id, {"title": "新的"})

    assert caught.value.details == {"resource": "agent_profile", "agent_id": agent_id}
    assert await familiar.delete(agent_id) is False
    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
async def test_damaged_profile_is_not_filled_with_defaults_but_can_be_deleted(familiar, tmp_path):
    path = tmp_path / "reviewer.md"
    path.write_text("---\ntemperature: 冷\n---\n手写的人设\n", encoding="utf-8")
    original = path.read_bytes()

    with pytest.raises(InvalidAgentProfileError):
        await familiar.update("reviewer", {"temperature": 0.3})
    assert path.read_bytes() == original

    assert await familiar.delete("reviewer") is True
    assert not path.exists()


@pytest.mark.parametrize("agent_id", ["default", "omni_doll", "system"])
@pytest.mark.asyncio
async def test_reserved_names_cannot_be_managed(familiar, tmp_path, agent_id):
    """保留的名字以不合格拒绝，不报告成没有这份图纸；手工放入的同名文件不受影响。"""
    path = tmp_path / f"{agent_id}.md"
    for prepare in (lambda: None, lambda: path.write_text("---\n---\n", encoding="utf-8")):
        prepare()
        for operation in (familiar.update(agent_id, {"title": "新的"}), familiar.delete(agent_id)):
            with pytest.raises(InvalidAgentProfileError) as caught:
                await operation
            assert caught.value.details == {"reason": "invalid_agent_id", "agent_id": agent_id}

    assert path.read_text(encoding="utf-8") == "---\n---\n"


@pytest.mark.asyncio
async def test_disabled_profile_stays_manageable_and_runs_again_once_enabled(familiar):
    await familiar.create("reviewer", {"title": "审查员"})

    disabled = await familiar.update("reviewer", {"enabled": False})

    assert await familiar.list() == [disabled]
    with pytest.raises(ProfileResolutionError):
        await familiar.resolve("reviewer")

    enabled = await familiar.update("reviewer", {"enabled": True})
    assert await familiar.resolve("reviewer") == enabled.profile
