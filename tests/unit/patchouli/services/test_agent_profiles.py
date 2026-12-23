"""AgentProfileFamiliar：由提交的字段新建图纸，以及一份图纸能否用于执行的判断。"""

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
