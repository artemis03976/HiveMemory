"""MetadataChanges：只表达本次要替换的字段，不合规的请求在构造时就失败；取值约束与记忆的生命周期状态相同。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import pytest
from pydantic import ValidationError

from hivememory.core.models import (
    MemoryAccessPolicy,
    MemoryLifecycleState,
    MemoryVisibility,
    VerificationStatus,
)
from hivememory.memory_library.mid_term.models import MetadataChanges
from tests.helpers.memory import make_memory_metadata

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
EARLIER = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"access_count": 1, "version": 2},
        {"access_count": 1, "meta.lifecycle.access_count": 1},
        {"access_count": 4, "confidence_score": 1.5},
        {"last_accessed_at": datetime(2026, 12, 1)},
        {"access_policy": {"visibility": "PRIVATE"}},
    ],
    ids=[
        "empty",
        "unknown-beside-valid",
        "dotted-path-beside-valid",
        "valid-beside-out-of-range",
        "naive-time",
        "policy-without-target",
    ],
)
def test_a_request_that_cannot_apply_fails_on_construction(fields):
    with pytest.raises(ValidationError):
        MetadataChanges.model_validate(fields)


@pytest.mark.parametrize(
    "name",
    [
        "access_policy",
        "access_count",
        "event_vitality_boost",
        "vitality_score",
        "confidence_score",
        "verification_status",
        "decay_anchor_at",
    ],
)
def test_only_the_last_access_time_can_be_cleared(name):
    with pytest.raises(ValidationError, match="cannot be cleared"):
        MetadataChanges.model_validate({name: None})

    assert MetadataChanges(last_accessed_at=None).last_accessed_at is None


@pytest.mark.parametrize(
    ("field", "valid", "invalid"),
    [
        ("access_count", 0, -1),
        ("event_vitality_boost", -100.0, -100.1),
        ("event_vitality_boost", 100.0, 100.1),
        ("vitality_score", 0.0, -0.1),
        ("vitality_score", 100.0, 100.1),
        ("confidence_score", 0.0, -0.01),
        ("confidence_score", 1.0, 1.01),
        ("last_accessed_at", NOW, datetime(2026, 12, 1, 12, 0)),
        ("decay_anchor_at", NOW, datetime(2026, 12, 1, 12, 0)),
    ],
)
def test_changes_and_the_lifecycle_state_share_each_constraint(field, valid, invalid):
    """同一个边界值两种模型都接受，越界值与无时区的时间两种模型都拒绝。"""
    lifecycle = MemoryLifecycleState(**{"decay_anchor_at": NOW, field: valid})
    changes = MetadataChanges(**{field: valid})
    assert getattr(lifecycle, field) == getattr(changes, field) == valid

    with pytest.raises(ValidationError):
        MemoryLifecycleState(**{"decay_anchor_at": NOW, field: invalid})
    with pytest.raises(ValidationError):
        MetadataChanges(**{field: invalid})


@pytest.mark.parametrize("field", ["last_accessed_at", "decay_anchor_at"])
def test_times_with_an_offset_are_kept_in_utc_by_both_models(field):
    local = datetime(2026, 12, 1, 20, 0, tzinfo=timezone(timedelta(hours=8)))

    values = [
        getattr(MemoryLifecycleState(**{"decay_anchor_at": NOW, field: local}), field),
        getattr(MetadataChanges(**{field: local}), field),
    ]

    assert values == [NOW, NOW]
    assert {value.utcoffset() for value in values} == {timedelta(0)}


def _meta() -> Any:
    return make_memory_metadata(
        source_agent_id="writer",
        user_id="test_user",
        access_count=2,
        last_accessed_at=EARLIER,
        event_vitality_boost=5.0,
        vitality_score=80.0,
        confidence_score=0.6,
        decay_anchor_at=EARLIER,
    )


def test_applying_replaces_only_the_given_fields():
    """省略的字段保持原值，清空与零值都按给出的值写入。"""
    meta = _meta()
    before = meta.model_copy(deep=True)

    MetadataChanges(
        access_count=3,
        last_accessed_at=None,
        event_vitality_boost=0,
        verification_status=VerificationStatus.VERIFIED,
    ).apply_to(meta)

    assert meta.lifecycle.model_dump() == {
        **before.lifecycle.model_dump(),
        "access_count": 3,
        "last_accessed_at": None,
        "event_vitality_boost": 0.0,
        "verification_status": VerificationStatus.VERIFIED,
    }
    assert meta.model_dump(exclude={"lifecycle"}) == before.model_dump(exclude={"lifecycle"})


def test_an_applied_policy_is_separate_from_the_one_in_the_request():
    policy = MemoryAccessPolicy(visibility=MemoryVisibility.PRIVATE, target_agent_id="reader")
    meta = _meta()

    MetadataChanges(access_policy=policy).apply_to(meta)
    policy.target_agent_id = "outsider"

    assert meta.access_policy.target_agent_id == "reader"
