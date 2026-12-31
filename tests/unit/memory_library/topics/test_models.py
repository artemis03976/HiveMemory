"""TimelineObservation：两次观测按题比较末位，交出各话题新增的区间；不可比较的两次观测被拒绝。"""

from __future__ import annotations

import pytest

from hivememory.core.errors import WorkspaceMismatchError
from hivememory.memory_library.topics.models import TimelineObservation
from tests.helpers.workspace import make_workspace_identity

HERE = make_workspace_identity()
ELSEWHERE = make_workspace_identity(workspace_id="other_workspace")


def _seen(positions: dict[str, int | None], at: float = 0.0) -> TimelineObservation:
    return TimelineObservation(HERE, at, positions)


def test_each_topic_delivers_the_turns_after_its_previous_end():
    """增长的话题交出旧末位之后到新末位（都包含），上次没有的话题从第 1 轮起，没有增长的不交出。"""
    current = _seen({"a": 13, "b": 4, "c": 2, "d": 7})

    assert current.diff(_seen({"a": 10, "b": 3, "d": 7})) == {
        "a": (11, 13),
        "b": (4, 4),
        "c": (1, 2),
    }
    assert current.diff(current) == {}


def test_an_empty_previous_table_makes_every_turn_new():
    """上次观测到的是空表时，这次的原文全部新增。"""
    assert _seen({"a": 3, "b": 1}).diff(_seen({})) == {"a": (1, 3), "b": (1, 1)}


def test_a_disabled_topic_delivers_no_turns():
    """这次停用的话题不交出区间，不论上次是否可读；其他话题照常比较。"""
    current = _seen({"a": None, "b": None, "c": 5})

    assert current.diff(_seen({"a": 4, "b": None, "c": 2})) == {"c": (3, 5)}


@pytest.mark.parametrize(
    "previous",
    [{"a": 3, "gone": 1}, {"a": 4}, {"a": None}],
    ids=["topic-missing", "end-moved-back", "disabled-then-readable"],
)
def test_incompatible_observations_are_refused(previous):
    """已知话题缺失、末位倒退或停用后又可读时，两次观测不来自同一次开馆，不能当作没有增长。"""
    with pytest.raises(ValueError):
        _seen({"a": 3}).diff(_seen(previous))


def test_observations_of_another_workspace_are_refused():
    with pytest.raises(WorkspaceMismatchError):
        _seen({"a": 3}).diff(TimelineObservation(ELSEWHERE, 0.0, {"a": 1}))
