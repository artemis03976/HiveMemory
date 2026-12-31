"""预览的报告：每个来源话题按末位表与划分得到的状态、补读的首末轮与未写积量，以及观测时刻的选择。"""

from __future__ import annotations

import pytest

from hivememory.engines.perception import PendingProgress, ProgressPlan, ProgressRange
from hivememory.memory_library.topics.models import TimelineObservation
from hivememory_lab.replay.experiment import ExperimentError, ImportedTopics
from hivememory_lab.replay.short_term import observation_time, plan_rows
from tests.helpers.workspace import make_workspace_identity

OBSERVATION = TimelineObservation(
    make_workspace_identity(), 5401.0, {"tA": 3, "tB": None, "tC": 4, "tE": 7}
)


def test_each_source_topic_gets_one_row_in_manifest_order():
    """有划分的列出段与残余；在末位表里却没有划分的标明本次无结果；末位为空的是停用；清单里有、
    末位表里没有的是缺失。末位表里多出的话题不属于清单，不列出。"""
    plans = {
        "tA": ProgressPlan(
            (ProgressRange(1, 2, 70, "idle_timeout"),), PendingProgress(3, 3, 3600.0, 30)
        )
    }
    topic_ids = {"D": "tD", "A": "tA", "B": "tB", "C": "tC"}

    rows = plan_rows(topic_ids, OBSERVATION, plans)

    assert rows == [
        {"source_topic_id": "D", "topic_id": "tD", "status": "missing", "end": None},
        {
            "source_topic_id": "A",
            "topic_id": "tA",
            "status": "planned",
            "end": 3,
            "read": {"first": 1, "last": 3},
            "ranges": [{"first": 1, "last": 2, "amount": 70, "reason": "idle_timeout"}],
            "pending": {"first": 3, "last": 3, "amount": 30, "last_received_at": 3600.0},
            "unwritten_amount": 100,
        },
        {"source_topic_id": "B", "topic_id": "tB", "status": "disabled", "end": None},
        {"source_topic_id": "C", "topic_id": "tC", "status": "no_result", "end": 4},
    ]


@pytest.mark.parametrize(
    ("plan", "read", "unwritten"),
    [
        (ProgressPlan((), PendingProgress(5, 7, 3600.0, 40)), {"first": 5, "last": 7}, 40),
        (
            ProgressPlan(
                (
                    ProgressRange(5, 5, 40000, "volume_threshold"),
                    ProgressRange(6, 7, 20, "idle_timeout"),
                )
            ),
            {"first": 5, "last": 7},
            40020,
        ),
    ],
    ids=["only-pending", "only-ranges"],
)
def test_the_read_span_and_unwritten_amount_cover_both_ranges_and_pending(plan, read, unwritten):
    [row] = plan_rows({"E": "tE"}, OBSERVATION, {"tE": plan})

    assert (row["read"], row["unwritten_amount"]) == (read, unwritten)


IMPORTED = ImportedTopics(topic_ids={"A": "tA"}, latest_received_at=3600.0)


@pytest.mark.parametrize(("at", "expected"), [(None, 3600.0), (3600.0, 3600.0), (5401.0, 5401.0)])
def test_the_observation_defaults_to_the_last_received_turn_and_may_be_later(at, expected):
    assert observation_time(IMPORTED, at) == expected


def test_an_observation_before_the_last_received_turn_is_refused():
    with pytest.raises(ExperimentError, match="before the last received turn"):
        observation_time(IMPORTED, 3599.0)
