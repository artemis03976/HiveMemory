"""历史导入的话题导出：每轮记下列表中的话题，导入结束时补上最后一次看到的进展正文。

被测对象：``record_pool`` 与 ``complete_progress``；试验实例的详情读取是边界外的替身，记下每次读了
哪个话题。
保护的契约：
- 话题换出之后只标为不再驻留，保留最后一次看到的条数；
- 导入结束时对有进展的话题各读一次详情，只保留最后一次在列表中看到的前 N 条，此后写成的不进入导出；
  没有进展时为空列表，拿不到时为 null；
- 上次运行已经补齐、条数没有变化的话题不再读详情；旧版本导出的行没有条数，保持原样；
- 读不到看到的前 N 条时整次导出失败，不把缺失的部分当作没有进展。
"""

from __future__ import annotations

import pytest

from hivememory_lab.eval.history_import import complete_progress, record_pool


def _listed(topic_id: str, count: int | None) -> dict:
    """话题列表返回的一项。"""
    return {
        "topic_id": topic_id,
        "topic_title": f"{topic_id} 的标题",
        "topic_summary": "",
        "block_count": 14,
        "last_update": 1_700_000_000.0,
        "progress_count": count,
        "latest_progress": None if not count else f"第 {count} 条",
    }


def _entry(number: int) -> dict:
    return {"entry_number": number, "text": f"第 {number} 条"}


class _Instance:
    """试验实例的替身：按话题交回预置的详情进展，并记下读过的话题。"""

    def __init__(self, progress: dict[str, list[dict] | None]) -> None:
        self._progress = progress
        self.read: list[str] = []

    def topic_detail(self, topic_id: str) -> dict:
        self.read.append(topic_id)
        return {"topic_id": topic_id, "progress_entries": self._progress[topic_id]}


def test_a_topic_swapped_out_keeps_only_the_entries_last_seen_in_the_pool():
    """最后一次在池中看到 A 时有 3 条进展；A 换出之后写成了第 4 条，导出仍只有前 3 条。"""
    topics: dict[str, dict] = {}
    record_pool(topics, [_listed("A", 3)], after="t1")
    record_pool(topics, [_listed("B", 0), _listed("C", None)], after="t2")
    instance = _Instance({"A": [_entry(n) for n in range(1, 5)]})

    complete_progress(instance, topics)

    assert (topics["A"]["resident"], topics["A"]["last_seen_after"]) == (False, "t1")
    assert [entry["entry_number"] for entry in topics["A"]["progress_record"]] == [1, 2, 3]
    assert (topics["B"]["progress_record"], topics["C"]["progress_record"]) == ([], None)
    assert instance.read == ["A"]


def test_rows_already_complete_or_from_an_old_export_are_not_read_again():
    complete_row = {**_listed("A", 2), "progress_record": [_entry(1), _entry(2)]}
    old_row = {"topic_id": "O", "progress_record": [{"text": "旧版本的一条", "covered_until": 3}]}
    topics = {"A": complete_row, "O": dict(old_row)}
    instance = _Instance({})

    complete_progress(instance, topics)

    assert instance.read == []
    assert topics["O"] == old_row


@pytest.mark.parametrize(
    "entries", [None, [_entry(1), _entry(2)]], ids=["progress-unavailable", "fewer-entries"]
)
def test_an_export_that_cannot_read_the_entries_it_saw_fails(entries):
    topics: dict[str, dict] = {}
    record_pool(topics, [_listed("A", 3)], after="t1")

    with pytest.raises(SystemExit):
        complete_progress(_Instance({"A": entries}), topics)
