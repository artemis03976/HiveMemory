"""Lab 把样本导入实验目录的真实话题库：中断后从头重交，完成后冻结，重开后按来源话题读回原文，
各实验目录互不串库，读取旧实验不替缺失的库建空库。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hivememory.core.errors import TopicConflictError
from hivememory_lab.replay import sample as sample_module
from hivememory_lab.replay.experiment import Experiment, ExperimentError
from hivememory_lab.replay.topics import import_sample, main, read_turns
from tests.helpers.replay import sample_bytes, sample_topic, sample_turn

pytestmark = [pytest.mark.integration]

# A 两轮、B 一轮，按接收时刻交错为 A、B、A。
INTERLEAVED = sample_bytes(
    sample_topic("A", sample_turn("a1", 0.0, "第一个问题"), sample_turn("a2", 3600.0)),
    sample_topic("B", sample_turn("b1", 300.0)),
    sample_topic("E"),
)


class _InterruptedError(Exception):
    """模拟导入在收到若干回执之后退出。"""


def _placements(rows: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    """每个回执的来源话题、交互、实际话题、位置、接收时刻与是否新增。"""
    return [
        (
            row["source_topic_id"],
            row["interaction_id"],
            row["topic_id"],
            row["position"],
            row["received_at"],
            row["appended"],
        )
        for row in rows
        if "position" in row
    ]


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "topics.jsonl"
    path.write_bytes(INTERLEAVED)
    return path


async def _import(root: Path, source: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    await import_sample(root, source, emit=rows.append)
    return rows


async def _interrupted_import(root: Path, source: Path, after: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def emit(row: dict[str, Any]) -> None:
        rows.append(row)
        if len(_placements(rows)) == after:
            raise _InterruptedError

    with pytest.raises(_InterruptedError):
        await import_sample(root, source, emit=emit)
    return rows


async def _read(root: Path, topic: str, first: int = 1, last: int | None = None) -> list[dict]:
    rows: list[dict[str, Any]] = []
    await read_turns(root, topic, first, last, emit=rows.append)
    return rows


@pytest.mark.asyncio
async def test_an_interrupted_import_is_redelivered_from_the_start(tmp_path, source):
    """第二轮之后中断，清单没有完成；从头重交，前两轮沿用首次回执的话题、位置与接收时刻，最后一轮
    落在 A 的第 2 位，完成后清单记下对应与最大接收时刻。"""
    root = tmp_path / "demo"

    first = _placements(await _interrupted_import(root, source, after=2))
    assert Experiment(root).read_manifest().imported is None
    again = await _import(root, source)

    topic_a, topic_b = first[0][2], first[1][2]
    assert first == [
        ("A", "a1", topic_a, 1, 0.0, True),
        ("B", "b1", topic_b, 1, 300.0, True),
    ]
    assert _placements(again) == [
        ("A", "a1", topic_a, 1, 0.0, False),
        ("B", "b1", topic_b, 1, 300.0, False),
        ("A", "a2", topic_a, 2, 3600.0, True),
    ]
    assert again[0] == {
        "source": "topics.jsonl",
        "topics": 2,
        "turns": 3,
        "skipped_empty_topics": 1,
        "skipped_incomplete_topics": 0,
    }
    imported = Experiment(root).read_manifest().imported
    assert imported is not None
    assert (imported.topic_ids, imported.latest_received_at) == (
        {"A": topic_a, "B": topic_b},
        3600.0,
    )


@pytest.mark.asyncio
async def test_after_completion_turns_read_back_by_source_topic_and_the_input_is_frozen(
    tmp_path, source
):
    """导入完成后另开实例，按来源话题读回整轮；同一份输入不能再导入。"""
    root = tmp_path / "demo"
    await _import(root, source)

    whole = await _read(root, "A")
    second = await _read(root, "A", first=2, last=2)
    with pytest.raises(ExperimentError, match="import already completed"):
        await _import(root, source)

    topic_a = Experiment(root).read_manifest().imported_topics().topic_ids["A"]
    assert [(row["topic_id"], row["position"]) for row in whole] == [(topic_a, 1), (topic_a, 2)]
    assert [row["interaction"]["interaction_id"] for row in whole] == ["a1", "a2"]
    assert whole[0]["interaction"]["turn_events"][0]["content"] == "第一个问题"
    assert second == whole[1:]


@pytest.mark.asyncio
async def test_resuming_with_another_source_or_into_a_used_directory_is_refused(tmp_path, source):
    """续导只接受同一份来源；首次导入只用空目录。两种拒绝都发生在交付之前。"""
    root = tmp_path / "demo"
    await _interrupted_import(root, source, after=1)
    other = tmp_path / "other.jsonl"
    other.write_bytes(sample_bytes(sample_topic("A", sample_turn("a1", 0.0))))
    used = tmp_path / "used"
    (used / "topics").mkdir(parents=True)

    with pytest.raises(ExperimentError, match="source differs"):
        await _import(root, other)
    with pytest.raises(ExperimentError, match="not an empty directory"):
        await _import(used, source)

    assert list(used.iterdir()) == [used / "topics"]


@pytest.mark.asyncio
async def test_an_invalid_sample_registers_no_import(tmp_path):
    root = tmp_path / "demo"
    broken = tmp_path / "broken.jsonl"
    broken.write_bytes(sample_bytes(sample_topic("A", {"turn_id": "a1"})))

    with pytest.raises(sample_module.SampleError, match="topic=A position=1"):
        await _import(root, broken)

    assert not root.exists()


@pytest.mark.asyncio
async def test_a_turn_already_written_with_other_content_stops_the_import(
    tmp_path, source, monkeypatch
):
    """中断之后转换的写法变了：话题库以内容冲突拒绝已经写成的一轮，导入停在这里，清单仍未完成。"""
    root = tmp_path / "demo"
    await _interrupted_import(root, source, after=1)
    monkeypatch.setattr(sample_module, "REPLAY_MARKER", "replay-v2")

    with pytest.raises(TopicConflictError):
        await _import(root, source)

    assert Experiment(root).read_manifest().imported is None


@pytest.mark.asyncio
async def test_two_experiment_directories_keep_their_own_owner_and_library(tmp_path, source):
    """同一份样本导入两个目录：归属与实际话题各不相同，各自的话题目录只有自己的话题。"""
    roots = [tmp_path / "first", tmp_path / "second"]
    for root in roots:
        await _import(root, source)

    manifests = [Experiment(root).read_manifest() for root in roots]
    topic_files = [{path.stem for path in (root / "topics").glob("*.jsonl")} for root in roots]
    assert manifests[0].owner != manifests[1].owner
    for manifest, files in zip(manifests, topic_files, strict=True):
        assert set(manifest.imported_topics().topic_ids.values()) == files
    assert not topic_files[0] & topic_files[1]
    assert [row["interaction"]["interaction_id"] for row in await _read(roots[1], "B")] == ["b1"]


@pytest.mark.asyncio
async def test_reading_needs_a_complete_manifest_and_its_topic_library(tmp_path, source):
    """导入未完成、来源话题不在清单里或话题目录缺失时分别报告；缺失的话题目录不会被建出来。"""
    unfinished = tmp_path / "unfinished"
    await _interrupted_import(unfinished, source, after=1)
    root = tmp_path / "demo"
    await _import(root, source)
    (root / "topics").rename(tmp_path / "moved")

    with pytest.raises(ExperimentError, match="import has not completed"):
        await _read(unfinished, "A")
    with pytest.raises(ExperimentError, match="source topic not in manifest: E"):
        await _read(root, "E")
    with pytest.raises(ExperimentError, match="topic library missing"):
        await _read(root, "A")

    assert not (root / "topics").exists()


def test_the_command_line_prints_one_json_object_per_line_and_fails_with_a_reason(
    tmp_path, source, capsys
):
    """成功时 stdout 每行一个 JSON 对象；失败时 stderr 写原因，以非零状态退出。"""
    root = tmp_path / "demo"
    main(["import", "--dir", str(root), "--source", str(source)])
    imported = capsys.readouterr().out.splitlines()
    main(["read", "--dir", str(root), "--topic", "B"])
    read = capsys.readouterr().out.splitlines()
    with pytest.raises(SystemExit) as refused:
        main(["read", "--dir", str(root), "--topic", "A", "--last", "3"])

    assert [json.loads(line).get("appended") for line in imported] == [None, True, True, True, None]
    assert json.loads(imported[-1])["imported"] is True
    assert [json.loads(line)["interaction"]["interaction_id"] for line in read] == ["b1"]
    assert refused.value.code == 1
    assert capsys.readouterr().err.startswith("workspace.resource.not_found ")
