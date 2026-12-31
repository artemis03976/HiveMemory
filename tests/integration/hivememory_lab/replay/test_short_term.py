"""Lab 在实验目录的话题库上自己观测、请求真实感知的划分：三个观测时刻只有越过停顿阈值时 A 的第 3 轮
才单独结束；重复预览结果不变、实验目录不变；停用、缺失与读取失败各有各的结果。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from hivememory.config.app import load_default_config
from hivememory.config.patchouli import PerceptionConfig
from hivememory.core.errors import StorageReadError
from hivememory_lab.replay.experiment import Experiment
from hivememory_lab.replay.short_term import main, preview
from hivememory_lab.replay.topics import import_sample
from tests.helpers.replay import sample_bytes, sample_topic, sample_turn

pytestmark = [pytest.mark.integration]

# A 三轮在第 0、300、3,600 秒收到，B 一轮在第 300 秒收到；各轮积量都远低于阈值。
SAMPLE = sample_bytes(
    sample_topic("A", sample_turn("a1", 0.0), sample_turn("a2", 300.0), sample_turn("a3", 3600.0)),
    sample_topic("B", sample_turn("b1", 300.0)),
)
PERCEPTION = PerceptionConfig(
    progress_record_after_seconds=1800, progress_record_after_tokens=32768
)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """导入完成的实验目录；导入在自己的事件循环里跑完，异步与同步的用例都能使用。"""
    source = tmp_path / "topics.jsonl"
    source.write_bytes(SAMPLE)
    root = tmp_path / "demo"
    asyncio.run(import_sample(root, source, emit=lambda row: None))
    return root


async def _preview(root: Path, at: float | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    await preview(root, perception=PERCEPTION, at=at, emit=rows.append)
    return rows


def _topic_file(root: Path, source_topic_id: str) -> Path:
    topic_id = Experiment(root).read_manifest().imported_topics().topic_ids[source_topic_id]
    return root / "topics" / f"{topic_id}.jsonl"


def _split(row: dict[str, Any]) -> tuple[Any, ...]:
    """一题的补读区间、结束的各段（首末与原因）与残余的首末。"""
    pending = row["pending"]
    return (
        (row["read"]["first"], row["read"]["last"]),
        [(span["first"], span["last"], span["reason"]) for span in row["ranges"]],
        None if pending is None else (pending["first"], pending["last"]),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("at", "observed_at", "a_ranges", "a_pending"),
    [
        (None, 3600.0, [(1, 2, "idle_timeout")], (3, 3)),
        (5400.0, 5400.0, [(1, 2, "idle_timeout")], (3, 3)),
        (5401.0, 5401.0, [(1, 2, "idle_timeout"), (3, 3, "idle_timeout")], None),
    ],
    ids=["default-3600", "5400", "5401"],
)
async def test_a_third_turn_ends_on_its_own_only_after_the_pause(
    root, at, observed_at, a_ranges, a_pending
):
    """空进展库从第 1 轮补读到末位。A 的末位始终是 3：第 2、3 轮相隔 3,300 秒，1～2 总是结束；第 3 轮
    要到观测时刻与它相隔超过 1,800 秒才结束。B 的唯一一轮在三个时刻都已停顿。"""
    header, a, b = await _preview(root, at)

    topic_ids = Experiment(root).read_manifest().imported_topics().topic_ids
    assert header == {
        "observed_at": observed_at,
        "after_seconds": 1800,
        "after_tokens": 32768,
        "positions": {topic_ids["A"]: 3, topic_ids["B"]: 1},
    }
    assert (a["source_topic_id"], a["status"], a["end"]) == ("A", "planned", 3)
    assert _split(a) == ((1, 3), a_ranges, a_pending)
    assert (b["source_topic_id"], b["status"]) == ("B", "planned")
    assert _split(b) == ((1, 1), [(1, 1, "idle_timeout")], None)


@pytest.mark.asyncio
async def test_previewing_again_gives_the_same_result_and_leaves_the_experiment_unchanged(root):
    """预览用的进展库随预览删除：再次预览仍从第 1 轮补读，实验目录里没有多出运行或进展库。"""
    before = {path.relative_to(root): path.read_bytes() for path in root.rglob("*.jsonl")}
    names = sorted(path.relative_to(root) for path in root.rglob("*"))

    first = await _preview(root, 5401.0)
    again = await _preview(root, 5401.0)

    assert again == first
    assert sorted(path.relative_to(root) for path in root.rglob("*")) == names
    assert {path.relative_to(root): path.read_bytes() for path in root.rglob("*.jsonl")} == before


@pytest.mark.asyncio
async def test_a_disabled_topic_is_reported_and_the_others_are_still_planned(root):
    """B 的文件变短，话题库开馆时停用它：末位表里 B 为空，A 照常划分。"""
    b_file = _topic_file(root, "B")
    b_file.write_bytes(b_file.read_bytes().splitlines(keepends=True)[0])

    header, a, b = await _preview(root, 5401.0)

    assert None in header["positions"].values()
    assert (a["status"], b["status"], b["end"]) == ("planned", "disabled", None)


@pytest.mark.asyncio
async def test_a_topic_missing_from_the_positions_is_reported_as_a_difference(root):
    """移除 B 的文件与索引，话题库从余下的原文重建，末位表里没有 B。"""
    _topic_file(root, "B").unlink()
    (root / "topics" / "index.db").unlink()

    header, a, b = await _preview(root, 5401.0)

    assert len(header["positions"]) == 1
    assert (a["status"], b["status"]) == ("planned", "missing")


@pytest.mark.asyncio
async def test_a_read_failure_fails_the_whole_preview(root):
    """A 第一轮的标识被改写而长度不变，开馆时发现不了；规划读到这一轮时报告存储故障，不交出部分结果。"""
    a_file = _topic_file(root, "A")
    a_file.write_bytes(a_file.read_bytes().replace(b'"a1"', b'"z1"'))
    rows: list[dict[str, Any]] = []

    with pytest.raises(StorageReadError):
        await preview(root, perception=PERCEPTION, at=5401.0, emit=rows.append)

    assert rows == []


def test_the_command_takes_its_thresholds_from_the_production_configuration(root, capsys):
    """不给阈值时取生产配置的感知段；给出不合格的对照值时按同样的规则拒绝。"""
    main(["plan", "--dir", str(root), "--at", "5401"])
    header = json.loads(capsys.readouterr().out.splitlines()[0])
    with pytest.raises(SystemExit) as refused:
        main(["plan", "--dir", str(root), "--after-tokens", "0"])

    production = load_default_config().patchouli.perception
    assert (header["after_seconds"], header["after_tokens"]) == (
        production.progress_record_after_seconds,
        production.progress_record_after_tokens,
    )
    assert refused.value.code == 1
    assert "progress_record_after_tokens" in capsys.readouterr().err
