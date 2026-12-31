"""Lab 在实验目录的话题库上自己观测、请求真实感知的划分，逐项请求真实的单条写作并按编号回查。

预览：三个观测时刻只有越过停顿阈值时 A 的第 3 轮才单独结束；重复预览结果不变、实验目录不变；停用、
缺失与读取失败各有各的结果。写作：一项失败只停下它的话题，重开从已写的末轮之后接续，停止线在每项
之前判断；运行条件改变时拒绝混写；关掉模型与感知、没有话题目录也能读回两次运行的正文，带原文时
核对两端。与周期加工相比，同一份原文、时刻与生成条件下按题得到相同的模型消息、参数、正文与来源。
模型服务换成按材料作答的替身，其余组件都是生产实现。
"""

from __future__ import annotations

import asyncio
import json
import re
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.components.scheduler.async_scheduler import AsyncMaintenanceScheduler
from hivememory.config.app import load_default_config
from hivememory.config.patchouli import PerceptionConfig
from hivememory.config.runtime import MaintenanceTasksConfig
from hivememory.core.errors import StorageReadError, TopicConflictError
from hivememory.core.models.model_definition import ModelSelection
from hivememory.infrastructure import llm as llm_module
from hivememory.infrastructure.llm.base import LLMCompletion, LLMRequestParams, LLMUsage
from hivememory.memory_library.short_term.store import ShortTermMemoryStore
from hivememory.memory_library.topics.models import TopicInteraction
from hivememory.patchouli import runtime as runtime_module
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes as R
from hivememory.patchouli.services.perception import PerceptionFamiliar
from hivememory.patchouli.system import PatchouliSystem
from hivememory_lab import models as lab_models
from hivememory_lab.common import read_jsonl
from hivememory_lab.replay.experiment import Experiment, ExperimentError
from hivememory_lab.replay.short_term import (
    Run,
    RunRecord,
    main,
    preview,
    preview_run,
    show_entries,
    write_run,
)
from hivememory_lab.replay.topics import import_sample
from tests.helpers.llm import CallbackLLMService
from tests.helpers.replay import sample_bytes, sample_topic, sample_turn
from tests.helpers.topics import make_interaction

pytestmark = [pytest.mark.integration]

# A 三轮在第 0、300、3,600 秒收到，B 一轮在第 300 秒收到；各轮积量都远低于阈值。用户消息写明话题与
# 轮次，模型的替身据此认出材料。
SAMPLE = sample_bytes(
    sample_topic(
        "A",
        sample_turn("a1", 0.0, "A1 的问题"),
        sample_turn("a2", 300.0, "A2 的问题"),
        sample_turn("a3", 3600.0, "A3 的问题"),
    ),
    sample_topic("B", sample_turn("b1", 300.0, "B1 的问题")),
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


# ---- 写作、续跑与回查 ----

# 第 5,401 秒观测，A 结束 1～2 与 3 两段，B 结束第 1 轮；写作取注册表 ID 为 writer 的模型。
BASELINE: dict[str, Any] = {
    "model": "writer",
    "at": 5401.0,
    "after_seconds": 1800,
    "after_tokens": 32768,
}


def _resolve(selection: ModelSelection) -> LLMRequestParams:
    """注册表的替身：带上凭据与地址，运行记录里不应出现它们。"""
    return LLMRequestParams(
        model=f"provider/{selection.model_id}",
        api_key="secret-key",
        api_base="https://provider.invalid",
        temperature=selection.temperature,
        max_tokens=selection.max_tokens,
    )


class _Writer:
    """模型服务的替身：按材料中的轮号回复“第 m～n 轮的进展”，每次报告 7 个 token。

    材料含有 ``blank_once`` 中的文字时，第一次回复空白正文。
    """

    def __init__(self, *blank_once: str) -> None:
        self._blank = list(blank_once)
        self.service = CallbackLLMService(complete=self._complete)

    @property
    def calls(self):
        return self.service.calls

    async def _complete(self, messages, params) -> LLMCompletion:
        prompt = messages[-1]["content"]
        turns = re.findall(r"^\[Turn (\d+)\]$", prompt, re.MULTILINE)
        blank = next((key for key in self._blank if key in prompt), None)
        if blank is not None:
            self._blank.remove(blank)
            text = '{"entry": "  "}'
        else:
            text = json.dumps({"entry": f"第 {turns[0]}～{turns[-1]} 轮的进展"}, ensure_ascii=False)
        return LLMCompletion(
            text=text,
            finish_reason="stop",
            assistant_message={"role": "assistant", "content": text},
            usage=LLMUsage(total_tokens=7, prompt_tokens=5),
        )


async def _write(
    root: Path, run: str, writer: _Writer, *, stop_tokens: int = 100_000, resolve=_resolve, **given
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    await write_run(
        root,
        run,
        stop_tokens=stop_tokens,
        llm=writer.service,
        resolve=resolve,
        emit=rows.append,
        **given,
    )
    return rows


def _attempts(rows: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    """每次尝试的来源话题、范围、结局与报告的 token。"""
    return [
        (r["source_topic_id"], r["first_position"], r["last_position"], r["outcome"])
        + (r["total_tokens"],)
        for r in rows
        if "outcome" in r
    ]


def _statuses(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """各来源话题这次的状态与结束的各段（首末）。"""
    return {
        r["source_topic_id"]: (r["status"], [(s["first"], s["last"]) for s in r.get("ranges", [])])
        for r in rows
        if "status" in r
    }


async def _show(root: Path, run: str, topic: str, **options) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    await show_entries(root, run, topic, emit=rows.append, **options)
    return rows


@pytest.fixture
def baseline(root: Path) -> _Writer:
    """在第 5,401 秒写一次：A 的第二项（第 3 轮）首次得到空白正文，A 写到 2，B 写到 1。"""
    writer = _Writer("A3 的问题")
    asyncio.run(_write(root, "baseline", writer, **BASELINE))
    return writer


@pytest.mark.asyncio
async def test_a_failed_item_stops_its_topic_and_every_attempt_is_recorded(root):
    """按清单顺序先写 A 再写 B。A 的第二项失败只停下 A，B 照常写；三次尝试都记下范围、结局与用量，
    运行记录写下条件与解析出的非敏感参数，不含凭据与地址。"""
    rows = await _write(root, "baseline", _Writer("A3 的问题"), **BASELINE)

    run = Run(Experiment(root), "baseline")
    expected = [
        ("A", 1, 2, "written", 7),
        ("A", 3, 3, "JSONParseError", 7),
        ("B", 1, 1, "written", 7),
    ]
    assert _attempts(rows) == expected
    assert _attempts(read_jsonl(run.usage_path)) == expected
    assert [r["entry"]["last_position"] for r in rows if r.get("entry")] == [2, 1]
    assert rows[-1] == {"spent_tokens": 21, "stop_tokens": 100_000, "stopped_at_line": False}
    record = RunRecord.model_validate_json(run.record_path.read_bytes())
    assert (record.observed_at, record.after_seconds, record.after_tokens) == (5401.0, 1800, 32768)
    assert (record.model.model_id, record.resolved["model"], record.language) == (
        "writer",
        "provider/writer",
        "zh",
    )
    assert set(record.resolved) == {
        "model",
        "temperature",
        "top_p",
        "max_tokens",
        "reasoning_effort",
        "stop",
    }
    assert b"secret-key" not in run.record_path.read_bytes()
    assert b"provider.invalid" not in run.record_path.read_bytes()


@pytest.mark.asyncio
async def test_a_failed_item_leaves_the_rest_of_its_topic_unattempted(root):
    """A 的第一项失败：第 3 轮要接在 1～2 的进展之后，这次不再尝试；B 照常写成。"""
    rows = await _write(root, "first-fails", _Writer("A1 的问题"), **BASELINE)

    assert _attempts(rows) == [("A", 1, 2, "JSONParseError", 7), ("B", 1, 1, "written", 7)]


@pytest.mark.asyncio
async def test_reopening_continues_after_what_each_topic_has_written(root, baseline):
    """重开后的预览沿用记录的时刻与阈值、不调用模型：A 只补读第 3 轮，B 没有原文要读。再写只补上 A
    的第 3 轮，第三次没有可写的项。"""
    calls = len(baseline.calls)
    plan: list[dict[str, Any]] = []
    await preview_run(root, "baseline", emit=plan.append)
    again = await _write(root, "baseline", baseline)
    third = await _write(root, "baseline", baseline)

    assert len(baseline.calls) == calls + 1
    assert plan[0]["observed_at"] == 5401.0
    assert _statuses(plan) == {"A": ("planned", [(3, 3)]), "B": ("no_result", [])}
    assert next(r for r in plan if r.get("source_topic_id") == "A")["read"] == {
        "first": 3,
        "last": 3,
    }
    assert _attempts(again) == [("A", 3, 3, "written", 7)]
    assert _attempts(third) == []
    assert _statuses(third) == {"A": ("no_result", []), "B": ("no_result", [])}


@pytest.mark.asyncio
async def test_the_stop_line_is_checked_before_each_item(root, baseline):
    """已报告 21 个 token：以 21 为停止线重开没有新调用；提高到 28 后只补写 A 的第 3 轮。"""
    calls = len(baseline.calls)

    held = await _write(root, "baseline", baseline, stop_tokens=21)
    raised = await _write(root, "baseline", baseline, stop_tokens=28)

    assert (_attempts(held), held[-1]["stopped_at_line"]) == ([], True)
    assert _attempts(raised) == [("A", 3, 3, "written", 7)]
    assert raised[-1] == {"spent_tokens": 28, "stop_tokens": 28, "stopped_at_line": False}
    assert len(baseline.calls) == calls + 1
    [second] = await _show(root, "baseline", "A", entry=2)
    assert (second["first_position"], second["last_position"]) == (3, 3)


def _hotter(selection: ModelSelection) -> LLMRequestParams:
    return _resolve(selection).model_copy(update={"temperature": 0.9})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("given", "resolve", "reason"),
    [
        ({"at": 6000.0}, _resolve, "at=6000.0 differs"),
        ({"model": "other"}, _resolve, "model=other differs"),
        ({}, _hotter, "now resolves to other parameters"),
    ],
    ids=["observation", "model", "resolved-parameters"],
)
async def test_a_run_refuses_to_continue_under_other_conditions(
    root, baseline, given, resolve, reason
):
    """观测时刻、模型或同一模型解析出的生成参数与记录不同时，不开始任何一项，另开运行。"""
    calls = len(baseline.calls)

    with pytest.raises(ExperimentError, match=reason):
        await _write(root, "baseline", baseline, resolve=resolve, **given)

    assert len(baseline.calls) == calls
    assert len(read_jsonl(Run(Experiment(root), "baseline").usage_path)) == 3


@pytest.mark.asyncio
async def test_a_new_run_starts_from_an_empty_progress_library(root):
    run = Run(Experiment(root), "stray")
    run.dir.mkdir(parents=True)
    run.progress_db.write_bytes(b"")

    with pytest.raises(ExperimentError, match="has a progress library but no run record"):
        await _write(root, "stray", _Writer(), **BASELINE)


def _append_entry(root: Path, run: str, topic: str, position: int, interaction_id: str) -> None:
    """不经写作，直接在运行的进展库里接上一条覆盖第 ``position`` 轮的进展。"""
    manifest = Experiment(root).read_manifest()
    topic_id = manifest.imported_topics().topic_ids[topic]
    store = ShortTermMemoryStore(Run(Experiment(root), run).progress_db)
    store.open()
    try:
        row = TopicInteraction(
            topic_id=topic_id,
            position=position,
            received_at=0.0,
            interaction=make_interaction(interaction_id),
        )
        store.append_entry(manifest.owner, topic_id, (row,), text="另行写下的进展")
    finally:
        store.close()


@pytest.mark.asyncio
async def test_progress_past_the_end_of_a_timeline_fails_the_whole_plan(root, baseline):
    """B 的进展写到了时间线之外：整个 Workspace 的规划报错，预览与写作都不开始任何一项。"""
    _append_entry(root, "baseline", "B", 2, "b2")
    calls = len(baseline.calls)

    with pytest.raises(TopicConflictError) as planned:
        await preview_run(root, "baseline", emit=lambda row: None)
    with pytest.raises(TopicConflictError):
        await _write(root, "baseline", baseline)

    assert planned.value.details["reason"] == "progress_timeline_mismatch"
    assert len(baseline.calls) == calls


@pytest.mark.asyncio
async def test_two_runs_read_back_without_models_or_the_topic_library(root, tmp_path, baseline):
    """换模型另开一次运行，从空库写成。话题目录移走之后，两次运行都能按编号读回各自的正文；放回之后
    带原文读回 A 的第 2 条，正是第 3 轮。编号没有命中时没有结果，运行不存在时报告缺库。"""
    candidate = _Writer()
    await _write(root, "candidate", candidate, **{**BASELINE, "model": "other"})
    (root / "topics").rename(tmp_path / "moved")

    texts = {
        run: [e["text"] for e in await _show(root, run, "A")] for run in ("baseline", "candidate")
    }
    with pytest.raises(ExperimentError, match="topic library missing"):
        await _show(root, "candidate", "A", entry=2, with_source=True)
    (tmp_path / "moved").rename(root / "topics")
    [second] = await _show(root, "candidate", "A", entry=2, with_source=True)

    assert texts == {
        "baseline": ["第 1～2 轮的进展"],
        "candidate": ["第 1～2 轮的进展", "第 3～3 轮的进展"],
    }
    assert {call.params.model for call in candidate.calls} == {"provider/other"}
    assert (second["entry_number"], second["first_position"], second["last_position"]) == (2, 3, 3)
    assert [row["interaction"]["interaction_id"] for row in second["source"]] == ["a3"]
    assert (second["to_interaction_id"], second["to_event_seq"]) == ("a3", 1)
    assert await _show(root, "candidate", "A", entry=9) == []
    with pytest.raises(ExperimentError, match="progress library missing for run absent"):
        await _show(root, "absent", "A")


@pytest.mark.asyncio
async def test_an_entry_that_does_not_point_at_its_source_is_reported(root, baseline):
    _append_entry(root, "baseline", "A", 3, "forged")

    with pytest.raises(ValueError, match="progress source mismatch: topic=A entry=2"):
        await _show(root, "baseline", "A", with_source=True)


def _by_topic(calls) -> dict[str, list[tuple[Any, ...]]]:
    """按材料里的来源话题分开的各次调用：消息与请求参数。"""
    grouped: dict[str, list[tuple[Any, ...]]] = {}
    for call in calls:
        topic = "B" if "B1 的问题" in call.messages[-1]["content"] else "A"
        grouped.setdefault(topic, []).append((call.messages, call.params))
    return grouped


def _comparable(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """条目去掉写成时间；跨题顺序与写成时间可以不同。"""
    return [{key: value for key, value in e.items() if key != "written_at"} for e in entries]


@pytest.mark.asyncio
async def test_writing_item_by_item_matches_the_periodic_processing(root, monkeypatch):
    """相同原文、观测时刻与生成条件下，Lab 逐项写作与生产的周期加工各从空进展库开始：按题看，两边
    交给模型的消息与参数依次相同，重开读回的条目正文、范围与来源相同。"""
    lab = _Writer()
    await _write(root, "lab", lab, **BASELINE)
    experiment = Experiment(root)
    manifest = experiment.read_manifest()
    record = Run(experiment, "lab").read_record(manifest)
    ids = manifest.imported_topics().topic_ids

    production = _Writer()
    monkeypatch.setattr(
        runtime_module, "PerceptionFamiliar", partial(PerceptionFamiliar, clock=lambda: 5401.0)
    )
    scheduler = AsyncMaintenanceScheduler()
    system = PatchouliSystem(
        config=experiment.config(
            progress_db=Run(experiment, "production").progress_db,
            perception=record.perception(),
            model=record.model,
            timeout_seconds=record.timeout_seconds,
        ),
        global_bus=GlobalSystemBus(),
        llm_service=production.service,
        resolve_model=_resolve,
        maintenance=MaintenanceTasksConfig(perception_scan_interval_seconds=0.02),
        scheduler=scheduler,
    )
    await system.start()
    scheduler.start()
    try:
        async with asyncio.timeout(5):
            while await system.local_bus.request(
                R.SHORT_TERM_LAST_POSITIONS,
                belong_to=manifest.owner,
                topic_ids=(ids["A"], ids["B"]),
            ) != {ids["A"]: 3, ids["B"]: 1}:
                await asyncio.sleep(0.01)
    finally:
        await scheduler.stop()
        await system.stop()

    assert len(lab.calls) == len(production.calls) == 3
    assert _by_topic(lab.calls) == _by_topic(production.calls)
    for topic in ("A", "B"):
        assert _comparable(await _show(root, "lab", topic, with_source=True)) == _comparable(
            await _show(root, "production", topic, with_source=True)
        )


def test_the_commands_write_with_the_registry_model_and_show_by_number(root, monkeypatch, capsys):
    """``write`` 用开发配置的模型解析与模型服务，``show`` 按编号读回；其余经过同样的实现。"""
    writer = _Writer()
    monkeypatch.setattr(llm_module, "LiteLLMService", lambda: writer.service)
    monkeypatch.setattr(lab_models, "model_params", _resolve)

    main(
        ["write", "--dir", str(root), "--run", "cli", "--model", "writer", "--at", "5401"]
        + ["--stop-tokens", "100"]
    )
    written = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    main(["show", "--dir", str(root), "--run", "cli", "--topic", "A", "--entry", "-1"])
    [last] = [json.loads(line) for line in capsys.readouterr().out.splitlines()]

    assert [r["outcome"] for r in written if "outcome" in r] == ["written"] * 3
    assert (last["entry_number"], last["text"]) == (2, "第 3～3 轮的进展")
