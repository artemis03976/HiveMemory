"""短期进展的回放：在实验目录的话题库上由 Lab 自己观测，请求感知划分，逐项写成进展并按编号回查。

- ``plan``：不调用模型。Lab 确定观测时刻：不给 ``--at`` 时取导入时各轮最大的接收时刻，给出的时刻
  不能更早。取一次只读的末位表构造观测，请求一次 ``PERCEPTION_PLAN_PROGRESS_TASKS``，不推进感知。
  不给 ``--run`` 时进展库是这次预览专用的空库，随预览结束删除，感知因此从第 1 轮补读；给出时打开该次
  运行的进展库，沿用记录的观测时刻与阈值，从各题已写的末轮之后补读。阈值默认取生产配置的感知段，
  ``--after-seconds`` 与 ``--after-tokens`` 给出对照值，按同样的规则校验。
- ``write``：在 ``runs/<run>/`` 的进展库上按同样的方式观测并划分一次，按清单中来源话题的顺序把结束的
  各段逐项交给 ``SHORT_TERM_WRITE_PROGRESS``，每项等它写成或失败。同一话题前一项失败就停止这个话题，
  其他话题照常写；累计报告的 token 到了 ``--stop-tokens`` 就结束整次实验，判断在每项之前，当前一项
  可能越线。新运行在第一项之前把输入、代码版本、观测时刻、阈值、语言、模型选择与解析出的非敏感参数、
  写作时限记进 ``run.json``；再次运行沿用记录，核对模型解析出的参数不变，允许提高停止线。每次尝试在
  ``usage.jsonl`` 追加一行，写成与否只以进展库为准。
- ``show``：按清单定位来源话题，经 ``SHORT_TERM_LIST_ENTRIES`` 读出这次运行的全部条目或 ``--entry``
  指定的一条；只开进展库。``--with-source`` 另开话题库，按条目覆盖的首末轮读回原文，核对首末交互
  标识与末事件序号。

观测时刻只影响停顿的判断，不截取已经导入的原文；要观测一个前缀，只导入那个前缀。

``plan`` 与 ``write`` 先输出一行观测（时刻、阈值与取得的末位表），再按清单中来源话题的顺序每题一行，
``status`` 为：

- ``planned``：这次补读的首末轮、结束的各段（首末轮、积量与原因）、残余（首末轮、积量与末轮的接收
  时刻），以及两者相加的未写积量；只有残余时也列出；
- ``no_result``：话题在末位表里，这次没有原文要读，本次无结果；不能据此断言已经写完；
- ``disabled``：话题库停用了这个话题，末位为空；
- ``missing``：清单中的话题不在末位表里，与导入时的结果不符。

``write`` 随后每次尝试一行（尝试记录与写成的条目），最后一行是累计用量与是否到了停止线。
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from hivememory.components.bus.async_bus import AsyncSystemBus
from hivememory.config.app import load_default_config
from hivememory.config.patchouli import PerceptionConfig
from hivememory.core.errors import DomainError, ModelProviderError
from hivememory.core.models import WorkspaceIdentity
from hivememory.core.models.model_definition import ModelSelection
from hivememory.engines.perception import ProgressPlan
from hivememory.i18n import get_language, set_language
from hivememory.i18n.types import Language
from hivememory.infrastructure.llm.base import (
    BaseLLMService,
    LLMRequestParams,
    ModelUsageTally,
    tally_model_usage,
)
from hivememory.memory_library.topics.models import TimelineObservation
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes as R
from hivememory.patchouli.contracts.progress_tasks import progress_tasks
from hivememory.utils.json_parser import JSONParseError
from hivememory_lab.common import append_jsonl, code_version, read_jsonl
from hivememory_lab.replay.cli import Emit, emit_line, experiment_dir, run_command
from hivememory_lab.replay.experiment import (
    Experiment,
    ExperimentError,
    ImportedTopics,
    Manifest,
    running,
)

RUN_RECORD_NAME = "run.json"
PROGRESS_DB_NAME = "progress.db"
USAGE_NAME = "usage.jsonl"

# 一项写作的预期失败：领域错误（错位、取材失败等）、提供商失败（含超窗）、超时与不合格的回复。
# 取消与其余异常照常传出。
WRITE_FAILURES = (DomainError, ModelProviderError, TimeoutError, JSONParseError)

# 解析出的请求参数中记进运行记录的字段；凭据与地址不记。
VISIBLE_PARAMS = frozenset(
    {"model", "temperature", "top_p", "max_tokens", "reasoning_effort", "stop"}
)


def with_thresholds(
    base: PerceptionConfig, *, after_seconds: int | None = None, after_tokens: int | None = None
) -> PerceptionConfig:
    """按给出的对照值替换感知段的阈值，用生产配置的规则校验。"""
    overrides: dict[str, int] = {}
    if after_seconds is not None:
        overrides["progress_record_after_seconds"] = after_seconds
    if after_tokens is not None:
        overrides["progress_record_after_tokens"] = after_tokens
    return PerceptionConfig.model_validate({**base.model_dump(), **overrides})


def observation_time(imported: ImportedTopics, at: float | None) -> float:
    """观测时刻：缺省为全部样本接收之后，即各轮最大的接收时刻；给出的时刻不能更早。"""
    if at is None:
        return imported.latest_received_at
    if at < imported.latest_received_at:
        raise ExperimentError(
            f"observation at {at} is before the last received turn "
            f"at {imported.latest_received_at}"
        )
    return at


async def observe_and_plan(
    bus: AsyncSystemBus, owner: WorkspaceIdentity, observed_at: float
) -> tuple[TimelineObservation, dict[str, ProgressPlan]]:
    """用 Lab 确定的时刻与取得的一份末位表构造观测，请求一次划分；停用话题的 ``None`` 原样保留。"""
    positions = await bus.request(R.TOPIC_GET_TIMELINE_POSITIONS, belong_to=owner)
    observation = TimelineObservation(owner, observed_at, positions)
    plans = await bus.request(R.PERCEPTION_PLAN_PROGRESS_TASKS, observation=observation)
    return observation, plans


def plan_rows(
    topic_ids: Mapping[str, str],
    observation: TimelineObservation,
    plans: Mapping[str, ProgressPlan],
) -> list[dict[str, Any]]:
    """按清单中来源话题的顺序，每题一行这次观测与划分的结果。"""
    rows = []
    for source_topic_id, topic_id in topic_ids.items():
        row: dict[str, Any] = {"source_topic_id": source_topic_id, "topic_id": topic_id}
        if topic_id not in observation.positions:
            rows.append({**row, "status": "missing", "end": None})
            continue
        end = observation.positions[topic_id]
        if end is None:
            rows.append({**row, "status": "disabled", "end": None})
            continue
        plan = plans.get(topic_id)
        if plan is None:
            rows.append({**row, "status": "no_result", "end": end})
            continue
        rows.append({**row, "status": "planned", "end": end, **_plan_fields(plan)})
    return rows


def _plan_fields(plan: ProgressPlan) -> dict[str, Any]:
    """结束的各段与残余按位置首尾相接，补读的首末轮就是它们合起来的首末。"""
    pending = plan.pending
    bounds = [(span.first_position, span.last_position) for span in plan.ranges]
    if pending is not None:
        bounds.append((pending.first_position, pending.last_position))
    return {
        "read": {"first": bounds[0][0], "last": bounds[-1][1]},
        "ranges": [
            {
                "first": span.first_position,
                "last": span.last_position,
                "amount": span.amount,
                "reason": span.reason,
            }
            for span in plan.ranges
        ],
        "pending": (
            None
            if pending is None
            else {
                "first": pending.first_position,
                "last": pending.last_position,
                "amount": pending.amount,
                "last_received_at": pending.last_received_at,
            }
        ),
        "unwritten_amount": sum(span.amount for span in plan.ranges)
        + (0 if pending is None else pending.amount),
    }


# ---- 运行 ----


class RunRecord(BaseModel):
    """一次运行的输入与生成条件，在第一项写作之前写下；``code`` 是建立运行时的代码版本。

    除代码版本之外各项都是这次运行的条件：再次运行沿用它们，命令给出不同的值时拒绝，另开运行。
    """

    source_sha256: str
    owner: WorkspaceIdentity
    code: dict[str, Any]
    observed_at: float = Field(allow_inf_nan=False)
    after_seconds: int
    after_tokens: int
    language: str
    model: ModelSelection
    resolved: dict[str, Any]
    timeout_seconds: float

    model_config = ConfigDict(frozen=True, extra="forbid")

    def perception(self) -> PerceptionConfig:
        return PerceptionConfig(
            progress_record_after_seconds=self.after_seconds,
            progress_record_after_tokens=self.after_tokens,
        )


class Run:
    """实验目录中的一次运行：运行记录、正式进展库与尝试记录都在 ``runs/<run>/``。"""

    def __init__(self, experiment: Experiment, name: str) -> None:
        self.name = name
        self.dir = experiment.run_dir(name)
        self.record_path = self.dir / RUN_RECORD_NAME
        self.progress_db = self.dir / PROGRESS_DB_NAME
        self.usage_path = self.dir / USAGE_NAME

    def read_record(self, manifest: Manifest) -> RunRecord:
        """读出运行记录，核对它属于这份数据集。"""
        if not self.record_path.is_file():
            raise ExperimentError(f"no run record for run {self.name}")
        record = RunRecord.model_validate_json(self.record_path.read_bytes())
        if (record.source_sha256, record.owner) != (manifest.source_sha256, manifest.owner):
            raise ExperimentError(f"run {self.name} belongs to another dataset")
        return record

    def write_record(self, record: RunRecord) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self.record_path.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")

    def require_progress(self) -> None:
        """进展库必须已经存在；开馆会为缺失的位置建一座空库。"""
        if not self.progress_db.is_file():
            raise ExperimentError(f"progress library missing for run {self.name}")

    def reported_tokens(self) -> int:
        """尝试记录中提供商已经报告的 token 总数；没有报告的尝试不计入。"""
        if not self.usage_path.exists():
            return 0
        return sum(row.get("total_tokens") or 0 for row in read_jsonl(self.usage_path))


def _same_as_recorded(record: RunRecord, **given: object) -> None:
    """命令给出的条件必须与运行记录相同；没有给出的沿用记录。"""
    recorded = {
        "at": record.observed_at,
        "after_seconds": record.after_seconds,
        "after_tokens": record.after_tokens,
        "model": record.model.model_id,
    }
    for key, value in given.items():
        if value is not None and value != recorded[key]:
            raise ExperimentError(
                f"{key}={value} differs from the run record ({recorded[key]}); start another run"
            )


def visible_params(params: LLMRequestParams) -> dict[str, Any]:
    return params.model_dump(mode="json", include=set(VISIBLE_PARAMS))


def _resolved_as(
    selection: ModelSelection, params: LLMRequestParams
) -> Callable[[ModelSelection], LLMRequestParams]:
    """交给 Patchouli 的模型解析：返回已经记进运行记录的那一次解析结果。"""

    def resolve(chosen: ModelSelection) -> LLMRequestParams:
        if chosen != selection:
            raise ValueError("model selection differs from the run record")
        return params

    return resolve


@contextmanager
def _language(language: str) -> Iterator[None]:
    """运行期间按运行记录设置提示词的语言，结束后恢复。"""
    previous = get_language()
    set_language(Language(language))
    try:
        yield
    finally:
        set_language(previous)


async def preview(
    root: Path,
    *,
    perception: PerceptionConfig,
    at: float | None = None,
    emit: Emit = emit_line,
) -> None:
    """在空的临时进展库上观测并划分一次；不解析模型，不在实验目录里建运行或写进展。"""
    experiment = Experiment(root)
    manifest = experiment.read_manifest()
    imported = manifest.imported_topics()
    observed_at = observation_time(imported, at)
    experiment.require_topics()
    with TemporaryDirectory(prefix="hivememory-plan-") as scratch:
        config = experiment.config(progress_db=Path(scratch) / "progress.db", perception=perception)
        # 停机关闭进展库之后才删除临时目录。
        async with running(config) as bus:
            observation, plans = await observe_and_plan(bus, manifest.owner, observed_at)
    _emit_plan(emit, imported, perception, observation, plans)


async def preview_run(
    root: Path,
    run_name: str,
    *,
    at: float | None = None,
    after_seconds: int | None = None,
    after_tokens: int | None = None,
    emit: Emit = emit_line,
) -> None:
    """在一次运行的进展库上，按记录的观测时刻与阈值观测并划分一次；不解析模型，不写进展。"""
    experiment = Experiment(root)
    manifest = experiment.read_manifest()
    imported = manifest.imported_topics()
    run = Run(experiment, run_name)
    record = run.read_record(manifest)
    _same_as_recorded(record, at=at, after_seconds=after_seconds, after_tokens=after_tokens)
    experiment.require_topics()
    run.require_progress()
    perception = record.perception()
    config = experiment.config(progress_db=run.progress_db, perception=perception)
    async with running(config) as bus:
        observation, plans = await observe_and_plan(bus, manifest.owner, record.observed_at)
    _emit_plan(emit, imported, perception, observation, plans)


def _emit_plan(
    emit: Emit,
    imported: ImportedTopics,
    perception: PerceptionConfig,
    observation: TimelineObservation,
    plans: Mapping[str, ProgressPlan],
) -> None:
    emit(
        {
            "observed_at": observation.observed_at,
            "after_seconds": perception.progress_record_after_seconds,
            "after_tokens": perception.progress_record_after_tokens,
            "positions": dict(observation.positions),
        }
    )
    for row in plan_rows(imported.topic_ids, observation, plans):
        emit(row)


async def write_run(
    root: Path,
    run_name: str,
    *,
    stop_tokens: int,
    llm: BaseLLMService,
    resolve: Callable[[ModelSelection], LLMRequestParams],
    at: float | None = None,
    after_seconds: int | None = None,
    after_tokens: int | None = None,
    model: str | None = None,
    emit: Emit = emit_line,
) -> None:
    """在一次运行的进展库上观测、划分，逐项写成进展；新运行先写下运行记录。"""
    experiment = Experiment(root)
    manifest = experiment.read_manifest()
    imported = manifest.imported_topics()
    experiment.require_topics()
    run = Run(experiment, run_name)
    code = code_version()
    if run.record_path.exists():
        record = run.read_record(manifest)
        _same_as_recorded(
            record, at=at, after_seconds=after_seconds, after_tokens=after_tokens, model=model
        )
        params = resolve(record.model)
        if visible_params(params) != record.resolved:
            raise ExperimentError(
                f"model {record.model.model_id} now resolves to other parameters; "
                "start another run"
            )
    else:
        if run.progress_db.exists():
            raise ExperimentError(f"run {run_name} has a progress library but no run record")
        production = load_default_config()
        selection = production.patchouli.llm
        if selection is None:
            raise ExperimentError("the production configuration selects no Patchouli model")
        if model is not None:
            selection = selection.model_copy(update={"model_id": model})
        perception = with_thresholds(
            production.patchouli.perception, after_seconds=after_seconds, after_tokens=after_tokens
        )
        params = resolve(selection)
        record = RunRecord(
            source_sha256=manifest.source_sha256,
            owner=manifest.owner,
            code=code,
            observed_at=observation_time(imported, at),
            after_seconds=perception.progress_record_after_seconds,
            after_tokens=perception.progress_record_after_tokens,
            language=str(production.i18n.language),
            model=selection,
            resolved=visible_params(params),
            timeout_seconds=production.patchouli.short_term.generation_timeout_seconds,
        )
        run.write_record(record)

    perception = record.perception()
    config = experiment.config(
        progress_db=run.progress_db,
        perception=perception,
        model=record.model,
        timeout_seconds=record.timeout_seconds,
    )
    with _language(record.language):
        async with running(config, llm=llm, resolve=_resolved_as(record.model, params)) as bus:
            observation, plans = await observe_and_plan(bus, manifest.owner, record.observed_at)
            _emit_plan(emit, imported, perception, observation, plans)
            spent, stopped = await write_plans(
                bus,
                imported.topic_ids,
                observation,
                plans,
                run=run,
                stop_tokens=stop_tokens,
                code=code,
                emit=emit,
            )
    emit({"spent_tokens": spent, "stop_tokens": stop_tokens, "stopped_at_line": stopped})


async def write_plans(
    bus: AsyncSystemBus,
    topic_ids: Mapping[str, str],
    observation: TimelineObservation,
    plans: Mapping[str, ProgressPlan],
    *,
    run: Run,
    stop_tokens: int,
    code: dict[str, Any],
    emit: Emit,
) -> tuple[int, bool]:
    """按清单中来源话题的顺序逐项请求写作，返回累计报告的 token 与是否到了停止线。

    同一话题的下一项要用到前一项写成的进展，前一项失败就停止这个话题。每次尝试从请求到返回都记一行，
    包括模型已经返回、之后解析或写回失败的用量；没有报告用量时记为未知。只有返回的条目算写成。
    """
    spent = run.reported_tokens()
    for source_topic_id, topic_id in topic_ids.items():
        plan = plans.get(topic_id)
        if plan is None:
            continue
        for task in progress_tasks(observation.belong_to, topic_id, plan):
            if spent >= stop_tokens:
                return spent, True
            tally = ModelUsageTally()
            outcome = "interrupted"
            entry = None
            started = time.monotonic()
            try:
                with tally_model_usage(tally):
                    entry = await bus.request(R.SHORT_TERM_WRITE_PROGRESS, task=task)
                outcome = "written"
            except WRITE_FAILURES as error:
                outcome = type(error).__name__
            finally:
                usage = tally.as_event_data()
                total = sum(totals["total_tokens"] for totals in usage.values()) if usage else None
                attempt: dict[str, Any] = {
                    "at": datetime.now(UTC).isoformat(),
                    "code": code,
                    "source_topic_id": source_topic_id,
                    "topic_id": topic_id,
                    "first_position": task.first_position,
                    "last_position": task.last_position,
                    "outcome": outcome,
                    "model_usage": usage,
                    "total_tokens": total,
                    "duration_ms": round((time.monotonic() - started) * 1000),
                }
                spent += total or 0
                append_jsonl(run.usage_path, attempt)
            emit({**attempt, "entry": None if entry is None else entry.model_dump(mode="json")})
            if entry is None:
                break
    return spent, False


async def show_entries(
    root: Path,
    run_name: str,
    source_topic_id: str,
    *,
    entry: int | None = None,
    with_source: bool = False,
    emit: Emit = emit_line,
) -> None:
    """按来源话题读出一次运行的条目，每条一行；编号没有命中时不输出。"""
    experiment = Experiment(root)
    manifest = experiment.read_manifest()
    topic_id = manifest.imported_topics().topic_ids.get(source_topic_id)
    if topic_id is None:
        raise ExperimentError(f"source topic not in manifest: {source_topic_id}")
    run = Run(experiment, run_name)
    run.require_progress()
    if with_source:
        experiment.require_topics()
    owner = manifest.owner
    async with running(experiment.config(topics=with_source, progress_db=run.progress_db)) as bus:
        entries = await bus.request(
            R.SHORT_TERM_LIST_ENTRIES,
            belong_to=owner,
            topic_id=topic_id,
            first_entry=entry,
            last_entry=entry,
        )
        for item in entries:
            row = {"source_topic_id": source_topic_id, **item.model_dump(mode="json")}
            if with_source:
                rows = await bus.request(
                    R.TOPIC_GET_INTERACTIONS,
                    belong_to=owner,
                    topic_id=topic_id,
                    first_position=item.first_position,
                    last_position=item.last_position,
                )
                if (
                    rows[0].interaction.interaction_id != item.from_interaction_id
                    or rows[-1].interaction.interaction_id != item.to_interaction_id
                    or rows[-1].interaction.turn_events[-1].sequence != item.to_event_seq
                ):
                    raise ValueError(
                        f"progress source mismatch: topic={source_topic_id} "
                        f"entry={item.entry_number}"
                    )
                row["source"] = [source.model_dump(mode="json") for source in rows]
            emit(row)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="在实验目录的话题库上查看划分、写成进展并回查")
    commands = parser.add_subparsers(dest="command", required=True)
    directory = experiment_dir()
    conditions = argparse.ArgumentParser(add_help=False)
    conditions.add_argument(
        "--at", type=float, help="观测时刻（Unix 秒），默认为最后一轮的接收时刻"
    )
    conditions.add_argument("--after-seconds", type=int, help="停顿阈值（秒），默认取生产配置")
    conditions.add_argument(
        "--after-tokens", type=int, help="积量阈值（估算 token），默认取生产配置"
    )

    p = commands.add_parser("plan", parents=[directory, conditions], help="无模型预览一次划分")
    p.add_argument("--run", help="在这次运行的进展库上预览，沿用记录的观测时刻与阈值")

    p = commands.add_parser("write", parents=[directory, conditions], help="逐项写成进展")
    p.add_argument("--run", required=True, help="运行名，对应 runs/ 下的一个子目录")
    p.add_argument("--model", help="模型注册表 ID，默认取生产配置的 patchouli.llm")
    p.add_argument(
        "--stop-tokens", type=int, required=True, help="累计报告的 token 到这里就不再开始下一项"
    )

    p = commands.add_parser("show", parents=[directory], help="按编号回查进展")
    p.add_argument("--run", required=True, help="运行名")
    p.add_argument("--topic", required=True, help="样本中的来源话题标识")
    p.add_argument("--entry", type=int, help="条目编号，负数从末条向前数；默认列出全部")
    p.add_argument("--with-source", action="store_true", help="同时读回条目覆盖的原文并核对两端")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "plan":
        run_command(_plan(args))
    elif args.command == "write":
        run_command(_write(args))
    else:
        run_command(
            show_entries(
                args.root, args.run, args.topic, entry=args.entry, with_source=args.with_source
            )
        )


async def _plan(args: argparse.Namespace) -> None:
    if args.run is not None:
        await preview_run(
            args.root,
            args.run,
            at=args.at,
            after_seconds=args.after_seconds,
            after_tokens=args.after_tokens,
        )
        return
    # 阈值在命令内校验，不合格时与其他预期的失败一样报告。
    perception = with_thresholds(
        load_default_config().patchouli.perception,
        after_seconds=args.after_seconds,
        after_tokens=args.after_tokens,
    )
    await preview(args.root, perception=perception, at=args.at)


async def _write(args: argparse.Namespace) -> None:
    # 只有写作需要模型服务与开发配置的模型解析，在这里才导入。
    from hivememory.infrastructure.llm import LiteLLMService
    from hivememory_lab.models import model_params

    await write_run(
        args.root,
        args.run,
        stop_tokens=args.stop_tokens,
        llm=LiteLLMService(),
        resolve=model_params,
        at=args.at,
        after_seconds=args.after_seconds,
        after_tokens=args.after_tokens,
        model=args.model,
    )


if __name__ == "__main__":
    main()
