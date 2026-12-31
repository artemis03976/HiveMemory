"""短期进展的回放：在实验目录的话题库上由 Lab 自己观测，请求感知划分，查看哪些轮次会写成一条进展。

- ``plan``：不调用模型。Lab 确定观测时刻：不给 ``--at`` 时取导入时各轮最大的接收时刻，给出的时刻
  不能更早。取一次只读的末位表构造观测，请求一次 ``PERCEPTION_PLAN_PROGRESS_TASKS``，不推进感知。
  进展库是这次预览专用的空库，随预览结束删除，感知因此从第 1 轮补读到观测的末位。阈值默认取生产
  配置的感知段，``--after-seconds`` 与 ``--after-tokens`` 给出对照值，按同样的规则校验。

观测时刻只影响停顿的判断，不截取已经导入的原文；要观测一个前缀，只导入那个前缀。

先输出一行观测（时刻、阈值与取得的末位表），再按清单中来源话题的顺序每题一行，``status`` 为：

- ``planned``：这次补读的首末轮、结束的各段（首末轮、积量与原因）、残余（首末轮、积量与末轮的接收
  时刻），以及两者相加的未写积量；只有残余时也列出；
- ``no_result``：话题在末位表里，这次没有原文要读，本次无结果；不能据此断言已经写完；
- ``disabled``：话题库停用了这个话题，末位为空；
- ``missing``：清单中的话题不在末位表里，与导入时的结果不符。
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from hivememory.components.bus.async_bus import AsyncSystemBus
from hivememory.config.app import load_default_config
from hivememory.config.patchouli import PerceptionConfig
from hivememory.core.models import WorkspaceIdentity
from hivememory.engines.perception import ProgressPlan
from hivememory.memory_library.topics.models import TimelineObservation
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes as R
from hivememory_lab.replay.cli import Emit, emit_line, experiment_dir, run_command
from hivememory_lab.replay.experiment import Experiment, ExperimentError, ImportedTopics, running


def production_perception(
    *, after_seconds: int | None = None, after_tokens: int | None = None
) -> PerceptionConfig:
    """生产配置（不含个人覆盖）的感知段，按给出的对照值替换阈值，用同样的规则校验。"""
    base = load_default_config().patchouli.perception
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="在实验目录的话题库上查看短期进展会怎样划分")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("plan", parents=[experiment_dir()], help="无模型预览一次划分")
    p.add_argument("--at", type=float, help="观测时刻（Unix 秒），默认为最后一轮的接收时刻")
    p.add_argument("--after-seconds", type=int, help="停顿阈值（秒），默认取生产配置")
    p.add_argument("--after-tokens", type=int, help="积量阈值（估算 token），默认取生产配置")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run_command(_plan(args))


async def _plan(args: argparse.Namespace) -> None:
    # 阈值在命令内校验，不合格时与其他预期的失败一样报告。
    perception = production_perception(
        after_seconds=args.after_seconds, after_tokens=args.after_tokens
    )
    await preview(args.root, perception=perception, at=args.at)


if __name__ == "__main__":
    main()
