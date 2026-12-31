"""Patchouli 内部交付的进展生成任务。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from hivememory.core.models import WorkspaceIdentity

if TYPE_CHECKING:
    from hivememory.engines.perception import ProgressPlan


@dataclass(frozen=True)
class ProgressTask:
    """把一个话题首尾都包含的一段整轮写成一条进展。

    只说明哪份资源的哪一段要写：原文、已有进展、积量、触发原因、执行状态与任务编号都不随任务交付。
    同一话题的任务按首末位置有序，不同话题之间不规定先后。
    """

    belong_to: WorkspaceIdentity
    topic_id: str
    first_position: int
    last_position: int


def progress_tasks(
    belong_to: WorkspaceIdentity, topic_id: str, plan: ProgressPlan
) -> tuple[ProgressTask, ...]:
    """一个话题这次结束的各段，按位置各成一项任务；尾段没有结束，不交出任务。"""
    return tuple(
        ProgressTask(belong_to, topic_id, span.first_position, span.last_position)
        for span in plan.ranges
    )


__all__ = ["ProgressTask", "progress_tasks"]
