"""Patchouli Topic 生命周期公共契约。

这里的对象属于 Topic 管理业务结果，而不是感知使魔实现细节或 HTTP
响应模型。它们可以沿 Patchouli local bus、GlobalSystemBus 和 system
application service 传递，最终由 server 层投影为 JSON。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hivememory.core.models import (
        ProgressEntry,
        TopicLastTurn,
        TopicOverview,
        TopicTurnExcerpt,
    )


@dataclass(frozen=True)
class TopicSettleResult:
    """手动沉淀并退役话题之后的公共业务结果。

    正常返回即表示话题已经退役。没有 generation task 只表示话题没有还没沉淀的交互，
    不代表沉淀失败；接纳失败通过 :class:`TopicSettleAdmissionError` 表达。
    """

    topic_id: str
    generation_task_id: str | None = None

    @property
    def generation_submitted(self) -> bool:
        """是否已经成功接纳记忆生成任务。"""

        return self.generation_task_id is not None


@dataclass(frozen=True)
class TopicDeleteResult:
    """删除话题之后的公共业务结果：``removed`` 为假表示话题正被占用或不存在，没有删除。"""

    topic_id: str
    removed: bool


@dataclass(frozen=True)
class TopicDetail:
    """按标识读取的单个话题：这一次取得的概况，末轮与它所用的模型，短期记忆写成的全部进展，以及进展
    还没有覆盖的最近几轮的节选。

    ``progress_entries`` 与 ``unrecorded_turns`` 为 ``None`` 表示这一次拿不到进展（短期记忆停用、短期库
    没有打开，或进展越过了概况中的末轮），不表示没有进展；空元组才表示没有。空话题没有末轮，
    ``last_turn`` 与 ``model_used`` 都为 ``None``。
    """

    overview: TopicOverview
    last_turn: TopicLastTurn | None
    model_used: str | None
    progress_entries: tuple[ProgressEntry, ...] | None
    unrecorded_turns: tuple[TopicTurnExcerpt, ...] | None

    @property
    def unrecorded_turn_count(self) -> int | None:
        """进展还没有覆盖的轮数：交互轮数减去末条覆盖到的位置，没有进展时减 0；拿不到进展时为
        ``None``。它可以多于 ``unrecorded_turns`` 中展开的轮数。"""
        if self.progress_entries is None:
            return None
        covered = self.progress_entries[-1].last_position if self.progress_entries else 0
        return self.overview.interaction_count - covered


__all__ = [
    "TopicDeleteResult",
    "TopicDetail",
    "TopicSettleResult",
]
