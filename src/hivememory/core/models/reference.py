"""依赖中立的引用解析结果，供 workspace 读取视图与内容编译器共同使用。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from hivememory.core.models.memory import MemoryAtom
from hivememory.core.models.pending import PendingAtom, PendingAtomSettlement
from hivememory.core.models.topic import TopicReading


@dataclass
class ReferenceResolution:
    """单个引用的逐项结果；pending 与 atom 由解析器交付独立副本。

    ``topic`` 是话题读取目标的结果：READ 读到的话题历史（目标、概况与取回的交互）。话题读不到
    （不存在或不属于这个 Workspace）时为 ``expired``；目标写法不对、是旧的进展条目句柄或指定的
    轮次不在话题中时为 ``not_found``。RUN 解析话题目标时只以 ``kind="topic"`` 表明目标是话题，
    不读话题，``topic`` 为空。
    """

    kind: Literal[
        "pending", "redirect", "discarded", "failed", "expired", "atom", "topic", "not_found"
    ]
    requested_alias: str | None = None
    canonical_alias: str | None = None
    canonical_uuid: str | None = None
    pending: PendingAtom | None = None
    atom: MemoryAtom | None = None
    settlement: PendingAtomSettlement | None = None
    topic: TopicReading | None = None


__all__ = ["ReferenceResolution"]
