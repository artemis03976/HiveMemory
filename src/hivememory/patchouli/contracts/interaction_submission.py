"""Patchouli 提交边界的公共输入与结果契约。"""

from __future__ import annotations

from dataclasses import dataclass

# 交付一轮交互时代替话题标识、要求新开话题的保留值；定义在 core，话题库与公开契约共用同一个值。
from hivememory.core.constants import NEW_TOPIC


@dataclass(frozen=True)
class InteractionReceipt:
    """一轮交互已经写进话题时间线的凭据，说明它实际在哪里。

    话题、位置（从 1 开始）与接收时间都以首次写成为准：重交同一轮得到相同的取值，即使这次指定
    了另一个话题。``appended`` 表示时间线因本次调用增加了一轮，重交时为 ``False``。
    """

    interaction_id: str
    topic_id: str
    position: int
    received_at: float
    appended: bool


__all__ = ["NEW_TOPIC", "InteractionReceipt"]
