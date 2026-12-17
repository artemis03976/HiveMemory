"""Patchouli 提交边界的公共输入与结果契约。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# 程序化提交与主动链路、Import Bus 共用来源枚举，不把控制面实现暴露给契约。
# 来源只是观测标签，不驱动任何分支。
InteractionOrigin = Literal["active_chat", "import_bus", "workspace_port"]


@dataclass(frozen=True)
class InteractionSubmitResult:
    """一轮交互已经写成时的提交结果；没有写成时提交以异常结束，不返回结果。

    ``topic_id`` 是这一轮实际所在的话题。``appended`` 为假表示这一轮此前已经收下，这次是核实过的
    原样重交。``new_topic`` 只在这次接收为这一轮实际建立了话题时为真，只用于观测。
    """

    interaction_id: str
    topic_id: str
    appended: bool
    new_topic: bool


__all__ = ["InteractionOrigin", "InteractionSubmitResult"]
