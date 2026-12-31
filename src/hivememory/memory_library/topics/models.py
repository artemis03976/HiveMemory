"""话题库的领域模型：保存的话题与时间线上的一轮，以及读者对一个 Workspace 各条时间线的一次观测。"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from hivememory.core.errors import WorkspaceMismatchError
from hivememory.core.models import Interaction, WorkspaceIdentity

_TOPIC_ID = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")


def is_topic_id(value: str) -> bool:
    """是否为话题标识的规范写法：小写的 UUID 文本。

    话题按标识保存成文件：这一写法可以直接做文件名，也不会有两个标识在不区分大小写的文件系统
    上指向同一份文件。
    """
    return _TOPIC_ID.fullmatch(value) is not None


class Topic(BaseModel):
    """一个话题的身份与描述，可以先于第一轮交互存在。

    标识、所属 Workspace 与建立时间确定之后不再改变。标题与摘要可以为空，占位文案由展示方
    选择。话题不内嵌历史：有没有交互、已有几轮都由时间线得出。
    """

    topic_id: str = Field(min_length=1)
    workspace_identity: WorkspaceIdentity
    created_at: float = Field(allow_inf_nan=False, description="建立时间（Unix 秒）")
    topic_title: str = ""
    topic_summary: str = ""

    model_config = ConfigDict(frozen=True, extra="forbid")


class TopicInteraction(BaseModel):
    """时间线上的一轮：首次追加时确定的归属、位置与接收时间，连同来源交付的原文。

    ``position`` 从 1 开始，按各话题成功追加的先后连续递增，与来源时间、接收时间的早晚无关。
    """

    topic_id: str = Field(min_length=1)
    position: int = Field(ge=1)
    received_at: float = Field(allow_inf_nan=False, description="首次接收时间（Unix 秒）")
    interaction: Interaction

    model_config = ConfigDict(frozen=True, extra="forbid")


@dataclass(frozen=True)
class TimelineObservation:
    """读者在 ``observed_at`` 对一个 Workspace 取得的各条非空时间线的末位，以话题标识作键。

    位置表由话题库按一次查询交出，之后写成的轮次不改变它；停用的话题保留键，末位为 ``None``。
    时刻由读者在读取位置之前记下。两次观测只在同一次开馆期间、同一归属下按取得的先后比较才有意义，
    闭馆之后读者应丢弃旧观测。
    """

    belong_to: WorkspaceIdentity
    observed_at: float
    positions: Mapping[str, int | None]

    def diff(self, previous: TimelineObservation) -> dict[str, tuple[int, int]]:
        """相对 ``previous`` 增长过的话题，各自交出新增的首末位置（都包含）。

        上次没有的话题从第 1 轮算起；这次停用的话题不交出。上次观测到的话题这次缺失、末位倒退，
        或上次已经停用而这次可读时，两次观测不可比较：不能当作没有增长，以 ``ValueError`` 拒绝。
        """
        if self.belong_to != previous.belong_to:
            raise WorkspaceMismatchError(details={"resource": "topic"})
        if previous.positions.keys() - self.positions.keys():
            raise ValueError("A previously observed timeline is missing")

        changed: dict[str, tuple[int, int]] = {}
        for topic_id, last in self.positions.items():
            if last is None:
                continue
            before = previous.positions.get(topic_id, 0)
            if before is None or last < before:
                raise ValueError("Incompatible timeline observations")
            if last > before:
                changed[topic_id] = (before + 1, last)
        return changed


__all__ = ["TimelineObservation", "Topic", "TopicInteraction", "is_topic_id"]
