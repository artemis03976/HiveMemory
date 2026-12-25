"""话题库保存的领域模型：话题自身，以及时间线上的一轮。"""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field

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


__all__ = ["Topic", "TopicInteraction", "is_topic_id"]
