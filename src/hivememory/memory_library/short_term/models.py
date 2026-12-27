"""短期库保存的领域模型：话题的一条进展。"""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ProgressEntry(BaseModel):
    """话题在一段连续整轮上的工作变化，以及指回这段原文的依据。

    同一话题的条目从 1 起连续编号，各条覆盖的整轮首尾相接：第 n 条从第 n−1 条的末轮之后开始。
    位置是话题时间线上的位置；首末交互的标识与末轮最后一个事件的原序号用来核对回读的两端。覆盖从
    首轮实际的第一个事件开始，不另存起始序号。条目记录写成时的认识，写成后不改写。所属 Workspace
    不在条目里，每次存取另行限定。
    """

    topic_id: str = Field(min_length=1)
    entry_number: int = Field(ge=1, description="话题内从 1 起连续的编号")
    text: str = Field(description="这一条的正文，去除首尾空白后非空")
    written_at: float = Field(allow_inf_nan=False, description="写成这一条的时间（Unix 秒）")
    first_position: int = Field(ge=1, description="覆盖的第一轮在话题时间线上的位置")
    last_position: int = Field(ge=1, description="覆盖的最后一轮在话题时间线上的位置")
    from_interaction_id: str = Field(min_length=1, description="覆盖的第一轮的交互标识")
    to_interaction_id: str = Field(min_length=1, description="覆盖的最后一轮的交互标识")
    to_event_seq: int = Field(ge=0, description="覆盖的最后一轮中最后一个事件的原序号")

    model_config = ConfigDict(frozen=True, extra="forbid")

    @model_validator(mode="after")
    def _check_text_and_range(self) -> Self:
        if not self.text.strip():
            raise ValueError("progress entry text must not be blank")
        if self.first_position > self.last_position:
            raise ValueError("progress entry must cover at least one interaction")
        return self


__all__ = ["ProgressEntry"]
