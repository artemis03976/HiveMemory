"""依赖中立的话题只读领域模型。"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_serializer, model_validator

from hivememory.core.models.interaction import (
    Interaction,
    TurnEvent,
    TurnRecord,
    final_assistant_message,
    truncate_text,
    turn_reply_text,
    turn_user_message,
)
from hivememory.core.models.workspace import WorkspaceIdentity
from hivememory.core.models.workspace_asset import TopicAssetBinding

# 话题建立时的标题：正式命名之前都叫这个名字。
UNNAMED_TOPIC_TITLE = "新建话题"


class TopicLastTurn(BaseModel):
    """话题快照中的最后一轮展示值。"""

    user: str = ""
    assistant: str = ""

    model_config = ConfigDict(frozen=True)


class TopicProgressEntry(BaseModel):
    """进展记录的一条：话题自上一条以来的进展，并指回它覆盖的原文。

    一条覆盖从上一条覆盖到的位置到 ``covered_until`` 的相邻几轮；指回原文的区间与记忆引用同一套
    坐标（轮次标识 + 事件序号），首轮从序号 0 的用户消息开始。
    """

    text: str = Field(description="这一条的正文")
    from_turn_id: str = Field(description="覆盖的第一轮的轮次标识")
    to_turn_id: str = Field(description="覆盖的最后一轮的轮次标识")
    to_event_seq: int = Field(ge=0, description="覆盖的最后一轮中最后一个事件的序号")
    covered_until: int = Field(ge=1, description="这一条覆盖到第几个交互，即交互记录的前缀长度")
    written_at: float = Field(description="写下这一条的 Unix 时间戳（秒）")

    model_config = ConfigDict(frozen=True, extra="forbid")


# 快照只带最近这么多轮还没有整理的交互的节选，供话题池展示；原文留在交互记录里。
UNRECORDED_TURN_EXCERPTS = 3
# 每轮的用户消息与回复各截到这么多字符。
TURN_EXCERPT_MAX_CHARS = 200


class TopicTurnExcerpt(BaseModel):
    """一轮交互的节选：轮次号（话题中从 1 数起）、用户消息与回复，各截到固定长度。"""

    turn_number: int = Field(ge=1)
    user: str = ""
    assistant: str = ""

    model_config = ConfigDict(frozen=True, extra="forbid")


def topic_excerpt(text: str) -> str:
    """话题池节选的长度：超过 ``TURN_EXCERPT_MAX_CHARS`` 时从开头截，结尾写上截断提示。"""
    return truncate_text(text, TURN_EXCERPT_MAX_CHARS)


class Topic(BaseModel):
    """话题时间线中的话题：身份、Workspace 归属、建立时间，以及可以更新的标题与摘要。

    话题不持有交互集合、驻留状态或记忆加工进度；轮数与最近一次接收时间由时间线的末轮取得。
    建立成功即是合法的话题，没有收到过交互的空话题也一样。
    """

    topic_id: str = Field(min_length=1)
    workspace_identity: WorkspaceIdentity
    created_at: float = Field(description="建立话题的 Unix 时间戳（秒）")
    topic_title: str
    topic_summary: str

    model_config = ConfigDict(frozen=True, extra="forbid")

    @classmethod
    def create(
        cls,
        topic_id: str,
        workspace_identity: WorkspaceIdentity,
        *,
        created_at: float,
        initial_request: str,
    ) -> Topic:
        """以初始元信息建立话题。

        标题是“新建话题”，摘要是发起讨论的用户原始请求合并空白后截到话题池节选的长度，没有请求
        时为空。这段文字让读者在首轮交回之前也能辨认话题，它不占交互位置，也不代替首轮原文。
        """
        return cls(
            topic_id=topic_id,
            workspace_identity=workspace_identity,
            created_at=created_at,
            topic_title=UNNAMED_TOPIC_TITLE,
            topic_summary=topic_excerpt(" ".join(initial_request.split())),
        )


class TopicInteraction(BaseModel):
    """时间线上的一轮：话题收下的交互，以及时间线在首次追加时为它确定的三项信息。

    ``topic_id`` 是实际收下这一轮的唯一话题；``position`` 是它在该话题内的位置，从 1 起按成功
    追加的顺序确定，各话题分别计数；``received_at`` 是首次收下的时间，重交不刷新，来源时间也
    不改变位置。三项都不属于交互本身。
    """

    topic_id: str = Field(min_length=1)
    position: int = Field(ge=1)
    received_at: float = Field(description="首次收下这一轮的 Unix 时间戳（秒）")
    interaction: Interaction

    model_config = ConfigDict(frozen=True, extra="forbid")


@dataclass(frozen=True)
class InteractionMeasure:
    """时间线上一轮的计量：位置、首次接收时间与原文的估算 token 数，不带交互正文。

    划分加工范围只需要这三项：位置给出顺序，相邻两轮的接收时间给出停顿，估算量累计成积量。
    ``estimated_tokens`` 由 ``estimate_turn_tokens`` 从这一轮的原文得出，在话题索引收下这一轮时
    生成，之后与原文一样不变。
    """

    position: int
    received_at: float
    estimated_tokens: int


class ProgressEntry(BaseModel):
    """短期记忆的一条进展：话题在一段连续整轮上的工作变化，以及指回这段原文的依据。

    同一 Workspace 的同一话题内，条目从 1 起连续编号，各条覆盖的整轮范围首尾相接：第 n 条从
    第 n−1 条的末轮之后开始。位置是话题时间线上的位置，用来直接回读这段原文；首末交互的标识与
    末轮最后一个事件的原始序号用来核对回读的两端。覆盖从首轮实际的第一个事件开始，不另存起始
    序号。条目记录写成时的认识，写成后不改写。Workspace 归属不在条目中，每次存取另行限定。
    """

    topic_id: str = Field(min_length=1)
    entry_number: int = Field(ge=1, description="话题内从 1 起连续的编号")
    text: str = Field(description="这一条的正文，去除首尾空白后非空")
    written_at: float = Field(description="写成这一条的 Unix 时间戳（秒）")
    first_position: int = Field(ge=1, description="覆盖的第一轮在话题时间线上的位置")
    last_position: int = Field(ge=1, description="覆盖的最后一轮在话题时间线上的位置")
    from_interaction_id: str = Field(min_length=1, description="覆盖的第一轮的交互标识")
    to_interaction_id: str = Field(min_length=1, description="覆盖的最后一轮的交互标识")
    to_event_seq: int = Field(ge=0, description="覆盖的最后一轮中最后一个事件的原始序号")

    model_config = ConfigDict(frozen=True, extra="forbid")

    @model_validator(mode="after")
    def _check_text_and_range(self) -> ProgressEntry:
        if not self.text.strip():
            raise ValueError("progress entry text must not be blank")
        if self.first_position > self.last_position:
            raise ValueError("progress entry must cover at least one interaction")
        return self


class ProgressTask(BaseModel):
    """一项进展生成任务：把一个 Workspace 中一个话题首尾都包含的一段整轮写成一条进展。

    范围在感知划定时冻结，之后收到的交互、阈值的变化或时钟回拨都不改变它。任务不带触发原因、交互
    原文或已有进展：写作时按范围回读原文，从短期库读已有进展。
    """

    belong_to: WorkspaceIdentity
    topic_id: str = Field(min_length=1)
    first_position: int = Field(ge=1, description="这一段第一轮在话题时间线上的位置")
    last_position: int = Field(ge=1, description="这一段最后一轮在话题时间线上的位置")

    model_config = ConfigDict(frozen=True, extra="forbid")

    @model_validator(mode="after")
    def _check_range(self) -> ProgressTask:
        if self.first_position > self.last_position:
            raise ValueError("progress task must cover at least one interaction")
        return self


@dataclass(frozen=True)
class TopicOverview:
    """查阅话题的结果：当前的话题，以及从时间线末轮取得的轮数与末轮的首次接收时间。

    空话题的轮数为 0，末轮接收时间为空。``named`` 表示写过元信息更新，标题与摘要不再是建立时的。
    """

    topic: Topic
    interaction_count: int
    last_received_at: float | None
    named: bool


class TopicSnapshot(BaseModel):
    """供 Gateway 路由和前端话题池使用的只读快照。

    累计 token、未沉淀标志、进展记录与未整理轮次来自记忆加工；没有记忆加工提供它们时为 ``None``，
    表示此刻不可用，不表示零条或已经处理完。
    """

    topic_id: str
    workspace_identity: WorkspaceIdentity
    topic_title: str
    topic_summary: str = ""
    last_turn: TopicLastTurn | None = None
    total_tokens: int | None = Field(
        default=None, description="话题全部交互的 token 估算之和；不可用时为空"
    )
    block_count: int = Field(default=0, description="话题收到的交互轮数")
    model_used: str = ""
    last_update: float = Field(description="话题最近一次写入的 Unix 时间戳（秒）")
    has_unsettled_interactions: bool | None = Field(
        default=None, description="话题是否有还没有沉淀为长期记忆的交互；不可用时为空"
    )
    progress_record: tuple[TopicProgressEntry, ...] | None = Field(
        default=None, description="话题的进展记录，按写下的顺序；不可用时为空"
    )
    unrecorded_turn_count: int | None = Field(
        default=None, ge=0, description="进展记录还没有覆盖到的交互轮数；不可用时为空"
    )
    unrecorded_turns: tuple[TopicTurnExcerpt, ...] | None = Field(
        default=None,
        description="进展记录还没有覆盖到的交互中最近的几轮的节选，按轮次先后；不可用时为空",
    )
    last_turn_excerpt: TopicTurnExcerpt | None = Field(
        default=None,
        description="最后一轮的节选，截法与未整理轮次的节选相同；话题还没有收到交互时为空",
    )

    model_config = ConfigDict(frozen=True, use_enum_values=True)


class TopicRecentInteractions(BaseModel):
    """选中话题的背景：话题当前的元信息，与时间线上最近至多若干轮交互（按位置递增）。

    这只是话题的一段原文，不是完整的话题数据：轮数由读取时给出的上限决定，空话题没有交互。
    """

    topic: Topic
    interactions: tuple[TopicInteraction, ...] = ()

    model_config = ConfigDict(frozen=True, extra="forbid")


class LogicalBlock(BaseModel):
    """感知层写入短期话题的不可变逻辑块；``total_tokens`` 是写入时对本轮渲染材料的估算。"""

    block_id: str = Field(default_factory=lambda: uuid4().hex)
    turn: TurnRecord
    created_at: float = Field(default_factory=lambda: datetime.now().timestamp())
    total_tokens: int = 0

    model_config = ConfigDict(frozen=True, use_enum_values=True, extra="forbid")

    @property
    def identity(self):
        """只读派生的内容来源；资源授权使用归属与本次操作的发起者。"""
        return self.turn.identity

    @property
    def turn_events(self):
        return self.turn.turn_events

    @property
    def user_message(self) -> str:
        return turn_user_message(self.turn.turn_events)

    @property
    def reply_text(self) -> str:
        return turn_reply_text(self.turn.turn_events)


class TopicFold(BaseModel):
    """话题的一次折叠记录。

    ``folded_block_ids`` 是从当时的折叠位置开始的一段；``summary`` 只是这一次的摘要，不并入、
    也不改写此前各次。旧版本的累积摘要读回时，此前各次的摘要为空串，内容已含在它里面。
    """

    folded_block_ids: tuple[str, ...] = Field(min_length=1)
    summary: str
    folded_at: float = Field(description="折叠时间的 Unix 时间戳（秒）")

    model_config = ConfigDict(frozen=True, extra="forbid")


def topic_folded_until(folds: Sequence[TopicFold]) -> int:
    """折叠到第几轮：全部折叠记录覆盖的交互数（折叠记录恰好覆盖交互记录的前缀）。"""
    return sum(len(fold.folded_block_ids) for fold in folds)


def topic_fold_summary(folds: Sequence[TopicFold]) -> str:
    """折叠摘要：全部折叠记录的摘要按折叠顺序拼接，空的跳过；没有折叠时为空串。"""
    return "\n\n".join(fold.summary for fold in folds if fold.summary)


class TopicData(BaseModel):
    """短期话题的读取值（不可变），由话题的日志依次套用每条记录组装而成。

    ``interactions`` 按接收顺序保存全部交互，只追加、不移除；``folds`` 是一次性沉淀写回的折叠
    记录。话题不提供折叠之后的视图：只有一次性生成读折叠摘要，它在沉淀任务里自己推出材料。

    四个“处理到第几轮”的位置都是交互记录的前缀长度：``interaction_count``（接收了几轮）、
    ``folded_until``、``recorded_until``（进展记录写到第几轮）与 ``settled_until``（已完成的沉淀
    覆盖到第几轮）。后三个不超过 ``interaction_count``、各自推进，都不切分材料：沉淀总是冻结全部
    交互与折叠记录，进展记录只决定下一条从哪写起。

    ``progress_record`` 只往后追加，与它之后还没整理的交互合起来回答话题进行到哪一步。
    ``topic_generated_memory_ids`` 随日志保存、退役后保留到日志删除，同一话题之后的写入与沉淀
    据此不改写、不复述它们。话题只命名一次，``named`` 之前的标题与摘要是建立时的。

    新值只以完整构造产生，构造校验不会被绕过。话题不携带 Agent 身份：来源由每个块的 ``turn.identity`` 记录，资源授权用归属与本次操作
    的发起者。
    """

    topic_id: str
    workspace_identity: WorkspaceIdentity

    topic_title: str
    topic_summary: str = ""

    interactions: tuple[LogicalBlock, ...] = Field(default_factory=tuple)

    folds: tuple[TopicFold, ...] = Field(default_factory=tuple)

    bindings: tuple[TopicAssetBinding, ...] = Field(default_factory=tuple)

    last_update: float
    model_used: str = ""

    settled_until: int = Field(default=0, ge=0)
    topic_generated_memory_ids: frozenset[str] = Field(
        default_factory=frozenset,
        description=(
            "本话题生成的正式记忆 ID：主动写入（WRITE/UPDATE）已结算到的，以及话题此前几次"
            "沉淀新建的；合并吸收了其中一条时改为保留的那条"
        ),
    )
    progress_record: tuple[TopicProgressEntry, ...] = Field(default_factory=tuple)
    named: bool = Field(default=False, description="话题是否已经命名，由话题的日志推出")

    model_config = ConfigDict(frozen=True, use_enum_values=False, extra="forbid")

    @field_serializer("topic_generated_memory_ids")
    def _serialize_topic_generated_memory_ids(self, ids: frozenset[str]) -> list[str]:
        # 排序输出：同一话题每次序列化的内容相同。
        return sorted(ids)

    @model_validator(mode="after")
    def _folds_cover_interaction_prefix(self) -> TopicData:
        """折叠记录依次拼接必须等于交互记录的开头，挡住错误的折叠（如被改动过的日志）。"""
        folded_ids = [block_id for fold in self.folds for block_id in fold.folded_block_ids]
        prefix_ids = [block.block_id for block in self.interactions[: len(folded_ids)]]
        if folded_ids != prefix_ids:
            raise ValueError("折叠记录必须依次覆盖交互记录的前缀")
        return self

    @model_validator(mode="after")
    def _settled_within_interactions(self) -> TopicData:
        """交互记录只追加，沉淀覆盖的交互数不会超过话题接收过的交互数。"""
        if self.settled_until > self.interaction_count:
            raise ValueError("沉淀覆盖的交互数不能超过交互记录的长度")
        return self

    @model_validator(mode="after")
    def _progress_record_covers_adjacent_turns(self) -> TopicData:
        """进展记录的每一条从上一条覆盖到的位置开始、覆盖至少一轮、不超过交互记录；指回的区间
        （首轮与末轮的标识、末轮最后一个事件的序号）必须与覆盖的交互一致。
        """
        start = 0
        for entry in self.progress_record:
            if not start < entry.covered_until <= len(self.interactions):
                raise ValueError("进展记录的一条必须从上一条之后开始，且不超过交互记录的长度")
            first = self.interactions[start].turn
            last = self.interactions[entry.covered_until - 1].turn
            if (entry.from_turn_id, entry.to_turn_id, entry.to_event_seq) != (
                first.turn_id,
                last.turn_id,
                last.turn_events[-1].sequence,
            ):
                raise ValueError("进展记录的一条指回的区间与它覆盖的交互不一致")
            start = entry.covered_until
        return self

    @property
    def interaction_count(self) -> int:
        """话题接收了几轮交互。"""
        return len(self.interactions)

    @property
    def folded_until(self) -> int:
        """折叠到第几轮：全部折叠记录覆盖的交互数。"""
        return topic_folded_until(self.folds)

    @property
    def recorded_until(self) -> int:
        """进展记录写到第几轮：最后一条的覆盖位置，还没有写过一条时为 0。"""
        return self.progress_record[-1].covered_until if self.progress_record else 0

    @property
    def total_tokens(self) -> int:
        """全部交互的 token 估算之和，话题池据此展示话题的大小；折叠不让它变小。"""
        return sum(block.total_tokens for block in self.interactions)

    @property
    def has_content(self) -> bool:
        """是否接收过交互，即是否有可参与路由与生命周期判断的内容。"""
        return bool(self.interactions)

    @property
    def is_empty(self) -> bool:
        """Topic 是否真正为空：没有接收过任何交互。"""
        return not self.has_content

    @property
    def has_unsettled_interactions(self) -> bool:
        """最近一次沉淀之后是否接收过新的交互；没有接收过交互的话题为假。"""
        return self.interaction_count > self.settled_until

    def recent_blocks(self, limit: int) -> tuple[LogicalBlock, ...]:
        """交互记录中最近 ``limit`` 轮的原文，不受折叠影响。"""
        if limit <= 0:
            return ()
        return self.interactions[-limit:]

    def to_topic_snapshot(self) -> TopicSnapshot:
        last_turn = None
        if self.interactions:
            last_block = self.interactions[-1]
            last_turn = TopicLastTurn(
                user=last_block.user_message,
                assistant=last_block.reply_text,
            )
        first_excerpt = max(self.recorded_until, self.interaction_count - UNRECORDED_TURN_EXCERPTS)
        unrecorded_turns = tuple(
            _turn_excerpt(index + 1, block)
            for index, block in enumerate(self.interactions[first_excerpt:], start=first_excerpt)
        )
        # 最后一轮的节选不取自未整理轮次：进展记录覆盖到最后一轮时那里为空，最后一轮却仍在。
        last_turn_excerpt = (
            _turn_excerpt(self.interaction_count, self.interactions[-1])
            if self.interactions
            else None
        )
        return TopicSnapshot(
            topic_id=self.topic_id,
            workspace_identity=self.workspace_identity,
            topic_title=self.topic_title,
            topic_summary=self.topic_summary,
            last_turn=last_turn,
            total_tokens=self.total_tokens,
            block_count=self.interaction_count,
            model_used=self.model_used,
            last_update=self.last_update,
            has_unsettled_interactions=self.has_unsettled_interactions,
            progress_record=self.progress_record,
            unrecorded_turn_count=self.interaction_count - self.recorded_until,
            unrecorded_turns=unrecorded_turns,
            last_turn_excerpt=last_turn_excerpt,
        )


def _turn_excerpt(turn_number: int, block: LogicalBlock) -> TopicTurnExcerpt:
    """一轮的节选：用户消息与最后一条助手消息各从开头截到话题池节选的长度。"""
    return TopicTurnExcerpt(
        turn_number=turn_number,
        user=topic_excerpt(block.user_message),
        assistant=topic_excerpt(final_assistant_message(block.turn_events)),
    )


# 话题的读取目标，与记忆 alias 共用读取入口。``topic:<话题 id>`` 是系统签发的话题句柄，读它即打开
# 话题；``#browse:<首轮>-<末轮>`` 浏览这几轮的节选，``#raw:<轮号>`` 展开一轮的原文，
# ``#raw:<轮号>:e<事件序号>`` 只读其中一个事件；首末相同时只写一个轮号。目标只用于定位，每次读取都
# 另行授权。记忆 alias 不得以这个前缀开头。
TOPIC_HANDLE_PREFIX = "topic:"

# 这个会话这一轮所在的话题：读取时先为这一轮确定话题，再换成真实句柄。它由 agent 写出，不是
# 话题 id 句柄（话题 id 是 uuid 字符串，不会是 ``current``），也不能附加读法或范围。
CURRENT_TOPIC_HANDLE = "topic:current"

type TopicReadMode = Literal["open", "browse", "raw"]
# 读取目标解析失败的原因：写法不对，或是已经不再提供的进展条目句柄（``topic:<id>#<n>``）。
type TopicTargetProblem = Literal["malformed", "progress_entry"]

# 轮号是十进制 ASCII 数字，不带符号与前导零；事件序号是原记录中的非负整数，同样不带前导零。
# 关键字区分大小写，目标内部不插空格。
_TURN = r"[1-9][0-9]*"
_SEQUENCE = r"0|[1-9][0-9]*"
_TOPIC_TARGET = re.compile(
    rf"topic:([^#\s]+)(?:#(browse|raw):({_TURN})(?:-({_TURN}))?(?::e({_SEQUENCE}))?)?"
)
_PROGRESS_ENTRY = re.compile(rf"topic:[^#\s]+#{_TURN}")
_CURRENT_TOPIC_ID = CURRENT_TOPIC_HANDLE.removeprefix(TOPIC_HANDLE_PREFIX)


class TopicReadTarget(BaseModel):
    """一次话题读取的目标：具体话题、读法、范围与事件。

    打开（``open``）读话题概况与最近几轮，没有范围；浏览（``browse``）读首末两轮之间各轮的节选；
    原文（``raw``）展开一轮的事件，给出 ``event`` 时只读这一轮中原序号为它的事件。轮次是话题时间线上
    从 1 起的位置，首末都含，单轮时首末相同；事件序号沿用原记录，可以从任意值开始、可以有缺口。
    位置只追加、不移动，同一目标之后再读仍指向同样的材料。
    """

    topic_id: str = Field(min_length=1)
    mode: TopicReadMode
    first: int | None = Field(default=None, ge=1)
    last: int | None = Field(default=None, ge=1)
    event: int | None = Field(default=None, ge=0)

    model_config = ConfigDict(frozen=True, extra="forbid")

    @model_validator(mode="after")
    def _check_range(self) -> TopicReadTarget:
        if self.mode == "open":
            if self.first is not None or self.last is not None or self.event is not None:
                raise ValueError("opening a topic takes no turn range or event")
            return self
        if self.first is None or self.last is None or self.first > self.last:
            raise ValueError("a turn range needs a first turn not after the last turn")
        if self.event is not None and (self.mode != "raw" or self.first != self.last):
            raise ValueError("an event can only be read within the original text of one turn")
        return self


def parse_topic_target(text: str) -> TopicReadTarget | TopicTargetProblem:
    """按完整写法解析话题读取目标；不合写法时交回原因，不猜测、不回退到记忆 alias。

    ``topic:current`` 不是具体话题，同样是写法不对：它在读取之前由确定话题的回调换成真实句柄，
    换不成时读不到。倒置的范围与浏览中指定事件是写法不对；首末相同的范围合法。原文按单轮展开，
    跨轮的原文范围同样是写法不对。
    """
    match = _TOPIC_TARGET.fullmatch(text)
    if match is None or match.group(1) == _CURRENT_TOPIC_ID:
        return "progress_entry" if _PROGRESS_ENTRY.fullmatch(text) else "malformed"
    topic_id, mode, first, last, event = match.groups()
    if mode is None:
        return TopicReadTarget(topic_id=topic_id, mode="open")
    first_turn = int(first)
    last_turn = first_turn if last is None else int(last)
    if first_turn > last_turn or (mode == "raw" and first_turn != last_turn):
        return "malformed"
    if event is not None and mode != "raw":
        return "malformed"
    return TopicReadTarget(
        topic_id=topic_id,
        mode="raw" if mode == "raw" else "browse",
        first=first_turn,
        last=last_turn,
        event=None if event is None else int(event),
    )


def format_topic_target(target: TopicReadTarget) -> str:
    """读取目标的规范写法，与 ``parse_topic_target`` 互逆；首末相同的范围写成单轮。"""
    handle = f"{TOPIC_HANDLE_PREFIX}{target.topic_id}"
    if target.mode == "open":
        return handle
    span = str(target.first) if target.first == target.last else f"{target.first}-{target.last}"
    event = "" if target.event is None else f":e{target.event}"
    return f"{handle}#{target.mode}:{span}{event}"


@dataclass(frozen=True)
class TopicReading:
    """按一个读取目标取得的话题历史：目标、取材时的话题概况，与取回的材料。

    打开、浏览与读整轮时，材料是取回的整轮交互：按位置递增、首尾相接，它们的位置就是实际取回的
    范围；一次取材有上限，浏览较长的范围时只取回开头一段。只读一个事件时，材料是选出的事件与同一轮
    中下一个事件的原序号（没有下一个时为空），不另构造只剩一个事件的交互。概况在取材之前取得，之后的
    追加、换出与改名不改变这次读取。只有打开允许没有材料（空话题）；其余读法没有材料表示指定的轮次
    或事件不在话题中。
    """

    target: TopicReadTarget
    overview: TopicOverview
    interactions: tuple[TopicInteraction, ...] = ()
    event: TurnEvent | None = None
    next_event: int | None = None

    @property
    def has_material(self) -> bool:
        """是否取回了交互或事件。"""
        return bool(self.interactions) or self.event is not None


__all__ = [
    "CURRENT_TOPIC_HANDLE",
    "TOPIC_HANDLE_PREFIX",
    "UNNAMED_TOPIC_TITLE",
    "LogicalBlock",
    "Topic",
    "TopicData",
    "TopicFold",
    "TopicInteraction",
    "TopicLastTurn",
    "TopicOverview",
    "TopicProgressEntry",
    "TopicReadMode",
    "TopicReadTarget",
    "TopicReading",
    "TopicRecentInteractions",
    "TopicSnapshot",
    "TopicTargetProblem",
    "TopicTurnExcerpt",
    "format_topic_target",
    "parse_topic_target",
    "topic_excerpt",
    "topic_fold_summary",
    "topic_folded_until",
]
