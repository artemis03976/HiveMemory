"""话题日志的记录与套用函数。

每个话题是一条只追加的日志，话题上发生的每件事各记一条；``TopicData`` 是依次套用这些记录得到的
读取值。运行时写入与启动重放用同一组套用函数，读回的值因此与写入时内存中的相同。

套用函数是纯的：时间取记录的 ``at``；以完整构造产生新值，``TopicData`` 的构造校验照常生效。
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    field_serializer,
    model_validator,
)

from hivememory.core.models import (
    LogicalBlock,
    TopicAssetBinding,
    TopicData,
    TopicFold,
    TopicProgressEntry,
    WorkspaceAssetRef,
    WorkspaceIdentity,
)
from hivememory.engines.perception.models import TriggerReason

# 话题建立时的标题：话题被命名之前都叫这个名字。
UNNAMED_TOPIC_TITLE = "新建话题"


class TopicCreatedRecord(BaseModel):
    """话题的第一条记录：格式版本、Workspace 归属，以及命名之前的标题与展示摘要。

    话题 ID 是日志的文件名，不写在记录里。日志格式改变时递增 ``format_version``；不认识的版本
    使整个日志读不回。
    """

    kind: Literal["created"] = "created"
    at: float = Field(description="建立话题的 Unix 时间戳（秒）")
    format_version: Literal[1] = 1
    workspace_identity: WorkspaceIdentity
    topic_title: str
    topic_summary: str = ""

    model_config = ConfigDict(frozen=True, extra="forbid")


class TopicInteractionRecord(BaseModel):
    """话题接收的一轮交互，以及这一轮实际使用的附件引用与模型名。"""

    kind: Literal["interaction"] = "interaction"
    at: float = Field(description="接收这一轮的 Unix 时间戳（秒）")
    block: LogicalBlock
    asset_refs: tuple[WorkspaceAssetRef, ...] = ()
    interaction_id: str | None = None
    model_used: str | None = None

    model_config = ConfigDict(frozen=True, extra="forbid")

    @model_validator(mode="after")
    def _asset_refs_need_interaction_id(self) -> TopicInteractionRecord:
        """附件绑定记下首次使用它的交互，没有交互标识就无从记起。"""
        if self.asset_refs and not self.interaction_id:
            raise ValueError("建立 asset binding 必须携带 interaction_id")
        return self


class TopicFoldRecord(BaseModel):
    """一次折叠：被折叠的块（从当时的折叠位置开始）与这一次的摘要。

    旧版本的记录没有 ``covers_earlier_folds``，读回取缺省的真：那时存的是并入此前各次折叠的
    累积摘要。现在写下的为假。
    """

    kind: Literal["fold"] = "fold"
    at: float = Field(description="折叠的 Unix 时间戳（秒）")
    folded_block_ids: tuple[str, ...] = Field(min_length=1)
    summary: str
    covers_earlier_folds: bool = Field(
        default=True,
        description="摘要是否已经并入此前各次折叠的内容；为真时套用它会清空此前各次折叠的摘要",
    )

    model_config = ConfigDict(frozen=True, extra="forbid")


class TopicSettledRecord(BaseModel):
    """一次沉淀完成：``interaction_count`` 套用后即 ``settled_until``（字段名属于日志格式，不改）。

    完成时才记，不在接纳时记：接纳后进程退出会丢掉生成，进度停在上一次完成处，重启后再沉淀。
    """

    kind: Literal["settled"] = "settled"
    at: float = Field(description="沉淀完成的 Unix 时间戳（秒）")
    interaction_count: int = Field(ge=0)

    model_config = ConfigDict(frozen=True, extra="forbid")


class TopicGeneratedMemoriesRecord(BaseModel):
    """一次生成执行之后本话题新写下的记忆，以及合并的改指（被吸收的 → 保留的）。"""

    kind: Literal["generated_memories"] = "generated_memories"
    at: float = Field(description="记下生成的记忆的 Unix 时间戳（秒）")
    generated: frozenset[str] = frozenset()
    absorbed_into: dict[str, str] = Field(default_factory=dict)

    model_config = ConfigDict(frozen=True, extra="forbid")

    @field_serializer("generated")
    def _serialize_generated(self, ids: frozenset[str]) -> list[str]:
        # 排序输出：同样的写入每次写出同样的一行。
        return sorted(ids)


class TopicProgressEntryRecord(BaseModel):
    """进展记录的一条：正文、指回原文的区间与覆盖到的位置；写下的时间取记录的 ``at``。"""

    kind: Literal["progress_entry"] = "progress_entry"
    at: float = Field(description="写下这一条的 Unix 时间戳（秒）")
    text: str
    from_turn_id: str
    to_turn_id: str
    to_event_seq: int = Field(ge=0)
    covered_until: int = Field(ge=1)

    model_config = ConfigDict(frozen=True, extra="forbid")


class TopicNamedRecord(BaseModel):
    """话题的命名：标题与一句话摘要。话题只命名一次；有多条时读回以最近一条为准。"""

    kind: Literal["named"] = "named"
    at: float = Field(description="写下命名的 Unix 时间戳（秒）")
    topic_title: str
    topic_summary: str

    model_config = ConfigDict(frozen=True, extra="forbid")


class TopicRetiredRecord(BaseModel):
    """话题退役，离开话题池；``reason`` 留着，重启时重新发起的最后一次沉淀带着原来的原因。"""

    kind: Literal["retired"] = "retired"
    at: float = Field(description="退役的 Unix 时间戳（秒）")
    reason: TriggerReason

    model_config = ConfigDict(frozen=True, extra="forbid")


type TopicLogRecord = Annotated[
    TopicCreatedRecord
    | TopicInteractionRecord
    | TopicFoldRecord
    | TopicSettledRecord
    | TopicGeneratedMemoriesRecord
    | TopicProgressEntryRecord
    | TopicNamedRecord
    | TopicRetiredRecord,
    Field(discriminator="kind"),
]

_RECORD_ADAPTER: TypeAdapter[TopicLogRecord] = TypeAdapter(TopicLogRecord)


def encode_topic_record(record: TopicLogRecord) -> bytes:
    """把一条记录编码为日志中的一行（不含换行）。

    文本中有不能编码为 UTF-8 的字符（例如半个代理对）时抛出 ``ValueError``，什么都不写。
    """
    return record.model_dump_json().encode("utf-8")


def decode_topic_record(line: bytes) -> TopicLogRecord:
    """解码日志中的一行；不是合法的 JSON、字段或取值不合格时抛出 ``ValueError``。"""
    return _RECORD_ADAPTER.validate_json(line)


def topic_from_created(topic_id: str, record: TopicCreatedRecord) -> TopicData:
    """由第一条记录建立话题的读取值：没有交互、折叠与写入。

    标题不是 ``UNNAMED_TOPIC_TITLE`` 的算已经命名：旧版本建立话题时由话题路由写下标题，不再命名。
    """
    return TopicData(
        topic_id=topic_id,
        workspace_identity=record.workspace_identity,
        topic_title=record.topic_title,
        topic_summary=record.topic_summary,
        named=record.topic_title != UNNAMED_TOPIC_TITLE,
        last_update=record.at,
    )


def apply_interaction(topic: TopicData, record: TopicInteractionRecord) -> TopicData:
    """把一轮交互追加到交互记录末尾；附件以 ``asset_id`` 幂等绑定。"""
    bindings = list(topic.bindings)
    bound_ids = {binding.asset_id for binding in bindings}
    for asset_ref in record.asset_refs:
        if asset_ref.asset_id in bound_ids:
            continue
        assert record.interaction_id is not None  # 带附件引用的记录由校验保证带交互标识
        bindings.append(
            TopicAssetBinding(
                asset_ref=asset_ref,
                first_bound_interaction_id=record.interaction_id,
                bound_at=datetime.fromtimestamp(record.at),
            )
        )
        bound_ids.add(asset_ref.asset_id)
    # 以完整构造产生新值：model_copy(update=...) 不运行校验器。
    return TopicData.model_validate(
        {
            **dict(topic),
            "interactions": (*topic.interactions, record.block),
            "bindings": tuple(bindings),
            "last_update": record.at,
            "model_used": record.model_used or topic.model_used,
        }
    )


def apply_fold(topic: TopicData, record: TopicFoldRecord) -> TopicData:
    """追加一条折叠记录，不移除交互；被折叠的块不从当前折叠位置开始时构造校验失败。

    旧版本的累积摘要套用时把此前各条的摘要清为空串，拼接出的折叠摘要因此与旧版本相同，之后的
    折叠接在后面；日志本身不改写。
    """
    earlier = topic.folds
    if record.covers_earlier_folds:
        earlier = tuple(
            TopicFold(folded_block_ids=fold.folded_block_ids, summary="", folded_at=fold.folded_at)
            for fold in earlier
        )
    fold = TopicFold(
        folded_block_ids=record.folded_block_ids, summary=record.summary, folded_at=record.at
    )
    return TopicData.model_validate(
        {**dict(topic), "folds": (*earlier, fold), "last_update": record.at}
    )


def apply_settled(topic: TopicData, record: TopicSettledRecord) -> TopicData:
    """推进沉淀进度，只往前；不改内容与最近写入时间（沉淀不是一次写入）。

    用户取消排队中的沉淀时完成顺序可能颠倒，较早的沉淀后完成也不会把进度拉回去。
    """
    settled_until = max(topic.settled_until, record.interaction_count)
    return TopicData.model_validate({**dict(topic), "settled_until": settled_until})


def apply_generated_memories(topic: TopicData, record: TopicGeneratedMemoriesRecord) -> TopicData:
    """记下本话题新写下的记忆；记录中被合并吸收的记忆改为保留的那条。只改这份记录。"""
    recorded = set(topic.topic_generated_memory_ids)
    for absorbed, retained in record.absorbed_into.items():
        if absorbed in recorded:
            recorded.discard(absorbed)
            recorded.add(retained)
    recorded.update(record.generated)
    return TopicData.model_validate(
        {**dict(topic), "topic_generated_memory_ids": frozenset(recorded)}
    )


def apply_progress_entry(topic: TopicData, record: TopicProgressEntryRecord) -> TopicData:
    """在进展记录末尾追加一条；不改写已有条目，也不改最近写入时间（不是话题接收的一次写入）。

    这一条须从当前覆盖到的位置开始、覆盖至少一轮且不超过交互数，否则构造校验失败。
    """
    entry = TopicProgressEntry(
        text=record.text,
        from_turn_id=record.from_turn_id,
        to_turn_id=record.to_turn_id,
        to_event_seq=record.to_event_seq,
        covered_until=record.covered_until,
        written_at=record.at,
    )
    return TopicData.model_validate(
        {**dict(topic), "progress_record": (*topic.progress_record, entry)}
    )


def apply_named(topic: TopicData, record: TopicNamedRecord) -> TopicData:
    """以命名替换标题与摘要，话题从此算已经命名；不改最近写入时间（不是一次写入）。"""
    return TopicData.model_validate(
        {
            **dict(topic),
            "topic_title": record.topic_title,
            "topic_summary": record.topic_summary,
            "named": True,
        }
    )


def replay_topic_log(
    topic_id: str, records: Sequence[TopicLogRecord]
) -> tuple[TopicData, TopicRetiredRecord | None]:
    """依次套用一个话题的全部记录，返回读取值与退役记录（没有退役时为 ``None``）。

    日志必须以 ``created`` 开头、之后不再出现；不满足时，或套用时构造校验失败，抛出
    ``ValueError``。
    """
    if not records or not isinstance(records[0], TopicCreatedRecord):
        raise ValueError("话题日志必须以 created 记录开头")
    topic = topic_from_created(topic_id, records[0])
    retired: TopicRetiredRecord | None = None
    for record in records[1:]:
        match record:
            case TopicCreatedRecord():
                raise ValueError("created 记录只能是话题日志的第一条")
            case TopicInteractionRecord():
                topic = apply_interaction(topic, record)
            case TopicFoldRecord():
                topic = apply_fold(topic, record)
            case TopicSettledRecord():
                topic = apply_settled(topic, record)
            case TopicGeneratedMemoriesRecord():
                topic = apply_generated_memories(topic, record)
            case TopicProgressEntryRecord():
                topic = apply_progress_entry(topic, record)
            case TopicNamedRecord():
                topic = apply_named(topic, record)
            case TopicRetiredRecord():
                retired = record
    return topic, retired


__all__ = [
    "TopicCreatedRecord",
    "TopicFoldRecord",
    "TopicInteractionRecord",
    "TopicLogRecord",
    "TopicNamedRecord",
    "TopicProgressEntryRecord",
    "TopicRetiredRecord",
    "TopicSettledRecord",
    "TopicGeneratedMemoriesRecord",
    "UNNAMED_TOPIC_TITLE",
    "apply_fold",
    "apply_interaction",
    "apply_named",
    "apply_progress_entry",
    "apply_settled",
    "apply_generated_memories",
    "decode_topic_record",
    "encode_topic_record",
    "replay_topic_log",
    "topic_from_created",
]
