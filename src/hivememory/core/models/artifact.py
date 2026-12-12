"""
Artifact 数据模型 - 数据持久化与溯源层

Memory 相关 Artifact（memory_creation / memory_version）自 schema "2" 起使用
结构化 ``MemoryProvenance`` 与完整原子 JSON 快照；旧 schema "1" 记录只读保留，
不由新写入产生。Interaction/Document Artifact 布局保持不变。
"""

from collections.abc import Mapping
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from hivememory.core.models.identity import ActorIdentity
from hivememory.core.models.interaction import InteractionOutcome
from hivememory.core.models.provenance import MemoryProvenance
from hivememory.core.models.workspace import WorkspaceIdentity
from hivememory.utils.time import require_utc, utc_now

if TYPE_CHECKING:
    from hivememory.core.models.memory import MemoryAtom


class ArtifactType(str, Enum):
    INTERACTION = "interaction"
    DOCUMENT = "document"
    MEMORY_CREATION = "memory_creation"
    MEMORY_VERSION = "memory_version"


# 完整 MemoryAtom canonical JSON 快照必须携带的顶层键。
_MEMORY_SNAPSHOT_REQUIRED_KEYS = ("schema_version", "id", "meta", "index", "payload")
# 已从 MemoryAtom 删除、但删除之前写下的快照都带着的字段：版本快照是只追加的历史，
# 这些快照仍要按 schema 解码，所以它们不算未知字段。Agent Profile 移出记忆库之后，
# ``payload.agent_config`` 不再有值，旧快照里多为 ``null``；``relations`` 是从未被读写的
# 预留关系层，旧快照里是三个空列表。
_REMOVED_SNAPSHOT_FIELDS = frozenset({"payload.agent_config", "relations"})


def validate_memory_atom_snapshot(snapshot: Mapping[str, Any]) -> "MemoryAtom":
    """校验完整 MemoryAtom canonical JSON 快照，返回解码后的原子。

    快照必须是携带 schema "2.1"、能按 MemoryAtom 完整校验的 JSON 对象；缺失
    必需键、任一层级的未知字段、未知 schema 或不是对象都直接拒绝，不允许
    裁剪原子、占位结构或旧布局伪装成完整快照。
    """
    if not isinstance(snapshot, Mapping):
        raise ValueError("Memory 快照必须是完整 MemoryAtom 的 JSON 对象")
    missing = [key for key in _MEMORY_SNAPSHOT_REQUIRED_KEYS if snapshot.get(key) is None]
    if missing:
        raise ValueError(f"Memory 快照缺少必需顶层键: {missing}")
    if snapshot["schema_version"] != "2.1":
        raise ValueError(
            f"Memory 快照内嵌 schema 必须是 '2.1'，收到: {snapshot['schema_version']!r}"
        )

    # 延迟导入：memory 模块在导入期依赖本模块（ArtifactRef/MemoryEventLog）。
    from hivememory.core.models.memory import MemoryAtom

    try:
        atom = MemoryAtom.model_validate(snapshot)
    except ValidationError as exc:
        raise ValueError(f"Memory 快照不是有效的完整 MemoryAtom: {exc}") from exc
    unknown = _find_unknown_key(snapshot, atom.model_dump(mode="json"), path="")
    if unknown is not None:
        raise ValueError(f"Memory 快照包含 MemoryAtom 之外的未知字段: {unknown}")
    return atom


def _find_unknown_key(raw: Any, canonical: Any, *, path: str) -> str | None:
    """返回 ``raw`` 中 canonical 序列化结果不存在的第一个字段路径。

    只比较键集合，不比较值；嵌套模型的 ``extra="ignore"`` 因此不能静默吞掉
    旧布局字段（如 ``payload.artifacts.agent_config``）。``_REMOVED_SNAPSHOT_FIELDS``
    中的字段除外。
    """
    if isinstance(raw, Mapping) and isinstance(canonical, Mapping):
        for key, value in raw.items():
            child = f"{path}.{key}" if path else str(key)
            if child in _REMOVED_SNAPSHOT_FIELDS:
                continue
            if key not in canonical:
                return child
            found = _find_unknown_key(value, canonical[key], path=child)
            if found is not None:
                return found
    elif isinstance(raw, list) and isinstance(canonical, list) and len(raw) == len(canonical):
        for index, (item, canonical_item) in enumerate(zip(raw, canonical, strict=True)):
            found = _find_unknown_key(item, canonical_item, path=f"{path}[{index}]")
            if found is not None:
                return found
    return None


def _require_snapshot_identity(
    atom: "MemoryAtom",
    *,
    memory_id: str,
    workspace_identity: WorkspaceIdentity,
    field: str,
) -> None:
    """版本记录与内嵌原子必须同属一个 memory ID 与 Workspace。"""
    if str(atom.id) != memory_id:
        raise ValueError(f"{field}.id={atom.id} 与版本记录 memory_id={memory_id!r} 不一致")
    if atom.workspace_identity != workspace_identity:
        raise ValueError(f"{field} 的 Workspace 归属与版本记录不一致")


def snapshot_memory_atom(memory: "MemoryAtom") -> dict[str, Any]:
    """生成完整 MemoryAtom 的 canonical JSON 快照。

    快照即捕获时点的完整原子序列化结果，写入历史后不可变，
    后续状态变化不回写快照。原子字段在构造与赋值时已由模型校验；快照 dict
    进入持久化历史时，再由 ``MemoryVersionArtifact`` 统一按
    :func:`validate_memory_atom_snapshot` 校验，此处不重复执行。
    """
    return memory.model_dump(mode="json")


class WorkspaceArtifactKey(BaseModel):
    """Artifact 在存储层使用的 owner/workspace/ID 复合资源键。"""

    workspace_identity: WorkspaceIdentity
    artifact_id: str = Field(min_length=1)

    model_config = ConfigDict(frozen=True)


# ============ 轻量引用 ============


class ArtifactRef(BaseModel):
    """Artifact 轻量引用指针 - 存储在 MemoryAtom.payload.artifacts.refs 中"""

    artifact_id: str = Field(min_length=1)
    artifact_type: ArtifactType

    workspace_identity: WorkspaceIdentity

    uri: str = Field(default="", description="文件系统路径或远程 URI")
    sha256: str = ""

    created_at: datetime = Field(default_factory=utc_now)

    summary: str = ""

    @field_validator("created_at")
    @classmethod
    def _require_utc(cls, value: datetime) -> datetime:
        """引用时间是持久化业务时间，必须 timezone-aware 并规范化为 UTC。"""
        return require_utc(value)

    model_config = ConfigDict(extra="ignore", frozen=True)


# ============ 基础模型 ============


class BaseArtifact(BaseModel):
    """所有 Artifact 共有元数据。写入后不再修改（append-only）。

    资产归属由 ``workspace_identity`` 单一表达：Artifact 是 Workspace 资产，
    不存在 Agent owner 语义；来源 provenance 按具体 Artifact 类型定义字段。
    """

    artifact_id: str = Field(default_factory=lambda: f"art_{uuid4().hex}", min_length=1)
    artifact_type: ArtifactType

    schema_version: str = "1"
    created_at: datetime = Field(default_factory=utc_now)
    content_hash: str | None = None  # 由 ArtifactStore 在写入时填充

    workspace_identity: WorkspaceIdentity

    title: str = ""
    summary: str = ""

    @field_validator("created_at")
    @classmethod
    def _require_utc(cls, value: datetime) -> datetime:
        """Artifact 创建时间是持久化业务时间，必须 timezone-aware 并规范化为 UTC。"""
        return require_utc(value)

    model_config = ConfigDict(extra="ignore")


# ============ InteractionArtifact ============


class InteractionTurnSnapshot(BaseModel):
    """单轮交互快照 - 原始 LogicalBlock.turn 的 JSON 冻结视图。

    不包含任何记忆归属信息（memory_id / alias / source_intent / capture_policy），
    仅保留交互本身的内容真相：本轮事件集，以及块标识、时间、来源身份与结局。
    问答正文与生成材料都由事件按当时的截断配置复现，不另存。

    执行者身份由单一 ``actor_identity`` 字段承载，不平铺
    user_id / agent_id / team_id 三元组；历史平铺 JSON 的读取升级分支已随
    legacy 数据迁移完成而删除，缺少 ``actor_identity`` 的旧记录 fail closed，
    由迁移工具的 canonical replacement 处理。
    """

    block_id: str
    turn_id: str
    created_at: float | None = None

    actor_identity: ActorIdentity
    outcome: InteractionOutcome

    # 使用 dict 快照而非强类型对象，避免 runtime 模型变更时破坏 artifact 读取
    turn_events: list[dict[str, Any]] = Field(default_factory=list)

    model_config = ConfigDict(extra="ignore")


class InteractionFoldSnapshot(BaseModel):
    """一次话题折叠的冻结视图：被折叠的块标识、折叠后的摘要与折叠时间。

    与 ``InteractionTurnSnapshot`` 一样独立于运行时的话题模型，运行时模型变更
    不破坏已有 Artifact 的读取。
    """

    folded_block_ids: list[str]
    summary: str
    folded_at: float

    model_config = ConfigDict(extra="ignore")


class InteractionArtifact(BaseArtifact):
    """话题原始交互 Artifact - 不内嵌归属 memory 信息。

    话题结算捕获的 ``turns`` 覆盖话题接收到的全部轮次（包括已折叠的轮次），
    ``folds`` 按顺序记录话题的每次折叠；主动生成捕获的只有最近的轮次，没有
    折叠记录。``folds`` 只追加不改名，缺少该字段的旧文件读作空列表。
    """

    artifact_type: Literal[ArtifactType.INTERACTION] = ArtifactType.INTERACTION

    topic_id: str
    topic_title: str = ""
    topic_summary: str = ""

    turns: list[InteractionTurnSnapshot] = Field(default_factory=list)
    folds: list[InteractionFoldSnapshot] = Field(default_factory=list)
    captured_at: datetime = Field(default_factory=utc_now)

    @field_validator("captured_at")
    @classmethod
    def _require_utc(cls, value: datetime) -> datetime:
        """交互捕获时间是持久化业务时间，必须 timezone-aware 并规范化为 UTC。"""
        return require_utc(value)


# ============ DocumentArtifact ============


class DocumentLocator(BaseModel):
    """文档定位符 - 精确指向文档内的位置"""

    page: int | None = None
    heading_path: list[str] = Field(default_factory=list)
    section: str | None = None
    line_start: int | None = None
    line_end: int | None = None
    char_start: int | None = None
    char_end: int | None = None
    quote: str | None = None

    model_config = ConfigDict(extra="ignore")


DocumentSourceType = Literal["url", "file", "pdf", "markdown", "html", "repo", "unknown"]


class DocumentArtifact(BaseArtifact):
    """外部文档引用快照（point-in-time citation）- 写入后不可变。"""

    artifact_type: Literal[ArtifactType.DOCUMENT] = ArtifactType.DOCUMENT

    source_type: DocumentSourceType = "unknown"
    source_uri: str | None = None
    canonical_uri: str | None = None
    mime_type: str | None = None
    retrieved_at: datetime | None = None
    etag: str | None = None
    last_modified: str | None = None

    locators: list[DocumentLocator] = Field(default_factory=list)
    snapshot_uri: str | None = None  # 原始内容快照的物理存储地址
    snapshot_hash: str | None = None  # 快照内容 sha256
    extracted_text_uri: str | None = None  # 提取后纯文本的物理存储地址

    @field_validator("retrieved_at")
    @classmethod
    def _require_utc_optional(cls, value: datetime | None) -> datetime | None:
        """取回时间是持久化业务时间；缺失保持 None，存在时必须为 UTC-aware。"""
        if value is None:
            return None
        return require_utc(value)


# ============ MemoryCreationArtifact / MemoryVersionArtifact ============


class CitedSegment(BaseModel):
    """一版记忆引用的一段交互：轮次标识加这一轮中首尾都包含在内的事件序号区间。

    轮次标识跨交互快照唯一，被引用的轮次就在同一份版本记录 ``source_artifacts``
    指向的交互快照中，引用因此不依赖取自哪份快照。区间在生成时由模型引用的段
    换算得到，此后切段规则调整也不改变已保存的引用。
    """

    turn_id: str
    first_sequence: int
    last_sequence: int

    model_config = ConfigDict(frozen=True, extra="ignore")


class MemoryInputRef(BaseModel):
    """记忆输入引用 - 记录生成时引用了哪些已有记忆"""

    memory_id: str
    alias: str | None = None
    title: str | None = None
    version: int | None = None
    used_as: Literal["context", "citation", "update_target"] = "context"

    model_config = ConfigDict(extra="ignore")


class MemoryCreationArtifact(BaseArtifact):
    """记忆创建 Artifact - genesis record，一旦写入不再更新。

    不保存 alias / title / tags 等可变字段，这些由 initial_version_ref 所指向的
    MemoryVersionArtifact(v1).snapshot_after 持有。

    schema "2" 起来源 provenance 复用 core 的 ``MemoryProvenance`` 结构化值：
    ``source_agent_id`` 记录操作来源（SETTLE 等没有具体 Agent 的操作使用保留
    ``SYSTEM_AGENT_ID``），``contributing_agent_ids`` 记录实际贡献内容的集合。
    """

    artifact_type: Literal[ArtifactType.MEMORY_CREATION] = ArtifactType.MEMORY_CREATION

    schema_version: Literal["2"] = "2"

    memory_id: str = ""
    source_intent: Literal["ARCHIVE", "WRITE", "IMPORT", "MANUAL", "SYSTEM"] = "WRITE"
    provenance: MemoryProvenance

    generation_view: dict[str, Any] = Field(default_factory=dict)  # GenerationContext.model_dump()
    source_artifacts: list[ArtifactRef] = Field(default_factory=list)
    source_memory_refs: list[MemoryInputRef] = Field(default_factory=list)
    initial_version_ref: ArtifactRef | None = None  # 指向 MemoryVersionArtifact(v1)


class MemoryVersionArtifact(BaseArtifact):
    """记忆版本快照 - 完整状态快照链（类似 git commit）。

    v1 对应初始创建状态（update_source="CREATE"，snapshot_before=None）。
    schema "2" 起 snapshot_before/after 直接嵌入捕获时完整 MemoryAtom 的
    canonical JSON 对象（经 :func:`validate_memory_atom_snapshot` 约束），
    不再使用裁剪型快照模型；内嵌 Memory 的 schema ("2.1") 与本 Artifact 的
    schema ("2") 独立演进。

    来源 provenance 复用 core 的 ``MemoryProvenance``；版本更新保留已有来源
    事实，不引入 Agent owner 语义。

    ``cited_segments`` 是生成这一版的模型引用的交互段：被动新建、主动写入新建
    与修订时写入，模型没有引用、引用不合格或退回草稿与追加修订时为空；合并与
    手动编辑没有交互材料，同样为空。它只留在版本记录中，不进入记忆原子与
    ``ArtifactRef``。缺少该字段的旧记录读作空列表。
    """

    artifact_type: Literal[ArtifactType.MEMORY_VERSION] = ArtifactType.MEMORY_VERSION

    schema_version: Literal["2"] = "2"

    memory_id: str = ""
    version_number: int = Field(default=1, ge=1)
    update_source: Literal["CREATE", "UPDATE", "MERGE", "MANUAL_EDIT", "SYSTEM_REWRITE"] = "CREATE"
    provenance: MemoryProvenance

    snapshot_before: dict[str, Any] | None = None  # v1 时为 None
    snapshot_after: dict[str, Any]

    changelog: str | None = None
    source_artifacts: list[ArtifactRef] = Field(default_factory=list)
    source_memory_refs: list[MemoryInputRef] = Field(default_factory=list)
    cited_segments: list[CitedSegment] = Field(default_factory=list)
    changed_at: datetime = Field(default_factory=utc_now)

    @field_validator("changed_at")
    @classmethod
    def _require_utc(cls, value: datetime) -> datetime:
        """版本捕获时间是持久化业务时间，必须 timezone-aware 并规范化为 UTC。"""
        return require_utc(value)

    @model_validator(mode="after")
    def _validate_snapshots(self) -> "MemoryVersionArtifact":
        """快照必须是完整原子 JSON 且与记录一致；v1 不允许携带 before。

        ``version_number`` 等于 ``snapshot_after.meta.version``，
        前后快照与记录同属一个 memory ID 与 Workspace，before 早于本版本。
        """
        after = validate_memory_atom_snapshot(self.snapshot_after)
        _require_snapshot_identity(
            after,
            memory_id=self.memory_id,
            workspace_identity=self.workspace_identity,
            field="snapshot_after",
        )
        if after.meta.version != self.version_number:
            raise ValueError(
                f"version_number={self.version_number} 与 snapshot_after.meta.version="
                f"{after.meta.version} 不一致"
            )
        if self.snapshot_before is None:
            return self
        if self.version_number == 1 and self.update_source == "CREATE":
            raise ValueError("CREATE v1 版本记录不允许携带 snapshot_before")
        before = validate_memory_atom_snapshot(self.snapshot_before)
        _require_snapshot_identity(
            before,
            memory_id=self.memory_id,
            workspace_identity=self.workspace_identity,
            field="snapshot_before",
        )
        if before.meta.version >= self.version_number:
            raise ValueError(
                f"snapshot_before.meta.version={before.meta.version} 必须早于 "
                f"version_number={self.version_number}"
            )
        return self


# ============ MemoryEventLog ============


class MemoryEventType(str, Enum):
    CREATED = "created"
    VERSIONED = "versioned"
    ARCHIVED = "archived"
    REVIVED = "revived"


class MemoryEventLog(BaseModel):
    """挂在单个 MemoryAtom 上的生命周期事件日志条目。"""

    event_type: MemoryEventType
    at: datetime = Field(default_factory=utc_now)
    artifact_refs: list[ArtifactRef] = Field(default_factory=list)
    note: str | None = None

    @field_validator("at")
    @classmethod
    def _require_utc(cls, value: datetime) -> datetime:
        """事件时间是持久化业务时间，必须 timezone-aware 并规范化为 UTC。"""
        return require_utc(value)

    model_config = ConfigDict(extra="ignore")
