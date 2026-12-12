"""
MemoryLibrary 三层存储 Port 接口定义

定义短期 / 中期 / 长期三层存储的抽象契约，供各层 Store 通过 Port 多态实现。
实现类不应感知其他层的存储，跨层操作由 MemoryLibrary 编排。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal, Protocol
from uuid import UUID

from hivememory.core.models import (
    ActorIdentity,
    MemoryAtom,
    WorkspaceIdentity,
    WorkspaceMemoryKey,
)
from hivememory.core.models.artifact import ArtifactRef, ArtifactType, BaseArtifact
from hivememory.core.models.memory_change import MemoryChangeEvent
from hivememory.engines.lifecycle.models import ArchiveRecord
from hivememory.memory_library.models import (
    ArtifactIntegrityResult,
    IndexSignature,
    StorageHealthComponent,
)

if TYPE_CHECKING:
    from hivememory.core.models.query import QueryFilters

#: 中期记忆的状态：``active`` 在热检索中，``dormant`` 已退出热检索、只按 ID 精确可查。
MemoryState = Literal["active", "dormant"]


# ============ ShortTermStoragePort ============


class ShortTermStoragePort(ABC):
    """
    短期存储 Port：每个话题一条只追加的日志，按话题 ID 存取。

    一行是一条已经编码的记录（不含换行），记录的含义与编解码属于 ``ShortTermMemoryStore``；
    Port 只保证一行要么完整写下、要么不留痕迹。话题 ID 全局唯一，Workspace 归属写在日志的
    第一条记录里。

    感知热路径使用同步接口，Port 也是同步契约：写入在返回之前交给操作系统，进程崩溃不丢；
    不保证断电耐久。

    实现：
        JsonlShortTermStorage（每个话题一个 JSON Lines 文件）
    """

    @abstractmethod
    def append(self, topic_id: str, line: bytes) -> None:
        """在话题日志末尾追加一行，日志不存在时新建。

        失败时日志回到追加之前的长度，错误照常传播。
        """

    @abstractmethod
    def read_all(self) -> dict[str, list[bytes]]:
        """读回全部话题日志的完整行，按话题 ID 分组；启动时调用。

        最后一行不完整（写入中途进程退出）时丢弃，并从日志中截掉。
        """

    @abstractmethod
    def reject(self, topic_id: str) -> str:
        """把读不回的话题日志移到一旁保留，返回它的新位置；之后不再读回它。"""

    @abstractmethod
    def delete(self, topic_id: str) -> bool:
        """删除话题日志；日志不存在时返回 ``False``。"""

    async def check_health(self) -> StorageHealthComponent:
        return StorageHealthComponent(name="short_term", healthy=True)


# ============ MidTermStoragePort ============


class MemoryChangePublisherPort(Protocol):
    """中期库注入的内联失效通知端口；Store 不持有总线。"""

    async def publish_change(self, payload: MemoryChangeEvent) -> None:
        """等待本次失效通知的订阅者执行完毕。"""
        ...


class MidTermStoragePort(ABC):
    """
    中期存储 Port — 以 MemoryAtom 为边界的向量库操作。

    授权重验在 Port 实现内完成，存储预过滤不是授权事实：
        - 归属与发起者分别传入的读取（get/get_by_alias/search/scroll）校验
          Workspace ownership 与 actor 读取策略；``enforce_actor_visibility=False``
          仅供管理读取跳过 actor 策略，ownership 仍然生效；
        - 按 ``WorkspaceMemoryKey`` 的读取与删除是内部可信路径（编辑、强化、
          归档），只校验 ownership；
        - 存储失败以 ``StorageOfflineError`` / ``StorageReadError`` /
          ``StorageWriteError`` 传播，不以空结果或 ``False`` 掩盖。

    实现：
        QdrantStorageAdapter
        GraphStorageAdapter（future）
    """

    @abstractmethod
    async def upsert(self, memory: MemoryAtom, *, recompute_vectors: bool = True) -> None:
        """提交完整 canonical Memory；``recompute_vectors=False`` 时保留既有向量。"""

    @abstractmethod
    async def get(
        self,
        belong_to: WorkspaceIdentity,
        memory_id: UUID,
        *,
        from_actor: ActorIdentity,
        enforce_actor_visibility: bool = True,
    ) -> MemoryAtom | None: ...

    @abstractmethod
    async def get_by_alias(
        self,
        belong_to: WorkspaceIdentity,
        alias: str,
        *,
        from_actor: ActorIdentity,
        enforce_actor_visibility: bool = True,
    ) -> MemoryAtom | None: ...

    @abstractmethod
    async def get_by_key(self, key: WorkspaceMemoryKey) -> MemoryAtom | None: ...

    @abstractmethod
    async def list_alias_holders(
        self,
        workspace_identity: WorkspaceIdentity,
        alias: str,
        *,
        limit: int,
    ) -> list[UUID]:
        """返回在该 Workspace 中期库内占用 ``alias`` 的 memory_id，最多 ``limit`` 条。

        内部可信路径：只校验 Workspace ownership，不叠加 actor 读取策略——
        alias 唯一性不变量作用于 Workspace 全体 Memory，而不是某个 Actor
        可见的子集。存储失败以结构化错误传播，不以空列表掩盖。
        """

    @abstractmethod
    async def patch_payload(
        self,
        key: WorkspaceMemoryKey,
        patch: Mapping[str, Any],
    ) -> MemoryAtom | None:
        """原子地更新允许的持久化字段并返回更新后的 Memory。

        ``patch`` 是 canonical dotted field path 到完整替换值的 mapping；
        只允许 ``meta.lifecycle.*`` 白名单字段与 ``meta.access_policy`` 整体
        替换。资源不存在返回 ``None``；未知路径、类型错误或 Workspace 不
        匹配直接拒绝。
        """

    @abstractmethod
    async def delete(
        self,
        belong_to: WorkspaceIdentity,
        memory_id: UUID,
    ) -> bool: ...

    @abstractmethod
    async def delete_by_key(self, key: WorkspaceMemoryKey) -> bool: ...

    @abstractmethod
    async def search(
        self,
        belong_to: WorkspaceIdentity,
        query: str,
        top_k: int,
        filters: QueryFilters | None = None,
        mode: str = "dense",
        score_threshold: float = 0.0,
        *,
        from_actor: ActorIdentity,
        enforce_actor_visibility: bool = True,
    ) -> list[dict[str, Any]]: ...

    @abstractmethod
    async def scroll(
        self,
        belong_to: WorkspaceIdentity,
        filters: QueryFilters | None = None,
        limit: int = 100,
        *,
        cursor: str | None = None,
        from_actor: ActorIdentity,
        enforce_actor_visibility: bool = True,
    ) -> tuple[list[MemoryAtom], str | None]:
        """按存储顺序读取一页，返回本页记忆与下一页的游标（取完时为 None）。"""

    @abstractmethod
    async def count(
        self,
        belong_to: WorkspaceIdentity,
        filters: QueryFilters | None = None,
        *,
        from_actor: ActorIdentity,
        enforce_actor_visibility: bool = True,
    ) -> int:
        """按与 ``scroll`` 相同的归属、可见性与业务过滤条件计数。"""

    @abstractmethod
    async def list_all_for_maintenance(self, limit: int = 10000) -> list[MemoryAtom]: ...

    async def check_health(self) -> StorageHealthComponent:
        return StorageHealthComponent(name="mid_term", healthy=True)


class MemoryRecordStoragePort(ABC):
    """
    中期记忆记录系统 Port — 记忆原子的唯一真相与活跃/休眠状态。

    读取只返回 ``active`` 的记忆，除非方法名另有说明；按 ``WorkspaceMemoryKey`` 的读写是内部
    可信路径，只按归属定位，不做 actor 读取策略判断（由调用方以 ``memory_is_readable`` 复核）。
    同一 Workspace 内活跃记忆的 alias 唯一由存储约束保证，冲突以 ``MemoryAliasConflictError``
    报告。

    实现：
        SQLiteMemoryRecordStore
    """

    @abstractmethod
    async def initialize(self) -> None:
        """打开存储并建立表结构；其余方法在它之后调用。"""

    @abstractmethod
    async def close(self) -> None: ...

    @abstractmethod
    async def get_meta(self, key: str) -> str | None: ...

    @abstractmethod
    async def set_meta(self, key: str, value: str) -> None: ...

    @abstractmethod
    async def get_active(self, key: WorkspaceMemoryKey) -> MemoryAtom | None: ...

    @abstractmethod
    async def get_active_many(
        self, belong_to: WorkspaceIdentity, memory_ids: Sequence[UUID]
    ) -> dict[UUID, MemoryAtom]:
        """批量读取活跃记忆，不存在或已休眠的 ID 不出现在结果中。"""

    @abstractmethod
    async def get_active_by_alias(
        self, belong_to: WorkspaceIdentity, alias: str
    ) -> MemoryAtom | None: ...

    @abstractmethod
    async def list_alias_holders(
        self, belong_to: WorkspaceIdentity, alias: str, *, limit: int
    ) -> list[UUID]: ...

    @abstractmethod
    async def is_dormant(self, key: WorkspaceMemoryKey) -> bool: ...

    @abstractmethod
    async def page_active(
        self,
        belong_to: WorkspaceIdentity,
        *,
        filters: QueryFilters,
        reader: ActorIdentity | None,
        limit: int,
        cursor: str | None,
    ) -> tuple[list[MemoryAtom], str | None]:
        """按 memory_id 顺序读取一页，返回本页与下一页第一条的 memory_id（取完时为 None）。

        ``reader`` 为 None 时不按 actor 读取策略预过滤（管理读取）。
        """

    @abstractmethod
    async def count_active(
        self,
        belong_to: WorkspaceIdentity,
        *,
        filters: QueryFilters,
        reader: ActorIdentity | None,
    ) -> int: ...

    @abstractmethod
    async def list_active(self, limit: int | None = None) -> list[MemoryAtom]:
        """进程级遍历全部活跃记忆（不限 Workspace），供维护与对账。"""

    @abstractmethod
    async def has_active(self) -> bool: ...

    @abstractmethod
    async def upsert(self, memory: MemoryAtom) -> None:
        """提交完整记忆；新记忆为 active，已有的记忆保持原状态。"""

    @abstractmethod
    async def patch(
        self, key: WorkspaceMemoryKey, apply: Callable[[MemoryAtom], MemoryAtom]
    ) -> MemoryAtom | None:
        """在一个事务内读取活跃记忆、套用 ``apply`` 并写回；不存在时返回 None。"""

    @abstractmethod
    async def delete_active(self, key: WorkspaceMemoryKey) -> bool:
        """显式删除活跃记忆，并在同一事务写下删除记录；未命中返回 False。"""

    @abstractmethod
    async def archive(self, key: WorkspaceMemoryKey) -> MemoryAtom:
        """活跃记忆转为休眠并记下归档事件；不存在或已休眠时抛 ``ValueError``。"""

    @abstractmethod
    async def revive(self, key: WorkspaceMemoryKey) -> MemoryAtom:
        """休眠记忆转回活跃并记下复活事件；不存在或未休眠时抛 ``ValueError``。"""

    @abstractmethod
    async def commit_merge(self, retained: MemoryAtom, absorbed_key: WorkspaceMemoryKey) -> None:
        """在一个事务内删除被吸收的记忆并写回保留的记忆。"""

    @abstractmethod
    async def import_legacy(
        self,
        records: Sequence[tuple[MemoryAtom, MemoryState, datetime | None]],
        meta: Mapping[str, str],
    ) -> None:
        """在一个事务内导入存量记忆（状态与归档时间）并写入库级元数据。"""

    @abstractmethod
    async def check_health(self) -> StorageHealthComponent: ...


class VectorIndexPort(ABC):
    """
    派生向量检索索引 Port — 只存向量与预过滤投影，内容与可见性的最终判断在记录系统。

    每个点带两个签名哈希：向量输入哈希代表点上现有向量对应的内容，投影哈希代表预过滤字段；
    调用方据此判断一条记忆的点是否需要重算向量或只改投影。

    实现：
        QdrantVectorIndex
    """

    @property
    @abstractmethod
    def model_id(self) -> str:
        """写入向量所用嵌入模型的标识。"""

    @abstractmethod
    def signature(self, memory: MemoryAtom) -> IndexSignature:
        """一条记忆在索引中应有的签名。"""

    @abstractmethod
    async def stored_signature(self, key: WorkspaceMemoryKey) -> IndexSignature | None:
        """点上现有的签名；点不存在时返回 None。"""

    @abstractmethod
    async def stored_signatures(self) -> dict[WorkspaceMemoryKey, IndexSignature]:
        """全部点的签名，供对账批量比较。"""

    @abstractmethod
    async def write_with_vectors(self, memory: MemoryAtom, signature: IndexSignature) -> None:
        """计算向量并整点写入投影与签名。"""

    @abstractmethod
    async def write_projection(self, memory: MemoryAtom, signature: IndexSignature) -> None:
        """保留向量，整份替换投影与签名。"""

    @abstractmethod
    async def delete(self, key: WorkspaceMemoryKey) -> None: ...

    @abstractmethod
    async def search_keys(
        self,
        belong_to: WorkspaceIdentity,
        query: str,
        top_k: int,
        filters: QueryFilters,
        mode: str,
        score_threshold: float,
        *,
        from_actor: ActorIdentity,
        enforce_actor_visibility: bool,
    ) -> list[tuple[UUID, float]]:
        """按归属、读取策略与业务过滤预过滤后检索，返回 memory_id 与分数，按分数降序。"""

    @abstractmethod
    async def recreate(self) -> None:
        """删除并按当前嵌入模型的维度重建空索引。"""

    @abstractmethod
    async def count(self) -> int: ...

    @abstractmethod
    async def check_health(self) -> StorageHealthComponent: ...


# ============ LongTermStoragePort ============


class LongTermStoragePort(ABC):
    """
    长期存储 Port — 冷存储读写，不感知中期存储。

    跨层状态转移（archive / revive）由 MemoryLibrary 编排，不在此 Port 内实现。

    实现：
        FileBasedStorageAdapter
        DBBasedStorageAdapter（future）
    """

    @abstractmethod
    async def persist(self, memory: MemoryAtom) -> None: ...

    @abstractmethod
    async def load(self, key: WorkspaceMemoryKey) -> MemoryAtom: ...

    @abstractmethod
    async def remove(self, key: WorkspaceMemoryKey) -> None: ...

    @abstractmethod
    async def is_archived(self, key: WorkspaceMemoryKey) -> bool: ...

    @abstractmethod
    async def query(
        self,
        limit: int = 100,
        vitality_threshold: float | None = None,
    ) -> list[ArchiveRecord]: ...

    async def check_health(self) -> StorageHealthComponent:
        return StorageHealthComponent(name="long_term", healthy=True)


# ============ ArtifactStoragePort ============


class ArtifactStoragePort(ABC):
    """
    Artifact 记忆附属资产仓库 Port — append-only 持久化存储。

    实现：
        FilesystemArtifactStorageAdapter
        SQLArtifactStorageAdapter（future）
    """

    @abstractmethod
    async def put(self, artifact: BaseArtifact) -> ArtifactRef: ...

    @abstractmethod
    async def get(
        self,
        belong_to: WorkspaceIdentity,
        ref_or_id: ArtifactRef | str,
    ) -> dict[str, Any]: ...

    @abstractmethod
    async def exists(
        self,
        belong_to: WorkspaceIdentity,
        artifact_id: str,
    ) -> bool: ...

    @abstractmethod
    async def list_by_memory(
        self,
        belong_to: WorkspaceIdentity,
        memory_id: str,
        artifact_type: ArtifactType | None = None,
    ) -> list[ArtifactRef]: ...

    @abstractmethod
    async def verify(
        self,
        belong_to: WorkspaceIdentity,
        ref: ArtifactRef,
    ) -> ArtifactIntegrityResult: ...

    async def check_health(self) -> StorageHealthComponent:
        return StorageHealthComponent(name="artifact", healthy=True, required=False)


__all__ = [
    "MemoryChangePublisherPort",
    "ShortTermStoragePort",
    "MidTermStoragePort",
    "MemoryRecordStoragePort",
    "VectorIndexPort",
    "LongTermStoragePort",
    "ArtifactStoragePort",
]
